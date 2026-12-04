"""Tests for OCP MXFP safetensors dtypes, parallel/on-access shard hashing, and modality surgery:
1. OCP Microscaling (MXFP8 / MXFP4 / F8_E8M0) & frontier safetensors dtypes + exact dequantization.
2. Parallel & lazy on-access shard hashing in arah.donor.handle.
3. Modality dissection, surgical excision (Donor CompressionPlan & live nn.Module), and
   causal-to-bidirectional metamorphosis with closed-form ZCA/PCA isotropy whitening.
"""

from __future__ import annotations

import ast
import json
import math
import os
import pickle
import struct
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

from arah.compress.formats import Drop, Keep
from arah.compress.plan import CompressionPlan
from arah.donor import surgery as surgery_mod
from arah.donor._safetensors import TensorInfo, read_safetensors_header
from arah.donor.handle import open as open_donor
from arah.donor.layout import fused_qkv
from arah.donor.surgery import (
    BidirectionalEncoderModule,
    BidirectionalMetamorphosisResult,
    ModalityComponent,
    ModalityExcisionResult,
    ModalityInventory,
    dequantize_mxfp_block,
    excise_modality,
    identify_modality_components,
    metamorphose_causal_to_bidirectional,
)
from arah.errors import DonorDigestError, DonorError

# --------------------------------------------------------------------------- helpers


def _write_raw_safetensors(
    path: Path,
    entries: list[tuple[str, str, list[int], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a valid safetensors file from raw ``(name, dtype_tag, shape, raw_bytes)`` entries."""
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    payloads: list[bytes] = []
    for name, dt, shape, raw in entries:
        header[name] = {
            "dtype": dt,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payloads.append(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(payloads))
    return path


def _save_st(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    safetensors.torch.save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    return path


class _CausalSelfAttention(nn.Module):
    """Minimal single-head/multi-head causal attention exposing ``is_causal``."""

    def __init__(self, dim: int, n_heads: int = 2, *, is_causal: bool = True) -> None:
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.is_causal = is_causal
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, d))


class _MoEExpert(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.up_proj(x)))


class _MoELayer(nn.Module):
    """Top-k routed MoE layer with paired router gate and shared expert."""

    def __init__(self, dim: int, hidden: int, num_experts: int = 4, top_k: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(dim, num_experts, bias=True)
        self.experts = nn.ModuleList([_MoEExpert(dim, hidden) for _ in range(num_experts)])
        self.shared_experts = _MoEExpert(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)  # (B, T, E)
        k = min(self.top_k, len(self.experts))
        vals, idx = torch.topk(logits, k=k, dim=-1)
        weights = F.softmax(vals, dim=-1)
        out = torch.zeros_like(x)
        for slot in range(k):
            slot_idx = idx[..., slot]
            slot_w = weights[..., slot : slot + 1]
            for e_i, expert in enumerate(self.experts):
                mask = (slot_idx == e_i).unsqueeze(-1)
                if bool(mask.any()):
                    out = out + mask.to(x.dtype) * slot_w * expert(x)
        return out + self.shared_experts(x)


class _MultimodalCausalMoEVLM(nn.Module):
    """Synthetic multimodal causal MoE VLM with vision/audio towers, bridge, and MoE backbone."""

    def __init__(
        self,
        vocab_size: int = 32,
        dim: int = 16,
        hidden: int = 24,
        num_experts: int = 4,
        *,
        tie_lm_head: bool = False,
        return_hidden: bool = False,
    ) -> None:
        super().__init__()
        self.return_hidden = return_hidden
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.vision_tower = nn.Sequential(
            nn.Linear(12, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.audio_tower = nn.Sequential(
            nn.Linear(10, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.mm_projector = nn.Linear(dim, dim)
        self.image_newline = nn.Parameter(torch.randn(dim))
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "self_attn": _CausalSelfAttention(dim, n_heads=2, is_causal=True),
                        "norm1": nn.LayerNorm(dim),
                        "mlp": _MoELayer(dim, hidden, num_experts=num_experts, top_k=2),
                        "norm2": nn.LayerNorm(dim),
                    }
                )
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        if tie_lm_head:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        audio_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        if (
            pixel_values is not None
            and self.vision_tower is not None
            and self.mm_projector is not None
        ):
            v = self.mm_projector(self.vision_tower(pixel_values))
            if self.image_newline is not None:
                v = v + self.image_newline
            h = torch.cat([v, h], dim=1)
        if audio_features is not None and self.audio_tower is not None:
            a = self.audio_tower(audio_features)
            h = torch.cat([a, h], dim=1)
        for layer in self.layers:
            assert isinstance(layer, nn.ModuleDict)
            h = h + layer["self_attn"](layer["norm1"](h))
            h = h + layer["mlp"](layer["norm2"](h))
        h = self.norm(h)
        if self.return_hidden:
            return h
        return self.lm_head(h)


class _MHACausalModel(nn.Module):
    """Causal model built on standard ``torch.nn.MultiheadAttention`` + causal mask."""

    def __init__(self, vocab_size: int = 24, dim: int = 12, n_heads: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.mha = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        t = x.shape[1]
        causal_mask = torch.triu(
            torch.full((t, t), float("-inf"), dtype=x.dtype, device=x.device), diagonal=1
        )
        attn_out, _ = self.mha(x, x, x, attn_mask=causal_mask, is_causal=True, need_weights=False)
        return self.norm(x + attn_out)


class _BufferedCausalMaskModel(nn.Module):
    """Causal model using a registered lower-triangular ``causal_mask`` buffer."""

    def __init__(self, dim: int = 12, max_len: int = 16) -> None:
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.register_buffer(
            "causal_mask", torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        scores = torch.matmul(self.q(x), self.k(x).transpose(-2, -1)) / math.sqrt(x.shape[-1])
        mask = self.causal_mask[:t, :t]
        scores = scores.masked_fill(~mask, float("-inf"))
        return torch.matmul(F.softmax(scores, dim=-1), self.v(x))


class _TransformerEncoderCausalModel(nn.Module):
    """Causal model using ``nn.TransformerEncoder`` + ``nn.TransformerEncoderLayer`` fast path."""

    def __init__(self, vocab_size: int = 32, dim: int = 16, nhead: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=nhead, dim_feedforward=dim * 2, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        t = x.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device, dtype=x.dtype)
        return self.encoder(x, mask=mask, is_causal=True)


class _TransformerDecoderCausalModel(nn.Module):
    """Causal model using ``nn.TransformerDecoderLayer`` with causal ``tgt_mask``."""

    def __init__(self, vocab_size: int = 32, dim: int = 16, nhead: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.register_buffer("memory", torch.randn(1, 2, dim))
        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=dim, nhead=nhead, dim_feedforward=dim * 2, dropout=0.0, batch_first=True
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        t = x.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=x.device, dtype=x.dtype)
        mem = self.memory.expand(x.shape[0], -1, -1)
        return self.decoder_layer(x, mem, tgt_mask=mask, tgt_is_causal=True)


class _AuxEmbeddingCausalModel(nn.Module):
    """Causal model containing a 1-entry auxiliary ``nn.Embedding`` alongside text embedding."""

    def __init__(self, vocab_size: int = 32, dim: int = 8) -> None:
        super().__init__()
        self.modality_embed = nn.Embedding(1, dim)
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.self_attn = _CausalSelfAttention(dim, n_heads=2, is_causal=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mod_bias = self.modality_embed(torch.zeros_like(input_ids))
        x = self.embed_tokens(input_ids) + mod_bias
        return self.self_attn(x)


class _FEmbeddingCausalModel(nn.Module):
    """Causal model using ``F.embedding`` directly (zero ``nn.Embedding`` submodules)."""

    def __init__(self, vocab_size: int = 8, dim: int = 8) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab_size, dim))
        self.self_attn = _CausalSelfAttention(dim, n_heads=2, is_causal=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = F.embedding(input_ids, self.weight)
        return self.self_attn(x)


class _DictInputVocabModel(nn.Module):
    """Model accepting dict or tuple inputs with ``attention_mask`` & integer metadata."""

    def __init__(self, vocab_size: int = 16, dim: int = 8) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, dim)
        self.vision_tower = nn.Linear(4, dim)
        self.pos_embed = nn.Embedding(8, dim)
        self.type_embed = nn.Embedding(2, dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        if position_ids is not None:
            h = h + self.pos_embed(position_ids)
        if token_type_ids is not None:
            h = h + self.type_embed(token_type_ids)
        h = h * attention_mask.unsqueeze(-1).to(h.dtype)
        return self.lm_head(h)


# ===========================================================================
# Deliverable 1: OCP Microscaling & Frontier Safetensors Dtypes
# ===========================================================================


class TestOCPMXFPSafetensorsAndDequant:
    def test_multishard_mxfp_safetensors_open_view_and_dequant(self, tmp_path: Path) -> None:
        """Multi-shard safetensors with F8_E8M0, F8_E4M3, F8_E5M2, F4, U16, U32, U64."""
        # Shard 0: MXFP8 E4M3 weights + E8M0 scales + U16/U32/U64 tensors.
        w_fp8 = torch.tensor(
            [[1.0, -2.0, 0.5, 4.0] * 8, [0.25, 1.5, -3.0, 0.0] * 8],
            dtype=torch.float8_e4m3fn,
        )
        s_fp8 = torch.tensor([[128], [126]], dtype=torch.uint8)  # 2^1=2.0, 2^-1=0.5
        w_e5m2 = torch.tensor([[1.0, -0.5, 2.0, 4.0]], dtype=torch.float8_e5m2)
        u16 = torch.tensor([1, 65535], dtype=torch.uint16)
        u32 = torch.tensor([42, 100000], dtype=torch.uint32)
        u64 = torch.tensor([7, 2**40], dtype=torch.uint64)

        shard0 = _write_raw_safetensors(
            tmp_path / "model-00001-of-00002.safetensors",
            [
                (
                    "layer0.weight",
                    "F8_E4M3",
                    list(w_fp8.shape),
                    w_fp8.view(torch.uint8).numpy().tobytes(),
                ),
                ("layer0.weight_scale", "F8_E8M0", list(s_fp8.shape), s_fp8.numpy().tobytes()),
                (
                    "layer0.e5m2",
                    "F8_E5M2",
                    list(w_e5m2.shape),
                    w_e5m2.view(torch.uint8).numpy().tobytes(),
                ),
                ("meta.u16", "U16", list(u16.shape), u16.view(torch.uint8).numpy().tobytes()),
                ("meta.u32", "U32", list(u32.shape), u32.view(torch.uint8).numpy().tobytes()),
                ("meta.u64", "U64", list(u64.shape), u64.view(torch.uint8).numpy().tobytes()),
            ],
        )

        # Shard 1: MXFP4 E2M1 packed weights (shape [2, 32] -> 32 packed bytes) + E8M0 scales.
        # Byte 0x21 -> low nibble 0x1 (+0.5), high nibble 0x2 (+1.0).
        # Byte 0xFE -> low nibble 0xE (-4.0), high nibble 0xF (-6.0).
        row0_packed = bytes([0x21] * 16)
        row1_packed = bytes([0xFE] * 16)
        s_fp4 = torch.tensor([[129], [127]], dtype=torch.uint8)  # 2^2=4.0, 2^0=1.0
        # Also include an identical F8_E8M0 scale copy to verify donor.aliases() handles F8_E8M0,
        # and a plain U8 tensor with identical bytes to layer1.weight to verify no false alias!
        shard1 = _write_raw_safetensors(
            tmp_path / "model-00002-of-00002.safetensors",
            [
                ("layer1.weight", "F4", [2, 32], row0_packed + row1_packed),
                ("layer1.weight_scale", "F8_E8M0", [2, 1], s_fp4.numpy().tobytes()),
                ("layer1.weight_scale_dup", "F8_E8M0", [2, 1], s_fp4.numpy().tobytes()),
                ("layer1.raw_u8_same_bytes", "U8", [2, 16], row0_packed + row1_packed),
            ],
        )

        idx_path = tmp_path / "model.safetensors.index.json"
        idx_path.write_text(
            json.dumps(
                {
                    "weight_map": {
                        "layer0.weight": shard0.name,
                        "layer0.weight_scale": shard0.name,
                        "layer0.e5m2": shard0.name,
                        "meta.u16": shard0.name,
                        "meta.u32": shard0.name,
                        "meta.u64": shard0.name,
                        "layer1.weight": shard1.name,
                        "layer1.weight_scale": shard1.name,
                        "layer1.weight_scale_dup": shard1.name,
                        "layer1.raw_u8_same_bytes": shard1.name,
                    }
                }
            ),
            encoding="utf-8",
        )

        with open_donor(idx_path, budget_bytes=16 * 1024 * 1024) as donor:
            expected_e8m0_dt = getattr(torch, "float8_e8m0fnu", torch.uint8)
            assert donor.info("layer0.weight_scale").raw_dtype == "F8_E8M0"
            assert donor.info("layer0.weight_scale").dtype == expected_e8m0_dt
            assert donor.info("layer0.weight").raw_dtype == "F8_E4M3"
            assert donor.info("layer0.weight").dtype == torch.float8_e4m3fn
            assert donor.info("layer0.e5m2").raw_dtype == "F8_E5M2"
            assert donor.info("layer1.weight").raw_dtype == "F4"
            assert donor.info("layer1.weight").dtype == torch.uint8
            assert donor.info("layer1.weight").shape == (2, 16)
            assert donor.info("layer1.weight").nbytes == 32

            # Dequantize MXFP8 directly from donor views!
            deq8 = dequantize_mxfp_block(
                donor.view("layer0.weight"),
                donor.view("layer0.weight_scale"),
                block_size=32,
                format="mxfp8_e4m3",
                out_dtype=torch.float64,
            )
            expected8 = torch.stack(
                [w_fp8[0].to(torch.float64) * 2.0, w_fp8[1].to(torch.float64) * 0.5], dim=0
            )
            assert torch.equal(deq8, expected8)

            # Dequantize MXFP4 directly from donor views!
            deq4 = dequantize_mxfp_block(
                donor.view("layer1.weight"),
                donor.view("layer1.weight_scale"),
                block_size=32,
                format="mxfp4_e2m1",
                out_dtype=torch.float64,
            )
            assert deq4.shape == (2, 32)
            assert torch.equal(deq4[0], torch.tensor([2.0, 4.0] * 16, dtype=torch.float64))
            assert torch.equal(deq4[1], torch.tensor([-4.0, -6.0] * 16, dtype=torch.float64))

            # Aliases work on F8_E8M0 AND do NOT falsely alias F4 with U8!
            aliases = donor.aliases()
            group_members = [g.members for g in aliases.groups]
            assert ("layer1.weight_scale", "layer1.weight_scale_dup") in group_members
            assert not any("layer1.weight" in m for m in group_members)

            # Re-open pinned with exact digest!
            pinned_digest = donor.digest
        with open_donor(idx_path, digest=pinned_digest, budget_bytes=16 * 1024 * 1024) as d2:
            assert d2.pinned is True
            assert d2.digest == pinned_digest

    def test_f4_safetensors_roundtrip_and_invalid_boundaries(self, tmp_path: Path) -> None:
        """Validate F4 saved via safetensors.torch.save_file plus odd/empty/invalid F4 cases."""
        if hasattr(torch, "float4_e2m1fn_x2") and hasattr(torch, "float8_e8m0fnu"):
            t_fp4 = torch.tensor([[0x21, 0xFE], [0x70, 0x89]], dtype=torch.uint8).view(
                torch.float4_e2m1fn_x2
            )
            t_scale = torch.tensor([127, 128], dtype=torch.uint8).view(torch.float8_e8m0fnu)
            p_native = tmp_path / "native_mx.safetensors"
            safetensors.torch.save_file({"w": t_fp4, "s": t_scale}, str(p_native))
            with open_donor(p_native, budget_bytes=1024 * 1024) as d:
                assert d.info("w").raw_dtype == "F4"
                assert d.info("w").shape == (2, 2)
                assert d.info("w").nbytes == 4
                assert torch.equal(d.view("w"), t_fp4.view(torch.uint8))
                assert d.info("s").raw_dtype == "F8_E8M0"
                assert torch.equal(d.view("s").view(torch.uint8), t_scale.view(torch.uint8))

        # Valid odd-last-dim F4 ([2, 3] = 6 elements = 3 bytes) & empty F4 ([2, 0] = 0 bytes).
        p_odd = _write_raw_safetensors(
            tmp_path / "odd_f4.safetensors",
            [("a", "F4", [2, 3], b"\x12\x34\x56"), ("empty", "F4", [2, 0], b"")],
        )
        with open_donor(p_odd, budget_bytes=1024 * 1024) as d:
            assert d.info("a").shape == (3,)
            assert d.info("a").nbytes == 3
            assert d.info("empty").shape == (2, 0)
            assert d.view("a").tolist() == [0x12, 0x34, 0x56]

        # Invalid F4 headers: non-byte-boundary shapes and wrong byte spans.
        bad_cases: list[tuple[list[int], bytes, str]] = [
            ([3], b"\x00\x00", "byte boundary"),
            ([1], b"\x00", "byte boundary"),
            ([], b"\x00", "byte boundary"),
            ([3, 3], b"\x00" * 5, "byte boundary"),
            ([4], b"\x00" * 4, "needs 2"),
            ([4], b"\x00", "needs 2"),
        ]
        for idx, (shape, raw, needle) in enumerate(bad_cases):
            p_bad = _write_raw_safetensors(
                tmp_path / f"bad_f4_{idx}.safetensors", [("w", "F4", shape, raw)]
            )
            fd = os.open(p_bad, os.O_RDONLY)
            try:
                with pytest.raises(DonorError, match=needle) as ei:
                    read_safetensors_header(fd)
                assert ei.value.code == "donor.invalid"
            finally:
                os.close(fd)

    def test_tensor_info_v11_backwards_compatibility(self) -> None:
        info = TensorInfo(
            name="w",
            dtype=torch.float32,
            shape=(2, 3),
            file=0,
            offset=64,
            nbytes=24,
            stride=(3, 1),
            storage_key="w",
            extent_bytes=24,
        )
        assert info.raw_dtype == ""
        assert info.numel == 6

    def test_dequantize_mxfp_exact_lut_e8m0_extremes_and_nan(self) -> None:
        # All 16 FP4 nibbles packed into 8 bytes: [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE].
        packed = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8)
        expected_base = torch.tensor(
            [
                [
                    0.0,
                    0.5,
                    1.0,
                    1.5,
                    2.0,
                    3.0,
                    4.0,
                    6.0,
                    -0.0,
                    -0.5,
                    -1.0,
                    -1.5,
                    -2.0,
                    -3.0,
                    -4.0,
                    -6.0,
                ]
            ],
            dtype=torch.float64,
        )
        # Test e = 0 (2^-127), e = 127 (1.0), e = 254 (2^127), e = 255 (NaN).
        for e_val in (0, 1, 126, 127, 128, 254):
            scale = torch.tensor([[e_val]], dtype=torch.uint8)
            got = dequantize_mxfp_block(
                packed, scale, block_size=16, format="mxfp4_e2m1", out_dtype=torch.float64
            )
            factor = math.ldexp(1.0, e_val - 127)
            assert torch.equal(got, expected_base * factor)

        # e == 255 -> NaN by default, refused when strict_finite=True.
        scale_nan = torch.tensor([[127, 255]], dtype=torch.uint8)
        got_nan = dequantize_mxfp_block(
            packed, scale_nan, block_size=8, format="mxfp4_e2m1", out_dtype=torch.float64
        )
        assert bool(torch.isfinite(got_nan[:, :8]).all())
        assert bool(torch.isnan(got_nan[:, 8:]).all())

        with pytest.raises(DonorError, match="255") as ei:
            dequantize_mxfp_block(
                packed,
                scale_nan,
                block_size=8,
                format="mxfp4_e2m1",
                strict_finite=True,
            )
        assert ei.value.code == "donor.nonfinite"

        # MXFP8 E5M2 exact check + invalid argument errors.
        q_e5m2 = torch.tensor([[0.5, -1.0, 2.0, 4.0]], dtype=torch.float8_e5m2)
        s_e5m2 = torch.tensor([[129]], dtype=torch.uint8)  # 4.0
        out_e5 = dequantize_mxfp_block(
            q_e5m2, s_e5m2, block_size=4, format="mxfp8_e5m2", out_dtype=torch.float32
        )
        assert out_e5.dtype == torch.float32
        assert torch.equal(out_e5, torch.tensor([[2.0, -4.0, 8.0, 16.0]], dtype=torch.float32))

        with pytest.raises(DonorError, match="divisible"):
            dequantize_mxfp_block(q_e5m2, s_e5m2, block_size=3, format="mxfp8_e5m2")
        with pytest.raises(DonorError, match="unknown MXFP format"):
            dequantize_mxfp_block(q_e5m2, s_e5m2, block_size=4, format="mxfp99")


# ===========================================================================
# Deliverable 2: Parallel & Lazy On-Access Shard Hashing
# ===========================================================================


class TestParallelAndOnAccessShardHashing:
    def _make_sharded_checkpoint(self, root: Path, n_shards: int = 4) -> tuple[Path, list[Path]]:
        shard_paths: list[Path] = []
        weight_map: dict[str, str] = {}
        g = torch.Generator().manual_seed(123)
        for i in range(n_shards):
            name = f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"
            p = root / name
            t_name = f"layers.{i}.weight"
            t_bias = f"layers.{i}.bias"
            _save_st(
                p,
                {
                    t_name: torch.randn(32, 32, generator=g, dtype=torch.float32),
                    t_bias: torch.randn(32, generator=g, dtype=torch.float32),
                },
            )
            shard_paths.append(p)
            weight_map[t_name] = name
            weight_map[t_bias] = name
        idx = root / "model.safetensors.index.json"
        idx.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
        return idx, shard_paths

    def test_parallel_digest_bit_identical_to_eager(self, tmp_path: Path) -> None:
        idx, shards = self._make_sharded_checkpoint(tmp_path, n_shards=4)

        with open_donor(idx, budget_bytes=16 * 1024 * 1024, digest_mode="eager") as d_eager:
            eager_digest = d_eager.digest
            assert d_eager.digest_complete is True
            assert d_eager.hashed_shards == (0, 1, 2, 3)

        for workers in (1, 2, 4, 8):
            with open_donor(
                idx,
                digest=eager_digest,
                budget_bytes=16 * 1024 * 1024,
                digest_mode="parallel",
                hash_workers=workers,
            ) as d_par:
                assert d_par.digest == eager_digest
                assert d_par.pinned is True
                assert d_par.digest_complete is True
                assert d_par.hashed_shards == (0, 1, 2, 3)

        # Explicit shard sequence (reversed order) produces the exact same canonical digest.
        with open_donor(
            list(reversed(shards)),
            digest=eager_digest,
            budget_bytes=16 * 1024 * 1024,
            digest_mode="parallel",
            hash_workers=3,
        ) as d_seq:
            assert d_seq.digest == eager_digest
            assert d_seq.pinned is True

        # Wrong digest in parallel mode raises DonorDigestError.
        with pytest.raises(DonorDigestError):
            open_donor(
                idx,
                digest="0" * 64,
                budget_bytes=16 * 1024 * 1024,
                digest_mode="parallel",
                hash_workers=4,
            )

    def test_on_access_lazy_hashing_lifecycle_and_finalize(self, tmp_path: Path) -> None:
        idx, shards = self._make_sharded_checkpoint(tmp_path, n_shards=4)
        with open_donor(idx, budget_bytes=16 * 1024 * 1024) as d_ref:
            expected_digest = d_ref.digest

        # Expected digest with digest_mode="on_access" MUST be refused (no silent weakening).
        with pytest.raises(DonorError, match="on_access") as ei:
            open_donor(
                idx,
                digest=expected_digest,
                budget_bytes=16 * 1024 * 1024,
                digest_mode="on_access",
            )
        assert ei.value.code == "donor.invalid"

        with open_donor(
            idx, budget_bytes=16 * 1024 * 1024, digest_mode="on_access", hash_workers=4
        ) as d:
            assert d.digest_complete is False
            assert d.hashed_shards == ()
            # Metadata queries & repr() MUST NOT trigger full shard hashing.
            assert "pending:0/4" in repr(d)
            assert len(d.names()) == 8
            assert d.info("layers.2.weight").shape == (32, 32)
            assert "layers" in d.roots()
            assert d.digest_complete is False
            assert d.hashed_shards == ()

            # Materializing a tensor from shard 2 lazily hashes ONLY shard 2.
            t2 = d.materialize("layers.2.weight")
            assert t2.shape == (32, 32)
            assert d.hashed_shards == (2,)
            assert d.digest_complete is False
            del t2

            # Viewing a tensor from shard 0 hashes shard 0 too.
            v0 = d.view("layers.0.bias")
            assert v0.shape == (32,)
            assert d.hashed_shards == (0, 2)
            assert d.digest_complete is False
            del v0

            # Derived with_layout() view shares lazy shard-hash state!
            layout_view = d.with_layout(fused_qkv("qkv_dummy", 2, 4))
            assert layout_view.hashed_shards == (0, 2)
            assert layout_view.digest_complete is False

            # finalize_digest() hashes remaining shards (1, 3) in parallel -> exact match!
            finalized = d.finalize_digest()
            assert finalized == expected_digest
            assert d.digest_complete is True
            assert d.hashed_shards == (0, 1, 2, 3)
            assert layout_view.digest_complete is True
            assert layout_view.digest == expected_digest
            assert d.digest == expected_digest

        # Accessing .digest directly before finalize_digest() computes & returns exact digest.
        with open_donor(shards, budget_bytes=16 * 1024 * 1024, digest_mode="on_access") as d2:
            assert d2.digest_complete is False
            assert d2.digest == expected_digest
            assert d2.digest_complete is True
            assert d2.hashed_shards == (0, 1, 2, 3)

        # Single-file safetensors with digest_mode="on_access".
        with open_donor(shards[0], budget_bytes=16 * 1024 * 1024) as s_eager:
            single_digest = s_eager.digest
        with open_donor(
            shards[0], budget_bytes=16 * 1024 * 1024, digest_mode="on_access"
        ) as s_lazy:
            assert s_lazy.digest_complete is False
            assert s_lazy.hashed_shards == ()
            _ = s_lazy.view("layers.0.bias")
            assert s_lazy.hashed_shards == (0,)
            assert s_lazy.digest_complete is True
            assert s_lazy.digest == single_digest

    def test_on_access_security_header_tiling_symlink_and_tamper(self, tmp_path: Path) -> None:
        # 1. Corrupt byte tiling caught immediately on open() even in on_access mode!
        bad_tile = _write_raw_safetensors(
            tmp_path / "bad_tile.safetensors",
            [("a", "F32", [2], b"\x00" * 8)],
        )
        # Append trailing byte so tiling fails.
        bad_tile.write_bytes(bad_tile.read_bytes() + b"\x00")
        with pytest.raises(DonorError, match="trailing") as ei:
            open_donor(bad_tile, budget_bytes=1024 * 1024, digest_mode="on_access")
        assert ei.value.code == "donor.invalid"

        # 2. Escaping symlink caught immediately on open() in on_access mode!
        inside = tmp_path / "inside"
        outside = tmp_path / "outside"
        inside.mkdir()
        outside.mkdir()
        ext_file = _save_st(outside / "ext.safetensors", {"w": torch.ones(4)})
        link = inside / "escape.safetensors"
        link.symlink_to(ext_file)
        with pytest.raises(DonorError) as ei_sym:
            open_donor(
                link,
                budget_bytes=1024 * 1024,
                allow_symlink_within=inside,
                digest_mode="on_access",
            )
        assert ei_sym.value.code == "donor.unsafe_path"

        # 3. Post-open file modification detected on lazy access and on finalize_digest()!
        tamper_dir = tmp_path / "tamper"
        tamper_dir.mkdir()
        idx, shards = self._make_sharded_checkpoint(tamper_dir, n_shards=2)
        with open_donor(idx, budget_bytes=16 * 1024 * 1024, digest_mode="on_access") as d:
            # Replace shard 1 on disk.
            _save_st(
                shards[1],
                {
                    "layers.1.weight": torch.zeros(32, 32),
                    "layers.1.bias": torch.zeros(32),
                },
            )
            with pytest.raises(DonorError) as ei_chg:
                d.view("layers.1.weight")
            assert ei_chg.value.code == "donor.changed"
            with pytest.raises(DonorError) as ei_fin:
                d.finalize_digest()
            assert ei_fin.value.code == "donor.changed"

        # 4. Invalid digest_mode / hash_workers rejected cleanly.
        with pytest.raises(DonorError, match="digest_mode"):
            open_donor(shards[0], budget_bytes=1024, digest_mode="bogus")  # type: ignore[arg-type]
        for bad_w in (0, -2, True, "4"):
            with pytest.raises(DonorError, match="hash_workers"):
                open_donor(
                    shards[0],
                    budget_bytes=1024,
                    digest_mode="parallel",
                    hash_workers=bad_w,  # type: ignore[arg-type]
                )


# ===========================================================================
# Deliverable 3: Modality Dissection, Excision & Causal-to-Bidirectional Metamorphosis
# ===========================================================================


class TestModalityDissectionExcisionAndMetamorphosis:
    def test_off_posix_and_lazy_torch_import_of_surgery(self) -> None:
        """surgery.py has zero eager torch/store/handle/fcntl imports and works off-POSIX."""
        # 1. Static AST verification: zero top-level runtime imports of torch, store, handle, fcntl.
        assert surgery_mod.__file__ is not None
        tree = ast.parse(Path(surgery_mod.__file__).read_text(encoding="utf-8"))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top_imports.add(node.module)
        for forbidden in ("torch", "fcntl", "arah.store", "arah.donor.handle"):
            assert forbidden not in top_imports, f"{forbidden} imported eagerly in surgery.py"

        # 2. Clean subprocess with fcntl=None: imports surgery cleanly without store/handle.
        code = """
import json, sys
sys.modules["fcntl"] = None
import arah.donor.surgery as surgery
assert "arah.store" not in sys.modules, "arah.store was eagerly imported!"
assert "arah.donor.handle" not in sys.modules, "arah.donor.handle was eagerly imported!"

mapping = {
    "vision_tower.patch_embed.weight": ((16, 3, 4, 4), 16 * 3 * 16 * 4),
    "audio_tower.mel_proj.weight": ((16, 8), 16 * 8 * 4),
    "mm_projector.weight": ((16, 16), 16 * 16 * 4),
    "embed_tokens.weight": ((100, 16), 100 * 16 * 4),
    "layers.0.self_attn.q_proj.weight": ((16, 16), 16 * 16 * 4),
    "layers.0.mlp.experts.0.up_proj.weight": ((32, 16), 32 * 16 * 4),
    "layers.0.mlp.experts.1.up_proj.weight": ((32, 16), 32 * 16 * 4),
    "layers.0.mlp.shared_experts.up_proj.weight": ((32, 16), 32 * 16 * 4),
}
inv = surgery.identify_modality_components(
    mapping,
    target_modality="text",
    router_stats={"layers.0.mlp": {"text": [100.0, 0.0], "vision": [0.0, 200.0]}},
)
payload = json.dumps(inv.to_json(), allow_nan=False)
parsed = json.loads(payload)
assert parsed["recommended_drop_experts"] == {"layers.0.mlp": [1]}
assert "vision_tower.patch_embed.weight" in parsed["recommended_drop_names"]
assert "audio_tower.mel_proj.weight" in parsed["recommended_drop_names"]
assert "mm_projector.weight" in parsed["recommended_drop_names"]
assert "layers.0.mlp.experts.1.up_proj.weight" in parsed["recommended_drop_names"]
assert "layers.0.mlp.shared_experts.up_proj.weight" not in parsed["recommended_drop_names"]
print("OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert proc.stdout.strip() == "OK"

    def test_identify_modality_components_structural_router_js_and_activations(
        self, tmp_path: Path
    ) -> None:
        torch.manual_seed(0)
        model = _MultimodalCausalMoEVLM(vocab_size=32, dim=16, hidden=24, num_experts=4)
        router_stats = {
            "layers.0.mlp": {
                "text": [500.0, 490.0, 5.0, 0.0],
                "vision": [0.0, 10.0, 450.0, 540.0],
            }
        }
        inv_mod = identify_modality_components(model, router_stats=router_stats)
        assert isinstance(inv_mod, ModalityInventory)

        by_name = {c.name: c for c in inv_mod.components}
        assert by_name["vision_tower.0.weight"].modality == "vision"
        assert by_name["vision_tower.0.weight"].excisable is True
        assert by_name["audio_tower.0.weight"].modality == "audio"
        assert by_name["audio_tower.0.weight"].excisable is True
        assert by_name["mm_projector.weight"].modality == "multimodal_bridge"
        assert by_name["mm_projector.weight"].excisable is True
        assert by_name["image_newline"].modality == "multimodal_bridge"
        assert by_name["image_newline"].excisable is True
        assert by_name["embed_tokens.weight"].modality == "text"
        assert by_name["embed_tokens.weight"].excisable is False
        assert by_name["lm_head.weight"].modality == "text"
        assert by_name["layers.0.mlp.shared_experts.up_proj.weight"].modality == "shared_backbone"
        assert by_name["layers.0.mlp.shared_experts.up_proj.weight"].excisable is False

        # Routed experts: 0 & 1 are text-dominant (kept); 2 & 3 are vision-dominant (excisable).
        assert by_name["layers.0.mlp.experts.0.up_proj.weight"].modality == "moe_expert"
        assert by_name["layers.0.mlp.experts.0.up_proj.weight"].expert_index == 0
        assert by_name["layers.0.mlp.experts.0.up_proj.weight"].excisable is False
        assert by_name["layers.0.mlp.experts.2.up_proj.weight"].excisable is True
        assert by_name["layers.0.mlp.experts.3.up_proj.weight"].excisable is True
        assert by_name["layers.0.mlp.experts.3.up_proj.weight"].text_routing_share == 0.0
        js = by_name["layers.0.mlp.experts.3.up_proj.weight"].modality_js_divergence
        assert js is not None
        assert 0.85 < js <= 1.0
        assert inv_mod.recommended_drop_experts == {"layers.0.mlp": (2, 3)}

        # Identical router distributions -> JSD == 0.0 and no experts dropped.
        inv_same = identify_modality_components(
            model,
            router_stats={
                "layers.0.mlp": {
                    "text": [1.0, 1.0, 1.0, 1.0],
                    "vision": [1.0, 1.0, 1.0, 1.0],
                }
            },
        )
        same_by = {c.name: c for c in inv_same.components}
        assert same_by["layers.0.mlp.experts.0.up_proj.weight"].modality_js_divergence == 0.0
        assert dict(inv_same.recommended_drop_experts) == {}

        # Strict JSON serialization.
        json_text = json.dumps(inv_mod.to_json(), allow_nan=False)
        assert json.loads(json_text)["total_params"] == inv_mod.total_params

        # Same inventory on a lazy Donor handle (zero tensor materialization).
        st_path = _save_st(
            tmp_path / "vlm.safetensors",
            {k: v.detach().cpu() for k, v in model.state_dict().items()},
        )
        with open_donor(st_path, budget_bytes=16 * 1024 * 1024) as donor:
            inv_donor = identify_modality_components(donor, router_stats=router_stats)
            assert donor.resident_bytes() == 0
            assert inv_donor.total_params == inv_mod.total_params
            assert inv_donor.recommended_drop_names == inv_mod.recommended_drop_names
            assert dict(inv_donor.recommended_drop_experts) == dict(
                inv_mod.recommended_drop_experts
            )

        # Modality activations + custom_patterns on unknown tensors.
        inv_act = identify_modality_components(
            {
                "custom_sensor.weight": ((8, 8), 256),
                "mystery_branch.weight": ((8, 8), 256),
                "embed_tokens.weight": ((16, 8), 512),
            },
            modality_activations={"mystery_branch": {"text": 0.0, "vision": 10.0}},
            custom_patterns={"audio": [r"^custom_sensor\."]},
        )
        act_by = {c.name: c for c in inv_act.components}
        assert act_by["custom_sensor.weight"].modality == "audio"
        assert act_by["custom_sensor.weight"].excisable is True
        assert act_by["mystery_branch.weight"].modality == "vision"
        assert act_by["mystery_branch.weight"].excisable is True

    def test_excise_modality_on_lazy_donor_builds_compression_plan(self, tmp_path: Path) -> None:
        torch.manual_seed(1)
        model = _MultimodalCausalMoEVLM(vocab_size=32, dim=16, hidden=24, num_experts=4)
        st_path = _save_st(
            tmp_path / "vlm_donor.safetensors",
            {k: v.detach().cpu() for k, v in model.state_dict().items()},
        )
        router_stats = {
            "layers.0.mlp": {
                "text": [100.0, 100.0, 0.0, 0.0],
                "vision": [0.0, 0.0, 100.0, 100.0],
            }
        }
        with open_donor(st_path, budget_bytes=16 * 1024 * 1024) as donor:
            res = excise_modality(donor, router_stats=router_stats)
            assert isinstance(res, ModalityExcisionResult)
            assert res.pruned_model is None
            assert isinstance(res.compression_plan, CompressionPlan)
            assert donor.resident_bytes() == 0

            plan = res.compression_plan
            assert set(plan.assignments) == set(plan.active_names)
            assert isinstance(plan.assignments["vision_tower.0.weight"], Drop)
            assert isinstance(plan.assignments["audio_tower.0.weight"], Drop)
            assert isinstance(plan.assignments["mm_projector.weight"], Drop)
            assert isinstance(plan.assignments["layers.0.mlp.experts.2.up_proj.weight"], Drop)
            assert isinstance(plan.assignments["layers.0.mlp.experts.3.up_proj.weight"], Drop)
            assert isinstance(plan.assignments["layers.0.mlp.experts.0.up_proj.weight"], Keep)
            assert isinstance(plan.assignments["embed_tokens.weight"], Keep)
            assert res.params_after < res.params_before
            assert res.bytes_after < res.bytes_before
            assert 0.0 < res.param_reduction_fraction < 1.0
            assert 0.0 < res.byte_reduction_fraction < 1.0
            plan_json = json.loads(json.dumps(res.to_json(), allow_nan=False))
            assert plan_json["has_compression_plan"] is True

    def test_excise_modality_on_live_module_moe_router_and_vocab(self) -> None:
        torch.manual_seed(42)
        model = _MultimodalCausalMoEVLM(vocab_size=32, dim=16, hidden=24, num_experts=4)
        # Bias router so text strongly selects experts 0 & 1 (top-2), never experts 2 & 3.
        with torch.no_grad():
            moe = model.layers[0]["mlp"]
            assert isinstance(moe, _MoELayer)
            moe.router.weight.zero_()
            moe.router.bias.copy_(torch.tensor([5.0, 4.0, -10.0, -10.0]))

        orig_param_count = sum(p.numel() for p in model.parameters())
        router_stats = {
            "layers.0.mlp": {
                "text": [500.0, 500.0, 0.0, 0.0],
                "vision": [0.0, 0.0, 500.0, 500.0],
            }
        }
        cal_text = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.long)

        # 1. Excise vision + audio + bridge + dead experts 2 & 3 (+ vocab tokens 24..31).
        res = excise_modality(
            model,
            keep_modalities=("text",),
            prune_unused_experts=True,
            prune_vocab_ids=list(range(24, 32)),
            calibration_inputs=cal_text,
            max_text_drift=1e-5,
            router_stats=router_stats,
        )

        # Original model is completely untouched!
        assert sum(p.numel() for p in model.parameters()) == orig_param_count
        assert model.vision_tower is not None
        assert len(model.layers[0]["mlp"].experts) == 4
        assert model.layers[0]["mlp"].router.out_features == 4
        assert model.embed_tokens.num_embeddings == 32

        # Pruned model physically shrunk submodules, experts, router gate, and vocabulary!
        pruned = res.pruned_model
        assert isinstance(pruned, nn.Module)
        assert pruned.vision_tower is None
        assert pruned.audio_tower is None
        assert pruned.mm_projector is None
        assert pruned.image_newline is None
        pruned_moe = pruned.layers[0]["mlp"]
        assert len(pruned_moe.experts) == 2
        assert pruned_moe.router.out_features == 2
        assert pruned_moe.num_experts == 2
        assert pruned.embed_tokens.num_embeddings == 24
        assert pruned.lm_head.out_features == 24
        assert sum(p.numel() for p in pruned.parameters()) == res.params_after
        assert res.params_after < res.params_before
        assert res.measured_text_drift is not None
        assert res.measured_text_drift <= 1e-6
        assert res.text_preservation_ok is True
        ex_json = json.loads(json.dumps(res.to_json(), allow_nan=False))
        assert ex_json["text_preservation_ok"] is True

        # 2. Tied embedding + lm_head preserves tying after prune_vocab_ids!
        tied_model = _MultimodalCausalMoEVLM(
            vocab_size=20, dim=8, hidden=12, num_experts=2, tie_lm_head=True
        )
        res_tied = excise_modality(
            tied_model,
            prune_unused_experts=False,
            prune_vocab_ids=[18, 19],
            calibration_inputs=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        )
        assert res_tied.pruned_model is not None
        assert (
            res_tied.pruned_model.lm_head.weight.data_ptr()
            == res_tied.pruned_model.embed_tokens.weight.data_ptr()
        )
        assert res_tied.measured_text_drift is not None
        assert res_tied.measured_text_drift <= 1e-6

    def test_metamorphose_causal_to_bidirectional_all_attention_types_and_whitening(self) -> None:
        torch.manual_seed(7)
        # (A) Custom is_causal=True attention backbone + anisotropic hidden states.
        vlm = _MultimodalCausalMoEVLM(
            vocab_size=32, dim=16, hidden=24, num_experts=2, return_hidden=True
        )
        cal_ids = torch.randint(0, 32, (8, 6), dtype=torch.long)

        # Build strongly anisotropic calibration hidden states (narrow cone + 100x dominant axis).
        g = torch.Generator().manual_seed(99)
        base_noise = torch.randn(64, 16, generator=g, dtype=torch.float32)
        scales = torch.tensor([50.0] + [0.5] * 15, dtype=torch.float32)
        aniso_hidden = base_noise * scales + 10.0  # strong mean offset + 100:1 spectrum

        res = metamorphose_causal_to_bidirectional(
            vlm,
            calibration_inputs=cal_ids,
            calibration_hidden=aniso_hidden,
            pooling="mean",
            add_whitening_head=True,
            target_dim=None,
            ridge_lam=1e-4,
            eps=1e-6,
            verify_symmetry=True,
        )
        assert isinstance(res, BidirectionalMetamorphosisResult)
        enc = res.encoder_module
        assert isinstance(enc, BidirectionalEncoderModule)
        assert isinstance(enc, nn.Module)

        # Original model NOT mutated (still causal)!
        assert vlm.layers[0]["self_attn"].is_causal is True
        assert enc.backbone.layers[0]["self_attn"].is_causal is False
        assert "layers.0.self_attn" in res.unmasked_attention_layers

        # Hook-free guarantee!
        for sub in enc.modules():
            assert len(sub._forward_hooks) == 0
            assert len(sub._forward_pre_hooks) == 0

        # Bidirectional sensitivity: causal model == 0.0, bidirectional encoder > 0.0!
        assert res.bidirectional_sensitivity_before == 0.0
        assert res.bidirectional_sensitivity_after is not None
        assert res.bidirectional_sensitivity_after > 1e-4

        # Whitening strictly collapses anisotropy & raises effective rank!
        assert res.whitening_applied is True
        assert res.effective_rank_before is not None
        assert res.effective_rank_after is not None
        assert res.anisotropy_before is not None
        assert res.anisotropy_after is not None
        assert res.effective_rank_after > res.effective_rank_before
        assert res.anisotropy_after < res.anisotropy_before

        # Forward pooling shapes across pooling modes + attention_mask.
        pooled_out = enc(cal_ids)
        assert pooled_out.shape == (8, 16)
        mask = torch.ones((8, 6), dtype=torch.long)
        mask[:, -2:] = 0
        assert enc(cal_ids, attention_mask=mask).shape == (8, 16)

        # Strict JSON serialization.
        j = json.loads(json.dumps(res.to_json(), allow_nan=False))
        assert j["whitening_applied"] is True
        assert j["bidirectional_sensitivity_before"] == 0.0
        assert j["bidirectional_sensitivity_after"] > 0.0

        # (B) PCA projection target_dim < D and all pooling modes.
        for pool_mode in ("cls", "last", "max", "none"):
            res_p = metamorphose_causal_to_bidirectional(
                vlm,
                calibration_inputs=cal_ids,
                pooling=pool_mode,
                add_whitening_head=True,
                target_dim=8,
                verify_symmetry=True,
            )
            assert res_p.target_dim == 8
            out_p = res_p.encoder_module(cal_ids)
            expected_shape = (8, 6, 8) if pool_mode == "none" else (8, 8)
            assert out_p.shape == expected_shape
            assert res_p.effective_rank_after is not None
            assert res_p.anisotropy_after is not None

        # (C) PyTorch nn.MultiheadAttention causal model -> unmasked hook-free!
        mha_model = _MHACausalModel(vocab_size=24, dim=12, n_heads=2)
        mha_ids = torch.randint(0, 24, (4, 5), dtype=torch.long)
        res_mha = metamorphose_causal_to_bidirectional(
            mha_model, calibration_inputs=mha_ids, pooling="mean", verify_symmetry=True
        )
        assert "mha" in res_mha.unmasked_attention_layers
        assert res_mha.bidirectional_sensitivity_before == 0.0
        assert res_mha.bidirectional_sensitivity_after is not None
        assert res_mha.bidirectional_sensitivity_after > 1e-4
        assert res_mha.encoder_module(mha_ids).shape == (4, 12)

        # (D) Buffered causal_mask model -> unmasked hook-free!
        buf_model = _BufferedCausalMaskModel(dim=12, max_len=16)
        buf_x = torch.randn(4, 6, 12)
        res_buf = metamorphose_causal_to_bidirectional(
            buf_model, calibration_inputs=buf_x, pooling="mean", verify_symmetry=True
        )
        assert res_buf.bidirectional_sensitivity_before == 0.0
        assert res_buf.bidirectional_sensitivity_after is not None
        assert res_buf.bidirectional_sensitivity_after > 1e-4
        # Original buffer untouched!
        assert bool(buf_model.causal_mask[0, 1].item()) is False

    def test_extreme_scales_and_degenerate_inputs_never_emit_nan_json(self) -> None:
        torch.manual_seed(11)
        m = _BufferedCausalMaskModel(dim=8, max_len=8)
        # Degenerate hidden matrices: all zeros, constant, extreme 1e150, extreme 1e-150.
        for hidden in (
            torch.zeros((10, 8), dtype=torch.float64),
            torch.full((10, 8), 3.5, dtype=torch.float64),
            torch.randn((16, 8), dtype=torch.float64) * 1e150,
            torch.randn((16, 8), dtype=torch.float64) * 1e-150,
        ):
            res = metamorphose_causal_to_bidirectional(
                m,
                calibration_hidden=hidden,
                add_whitening_head=True,
                verify_symmetry=False,
            )
            serialized = json.dumps(res.to_json(), allow_nan=False)
            parsed = json.loads(serialized)
            assert parsed["whitening_applied"] is True
            assert math.isfinite(parsed["effective_rank_after"])
            assert math.isfinite(parsed["anisotropy_after"])

        # Extreme scale-safe drift check (1e200 and 1e-200).
        for scale in (1e200, 1e-200):

            class _ScaledNet(nn.Module):
                def __init__(self, s: float) -> None:
                    super().__init__()
                    self.vision_tower = nn.Linear(4, 4)
                    self.embed = nn.Linear(4, 4)
                    self.s = s

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.embed(x).to(torch.float64) * self.s

            net = _ScaledNet(scale)
            res_ex = excise_modality(
                net,
                calibration_inputs=torch.ones(2, 4),
            )
            assert res_ex.measured_text_drift == 0.0
            assert res_ex.text_preservation_ok is True
            ex_d = json.loads(json.dumps(res_ex.to_json(), allow_nan=False))
            assert ex_d["measured_text_drift"] == 0.0

    def test_end_to_end_multimodal_moe_vlm_to_bidirectional_bert_encoder(self) -> None:
        """Full moonshot pipeline: Multimodal Causal MoE VLM -> Text-Only Bidirectional Encoder."""
        torch.manual_seed(2026)
        vlm = _MultimodalCausalMoEVLM(
            vocab_size=40, dim=16, hidden=32, num_experts=4, return_hidden=True
        )
        with torch.no_grad():
            moe = vlm.layers[0]["mlp"]
            assert isinstance(moe, _MoELayer)
            moe.router.weight.zero_()
            moe.router.bias.copy_(torch.tensor([6.0, 5.0, -12.0, -12.0]))

        router_stats = {
            "layers.0.mlp": {
                "text": [420.0, 380.0, 0.0, 0.0],
                "vision": [0.0, 0.0, 450.0, 550.0],
                "audio": [0.0, 0.0, 300.0, 200.0],
            }
        }
        cal_text = torch.randint(0, 32, (12, 8), dtype=torch.long)

        # Step 1: Identify modality components.
        inv = identify_modality_components(vlm, target_modality="text", router_stats=router_stats)
        assert inv.excisable_param_fraction > 0.2
        assert inv.recommended_drop_experts == {"layers.0.mlp": (2, 3)}

        # Step 2: Excise vision, audio, multimodal bridge, dead experts, and image tokens 32..39.
        excised = excise_modality(
            vlm,
            inventory=inv,
            keep_modalities=("text",),
            prune_unused_experts=True,
            prune_vocab_ids=list(range(32, 40)),
            calibration_inputs=cal_text,
            max_text_drift=1e-5,
        )
        assert excised.pruned_model is not None
        assert excised.params_after < excised.params_before
        assert excised.text_preservation_ok is True
        assert excised.measured_text_drift is not None
        assert excised.measured_text_drift <= 1e-6

        # Step 3: Metamorphose surviving text-only causal backbone into bidirectional BERT encoder!
        meta = metamorphose_causal_to_bidirectional(
            excised.pruned_model,
            calibration_inputs=cal_text,
            pooling="mean",
            add_whitening_head=True,
            ridge_lam=1e-4,
            eps=1e-6,
            verify_symmetry=True,
        )
        bert_encoder = meta.encoder_module
        assert isinstance(bert_encoder, BidirectionalEncoderModule)
        assert isinstance(bert_encoder, nn.Module)
        assert meta.bidirectional_sensitivity_before == 0.0
        assert meta.bidirectional_sensitivity_after is not None
        assert meta.bidirectional_sensitivity_after > 1e-4
        assert meta.effective_rank_before is not None
        assert meta.effective_rank_after is not None
        assert meta.anisotropy_before is not None
        assert meta.anisotropy_after is not None
        assert meta.effective_rank_after >= meta.effective_rank_before
        assert meta.anisotropy_after <= meta.anisotropy_before

        # Final BERT-style sentence embeddings are clean, finite, and strictly smaller than VLM.
        embs = bert_encoder(cal_text)
        assert embs.shape == (12, 16)
        assert bool(torch.isfinite(embs).all())
        inv_j = json.loads(json.dumps(inv.to_json(), allow_nan=False))
        exc_j = json.loads(json.dumps(excised.to_json(), allow_nan=False))
        met_j = json.loads(json.dumps(meta.to_json(), allow_nan=False))
        assert inv_j["target_modality"] == "text"
        assert exc_j["text_preservation_ok"] is True
        assert met_j["whitening_applied"] is True

    # -----------------------------------------------------------------------
    # Regression tests: numerical stability, invariants, edge cases, pickling
    # -----------------------------------------------------------------------

    def test_constant_non_dyadic_calibration_hidden_no_ulp_blowup(self) -> None:
        """Constant non-dyadic & extreme hidden states must yield exact identity projection."""
        torch.manual_seed(0)
        m = _BufferedCausalMaskModel(dim=8, max_len=8)
        near_const = torch.full((10, 8), 0.1, dtype=torch.float64)
        near_const[0, 0] += 1e-17

        for val_tensor in (
            torch.full((10, 8), 0.1, dtype=torch.float64),
            torch.full((10, 8), 0.1 * 1e-300, dtype=torch.float64),
            torch.full((10, 8), 1e-308, dtype=torch.float64),
            torch.full((10, 8), 1e308, dtype=torch.float64),
            near_const,
        ):
            res = metamorphose_causal_to_bidirectional(
                m,
                calibration_hidden=val_tensor,
                add_whitening_head=True,
                verify_symmetry=False,
            )
            head = res.encoder_module.whitening_head
            assert head is not None
            assert res.effective_rank_before == 1.0
            assert res.effective_rank_after == 1.0
            assert res.anisotropy_after == 0.0
            assert bool(torch.isfinite(head.weight).all())
            assert bool(torch.isfinite(head.bias).all())
            eye_expected = torch.eye(8, dtype=head.weight.dtype)
            assert torch.equal(head.weight, eye_expected)
            centered_out = head(val_tensor.to(dtype=head.weight.dtype))
            assert bool(torch.isfinite(centered_out).all())
            assert float(centered_out.abs().max().item()) <= 1e-6

        # Also verify PCA rectangular target_dim < D on constant non-dyadic input.
        res_rect = metamorphose_causal_to_bidirectional(
            m,
            calibration_hidden=torch.full((10, 8), 0.1, dtype=torch.float64),
            add_whitening_head=True,
            target_dim=4,
            verify_symmetry=False,
        )
        head_rect = res_rect.encoder_module.whitening_head
        assert head_rect is not None
        assert res_rect.effective_rank_before == 1.0
        assert res_rect.effective_rank_after == 1.0
        assert res_rect.anisotropy_after == 0.0
        assert torch.equal(head_rect.weight, torch.eye(4, 8, dtype=head_rect.weight.dtype))

    def test_whitening_head_float64_fallback_on_extreme_scale_underflow(self) -> None:
        """Extreme-scale calibration_hidden must trigger float64 fallback instead of zeroing W."""
        torch.manual_seed(3)
        m = _BufferedCausalMaskModel(dim=8, max_len=8)
        base = torch.randn((32, 8), dtype=torch.float64)

        for scale in (1e150, 1e300, 1e-150):
            hidden = base * scale
            res = metamorphose_causal_to_bidirectional(
                m,
                calibration_hidden=hidden,
                add_whitening_head=True,
                ridge_lam=1e-4,
                eps=1e-6,
                verify_symmetry=False,
            )
            head = res.encoder_module.whitening_head
            assert head is not None
            assert head.weight.dtype == torch.float64
            assert head.bias.dtype == torch.float64
            assert bool(torch.isfinite(head.weight).all())
            assert bool(torch.isfinite(head.bias).all())
            assert float(head.weight.abs().max().item()) > 0.0
            # Applying the fitted head directly to hidden must not produce a dead all-zero output.
            with torch.no_grad():
                whitened = head(hidden)
            assert bool(torch.isfinite(whitened).all())
            assert float(whitened.abs().max().item()) > 0.0
            # Calling encoder_module on float32 inputs aligns hidden dtype to float64 head cleanly.
            with torch.no_grad():
                enc_out = res.encoder_module(torch.randn(2, 4, 8, dtype=torch.float32))
            assert enc_out.dtype == torch.float64
            assert bool(torch.isfinite(enc_out).all())

        # Constant 1e-308 triggers float64 fallback via tiny bias underflow guard.
        res_tiny = metamorphose_causal_to_bidirectional(
            m,
            calibration_hidden=torch.full((10, 8), 1e-308, dtype=torch.float64),
            add_whitening_head=True,
            verify_symmetry=False,
        )
        head_tiny = res_tiny.encoder_module.whitening_head
        assert head_tiny is not None
        assert head_tiny.weight.dtype == torch.float64
        assert head_tiny.bias.dtype == torch.float64
        assert float(head_tiny.bias.abs().max().item()) == pytest.approx(1e-308)

    def test_moe_at_least_one_survivor_invariant_all_paths(self, tmp_path: Path) -> None:
        """At least 1 expert per MoE layer survives across router_stats, activations, Donor, nn."""
        torch.manual_seed(5)
        model = _MultimodalCausalMoEVLM(vocab_size=24, dim=8, hidden=12, num_experts=4)
        st_path = _save_st(
            tmp_path / "moe_survivor.safetensors",
            {k: v.detach().cpu() for k, v in model.state_dict().items()},
        )

        # (a) router_stats where ALL experts have zero target mass -> lowest index (0) survives.
        all_zero_stats = {
            "layers.0.mlp": {
                "text": [0.0, 0.0, 0.0, 0.0],
                "vision": [10.0, 20.0, 30.0, 40.0],
            }
        }
        inv_zero = identify_modality_components(model, router_stats=all_zero_stats)
        assert inv_zero.recommended_drop_experts == {"layers.0.mlp": (1, 2, 3)}
        # Auto-identified excision succeeds on BOTH nn.Module and Donor with 1 surviving expert!
        res_mod = excise_modality(model, router_stats=all_zero_stats)
        assert res_mod.pruned_model is not None
        assert len(res_mod.pruned_model.layers[0]["mlp"].experts) == 1
        assert res_mod.pruned_model.layers[0]["mlp"].router.out_features == 1
        with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
            res_donor = excise_modality(donor, router_stats=all_zero_stats)
            assert res_donor.compression_plan is not None
            assert isinstance(
                res_donor.compression_plan.assignments["layers.0.mlp.experts.0.up_proj.weight"],
                Keep,
            )
            assert isinstance(
                res_donor.compression_plan.assignments["layers.0.mlp.experts.1.up_proj.weight"],
                Drop,
            )

        # Tie-break by highest target_share, then highest raw target count, then lowest index.
        inv_share = identify_modality_components(
            model,
            router_stats={
                "layers.0.mlp": {
                    "text": [1.0, 3.0, 2.0, 0.5],
                    "vision": [100.0, 100.0, 100.0, 100.0],
                }
            },
            expert_text_mass_threshold=0.95,
        )
        assert inv_share.recommended_drop_experts == {"layers.0.mlp": (0, 2, 3)}

        inv_raw = identify_modality_components(
            {
                "layers.0.mlp.experts.0.w": ((4, 4), 64),
                "layers.0.mlp.experts.1.w": ((4, 4), 64),
            },
            router_stats={
                "layers.0.mlp": {
                    "text": [1.0, 2.0],
                    "vision": [10.0, 20.0],
                }
            },
            expert_text_mass_threshold=0.95,
        )
        assert inv_raw.recommended_drop_experts == {"layers.0.mlp": (0,)}

        # Single-expert layer never recommends dropping its sole expert.
        inv_single = identify_modality_components(
            {"layers.0.mlp.experts.0.w": ((4, 4), 64)},
            router_stats={"layers.0.mlp": {"text": [0.0], "vision": [100.0]}},
        )
        assert dict(inv_single.recommended_drop_experts) == {}

        # (b) modality_activations marking ALL experts excisable -> highest target activation kept.
        inv_act_all = identify_modality_components(
            model,
            modality_activations={
                "layers.0.mlp.experts.0": {"text": 0.0, "vision": 100.0},
                "layers.0.mlp.experts.1": {"text": 0.0, "vision": 100.0},
                "layers.0.mlp.experts.2": {"text": 0.2, "vision": 100.0},
                "layers.0.mlp.experts.3": {"text": 0.1, "vision": 100.0},
            },
            expert_text_mass_threshold=0.05,
        )
        assert inv_act_all.recommended_drop_experts == {"layers.0.mlp": (0, 1, 3)}
        by_n = {c.name: c for c in inv_act_all.components}
        assert by_n["layers.0.mlp.experts.2.up_proj.weight"].excisable is False
        assert by_n["layers.0.mlp.experts.0.up_proj.weight"].excisable is True
        res_act_mod = excise_modality(model, inventory=inv_act_all)
        assert res_act_mod.pruned_model is not None
        assert len(res_act_mod.pruned_model.layers[0]["mlp"].experts) == 1
        assert res_act_mod.pruned_model.layers[0]["mlp"].router.out_features == 1

        # (c) Hand-crafted ModalityInventory trying to drop ALL 4 experts raises DonorError
        # consistently on BOTH Donor (Path A) and nn.Module (Path B)!
        bad_comps = tuple(
            ModalityComponent(
                name=c.name,
                modality=c.modality,
                param_count=c.param_count,
                nbytes=c.nbytes,
                confidence=c.confidence,
                evidence=c.evidence,
                expert_index=c.expert_index,
                excisable=(c.modality == "moe_expert" or c.excisable),
            )
            for c in inv_zero.components
        )
        bad_inv = ModalityInventory(
            target_modality="text",
            components=bad_comps,
            params_by_modality=inv_zero.params_by_modality,
            bytes_by_modality=inv_zero.bytes_by_modality,
            total_params=inv_zero.total_params,
            total_bytes=inv_zero.total_bytes,
            excisable_params=sum(c.param_count for c in bad_comps if c.excisable),
            excisable_bytes=sum(c.nbytes for c in bad_comps if c.excisable),
            excisable_param_fraction=0.5,
            excisable_byte_fraction=0.5,
            recommended_drop_names=tuple(c.name for c in bad_comps if c.excisable),
            recommended_drop_experts={"layers.0.mlp": (0, 1, 2, 3)},
        )
        with pytest.raises(DonorError, match="at least 1 must survive") as ei_b:
            excise_modality(model, inventory=bad_inv)
        assert ei_b.value.code == "donor.invalid"
        with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
            with pytest.raises(DonorError, match="at least 1 must survive") as ei_a:
                excise_modality(donor, inventory=bad_inv)
            assert ei_a.value.code == "donor.invalid"

    def test_perturb_last_token_auxiliary_embedding_f_embedding_and_empty(self) -> None:
        """_perturb_last_token handles 1-entry aux embeddings, F.embedding, t_max==0, and empty."""
        torch.manual_seed(17)
        # 1. Model with 1-entry auxiliary nn.Embedding alongside vocab nn.Embedding(32, 8).
        aux_model = _AuxEmbeddingCausalModel(vocab_size=32, dim=8)
        aux_ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.long)
        res_aux = metamorphose_causal_to_bidirectional(
            aux_model, calibration_inputs=aux_ids, verify_symmetry=True
        )
        assert res_aux.bidirectional_sensitivity_before == 0.0
        assert res_aux.bidirectional_sensitivity_after is not None
        assert res_aux.bidirectional_sensitivity_after > 1e-4

        # 2. Model using F.embedding with NO nn.Embedding and token == vocab_size - 1 (7).
        f_model = _FEmbeddingCausalModel(vocab_size=8, dim=8)
        f_ids = torch.tensor([[0, 2, 4, 7], [1, 3, 5, 7]], dtype=torch.long)
        res_f = metamorphose_causal_to_bidirectional(
            f_model, calibration_inputs=f_ids, verify_symmetry=True
        )
        assert res_f.bidirectional_sensitivity_before == 0.0
        assert res_f.bidirectional_sensitivity_after is not None
        assert res_f.bidirectional_sensitivity_after > 1e-4

        # 3. F.embedding with vocab_size=1 and all-zero input (t_max == 0): graceful, no IndexError.
        f1_model = _FEmbeddingCausalModel(vocab_size=1, dim=8)
        f1_ids = torch.zeros((2, 4), dtype=torch.long)
        res_f1 = metamorphose_causal_to_bidirectional(
            f1_model, calibration_inputs=f1_ids, verify_symmetry=True
        )
        assert res_f1.bidirectional_sensitivity_before is None
        assert res_f1.bidirectional_sensitivity_after is None

        # 4. Empty tensor (numel == 0) returns None cleanly without raising from t.max().
        empty_ids = torch.empty((0, 4), dtype=torch.long)
        assert surgery_mod._perturb_last_token(empty_ids, aux_model, torch) is None

    def test_remap_token_ids_preserves_attention_mask_and_metadata(self) -> None:
        """_remap_token_ids remaps only token-ID keys (Mapping) and index 0 (tuple/list)."""
        torch.manual_seed(21)
        model = _DictInputVocabModel(vocab_size=16, dim=8)
        ids = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.long)
        tok_type = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 0]], dtype=torch.long)
        pos_ids = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long)

        # Prune tokens 0 and 1! Previously remapping attention_mask/token_type_ids/position_ids
        # crashed with "contains token IDs that were pruned" or corrupted those masks.
        dict_inputs = {
            "input_ids": ids,
            "attention_mask": mask,
            "token_type_ids": tok_type,
            "position_ids": pos_ids,
        }
        res_dict = excise_modality(
            model,
            prune_vocab_ids=[0, 1],
            calibration_inputs=dict_inputs,
            max_text_drift=1e-5,
        )
        assert res_dict.measured_text_drift is not None
        assert res_dict.measured_text_drift <= 1e-6
        assert res_dict.text_preservation_ok is True

        # Tuple inputs: index 0 remapped, index 1 (attention_mask) untouched.
        res_tup = excise_modality(
            model,
            prune_vocab_ids=[0, 1],
            calibration_inputs=(ids, mask),
            max_text_drift=1e-5,
        )
        assert res_tup.measured_text_drift is not None
        assert res_tup.measured_text_drift <= 1e-6
        assert res_tup.text_preservation_ok is True

        # Direct verification on Mapping and list/tuple.
        keep_ids = list(range(2, 16))
        remapped_d = surgery_mod._remap_token_ids(dict_inputs, keep_ids, 16, torch)
        assert torch.equal(remapped_d["input_ids"], ids - 2)
        assert torch.equal(remapped_d["attention_mask"], mask)
        assert torch.equal(remapped_d["token_type_ids"], tok_type)
        assert torch.equal(remapped_d["position_ids"], pos_ids)
        remapped_l = surgery_mod._remap_token_ids([ids, mask], keep_ids, 16, torch)
        assert torch.equal(remapped_l[0], ids - 2)
        assert torch.equal(remapped_l[1], mask)

    def test_pooling_all_zero_attention_mask_rows_no_nan(self) -> None:
        """All-zero attention_mask rows emit exact 0.0 (zero NaN/inf) across all pooling modes."""
        torch.manual_seed(29)
        m = _BufferedCausalMaskModel(dim=8, max_len=8)
        x = torch.randn(3, 5, 8)
        mask = torch.tensor(
            [
                [1, 1, 1, 0, 0],  # right-padded
                [0, 0, 0, 0, 0],  # completely masked
                [0, 0, 1, 1, 0],  # left+right padded
            ],
            dtype=torch.long,
        )
        for pool in ("max", "mean", "last", "cls"):
            res = metamorphose_causal_to_bidirectional(
                m,
                calibration_inputs=x,
                pooling=pool,
                add_whitening_head=True,
                verify_symmetry=False,
            )
            # Raw pooled (before whitening) must have exact 0.0 on the all-zero masked row.
            with torch.no_grad():
                tok = res.encoder_module.encode_tokens(x)
                pooled = surgery_mod._pool_sequence(tok, pool, mask, torch)
            assert bool(torch.isfinite(pooled).all())
            assert torch.equal(pooled[1], torch.zeros(8, dtype=pooled.dtype))
            if pool == "last":
                # Row 2's actual last unmasked token is index 3 (not sum-1 = 1!).
                assert torch.equal(pooled[2], tok[2, 3])
            # Full forward (with whitening head) must remain 100% finite (no inf-inf NaN!).
            with torch.no_grad():
                out = res.encoder_module(x, attention_mask=mask)
            assert out.shape == (3, 8)
            assert bool(torch.isfinite(out).all())

            # Empty sequence T == 0 must not crash or emit NaN.
            empty_tok = torch.empty((2, 0, 8), dtype=torch.float32)
            pooled_empty = surgery_mod._pool_sequence(empty_tok, pool, None, torch)
            assert pooled_empty.shape == (2, 8)
            assert torch.equal(pooled_empty, torch.zeros((2, 8), dtype=torch.float32))

    def test_transformer_encoder_and_decoder_layer_fastpath_and_train_mode_restoration(
        self,
    ) -> None:
        """nn.TransformerEncoderLayer C++ fastpath & DecoderLayer unmask in eval & train modes,
        and encoder_module / backbone / whitening_head restore uniform training mode."""
        torch.manual_seed(37)
        cal_ids = torch.randint(0, 32, (4, 6), dtype=torch.long)

        for model_cls in (_TransformerEncoderCausalModel, _TransformerDecoderCausalModel):
            for start_train in (False, True):
                model = model_cls(vocab_size=32, dim=16, nhead=2)
                model.train(start_train)
                res = metamorphose_causal_to_bidirectional(
                    model,
                    calibration_inputs=cal_ids,
                    pooling="mean",
                    add_whitening_head=True,
                    verify_symmetry=True,
                )
                assert res.bidirectional_sensitivity_before == 0.0
                assert res.bidirectional_sensitivity_after is not None
                assert res.bidirectional_sensitivity_after > 1e-4

                enc = res.encoder_module
                assert model.training is start_train
                assert enc.training is start_train
                assert enc.backbone.training is start_train
                assert enc.whitening_head is not None
                assert enc.whitening_head.training is start_train

                # Verify bidirectional sensitivity holds in BOTH eval() and train() modes directly!
                pert_ids = cal_ids.clone()
                pert_ids[:, -1] = (pert_ids[:, -1] + 1) % 32
                for mode in (False, True):
                    enc.train(mode)
                    with torch.no_grad():
                        z0 = enc.encode_tokens(cal_ids)
                        z1 = enc.encode_tokens(pert_ids)
                    diff = float((z0[:, 0] - z1[:, 0]).abs().max().item())
                    assert diff > 1e-4, f"{model_cls.__name__} stayed causal in train={mode}"

                # Hook-free guarantee!
                for sub in enc.modules():
                    assert len(sub._forward_hooks) == 0
                    assert len(sub._forward_pre_hooks) == 0

    def test_tied_parameter_aliases_out_of_range_experts_and_donor_vocab_refusal(
        self, tmp_path: Path
    ) -> None:
        """Verify tied alias drops, out-of-range expert checks, activation key normalization,
        and Donor prune_vocab_ids refusal."""
        torch.manual_seed(41)

        # (1a) Tied embed_tokens + lm_head both classified as 'text'; keeping only 'vision'
        # must excise BOTH aliases and actually free the tied tensor!
        tied_vlm = _MultimodalCausalMoEVLM(
            vocab_size=24, dim=8, hidden=12, num_experts=2, tie_lm_head=True
        )
        emb_numel = tied_vlm.embed_tokens.weight.numel()
        res_vis = excise_modality(
            tied_vlm,
            keep_modalities=("vision",),
            target_modality="vision",
            prune_unused_experts=False,
        )
        assert res_vis.pruned_model is not None
        assert res_vis.pruned_model.embed_tokens is None
        assert res_vis.pruned_model.lm_head is None
        assert "embed_tokens.weight" in res_vis.dropped_names
        assert "lm_head.weight" in res_vis.dropped_names
        assert res_vis.params_before - res_vis.params_after >= emb_numel

        # (1b) Weight tied between a KEPT modality ('text') and a DROPPED modality
        # ('multimodal_bridge') must NEVER destroy the kept modality's tensor in either order!
        for bridge_first in (False, True):

            class _MixedTied(nn.Module):
                def __init__(self, bf: bool) -> None:
                    super().__init__()
                    shared_w = nn.Parameter(torch.randn(8, 8))
                    if bf:
                        self.mm_projector = nn.Linear(8, 8, bias=False)
                        self.text_encoder = nn.Linear(8, 8, bias=False)
                    else:
                        self.text_encoder = nn.Linear(8, 8, bias=False)
                        self.mm_projector = nn.Linear(8, 8, bias=False)
                    self.mm_projector.weight = shared_w
                    self.text_encoder.weight = shared_w

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    return self.text_encoder(x)

            mt = _MixedTied(bridge_first)
            orig_w = mt.text_encoder.weight.detach().clone()
            res_mt = excise_modality(
                mt,
                keep_modalities=("text",),
                target_modality="text",
                calibration_inputs=torch.randn(2, 8),
            )
            assert res_mt.pruned_model is not None
            assert res_mt.pruned_model.mm_projector is None
            assert res_mt.pruned_model.text_encoder is not None
            assert torch.equal(res_mt.pruned_model.text_encoder.weight, orig_w)
            assert res_mt.measured_text_drift == 0.0
            assert res_mt.text_preservation_ok is True

        # (2a) Out-of-range dropped_experts raises DonorError(code="donor.shape_mismatch") on
        # BOTH nn.Module and Donor (never silently leaving experts untouched).
        vlm4 = _MultimodalCausalMoEVLM(vocab_size=24, dim=8, hidden=12, num_experts=4)
        st_path = _save_st(
            tmp_path / "moe_oor.safetensors",
            {k: v.detach().cpu() for k, v in vlm4.state_dict().items()},
        )
        oor_stats = {
            "layers.0.mlp": {
                "text": [100.0, 100.0, 100.0, 100.0, 0.0, 0.0],
                "vision": [0.0, 0.0, 0.0, 0.0, 100.0, 100.0],
            }
        }
        with pytest.raises(DonorError, match="does not match") as ei_m:
            excise_modality(vlm4, router_stats=oor_stats)
        assert ei_m.value.code == "donor.shape_mismatch"
        with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
            with pytest.raises(DonorError, match="does not match") as ei_d:
                excise_modality(donor, router_stats=oor_stats)
            assert ei_d.value.code == "donor.shape_mismatch"

        # Pre-built inventory with out-of-range dropped_experts is also rejected on both paths.
        base_inv = identify_modality_components(vlm4)
        oor_inv = ModalityInventory(
            target_modality="text",
            components=base_inv.components,
            params_by_modality=base_inv.params_by_modality,
            bytes_by_modality=base_inv.bytes_by_modality,
            total_params=base_inv.total_params,
            total_bytes=base_inv.total_bytes,
            excisable_params=base_inv.excisable_params,
            excisable_bytes=base_inv.excisable_bytes,
            excisable_param_fraction=base_inv.excisable_param_fraction,
            excisable_byte_fraction=base_inv.excisable_byte_fraction,
            recommended_drop_names=base_inv.recommended_drop_names,
            recommended_drop_experts={"layers.0.mlp": (4, 5)},
        )
        with pytest.raises(DonorError, match="out of range") as ei_inv_m:
            excise_modality(vlm4, inventory=oor_inv)
        assert ei_inv_m.value.code == "donor.shape_mismatch"
        with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
            with pytest.raises(DonorError, match="out of range") as ei_inv_d:
                excise_modality(donor, inventory=oor_inv)
            assert ei_inv_d.value.code == "donor.shape_mismatch"

        # (2b) modality_activations with '...experts.<idx>' keys normalizes to parent MoE path
        # and physically excises the experts & slices the paired router!
        inv_exp_act = identify_modality_components(
            vlm4,
            modality_activations={
                "layers.0.mlp.experts.2": {"text": 0.0, "vision": 50.0},
                "layers.0.mlp.experts.3": {"text": 0.0, "vision": 60.0},
            },
        )
        assert inv_exp_act.recommended_drop_experts == {"layers.0.mlp": (2, 3)}
        res_exp_act = excise_modality(vlm4, inventory=inv_exp_act)
        assert res_exp_act.pruned_model is not None
        assert len(res_exp_act.pruned_model.layers[0]["mlp"].experts) == 2
        assert res_exp_act.pruned_model.layers[0]["mlp"].router.out_features == 2

        # (3) prune_vocab_ids on Path A (Donor) raises DonorError(code="donor.invalid").
        with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
            with pytest.raises(DonorError, match="prune_vocab_ids") as ei_v:
                excise_modality(donor, prune_vocab_ids=[20, 21])
            assert ei_v.value.code == "donor.invalid"

    def test_dequantize_mxfp_out_dtype_allowlist(self) -> None:
        """dequantize_mxfp_block restricts out_dtype strictly to fp16/bf16/fp32/fp64."""
        q = torch.tensor([[1.0, -2.0, 0.5, 4.0]], dtype=torch.float8_e4m3fn)
        s = torch.tensor([[127]], dtype=torch.uint8)
        for ok_dt in (None, torch.float16, torch.bfloat16, torch.float32, torch.float64):
            out = dequantize_mxfp_block(q, s, block_size=4, format="mxfp8_e4m3", out_dtype=ok_dt)
            assert out.dtype == (torch.float32 if ok_dt is None else ok_dt)

        bad_dtypes: list[Any] = [
            torch.int32,
            torch.uint8,
            torch.bool,
            torch.complex64,
            torch.float8_e4m3fn,
            torch.float8_e5m2,
        ]
        for attr in ("float8_e8m0fnu", "float4_e2m1fn_x2"):
            dt = getattr(torch, attr, None)
            if dt is not None:
                bad_dtypes.append(dt)
        for bad_dt in bad_dtypes:
            with pytest.raises(DonorError, match="out_dtype") as ei:
                dequantize_mxfp_block(q, s, block_size=4, format="mxfp8_e4m3", out_dtype=bad_dt)
            assert ei.value.code == "donor.invalid"

    def test_f4_odd_last_dim_preserves_raw_shape_and_no_alias_collision(
        self, tmp_path: Path
    ) -> None:
        """Odd-last-dim F4 tensors preserve raw_shape and never falsely alias distinct shapes."""
        payload = b"\x12\x34\x56"
        p = _write_raw_safetensors(
            tmp_path / "f4_shape_collision.safetensors",
            [
                ("a_2x3", "F4", [2, 3], payload),
                ("a_2x3_dup", "F4", [2, 3], payload),
                ("b_6", "F4", [6], payload),
                ("normal_f32", "F32", [2], b"\x00" * 8),
            ],
        )
        with open_donor(p, budget_bytes=1024 * 1024) as d:
            assert d.info("a_2x3").shape == (3,)
            assert d.info("a_2x3").raw_shape == (2, 3)
            assert d.info("b_6").shape == (3,)
            assert d.info("b_6").raw_shape == (6,)
            assert d.info("normal_f32").raw_shape is None

            # Distinct logical shapes -> distinct tensor digests!
            assert d._stream_tensor_digest("a_2x3") != d._stream_tensor_digest("b_6")
            assert d._stream_tensor_digest("a_2x3") == d._stream_tensor_digest("a_2x3_dup")

            # Aliases group matching [2, 3] copies together and NEVER collide [2, 3] with [6]!
            aliases = d.aliases()
            member_sets = [g.members for g in aliases.groups]
            assert ("a_2x3", "a_2x3_dup") in member_sets
            assert not any("b_6" in m for m in member_sets)

    def test_bidirectional_encoder_picklable_in_fresh_subprocess_and_neutral_names(
        self, tmp_path: Path
    ) -> None:
        """All lazy bidirectional wrapper classes pickle cleanly (including fresh subprocess),
        neutral 'vision_memory' classifies as bridge, and surgery.py loads with torch=None."""
        # 1. Neutral bridge name 'vision_memory' classifies as multimodal_bridge.
        inv = identify_modality_components({"vision_memory.weight": ((8, 8), 256)})
        assert inv.components[0].modality == "multimodal_bridge"
        assert inv.components[0].excisable is True

        # 2. In-process pickle round-trip across MHA, TransformerEncoderLayer, DecoderLayer.
        torch.manual_seed(55)
        ids = torch.randint(0, 24, (3, 5), dtype=torch.long)
        for model in (
            _MHACausalModel(vocab_size=24, dim=12, n_heads=2),
            _TransformerEncoderCausalModel(vocab_size=24, dim=12, nhead=2),
            _TransformerDecoderCausalModel(vocab_size=24, dim=12, nhead=2),
        ):
            model.eval()
            res = metamorphose_causal_to_bidirectional(
                model, calibration_inputs=ids, pooling="mean", add_whitening_head=True
            )
            blob = pickle.dumps(res.encoder_module)
            restored = pickle.loads(blob)
            assert isinstance(restored, BidirectionalEncoderModule)
            assert isinstance(restored, nn.Module)
            with torch.no_grad():
                assert torch.equal(res.encoder_module(ids), restored(ids))

        # 3. Fresh-subprocess unpickling (tests module-level __getattr__ lazy class reconstruction
        # on TransformerEncoderLayer, TransformerDecoderLayer, and MultiheadAttention).
        enc_layer = nn.TransformerEncoderLayer(
            d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True
        ).eval()
        dec_layer = nn.TransformerDecoderLayer(
            d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True
        ).eval()
        x = torch.randn(2, 4, 8)
        res_el = metamorphose_causal_to_bidirectional(
            enc_layer, calibration_hidden=torch.randn(12, 8), verify_symmetry=False
        )
        res_dl = metamorphose_causal_to_bidirectional(
            dec_layer, calibration_hidden=torch.randn(12, 8), verify_symmetry=False
        )
        pkl_path = tmp_path / "encoders.pkl"
        with torch.no_grad():
            expected_el = res_el.encoder_module(x)
            expected_dl = res_dl.encoder_module((x, x))
        pkl_path.write_bytes(
            pickle.dumps(
                (res_el.encoder_module, res_dl.encoder_module, x, expected_el, expected_dl)
            )
        )

        unpickle_script = f"""
import pickle, torch
from arah.donor.surgery import BidirectionalEncoderModule
enc_l, dec_l, x, exp_el, exp_dl = pickle.loads(open({str(pkl_path)!r}, "rb").read())
assert isinstance(enc_l, BidirectionalEncoderModule)
assert isinstance(dec_l, BidirectionalEncoderModule)
with torch.no_grad():
    y1 = enc_l(x)
    y2 = dec_l((x, x))
assert torch.equal(y1, exp_el)
assert torch.equal(y2, exp_dl)
print("UNPICKLE_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", unpickle_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert proc.stdout.strip() == "UNPICKLE_OK"
        assert expected_el.shape == (2, 8)
        assert expected_dl.shape == (2, 8)

        # 4. Standalone load of surgery.py with torch=None and fcntl=None succeeds cleanly!
        assert surgery_mod.__file__ is not None
        errors_path = Path(surgery_mod.__file__).resolve().parents[1] / "errors.py"
        no_torch_script = f"""
import importlib.util, sys, types
sys.modules["torch"] = None
sys.modules["fcntl"] = None
pkg = types.ModuleType("arah")
pkg.__path__ = []
sys.modules["arah"] = pkg
err_spec = importlib.util.spec_from_file_location("arah.errors", {str(errors_path)!r})
assert err_spec is not None and err_spec.loader is not None
err_mod = importlib.util.module_from_spec(err_spec)
sys.modules["arah.errors"] = err_mod
err_spec.loader.exec_module(err_mod)
spec = importlib.util.spec_from_file_location("_surgery_standalone", {surgery_mod.__file__!r})
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
assert sys.modules["torch"] is None
inv = mod.identify_modality_components({{"vision_memory.weight": ((4, 4), 64)}})
assert inv.components[0].modality == "multimodal_bridge"
print("ZERO_TORCH_OK")
"""
        proc_nt = subprocess.run(
            [sys.executable, "-c", no_torch_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_nt.returncode == 0, f"stdout={proc_nt.stdout}\nstderr={proc_nt.stderr}"
        assert proc_nt.stdout.strip() == "ZERO_TORCH_OK"

    def test_moe_key_normalization_and_physical_deduplication(self, tmp_path: Path) -> None:
        """Normalized MoE router_stats keys, survivor consistency, and Stage 2 deduplication."""
        torch.manual_seed(61)
        model4 = _MultimodalCausalMoEVLM(vocab_size=24, dim=8, hidden=12, num_experts=4)
        orig_moe = model4.layers[0]["mlp"]
        assert isinstance(orig_moe, _MoELayer)

        # 1. router_stats keyed with '.experts' suffix on 4-expert model must drop ONLY expert 1,
        # preserving exact [e0, e2, e3] and router rows [0, 2, 3].
        stats_suffix = {
            "layers.0.mlp.experts": {
                "text": [10.0, 0.0, 10.0, 10.0],
                "vision": [0.0, 10.0, 0.0, 0.0],
            }
        }
        inv4 = identify_modality_components(model4, router_stats=stats_suffix)
        assert dict(inv4.recommended_drop_experts) == {"layers.0.mlp": (1,)}
        res4 = excise_modality(model4, inventory=inv4)
        assert res4.pruned_model is not None
        pruned_moe4 = res4.pruned_model.layers[0]["mlp"]
        assert len(pruned_moe4.experts) == 3
        assert pruned_moe4.router.out_features == 3
        for new_i, old_i in enumerate((0, 2, 3)):
            assert torch.equal(
                pruned_moe4.experts[new_i].up_proj.weight,
                orig_moe.experts[old_i].up_proj.weight,
            )
            assert torch.equal(
                pruned_moe4.router.weight[new_i],
                orig_moe.router.weight[old_i],
            )

        # 2. Combined router_stats('.experts') + modality_activations dropping remaining expert on
        # a 2-expert model retains 1 survivor and excises cleanly.
        model2 = _MultimodalCausalMoEVLM(vocab_size=24, dim=8, hidden=12, num_experts=2)
        inv2 = identify_modality_components(
            model2,
            router_stats={
                "layers.0.mlp.experts": {
                    "text": [0.0, 10.0],
                    "vision": [10.0, 0.0],
                }
            },
            modality_activations={"layers.0.mlp.experts.1": {"text": 0.0, "vision": 10.0}},
        )
        assert dict(inv2.recommended_drop_experts) == {"layers.0.mlp": (0,)}
        res2 = excise_modality(model2, inventory=inv2)
        assert res2.pruned_model is not None
        assert len(res2.pruned_model.layers[0]["mlp"].experts) == 1
        assert res2.pruned_model.layers[0]["mlp"].router.out_features == 1

        # 3. Duplicate router_stats keys normalizing to the same canonical MoE key raise invalid.
        with pytest.raises(DonorError, match="duplicate router_stats") as ei_dup:
            identify_modality_components(
                model4,
                router_stats={
                    "layers.0.mlp": {
                        "text": [10.0, 0.0, 10.0, 10.0],
                        "vision": [0.0, 10.0, 0.0, 0.0],
                    },
                    "layers.0.mlp.experts": {
                        "text": [10.0, 10.0, 0.0, 10.0],
                        "vision": [0.0, 0.0, 10.0, 0.0],
                    },
                },
            )
        assert ei_dup.value.code == "donor.invalid"

        # 4. Pre-built inventory with aliasing keys in recommended_drop_experts:
        # (a) equivalent suffix keys normalize & union without double-slicing.
        base_inv = identify_modality_components(model4)
        alias_suffix_inv = ModalityInventory(
            target_modality="text",
            components=base_inv.components,
            params_by_modality=base_inv.params_by_modality,
            bytes_by_modality=base_inv.bytes_by_modality,
            total_params=base_inv.total_params,
            total_bytes=base_inv.total_bytes,
            excisable_params=base_inv.excisable_params,
            excisable_bytes=base_inv.excisable_bytes,
            excisable_param_fraction=base_inv.excisable_param_fraction,
            excisable_byte_fraction=base_inv.excisable_byte_fraction,
            recommended_drop_names=base_inv.recommended_drop_names,
            recommended_drop_experts={
                "layers.0.mlp": (1,),
                "layers.0.mlp.experts": (1,),
            },
        )
        res_as = excise_modality(model4, inventory=alias_suffix_inv)
        assert res_as.pruned_model is not None
        assert dict(res_as.dropped_experts) == {"layers.0.mlp": (1,)}
        assert len(res_as.pruned_model.layers[0]["mlp"].experts) == 3
        assert torch.equal(
            res_as.pruned_model.layers[0]["mlp"].experts[1].up_proj.weight,
            orig_moe.experts[2].up_proj.weight,
        )

        # (b) parent + child aliasing keys ('layers.0' + 'layers.0.mlp') merge by physical target
        # identity before slicing so indices never shift between keys.
        alias_parent_inv = ModalityInventory(
            target_modality="text",
            components=base_inv.components,
            params_by_modality=base_inv.params_by_modality,
            bytes_by_modality=base_inv.bytes_by_modality,
            total_params=base_inv.total_params,
            total_bytes=base_inv.total_bytes,
            excisable_params=base_inv.excisable_params,
            excisable_bytes=base_inv.excisable_bytes,
            excisable_param_fraction=base_inv.excisable_param_fraction,
            excisable_byte_fraction=base_inv.excisable_byte_fraction,
            recommended_drop_names=base_inv.recommended_drop_names,
            recommended_drop_experts={
                "layers.0": (1,),
                "layers.0.mlp": (2,),
            },
        )
        res_ap = excise_modality(model4, inventory=alias_parent_inv)
        assert res_ap.pruned_model is not None
        ap_moe = res_ap.pruned_model.layers[0]["mlp"]
        assert len(ap_moe.experts) == 2
        assert ap_moe.router.out_features == 2
        assert torch.equal(ap_moe.experts[0].up_proj.weight, orig_moe.experts[0].up_proj.weight)
        assert torch.equal(ap_moe.experts[1].up_proj.weight, orig_moe.experts[3].up_proj.weight)
        assert torch.equal(ap_moe.router.weight[0], orig_moe.router.weight[0])
        assert torch.equal(ap_moe.router.weight[1], orig_moe.router.weight[3])

        # (c) parent + child aliasing keys covering all 4 experts fail survivor invariant on both.
        alias_all_inv = ModalityInventory(
            target_modality="text",
            components=base_inv.components,
            params_by_modality=base_inv.params_by_modality,
            bytes_by_modality=base_inv.bytes_by_modality,
            total_params=base_inv.total_params,
            total_bytes=base_inv.total_bytes,
            excisable_params=base_inv.excisable_params,
            excisable_bytes=base_inv.excisable_bytes,
            excisable_param_fraction=base_inv.excisable_param_fraction,
            excisable_byte_fraction=base_inv.excisable_byte_fraction,
            recommended_drop_names=base_inv.recommended_drop_names,
            recommended_drop_experts={
                "layers.0": (0, 1),
                "layers.0.mlp": (2, 3),
            },
        )
        with pytest.raises(DonorError, match="at least 1 must survive") as ei_all_m:
            excise_modality(model4, inventory=alias_all_inv)
        assert ei_all_m.value.code == "donor.invalid"
        st_path = _save_st(
            tmp_path / "moe_alias.safetensors",
            {k: v.detach().cpu() for k, v in model4.state_dict().items()},
        )
        with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
            with pytest.raises(DonorError, match="at least 1 must survive") as ei_all_d:
                excise_modality(donor, inventory=alias_all_inv)
            assert ei_all_d.value.code == "donor.invalid"

    def test_router_stats_expert_count_mismatch_and_forged_inventory_expert_index(
        self, tmp_path: Path
    ) -> None:
        """router_stats count mismatches and forged expert_index=None inventories are rejected."""
        torch.manual_seed(63)
        model4 = _MultimodalCausalMoEVLM(vocab_size=24, dim=8, hidden=12, num_experts=4)
        st_path = _save_st(
            tmp_path / "moe_validate.safetensors",
            {k: v.detach().cpu() for k, v in model4.state_dict().items()},
        )

        # 1. 6-expert router_stats (even with zero extra drops) raises donor.shape_mismatch.
        six_no_drop = {
            "layers.0.mlp": {
                "text": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
                "vision": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            }
        }
        # 2. 2-expert router_stats on 4-expert model raises shape_mismatch.
        two_short = {
            "layers.0.mlp": {
                "text": [10.0, 0.0],
                "vision": [0.0, 10.0],
            }
        }
        for bad_stats in (six_no_drop, two_short):
            with pytest.raises(DonorError) as ei_id_m:
                identify_modality_components(model4, router_stats=bad_stats)
            assert ei_id_m.value.code == "donor.shape_mismatch"
            with pytest.raises(DonorError) as ei_ex_m:
                excise_modality(model4, router_stats=bad_stats)
            assert ei_ex_m.value.code == "donor.shape_mismatch"
            with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
                with pytest.raises(DonorError) as ei_id_d:
                    identify_modality_components(donor, router_stats=bad_stats)
                assert ei_id_d.value.code == "donor.shape_mismatch"
                with pytest.raises(DonorError) as ei_ex_d:
                    excise_modality(donor, router_stats=bad_stats)
                assert ei_ex_d.value.code == "donor.shape_mismatch"

        # 3. Bare metadata mapping without '.experts.<i>' entries under that layer still succeeds.
        inv_bare = identify_modality_components(
            {
                "embed_tokens.weight": ((16, 8), 512),
                "layers.0.mlp.router.weight": ((2, 8), 64),
            },
            router_stats=two_short,
        )
        assert dict(inv_bare.recommended_drop_experts) == {"layers.0.mlp": (1,)}

        # 4. Passing mismatched router_stats with a pre-built inventory on nn.Module also raises.
        base_inv = identify_modality_components(model4)
        with pytest.raises(DonorError) as ei_combo:
            excise_modality(model4, inventory=base_inv, router_stats=six_no_drop)
        assert ei_combo.value.code == "donor.shape_mismatch"

        # 5. Forged ModalityInventory with recommended_drop_experts={} and all 4 experts marked
        # modality='moe_expert', excisable=True, expert_index=None raises invalid on BOTH paths.
        forged_all_none_comps = tuple(
            ModalityComponent(
                name=c.name,
                modality=c.modality,
                param_count=c.param_count,
                nbytes=c.nbytes,
                confidence=c.confidence,
                evidence=c.evidence,
                expert_index=None if c.modality == "moe_expert" else c.expert_index,
                excisable=(c.modality == "moe_expert" or c.excisable),
            )
            for c in base_inv.components
        )
        forged_all_none_inv = ModalityInventory(
            target_modality="text",
            components=forged_all_none_comps,
            params_by_modality=base_inv.params_by_modality,
            bytes_by_modality=base_inv.bytes_by_modality,
            total_params=base_inv.total_params,
            total_bytes=base_inv.total_bytes,
            excisable_params=sum(c.param_count for c in forged_all_none_comps if c.excisable),
            excisable_bytes=sum(c.nbytes for c in forged_all_none_comps if c.excisable),
            excisable_param_fraction=0.5,
            excisable_byte_fraction=0.5,
            recommended_drop_names=tuple(c.name for c in forged_all_none_comps if c.excisable),
            recommended_drop_experts={},
        )
        with pytest.raises(DonorError, match="at least 1 must survive") as ei_fn_m:
            excise_modality(model4, inventory=forged_all_none_inv)
        assert ei_fn_m.value.code == "donor.invalid"
        with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
            with pytest.raises(DonorError, match="at least 1 must survive") as ei_fn_d:
                excise_modality(donor, inventory=forged_all_none_inv)
            assert ei_fn_d.value.code == "donor.invalid"

        # 6. Forged ModalityComponent with mismatched expert_index vs path raises donor.invalid.
        mismatch_comps = tuple(
            ModalityComponent(
                name=c.name,
                modality=c.modality,
                param_count=c.param_count,
                nbytes=c.nbytes,
                confidence=c.confidence,
                evidence=c.evidence,
                expert_index=(
                    99 if c.name == "layers.0.mlp.experts.0.up_proj.weight" else c.expert_index
                ),
                excisable=(
                    True if c.name == "layers.0.mlp.experts.0.up_proj.weight" else c.excisable
                ),
            )
            for c in base_inv.components
        )
        mismatch_inv = ModalityInventory(
            target_modality="text",
            components=mismatch_comps,
            params_by_modality=base_inv.params_by_modality,
            bytes_by_modality=base_inv.bytes_by_modality,
            total_params=base_inv.total_params,
            total_bytes=base_inv.total_bytes,
            excisable_params=sum(c.param_count for c in mismatch_comps if c.excisable),
            excisable_bytes=sum(c.nbytes for c in mismatch_comps if c.excisable),
            excisable_param_fraction=0.2,
            excisable_byte_fraction=0.2,
            recommended_drop_names=tuple(c.name for c in mismatch_comps if c.excisable),
            recommended_drop_experts={},
        )
        with pytest.raises(DonorError, match="disagrees") as ei_mm:
            excise_modality(model4, inventory=mismatch_inv)
        assert ei_mm.value.code == "donor.invalid"

    def test_perturb_last_token_signed_integer_wrap_guard(self) -> None:
        """Signed integer token tensors at dtype max wrap cleanly to 0 without negative indices."""
        torch.manual_seed(67)

        class _CausalEmbModel(nn.Module):
            def __init__(self, vocab_size: int, dim: int = 8) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab_size, dim)
                self.self_attn = _CausalSelfAttention(dim, n_heads=2, is_causal=True)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                return self.self_attn(self.embed_tokens(input_ids.long()))

        # int8 at 127 with nn.Embedding(200, 8) -> perturbs cleanly to 0, zero IndexError.
        m_i8 = _CausalEmbModel(vocab_size=200, dim=8)
        ids_i8 = torch.tensor([[1, 2, 3, 127], [4, 5, 6, 127]], dtype=torch.int8)
        pert_i8 = surgery_mod._perturb_last_token(ids_i8, m_i8, torch)
        assert pert_i8 is not None
        assert pert_i8.dtype == torch.int8
        assert torch.equal(pert_i8[:, -1], torch.zeros(2, dtype=torch.int8))
        assert int(pert_i8.min().item()) >= 0
        res_i8 = metamorphose_causal_to_bidirectional(
            m_i8, calibration_inputs=ids_i8, verify_symmetry=True
        )
        assert res_i8.bidirectional_sensitivity_before == 0.0
        assert res_i8.bidirectional_sensitivity_after is not None
        assert res_i8.bidirectional_sensitivity_after > 1e-4

        # int16 at 32767 with nn.Embedding(50000, 8) -> perturbs cleanly to 0, zero IndexError.
        m_i16 = _CausalEmbModel(vocab_size=50000, dim=8)
        ids_i16 = torch.tensor([[10, 20, 30, 32767], [40, 50, 60, 32767]], dtype=torch.int16)
        pert_i16 = surgery_mod._perturb_last_token(ids_i16, m_i16, torch)
        assert pert_i16 is not None
        assert pert_i16.dtype == torch.int16
        assert torch.equal(pert_i16[:, -1], torch.zeros(2, dtype=torch.int16))
        assert int(pert_i16.min().item()) >= 0
        res_i16 = metamorphose_causal_to_bidirectional(
            m_i16, calibration_inputs=ids_i16, verify_symmetry=True
        )
        assert res_i16.bidirectional_sensitivity_before == 0.0
        assert res_i16.bidirectional_sensitivity_after is not None
        assert res_i16.bidirectional_sensitivity_after > 1e-4

        # uint8 at 255 with nn.Embedding(300, 8) -> perturbs cleanly to 0.
        m_u8 = _CausalEmbModel(vocab_size=300, dim=8)
        ids_u8 = torch.tensor([[1, 2, 255]], dtype=torch.uint8)
        pert_u8 = surgery_mod._perturb_last_token(ids_u8, m_u8, torch)
        assert pert_u8 is not None
        assert pert_u8.dtype == torch.uint8
        assert int(pert_u8[0, -1].item()) == 0

    def test_prune_vocab_leaves_non_vocab_embeddings_intact(self) -> None:
        """_prune_vocab_on_module never prunes positional/type/segment/wpe embeddings."""
        torch.manual_seed(71)

        class _SameSizePosDictModel(nn.Module):
            def __init__(self, vocab_size: int = 16, dim: int = 8) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab_size, dim)
                self.pos_emb = nn.Embedding(vocab_size, dim)
                self.lm_head = nn.Linear(dim, vocab_size, bias=False)

            def forward(
                self,
                input_ids: torch.Tensor,
                position_ids: torch.Tensor,
            ) -> torch.Tensor:
                h = self.embed_tokens(input_ids) + self.pos_emb(position_ids)
                return self.lm_head(h)

        model = _SameSizePosDictModel(vocab_size=16, dim=8)
        orig_pos_w = model.pos_emb.weight.detach().clone()
        cal = {
            "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long),
            "position_ids": torch.tensor([[0, 1, 2, 3], [0, 1, 2, 15]], dtype=torch.long),
        }
        res = excise_modality(
            model,
            prune_vocab_ids=[0],
            calibration_inputs=cal,
            max_text_drift=1e-6,
        )
        assert res.pruned_model is not None
        assert res.pruned_model.embed_tokens.num_embeddings == 15
        assert res.pruned_model.lm_head.out_features == 15
        assert res.pruned_model.pos_emb.num_embeddings == 16
        assert torch.equal(res.pruned_model.pos_emb.weight, orig_pos_w)
        assert res.measured_text_drift == 0.0
        assert res.text_preservation_ok is True

        # Nested text_model container holding word_embeddings + non-vocab embeddings of equal size.
        class _NestedTextEmbModel(nn.Module):
            def __init__(self, vocab_size: int = 16, dim: int = 8) -> None:
                super().__init__()
                self.text_model = nn.ModuleDict(
                    {
                        "word_embeddings": nn.Embedding(vocab_size, dim),
                        "position_embeddings": nn.Embedding(vocab_size, dim),
                        "wpe": nn.Embedding(vocab_size, dim),
                        "token_type_embeddings": nn.Embedding(vocab_size, dim),
                        "segment_embeddings": nn.Embedding(vocab_size, dim),
                    }
                )
                self.tied_alias = nn.Embedding(vocab_size, dim)
                self.tied_alias.weight = self.text_model["word_embeddings"].weight

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                return self.text_model["word_embeddings"](input_ids)

        nested = _NestedTextEmbModel(vocab_size=16, dim=8)
        orig_non_vocab = {
            k: nested.text_model[k].weight.detach().clone()
            for k in ("position_embeddings", "wpe", "token_type_embeddings", "segment_embeddings")
        }
        res_nested = excise_modality(nested, prune_vocab_ids=[0, 1])
        assert res_nested.pruned_model is not None
        pm = res_nested.pruned_model
        assert pm.text_model["word_embeddings"].num_embeddings == 14
        assert pm.tied_alias.num_embeddings == 14
        assert pm.tied_alias.weight.data_ptr() == pm.text_model["word_embeddings"].weight.data_ptr()
        for k, orig_w in orig_non_vocab.items():
            assert pm.text_model[k].num_embeddings == 16
            assert torch.equal(pm.text_model[k].weight, orig_w)

    def test_whitening_fp16_centered_preserves_dtype_and_overflow_emits_no_warning(self) -> None:
        """Centered fp16 whitening stays fp16; extreme scales fall back or overflow warning-free."""
        torch.manual_seed(73)

        class _CenteredFP16Backbone(nn.Module):
            def __init__(self, dim: int = 8) -> None:
                super().__init__()
                self.attn = _CausalSelfAttention(dim, n_heads=2, is_causal=True)
                self.norm = nn.LayerNorm(dim)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.norm(self.attn(x))

        fp16_model = _CenteredFP16Backbone(dim=8).half()
        # Exactly zero-mean normal-scale calibration states produce tiny ~0 bias in float64.
        raw = torch.randn((32, 8), dtype=torch.float64)
        centered = raw - raw.mean(dim=0, keepdim=True)
        res_fp16 = metamorphose_causal_to_bidirectional(
            fp16_model,
            calibration_hidden=centered,
            add_whitening_head=True,
            verify_symmetry=False,
        )
        head_fp16 = res_fp16.encoder_module.whitening_head
        assert head_fp16 is not None
        assert head_fp16.weight.dtype == torch.float16
        assert head_fp16.bias.dtype == torch.float16
        assert bool(torch.isfinite(head_fp16.weight).all())
        assert bool(torch.isfinite(head_fp16.bias).all())

        # Extreme 1e150 / 1e-150 scales on the same fp16 backbone still fall back to float64.
        for scale in (1e150, 1e-150):
            res_ext = metamorphose_causal_to_bidirectional(
                fp16_model,
                calibration_hidden=centered * scale,
                add_whitening_head=True,
                verify_symmetry=False,
            )
            head_ext = res_ext.encoder_module.whitening_head
            assert head_ext is not None
            assert head_ext.weight.dtype == torch.float64
            assert head_ext.bias.dtype == torch.float64

        # Non-constant 1e-308 calibration_hidden raises donor.overflow with zero RuntimeWarning.
        g_tiny = torch.Generator().manual_seed(0)
        tiny_nonconst = torch.rand((16, 8), generator=g_tiny, dtype=torch.float64) * 1e-308
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(DonorError) as ei_ovf:
                metamorphose_causal_to_bidirectional(
                    fp16_model,
                    calibration_hidden=tiny_nonconst,
                    add_whitening_head=True,
                    verify_symmetry=False,
                )
        assert ei_ovf.value.code == "donor.overflow"

        # Huge mean offset overflowing float16 bias still triggers float64 fallback cleanly.
        res_bias_ovf = metamorphose_causal_to_bidirectional(
            fp16_model,
            calibration_hidden=centered + 1e5,
            add_whitening_head=True,
            verify_symmetry=False,
        )
        head_bias_ovf = res_bias_ovf.encoder_module.whitening_head
        assert head_bias_ovf is not None
        assert head_bias_ovf.weight.dtype == torch.float64
        assert head_bias_ovf.bias.dtype == torch.float64

    def test_pool_sequence_validates_attention_mask_before_zero_length_return(self) -> None:
        """_pool_sequence rejects mismatched attention_mask even when sequence length T == 0."""
        hidden_empty = torch.empty((3, 0, 2), dtype=torch.float32)
        bad_mask = torch.ones((3, 4), dtype=torch.long)
        bad_mask_1d = torch.ones((3,), dtype=torch.long)
        ok_mask = torch.empty((3, 0), dtype=torch.long)

        for pool in ("mean", "cls", "last", "max"):
            with pytest.raises(DonorError, match="attention_mask") as ei_2d:
                surgery_mod._pool_sequence(hidden_empty, pool, bad_mask, torch)
            assert ei_2d.value.code == "donor.shape_mismatch"

            with pytest.raises(DonorError, match="attention_mask") as ei_1d:
                surgery_mod._pool_sequence(hidden_empty, pool, bad_mask_1d, torch)
            assert ei_1d.value.code == "donor.shape_mismatch"

            pooled_ok = surgery_mod._pool_sequence(hidden_empty, pool, ok_mask, torch)
            assert pooled_ok.shape == (3, 2)
            assert torch.equal(pooled_ok, torch.zeros((3, 2), dtype=torch.float32))

    def test_multi_layer_moe_parent_prefix_slices_all_banks_and_preserves_layers(
        self, tmp_path: Path
    ) -> None:
        """Parent prefix router_stats slices every descendant expert bank without slicing layers."""
        torch.manual_seed(79)

        class _LayerWithMoE(nn.Module):
            def __init__(self, dim: int, hidden: int, num_experts: int) -> None:
                super().__init__()
                self.mlp = _MoELayer(dim, hidden, num_experts=num_experts, top_k=2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.mlp(x)

        class _MultiLayerMoE(nn.Module):
            def __init__(self, n_layers: int, n_experts: int, dim: int = 8, hidden: int = 12):
                super().__init__()
                self.embed_tokens = nn.Embedding(16, dim)
                self.layers = nn.ModuleList(
                    [_LayerWithMoE(dim, hidden, n_experts) for _ in range(n_layers)]
                )

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.embed_tokens(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return h

        stats_drop1 = {
            "layers": {
                "text": [10.0, 0.0, 10.0, 10.0],
                "vision": [0.0, 10.0, 0.0, 0.0],
            }
        }

        # 1. 4-layer, 4-expert model: len(layers) stays 4, every layer's bank & router shrink 4->3.
        model4 = _MultiLayerMoE(n_layers=4, n_experts=4)
        res4 = excise_modality(model4, router_stats=stats_drop1)
        assert res4.pruned_model is not None
        assert len(res4.pruned_model.layers) == 4
        for i in range(4):
            orig_mlp = model4.layers[i].mlp
            pruned_mlp = res4.pruned_model.layers[i].mlp
            assert len(pruned_mlp.experts) == 3
            assert pruned_mlp.router.out_features == 3
            assert pruned_mlp.num_experts == 3
            for new_j, old_j in enumerate((0, 2, 3)):
                assert torch.equal(
                    pruned_mlp.experts[new_j].up_proj.weight,
                    orig_mlp.experts[old_j].up_proj.weight,
                )
                assert torch.equal(pruned_mlp.router.weight[new_j], orig_mlp.router.weight[old_j])

        # Donor Path A on the same 4-layer model drops expert 1 from all 4 layers.
        st_path = _save_st(
            tmp_path / "four_layer_moe.safetensors",
            {k: v.detach().cpu() for k, v in model4.state_dict().items()},
        )
        with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
            res_d4 = excise_modality(donor, router_stats=stats_drop1)
            assert res_d4.compression_plan is not None
            for i in range(4):
                assert isinstance(
                    res_d4.compression_plan.assignments[f"layers.{i}.mlp.experts.1.up_proj.weight"],
                    Drop,
                )
                assert isinstance(
                    res_d4.compression_plan.assignments[f"layers.{i}.mlp.experts.0.up_proj.weight"],
                    Keep,
                )

        # 2. 2-layer, 4-expert model succeeds cleanly (layers ModuleList len=2 != n_experts=4).
        model2 = _MultiLayerMoE(n_layers=2, n_experts=4)
        res2 = excise_modality(model2, router_stats=stats_drop1)
        assert res2.pruned_model is not None
        assert len(res2.pruned_model.layers) == 2
        for i in range(2):
            assert len(res2.pruned_model.layers[i].mlp.experts) == 3
            assert res2.pruned_model.layers[i].mlp.router.out_features == 3

        # 3. Parent + per-layer drop keys merge by physical bank identity without double-slicing.
        base_inv4 = identify_modality_components(model4)
        merged_inv = ModalityInventory(
            target_modality="text",
            components=base_inv4.components,
            params_by_modality=base_inv4.params_by_modality,
            bytes_by_modality=base_inv4.bytes_by_modality,
            total_params=base_inv4.total_params,
            total_bytes=base_inv4.total_bytes,
            excisable_params=base_inv4.excisable_params,
            excisable_bytes=base_inv4.excisable_bytes,
            excisable_param_fraction=base_inv4.excisable_param_fraction,
            excisable_byte_fraction=base_inv4.excisable_byte_fraction,
            recommended_drop_names=base_inv4.recommended_drop_names,
            recommended_drop_experts={"layers": (1,), "layers.2.mlp": (2,)},
        )
        res_merged = excise_modality(model4, inventory=merged_inv)
        assert res_merged.pruned_model is not None
        assert len(res_merged.pruned_model.layers) == 4
        for i in (0, 1, 3):
            assert len(res_merged.pruned_model.layers[i].mlp.experts) == 3
            assert res_merged.pruned_model.layers[i].mlp.router.out_features == 3
        assert len(res_merged.pruned_model.layers[2].mlp.experts) == 2
        assert res_merged.pruned_model.layers[2].mlp.router.out_features == 2
        assert torch.equal(
            res_merged.pruned_model.layers[2].mlp.experts[0].up_proj.weight,
            model4.layers[2].mlp.experts[0].up_proj.weight,
        )
        assert torch.equal(
            res_merged.pruned_model.layers[2].mlp.experts[1].up_proj.weight,
            model4.layers[2].mlp.experts[3].up_proj.weight,
        )

        # 4. Dense 4-layer model with nn.ModuleList(4) never slices layers as an expert bank.
        class _DenseFourLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.layers:
                    x = layer(x)
                return x

        with pytest.raises(DonorError) as ei_dense:
            excise_modality(_DenseFourLayer(), router_stats=stats_drop1)
        assert ei_dense.value.code == "donor.shape_mismatch"

        # 5. Multi-layer stacked 3-D live nn.Module slices all layers' stacked weights & routers.
        class _StackedMoEBlock(nn.Module):
            def __init__(self, n_experts: int = 4, dim: int = 8, hidden: int = 12) -> None:
                super().__init__()
                self.router = nn.Linear(dim, n_experts, bias=False)
                self.gate_up_proj = nn.Parameter(torch.randn(n_experts, hidden, dim))
                self.down_proj = nn.Parameter(torch.randn(n_experts, dim, hidden))

        class _MultiLayerStackedMoE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList(
                    [nn.ModuleDict({"mlp": _StackedMoEBlock(4)}) for _ in range(3)]
                )

        stacked_live = _MultiLayerStackedMoE()
        res_st_live = excise_modality(stacked_live, router_stats=stats_drop1)
        assert res_st_live.pruned_model is not None
        assert len(res_st_live.pruned_model.layers) == 3
        for i in range(3):
            p_mlp = res_st_live.pruned_model.layers[i]["mlp"]
            assert tuple(p_mlp.gate_up_proj.shape) == (3, 12, 8)
            assert tuple(p_mlp.down_proj.shape) == (3, 8, 12)
            assert p_mlp.router.out_features == 3

    def test_nested_text_model_embed_positions_preserved_across_excision_and_metamorphosis(
        self,
    ) -> None:
        """Leaf-only vocab matching preserves text_model.embed_positions in excision & meta."""
        torch.manual_seed(83)

        class _TextBackbone(nn.Module):
            def __init__(self, vocab_size: int, pos_size: int, dim: int) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab_size, dim)
                self.embed_positions = nn.Embedding(pos_size, dim)

        class _NestedPosVLM(nn.Module):
            def __init__(
                self,
                pos_size: int,
                *,
                vocab_size: int = 16,
                dim: int = 8,
                tie_lm_head: bool = False,
                return_hidden: bool = False,
            ) -> None:
                super().__init__()
                self.return_hidden = return_hidden
                self.text_model = _TextBackbone(vocab_size, pos_size, dim)
                self.self_attn = _CausalSelfAttention(dim, n_heads=2, is_causal=True)
                self.lm_head = nn.Linear(dim, vocab_size, bias=False)
                if tie_lm_head:
                    self.lm_head.weight = self.text_model.embed_tokens.weight

            def forward(
                self,
                input_ids: torch.Tensor,
                position_ids: torch.Tensor | None = None,
            ) -> torch.Tensor:
                if position_ids is None:
                    position_ids = torch.arange(
                        input_ids.shape[1], device=input_ids.device
                    ).unsqueeze(0)
                h = self.text_model.embed_tokens(input_ids) + self.text_model.embed_positions(
                    position_ids
                )
                h = self.self_attn(h)
                if self.return_hidden:
                    return h
                return self.lm_head(h)

        # Case A: embed_tokens(16, 8) + embed_positions(16, 8), prune_vocab_ids=[0].
        vlm16 = _NestedPosVLM(pos_size=16, vocab_size=16, dim=8)
        orig_pos16 = vlm16.text_model.embed_positions.weight.detach().clone()
        cal_a = {
            "input_ids": torch.tensor([[1, 2, 15], [3, 4, 15]], dtype=torch.long),
            "position_ids": torch.tensor([[0, 1, 15], [0, 1, 15]], dtype=torch.long),
        }
        res_a = excise_modality(
            vlm16,
            prune_vocab_ids=[0],
            calibration_inputs=cal_a,
            max_text_drift=1e-6,
        )
        assert res_a.pruned_model is not None
        assert res_a.pruned_model.text_model.embed_tokens.num_embeddings == 15
        assert res_a.pruned_model.text_model.embed_positions.num_embeddings == 16
        assert torch.equal(res_a.pruned_model.text_model.embed_positions.weight, orig_pos16)
        assert res_a.pruned_model.lm_head.out_features == 15
        assert res_a.measured_text_drift == 0.0
        assert res_a.text_preservation_ok is True

        # Case B: embed_tokens(16, 8) + embed_positions(32, 8) with tied lm_head, prune [0].
        vlm32_tied = _NestedPosVLM(pos_size=32, vocab_size=16, dim=8, tie_lm_head=True)
        orig_pos32 = vlm32_tied.text_model.embed_positions.weight.detach().clone()
        cal_b = {
            "input_ids": torch.tensor([[1, 2, 15], [3, 4, 15]], dtype=torch.long),
            "position_ids": torch.tensor([[0, 1, 31], [0, 1, 31]], dtype=torch.long),
        }
        res_b = excise_modality(
            vlm32_tied,
            prune_vocab_ids=[0],
            calibration_inputs=cal_b,
            max_text_drift=1e-6,
        )
        assert res_b.pruned_model is not None
        assert res_b.pruned_model.text_model.embed_tokens.num_embeddings == 15
        assert res_b.pruned_model.lm_head.out_features == 15
        assert (
            res_b.pruned_model.lm_head.weight.data_ptr()
            == res_b.pruned_model.text_model.embed_tokens.weight.data_ptr()
        )
        assert res_b.pruned_model.text_model.embed_positions.num_embeddings == 32
        assert torch.equal(res_b.pruned_model.text_model.embed_positions.weight, orig_pos32)
        assert res_b.measured_text_drift == 0.0
        assert res_b.text_preservation_ok is True

        # Case C: metamorphose_causal_to_bidirectional on VLM(32) with tokens reaching 15.
        vlm32_meta = _NestedPosVLM(pos_size=32, vocab_size=16, dim=8, return_hidden=True)
        cal_c = torch.tensor([[1, 2, 15], [3, 4, 15]], dtype=torch.long)
        res_c = metamorphose_causal_to_bidirectional(
            vlm32_meta,
            calibration_inputs=cal_c,
            pooling="mean",
            add_whitening_head=True,
            verify_symmetry=True,
        )
        assert res_c.bidirectional_sensitivity_before == 0.0
        assert res_c.bidirectional_sensitivity_after is not None
        assert res_c.bidirectional_sensitivity_after > 1e-4

        # Direct leaf-only & non-vocab classifier spot checks.
        for non_vocab_name in (
            "text_model.embed_positions",
            "text_model.positions",
            "text_model.position",
            "text_model.pos_encoding",
            "text_model.pos_embed",
            "text_model.pos_emb",
            "text_model.wpe",
            "text_model.rel_pos",
            "text_model.relative_position",
            "text_model.token_type",
            "text_model.segment_emb",
            "text_model.segment_embeddings",
            "text_model.modality_embed",
            "text_model.lang_emb",
            "text_model.task_emb",
            "text_model.pe",
        ):
            assert surgery_mod._is_non_vocab_embedding_name(non_vocab_name) is True
            assert surgery_mod._is_text_vocab_embedding_name(non_vocab_name) is False

        # Ancestor container names alone must NEVER mark an unrelated leaf as a vocab table.
        for non_leaf in (
            "text_model.custom_aux",
            "text_encoder.table",
            "language_model.extra_lookup",
        ):
            assert surgery_mod._is_text_vocab_embedding_name(non_leaf) is False

        for vocab_name in (
            "text_model.embed_tokens",
            "language_model.tok_embeddings",
            "text_encoder.word_embeddings",
            "transformer.wte",
            "model.token_emb",
            "model.token_embeddings",
            "model.text_embed",
            "model.text_embeddings",
            "model.vocab_embed",
            "model.vocab_embeddings",
            "model.output_embeddings",
            "model.input_embeddings",
            "model.shared_embedding",
        ):
            assert surgery_mod._is_non_vocab_embedding_name(vocab_name) is False
            assert surgery_mod._is_text_vocab_embedding_name(vocab_name) is True

    def test_perturb_last_token_generic_embedding_with_larger_non_vocab_and_ambiguous_tables(
        self,
    ) -> None:
        """3-tier _select_vocab_size avoids IndexError with generic/ambiguous/non-vocab tables."""
        torch.manual_seed(89)
        cal_ids = torch.tensor([[1, 2, 15], [3, 4, 15]], dtype=torch.long)

        # 1. GenericEmbWithPos: emb(16, 8) + pos_emb(64, 8), tokens [1, 2, 15].
        class _GenericEmbWithPos(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(16, 8)
                self.pos_emb = nn.Embedding(64, 8)
                self.self_attn = _CausalSelfAttention(8, n_heads=2, is_causal=True)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
                return self.self_attn(self.emb(input_ids) + self.pos_emb(pos))

        res_gen = metamorphose_causal_to_bidirectional(
            _GenericEmbWithPos(),
            calibration_inputs=cal_ids,
            verify_symmetry=True,
        )
        assert res_gen.bidirectional_sensitivity_before == 0.0
        assert res_gen.bidirectional_sensitivity_after is not None
        assert res_gen.bidirectional_sensitivity_after > 1e-4

        # 2. Ambiguous unnamed larger auxiliary table: Tier 1 uses min (16, not 64).
        class _AmbiguousTables(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(16, 8)
                self.aux_lookup = nn.Embedding(64, 8)
                self.self_attn = _CausalSelfAttention(8, n_heads=2, is_causal=True)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                idx = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
                return self.self_attn(self.emb(input_ids) + self.aux_lookup(idx))

        res_amb = metamorphose_causal_to_bidirectional(
            _AmbiguousTables(),
            calibration_inputs=cal_ids,
            verify_symmetry=True,
        )
        assert res_amb.bidirectional_sensitivity_before == 0.0
        assert res_amb.bidirectional_sensitivity_after is not None
        assert res_amb.bidirectional_sensitivity_after > 1e-4

        # 3. Tier 2 fallback: only a known non-vocab nn.Embedding(64) alongside F.embedding(16).
        class _OnlyNonVocabEmbModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.randn(16, 8))
                self.pos_emb = nn.Embedding(64, 8)
                self.self_attn = _CausalSelfAttention(8, n_heads=2, is_causal=True)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
                return self.self_attn(F.embedding(input_ids, self.weight) + self.pos_emb(pos))

        res_t2 = metamorphose_causal_to_bidirectional(
            _OnlyNonVocabEmbModel(),
            calibration_inputs=cal_ids,
            verify_symmetry=True,
        )
        assert res_t2.bidirectional_sensitivity_before == 0.0
        assert res_t2.bidirectional_sensitivity_after is not None
        assert res_t2.bidirectional_sensitivity_after > 1e-4

    def test_whitening_tau_underflow_and_overflow_guards_warning_free(self) -> None:
        """Extreme ridge_lam/eps causing tau underflow or overflow raise donor.overflow cleanly."""
        torch.manual_seed(97)
        m = _BufferedCausalMaskModel(dim=8, max_len=8)

        # 1. Rank-deficient small-variance h with ridge_lam=0.0, eps=1e-310 -> tau underflows to 0.
        h_rank_def_small = torch.ones((16, 8), dtype=torch.float64)
        h_rank_def_small[:, 0] += torch.linspace(0.0, 1e-10, 16, dtype=torch.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(DonorError) as ei_under:
                metamorphose_causal_to_bidirectional(
                    m,
                    calibration_hidden=h_rank_def_small,
                    add_whitening_head=True,
                    ridge_lam=0.0,
                    eps=1e-310,
                    verify_symmetry=False,
                )
        assert ei_under.value.code == "donor.overflow"

        # 2. Rank-deficient unit-variance h with ridge_lam=0.0, eps=1e-310: finite & warning-free.
        h_rank_def_unit = torch.zeros((16, 8), dtype=torch.float64)
        h_rank_def_unit[:, 0] = torch.linspace(-1.0, 1.0, 16, dtype=torch.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res_tiny_eps = metamorphose_causal_to_bidirectional(
                m,
                calibration_hidden=h_rank_def_unit,
                add_whitening_head=True,
                ridge_lam=0.0,
                eps=1e-310,
                verify_symmetry=False,
            )
        head_t = res_tiny_eps.encoder_module.whitening_head
        assert head_t is not None
        assert head_t.weight.dtype == torch.float64
        assert bool(torch.isfinite(head_t.weight).all())
        assert float(head_t.weight.abs().max().item()) > 0.0

        # 3. ridge_lam=1e308, eps=1e308 -> tau overflows to inf; raises donor.overflow (never 0s).
        h_norm = torch.randn((16, 8), dtype=torch.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(DonorError) as ei_over:
                metamorphose_causal_to_bidirectional(
                    m,
                    calibration_hidden=h_norm,
                    add_whitening_head=True,
                    ridge_lam=1e308,
                    eps=1e308,
                    verify_symmetry=False,
                )
        assert ei_over.value.code == "donor.overflow"

        # 4. ridge_lam=1e308 with lam_max > 2 -> tau overflows without ridge_lam+eps overflowing.
        h_wide = torch.cat(
            [torch.ones((8, 8), dtype=torch.float64), -torch.ones((8, 8), dtype=torch.float64)],
            dim=0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(DonorError) as ei_prod:
                metamorphose_causal_to_bidirectional(
                    m,
                    calibration_hidden=h_wide,
                    add_whitening_head=True,
                    ridge_lam=1e308,
                    eps=1e-5,
                    verify_symmetry=False,
                )
        assert ei_prod.value.code == "donor.overflow"

    def test_lazy_donor_dense_and_stacked_3d_router_stats_validation(self, tmp_path: Path) -> None:
        """Lazy Donor validates stacked 3-D shapes and refuses dense/stacked expert excision."""
        torch.manual_seed(101)

        # 1. Dense safetensors checkpoint: requesting expert excision raises donor.shape_mismatch.
        dense_path = _save_st(
            tmp_path / "dense.safetensors",
            {
                "embed_tokens.weight": torch.randn(16, 8),
                "layers.0.mlp.fc1.weight": torch.randn(16, 8),
                "layers.0.mlp.fc2.weight": torch.randn(8, 16),
                "vision_tower.weight": torch.randn(8, 8),
            },
        )
        dense_stats = {
            "layers.0.mlp": {
                "text": [10.0, 0.0],
                "vision": [0.0, 10.0],
            }
        }
        with open_donor(dense_path, budget_bytes=4 * 1024 * 1024) as donor_dense:
            with pytest.raises(DonorError) as ei_dense:
                excise_modality(donor_dense, router_stats=dense_stats)
            assert ei_dense.value.code == "donor.shape_mismatch"

            # Disabling expert pruning allows excising only vision_tower cleanly.
            res_no_moe = excise_modality(
                donor_dense,
                prune_unused_experts=False,
                router_stats=dense_stats,
            )
            assert res_no_moe.compression_plan is not None
            assert isinstance(res_no_moe.compression_plan.assignments["vision_tower.weight"], Drop)
            assert dict(res_no_moe.dropped_experts) == {}

        # 2. Stacked 3-D MoE safetensors checkpoint (4 experts).
        stacked_path = _save_st(
            tmp_path / "stacked_moe.safetensors",
            {
                "embed_tokens.weight": torch.randn(16, 8),
                "layers.0.mlp.router.weight": torch.randn(4, 8),
                "layers.0.mlp.experts.gate_up_proj": torch.randn(4, 16, 8),
                "layers.0.mlp.experts.down_proj": torch.randn(4, 8, 16),
                "vision_tower.layers.0.mlp.experts.gate_up_proj": torch.randn(4, 16, 8),
            },
        )
        stacked_drop_stats = {
            "layers.0.mlp": {
                "text": [10.0, 0.0, 10.0, 10.0],
                "vision": [0.0, 10.0, 0.0, 0.0],
            }
        }
        stacked_keep_stats = {
            "layers.0.mlp": {
                "text": [10.0, 10.0, 10.0, 10.0],
                "vision": [10.0, 10.0, 10.0, 10.0],
            }
        }
        stacked_bad_count = {
            "layers.0.mlp": {
                "text": [10.0, 0.0],
                "vision": [0.0, 10.0],
            }
        }
        with open_donor(stacked_path, budget_bytes=4 * 1024 * 1024) as donor_st:
            # Matching 4-expert stats validate in identify_modality_components...
            inv_st = identify_modality_components(donor_st, router_stats=stacked_drop_stats)
            assert dict(inv_st.recommended_drop_experts) == {"layers.0.mlp": (1,)}

            # ...and excise_modality refuses slicing stacked 3-D banks with donor.invalid.
            with pytest.raises(DonorError, match="stacked 3-D") as ei_st_inv:
                excise_modality(donor_st, router_stats=stacked_drop_stats)
            assert ei_st_inv.value.code == "donor.invalid"

            # Matching 4-expert stats with zero expert drops succeed (vision_tower dropped wholly).
            res_st_keep = excise_modality(donor_st, router_stats=stacked_keep_stats)
            assert res_st_keep.compression_plan is not None
            assert isinstance(
                res_st_keep.compression_plan.assignments[
                    "vision_tower.layers.0.mlp.experts.gate_up_proj"
                ],
                Drop,
            )
            assert isinstance(
                res_st_keep.compression_plan.assignments["layers.0.mlp.experts.gate_up_proj"],
                Keep,
            )

            # Mismatched expert count raises donor.shape_mismatch in both identify & excise.
            with pytest.raises(DonorError) as ei_st_id_mm:
                identify_modality_components(donor_st, router_stats=stacked_bad_count)
            assert ei_st_id_mm.value.code == "donor.shape_mismatch"

            with pytest.raises(DonorError) as ei_st_ex_mm:
                excise_modality(donor_st, router_stats=stacked_bad_count)
            assert ei_st_ex_mm.value.code == "donor.shape_mismatch"

            # Pre-built inventory with mismatched router_stats also caught on Path A.
            base_st_inv = identify_modality_components(donor_st)
            with pytest.raises(DonorError) as ei_st_combo:
                excise_modality(donor_st, inventory=base_st_inv, router_stats=stacked_bad_count)
            assert ei_st_combo.value.code == "donor.shape_mismatch"

            # Pre-built inventory with out-of-range drop index raises donor.shape_mismatch.
            oor_st_inv = ModalityInventory(
                target_modality="text",
                components=base_st_inv.components,
                params_by_modality=base_st_inv.params_by_modality,
                bytes_by_modality=base_st_inv.bytes_by_modality,
                total_params=base_st_inv.total_params,
                total_bytes=base_st_inv.total_bytes,
                excisable_params=base_st_inv.excisable_params,
                excisable_bytes=base_st_inv.excisable_bytes,
                excisable_param_fraction=base_st_inv.excisable_param_fraction,
                excisable_byte_fraction=base_st_inv.excisable_byte_fraction,
                recommended_drop_names=base_st_inv.recommended_drop_names,
                recommended_drop_experts={"layers.0.mlp": (5,)},
            )
            with pytest.raises(DonorError, match="out of range") as ei_st_oor:
                excise_modality(donor_st, inventory=oor_st_inv)
            assert ei_st_oor.value.code == "donor.shape_mismatch"

            # Foreign-modality stacked 3-D layer wholly dropped as vision does not error.
            res_vis_drop = excise_modality(
                donor_st,
                router_stats={
                    "vision_tower.layers.0.mlp": {
                        "text": [10.0, 0.0, 10.0, 10.0],
                        "vision": [0.0, 10.0, 0.0, 0.0],
                    }
                },
            )
            assert res_vis_drop.compression_plan is not None
            assert isinstance(
                res_vis_drop.compression_plan.assignments[
                    "vision_tower.layers.0.mlp.experts.gate_up_proj"
                ],
                Drop,
            )

        # 3. Bare metadata mapping with stacked 3-D MoE tensor validates expert count too.
        stacked_mapping = {
            "embed_tokens.weight": ((16, 8), 512),
            "layers.0.mlp.gate_up_proj": ((4, 16, 8), 4 * 16 * 8 * 4),
            "layers.0.mlp.down_proj": ((4, 8, 16), 4 * 8 * 16 * 4),
        }
        inv_map_ok = identify_modality_components(stacked_mapping, router_stats=stacked_drop_stats)
        assert dict(inv_map_ok.recommended_drop_experts) == {"layers.0.mlp": (1,)}
        with pytest.raises(DonorError) as ei_map_mm:
            identify_modality_components(stacked_mapping, router_stats=stacked_bad_count)
        assert ei_map_mm.value.code == "donor.shape_mismatch"
