"""Tests for donor layout adapters, Donor.with_layout(), and reach()."""

from __future__ import annotations

import gc
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import pytest
import torch
from safetensors.torch import save_file

import arah.donor as donor_mod
import arah.donor.layout as layout_mod
from arah.donor import (
    AliasGroup,
    AliasReport,
    LayoutSpec,
    ReachSet,
    TensorInfo,
    block_scaled,
    fused_qkv,
    gate_up_glu,
    get_layout,
    moe_expert_stack,
    reach,
    register_layout,
    registered_layouts,
    tied,
)
from arah.donor.layout import compose_regions
from arah.errors import DonorError, RegionError, ResidentBudgetError
from arah.region import Index, Region, Slice


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def _open_fd_count() -> int | None:
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return None
    return len(os.listdir(fd_dir))


def _proc_maps_perms(addr: int) -> str | None:
    maps_path = Path("/proc/self/maps")
    if not maps_path.exists():
        return None
    for line in maps_path.read_text().splitlines():
        rng, perms, *_ = line.split()
        lo_s, hi_s = rng.split("-")
        if int(lo_s, 16) <= addr < int(hi_s, 16):
            return perms
    return None


@pytest.fixture
def clean_layout_registry(monkeypatch: pytest.MonkeyPatch) -> dict[str, LayoutSpec]:
    """Isolate the process layout registry per test so parallel/random order never leaks state."""
    fresh: dict[str, LayoutSpec] = {}
    monkeypatch.setattr(layout_mod, "_LAYOUT_REGISTRY", fresh)
    return fresh


# --------------------------------------------------------------------------- fused_qkv


def test_fused_qkv_views_equal_manual_split(tmp_path: Path) -> None:
    """fused_qkv matches manual splits bit-for-bit across qkv/interleaved, MHA/GQA/MQA, 1D/2D."""
    p = tmp_path / "qkv.safetensors"
    heads_mha, d_mha, c_in = 4, 6, 10
    w_qkv = torch.arange(3 * heads_mha * d_mha * c_in, dtype=torch.float32).reshape(
        3 * heads_mha * d_mha, c_in
    )
    b_qkv = torch.arange(3 * heads_mha * d_mha, dtype=torch.float32)

    # GQA: 6 query heads, 2 kv heads (g=3 Q heads per KV group), head_dim=4
    heads_gqa, kv_gqa, d_gqa = 6, 2, 4
    w_gqa = torch.arange((heads_gqa + 2 * kv_gqa) * d_gqa * 8, dtype=torch.float32).reshape(
        (heads_gqa + 2 * kv_gqa) * d_gqa, 8
    )

    # MQA: 4 query heads, 1 kv head, head_dim=5
    heads_mqa, kv_mqa, d_mqa = 4, 1, 5
    w_mqa = torch.arange((heads_mqa + 2 * kv_mqa) * d_mqa * 7, dtype=torch.float32).reshape(
        (heads_mqa + 2 * kv_mqa) * d_mqa, 7
    )

    # Interleaved head_dim=1 exercises evenly-spaced Slice upgrade on #q/#k/#v
    w_d1 = torch.arange(3 * 4 * 1 * 5, dtype=torch.float32).reshape(12, 5)

    save_file(
        {
            "mha.qkv.weight": w_qkv,
            "mha.qkv.bias": b_qkv,
            "gqa.qkv.weight": w_gqa,
            "mqa.qkv.weight": w_mqa,
            "d1.qkv.weight": w_d1,
        },
        str(p),
    )

    with donor_mod.open(p, budget_bytes=16 * 1024 * 1024) as base:
        # 1) Contiguous "qkv" order (MHA, both 2D weight and 1D bias)
        d_qkv = base.with_layout(fused_qkv("mha.qkv.*", heads_mha, d_mha, order="qkv"))
        q_ref, k_ref, v_ref = w_qkv.chunk(3, dim=0)
        assert _same(d_qkv.view("mha.qkv.weight#q"), q_ref)
        assert _same(d_qkv.view("mha.qkv.weight#k"), k_ref)
        assert _same(d_qkv.view("mha.qkv.weight#v"), v_ref)
        assert _same(d_qkv.materialize("mha.qkv.weight#k"), k_ref)

        # Zero-copy read-only mmap check on Linux
        vk = d_qkv.view("mha.qkv.weight#k")
        perms = _proc_maps_perms(vk.data_ptr())
        if perms is not None:
            assert perms == "r--p"
        del vk

        # Logical info reflects exact sliced shape/dtype/nbytes
        info_q = d_qkv.info("mha.qkv.weight#q")
        assert info_q.shape == (heads_mha * d_mha, c_in)
        assert info_q.dtype == torch.float32
        assert info_q.nbytes == heads_mha * d_mha * c_in * 4

        for h in range(heads_mha):
            qh = q_ref[h * d_mha : (h + 1) * d_mha]
            kh = k_ref[h * d_mha : (h + 1) * d_mha]
            vh = v_ref[h * d_mha : (h + 1) * d_mha]
            assert _same(d_qkv.view(f"mha.qkv.weight#q.h{h}"), qh)
            assert _same(d_qkv.view(f"mha.qkv.weight#k.h{h}"), kh)
            assert _same(d_qkv.view(f"mha.qkv.weight#v.h{h}"), vh)
            assert _same(d_qkv.materialize(f"mha.qkv.weight#q.h{h}"), qh)

        # 1D bias split
        bq, bk, bv = b_qkv.chunk(3, dim=0)
        assert _same(d_qkv.view("mha.qkv.bias#q"), bq)
        assert _same(d_qkv.view("mha.qkv.bias#k"), bk)
        assert _same(d_qkv.view("mha.qkv.bias#v"), bv)
        assert _same(d_qkv.view("mha.qkv.bias#q.h3"), bq[3 * d_mha : 4 * d_mha])

        # 2) Interleaved order (MHA)
        d_int = base.with_layout(fused_qkv("mha.qkv.weight", heads_mha, d_mha, order="interleaved"))
        grouped = w_qkv.reshape(heads_mha, 3, d_mha, c_in)
        q_int = grouped[:, 0].reshape(heads_mha * d_mha, c_in)
        k_int = grouped[:, 1].reshape(heads_mha * d_mha, c_in)
        v_int = grouped[:, 2].reshape(heads_mha * d_mha, c_in)
        assert _same(d_int.view("mha.qkv.weight#q"), q_int)
        assert _same(d_int.view("mha.qkv.weight#k"), k_int)
        assert _same(d_int.view("mha.qkv.weight#v"), v_int)
        assert _same(d_int.materialize("mha.qkv.weight#q"), q_int)
        assert _same(d_int.materialize("mha.qkv.weight#k"), k_int)
        assert _same(d_int.materialize("mha.qkv.weight#v"), v_int)
        assert d_int.info("mha.qkv.weight#q").shape == (heads_mha * d_mha, c_in)
        for h in range(heads_mha):
            assert _same(d_int.view(f"mha.qkv.weight#q.h{h}"), grouped[h, 0])
            assert _same(d_int.view(f"mha.qkv.weight#k.h{h}"), grouped[h, 1])
            assert _same(d_int.view(f"mha.qkv.weight#v.h{h}"), grouped[h, 2])
            # Per-head interleaved views are contiguous zero-copy mmaps
            vh = d_int.view(f"mha.qkv.weight#q.h{h}")
            perms_h = _proc_maps_perms(vh.data_ptr())
            if perms_h is not None:
                assert perms_h == "r--p"
            del vh

        # 3) GQA in both "qkv" and "interleaved" orders
        d_gqa_qkv = base.with_layout(
            fused_qkv("gqa.qkv.weight", heads_gqa, d_gqa, kv_heads=kv_gqa, order="qkv")
        )
        q_len = heads_gqa * d_gqa
        kv_len = kv_gqa * d_gqa
        assert _same(d_gqa_qkv.view("gqa.qkv.weight#q"), w_gqa[:q_len])
        assert _same(d_gqa_qkv.view("gqa.qkv.weight#k"), w_gqa[q_len : q_len + kv_len])
        assert _same(d_gqa_qkv.view("gqa.qkv.weight#v"), w_gqa[q_len + kv_len :])
        assert _same(d_gqa_qkv.view("gqa.qkv.weight#q.h5"), w_gqa[5 * d_gqa : 6 * d_gqa])
        assert _same(
            d_gqa_qkv.view("gqa.qkv.weight#k.h1"),
            w_gqa[q_len + d_gqa : q_len + 2 * d_gqa],
        )
        assert "gqa.qkv.weight#k.h2" not in d_gqa_qkv.names()

        d_gqa_int = base.with_layout(
            fused_qkv("gqa.qkv.weight", heads_gqa, d_gqa, kv_heads=kv_gqa, order="interleaved")
        )
        g = heads_gqa // kv_gqa
        gqa_blocks = w_gqa.reshape(kv_gqa, g + 2, d_gqa, 8)
        assert _same(d_gqa_int.view("gqa.qkv.weight#q"), gqa_blocks[:, :g].reshape(q_len, 8))
        assert _same(d_gqa_int.view("gqa.qkv.weight#k"), gqa_blocks[:, g].reshape(kv_len, 8))
        assert _same(d_gqa_int.view("gqa.qkv.weight#v"), gqa_blocks[:, g + 1].reshape(kv_len, 8))
        assert _same(d_gqa_int.materialize("gqa.qkv.weight#q"), gqa_blocks[:, :g].reshape(q_len, 8))
        for h in range(heads_gqa):
            grp, local = divmod(h, g)
            assert _same(d_gqa_int.view(f"gqa.qkv.weight#q.h{h}"), gqa_blocks[grp, local])
        for j in range(kv_gqa):
            assert _same(d_gqa_int.view(f"gqa.qkv.weight#k.h{j}"), gqa_blocks[j, g])
            assert _same(d_gqa_int.view(f"gqa.qkv.weight#v.h{j}"), gqa_blocks[j, g + 1])

        # 4) MQA (kv_heads=1): interleaved equals contiguous qkv
        donor_mqa = base.with_layout(
            fused_qkv("mqa.qkv.weight", heads_mqa, d_mqa, kv_heads=kv_mqa, order="interleaved")
        )
        assert _same(donor_mqa.view("mqa.qkv.weight#q"), w_mqa[: heads_mqa * d_mqa])
        assert _same(
            donor_mqa.view("mqa.qkv.weight#k"),
            w_mqa[heads_mqa * d_mqa : (heads_mqa + 1) * d_mqa],
        )
        assert _same(donor_mqa.view("mqa.qkv.weight#v"), w_mqa[(heads_mqa + 1) * d_mqa :])

        # 5) Interleaved head_dim=1 (strided Slice)
        d_d1 = base.with_layout(fused_qkv("d1.qkv.weight", 4, 1, order="interleaved"))
        assert _same(d_d1.view("d1.qkv.weight#q"), w_d1[0::3])
        assert _same(d_d1.view("d1.qkv.weight#k"), w_d1[1::3])
        assert _same(d_d1.view("d1.qkv.weight#v"), w_d1[2::3])


# --------------------------------------------------------------------------- gate_up_glu


def test_gate_up_glu_both_orders(tmp_path: Path) -> None:
    p = tmp_path / "glu.safetensors"
    w = torch.arange(16 * 12, dtype=torch.float32).reshape(16, 12)
    b = torch.arange(16, dtype=torch.float32)
    save_file({"mlp.gate_up.weight": w, "mlp.gate_up.bias": b}, str(p))

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        d_gu = base.with_layout(gate_up_glu("mlp.gate_up.*", order="gate_up"))
        assert _same(d_gu.view("mlp.gate_up.weight#gate"), w[:8])
        assert _same(d_gu.view("mlp.gate_up.weight#up"), w[8:])
        assert _same(d_gu.materialize("mlp.gate_up.weight#gate"), w[:8])
        assert _same(d_gu.view("mlp.gate_up.bias#gate"), b[:8])
        assert _same(d_gu.view("mlp.gate_up.bias#up"), b[8:])
        assert d_gu.info("mlp.gate_up.weight#gate").shape == (8, 12)

        d_ug = base.with_layout(gate_up_glu("mlp.gate_up.*", order="up_gate"))
        assert _same(d_ug.view("mlp.gate_up.weight#up"), w[:8])
        assert _same(d_ug.view("mlp.gate_up.weight#gate"), w[8:])
        assert _same(d_ug.materialize("mlp.gate_up.weight#gate"), w[8:])

        r_gate = reach(d_gu, "mlp.gate_up.weight#gate")
        assert r_gate.physical == "mlp.gate_up.weight"
        assert r_gate.logical_touched == ("mlp.gate_up.weight#gate",)

        r_boundary = reach(d_gu, "mlp.gate_up.weight", region=(slice(7, 9), slice(None)))
        assert r_boundary.logical_touched == ("mlp.gate_up.weight#gate", "mlp.gate_up.weight#up")


# --------------------------------------------------------------------------- reach & ties


def test_reach_of_q_head_lists_shared_tensor_and_tie(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """reach() reports physical tensor, overlapping logical views, and tied partners."""
    # 1) Torch zip checkpoint with real shared-storage tie + independent equal-content tie
    p_zip = tmp_path / "tied.pt"
    qkv = torch.arange(3 * 4 * 4 * 6, dtype=torch.float32).reshape(48, 6)
    other = torch.ones(48, 6, dtype=torch.float32) * 99.0
    sd = {
        "layer0.qkv": qkv,
        "layer0.qkv_shared": qkv,  # shared storage
        "layer0.qkv_clone": qkv.clone(),  # equal content, separate storage
        "layer0.unrelated": other,
    }
    torch.save(sd, p_zip)

    with donor_mod.open(p_zip, budget_bytes=1024 * 1024) as base:
        al = base.aliases()
        d = base.with_layout(fused_qkv("layer0.qkv", heads=4, head_dim=4), tied(al))

        # When tied() is attached, reach() must do zero tensor I/O.
        def forbid_pread(*_a: object, **_k: object) -> bytes:
            raise AssertionError("reach() with tied() layout should not read tensor bytes")

        monkeypatch.setattr(os, "pread", forbid_pread)

        r = reach(d, "layer0.qkv#q.h3")
        assert isinstance(r, ReachSet)
        assert r.physical == "layer0.qkv"
        assert r.logical_touched == ("layer0.qkv#q", "layer0.qkv#q.h3")
        assert r.tied_with == ("layer0.qkv_clone", "layer0.qkv_shared")
        assert r.scale_groups == ()

        # Transitive tie from shared member sees both canonical and equal-content clone
        r_shared = reach(d, "layer0.qkv_shared")
        assert r_shared.physical == "layer0.qkv_shared"
        assert r_shared.tied_with == ("layer0.qkv", "layer0.qkv_clone")

        # Editing across Q.h3 / K.h0 boundary touches both Q/Q.h3 and K/K.h0
        r_straddle = reach(d, "layer0.qkv", region=(slice(14, 18), slice(None)))
        assert r_straddle.logical_touched == (
            "layer0.qkv#k",
            "layer0.qkv#k.h0",
            "layer0.qkv#q",
            "layer0.qkv#q.h3",
        )
        assert r_straddle.tied_with == ("layer0.qkv_clone", "layer0.qkv_shared")

        # Unrelated tensor has no ties
        r_other = reach(d, "layer0.unrelated")
        assert r_other.tied_with == ()

    # 2) Without explicit tied() layout, reach() still finds aliases automatically
    monkeypatch.undo()
    with donor_mod.open(p_zip, budget_bytes=1024 * 1024) as base:
        d_no_tied = base.with_layout(fused_qkv("layer0.qkv", heads=4, head_dim=4))
        r_auto = reach(d_no_tied, "layer0.qkv#q.h3")
        assert r_auto.physical == "layer0.qkv"
        assert r_auto.logical_touched == ("layer0.qkv#q", "layer0.qkv#q.h3")
        assert r_auto.tied_with == ("layer0.qkv_clone", "layer0.qkv_shared")

    # 3) Equal-content tie in safetensors
    p_st = tmp_path / "tied_st.safetensors"
    save_file({"a.qkv": qkv, "b.qkv": qkv.clone()}, str(p_st))
    with donor_mod.open(p_st, budget_bytes=1024 * 1024) as base:
        d_st = base.with_layout(fused_qkv("a.qkv", heads=4, head_dim=4), tied(base.aliases()))
        r_st = reach(d_st, "a.qkv#q.h2")
        assert r_st.physical == "a.qkv"
        assert r_st.logical_touched == ("a.qkv#q", "a.qkv#q.h2")
        assert r_st.tied_with == ("b.qkv",)


# --------------------------------------------------------------------------- moe_expert_stack


def test_moe_expert_view(tmp_path: Path) -> None:
    """moe_expert_stack supports dim=0, positive non-zero dim, and negative dim."""
    p = tmp_path / "moe.safetensors"
    w_dim0 = torch.arange(8 * 4 * 5, dtype=torch.float32).reshape(8, 4, 5)
    w_dim1 = torch.arange(3 * 6 * 5, dtype=torch.float32).reshape(3, 6, 5)
    w_dim_neg = torch.arange(3 * 4 * 5, dtype=torch.float32).reshape(3, 4, 5)
    save_file({"e0": w_dim0, "e1": w_dim1, "eneg": w_dim_neg}, str(p))

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        d = base.with_layout(
            moe_expert_stack("e0", n_experts=8, dim=0),
            moe_expert_stack("e1", n_experts=6, dim=1),
            moe_expert_stack("eneg", n_experts=5, dim=-1),
        )
        # dim=0
        for i in range(8):
            assert _same(d.view(f"e0#expert{i}"), w_dim0.narrow(0, i, 1))
            assert _same(d.materialize(f"e0#expert{i}"), w_dim0.narrow(0, i, 1))
        assert d.info("e0#expert7").shape == (1, 4, 5)

        # dim=1
        for i in range(6):
            assert _same(d.view(f"e1#expert{i}"), w_dim1.narrow(1, i, 1))
        assert d.info("e1#expert4").shape == (3, 1, 5)

        # dim=-1 (normalized to axis 2)
        for i in range(5):
            assert _same(d.view(f"eneg#expert{i}"), w_dim_neg.narrow(-1, i, 1))
        assert d.info("eneg#expert3").shape == (3, 4, 1)

        # Reach on single expert, contiguous slice, and sparse indices
        r_single = reach(d, "e0#expert7")
        assert r_single.physical == "e0"
        assert r_single.logical_touched == ("e0#expert7",)

        r_multi = reach(d, "e1", region=(slice(None), slice(2, 5), slice(None)))
        assert r_multi.logical_touched == ("e1#expert2", "e1#expert3", "e1#expert4")

        r_sparse = reach(d, "eneg", region=(slice(None), slice(None), [0, 4]))
        assert r_sparse.logical_touched == ("eneg#expert0", "eneg#expert4")


# --------------------------------------------------------------------------- block_scaled


def test_block_scaled_reach_covers_group(tmp_path: Path) -> None:
    """block_scaled reports exact scale groups for single elements, slices, indices, partial end."""
    p = tmp_path / "scaled.safetensors"
    w_even = torch.zeros(16, 128, dtype=torch.float32)
    w_odd = torch.zeros(12, 70, dtype=torch.float32)  # 70 = 32 + 32 + 6 (partial last group!)
    save_file({"w_even": w_even, "w_odd": w_odd}, str(p))

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        d = base.with_layout(
            block_scaled("w_even", group=32, dim=-1),
            block_scaled("w_odd", group=32, dim=-1),
        )

        # Single element -> full group [0, 32)
        r1 = reach(d, "w_even", region=(3, 5))
        assert r1.scale_groups == (("w_even", 0, 32),)

        # Single element at group boundary (32 is first element of group 1)
        r_b = reach(d, "w_even", region=(0, 32))
        assert r_b.scale_groups == (("w_even", 32, 64),)

        # Multi-group slice crossing boundary [30, 35)
        r2 = reach(d, "w_even", region=(slice(None), slice(30, 35)))
        assert r2.scale_groups == (("w_even", 0, 32), ("w_even", 32, 64))

        # Sparse Index touching group 0 and group 3 only (skips 1 and 2)
        r_idx = reach(d, "w_even", region=(0, [2, 100]))
        assert r_idx.scale_groups == (("w_even", 0, 32), ("w_even", 96, 128))

        # Stepped slice with step > group (0, 64 -> groups 0 and 2, skipping group 1)
        r_step_big = reach(d, "w_even", region=(0, slice(0, 128, 64)))
        assert r_step_big.scale_groups == (("w_even", 0, 32), ("w_even", 64, 96))

        # Stepped slice with step <= group (0, 16, 32, ... -> all 4 groups)
        r_step_sm = reach(d, "w_even", region=(0, slice(0, 128, 16)))
        assert r_step_sm.scale_groups == (
            ("w_even", 0, 32),
            ("w_even", 32, 64),
            ("w_even", 64, 96),
            ("w_even", 96, 128),
        )

        # Partial last group (size 70 -> [64, 70), NOT [64, 96)!)
        r_partial = reach(d, "w_odd", region=(0, 65))
        assert r_partial.scale_groups == (("w_odd", 64, 70),)

        # Slice spanning group 1 and partial group 2
        r_partial_multi = reach(d, "w_odd", region=(slice(None), slice(60, 66)))
        assert r_partial_multi.scale_groups == (("w_odd", 32, 64), ("w_odd", 64, 70))

        # Whole tensor (region=None) covers all groups including partial tail
        r_all = reach(d, "w_odd")
        assert r_all.scale_groups == (
            ("w_odd", 0, 32),
            ("w_odd", 32, 64),
            ("w_odd", 64, 70),
        )

        # Empty region touches no scale groups
        r_empty = reach(d, "w_even", region=(slice(0, 0), slice(None)))
        assert r_empty.scale_groups == ()

        # Block scaling along dim=0 combined with fused_qkv on dim=0
        d_combo = base.with_layout(
            fused_qkv("w_odd", heads=2, head_dim=2),
            block_scaled("w_odd", group=5, dim=0),
        )
        # #q.h1 is rows [2, 4); group 0 along dim 0 is [0, 5)
        r_combo = reach(d_combo, "w_odd#q.h1", region=(1, 10))
        assert r_combo.logical_touched == ("w_odd#q", "w_odd#q.h1")
        assert r_combo.scale_groups == (("w_odd", 0, 5),)


# --------------------------------------------------------------------------- unknown names


def test_unknown_logical_name_raises_with_suggestions(tmp_path: Path) -> None:
    p = tmp_path / "names.safetensors"
    save_file({"attn.qkv": torch.zeros(24, 8, dtype=torch.float32)}, str(p))

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        d = base.with_layout(fused_qkv("attn.qkv", heads=2, head_dim=4))

        for bad in ("attn.qkv#q.h9", "attn.qkv#q.h", "attn.qkv#z"):
            with pytest.raises(DonorError) as ei:
                reach(d, bad)
            assert ei.value.code == "donor.not_found"
            assert ei.value.path == bad
            assert "did you mean" in str(ei.value)
            assert "attn.qkv#q" in str(ei.value)

            with pytest.raises(DonorError) as ei_view:
                d.view(bad)
            assert ei_view.value.code == "donor.not_found"
            assert "did you mean" in str(ei_view.value)

            with pytest.raises(DonorError) as ei_info:
                d.info(bad)
            assert ei_info.value.code == "donor.not_found"
            assert "did you mean" in str(ei_info.value)


# --------------------------------------------------------------------------- shape mismatches


def test_layout_shape_mismatch_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad_shapes.safetensors"
    save_file(
        {
            "qkv": torch.zeros(20, 8, dtype=torch.float32),
            "odd_glu": torch.zeros(15, 8, dtype=torch.float32),
            "moe": torch.zeros(4, 8, 8, dtype=torch.float32),
            "scalar": torch.tensor(1.0, dtype=torch.float32),
        },
        str(p),
    )

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        # fused_qkv axis 0 mismatch (20 != 3*4*2 = 24)
        with pytest.raises(DonorError) as ei:
            base.with_layout(fused_qkv("qkv", heads=4, head_dim=2))
        assert ei.value.code == "donor.layout"
        assert ei.value.path == "qkv"

        # fused_qkv on 0D scalar
        with pytest.raises(DonorError) as ei:
            base.with_layout(fused_qkv("scalar", heads=1, head_dim=1))
        assert ei.value.code == "donor.layout"

        # fused_qkv interleaved requires heads % kv_heads == 0
        with pytest.raises(DonorError) as ei:
            fused_qkv("qkv", heads=4, head_dim=2, kv_heads=3, order="interleaved")
        assert ei.value.code == "donor.layout"

        # gate_up_glu odd axis 0
        with pytest.raises(DonorError) as ei:
            base.with_layout(gate_up_glu("odd_glu"))
        assert ei.value.code == "donor.layout"
        assert ei.value.path == "odd_glu"

        # gate_up_glu on 0D scalar
        with pytest.raises(DonorError) as ei:
            base.with_layout(gate_up_glu("scalar"))
        assert ei.value.code == "donor.layout"

        # moe_expert_stack wrong n_experts
        with pytest.raises(DonorError) as ei:
            base.with_layout(moe_expert_stack("moe", n_experts=8, dim=0))
        assert ei.value.code == "donor.layout"
        assert ei.value.path == "moe"

        # moe_expert_stack dim out of range (positive and negative)
        with pytest.raises(DonorError) as ei:
            base.with_layout(moe_expert_stack("moe", n_experts=4, dim=3))
        assert ei.value.code == "donor.layout"
        with pytest.raises(DonorError) as ei:
            base.with_layout(moe_expert_stack("moe", n_experts=4, dim=-4))
        assert ei.value.code == "donor.layout"

        # block_scaled dim out of range / scalar
        with pytest.raises(DonorError) as ei:
            base.with_layout(block_scaled("qkv", group=4, dim=2))
        assert ei.value.code == "donor.layout"
        with pytest.raises(DonorError) as ei:
            base.with_layout(block_scaled("scalar", group=4, dim=-1))
        assert ei.value.code == "donor.layout"


# --------------------------------------------------------------------------- region composition


def test_layout_region_composition(tmp_path: Path) -> None:
    """Composing user regions onto logical views (Slice/Index x Slice/Index, negative, OOB)."""
    p = tmp_path / "comp.safetensors"
    heads, head_dim, cols = 3, 6, 12
    w = torch.arange(3 * heads * head_dim * cols, dtype=torch.float32).reshape(
        3 * heads * head_dim, cols
    )
    save_file({"qkv": w}, str(p))

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        # 1) Slice outer (#q.h1 -> rows 6..12) + Slice/Index inner
        d_qkv = base.with_layout(fused_qkv("qkv", heads=heads, head_dim=head_dim, order="qkv"))
        qh1 = w[6:12]

        # Slice + Slice (with step)
        assert _same(
            d_qkv.view("qkv#q.h1", region=(slice(1, 6, 2), slice(2, 10, 3))),
            qh1[1:6:2, 2:10:3],
        )
        assert _same(
            d_qkv.materialize("qkv#q.h1", region=(slice(1, 6, 2), slice(2, 10, 3))),
            qh1[1:6:2, 2:10:3],
        )
        # Slice + Index (including negative index)
        assert _same(
            d_qkv.view("qkv#q.h1", region=([-1, 0, 2], [3, 7])),
            qh1[[0, 2, 5]][:, [3, 7]],
        )
        # Single int index (rank preserved)
        assert _same(
            d_qkv.view("qkv#q.h1", region=(-1, 4)),
            qh1[5:6, 4:5],
        )
        # Ellipsis
        assert _same(
            d_qkv.view("qkv#q.h1", region=(..., slice(4, 8))),
            qh1[:, 4:8],
        )
        # Empty slice
        empty = d_qkv.view("qkv#q.h1", region=(slice(0, 0), slice(None)))
        assert empty.shape == (0, cols)

        # Out-of-bounds inside logical view raises RegionError (even though in-bounds of physical!)
        with pytest.raises(RegionError):
            d_qkv.view("qkv#q.h1", region=(6, slice(None)))
        with pytest.raises(RegionError):
            d_qkv.view("qkv#q.h1", region=(-7, slice(None)))
        # Wrong rank raises RegionError
        with pytest.raises(RegionError):
            d_qkv.view("qkv#q.h1", region=(0, 0, 0))

        # 2) Index outer (interleaved #q -> non-uniform rows) + Slice/Index inner
        d_int = base.with_layout(
            fused_qkv("qkv", heads=heads, head_dim=head_dim, order="interleaved")
        )
        q_int = w.reshape(heads, 3, head_dim, cols)[:, 0].reshape(heads * head_dim, cols)

        # Index + Slice (straddles across head 0 -> head 1 -> head 2 in interleaved layout!)
        assert _same(
            d_int.view("qkv#q", region=(slice(4, 14, 2), slice(1, 9))),
            q_int[4:14:2, 1:9],
        )
        assert _same(
            d_int.materialize("qkv#q", region=(slice(4, 14, 2), slice(1, 9))),
            q_int[4:14:2, 1:9],
        )
        # Index + Index (negative + positive indices)
        assert _same(
            d_int.view("qkv#q", region=([0, 7, -1], [2, 11])),
            q_int[[0, 7, 17]][:, [2, 11]],
        )
        # Index + empty Slice
        assert d_int.view("qkv#q", region=(slice(0, 0), slice(None))).shape == (0, cols)

        # reach() on composed region inside interleaved #q only touches the selected Q heads!
        # Rows 0..5 of #q are q.h0; rows 6..11 are q.h1; rows 12..17 are q.h2.
        r_sub = reach(d_int, "qkv#q", region=(slice(7, 10), slice(None)))
        assert r_sub.logical_touched == ("qkv#q", "qkv#q.h1")

        # Direct compose_regions validation
        outer = Region((Slice(10, 19, 2), Index((1, 4, 9))))
        inner = Region((Slice(1, 4, 2), Index((0, 2))))
        comp = compose_regions(outer, inner, (30, 10))
        assert comp == Region((Slice(12, 17, 4), Index((1, 9))))


# --------------------------------------------------------------------------- registry


def test_register_layout_idempotent_conflict_and_threads(
    tmp_path: Path, clean_layout_registry: dict[str, LayoutSpec]
) -> None:
    spec1 = fused_qkv("*.qkv", heads=2, head_dim=4)
    spec1_same = fused_qkv("*.qkv", heads=2, head_dim=4)
    spec2_diff = fused_qkv("*.qkv", heads=4, head_dim=2)

    assert registered_layouts() == ()
    assert register_layout("llama_qkv", spec1) is spec1
    assert registered_layouts() == ("llama_qkv",)
    assert get_layout("llama_qkv") is spec1

    # Idempotent re-registration with equal spec
    assert register_layout("llama_qkv", spec1_same) is spec1

    # Conflicting registration refused
    with pytest.raises(DonorError) as ei:
        register_layout("llama_qkv", spec2_diff)
    assert ei.value.code == "donor.layout"

    # Unknown layout raises donor.not_found with suggestions
    with pytest.raises(DonorError) as ei_nf:
        get_layout("llama_qk")
    assert ei_nf.value.code == "donor.not_found"
    assert "llama_qkv" in str(ei_nf.value)

    # Pass registered layout name directly to Donor.with_layout
    p = tmp_path / "reg.safetensors"
    save_file({"m.qkv": torch.arange(24 * 4, dtype=torch.float32).reshape(24, 4)}, str(p))
    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        d = base.with_layout("llama_qkv")
        assert "m.qkv#q" in d.names()
        with pytest.raises(DonorError) as ei_unk:
            base.with_layout("llama_qk")
        assert ei_unk.value.code == "donor.not_found"

    # Invalid names and non-specs rejected with DonorError
    for bad_name in ("", "1bad", "a/b", "a b", "x" * 129, 123, None):
        with pytest.raises(DonorError) as ei_bad:
            register_layout(bad_name, spec1)  # type: ignore[arg-type]
        assert ei_bad.value.code == "donor.layout"

    with pytest.raises(DonorError) as ei_ns:
        register_layout("valid_name", object())  # type: ignore[arg-type]
    assert ei_ns.value.code == "donor.layout"

    # Concurrent registrations across threads
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            register_layout(f"thr_{i}", gate_up_glu(f"l{i}.*"))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(registered_layouts()) == 17


# --------------------------------------------------------------------------- sharing & collisions


def test_with_layout_shares_fds_ledger_and_lifecycle(tmp_path: Path) -> None:
    """with_layout() does not duplicate fds, shares resident budget, and manages lifecycle."""
    p = tmp_path / "shared.safetensors"
    w = torch.arange(24 * 16, dtype=torch.float32).reshape(24, 16)  # 1536 bytes
    save_file({"qkv": w}, str(p))

    base = donor_mod.open(p, budget_bytes=1024)
    fd_before = _open_fd_count()
    d1 = base.with_layout(fused_qkv("qkv", heads=2, head_dim=4))
    d2 = d1.with_layout(block_scaled("qkv", group=8, dim=-1))
    fd_after = _open_fd_count()
    if fd_before is not None and fd_after is not None:
        assert fd_after == fd_before

    # Shared resident budget: #q is 8*16*4 = 512 B, #k is 512 B, #v is 512 B; budget is 1024 B
    vq = d2.view("qkv#q")
    assert base.resident_bytes() == 512
    assert d1.resident_bytes() == 512
    assert d2.resident_bytes() == 512
    vk = d1.view("qkv#k")
    assert base.resident_bytes() == 1024
    with pytest.raises(ResidentBudgetError):
        d2.view("qkv#v")
    del vq, vk
    gc.collect()
    assert base.resident_bytes() == 0

    # Dropping base handle does NOT close shared fds while d2 is alive!
    del base, d1
    gc.collect()
    assert _same(d2.view("qkv#v"), w[16:])

    # Closing d2 closes fds and subsequent calls raise donor.closed
    d2.close()
    with pytest.raises(DonorError) as ei:
        d2.view("qkv#q")
    assert ei.value.code == "donor.closed"
    with pytest.raises(DonorError) as ei2:
        reach(d2, "qkv#q")
    assert ei2.value.code == "donor.closed"

    # Closing base handle also closes layout views sharing it
    with donor_mod.open(p, budget_bytes=2048) as b2:
        lv = b2.with_layout(fused_qkv("qkv", heads=2, head_dim=4))
        assert "qkv#q" in lv.names()
    with pytest.raises(DonorError) as ei3:
        lv.names()
    assert ei3.value.code == "donor.closed"


def test_with_layout_chaining_collisions_and_aliases(tmp_path: Path) -> None:
    """Chaining works cleanly; ambiguous logical or physical collisions raise donor.layout."""
    p = tmp_path / "chain.safetensors"
    save_file(
        {
            "a.qkv": torch.zeros(24, 4, dtype=torch.float32),
            "b.glu": torch.zeros(16, 4, dtype=torch.float32),
            "b.glu_copy": torch.zeros(16, 4, dtype=torch.float32),
        },
        str(p),
    )

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        d1 = base.with_layout(fused_qkv("a.qkv", heads=2, head_dim=4))
        d2 = d1.with_layout(gate_up_glu("b.glu"))

        # Base handle is untouched
        assert base.names() == ("a.qkv", "b.glu", "b.glu_copy")
        assert "b.glu#gate" not in d1.names()
        assert "a.qkv#q" in d2.names()
        assert "b.glu#gate" in d2.names()
        assert d2.names() == tuple(sorted(d2.names()))
        assert d2.names("*#q*") == ("a.qkv#q", "a.qkv#q.h0", "a.qkv#q.h1")

        # aliases() on layout-wrapped donor operates only on physical tensors
        rep = d2.aliases()
        assert len(rep.groups) == 1
        assert rep.groups[0].members == ("b.glu", "b.glu_copy")

        # iter_tensors works on logical names
        got = {name: t.clone() for name, t in d2.iter_tensors(["a.qkv#q", "b.glu#up"])}
        assert got["a.qkv#q"].shape == (8, 4)
        assert got["b.glu#up"].shape == (8, 4)

        # Duplicate logical name across specs refused (both simultaneous and chained)
        with pytest.raises(DonorError) as ei_dup:
            base.with_layout(
                fused_qkv("a.qkv", heads=2, head_dim=4, order="qkv"),
                fused_qkv("a.qkv", heads=2, head_dim=4, order="interleaved"),
            )
        assert ei_dup.value.code == "donor.layout"

        with pytest.raises(DonorError) as ei_chain_dup:
            d1.with_layout(fused_qkv("a.qkv", heads=2, head_dim=4))
        assert ei_chain_dup.value.code == "donor.layout"

    # Physical vs logical name collision refused
    p_col = tmp_path / "collide.safetensors"
    save_file(
        {
            "w": torch.zeros(8, 4, dtype=torch.float32),
            "w#gate": torch.zeros(4, 4, dtype=torch.float32),
        },
        str(p_col),
    )
    with donor_mod.open(p_col, budget_bytes=1024 * 1024) as base:
        with pytest.raises(DonorError) as ei_col:
            base.with_layout(gate_up_glu("w"))
        assert ei_col.value.code == "donor.layout"
        assert ei_col.value.path == "w#gate"


# --------------------------------------------------------------------------- custom & hostile


def test_custom_layout_spec_and_broken_specs(tmp_path: Path) -> None:
    p = tmp_path / "custom.safetensors"
    w = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    save_file({"w": w}, str(p))

    class FirstRowLayout:
        def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
            return (f"{physical}#row0",) if physical == "w" else ()

        def region_of(
            self, logical: str, infos: Mapping[str, TensorInfo]
        ) -> tuple[str, Region] | None:
            if logical == "w#row0" and "w" in infos:
                cols = infos["w"].shape[1]
                return "w", Region((Slice(0, 1, 1), Slice(0, cols, 1)))
            return None

        def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
            if physical != "w":
                return ()
            row0 = Region((Slice(0, 1, 1), Slice(0, info.shape[1], 1)))
            if region is None or row0.overlaps(region):
                return ("w#row0",)
            return ()

    assert isinstance(FirstRowLayout(), LayoutSpec)

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        d = base.with_layout(FirstRowLayout())
        assert _same(d.view("w#row0"), w[:1])
        assert reach(d, "w", region=(0, slice(None))).logical_touched == ("w#row0",)
        assert reach(d, "w", region=(2, slice(None))).logical_touched == ()

        # Broken custom spec returning out-of-bounds region
        class BrokenOOBLayout(FirstRowLayout):
            def region_of(
                self, logical: str, infos: Mapping[str, TensorInfo]
            ) -> tuple[str, Region] | None:
                return "w", Region((Slice(0, 99, 1), Slice(0, 5, 1)))

        with pytest.raises(DonorError) as ei:
            base.with_layout(BrokenOOBLayout())
        assert ei.value.code == "donor.layout"

        # Broken custom spec returning None from region_of for advertised logical name
        class BrokenNoneLayout(FirstRowLayout):
            def region_of(
                self, logical: str, infos: Mapping[str, TensorInfo]
            ) -> tuple[str, Region] | None:
                return None

        with pytest.raises(DonorError) as ei2:
            base.with_layout(BrokenNoneLayout())
        assert ei2.value.code == "donor.layout"


def test_hostile_layout_inputs_raise_donor_error(tmp_path: Path) -> None:
    """Hostile types (bool for int, bad orders, zero/negative sizes, etc.) raise DonorError."""
    # Bool rejection & non-positive ints
    for call in (
        lambda: fused_qkv("", 2, 4),
        lambda: fused_qkv(123, 2, 4),  # type: ignore[arg-type]
        lambda: fused_qkv("w", True, 4),  # type: ignore[arg-type]
        lambda: fused_qkv("w", 0, 4),
        lambda: fused_qkv("w", -2, 4),
        lambda: fused_qkv("w", 2, True),  # type: ignore[arg-type]
        lambda: fused_qkv("w", 2, 0),
        lambda: fused_qkv("w", 2, 4, kv_heads=False),  # type: ignore[arg-type]
        lambda: fused_qkv("w", 2, 4, kv_heads=0),
        lambda: fused_qkv("w", 2, 4, order="bad"),  # type: ignore[arg-type]
        lambda: gate_up_glu("", order="gate_up"),
        lambda: gate_up_glu("w", order="invalid"),  # type: ignore[arg-type]
        lambda: moe_expert_stack("", 4),
        lambda: moe_expert_stack("w", True),  # type: ignore[arg-type]
        lambda: moe_expert_stack("w", 0),
        lambda: moe_expert_stack("w", 4, dim=False),  # type: ignore[arg-type]
        lambda: block_scaled("", 32),
        lambda: block_scaled("w", True),  # type: ignore[arg-type]
        lambda: block_scaled("w", 0),
        lambda: block_scaled("w", -32),
        lambda: block_scaled("w", 32, dim=True),  # type: ignore[arg-type]
        lambda: tied("not_an_alias_report"),  # type: ignore[arg-type]
        lambda: tied(
            [AliasGroup("a", ("a", "b"), "shared_storage", 1)]  # type: ignore[arg-type]
        ),
        lambda: reach("not_a_donor", "w"),  # type: ignore[arg-type]
    ):
        with pytest.raises(DonorError):
            call()

    p = tmp_path / "h.safetensors"
    save_file({"w": torch.zeros(12, 4, dtype=torch.float32)}, str(p))
    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        with pytest.raises(DonorError) as ei:
            base.with_layout(123)  # type: ignore[arg-type]
        assert ei.value.code == "donor.layout"
        with pytest.raises(DonorError) as ei2:
            reach(base, 123)  # type: ignore[arg-type]
        assert ei2.value.code == "donor.invalid"

    # TiedLayout is hashable and equal when groups match
    rep = AliasReport(
        groups=(AliasGroup("a", ("a", "b"), "shared_storage", 4),),
        total_params_saved=4,
    )
    t1 = tied(rep)
    t2 = tied(rep)
    assert t1 == t2
    assert hash(t1) == hash(t2)


def test_strided_torch_zip_empty_trailing_and_standalone_protocol(tmp_path: Path) -> None:
    """Layouts work over non-contiguous torch_zip tensors, 0-size dims, and standalone calls."""
    # Non-contiguous transposed QKV weight in torch_zip
    p_zip = tmp_path / "strided.pt"
    raw = torch.arange(10 * 24, dtype=torch.float32).reshape(10, 24)
    w_t = raw.t()  # shape (24, 10), stride (1, 24) -> non-contiguous!
    torch.save({"qkv": w_t}, p_zip)

    with donor_mod.open(p_zip, budget_bytes=1024 * 1024) as base:
        d = base.with_layout(fused_qkv("qkv", heads=2, head_dim=4, order="interleaved"))
        grouped = w_t.reshape(2, 3, 4, 10)
        assert _same(d.view("qkv#q"), grouped[:, 0].reshape(8, 10))
        assert _same(d.view("qkv#q.h1"), grouped[1, 0])
        assert _same(
            d.materialize("qkv#k.h0", region=(slice(1, 3), slice(2, 7))), grouped[0, 1][1:3, 2:7]
        )
        assert d.manifest() == base.manifest()
        assert d.roots() == base.roots()
        assert d.exposure == base.exposure
        assert d.digest == base.digest
        assert len(d.layouts) == 1

    # 0-size trailing dimension
    p_empty = tmp_path / "empty_col.safetensors"
    save_file({"qkv": torch.empty(24, 0, dtype=torch.float32)}, str(p_empty))
    with donor_mod.open(p_empty, budget_bytes=1024) as base:
        d = base.with_layout(
            fused_qkv("qkv", heads=2, head_dim=4),
            block_scaled("qkv", group=4, dim=0),
        )
        assert d.info("qkv#q").shape == (8, 0)
        assert d.info("qkv#q").nbytes == 0
        assert d.view("qkv#q").shape == (8, 0)
        r = reach(d, "qkv#q")
        assert r.logical_touched == ()
        assert r.scale_groups == ()

    # Standalone protocol edge cases: non-canonical leading zeros & unmatched names return None/()
    info = TensorInfo(
        name="qkv",
        dtype=torch.float32,
        shape=(24, 4),
        file=0,
        offset=0,
        nbytes=24 * 4 * 4,
        stride=(4, 1),
        storage_key="qkv",
        extent_bytes=24 * 4 * 4,
    )
    qkv_spec = fused_qkv("qkv", heads=2, head_dim=4)
    assert qkv_spec.region_of("qkv#q.h01", {"qkv": info}) is None
    assert qkv_spec.region_of("qkv#q.h-1", {"qkv": info}) is None
    assert qkv_spec.region_of("qkv#unknown", {"qkv": info}) is None
    assert qkv_spec.region_of("other#q", {"qkv": info}) is None
    assert qkv_spec.logical_names("other", info) == ()
    assert qkv_spec.reach("other", info, None) == ()

    moe_spec = moe_expert_stack("qkv", n_experts=24, dim=0)
    assert moe_spec.region_of("qkv#expert00", {"qkv": info}) is None
    assert moe_spec.region_of("qkv#expert01", {"qkv": info}) is None
    assert moe_spec.region_of("qkv#expert24", {"qkv": info}) is None
    assert moe_spec.region_of("qkv#expert0", {"qkv": info}) is not None


# --------------------------------------------------------------------------- regression tests


def test_region_of_receives_immutable_mapping(tmp_path: Path) -> None:
    """Custom LayoutSpec.region_of receives a read-only MappingProxyType and cannot mutate donor."""
    p = tmp_path / "immut.safetensors"
    save_file({"w": torch.zeros(4, 5, dtype=torch.float32)}, str(p))
    seen_types: list[type[object]] = []

    class MutatingLayout:
        def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
            return (f"{physical}#r0",) if physical == "w" else ()

        def region_of(
            self, logical: str, infos: Mapping[str, TensorInfo]
        ) -> tuple[str, Region] | None:
            seen_types.append(type(infos))
            infos["injected"] = infos["w"]  # type: ignore[index]
            return "w", Region((Slice(0, 1, 1), Slice(0, 5, 1)))

        def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
            return ()

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        with pytest.raises(DonorError) as ei:
            base.with_layout(MutatingLayout())
        assert ei.value.code == "donor.layout"
        assert ei.value.path == "w#r0"
        assert isinstance(ei.value.__cause__, TypeError)
        assert seen_types == [MappingProxyType]
        assert base.names() == ("w",)
        assert "injected" not in base._tensors


def test_non_callable_layout_spec_attributes_rejected(
    tmp_path: Path, clean_layout_registry: dict[str, LayoutSpec]
) -> None:
    """Non-callable protocol attributes are rejected by register_layout and with_layout."""

    class AllDataAttrs:
        logical_names = 1
        region_of = None
        reach = "not_callable"

    class BadLogicalNames:
        logical_names = 42

        def region_of(
            self, logical: str, infos: Mapping[str, TensorInfo]
        ) -> tuple[str, Region] | None:
            return None

        def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
            return ()

    class BadRegionOf:
        region_of = "nope"

        def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
            return ()

        def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
            return ()

    class BadReach:
        reach = ()

        def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
            return ()

        def region_of(
            self, logical: str, infos: Mapping[str, TensorInfo]
        ) -> tuple[str, Region] | None:
            return None

    p = tmp_path / "nc.safetensors"
    save_file({"w": torch.zeros(4, 4, dtype=torch.float32)}, str(p))
    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        for fake in (AllDataAttrs(), BadLogicalNames(), BadRegionOf(), BadReach()):
            with pytest.raises(DonorError) as ei_reg:
                register_layout("bad_spec", fake)  # type: ignore[arg-type]
            assert ei_reg.value.code == "donor.layout"

            with pytest.raises(DonorError) as ei_wl:
                base.with_layout(fake)  # type: ignore[arg-type]
            assert ei_wl.value.code == "donor.layout"


def test_custom_layout_spec_exception_wrapping_and_arah_passthrough(tmp_path: Path) -> None:
    """Non-ArahError exceptions from custom specs wrap into DonorError; ArahError propagates."""
    p = tmp_path / "exc.safetensors"
    save_file({"w": torch.zeros(4, 5, dtype=torch.float32)}, str(p))

    class BaseCustom:
        def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
            return (f"{physical}#r0",) if physical == "w" else ()

        def region_of(
            self, logical: str, infos: Mapping[str, TensorInfo]
        ) -> tuple[str, Region] | None:
            return "w", Region((Slice(0, 1, 1), Slice(0, 5, 1)))

        def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
            return ("w#r0",)

    class CrashLogicalNames(BaseCustom):
        def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
            raise RuntimeError("logical boom")

    class CrashRegionOf(BaseCustom):
        def region_of(
            self, logical: str, infos: Mapping[str, TensorInfo]
        ) -> tuple[str, Region] | None:
            raise KeyError("region boom")

    class CrashReach(BaseCustom):
        def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
            raise ZeroDivisionError("reach boom")

    class ArahLogicalNames(BaseCustom):
        def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
            raise DonorError("custom donor err", code="donor.custom", path="p1")

    class ArahRegionOf(BaseCustom):
        def region_of(
            self, logical: str, infos: Mapping[str, TensorInfo]
        ) -> tuple[str, Region] | None:
            raise RegionError("custom region err", code="region.oob")

    class ArahReach(BaseCustom):
        def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
            raise RegionError("reach region err", code="region.oob")

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        with pytest.raises(DonorError) as ei1:
            base.with_layout(CrashLogicalNames())
        assert ei1.value.code == "donor.layout"
        assert ei1.value.path == "w"
        assert isinstance(ei1.value.__cause__, RuntimeError)

        with pytest.raises(DonorError) as ei2:
            base.with_layout(CrashRegionOf())
        assert ei2.value.code == "donor.layout"
        assert ei2.value.path == "w#r0"
        assert isinstance(ei2.value.__cause__, KeyError)

        d_reach_crash = base.with_layout(CrashReach())
        with pytest.raises(DonorError) as ei3:
            reach(d_reach_crash, "w")
        assert ei3.value.code == "donor.layout"
        assert ei3.value.path == "w"
        assert isinstance(ei3.value.__cause__, ZeroDivisionError)

        # ArahError subclasses propagate untouched
        with pytest.raises(DonorError) as ei_a1:
            base.with_layout(ArahLogicalNames())
        assert ei_a1.value.code == "donor.custom"
        assert ei_a1.value.path == "p1"

        with pytest.raises(RegionError) as ei_a2:
            base.with_layout(ArahRegionOf())
        assert ei_a2.value.code == "region.oob"

        d_reach_arah = base.with_layout(ArahReach())
        with pytest.raises(RegionError) as ei_a3:
            reach(d_reach_arah, "w")
        assert ei_a3.value.code == "region.oob"


def test_custom_layout_spec_reach_rejects_empty_string(tmp_path: Path) -> None:
    """reach() rejects empty string elements returned by custom LayoutSpec.reach()."""
    p = tmp_path / "empty_reach.safetensors"
    save_file({"w": torch.zeros(4, 5, dtype=torch.float32)}, str(p))

    def _make_spec(ret: object) -> LayoutSpec:
        class Spec:
            def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
                return ()

            def region_of(
                self, logical: str, infos: Mapping[str, TensorInfo]
            ) -> tuple[str, Region] | None:
                return None

            def reach(
                self, physical: str, info: TensorInfo, region: Region | None
            ) -> tuple[str, ...]:
                return ret  # type: ignore[return-value]

        return Spec()

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        for bad_return in (("",), ("w#ok", ""), (123,), ["w#ok"]):
            d = base.with_layout(_make_spec(bad_return))
            with pytest.raises(DonorError) as ei:
                reach(d, "w")
            assert ei.value.code == "donor.layout"
            assert ei.value.path == "w"


def test_tied_filters_phantom_names_and_unscoped_aliases_on_root_donor(tmp_path: Path) -> None:
    """ReachSet.tied_with never contains phantom names absent from the donor."""
    p = tmp_path / "scoped.safetensors"
    t = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    save_file({"enc.a": t, "enc.b": t.clone(), "dec.c": t.clone()}, str(p))

    # 1) Synthetic AliasReport containing phantom names absent from donor
    phantom_rep = AliasReport(
        groups=(
            AliasGroup("enc.a", ("enc.a", "enc.b", "ghost.x"), "equal_content", 32),
            AliasGroup("dec.c", ("dec.c", "ghost.only"), "equal_content", 16),
        ),
        total_params_saved=48,
    )
    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        d = base.with_layout(tied(phantom_rep))
        assert reach(d, "enc.a").tied_with == ("enc.b",)
        assert reach(d, "enc.b").tied_with == ("enc.a",)
        assert reach(d, "dec.c").tied_with == ()

    # 2) Unscoped AliasReport attached to a root-scoped donor is tolerated without leaking phantoms
    with donor_mod.open(p, budget_bytes=1024 * 1024) as full:
        unscoped_aliases = full.aliases()
    with donor_mod.open(p, root="enc", budget_bytes=1024 * 1024) as scoped:
        d_scoped = scoped.with_layout(tied(unscoped_aliases))
        assert scoped.names() == ("a", "b")
        assert reach(d_scoped, "a").tied_with == ()

    # Exact-root name present in both full & scoped donor strips out-of-root partner
    p_exact = tmp_path / "exact_root.safetensors"
    save_file({"enc": t, "dec": t.clone()}, str(p_exact))
    with donor_mod.open(p_exact, budget_bytes=1024 * 1024) as full_ex:
        ex_aliases = full_ex.aliases()
    with donor_mod.open(p_exact, root="enc", budget_bytes=1024 * 1024) as scoped_ex:
        d_ex = scoped_ex.with_layout(tied(ex_aliases))
        assert reach(d_ex, "enc").tied_with == ()


def test_chained_tied_specs_transitively_merge(tmp_path: Path) -> None:
    """Multiple attached tied() specs merge transitively in reach() and strip phantom bridges."""
    p = tmp_path / "chain_tied.safetensors"
    t = torch.zeros(4, 4, dtype=torch.float32)
    save_file({"a": t, "b": t.clone(), "c": t.clone(), "d": t.clone()}, str(p))

    rep_ab = AliasReport(
        groups=(AliasGroup("a", ("a", "b"), "equal_content", 16),), total_params_saved=16
    )
    rep_bc = AliasReport(
        groups=(AliasGroup("b", ("b", "c"), "equal_content", 16),), total_params_saved=16
    )
    rep_cd = AliasReport(
        groups=(AliasGroup("c", ("c", "d"), "equal_content", 16),), total_params_saved=16
    )

    with donor_mod.open(p, budget_bytes=1024 * 1024) as base:
        # Both simultaneous and chained with_layout
        d_sim = base.with_layout(tied(rep_ab), tied(rep_bc), tied(rep_cd))
        assert reach(d_sim, "a").tied_with == ("b", "c", "d")
        assert reach(d_sim, "b").tied_with == ("a", "c", "d")
        assert reach(d_sim, "d").tied_with == ("a", "b", "c")

        d_chain = base.with_layout(tied(rep_ab)).with_layout(tied(rep_bc))
        assert reach(d_chain, "a").tied_with == ("b", "c")
        assert reach(d_chain, "c").tied_with == ("a", "b")

        # Bridge through a tensor absent from donor still connects present endpoints without phantom
        rep_a_ghost = AliasReport(
            groups=(AliasGroup("a", ("a", "ghost"), "equal_content", 16),),
            total_params_saved=16,
        )
        rep_ghost_d = AliasReport(
            groups=(AliasGroup("d", ("d", "ghost"), "equal_content", 16),),
            total_params_saved=16,
        )
        d_bridge = base.with_layout(tied(rep_a_ghost), tied(rep_ghost_d))
        assert reach(d_bridge, "a").tied_with == ("d",)
        assert reach(d_bridge, "d").tied_with == ("a",)


def test_direct_block_scaled_and_tied_reach_validate_region() -> None:
    """Direct calls to TiedLayout.reach() and BlockScaledLayout.reach() validate region."""
    info = TensorInfo(
        name="w",
        dtype=torch.float32,
        shape=(8, 16),
        file=0,
        offset=0,
        nbytes=8 * 16 * 4,
        stride=(16, 1),
        storage_key="w",
        extent_bytes=8 * 16 * 4,
    )
    t_spec = tied(AliasReport(groups=(), total_params_saved=0))
    bs_spec = block_scaled("w", group=4, dim=-1)

    valid_reg = Region((Slice(0, 4, 1), Slice(0, 8, 1)))
    oob_reg = Region((Slice(0, 99, 1), Slice(0, 8, 1)))
    wrong_rank_reg = Region((Slice(0, 4, 1),))

    for spec in (t_spec, bs_spec):
        assert spec.reach("w", info, None) == ()
        assert spec.reach("w", info, valid_reg) == ()

        with pytest.raises(DonorError) as ei_type:
            spec.reach("w", info, "not_a_region")  # type: ignore[arg-type]
        assert ei_type.value.code == "donor.layout"

        with pytest.raises(RegionError):
            spec.reach("w", info, oob_reg)

        with pytest.raises(RegionError):
            spec.reach("w", info, wrong_rank_reg)


def test_fused_qkv_rejects_kv_heads_greater_than_heads() -> None:
    """fused_qkv enforces kv_heads <= heads for both qkv and interleaved orders."""
    for order in ("qkv", "interleaved"):
        with pytest.raises(DonorError) as ei:
            fused_qkv("w", heads=4, head_dim=8, kv_heads=6, order=order)  # type: ignore[arg-type]
        assert ei.value.code == "donor.layout"

    # kv_heads <= heads allowed in "qkv" even when heads % kv_heads != 0
    spec_qkv = fused_qkv("w", heads=5, head_dim=8, kv_heads=2, order="qkv")
    assert spec_qkv.kv_heads == 2

    # interleaved still enforces heads % kv_heads == 0
    with pytest.raises(DonorError) as ei_int:
        fused_qkv("w", heads=5, head_dim=8, kv_heads=2, order="interleaved")
    assert ei_int.value.code == "donor.layout"
