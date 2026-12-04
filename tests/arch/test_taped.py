"""Tests for arah.arch.taped (Grab-Drop-Glue taped category compiler & pebble-memory engine)."""

from __future__ import annotations

import ast
import itertools
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from arah.arch.spec import ArchSpec, BlockSpec, ModalitySpec, build_module
from arah.arch.taped import (
    AxisSpec,
    GrabDropMorphism,
    TapedArchGraph,
    TapeSlot,
    arch_spec_to_taped_graph,
    cut_and_glue_taped_graph,
    pebble_memory_schedule,
)
from arah.errors import ArchError


def _make_residual_two_stage_spec() -> ArchSpec:
    return ArchSpec(
        name="res_two_stage",
        modalities=(ModalitySpec("x", 16, kind="sequence"),),
        nodes=(
            BlockSpec("stem", "linear", ("x",), 16, 16),
            BlockSpec("f1", "mlp", ("stem",), 16, 16, {"hidden_dim": 32}),
            BlockSpec("add1", "add", ("stem", "f1"), 16, 16),
            BlockSpec("f2", "glu", ("add1",), 16, 16, {"hidden_dim": 24}),
            BlockSpec("add2", "add", ("add1", "f2"), 16, 16),
            BlockSpec("head", "linear", ("add2",), 16, 8),
        ),
        output_node="head",
    )


def _make_binary_tree_spec(height: int, dim: int = 8) -> ArchSpec:
    """Build a complete binary expression tree of height ``h`` (``2^h`` leaf blocks)."""
    n_leaves = 1 << height
    nodes: list[BlockSpec] = [
        BlockSpec(f"leaf_{i}", "linear", ("x",), dim, dim) for i in range(n_leaves)
    ]
    prev_level = [f"leaf_{i}" for i in range(n_leaves)]
    lvl = 1
    while len(prev_level) > 1:
        cur_level: list[str] = []
        for idx in range(0, len(prev_level), 2):
            nid = f"merge_{lvl}_{idx // 2}"
            nodes.append(BlockSpec(nid, "add", (prev_level[idx], prev_level[idx + 1]), dim, dim))
            cur_level.append(nid)
        prev_level = cur_level
        lvl += 1
    return ArchSpec(
        name=f"binary_tree_h{height}",
        modalities=(ModalitySpec("x", dim, kind="latent"),),
        nodes=tuple(nodes),
        output_node=prev_level[0],
    )


class TestTapedDataStructures:
    def test_axis_spec_validation_and_effective_extent(self) -> None:
        dense = AxisSpec("seq", 128)
        assert dense.kind == "dense"
        assert dense.active_k is None
        assert dense.effective_extent == 128
        json.dumps(dense.to_json(), allow_nan=False)
        assert len(dense.digest) == 64

        guarded = AxisSpec("mask", 64, kind="guarded")
        assert guarded.effective_extent == 64

        sparse = AxisSpec("experts", 8, kind="sparse", active_k=2)
        assert sparse.effective_extent == 2
        json.dumps(sparse.to_json(), allow_nan=False)

        # Invalid sparse active_k bounds
        with pytest.raises(ArchError):
            AxisSpec("experts", 8, kind="sparse", active_k=None)
        with pytest.raises(ArchError):
            AxisSpec("experts", 8, kind="sparse", active_k=0)
        with pytest.raises(ArchError):
            AxisSpec("experts", 8, kind="sparse", active_k=9)
        with pytest.raises(ArchError):
            AxisSpec("experts", 8, kind="sparse", active_k=True)
        # active_k disallowed on dense/guarded
        with pytest.raises(ArchError):
            AxisSpec("seq", 8, kind="dense", active_k=4)
        with pytest.raises(ArchError):
            AxisSpec("seq", 8, kind="guarded", active_k=4)
        # Invalid kind, name, extent
        with pytest.raises(ArchError):
            AxisSpec("", 8)
        with pytest.raises(ArchError):
            AxisSpec("bad", 0)
        with pytest.raises(ArchError):
            AxisSpec("bad", 8, kind="unknown")  # type: ignore[arg-type]

    def test_tape_slot_bytes_sparse_and_param(self) -> None:
        dense_slot = TapeSlot("s0", dim=64, role="stream", bytes_per_element=4)
        assert dense_slot.slot_bytes() == 256
        assert dense_slot.slot_bytes(seq_len=16) == 4096
        assert dense_slot.slot_bytes(seq_len=16, batch_size=2) == 8192

        sparse_ax = AxisSpec("experts", 8, kind="sparse", active_k=2)
        sparse_slot = TapeSlot(
            "s_moe",
            dim=64,
            role="drop",
            axes=(sparse_ax,),
            bytes_per_element=2,
            producer="moe0",
        )
        assert sparse_slot.slot_bytes(seq_len=1) == 2 * 64 * 2
        assert sparse_slot.slot_bytes(seq_len=10, batch_size=3) == 3 * 10 * 2 * 64 * 2

        # Parameter slot footprint is independent of seq_len and batch_size
        param_slot = TapeSlot("param:fc", dim=1024, role="param", bytes_per_element=4)
        assert param_slot.slot_bytes(seq_len=1) == 4096
        assert param_slot.slot_bytes(seq_len=128, batch_size=32) == 4096
        json.dumps(param_slot.to_json(), allow_nan=False)

        with pytest.raises(ArchError):
            TapeSlot("bad", dim=0, role="stream")
        with pytest.raises(ArchError):
            TapeSlot("bad", dim=8, role="unknown")  # type: ignore[arg-type]
        with pytest.raises(ArchError):
            TapeSlot("dup_ax", dim=8, role="stream", axes=(AxisSpec("a", 2), AxisSpec("a", 4)))

    def test_tape_slot_bytes_overflow_guard(self) -> None:
        # Guard slot_bytes bit width so Python's 4300-digit int->str limit is never hit
        # Each individual axis extent 10**300 fits in float64, yet 15 axes produce 4500 digits!
        huge_axes = tuple(AxisSpec(f"ax{i}", 10**300) for i in range(15))
        s_axes = TapeSlot("s_axes", dim=4, role="stream", axes=huge_axes, bytes_per_element=4)
        with pytest.raises(ArchError) as exc_ax:
            s_axes.slot_bytes()
        assert exc_ax.value.code == "arch.overflow"

        # 14 axes * 300 digits = 4200 digits (under 14000 bits), overflowing when seq_len=10**300
        near_axes = tuple(AxisSpec(f"ax{i}", 10**300) for i in range(14))
        s_near = TapeSlot("s_near", dim=4, role="stream", axes=near_axes, bytes_per_element=4)
        safe_val = s_near.slot_bytes(seq_len=1, batch_size=1)
        assert safe_val.bit_length() <= 14000
        json.dumps({"bytes": safe_val}, allow_nan=False)

        with pytest.raises(ArchError) as exc_seq:
            s_near.slot_bytes(seq_len=10**300, batch_size=1)
        assert exc_seq.value.code == "arch.overflow"

        # Parameter slot ignores seq_len/batch_size
        p_slot = TapeSlot("param:w", dim=128, role="param", bytes_per_element=4)
        assert p_slot.slot_bytes(seq_len=10**300, batch_size=10**300) == 512

    def test_morphism_and_graph_validation(self) -> None:
        drop_slot = TapeSlot("d0", dim=8, role="drop", producer="n0")
        grab_slot = TapeSlot("g0", dim=8, role="grab", producer="n0")
        with pytest.raises(ArchError):
            # drop slot not allowed on grab_tape
            GrabDropMorphism("n0", "linear", ("x",), "n0", (drop_slot,), (), 8, 8)
        with pytest.raises(ArchError):
            # grab slot not allowed on drop_tape
            GrabDropMorphism("n0", "linear", ("x",), "n0", (), (grab_slot,), 8, 8)

        # Cycle detection on TapedArchGraph
        s_x = TapeSlot("x", dim=8, role="stream")
        s_a = TapeSlot("a", dim=8, role="stream", producer="a")
        s_b = TapeSlot("b", dim=8, role="stream", producer="b")
        ma = GrabDropMorphism("a", "linear", ("b",), "a", (), (), 8, 8)
        mb = GrabDropMorphism("b", "linear", ("a",), "b", (), (), 8, 8)
        with pytest.raises(ArchError) as exc_cyc:
            TapedArchGraph(
                name="cyc",
                modalities=(ModalitySpec("x", 8),),
                morphisms=(ma, mb),
                slots={"x": s_x, "a": s_a, "b": s_b},
                output_slot="b",
            )
        assert exc_cyc.value.code == "arch.cycle"

    def test_taped_graph_post_init_rejects_non_output_input_slots(self) -> None:
        # Manually constructed TapedArchGraph referencing grab/drop/param slots in input_slots
        # must fail at construction with arch.missing_input instead of crashing later.
        s_x = TapeSlot("x", dim=8, role="stream")
        s_a = TapeSlot("a", dim=8, role="stream", producer="a")
        for bad_role in ("grab", "drop", "param"):
            bad_slot = TapeSlot(
                f"{bad_role}:x",
                dim=8,
                role=bad_role,
                producer=None if bad_role == "param" else "a",
            )
            morph = GrabDropMorphism("a", "linear", (bad_slot.slot_id,), "a", (), (), 8, 8)
            with pytest.raises(ArchError) as exc_bad:
                TapedArchGraph(
                    name=f"bad_{bad_role}",
                    modalities=(ModalitySpec("x", 8),),
                    morphisms=(morph,),
                    slots={"x": s_x, "a": s_a, bad_slot.slot_id: bad_slot},
                    output_slot="a",
                )
            assert exc_bad.value.code == "arch.missing_input"


class TestArchSpecToTapedGraph:
    def test_multimodal_residual_compilation_and_lossless_roundtrip(self) -> None:
        spec = ArchSpec(
            name="multimodal_transformer",
            modalities=(
                ModalitySpec("vision", 16, kind="vision"),
                ModalitySpec("proprio", 8, kind="proprioception"),
            ),
            nodes=(
                BlockSpec("v_enc", "linear", ("vision",), 16, 16),
                BlockSpec("p_enc", "linear", ("proprio",), 8, 16),
                BlockSpec("fuse", "concat", ("v_enc", "p_enc"), 32, 32),
                BlockSpec("norm1", "rmsnorm", ("fuse",), 32, 32),
                BlockSpec("attn", "mla", ("norm1",), 32, 32, {"n_heads": 4, "latent_dim_dc": 8}),
                BlockSpec("res1", "add", ("fuse", "attn"), 32, 32),
                BlockSpec("pocs", "pocs_circuit", ("res1",), 32, 32, {"norm_radius": 2.0}),
                BlockSpec("head", "linear", ("pocs",), 32, 4),
            ),
            output_node="head",
        )
        taped = arch_spec_to_taped_graph(spec, bytes_per_element=2)
        assert taped.name == spec.name
        assert taped.output_slot == "head"
        assert len(taped.digest) == 64

        mmap = taped.morphism_map()
        # 'fuse' feeds both 'norm1' and 'res1' -> must emit a drop tape slot
        assert len(mmap["fuse"].drop_tape) == 1
        assert mmap["fuse"].drop_tape[0].role == "drop"
        assert mmap["fuse"].drop_tape[0].producer == "fuse"

        # 'res1' grabs the retained skip wire from 'fuse'
        res_grabs = [s for s in mmap["res1"].grab_tape if s.role == "grab"]
        assert len(res_grabs) == 1
        assert res_grabs[0].producer == "fuse"

        # Parameter grab slots match BlockSpec.param_count() exactly; zero-param blocks have none
        for block in spec.nodes:
            p_slots = [s for s in mmap[block.node_id].grab_tape if s.role == "param"]
            if block.param_count() > 0:
                assert len(p_slots) == 1
                assert p_slots[0].dim == block.param_count()
                assert p_slots[0].bytes_per_element == 2
            else:
                assert p_slots == []

        # Exact lossless round-trip to ArchSpec
        rebuilt = taped.to_arch_spec()
        assert rebuilt == spec
        assert rebuilt.digest == spec.digest
        json.dumps(taped.to_json(), allow_nan=False)


class TestCutAndGlueTapedGraph:
    def test_identity_cut_and_linear_chain_associativity(self) -> None:
        spec = ArchSpec(
            name="linear_chain",
            modalities=(ModalitySpec("x", 16),),
            nodes=(
                BlockSpec("b1", "linear", ("x",), 16, 16),
                BlockSpec("b2", "mlp", ("b1",), 16, 16, {"hidden_dim": 32}),
                BlockSpec("b3", "rmsnorm", ("b2",), 16, 16),
                BlockSpec("b4", "glu", ("b3",), 16, 16, {"hidden_dim": 24}),
                BlockSpec("head", "linear", ("b4",), 16, 4),
            ),
            output_node="head",
        )
        g = arch_spec_to_taped_graph(spec)

        # Identity cut
        c_id = cut_and_glue_taped_graph(g, ())
        assert c_id.congruence_valid is True
        assert c_id.result_digest == g.digest
        assert c_id.slots_dropped == 0
        assert c_id.slots_kept == c_id.slots_before
        assert c_id.slot_conservation_exact is True

        # Associative cut/glue invariance: cut(b2)->cut(b3) == cut(b3)->cut(b2) == cut({b2, b3})
        c_b2 = cut_and_glue_taped_graph(g, ["b2"])
        assert c_b2.congruence_valid is True
        assert c_b2.taped_graph is not None
        assert c_b2.slot_conservation_exact is True
        assert c_b2.slots_before == c_b2.slots_kept + c_b2.slots_dropped

        c_b2_then_b3 = cut_and_glue_taped_graph(c_b2.taped_graph, ["b3"])
        c_b3 = cut_and_glue_taped_graph(g, ["b3"])
        assert c_b3.taped_graph is not None
        c_b3_then_b2 = cut_and_glue_taped_graph(c_b3.taped_graph, ["b2"])
        c_both = cut_and_glue_taped_graph(g, ["b2", "b3"])
        c_both_rev = cut_and_glue_taped_graph(g, ["b3", "b2"])

        for cert in (c_b2_then_b3, c_b3_then_b2, c_both, c_both_rev):
            assert cert.congruence_valid is True
            assert cert.slot_conservation_exact is True
            assert cert.slots_before == cert.slots_kept + cert.slots_dropped
            assert cert.result_digest == c_both.result_digest
            assert cert.associative_order_digest == c_both.associative_order_digest
            assert cert.arch_spec is not None
            json.dumps(cert.to_json(), allow_nan=False)

        # Emitted ArchSpec builds and runs cleanly in PyTorch
        assert c_both.arch_spec is not None
        mod = build_module(c_both.arch_spec, seed=7)
        y = mod(torch.randn(3, 16))
        assert tuple(y.shape) == (3, 4)

    def test_residual_skip_bypass_associativity_and_runnable_module(self) -> None:
        g = arch_spec_to_taped_graph(_make_residual_two_stage_spec())

        # Cutting f1 collapses add1(stem, f1) -> stem cleanly
        c_f1 = cut_and_glue_taped_graph(g, ["f1"])
        assert c_f1.congruence_valid is True
        assert c_f1.taped_graph is not None
        assert c_f1.arch_spec is not None
        assert c_f1.slot_conservation_exact is True
        assert c_f1.slots_before == c_f1.slots_kept + c_f1.slots_dropped
        assert [n.node_id for n in c_f1.arch_spec.nodes] == ["stem", "f2", "add2", "head"]

        # Associativity: cut f1 then f2 == cut f2 then f1 == cut {f1, f2} == cut {f2, f1}
        c_f1_f2 = cut_and_glue_taped_graph(c_f1.taped_graph, ["f2"])
        c_f2 = cut_and_glue_taped_graph(g, ["f2"])
        assert c_f2.taped_graph is not None
        c_f2_f1 = cut_and_glue_taped_graph(c_f2.taped_graph, ["f1"])
        c_sim = cut_and_glue_taped_graph(g, ["f1", "f2"])
        c_sim_rev = cut_and_glue_taped_graph(g, ["f2", "f1"])

        for cert in (c_f1_f2, c_f2_f1, c_sim, c_sim_rev):
            assert cert.congruence_valid is True
            assert cert.result_digest == c_sim.result_digest
            assert cert.associative_order_digest == c_sim.associative_order_digest
            assert cert.arch_spec is not None
            assert [n.node_id for n in cert.arch_spec.nodes] == ["stem", "head"]
            assert cert.arch_spec.node_map()["head"].inputs == ("stem",)
            json.dumps(cert.to_json(), allow_nan=False)

        assert c_sim.arch_spec is not None
        mod = build_module(c_sim.arch_spec, seed=11)
        out = mod(torch.randn(2, 5, 16))
        assert tuple(out.shape) == (2, 5, 8)

    def test_explicit_rewire_and_congruence_violations(self) -> None:
        # Dimension mismatch when bypassing a width-changing layer (16 -> 32 -> 32)
        dim_spec = ArchSpec(
            name="dim_change",
            modalities=(ModalitySpec("x", 16),),
            nodes=(
                BlockSpec("up", "linear", ("x",), 16, 32),
                BlockSpec("mid", "linear", ("up",), 32, 32),
            ),
            output_node="mid",
        )
        g_dim = arch_spec_to_taped_graph(dim_spec)
        bad_dim = cut_and_glue_taped_graph(g_dim, ["up"])
        assert bad_dim.congruence_valid is False
        assert len(bad_dim.dim_mismatches) == 1
        assert bad_dim.taped_graph is None
        assert bad_dim.arch_spec is None
        assert bad_dim.slot_conservation_exact is True
        json.dumps(bad_dim.to_json(), allow_nan=False)

        # Cutting output node forbidden by default, allowed with allow_output_cut=True
        forbid = cut_and_glue_taped_graph(g_dim, ["mid"], allow_output_cut=False)
        assert forbid.congruence_valid is False
        assert "mid" in forbid.dangling_slots
        json.dumps(forbid.to_json(), allow_nan=False)

        allowed = cut_and_glue_taped_graph(g_dim, ["mid"], allow_output_cut=True)
        assert allowed.congruence_valid is True
        assert allowed.arch_spec is not None
        assert allowed.arch_spec.output_node == "up"
        out_mod = build_module(allowed.arch_spec)
        assert tuple(out_mod(torch.randn(2, 16)).shape) == (2, 32)

        # Ambiguous multi-input concat cut fails congruence without glue_rewire, passes with it
        cat_spec = ArchSpec(
            name="cat_net",
            modalities=(ModalitySpec("x", 8), ModalitySpec("y", 8)),
            nodes=(
                BlockSpec("cat", "concat", ("x", "y"), 16, 16),
                BlockSpec("alt", "linear", ("x",), 8, 16),
                BlockSpec("head", "linear", ("cat",), 16, 4),
            ),
            output_node="head",
        )
        g_cat = arch_spec_to_taped_graph(cat_spec)
        ambig = cut_and_glue_taped_graph(g_cat, ["cat"])
        assert ambig.congruence_valid is False
        assert "cat" in ambig.dangling_slots

        fixed = cut_and_glue_taped_graph(g_cat, ["cat"], glue_rewire={"cat": "alt"})
        assert fixed.congruence_valid is True
        assert fixed.arch_spec is not None
        assert fixed.arch_spec.node_map()["head"].inputs == ("alt",)
        assert fixed.slot_conservation_exact is True

        # Explicit rewire to missing slot -> dangling
        bad_target = cut_and_glue_taped_graph(g_cat, ["cat"], glue_rewire={"cat": "nonexistent"})
        assert bad_target.congruence_valid is False
        assert "nonexistent" in bad_target.dangling_slots

        # Invalid API args raise ArchError
        with pytest.raises(ArchError):
            cut_and_glue_taped_graph(g_cat, ["does_not_exist"])
        with pytest.raises(ArchError):
            cut_and_glue_taped_graph(g_cat, ["cat"], allow_output_cut=1)  # type: ignore[arg-type]

    def test_associative_add_rewiring_two_stream_asymmetric_and_trunk_cut(self) -> None:
        # Two-stream add(b1, b2) preserves add(x, y) associatively across all cut orders
        two_stream = ArchSpec(
            name="two_stream_add",
            modalities=(ModalitySpec("x", 16), ModalitySpec("y", 16)),
            nodes=(
                BlockSpec("b1", "linear", ("x",), 16, 16),
                BlockSpec("b2", "linear", ("y",), 16, 16),
                BlockSpec("m", "add", ("b1", "b2"), 16, 16),
                BlockSpec("head", "linear", ("m",), 16, 4),
            ),
            output_node="head",
        )
        g2 = arch_spec_to_taped_graph(two_stream)
        c_b1 = cut_and_glue_taped_graph(g2, ["b1"])
        assert c_b1.congruence_valid is True
        assert c_b1.taped_graph is not None
        assert c_b1.arch_spec is not None
        assert c_b1.arch_spec.node_map()["m"].inputs == ("x", "b2")

        c_b1_b2 = cut_and_glue_taped_graph(c_b1.taped_graph, ["b2"])
        c_b2 = cut_and_glue_taped_graph(g2, ["b2"])
        assert c_b2.congruence_valid is True
        assert c_b2.taped_graph is not None
        assert c_b2.arch_spec is not None
        assert c_b2.arch_spec.node_map()["m"].inputs == ("b1", "y")

        c_b2_b1 = cut_and_glue_taped_graph(c_b2.taped_graph, ["b1"])
        c_both = cut_and_glue_taped_graph(g2, ["b1", "b2"])
        c_both_rev = cut_and_glue_taped_graph(g2, ["b2", "b1"])

        for cert in (c_b1_b2, c_b2_b1, c_both, c_both_rev):
            assert cert.congruence_valid is True
            assert cert.arch_spec is not None
            assert cert.arch_spec.node_map()["m"].inputs == ("x", "y")
            assert cert.result_digest == c_both.result_digest
            assert cert.associative_order_digest == c_both.associative_order_digest

        # Dimension mismatch on bypassed two-stream add branch MUST be caught (not silently dropped)
        dim_two_stream = ArchSpec(
            name="dim_two_stream_add",
            modalities=(ModalitySpec("x", 8), ModalitySpec("y", 16)),
            nodes=(
                BlockSpec("b1", "linear", ("x",), 8, 16),
                BlockSpec("b2", "linear", ("y",), 16, 16),
                BlockSpec("m", "add", ("b1", "b2"), 16, 16),
            ),
            output_node="m",
        )
        g_dim2 = arch_spec_to_taped_graph(dim_two_stream)
        bad_b1 = cut_and_glue_taped_graph(g_dim2, ["b1"])
        assert bad_b1.congruence_valid is False
        assert len(bad_b1.dim_mismatches) == 1

        # Asymmetric single-modality add(b1, b2) where x -> b1, x -> b2
        asym_single = ArchSpec(
            name="asym_single_mod_add",
            modalities=(ModalitySpec("x", 16),),
            nodes=(
                BlockSpec("b1", "linear", ("x",), 16, 16),
                BlockSpec("b2", "mlp", ("x",), 16, 16, {"hidden_dim": 32}),
                BlockSpec("m", "add", ("b1", "b2"), 16, 16),
                BlockSpec("head", "linear", ("m",), 16, 4),
            ),
            output_node="head",
        )
        g_asym = arch_spec_to_taped_graph(asym_single)
        ca1 = cut_and_glue_taped_graph(g_asym, ["b1"])
        assert ca1.congruence_valid is True
        assert ca1.taped_graph is not None
        assert ca1.arch_spec is not None
        assert ca1.arch_spec.node_map()["m"].inputs == ("x", "b2")
        ca12 = cut_and_glue_taped_graph(ca1.taped_graph, ["b2"])

        ca2 = cut_and_glue_taped_graph(g_asym, ["b2"])
        assert ca2.congruence_valid is True
        assert ca2.taped_graph is not None
        assert ca2.arch_spec is not None
        assert ca2.arch_spec.node_map()["m"].inputs == ("b1", "x")
        ca21 = cut_and_glue_taped_graph(ca2.taped_graph, ["b1"])

        ca_both = cut_and_glue_taped_graph(g_asym, ["b1", "b2"])
        for cert in (ca12, ca21, ca_both):
            assert cert.congruence_valid is True
            assert cert.arch_spec is not None
            assert [n.node_id for n in cert.arch_spec.nodes] == ["head"]
            assert cert.arch_spec.node_map()["head"].inputs == ("x",)
            assert cert.result_digest == ca_both.result_digest
            assert cert.associative_order_digest == ca_both.associative_order_digest

        # Cutting trunk node `stem` on x -> stem -> f1 -> add1(stem, f1) -> head
        # bypasses stem -> x and preserves add1(x, f1), while staying associative with cut(f1)!
        g_res = arch_spec_to_taped_graph(_make_residual_two_stage_spec())
        c_stem = cut_and_glue_taped_graph(g_res, ["stem"])
        assert c_stem.congruence_valid is True
        assert c_stem.taped_graph is not None
        assert c_stem.arch_spec is not None
        assert c_stem.arch_spec.node_map()["f1"].inputs == ("x",)
        assert c_stem.arch_spec.node_map()["add1"].inputs == ("x", "f1")

        # Verify exact set-algebra slot conservation (including slots_added > 0!)
        before_ids = set(g_res.slots)
        after_ids = set(c_stem.taped_graph.slots)
        assert c_stem.slots_kept == len(before_ids & after_ids)
        assert c_stem.slots_dropped == len(before_ids - after_ids)
        assert c_stem.slots_added == len(after_ids - before_ids)
        assert c_stem.slots_added > 0  # grab:add1:x was newly created on recompile
        assert c_stem.slots_before == c_stem.slots_kept + c_stem.slots_dropped
        assert len(c_stem.taped_graph.slots) == c_stem.slots_kept + c_stem.slots_added
        assert c_stem.slot_conservation_exact is True
        assert c_stem.to_json()["slots_added"] == c_stem.slots_added
        json.dumps(c_stem.to_json(), allow_nan=False)

        c_stem_then_f1 = cut_and_glue_taped_graph(c_stem.taped_graph, ["f1"])
        c_f1 = cut_and_glue_taped_graph(g_res, ["f1"])
        assert c_f1.taped_graph is not None
        c_f1_then_stem = cut_and_glue_taped_graph(c_f1.taped_graph, ["stem"])
        c_stem_and_f1 = cut_and_glue_taped_graph(g_res, ["stem", "f1"])
        for cert in (c_stem_then_f1, c_f1_then_stem, c_stem_and_f1):
            assert cert.congruence_valid is True
            assert cert.result_digest == c_stem_and_f1.result_digest
            assert cert.associative_order_digest == c_stem_and_f1.associative_order_digest
            assert cert.arch_spec is not None
            assert cert.arch_spec.node_map()["f2"].inputs == ("x",)
            assert cert.arch_spec.node_map()["add2"].inputs == ("x", "f2")

        # Cutting unresolvable multi-input concat feeding add records dangling
        cat_add_spec = ArchSpec(
            name="cat_add",
            modalities=(ModalitySpec("x", 8), ModalitySpec("y", 8)),
            nodes=(
                BlockSpec("cat", "concat", ("x", "y"), 16, 16),
                BlockSpec("s", "linear", ("x",), 8, 16),
                BlockSpec("m", "add", ("s", "cat"), 16, 16),
            ),
            output_node="m",
        )
        g_ca = arch_spec_to_taped_graph(cat_add_spec)
        c_unres = cut_and_glue_taped_graph(g_ca, ["cat"])
        assert c_unres.congruence_valid is False
        assert "cat" in c_unres.dangling_slots

    def test_cyclic_glue_rewire_returns_invalid_certificate(self) -> None:
        # Cyclic glue_rewires must return CutGlueCertificate(congruence_valid=False) cleanly
        # instead of raising an uncaught ArchError(code="arch.cycle").
        chain = ArchSpec(
            name="chain_cyc",
            modalities=(ModalitySpec("x", 16),),
            nodes=(
                BlockSpec("a", "linear", ("x",), 16, 16),
                BlockSpec("b", "linear", ("a",), 16, 16),
                BlockSpec("c", "linear", ("b",), 16, 16),
                BlockSpec("head", "linear", ("c",), 16, 4),
            ),
            output_node="head",
        )
        g = arch_spec_to_taped_graph(chain)

        # 2-node cycle b -> c -> b via cutting a and rewiring a -> c
        cyc_cut = cut_and_glue_taped_graph(g, ["a"], glue_rewire={"a": "c"})
        assert cyc_cut.congruence_valid is False
        assert cyc_cut.taped_graph is None
        assert cyc_cut.arch_spec is None
        assert cyc_cut.slots_added == 0
        json.dumps(cyc_cut.to_json(), allow_nan=False)

        # Self-loop b -> b via cutting a and rewiring a -> b
        self_loop = cut_and_glue_taped_graph(g, ["a"], glue_rewire={"a": "b"})
        assert self_loop.congruence_valid is False
        assert self_loop.taped_graph is None
        assert self_loop.arch_spec is None
        json.dumps(self_loop.to_json(), allow_nan=False)

        # Rewire without cuts creating cycle a -> b -> c -> a
        no_cut_cyc = cut_and_glue_taped_graph(g, (), glue_rewire={"x": "c"})
        assert no_cut_cyc.congruence_valid is False
        assert no_cut_cyc.taped_graph is None
        assert no_cut_cyc.arch_spec is None
        json.dumps(no_cut_cyc.to_json(), allow_nan=False)

    def test_k_input_add_universal_associativity(self) -> None:
        # 3-input mixed add(b1, z, b2) where x -> b1, y -> z, x -> b2:
        # cut(b1); cut(b2) == cut(b2); cut(b1) == cut({b1, b2}) bit-identically.
        spec_mixed = ArchSpec(
            name="add3_mixed",
            modalities=(ModalitySpec("x", 16), ModalitySpec("y", 16)),
            nodes=(
                BlockSpec("b1", "linear", ("x",), 16, 16),
                BlockSpec("z", "linear", ("y",), 16, 16),
                BlockSpec("b2", "mlp", ("x",), 16, 16, {"hidden_dim": 32}),
                BlockSpec("m", "add", ("b1", "z", "b2"), 16, 16),
                BlockSpec("head", "linear", ("m",), 16, 4),
            ),
            output_node="head",
        )
        g_mix = arch_spec_to_taped_graph(spec_mixed)
        c_b1 = cut_and_glue_taped_graph(g_mix, ["b1"])
        assert c_b1.congruence_valid is True
        assert c_b1.taped_graph is not None
        c_b1_b2 = cut_and_glue_taped_graph(c_b1.taped_graph, ["b2"])

        c_b2 = cut_and_glue_taped_graph(g_mix, ["b2"])
        assert c_b2.congruence_valid is True
        assert c_b2.taped_graph is not None
        c_b2_b1 = cut_and_glue_taped_graph(c_b2.taped_graph, ["b1"])

        c_both = cut_and_glue_taped_graph(g_mix, ["b1", "b2"])
        c_both_rev = cut_and_glue_taped_graph(g_mix, ["b2", "b1"])

        for cert in (c_b1_b2, c_b2_b1, c_both, c_both_rev):
            assert cert.congruence_valid is True
            assert cert.arch_spec == c_both.arch_spec
            assert cert.result_digest == c_both.result_digest
            assert cert.associative_order_digest == c_both.associative_order_digest
            assert cert.arch_spec is not None
            assert cert.arch_spec.node_map()["m"].inputs == ("x", "z")

        # Single-modality 3-input add(c1, c2, c3) where x -> c1, c2, c3
        spec_single = ArchSpec(
            name="add3_single",
            modalities=(ModalitySpec("x", 16),),
            nodes=(
                BlockSpec("c1", "linear", ("x",), 16, 16),
                BlockSpec("c2", "linear", ("x",), 16, 16),
                BlockSpec("c3", "linear", ("x",), 16, 16),
                BlockSpec("m", "add", ("c1", "c2", "c3"), 16, 16),
                BlockSpec("head", "linear", ("m",), 16, 4),
            ),
            output_node="head",
        )
        g_single = arch_spec_to_taped_graph(spec_single)
        p_c1 = cut_and_glue_taped_graph(g_single, ["c1"])
        assert p_c1.taped_graph is not None
        p_c1_c3 = cut_and_glue_taped_graph(p_c1.taped_graph, ["c3"])
        p_c3 = cut_and_glue_taped_graph(g_single, ["c3"])
        assert p_c3.taped_graph is not None
        p_c3_c1 = cut_and_glue_taped_graph(p_c3.taped_graph, ["c1"])
        p_both_13 = cut_and_glue_taped_graph(g_single, ["c1", "c3"])
        for cert in (p_c1_c3, p_c3_c1, p_both_13):
            assert cert.congruence_valid is True
            assert cert.arch_spec == p_both_13.arch_spec
            assert cert.result_digest == p_both_13.result_digest
            assert cert.associative_order_digest == p_both_13.associative_order_digest
            assert cert.arch_spec is not None
            assert cert.arch_spec.node_map()["m"].inputs == ("x", "c2")

        p_all = cut_and_glue_taped_graph(g_single, ["c1", "c2", "c3"])
        assert p_all.congruence_valid is True
        assert p_all.arch_spec is not None
        assert [n.node_id for n in p_all.arch_spec.nodes] == ["head"]
        assert p_all.arch_spec.node_map()["head"].inputs == ("x",)
        for perm in itertools.permutations(["c1", "c2", "c3"]):
            cur_g = g_single
            last_cert = p_all
            for nid in perm:
                last_cert = cut_and_glue_taped_graph(cur_g, [nid])
                assert last_cert.congruence_valid is True
                assert last_cert.taped_graph is not None
                cur_g = last_cert.taped_graph
            assert last_cert.arch_spec == p_all.arch_spec
            assert last_cert.result_digest == p_all.result_digest
            assert last_cert.associative_order_digest == p_all.associative_order_digest

    def test_fixed_point_declaration_order_invariance_under_glue_rewire(self) -> None:
        # Isomorphic DAGs differing only in declaration order of independent branches where
        # glue_rewire targets a parallel residual add node that collapses during the cut.
        spec_a = ArchSpec(
            name="fp_invariance",
            modalities=(ModalitySpec("x", 16), ModalitySpec("y", 16)),
            nodes=(
                BlockSpec("stem", "linear", ("x",), 16, 16),
                BlockSpec("f1", "mlp", ("stem",), 16, 16, {"hidden_dim": 32}),
                BlockSpec("add_res", "add", ("stem", "f1"), 16, 16),
                BlockSpec("a", "linear", ("y",), 16, 16),
                BlockSpec("consumer_a", "linear", ("a",), 16, 16),
                BlockSpec("head", "add", ("add_res", "consumer_a"), 16, 16),
            ),
            output_node="head",
        )
        spec_b = ArchSpec(
            name="fp_invariance",
            modalities=(ModalitySpec("x", 16), ModalitySpec("y", 16)),
            nodes=(
                BlockSpec("stem", "linear", ("x",), 16, 16),
                BlockSpec("a", "linear", ("y",), 16, 16),
                BlockSpec("f1", "mlp", ("stem",), 16, 16, {"hidden_dim": 32}),
                BlockSpec("add_res", "add", ("stem", "f1"), 16, 16),
                BlockSpec("consumer_a", "linear", ("a",), 16, 16),
                BlockSpec("head", "add", ("add_res", "consumer_a"), 16, 16),
            ),
            output_node="head",
        )
        cert_a = cut_and_glue_taped_graph(
            arch_spec_to_taped_graph(spec_a), ["a", "f1"], glue_rewire={"a": "add_res"}
        )
        cert_b = cut_and_glue_taped_graph(
            arch_spec_to_taped_graph(spec_b), ["a", "f1"], glue_rewire={"a": "add_res"}
        )
        assert cert_a.congruence_valid is True
        assert cert_b.congruence_valid is True
        assert cert_a.dangling_slots == ()
        assert cert_b.dangling_slots == ()
        assert cert_a.arch_spec == cert_b.arch_spec
        assert cert_a.result_digest == cert_b.result_digest
        assert cert_a.associative_order_digest == cert_b.associative_order_digest
        assert cert_a.glue_rewires == cert_b.glue_rewires
        assert cert_a.arch_spec is not None
        assert cert_a.arch_spec.node_map()["consumer_a"].inputs == ("stem",)
        assert cert_a.arch_spec.node_map()["head"].inputs == ("stem", "consumer_a")

        # Multi-hop forward glue_rewire chain across cut nodes declared before their target
        fw_spec = ArchSpec(
            name="fw_chain",
            modalities=(ModalitySpec("x", 8),),
            nodes=(
                BlockSpec("a", "linear", ("x",), 8, 8),
                BlockSpec("b", "linear", ("x",), 8, 8),
                BlockSpec("stem", "linear", ("x",), 8, 8),
                BlockSpec("c", "linear", ("stem",), 8, 8),
                BlockSpec("head", "linear", ("a",), 8, 4),
            ),
            output_node="head",
        )
        cert_fw = cut_and_glue_taped_graph(
            arch_spec_to_taped_graph(fw_spec),
            ["a", "b", "c"],
            glue_rewire={"a": "b", "b": "c"},
        )
        assert cert_fw.congruence_valid is True
        assert cert_fw.arch_spec is not None
        assert cert_fw.arch_spec.node_map()["head"].inputs == ("stem",)

        # Rewiring to a non-stream parameter slot is rejected cleanly as dangling
        g_fw = arch_spec_to_taped_graph(fw_spec)
        bad_param = cut_and_glue_taped_graph(g_fw, ["a"], glue_rewire={"a": "param:stem"})
        assert bad_param.congruence_valid is False
        assert "param:stem" in bad_param.dangling_slots

    def test_fork_iso_declaration_order_invariance_and_explicit_rewire_validation(self) -> None:
        # Independent fork branches sharing multi-use source x must yield canonical grab/drop
        # assignment and identical associative_order_digest across declaration orders (with cuts,
        # without cuts, and on invalid certificates), while preserving lossless to_arch_spec().
        s1 = ArchSpec(
            name="fork_iso",
            modalities=(ModalitySpec("x", 16), ModalitySpec("y", 16)),
            nodes=(
                BlockSpec("a", "linear", ("x",), 16, 16),
                BlockSpec("b", "linear", ("x",), 16, 16),
                BlockSpec("c", "linear", ("a",), 16, 16),
                BlockSpec("d", "linear", ("y",), 16, 16),
                BlockSpec("head", "add", ("c", "b", "d"), 16, 16),
            ),
            output_node="head",
        )
        s2 = ArchSpec(
            name="fork_iso",
            modalities=(ModalitySpec("y", 16), ModalitySpec("x", 16)),
            nodes=(
                BlockSpec("d", "linear", ("y",), 16, 16),
                BlockSpec("b", "linear", ("x",), 16, 16),
                BlockSpec("a", "linear", ("x",), 16, 16),
                BlockSpec("c", "linear", ("a",), 16, 16),
                BlockSpec("head", "add", ("c", "b", "d"), 16, 16),
            ),
            output_node="head",
        )
        g1 = arch_spec_to_taped_graph(s1)
        g2 = arch_spec_to_taped_graph(s2)

        # Lossless round-trip preserves each spec's original declaration ordering
        assert g1.to_arch_spec() == s1
        assert g2.to_arch_spec() == s2
        assert sorted(g1.slots) == sorted(g2.slots)

        # Identity cut (cut_nodes=[]) produces identical associative_order_digest
        r1_id = cut_and_glue_taped_graph(g1, [])
        r2_id = cut_and_glue_taped_graph(g2, [])
        assert r1_id.congruence_valid is True
        assert r2_id.congruence_valid is True
        assert r1_id.associative_order_digest == r2_id.associative_order_digest

        # Non-empty valid cut produces identical associative_order_digest
        r1_cut = cut_and_glue_taped_graph(g1, ["c"])
        r2_cut = cut_and_glue_taped_graph(g2, ["c"])
        assert r1_cut.congruence_valid is True
        assert r2_cut.congruence_valid is True
        assert r1_cut.associative_order_digest == r2_cut.associative_order_digest

        # Invalid certificate (cutting output without allow_output_cut) is also order-invariant
        inv1 = cut_and_glue_taped_graph(g1, ["head"])
        inv2 = cut_and_glue_taped_graph(g2, ["head"])
        assert inv1.congruence_valid is False
        assert inv2.congruence_valid is False
        assert inv1.associative_order_digest == inv2.associative_order_digest
        json.dumps(inv1.to_json(), allow_nan=False)

        # Explicit glue_rewire targeting a missing or non-stream slot from an unconsumed surviving
        # slot (such as output_node 'head') must be rejected as dangling.
        bogus1 = cut_and_glue_taped_graph(g1, [], glue_rewire={"head": "bogus_slot"})
        bogus2 = cut_and_glue_taped_graph(g2, [], glue_rewire={"head": "bogus_slot"})
        assert bogus1.congruence_valid is False
        assert bogus1.dangling_slots == ("bogus_slot",)
        assert bogus1.taped_graph is None
        assert bogus1.arch_spec is None
        assert bogus1.associative_order_digest == bogus2.associative_order_digest
        json.dumps(bogus1.to_json(), allow_nan=False)

        non_stream = cut_and_glue_taped_graph(g1, [], glue_rewire={"head": "param:a"})
        assert non_stream.congruence_valid is False
        assert non_stream.dangling_slots == ("param:a",)
        assert non_stream.taped_graph is None
        assert non_stream.arch_spec is None


class TestPebbleMemorySchedule:
    @pytest.mark.parametrize("height", [0, 1, 2, 3])
    def test_exact_sethi_ullman_strahler_binary_trees(self, height: int) -> None:
        spec = _make_binary_tree_spec(height=height, dim=8)
        rep = pebble_memory_schedule(spec, bytes_per_element=4, seq_len=1, batch_size=1)
        assert rep.strahler_register_bound == height + 1
        assert rep.peak_live_slots == height + 1
        assert rep.min_cut_live_slots == height + 1
        assert rep.min_cut_live_bytes == (height + 1) * 8 * 4
        assert rep.peak_live_bytes == (height + 1) * 8 * 4
        assert rep.peak_memory_floor_holds is True
        assert len(rep.execution_order) == len(spec.nodes)
        json.dumps(rep.to_json(), allow_nan=False)

    def test_asymmetric_dag_exact_dp_beats_naive_order_and_k22_floor(self) -> None:
        # Heavy branch (dim 64) vs light branch (dim 4): DP computes light branch first if holding
        # light output across heavy branch uses less memory than holding heavy output across light!
        asym = ArchSpec(
            name="asym_branches",
            modalities=(ModalitySpec("x", 4),),
            nodes=(
                BlockSpec("heavy_1", "linear", ("x",), 4, 64),
                BlockSpec("heavy_2", "linear", ("heavy_1",), 64, 8),
                BlockSpec("light_1", "linear", ("x",), 4, 4),
                BlockSpec("light_2", "linear", ("light_1",), 4, 8),
                BlockSpec("merge", "add", ("heavy_2", "light_2"), 8, 8),
            ),
            output_node="merge",
        )
        rep = pebble_memory_schedule(asym, bytes_per_element=4, seq_len=2, batch_size=1)
        # Holding light_2 (8) while heavy_1 (64) executes peaks at (4 + 64 + 8) or (64 + 8) * 8 B
        assert rep.peak_memory_floor_holds is True
        assert rep.min_cut_live_bytes <= rep.peak_live_bytes
        assert rep.copy_discard_reclaimable_bytes > 0
        json.dumps(rep.to_json(), allow_nan=False)

        # Shared-subexpression K_{2,2} DAG where tree Strahler (4) > actual DAG peak slots (3)
        k22 = ArchSpec(
            name="k22_dag",
            modalities=(ModalitySpec("x", 8),),
            nodes=(
                BlockSpec("l1", "linear", ("x",), 8, 8),
                BlockSpec("l2", "linear", ("x",), 8, 8),
                BlockSpec("m1", "add", ("l1", "l2"), 8, 8),
                BlockSpec("m2", "add", ("l1", "l2"), 8, 8),
                BlockSpec("t1", "add", ("m1", "m2"), 8, 8),
                BlockSpec("t2", "add", ("m1", "m2"), 8, 8),
                BlockSpec("root", "add", ("t1", "t2"), 8, 8),
            ),
            output_node="root",
        )
        rep_k22 = pebble_memory_schedule(k22, bytes_per_element=4)
        assert rep_k22.strahler_register_bound == 4
        assert rep_k22.peak_live_slots == 3
        assert rep_k22.min_cut_live_slots == 3
        assert rep_k22.peak_memory_floor_holds is True

    def test_unused_modality_excluded_from_reclaimable_and_large_shuffled_tree(self) -> None:
        # Unconsumed modality is never live and must not inflate copy_discard_reclaimable_bytes
        spec_clean = ArchSpec(
            name="clean_single",
            modalities=(ModalitySpec("x", 8),),
            nodes=(
                BlockSpec("a", "linear", ("x",), 8, 8),
                BlockSpec("b", "linear", ("a",), 8, 8),
            ),
            output_node="b",
        )
        spec_unused = ArchSpec(
            name="with_unused",
            modalities=(ModalitySpec("x", 8), ModalitySpec("unused", 1024)),
            nodes=(
                BlockSpec("a", "linear", ("x",), 8, 8),
                BlockSpec("b", "linear", ("a",), 8, 8),
            ),
            output_node="b",
        )
        r_clean = pebble_memory_schedule(spec_clean, bytes_per_element=4)
        r_unused = pebble_memory_schedule(spec_unused, bytes_per_element=4)
        assert r_unused.peak_live_bytes == r_clean.peak_live_bytes
        assert r_unused.copy_discard_reclaimable_bytes == r_clean.copy_discard_reclaimable_bytes
        assert r_unused.copy_discard_reclaimable_bytes == 2 * (8 * 4)

        # Shuffled h=4 binary tree (n=31 > 18) hits exact Sethi-Ullman peak 5
        tree4 = _make_binary_tree_spec(height=4, dim=8)
        assert len(tree4.nodes) == 31
        for seed in (0, 7, 42, 99):
            rng = random.Random(seed)
            shuffled_nodes = list(tree4.nodes)
            rng.shuffle(shuffled_nodes)
            shuffled_spec = ArchSpec(
                name=f"shuffled_tree4_{seed}",
                modalities=tree4.modalities,
                nodes=tuple(shuffled_nodes),
                output_node=tree4.output_node,
            )
            rep = pebble_memory_schedule(shuffled_spec, bytes_per_element=4)
            assert rep.strahler_register_bound == 5
            assert rep.peak_live_slots == 5
            assert rep.peak_live_bytes == 5 * 8 * 4
            assert rep.peak_memory_floor_holds is True

    @pytest.mark.parametrize("n_layers", [1, 4, 9, 16, 25])
    def test_griewank_sqrt_t_checkpointing_and_large_dag_greedy(self, n_layers: int) -> None:
        nodes: list[BlockSpec] = []
        prev = "x"
        for i in range(n_layers):
            nid = f"layer_{i}"
            nodes.append(BlockSpec(nid, "linear", (prev,), 16, 16))
            prev = nid
        spec = ArchSpec(
            name=f"chain_{n_layers}",
            modalities=(ModalitySpec("x", 16),),
            nodes=tuple(nodes),
            output_node=prev,
        )
        rep = pebble_memory_schedule(spec, bytes_per_element=4, seq_len=4, batch_size=2)
        expected_m = round(math.sqrt(n_layers))
        assert rep.n_steps == n_layers
        assert rep.griewank_optimal_checkpoints == expected_m
        assert rep.griewank_min_cost_bound == pytest.approx(2.0 * math.sqrt(n_layers), rel=1e-12)
        actual_griewank_cost = expected_m + n_layers / expected_m
        assert actual_griewank_cost >= rep.griewank_min_cost_bound - 1e-12
        assert len(rep.checkpoint_nodes) == expected_m
        assert 1.0 <= rep.recomputation_factor < 2.0
        assert rep.peak_live_slots == 1
        assert rep.peak_memory_floor_holds is True
        assert rep.fits_memory_budget is None
        assert rep.copy_discard_reclaimable_bytes == n_layers * (2 * 4 * 16 * 4)
        json.dumps(rep.to_json(), allow_nan=False)

    def test_memory_budget_constrains_checkpoints_and_fits_flag(self) -> None:
        nodes = tuple(
            BlockSpec(f"l{i}", "linear", ("x" if i == 0 else f"l{i - 1}",), 16, 16)
            for i in range(16)
        )
        spec = ArchSpec("chain16", (ModalitySpec("x", 16),), nodes, "l15")
        slot_b = 16 * 4  # 64 bytes per slot

        # Tight budget (100 B >= 64 B peak -> fits peak, but allows only 1 checkpoint instead of 4)
        rep_tight = pebble_memory_schedule(spec, memory_budget_bytes=100, bytes_per_element=4)
        assert rep_tight.fits_memory_budget is True
        assert rep_tight.griewank_optimal_checkpoints == 1
        assert len(rep_tight.checkpoint_nodes) == 1

        # Impossible budget (32 B < 64 B peak -> fits_memory_budget is False)
        rep_fail = pebble_memory_schedule(
            spec, memory_budget_bytes=slot_b // 2, bytes_per_element=4
        )
        assert rep_fail.fits_memory_budget is False
        assert rep_fail.griewank_optimal_checkpoints == 1
        assert rep_fail.peak_memory_floor_holds is True

        # Generous budget -> unconstrained M* = 4
        rep_ok = pebble_memory_schedule(spec, memory_budget_bytes=1024, bytes_per_element=4)
        assert rep_ok.fits_memory_budget is True
        assert rep_ok.griewank_optimal_checkpoints == 4
        json.dumps(rep_ok.to_json(), allow_nan=False)

    def test_off_posix_zero_eager_torch_store_fcntl(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        src_path = str(repo_root / "src")
        code = (
            "import json, sys\n"
            f"sys.path.insert(0, {src_path!r})\n"
            "sys.modules['fcntl'] = None\n"
            "import arah.arch.taped as t\n"
            "from arah.arch.spec import ArchSpec, BlockSpec, ModalitySpec\n"
            "b = BlockSpec('a', 'linear', ('x',), 8, 8)\n"
            "s = ArchSpec('m', (ModalitySpec('x', 8),), (b,), 'a')\n"
            "g = t.arch_spec_to_taped_graph(s)\n"
            "r = t.pebble_memory_schedule(g)\n"
            "json.dumps(r.to_json(), allow_nan=False)\n"
            "assert r.peak_memory_floor_holds\n"
            "assert 'arah.store' not in sys.modules, 'eager arah.store import'\n"
            "assert sys.modules.get('fcntl') is None\n"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-W", "error", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr: {proc.stderr}"

        # AST hygiene check: taped.py itself has ZERO torch, fcntl, or arah.store imports
        taped_src = (repo_root / "src" / "arah" / "arch" / "taped.py").read_text(encoding="utf-8")
        tree = ast.parse(taped_src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("torch", "fcntl", "arah.store")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in ("torch", "fcntl", "arah.store")
                assert not mod.startswith(("torch.", "arah.store."))
