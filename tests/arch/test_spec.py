"""Tests for compositional multimodal DAG ArchSpec and PyTorch DAGModule builder."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import arah.arch as arch_pkg
from arah.arch.spec import (
    MODALITY_KINDS,
    OP_KINDS,
    ArchSpec,
    BlockSpec,
    DAGModule,
    ModalitySpec,
    build_module,
)
from arah.errors import ArchError
from arah.tgt.profile import get_target_preset, profile_model_on_target


def _make_multimodal_robot_spec() -> ArchSpec:
    """Vision + proprioception encoders -> concat fusion -> ridge/exact/pocs control head."""
    return ArchSpec(
        name="robot_multimodal_controller",
        modalities=(
            ModalitySpec(name="vision", input_dim=16, kind="vision"),
            ModalitySpec(name="proprio", input_dim=8, kind="proprioception"),
        ),
        nodes=(
            BlockSpec(
                node_id="vis_enc",
                op_kind="mlp",
                inputs=("vision",),
                in_dim=16,
                out_dim=12,
                config={"hidden_dim": 24, "activation": "gelu"},
            ),
            BlockSpec(
                node_id="prop_enc",
                op_kind="linear",
                inputs=("proprio",),
                in_dim=8,
                out_dim=12,
            ),
            BlockSpec(
                node_id="fused",
                op_kind="concat",
                inputs=("vis_enc", "prop_enc"),
                in_dim=24,
                out_dim=24,
            ),
            BlockSpec(
                node_id="trunk_norm",
                op_kind="rmsnorm",
                inputs=("fused",),
                in_dim=24,
                out_dim=24,
            ),
            BlockSpec(
                node_id="trunk_glu",
                op_kind="glu",
                inputs=("trunk_norm",),
                in_dim=24,
                out_dim=24,
                config={"hidden_dim": 32, "activation": "silu"},
            ),
            BlockSpec(
                node_id="ridge_refine",
                op_kind="ridge_skip",
                inputs=("trunk_glu",),
                in_dim=24,
                out_dim=24,
                config={"hidden_dim": 16},
            ),
            BlockSpec(
                node_id="exact_aux",
                op_kind="exact_branch",
                inputs=("ridge_refine",),
                in_dim=24,
                out_dim=24,
                config={"hidden_dim": 16, "gate_init": 0.0},
            ),
            BlockSpec(
                node_id="action_head",
                op_kind="linear",
                inputs=("exact_aux",),
                in_dim=24,
                out_dim=6,
            ),
            BlockSpec(
                node_id="kinematics_pocs",
                op_kind="pocs_circuit",
                inputs=("action_head",),
                in_dim=6,
                out_dim=6,
                config={"n_iters": 6, "box_low": -1.0, "box_high": 1.0, "norm_radius": 1.5},
            ),
        ),
        output_node="kinematics_pocs",
    )


class TestArchSpecAndBlocks:
    @pytest.mark.parametrize("op_kind", OP_KINDS)
    @pytest.mark.parametrize("bias", [True, False])
    def test_all_op_kinds_exact_param_count_and_forward(self, op_kind: Any, bias: bool) -> None:
        d = 12
        modalities: tuple[ModalitySpec, ...] = (ModalitySpec("x", d, "sequence"),)
        cfg: dict[str, Any] = {}
        inputs: tuple[str, ...] = ("x",)
        in_dim = d
        out_dim = d

        if op_kind in ("linear", "mlp", "glu", "layernorm", "ridge_skip", "exact_branch"):
            cfg["bias"] = bias
            if op_kind in ("mlp", "glu", "ridge_skip", "exact_branch"):
                cfg["hidden_dim"] = 16
        elif op_kind == "mha":
            cfg = {"n_heads": 3, "bias": bias}
        elif op_kind == "mla":
            cfg = {"n_heads": 3, "latent_dim_dc": 4, "bias": bias}
        elif op_kind == "retrieval_memory":
            cfg = {"n_heads": 3, "memory_dim": 8, "memory_slots": 6, "bias": bias}
        elif op_kind == "ssm":
            cfg = {"state_dim": 8, "dt": 0.1, "discretization": "zoh", "bias": bias}
        elif op_kind == "trmp":
            cfg = {"hidden_dim": 16, "max_steps": 4, "halt_eps": 1e-2, "bias": bias}
        elif op_kind == "pocs_circuit":
            cfg = {"n_iters": 4, "box_low": -0.5, "box_high": 0.5, "norm_radius": 1.0}
        elif op_kind == "concat":
            modalities = (
                ModalitySpec("x", 6, "generic"),
                ModalitySpec("y", 6, "latent"),
            )
            inputs = ("x", "y")
            in_dim = 12
            out_dim = 12
        elif op_kind == "add":
            modalities = (
                ModalitySpec("x", d, "generic"),
                ModalitySpec("y", d, "generic"),
            )
            inputs = ("x", "y")

        spec = ArchSpec(
            name=f"single_{op_kind}",
            modalities=modalities,
            nodes=(
                BlockSpec(
                    node_id="blk",
                    op_kind=op_kind,
                    inputs=inputs,
                    in_dim=in_dim,
                    out_dim=out_dim,
                    config=cfg,
                ),
            ),
            output_node="blk",
        )
        mod = build_module(spec, seed=7)
        assert isinstance(mod, DAGModule)
        assert isinstance(mod, torch.nn.Module)
        actual_params = sum(p.numel() for p in mod.parameters())
        assert spec.total_params() == actual_params
        assert spec.param_breakdown() == {"blk": actual_params}
        if op_kind in ("pocs_circuit", "concat", "add"):
            assert actual_params == 0

        # Execute 2-D and 3-D inputs
        if len(modalities) == 1:
            x2 = torch.randn(2, modalities[0].input_dim)
            y2 = mod(x2)
            assert y2.shape == (2, out_dim)
            x3 = torch.randn(2, 5, modalities[0].input_dim)
            y3 = mod(x3)
            assert y3.shape == (2, 5, out_dim)
            # Dict form also works on single-modality specs
            assert torch.equal(mod({"x": x2}), y2)
        else:
            d_in = {m.name: torch.randn(2, 4, m.input_dim) for m in modalities}
            y_dict = mod(d_in)
            y_kw = mod(**d_in)
            assert y_dict.shape == (2, 4, out_dim)
            assert torch.equal(y_dict, y_kw)

    def test_multimodal_robot_dag_execution_profile_and_schedule(self) -> None:
        spec = _make_multimodal_robot_spec()
        mod = build_module(spec, seed=42)
        assert sum(p.numel() for p in mod.parameters()) == spec.total_params()

        inputs = {
            "vision": torch.randn(3, 16) * 10.0,
            "proprio": torch.randn(3, 8) * 10.0,
        }
        out = mod(inputs)
        assert out.shape == (3, 6)
        # POCS head enforces box [-1, 1] and L2 norm <= 1.5
        assert float(out.abs().max().item()) <= 1.0 + 1e-6
        assert float(torch.linalg.vector_norm(out, dim=-1).max().item()) <= 1.5 + 1e-6

        # Bridge to arah.tgt.schedule.minimum_live_buffer_schedule
        target = get_target_preset("rtx_5060_8gb_16gb_ram")
        sched = spec.to_dag_schedule(target, batch_size=3, seq_len=1, bytes_per_elem=4)
        assert sched.exact_optimal is True
        assert sched.fits_vram is True
        assert set(sched.execution_order) == {n.node_id for n in spec.nodes}
        assert sched.peak_live_bytes > 0

        # Bridge to arah.tgt.profile.profile_model_on_target via keyword unpacking
        report = profile_model_on_target(mod, inputs, target=target, measure_wall_ms=False)
        assert report.fits_in_vram is True
        assert report.weight_bytes > 0

    def test_json_roundtrip_canonical_digest_and_deep_freeze(self) -> None:
        raw_cfg: dict[str, Any] = {"hidden_dim": 16, "activation": "silu", "meta": {"tags": [1, 2]}}
        blk = BlockSpec(
            node_id="b0",
            op_kind="glu",
            inputs=("x",),
            in_dim=8,
            out_dim=8,
            config=raw_cfg,
        )
        # Mutating caller dict must not affect frozen BlockSpec
        raw_cfg["hidden_dim"] = 999
        raw_cfg["meta"]["tags"].append(3)
        assert blk.config["hidden_dim"] == 16
        assert blk.config["meta"]["tags"] == (1, 2)
        with pytest.raises(TypeError):
            blk.config["hidden_dim"] = 32  # type: ignore[index]

        spec = _make_multimodal_robot_spec()
        payload = spec.to_json()
        encoded = json.dumps(payload, allow_nan=False)
        rebuilt = ArchSpec.from_json(json.loads(encoded))
        assert rebuilt == spec
        assert rebuilt.digest == spec.digest
        assert len(spec.digest) == 64

    def test_retrieval_memory_external_bank_swap(self) -> None:
        spec = ArchSpec(
            name="mem_test",
            modalities=(ModalitySpec("q", 8, "sequence"),),
            nodes=(
                BlockSpec(
                    node_id="mem",
                    op_kind="retrieval_memory",
                    inputs=("q",),
                    in_dim=8,
                    out_dim=8,
                    config={"memory_dim": 12, "n_heads": 2, "memory_slots": 4},
                ),
            ),
            output_node="mem",
        )
        mod = build_module(spec, seed=3)
        x = torch.randn(2, 3, 8)
        y1 = mod(x)
        # Swap external memory bank to a larger corpus (10 slots) without adding parameters
        new_bank = torch.randn(10, 12)
        mod.blocks["mem"].set_memory_bank(new_bank)
        y2 = mod(x)
        assert y1.shape == y2.shape == (2, 3, 8)
        assert not torch.allclose(y1, y2)
        assert sum(p.numel() for p in mod.parameters()) == spec.total_params()

    def test_build_module_deterministic_and_preserves_global_rng(self) -> None:
        spec = _make_multimodal_robot_spec()
        torch.manual_seed(12345)
        state_before = torch.get_rng_state()
        m1 = build_module(spec, seed=99)
        state_after = torch.get_rng_state()
        assert torch.equal(state_before, state_after)

        m2 = build_module(spec, seed=99)
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            assert torch.equal(p1, p2)

    def test_validation_errors(self) -> None:
        # Cycle (2-node)
        with pytest.raises(ArchError) as exc_cycle:
            ArchSpec(
                name="cyclic",
                modalities=(ModalitySpec("x", 4),),
                nodes=(
                    BlockSpec("a", "add", ("x", "b"), 4, 4),
                    BlockSpec("b", "linear", ("a",), 4, 4),
                ),
                output_node="b",
            )
        assert exc_cycle.value.code == "arch.cycle"

        # Self-loop
        with pytest.raises(ArchError) as exc_self:
            ArchSpec(
                name="self_loop",
                modalities=(ModalitySpec("x", 4),),
                nodes=(BlockSpec("a", "add", ("x", "a"), 4, 4),),
                output_node="a",
            )
        assert exc_self.value.code == "arch.cycle"

        # Missing input
        with pytest.raises(ArchError) as exc_missing:
            ArchSpec(
                name="missing",
                modalities=(ModalitySpec("x", 4),),
                nodes=(BlockSpec("a", "linear", ("nope",), 4, 4),),
                output_node="a",
            )
        assert exc_missing.value.code == "arch.missing_input"

        # Missing output_node
        with pytest.raises(ArchError) as exc_out:
            ArchSpec(
                name="missing_out",
                modalities=(ModalitySpec("x", 4),),
                nodes=(BlockSpec("a", "linear", ("x",), 4, 4),),
                output_node="ghost",
            )
        assert exc_out.value.code == "arch.missing_output"

        # Duplicate node IDs
        with pytest.raises(ArchError) as exc_dup:
            ArchSpec(
                name="dup",
                modalities=(ModalitySpec("x", 4),),
                nodes=(
                    BlockSpec("a", "linear", ("x",), 4, 4),
                    BlockSpec("a", "linear", ("x",), 4, 4),
                ),
                output_node="a",
            )
        assert exc_dup.value.code == "arch.duplicate_node"

        # Dimension mismatch
        with pytest.raises(ArchError) as exc_dim:
            ArchSpec(
                name="dim_err",
                modalities=(ModalitySpec("x", 4),),
                nodes=(BlockSpec("a", "linear", ("x",), 8, 4),),
                output_node="a",
            )
        assert exc_dim.value.code == "arch.dim_mismatch"

        # Bool / np.bool_ / NaN / Inf / 10**400 / lone UTF-16 surrogate
        with pytest.raises(ArchError):
            ModalitySpec("x", True)  # type: ignore[arg-type]
        with pytest.raises(ArchError):
            ModalitySpec("x", np.bool_(True))  # type: ignore[arg-type]
        with pytest.raises(ArchError):
            ModalitySpec("x", 10**400)
        with pytest.raises(ArchError):
            ModalitySpec("bad\ud800name", 4)
        with pytest.raises(ArchError):
            BlockSpec("a", "rmsnorm", ("x",), 4, 4, config={"eps": float("nan")})
        with pytest.raises(ArchError):
            BlockSpec("a", "rmsnorm", ("x",), 4, 4, config={"eps": float("inf")})
        with pytest.raises(ArchError):
            BlockSpec("a", "linear", ("x",), 4, 4, config={"$f": "0x0.0p+0"})

        # All modality kinds accepted
        for kind in MODALITY_KINDS:
            m = ModalitySpec(f"m_{kind}", 4, kind)
            assert ModalitySpec.from_json(m.to_json()) == m

    def test_retrieval_memory_2d_and_3d_no_cross_batch_leakage(self) -> None:
        spec = ArchSpec(
            name="mem_ext_2d",
            modalities=(ModalitySpec("q", 8, "generic"), ModalitySpec("mem", 12, "memory")),
            nodes=(
                BlockSpec(
                    node_id="ret",
                    op_kind="retrieval_memory",
                    inputs=("q", "mem"),
                    in_dim=8,
                    out_dim=8,
                    config={"memory_dim": 12, "n_heads": 2, "memory_slots": 4},
                ),
            ),
            output_node="ret",
        )
        m = build_module(spec, seed=7)
        gen = torch.Generator().manual_seed(11)
        q = torch.randn(4, 8, generator=gen)
        mem_2d = torch.randn(4, 12, generator=gen)
        out_full = m({"q": q, "mem": mem_2d})
        out_first = m({"q": q[:1], "mem": mem_2d[:1]})
        assert torch.allclose(out_full[:1], out_first, atol=1e-6, rtol=0.0)
        # Perturbing other batch entries must produce BIT-IDENTICAL 0.0 diff on sample 0
        mem_2d_pert = mem_2d.clone()
        mem_2d_pert[1:] += 1000.0
        out_pert = m({"q": q, "mem": mem_2d_pert})
        assert float(torch.max(torch.abs(out_full[:1] - out_pert[:1])).item()) == 0.0

        # 3-D per-sample multi-slot external memory also has zero cross-batch leakage
        mem_3d = torch.randn(4, 3, 12, generator=gen)
        out_full_3d = m({"q": q, "mem": mem_3d})
        out_first_3d = m({"q": q[:1], "mem": mem_3d[:1]})
        assert torch.allclose(out_full_3d[:1], out_first_3d, atol=1e-6, rtol=0.0)
        mem_3d_pert = mem_3d.clone()
        mem_3d_pert[1:] += 1000.0
        out_pert_3d = m({"q": q, "mem": mem_3d_pert})
        assert float(torch.max(torch.abs(out_full_3d[:1] - out_pert_3d[:1])).item()) == 0.0

        # Direct call with mismatched batch size raises ArchError
        with pytest.raises(ArchError) as exc_bs:
            m.blocks["ret"](q, torch.randn(2, 12))
        assert exc_bs.value.code == "arch.dim_mismatch"

    def test_build_module_dotted_and_reserved_node_ids(self) -> None:
        reserved_ids = ("layer.0.lin", "update", "keys", "items", "clear", "forward", "training")
        nodes: list[BlockSpec] = []
        prev = "x"
        for nid in reserved_ids:
            nodes.append(BlockSpec(nid, "linear", (prev,), 4, 4))
            prev = nid
        spec = ArchSpec(
            name="reserved_ids_arch",
            modalities=(ModalitySpec("x", 4),),
            nodes=tuple(nodes),
            output_node=reserved_ids[-1],
        )
        mod = build_module(spec, seed=13)
        x = torch.randn(2, 4)
        y = mod(x)
        assert y.shape == (2, 4)
        assert sum(p.numel() for p in mod.parameters()) == spec.total_params()
        for nid in reserved_ids:
            assert nid in mod.blocks
            assert isinstance(mod.blocks[nid], torch.nn.Linear)
        with pytest.raises(TypeError):
            mod.blocks["update"] = torch.nn.Linear(4, 4)  # type: ignore[index]

    def test_to_dag_schedule_huge_batch_raises_arch_error(self) -> None:
        spec = ArchSpec(
            name="huge_batch_sched",
            modalities=(ModalitySpec("x", 4),),
            nodes=(BlockSpec("lin", "linear", ("x",), 4, 4),),
            output_node="lin",
        )
        # Triggers TargetError inside DAGNode(..., output_bytes=out_dim * scale)
        with pytest.raises(ArchError) as exc_sched:
            spec.to_dag_schedule(batch_size=10**308)
        assert exc_sched.value.code == "arch.schedule_failed"

        with pytest.raises(ArchError) as exc_sched2:
            spec.to_dag_schedule(batch_size=10**200, seq_len=10**200)
        assert exc_sched2.value.code == "arch.schedule_failed"

    def test_dag_module_forward_validation_dtype_empty_batch_rank(self) -> None:
        single_spec = ArchSpec(
            name="single_val",
            modalities=(ModalitySpec("x", 4),),
            nodes=(BlockSpec("lin", "linear", ("x",), 4, 4),),
            output_node="lin",
        )
        mod_single = build_module(single_spec, seed=0)

        for bad_tensor in (
            torch.ones(2, 4, dtype=torch.bool),
            torch.ones(2, 4, dtype=torch.int64),
            torch.ones(2, 4, dtype=torch.complex64),
            torch.empty(0, 4, dtype=torch.float32),
            torch.empty(2, 0, 4, dtype=torch.float32),
        ):
            with pytest.raises(ArchError) as exc:
                mod_single(bad_tensor)
            assert exc.value.code == "arch.invalid"

        # Multi-modality batch size mismatch and fused rank/seq mismatch
        fused_spec = ArchSpec(
            name="fused_val",
            modalities=(ModalitySpec("a", 4), ModalitySpec("b", 4)),
            nodes=(
                BlockSpec("cat", "concat", ("a", "b"), 8, 8),
                BlockSpec("out", "linear", ("cat",), 8, 4),
            ),
            output_node="out",
        )
        mod_fused = build_module(fused_spec, seed=0)

        # Mismatched batch size (2 vs 3)
        with pytest.raises(ArchError) as exc_batch:
            mod_fused({"a": torch.randn(2, 4), "b": torch.randn(3, 4)})
        assert exc_batch.value.code == "arch.invalid"

        # Mismatched rank across fused concat (2-D vs 3-D)
        with pytest.raises(ArchError) as exc_rank:
            mod_fused({"a": torch.randn(2, 4), "b": torch.randn(2, 3, 4)})
        assert exc_rank.value.code == "arch.invalid"

        # Mismatched sequence length across fused concat
        with pytest.raises(ArchError) as exc_seq:
            mod_fused({"a": torch.randn(2, 3, 4), "b": torch.randn(2, 5, 4)})
        assert exc_seq.value.code == "arch.invalid"

        # Mismatched rank across add node
        add_spec = ArchSpec(
            name="add_val",
            modalities=(ModalitySpec("a", 4), ModalitySpec("b", 4)),
            nodes=(BlockSpec("sum", "add", ("a", "b"), 4, 4),),
            output_node="sum",
        )
        mod_add = build_module(add_spec, seed=0)
        with pytest.raises(ArchError) as exc_add:
            mod_add({"a": torch.randn(2, 4), "b": torch.randn(2, 3, 4)})
        assert exc_add.value.code == "arch.invalid"

    @pytest.mark.parametrize("discretization", ["zoh", "bilinear"])
    @pytest.mark.parametrize("bias", [True, False])
    def test_ssm_block_exact_discretization_stability_and_shapes(
        self,
        discretization: str,
        bias: bool,
    ) -> None:
        spec = ArchSpec(
            name=f"ssm_{discretization}_{bias}",
            modalities=(ModalitySpec("seq", 8, "sequence"),),
            nodes=(
                BlockSpec(
                    node_id="ssm0",
                    op_kind="ssm",
                    inputs=("seq",),
                    in_dim=8,
                    out_dim=6,
                    config={
                        "state_dim": 10,
                        "dt": 0.25,
                        "discretization": discretization,
                        "bias": bias,
                    },
                ),
            ),
            output_node="ssm0",
        )
        rebuilt = ArchSpec.from_json(json.loads(json.dumps(spec.to_json(), allow_nan=False)))
        assert rebuilt == spec
        assert rebuilt.digest == spec.digest

        mod = build_module(spec, seed=17, dtype=torch.float64)
        assert sum(p.numel() for p in mod.parameters()) == spec.total_params()
        ssm_blk = mod.blocks["ssm0"]
        a_cont = ssm_blk.continuous_a()
        a_bar, b_scale = ssm_blk.discrete_params()
        # Strictly negative real continuous eigenvalues and Schur-stable discrete multipliers
        assert bool((a_cont < 0.0).all().item())
        assert bool((a_bar.abs() < 1.0).all().item())
        assert bool((b_scale > 0.0).all().item())

        # Verify exact analytical ZOH / Bilinear formulas
        dt = 0.25
        if discretization == "zoh":
            expected_a = torch.exp(dt * a_cont)
            expected_b = torch.expm1(dt * a_cont) / a_cont
        else:
            expected_a = (1.0 + 0.5 * dt * a_cont) / (1.0 - 0.5 * dt * a_cont)
            expected_b = dt / (1.0 - 0.5 * dt * a_cont)
        assert torch.allclose(a_bar, expected_a, atol=1e-12, rtol=1e-12)
        assert torch.allclose(b_scale, expected_b, atol=1e-12, rtol=1e-12)

        # (B, d) matches (B, 1, d) identically, and (B, T, d) & (B, G, T, d) work cleanly
        gen = torch.Generator().manual_seed(29)
        x2 = torch.randn((3, 8), generator=gen, dtype=torch.float64)
        y2 = mod(x2)
        y3_one = mod(x2.unsqueeze(1))
        assert y2.shape == (3, 6)
        assert y3_one.shape == (3, 1, 6)
        assert torch.allclose(y2, y3_one.squeeze(1), atol=1e-12, rtol=1e-12)

        x3 = torch.randn((3, 7, 8), generator=gen, dtype=torch.float64)
        y3 = mod(x3)
        assert y3.shape == (3, 7, 6)
        # Direct block call supports (..., T, d)
        x4 = torch.randn((2, 3, 5, 8), generator=gen, dtype=torch.float64)
        y4 = ssm_blk(x4)
        assert y4.shape == (2, 3, 5, 6)

    def test_ssm_and_trmp_spec_validation_errors(self) -> None:
        with pytest.raises(ArchError):
            BlockSpec("s", "ssm", ("x",), 4, 4, config={"state_dim": 0})
        with pytest.raises(ArchError):
            BlockSpec("s", "ssm", ("x",), 4, 4, config={"dt": 0.0})
        with pytest.raises(ArchError):
            BlockSpec("s", "ssm", ("x",), 4, 4, config={"dt": float("nan")})
        with pytest.raises(ArchError):
            BlockSpec("s", "ssm", ("x",), 4, 4, config={"discretization": "euler"})
        with pytest.raises(ArchError):
            BlockSpec("s", "ssm", ("x", "y"), 4, 4)

        with pytest.raises(ArchError) as exc_trmp_dim:
            BlockSpec("t", "trmp", ("x",), 4, 6)
        assert exc_trmp_dim.value.code == "arch.dim_mismatch"
        with pytest.raises(ArchError):
            BlockSpec("t", "trmp", ("x",), 4, 4, config={"max_steps": 0})
        with pytest.raises(ArchError):
            BlockSpec("t", "trmp", ("x",), 4, 4, config={"halt_eps": 0.0})
        with pytest.raises(ArchError):
            BlockSpec("t", "trmp", ("x",), 4, 4, config={"halt_eps": 1.0})
        with pytest.raises(ArchError):
            BlockSpec("t", "trmp", ("x", "y"), 4, 4)

    def test_ssm_huge_dt_bilinear_zoh_asymptotics_and_empty_seq_rejection(self) -> None:
        # HIGH-4: Bilinear and ZOH stay finite up to sys.float_info.max and hit exact asymptotics
        for disc in ("bilinear", "zoh"):
            for dtype in (torch.float64, torch.float32):
                for dt_val in (1e200, 1e308, sys.float_info.max):
                    spec = ArchSpec(
                        name=f"ssm_huge_{disc}",
                        modalities=(ModalitySpec("seq", 4, "sequence"),),
                        nodes=(
                            BlockSpec(
                                node_id="ssm0",
                                op_kind="ssm",
                                inputs=("seq",),
                                in_dim=4,
                                out_dim=4,
                                config={
                                    "state_dim": 6,
                                    "dt": dt_val,
                                    "discretization": disc,
                                    "bias": True,
                                },
                            ),
                        ),
                        output_node="ssm0",
                    )
                    mod = build_module(spec, seed=3, dtype=dtype)
                    ssm_blk = mod.blocks["ssm0"]
                    a_cont = ssm_blk.continuous_a().to(torch.float64)
                    a_bar, b_scale = ssm_blk.discrete_params()
                    assert bool(torch.isfinite(a_bar).all().item())
                    assert bool(torch.isfinite(b_scale).all().item())

                    if dt_val == sys.float_info.max:
                        if disc == "bilinear":
                            assert torch.allclose(
                                a_bar.to(torch.float64),
                                torch.full_like(a_cont, -1.0),
                                atol=1e-6,
                                rtol=1e-6,
                            )
                            assert torch.allclose(
                                b_scale.to(torch.float64),
                                -2.0 / a_cont,
                                atol=1e-5,
                                rtol=1e-5,
                            )
                        else:
                            assert torch.equal(a_bar, torch.zeros_like(a_bar))
                            assert torch.allclose(
                                b_scale.to(torch.float64),
                                -1.0 / a_cont,
                                atol=1e-5,
                                rtol=1e-5,
                            )

                    x = torch.randn(
                        (2, 3, 4), dtype=dtype, generator=torch.Generator().manual_seed(1)
                    )
                    y = mod(x)
                    assert bool(torch.isfinite(y).all().item())
                    y.sum().backward()
                    assert ssm_blk.log_a.grad is not None
                    assert bool(torch.isfinite(ssm_blk.log_a.grad).all().item())

        # LOW-15: Direct _SSMBlock.forward rejects empty sequence T == 0 with ArchError
        spec_empty = ArchSpec(
            name="ssm_empty_seq",
            modalities=(ModalitySpec("seq", 4, "sequence"),),
            nodes=(BlockSpec("ssm0", "ssm", ("seq",), 4, 4, config={"state_dim": 4}),),
            output_node="ssm0",
        )
        ssm_blk = build_module(spec_empty, seed=0).blocks["ssm0"]
        for bad_shape in ((2, 0, 4), (2, 3, 0, 4)):
            with pytest.raises(ArchError) as exc_empty:
                ssm_blk(torch.randn(bad_shape))
            assert exc_empty.value.code == "arch.invalid"


class TestLazyOffPosixExports:
    def test_off_posix_lazy_import_and_all_symbols(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        src_path = str(repo_root / "src")
        code = (
            "import sys\n"
            f"sys.path.insert(0, {src_path!r})\n"
            "sys.modules['fcntl'] = None\n"
            "import arah.arch as arch\n"
            "for mod in (\n"
            "    'arah.store',\n"
            "    'arah.store.repo',\n"
            "    'arah.arch.spec',\n"
            "    'arah.arch.ops',\n"
            "    'arah.arch.diagnostics',\n"
            "    'arah.arch.shootout',\n"
            "):\n"
            "    assert mod not in sys.modules, f'unexpected eager import: {mod}'\n"
            "assert arch.__dir__() == list(arch.__all__)\n"
            "assert dir(arch) == sorted(arch.__all__)\n"
            "assert arch.__all__ == sorted(arch.__all__, key=lambda s: ("
            "0 if s.isupper() else (1 if s[0].isupper() else 2), s))\n"
            "for name in arch.__all__:\n"
            "    getattr(arch, name)\n"
            "assert 'arah.store' not in sys.modules, 'arah.store imported resolving arch exports'\n"
            "assert sys.modules.get('fcntl') is None\n"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        assert set(arch_pkg.__dir__()) == set(arch_pkg.__all__)
        with pytest.raises(AttributeError):
            _ = arch_pkg.does_not_exist  # type: ignore[attr-defined]

    def test_ast_no_top_level_store_fcntl_or_torch_imports(self) -> None:
        import ast

        arch_dir = Path(__file__).resolve().parents[2] / "src" / "arah" / "arch"
        for filename in ("__init__.py", "spec.py", "ops.py", "diagnostics.py", "shootout.py"):
            tree = ast.parse((arch_dir / filename).read_text(encoding="utf-8"))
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
