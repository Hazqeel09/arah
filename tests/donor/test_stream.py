"""Tests for out-of-core streaming layer dissection and sparse MoE active-expert paging."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import safetensors.torch
import torch

import arah.donor as donor_mod
from arah._canonical import canonical_dumps
from arah.donor.stream import (
    ActivationCheckpoint,
    MoEBlockSpec,
    MoEStreamResult,
    StreamBlockSpec,
    StreamBudget,
    StreamRunResult,
    _shares_any_storage,
    load_activation_checkpoint,
    save_activation_checkpoint,
    stream_layers,
    stream_moe_block,
)
from arah.errors import DonorDigestError, DonorError, ResidentBudgetError


def _write_st(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    safetensors.torch.save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    return path


def _make_mlp_donor(
    tmp_path: Path, n_layers: int = 4, d: int = 16
) -> tuple[Path, dict[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(42)
    tensors: dict[str, torch.Tensor] = {}
    for i in range(n_layers):
        tensors[f"layers.{i}.w"] = torch.randn((d, d), generator=gen, dtype=torch.float32) * 0.2
        tensors[f"layers.{i}.b"] = torch.randn((d,), generator=gen, dtype=torch.float32) * 0.05
    p = _write_st(tmp_path / "mlp.safetensors", tensors)
    return p, tensors


def _mlp_block_forward(idx: int) -> Any:
    def _fn(h: torch.Tensor, w: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return h + torch.tanh(h @ w[f"layers.{idx}.w"].T + w[f"layers.{idx}.b"])

    return _fn


# --------------------------------------------------------------------------- Off-POSIX import check


def test_stream_off_posix_no_eager_store_or_handle() -> None:
    code = """
import sys
sys.modules["fcntl"] = None
import arah.donor.stream as st
assert "arah.store" not in sys.modules
assert not any(k.startswith("arah.store.") for k in sys.modules)
assert "arah.donor.handle" not in sys.modules
assert "arah.donor.inspect" not in sys.modules
assert hasattr(st, "stream_layers")
assert hasattr(st, "stream_moe_block")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# ------------------------------------------------------------------ Budget & dataclass validation


class TestStreamValidation:
    @pytest.mark.parametrize(
        ("ram", "vram"),
        [
            (0, 1024),
            (-10, 1024),
            (1024, 0),
            (1024, -1),
            (True, 1024),
            (1024, False),
            (np.bool_(True), 1024),
            (1024.5, 1024),
            (float("nan"), 1024),
            (float("inf"), 1024),
            (1 + 2j, 1024),
            ("1024", 1024),
        ],
    )
    def test_budget_rejects_invalid_ceilings(self, ram: Any, vram: Any) -> None:
        with pytest.raises(DonorError):
            StreamBudget(ram_budget_bytes=ram, vram_budget_bytes=vram)

    @pytest.mark.parametrize("bad_cache", [b"/tmp", "", "a\x00b", 123, True])
    def test_budget_rejects_invalid_cache_dir(self, bad_cache: Any) -> None:
        with pytest.raises(DonorError):
            StreamBudget(ram_budget_bytes=1024, vram_budget_bytes=1024, cache_dir=bad_cache)

    def test_budget_valid_and_json(self, tmp_path: Path) -> None:
        b = StreamBudget(ram_budget_bytes=4096, vram_budget_bytes=2048, cache_dir=tmp_path)
        assert b.effective_block_budget_bytes == 2048
        d = b.to_json()
        assert d["ram_budget_bytes"] == 4096
        assert d["vram_budget_bytes"] == 2048
        assert canonical_dumps(d)

    def test_activation_checkpoint_validation(self) -> None:
        good_hex = "a" * 64
        ckpt = ActivationCheckpoint(
            layer_index=2,
            shape=(4, 16),
            dtype="float32",
            digest=good_hex,
            path=None,
            probe_digest=good_hex,
            provenance="local-synthetic-probe",
        )
        rt = ActivationCheckpoint.from_json(ckpt.to_json())
        assert rt == ckpt

        with pytest.raises(DonorError):
            ActivationCheckpoint(
                layer_index=True,  # type: ignore[arg-type]
                shape=(4, 16),
                dtype="float32",
                digest=good_hex,
                path=None,
                probe_digest=good_hex,
                provenance="local-synthetic-probe",
            )
        with pytest.raises(DonorError):
            ActivationCheckpoint(
                layer_index=0,
                shape=(4, 16),
                dtype="float32",
                digest=good_hex,
                path=None,
                probe_digest=good_hex,
                provenance="end-to-end-verified",  # type: ignore[arg-type]
            )
        with pytest.raises(DonorError):
            ActivationCheckpoint(
                layer_index=0,
                shape=(4, 16),
                dtype="float32",
                digest="not-hex",
                path=None,
                probe_digest=good_hex,
                provenance="upstream-exact-probe",
            )

    def test_stream_block_spec_validation(self) -> None:
        fn = lambda x, w: x  # noqa: E731
        with pytest.raises(DonorError):
            StreamBlockSpec(block_index=True, tensor_names=("a",), forward_fn=fn)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            StreamBlockSpec(block_index=-1, tensor_names=("a",), forward_fn=fn)
        with pytest.raises(DonorError):
            StreamBlockSpec(block_index=0, tensor_names="a", forward_fn=fn)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            StreamBlockSpec(block_index=0, tensor_names=("a", "a"), forward_fn=fn)
        with pytest.raises(DonorError):
            StreamBlockSpec(block_index=0, tensor_names=("a",), forward_fn="not-callable")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- stream_layers


class TestStreamLayers:
    def test_full_stream_matches_eager_and_evicts_between_blocks(self, tmp_path: Path) -> None:
        path, tensors = _make_mlp_donor(tmp_path, n_layers=4, d=16)
        gen = torch.Generator(device="cpu").manual_seed(7)
        x = torch.randn((5, 16), generator=gen, dtype=torch.float32)

        # Eager reference
        ref = x.clone()
        for i in range(4):
            ref = ref + torch.tanh(ref @ tensors[f"layers.{i}.w"].T + tensors[f"layers.{i}.b"])

        observed_live_during_block: list[int] = []

        def _make_spy_fn(idx: int, d_handle: Any) -> Any:
            base = _mlp_block_forward(idx)

            def _fn(h: torch.Tensor, w: Mapping[str, torch.Tensor]) -> torch.Tensor:
                observed_live_during_block.append(d_handle.resident_bytes())
                return base(h, w)

            return _fn

        # Single block size: (16*16 + 16) * 4 = 1088 bytes
        single_block_bytes = (16 * 16 + 16) * 4
        with donor_mod.open(path, budget_bytes=single_block_bytes * 2) as donor:
            blocks = [
                StreamBlockSpec(
                    block_index=i,
                    tensor_names=(f"layers.{i}.w", f"layers.{i}.b"),
                    forward_fn=_make_spy_fn(i, donor),
                )
                for i in range(4)
            ]
            budget = StreamBudget(
                ram_budget_bytes=single_block_bytes,
                vram_budget_bytes=single_block_bytes,
                cache_dir=tmp_path / "cache",
            )
            res = stream_layers(donor, blocks, x, budget=budget)
            assert isinstance(res, StreamRunResult)
            assert donor.resident_bytes() == 0

        assert torch.equal(res.output, ref)
        assert observed_live_during_block == [single_block_bytes] * 4
        assert res.peak_block_bytes == single_block_bytes
        assert res.bytes_paged_from_disk == 4 * single_block_bytes
        assert res.total_donor_bytes == 4 * single_block_bytes
        assert math.isclose(res.fraction_of_donor_touched, 1.0, rel_tol=0.0, abs_tol=1e-12)
        assert res.epistemic_tag == "local-slice-activated"
        assert res.blocks_executed == (0, 1, 2, 3)
        assert set(res.checkpoints.keys()) == {1, 2, 3, 4}
        assert res.output_checkpoint == res.checkpoints[4]
        assert res.output_checkpoint.path is not None
        assert res.output_checkpoint.path.exists()
        assert torch.equal(load_activation_checkpoint(res.output_checkpoint), ref)
        assert json.loads(json.dumps(res.to_json()))["epistemic_tag"] == "local-slice-activated"

    def test_windowed_resume_from_cached_checkpoint(self, tmp_path: Path) -> None:
        path, tensors = _make_mlp_donor(tmp_path, n_layers=4, d=16)
        gen = torch.Generator(device="cpu").manual_seed(99)
        x = torch.randn((3, 16), generator=gen, dtype=torch.float32)

        ref = x.clone()
        for i in range(4):
            ref = ref + torch.tanh(ref @ tensors[f"layers.{i}.w"].T + tensors[f"layers.{i}.b"])

        single_block_bytes = (16 * 16 + 16) * 4
        cache_dir = tmp_path / "act_cache"
        budget = StreamBudget(
            ram_budget_bytes=single_block_bytes,
            vram_budget_bytes=single_block_bytes,
            cache_dir=cache_dir,
        )
        blocks = [
            StreamBlockSpec(
                block_index=i,
                tensor_names=(f"layers.{i}.w", f"layers.{i}.b"),
                forward_fn=_mlp_block_forward(i),
            )
            for i in range(4)
        ]

        with donor_mod.open(path, budget_bytes=single_block_bytes * 2) as donor:
            r1 = stream_layers(donor, blocks, x, budget=budget, start_layer=0, end_layer=2)
            assert donor.resident_bytes() == 0
            assert r1.blocks_executed == (0, 1)
            assert math.isclose(r1.fraction_of_donor_touched, 0.5, rel_tol=0.0, abs_tol=1e-12)
            ckpt_2 = r1.checkpoints[2]
            assert ckpt_2.layer_index == 2
            assert ckpt_2.path is not None

            # Spy on donor.view to prove layers 0 & 1 are NOT touched when resuming at layer 2.
            viewed: list[str] = []
            orig_view = donor.view

            def _spy_view(name: str, region: object = None) -> torch.Tensor:
                viewed.append(name)
                return orig_view(name, region)

            donor.view = _spy_view  # type: ignore[method-assign]
            r2 = stream_layers(
                donor,
                blocks,
                None,
                budget=budget,
                start_layer=2,
                end_layer=4,
                cached_input=ckpt_2,
            )
            assert donor.resident_bytes() == 0

        assert torch.equal(r2.output, ref)
        assert r2.blocks_executed == (2, 3)
        assert viewed == ["layers.2.w", "layers.2.b", "layers.3.w", "layers.3.b"]
        assert r2.probe_digest == r1.probe_digest

        # Tampering with the checkpoint file raises DonorDigestError.
        raw = ckpt_2.path.read_bytes()
        ckpt_2.path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
        with pytest.raises(DonorDigestError):
            load_activation_checkpoint(ckpt_2)

    def test_budget_refusal_before_loading_any_tensor(self, tmp_path: Path) -> None:
        path, _ = _make_mlp_donor(tmp_path, n_layers=2, d=16)
        x = torch.ones((2, 16), dtype=torch.float32)
        single_block_bytes = (16 * 16 + 16) * 4
        blocks = [
            StreamBlockSpec(
                block_index=i,
                tensor_names=(f"layers.{i}.w", f"layers.{i}.b"),
                forward_fn=_mlp_block_forward(i),
            )
            for i in range(2)
        ]

        with donor_mod.open(path, budget_bytes=single_block_bytes * 4) as donor:
            viewed: list[str] = []
            orig_view = donor.view

            def _spy(name: str, region: object = None) -> torch.Tensor:
                viewed.append(name)
                return orig_view(name, region)

            donor.view = _spy  # type: ignore[method-assign]

            # RAM budget too small
            tiny_ram = StreamBudget(
                ram_budget_bytes=single_block_bytes - 1,
                vram_budget_bytes=single_block_bytes * 2,
            )
            with pytest.raises(ResidentBudgetError) as exc_info:
                stream_layers(donor, blocks, x, budget=tiny_ram)
            assert exc_info.value.code == "donor.stream_budget"
            assert viewed == []
            assert donor.resident_bytes() == 0

            # VRAM budget too small
            tiny_vram = StreamBudget(
                ram_budget_bytes=single_block_bytes * 2,
                vram_budget_bytes=single_block_bytes - 1,
            )
            with pytest.raises(ResidentBudgetError) as exc_info2:
                stream_layers(donor, blocks, x, budget=tiny_vram)
            assert exc_info2.value.code == "donor.stream_budget"
            assert viewed == []
            assert donor.resident_bytes() == 0

    def test_exception_in_forward_clears_frames_and_evicts_views(self, tmp_path: Path) -> None:
        path, _ = _make_mlp_donor(tmp_path, n_layers=2, d=16)
        x = torch.ones((2, 16), dtype=torch.float32)
        single_block_bytes = (16 * 16 + 16) * 4

        def _exploding(h: torch.Tensor, w: Mapping[str, torch.Tensor]) -> torch.Tensor:
            _pinned = w["layers.0.w"]
            raise RuntimeError("boom inside block")

        blocks = [
            StreamBlockSpec(
                block_index=0,
                tensor_names=("layers.0.w", "layers.0.b"),
                forward_fn=_exploding,
            )
        ]
        budget = StreamBudget(
            ram_budget_bytes=single_block_bytes * 2,
            vram_budget_bytes=single_block_bytes * 2,
        )
        with donor_mod.open(path, budget_bytes=single_block_bytes * 4) as donor:
            caught: BaseException | None = None
            try:
                stream_layers(donor, blocks, x, budget=budget)
            except DonorError as exc:
                caught = exc
                # Even while `caught` is alive in this except block, views MUST be evicted!
                assert donor.resident_bytes() == 0
            assert caught is not None
            assert donor.resident_bytes() == 0

    def test_forward_returning_weight_view_is_detached_from_mmap(self, tmp_path: Path) -> None:
        path, _ = _make_mlp_donor(tmp_path, n_layers=1, d=16)
        x = torch.ones((16, 16), dtype=torch.float32)
        single_block_bytes = (16 * 16 + 16) * 4
        blocks = [
            StreamBlockSpec(
                block_index=0,
                tensor_names=("layers.0.w",),
                forward_fn=lambda h, w: w["layers.0.w"],
            )
        ]
        budget = StreamBudget(
            ram_budget_bytes=single_block_bytes * 2,
            vram_budget_bytes=single_block_bytes * 2,
        )
        with donor_mod.open(path, budget_bytes=single_block_bytes * 4) as donor:
            res = stream_layers(donor, blocks, x, budget=budget)
            assert donor.resident_bytes() == 0
            assert res.output.shape == (16, 16)

    def test_hostile_inputs_rejected_cleanly(self, tmp_path: Path) -> None:
        path, _ = _make_mlp_donor(tmp_path, n_layers=2, d=8)
        blocks = [
            StreamBlockSpec(
                block_index=0,
                tensor_names=("layers.0.w",),
                forward_fn=lambda h, w: h,
            )
        ]
        budget = StreamBudget(ram_budget_bytes=1024 * 1024, vram_budget_bytes=1024 * 1024)

        with donor_mod.open(path, budget_bytes=1024 * 1024) as donor:
            # Empty blocks
            with pytest.raises(DonorError):
                stream_layers(donor, (), torch.ones((2, 8)), budget=budget)
            # Bool / NaN / Inf / complex / empty probe_inputs
            for bad in (
                torch.tensor([[True, False]]),
                torch.tensor([[float("nan"), 1.0]]),
                torch.tensor([[float("inf"), 1.0]]),
                torch.complex(torch.ones((2, 8)), torch.zeros((2, 8))),
                torch.empty((0, 8)),
                None,
            ):
                with pytest.raises(DonorError):
                    stream_layers(donor, blocks, bad, budget=budget)
            # Bad start/end
            with pytest.raises(DonorError):
                stream_layers(donor, blocks, torch.ones((2, 8)), budget=budget, start_layer=True)  # type: ignore[arg-type]
            with pytest.raises(DonorError):
                stream_layers(
                    donor, blocks, torch.ones((2, 8)), budget=budget, start_layer=1, end_layer=1
                )


# --------------------------------------------------------------------------- stream_moe_block


class TestStreamMoEBlock:
    def _make_moe_donor(
        self, tmp_path: Path, n_experts: int = 8, d: int = 16, d_ff: int = 24
    ) -> tuple[Path, dict[str, torch.Tensor], MoEBlockSpec]:
        gen = torch.Generator(device="cpu").manual_seed(123)
        tensors: dict[str, torch.Tensor] = {}

        # Craft router so inputs aligned with e_0 trigger experts {1, 5}, and inputs aligned
        # with e_1 trigger experts {5, 6}, leaving experts {0, 2, 3, 4, 7} completely untouched!
        router = torch.full((n_experts, d), -5.0, dtype=torch.float32)
        router[1, 0] = 10.0
        router[5, 0] = 9.0
        router[5, 1] = 10.0
        router[6, 1] = 9.0
        tensors["moe.router.weight"] = router

        expert_map: dict[int, tuple[str, ...]] = {}
        for e in range(n_experts):
            w_up = torch.randn((d_ff, d), generator=gen, dtype=torch.float32) * 0.25
            w_down = torch.randn((d, d_ff), generator=gen, dtype=torch.float32) * 0.25
            tensors[f"moe.experts.{e}.up"] = w_up
            tensors[f"moe.experts.{e}.down"] = w_down
            expert_map[e] = (f"moe.experts.{e}.up", f"moe.experts.{e}.down")

        tensors["moe.shared.up"] = torch.randn((d_ff, d), generator=gen, dtype=torch.float32) * 0.1
        tensors["moe.shared.down"] = (
            torch.randn((d, d_ff), generator=gen, dtype=torch.float32) * 0.1
        )

        p = _write_st(tmp_path / "moe.safetensors", tensors)

        def _expert_fwd(x: torch.Tensor, w: Mapping[str, torch.Tensor]) -> torch.Tensor:
            up_key = next(k for k in w if k.endswith(".up"))
            down_key = next(k for k in w if k.endswith(".down"))
            return torch.relu(x @ w[up_key].T) @ w[down_key].T

        spec = MoEBlockSpec(
            block_index=0,
            router_name="moe.router.weight",
            expert_tensor_map=expert_map,
            top_k=2,
            expert_forward_fn=_expert_fwd,
            shared_expert_names=("moe.shared.up", "moe.shared.down"),
        )
        return p, tensors, spec

    def test_touch_only_active_experts_and_bit_identical_output(self, tmp_path: Path) -> None:
        path, tensors, spec = self._make_moe_donor(tmp_path, n_experts=8, d=16, d_ff=24)

        # 6 tokens: 4 tokens along e_0 -> experts (1, 5), 2 tokens along e_1 -> experts (5, 6)
        x = torch.zeros((2, 3, 16), dtype=torch.float32)
        x[0, 0, 0] = 1.0
        x[0, 1, 0] = 1.2
        x[0, 2, 0] = 0.8
        x[1, 0, 0] = 1.5
        x[1, 1, 1] = 1.0
        x[1, 2, 1] = 1.3

        # Dense reference computing ALL 8 experts
        x_flat = x.reshape(-1, 16)
        logits = x_flat @ tensors["moe.router.weight"].T
        top_vals, top_idx = torch.topk(logits, k=2, dim=-1)
        top_w = torch.softmax(top_vals, dim=-1)
        ref_flat = torch.relu(x_flat @ tensors["moe.shared.up"].T) @ tensors["moe.shared.down"].T
        for e in range(8):
            mask = top_idx == e
            if bool(mask.any()):
                pos, kpos = torch.nonzero(mask, as_tuple=True)
                y_e = (
                    torch.relu(x_flat[pos] @ tensors[f"moe.experts.{e}.up"].T)
                    @ tensors[f"moe.experts.{e}.down"].T
                )
                ref_flat.index_add_(0, pos, y_e * top_w[pos, kpos].unsqueeze(-1))
        ref = ref_flat.reshape(2, 3, 16)

        one_expert_bytes = 2 * 24 * 16 * 4
        budget = StreamBudget(
            ram_budget_bytes=one_expert_bytes,
            vram_budget_bytes=one_expert_bytes,
        )

        viewed: list[str] = []
        with donor_mod.open(path, budget_bytes=one_expert_bytes * 2) as donor:
            orig_view = donor.view

            def _spy_view(name: str, region: object = None) -> torch.Tensor:
                viewed.append(name)
                return orig_view(name, region)

            donor.view = _spy_view  # type: ignore[method-assign]
            res = stream_moe_block(donor, spec, x, budget=budget)
            assert isinstance(res, MoEStreamResult)
            assert donor.resident_bytes() == 0

        # Exact bit-identical output!
        assert torch.equal(res.output, ref)
        # Only router, shared expert, and active experts {1, 5, 6} were touched!
        assert res.active_experts_touched == (1, 5, 6)
        assert res.total_experts == 8
        assert math.isclose(res.fraction_experts_touched, 3.0 / 8.0, rel_tol=0.0, abs_tol=1e-12)
        for inactive in (0, 2, 3, 4, 7):
            assert f"moe.experts.{inactive}.up" not in viewed
            assert f"moe.experts.{inactive}.down" not in viewed
        assert viewed[0] == "moe.router.weight"
        assert res.bytes_skipped == 5 * one_expert_bytes
        assert res.bytes_paged == (
            tensors["moe.router.weight"].nbytes + 4 * one_expert_bytes  # shared + 3 active experts
        )
        assert res.per_expert_token_counts == (0, 4, 0, 0, 0, 6, 2, 0)
        assert res.coactivation_matrix.shape == (8, 8)
        assert np.all(np.diag(res.coactivation_matrix) == 0.0)
        assert res.coactivation_matrix[1, 5] == 4.0
        assert res.coactivation_matrix[5, 1] == 4.0
        assert res.coactivation_matrix[5, 6] == 2.0
        assert res.coactivation_matrix[6, 5] == 2.0
        assert res.coactivation_matrix[1, 6] == 0.0
        assert res.routing_entropy > 0.0
        assert res.epistemic_tag == "local-slice-activated"
        assert canonical_dumps(res.to_json())

    def test_inactive_oversized_expert_does_not_fail_budget(self, tmp_path: Path) -> None:
        # Expert 0 is small and active; expert 1 is huge and inactive -> must succeed!
        router = torch.tensor([[10.0, 0.0, 0.0, 0.0], [-10.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        tensors = {
            "r": router,
            "e0.w": torch.eye(4, dtype=torch.float32),
            "e1.w": torch.zeros((256, 4), dtype=torch.float32),  # 4096 bytes >> budget
        }
        p = _write_st(tmp_path / "moe_asym.safetensors", tensors)
        spec = MoEBlockSpec(
            block_index=0,
            router_name="r",
            expert_tensor_map={0: ("e0.w",), 1: ("e1.w",)},
            top_k=1,
            expert_forward_fn=lambda x, w: x @ next(iter(w.values())).T,
        )
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
        budget = StreamBudget(ram_budget_bytes=256, vram_budget_bytes=256)
        with donor_mod.open(p, budget_bytes=256) as donor:
            res = stream_moe_block(donor, spec, x, budget=budget)
            assert donor.resident_bytes() == 0
        assert res.active_experts_touched == (0,)
        assert res.bytes_skipped == 256 * 4 * 4
        assert torch.equal(res.output, x)

    def test_active_expert_exceeding_budget_raises_and_evicts(self, tmp_path: Path) -> None:
        path, _, spec = self._make_moe_donor(tmp_path, n_experts=8, d=16, d_ff=24)
        x = torch.zeros((2, 16), dtype=torch.float32)
        x[:, 0] = 1.0
        # Router is 8*16*4 = 512 bytes, expert is 2*24*16*4 = 3072 bytes.
        budget = StreamBudget(ram_budget_bytes=1024, vram_budget_bytes=1024)
        with donor_mod.open(path, budget_bytes=4096) as donor:
            with pytest.raises(ResidentBudgetError) as exc_info:
                stream_moe_block(donor, spec, x, budget=budget)
            assert exc_info.value.code == "donor.stream_budget"
            assert donor.resident_bytes() == 0

    def test_moe_exception_in_expert_and_router_evicts_views(self, tmp_path: Path) -> None:
        path, _, spec = self._make_moe_donor(tmp_path, n_experts=8, d=16, d_ff=24)
        x = torch.zeros((2, 16), dtype=torch.float32)
        x[:, 0] = 1.0
        budget = StreamBudget(ram_budget_bytes=1024 * 1024, vram_budget_bytes=1024 * 1024)

        def _bad_expert(inp: torch.Tensor, w: Mapping[str, torch.Tensor]) -> torch.Tensor:
            _pin = next(iter(w.values()))
            raise RuntimeError("expert boom")

        bad_spec = MoEBlockSpec(
            block_index=0,
            router_name=spec.router_name,
            expert_tensor_map=spec.expert_tensor_map,
            top_k=2,
            expert_forward_fn=_bad_expert,
        )
        with donor_mod.open(path, budget_bytes=1024 * 1024) as donor:
            try:
                stream_moe_block(donor, bad_spec, x, budget=budget)
            except DonorError as exc:
                _keep = exc
                assert donor.resident_bytes() == 0
            else:
                pytest.fail("expected DonorError")

            def _bad_router(inp: torch.Tensor, rw: torch.Tensor) -> torch.Tensor:
                _pin = rw
                raise RuntimeError("router boom")

            try:
                stream_moe_block(donor, spec, x, budget=budget, router_fn=_bad_router)
            except DonorError as exc:
                _keep2 = exc
                assert donor.resident_bytes() == 0
            else:
                pytest.fail("expected DonorError")

    def test_closed_donor_and_live_resident_refused(self, tmp_path: Path) -> None:
        path, _ = _make_mlp_donor(tmp_path, n_layers=1, d=8)
        x = torch.ones((2, 8), dtype=torch.float32)
        blocks = [
            StreamBlockSpec(block_index=0, tensor_names=("layers.0.w",), forward_fn=lambda h, w: h)
        ]
        budget = StreamBudget(ram_budget_bytes=1024 * 1024, vram_budget_bytes=1024 * 1024)
        d = donor_mod.open(path, budget_bytes=1024 * 1024)
        pinned = d.view("layers.0.w")
        with pytest.raises(DonorError) as exc_info:
            stream_layers(d, blocks, x, budget=budget)
        assert exc_info.value.code == "donor.resident_not_empty"
        del pinned
        d.close()
        with pytest.raises(DonorError):
            stream_layers(d, blocks, x, budget=budget)

    def test_moe_spec_and_input_validation(self, tmp_path: Path) -> None:
        fn = lambda x, w: x  # noqa: E731
        with pytest.raises(DonorError):
            MoEBlockSpec(
                block_index=0,
                router_name="r",
                expert_tensor_map={},
                top_k=1,
                expert_forward_fn=fn,
            )
        with pytest.raises(DonorError):
            MoEBlockSpec(
                block_index=0,
                router_name="r",
                expert_tensor_map={0: ("w0",)},
                top_k=2,
                expert_forward_fn=fn,
            )
        with pytest.raises(DonorError):
            MoEBlockSpec(
                block_index=0,
                router_name="r",
                expert_tensor_map={0: ("w0",)},
                top_k=True,  # type: ignore[arg-type]
                expert_forward_fn=fn,
            )
        with pytest.raises(DonorError):
            MoEBlockSpec(
                block_index=0,
                router_name="r",
                expert_tensor_map={1: ("w1",)},  # non-contiguous expert IDs
                top_k=1,
                expert_forward_fn=fn,
            )


# ------------------------------------------------------------------ Adversarial regression suite


class TestStreamRegressions:
    def test_exception_frame_view_eviction_on_post_forward_validation_failure(
        self, tmp_path: Path
    ) -> None:
        """Finding 1: donor mmap views in raw_out/logits/s_out/raw_y must evict even while
        the caller still holds the caught DonorError in an except block."""
        # 1. stream_layers: forward returns a NaN-containing donor mmap view directly
        nan_w = torch.full((8, 8), float("nan"), dtype=torch.float32)
        p_nan = _write_st(tmp_path / "nan_layer.safetensors", {"layers.0.w": nan_w})
        blocks_nan = [
            StreamBlockSpec(
                block_index=0,
                tensor_names=("layers.0.w",),
                forward_fn=lambda h, w: w["layers.0.w"],
            )
        ]
        # Also test returning a tuple containing a view (fails isinstance Tensor check)
        p_ok, _ = _make_mlp_donor(tmp_path, n_layers=1, d=8)
        blocks_tuple = [
            StreamBlockSpec(
                block_index=0,
                tensor_names=("layers.0.w",),
                forward_fn=lambda h, w: (w["layers.0.w"],),  # type: ignore[return-value]
            )
        ]
        budget = StreamBudget(ram_budget_bytes=1024 * 1024, vram_budget_bytes=1024 * 1024)
        x = torch.ones((2, 8), dtype=torch.float32)

        with donor_mod.open(p_nan, budget_bytes=1024 * 1024) as donor:
            try:
                stream_layers(donor, blocks_nan, x, budget=budget)
            except DonorError as exc:
                _held = exc
                assert donor.resident_bytes() == 0
            else:
                pytest.fail("expected DonorError on NaN view output")

        with donor_mod.open(p_ok, budget_bytes=1024 * 1024) as donor:
            try:
                stream_layers(donor, blocks_tuple, x, budget=budget)
            except DonorError as exc:
                _held2 = exc
                assert donor.resident_bytes() == 0
            else:
                pytest.fail("expected DonorError on tuple-wrapped view output")

        # 2. stream_moe_block: router, shared, and active expert returning views that fail checks
        router = torch.tensor([[10.0, 0.0, 0.0, 0.0], [9.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        moe_tensors = {
            "r": router,
            "s.w": torch.eye(4, dtype=torch.float32),
            "e0.w": torch.eye(4, dtype=torch.float32),
            "e1.w": torch.eye(4, dtype=torch.float32),
        }
        p_moe = _write_st(tmp_path / "moe_leak.safetensors", moe_tensors)
        xm = torch.ones((3, 4), dtype=torch.float32)

        with donor_mod.open(p_moe, budget_bytes=1024 * 1024) as donor:
            # Router returns router_view directly (shape (2, 4) != (3, 2))
            spec_r = MoEBlockSpec(
                block_index=0,
                router_name="r",
                expert_tensor_map={0: ("e0.w",), 1: ("e1.w",)},
                top_k=1,
                expert_forward_fn=lambda inp, w: inp,
            )
            try:
                stream_moe_block(donor, spec_r, xm, budget=budget, router_fn=lambda inp, rw: rw)
            except DonorError as exc:
                _held_r = exc
                assert donor.resident_bytes() == 0
            else:
                pytest.fail("expected DonorError on bad router view shape")

            # Shared expert returns shared weight view directly (shape (4, 4), rows 4 != 3)
            spec_s = MoEBlockSpec(
                block_index=0,
                router_name="r",
                expert_tensor_map={0: ("e0.w",), 1: ("e1.w",)},
                top_k=1,
                expert_forward_fn=lambda inp, w: inp,
                shared_expert_names=("s.w",),
                shared_forward_fn=lambda inp, w: w["s.w"],
            )
            try:
                stream_moe_block(donor, spec_s, xm, budget=budget)
            except DonorError as exc:
                _held_s = exc
                assert donor.resident_bytes() == 0
            else:
                pytest.fail("expected DonorError on bad shared view shape")

            # Active expert returns expert weight view directly (shape (4, 4), rows 4 != 3)
            spec_e = MoEBlockSpec(
                block_index=0,
                router_name="r",
                expert_tensor_map={0: ("e0.w",), 1: ("e1.w",)},
                top_k=1,
                expert_forward_fn=lambda inp, w: next(iter(w.values())),
            )
            try:
                stream_moe_block(donor, spec_e, xm, budget=budget)
            except DonorError as exc:
                _held_e = exc
                assert donor.resident_bytes() == 0
            else:
                pytest.fail("expected DonorError on bad expert view shape")

    def test_offset_numpy_view_aliasing_is_cloned_and_evicted(self, tmp_path: Path) -> None:
        """Finding 2: torch.from_numpy(w[...].numpy()[1:]) shares overlapping mmap storage."""
        path, tensors = _make_mlp_donor(tmp_path, n_layers=1, d=8)
        x = torch.ones((2, 8), dtype=torch.float32)
        blocks = [
            StreamBlockSpec(
                block_index=0,
                tensor_names=("layers.0.w",),
                forward_fn=lambda h, w: torch.from_numpy(w["layers.0.w"].numpy()[1:]),
            )
        ]
        budget = StreamBudget(ram_budget_bytes=1024 * 1024, vram_budget_bytes=1024 * 1024)
        with donor_mod.open(path, budget_bytes=1024 * 1024) as donor:
            res = stream_layers(donor, blocks, x, budget=budget)
            assert donor.resident_bytes() == 0
        # Still valid after donor is closed!
        assert torch.equal(res.output, tensors["layers.0.w"][1:])

        # Unit check on _shares_any_storage including offset NumPy view, 0-byte, and containers
        base = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        offset_np = torch.from_numpy(base.numpy()[1:])
        unrelated = torch.zeros((5, 4), dtype=torch.float32)
        empty_t = torch.empty((0, 4), dtype=torch.float32)
        views = {"w": base}
        assert _shares_any_storage(offset_np, views) is True
        assert _shares_any_storage((unrelated, [offset_np]), views) is True
        assert _shares_any_storage({"k": offset_np}, views) is True
        assert _shares_any_storage(unrelated, views) is False
        assert _shares_any_storage(empty_t, views) is False

    def test_checkpoint_metadata_extra_tensors_nan_and_collision(self, tmp_path: Path) -> None:
        """Finding 3: filename collision, metadata tampering, extra tensors, NaN & shape checks."""
        from arah import tensor_id

        t = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        probe_a = "a" * 64
        probe_b = "b" * 64

        # 1. Distinct probe_digest / provenance with identical activation tensor never collide!
        cdir = tmp_path / "cache"
        ckpt_a = save_activation_checkpoint(
            t,
            layer_index=1,
            probe_digest=probe_a,
            provenance="local-synthetic-probe",
            cache_dir=cdir,
        )
        ckpt_b = save_activation_checkpoint(
            t,
            layer_index=1,
            probe_digest=probe_b,
            provenance="upstream-exact-probe",
            cache_dir=cdir,
        )
        assert ckpt_a.path is not None
        assert ckpt_b.path is not None
        assert ckpt_a.path != ckpt_b.path
        assert torch.equal(load_activation_checkpoint(ckpt_a), t)
        assert torch.equal(load_activation_checkpoint(ckpt_b), t)

        # 2. Missing metadata raises DonorDigestError
        no_meta_path = tmp_path / "no_meta.safetensors"
        safetensors.torch.save_file({"activation": t}, str(no_meta_path))
        bad_no_meta = ActivationCheckpoint(
            layer_index=1,
            shape=(2, 2),
            dtype="float32",
            digest=ckpt_a.digest,
            path=no_meta_path,
            probe_digest=probe_a,
            provenance="local-synthetic-probe",
        )
        with pytest.raises(DonorDigestError):
            load_activation_checkpoint(bad_no_meta)

        # 3. Mismatched metadata (probe_digest / provenance / layer_index) raises DonorDigestError
        wrong_prov_ckpt = ActivationCheckpoint(
            layer_index=1,
            shape=(2, 2),
            dtype="float32",
            digest=ckpt_a.digest,
            path=ckpt_a.path,
            probe_digest=probe_a,
            provenance="upstream-exact-probe",
        )
        with pytest.raises(DonorDigestError):
            load_activation_checkpoint(wrong_prov_ckpt)

        # 4. Extra tensor raises DonorDigestError
        extra_path = tmp_path / "extra.safetensors"
        safetensors.torch.save_file(
            {"activation": t, "sneaky": torch.zeros(1)},
            str(extra_path),
            metadata={
                "layer_index": "1",
                "digest": ckpt_a.digest,
                "probe_digest": probe_a,
                "provenance": "local-synthetic-probe",
            },
        )
        bad_extra = ActivationCheckpoint(
            layer_index=1,
            shape=(2, 2),
            dtype="float32",
            digest=ckpt_a.digest,
            path=extra_path,
            probe_digest=probe_a,
            provenance="local-synthetic-probe",
        )
        with pytest.raises(DonorDigestError):
            load_activation_checkpoint(bad_extra)

        # 5. Forged NaN tensor with matching digest & metadata raises DonorError (nonfinite)
        nan_t = torch.tensor([[float("nan"), 1.0], [2.0, 3.0]], dtype=torch.float32)
        nan_digest = tensor_id.digest(nan_t)
        nan_path = tmp_path / "forged_nan.safetensors"
        safetensors.torch.save_file(
            {"activation": nan_t},
            str(nan_path),
            metadata={
                "layer_index": "0",
                "digest": nan_digest,
                "probe_digest": probe_a,
                "provenance": "local-synthetic-probe",
            },
        )
        forged_nan_ckpt = ActivationCheckpoint(
            layer_index=0,
            shape=(2, 2),
            dtype="float32",
            digest=nan_digest,
            path=nan_path,
            probe_digest=probe_a,
            provenance="local-synthetic-probe",
        )
        with pytest.raises(DonorError) as exc_info:
            load_activation_checkpoint(forged_nan_ckpt)
        assert exc_info.value.code == "donor.nonfinite"

        p_mlp, _ = _make_mlp_donor(tmp_path, n_layers=1, d=2)
        blocks = [
            StreamBlockSpec(block_index=0, tensor_names=("layers.0.w",), forward_fn=lambda h, w: h)
        ]
        with donor_mod.open(p_mlp, budget_bytes=1024 * 1024) as donor:
            with pytest.raises(DonorError) as exc_info2:
                stream_layers(
                    donor,
                    blocks,
                    None,
                    budget=StreamBudget(
                        ram_budget_bytes=1024 * 1024, vram_budget_bytes=1024 * 1024
                    ),
                    start_layer=0,
                    end_layer=1,
                    cached_input=forged_nan_ckpt,
                )
            assert exc_info2.value.code == "donor.nonfinite"

        # 6. ActivationCheckpoint.__post_init__ rejects empty shapes and bool/complex dtypes
        for bad_shape, bad_dtype in (
            ((), "float32"),
            ((0, 4), "float32"),
            ((2, 2), "bool"),
            ((2, 2), "complex64"),
            ((2, 2), "complex128"),
        ):
            with pytest.raises(DonorError):
                ActivationCheckpoint(
                    layer_index=0,
                    shape=bad_shape,
                    dtype=bad_dtype,
                    digest=probe_a,
                    path=None,
                    probe_digest=probe_a,
                    provenance="local-synthetic-probe",
                )

    def test_moe_rejects_integer_router_expert_and_shape_device_mismatch(
        self, tmp_path: Path
    ) -> None:
        """Finding 11: stream_moe_block rejects integer router/expert & trailing shape/device."""
        budget = StreamBudget(ram_budget_bytes=1024 * 1024, vram_budget_bytes=1024 * 1024)
        x = torch.ones((2, 4), dtype=torch.float32)

        # Integer router tensor in default router path
        p_int_r = _write_st(
            tmp_path / "int_router.safetensors",
            {
                "r": torch.ones((2, 4), dtype=torch.int32),
                "e0": torch.eye(4, dtype=torch.float32),
                "e1": torch.eye(4, dtype=torch.float32),
            },
        )
        spec_int_r = MoEBlockSpec(
            block_index=0,
            router_name="r",
            expert_tensor_map={0: ("e0",), 1: ("e1",)},
            top_k=1,
            expert_forward_fn=lambda inp, w: inp,
        )
        with donor_mod.open(p_int_r, budget_bytes=1024 * 1024) as donor:
            with pytest.raises(DonorError) as exc_info:
                stream_moe_block(donor, spec_int_r, x, budget=budget)
            assert exc_info.value.code == "donor.invalid"
            assert donor.resident_bytes() == 0

        # Float router, but custom router_fn / expert_forward_fn / shape / device errors
        p_flt = _write_st(
            tmp_path / "flt_moe.safetensors",
            {
                "r": torch.tensor([[10.0, 0.0, 0.0, 0.0], [9.0, 0.0, 0.0, 0.0]]),
                "s": torch.eye(4, dtype=torch.float32),
                "e0": torch.eye(4, dtype=torch.float32),
                "e1": torch.eye(4, dtype=torch.float32),
            },
        )
        with donor_mod.open(p_flt, budget_bytes=1024 * 1024) as donor:
            # Integer logits from router_fn
            with pytest.raises(DonorError) as exc_r:
                stream_moe_block(
                    donor,
                    spec_int_r,
                    x,
                    budget=budget,
                    router_fn=lambda inp, rw: torch.ones((inp.shape[0], 2), dtype=torch.int64),
                )
            assert exc_r.value.code == "donor.invalid"
            assert donor.resident_bytes() == 0

            # Integer expert output
            spec_int_e = MoEBlockSpec(
                block_index=0,
                router_name="r",
                expert_tensor_map={0: ("e0",), 1: ("e1",)},
                top_k=2,
                expert_forward_fn=lambda inp, w: torch.ones((inp.shape[0], 4), dtype=torch.int32),
            )
            with pytest.raises(DonorError) as exc_e:
                stream_moe_block(donor, spec_int_e, x, budget=budget)
            assert exc_e.value.code == "donor.invalid"
            assert donor.resident_bytes() == 0

            # Mismatched trailing shape between experts 0 and 1
            def _shape_mismatch_fwd(
                inp: torch.Tensor, w: Mapping[str, torch.Tensor]
            ) -> torch.Tensor:
                if "e0" in w:
                    return torch.ones((inp.shape[0], 4), dtype=torch.float32)
                return torch.ones((inp.shape[0], 6), dtype=torch.float32)

            spec_shape = MoEBlockSpec(
                block_index=0,
                router_name="r",
                expert_tensor_map={0: ("e0",), 1: ("e1",)},
                top_k=2,
                expert_forward_fn=_shape_mismatch_fwd,
            )
            with pytest.raises(DonorError) as exc_sh:
                stream_moe_block(donor, spec_shape, x, budget=budget)
            assert exc_sh.value.code == "donor.shape_mismatch"
            assert donor.resident_bytes() == 0

            # Mismatched device between experts 0 (cpu) and 1 (meta)
            def _dev_mismatch_fwd(inp: torch.Tensor, w: Mapping[str, torch.Tensor]) -> torch.Tensor:
                if "e0" in w:
                    return torch.ones((inp.shape[0], 4), dtype=torch.float32)
                return torch.empty((inp.shape[0], 4), dtype=torch.float32, device="meta")

            spec_dev = MoEBlockSpec(
                block_index=0,
                router_name="r",
                expert_tensor_map={0: ("e0",), 1: ("e1",)},
                top_k=2,
                expert_forward_fn=_dev_mismatch_fwd,
            )
            with pytest.raises(DonorError) as exc_dev:
                stream_moe_block(donor, spec_dev, x, budget=budget)
            assert exc_dev.value.code == "donor.shape_mismatch"
            assert donor.resident_bytes() == 0

    def test_save_activation_checkpoint_wraps_io_errors(self, tmp_path: Path) -> None:
        """Finding 16: OSError when cache_dir is a regular file wraps into DonorError(donor.io)."""
        regular_file = tmp_path / "not_a_dir"
        regular_file.write_text("hi")
        t = torch.ones((2, 2), dtype=torch.float32)
        with pytest.raises(DonorError) as exc_info:
            save_activation_checkpoint(
                t,
                layer_index=0,
                probe_digest="a" * 64,
                provenance="local-synthetic-probe",
                cache_dir=regular_file,
            )
        assert exc_info.value.code == "donor.io"

    def test_stream_budget_enforces_int64_upper_bound(self) -> None:
        """Finding 18: StreamBudget rejects > (1<<63)-1 so canonical_dumps never fails."""
        max_i64 = (1 << 63) - 1
        ok = StreamBudget(ram_budget_bytes=max_i64, vram_budget_bytes=max_i64)
        assert canonical_dumps(ok.to_json())

        for bad_ram, bad_vram in (
            (1 << 63, 1024),
            (1024, 1 << 63),
            (10**5000, 1024),
        ):
            with pytest.raises(DonorError):
                StreamBudget(ram_budget_bytes=bad_ram, vram_budget_bytes=bad_vram)
