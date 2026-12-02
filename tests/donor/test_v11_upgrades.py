"""Tests for v11-1 donor upgrades: cycle-tolerant zero-pickle walker, HF Hub symlinks,
DDP strip_prefix & dotted root, Donor ergonomics, _GuardedMetaPath.insert, task-vector
merge audit, negative-weight variance inflation, gated specialist, correlated fusion,
Bezier-simplex manifold, teacher distillation floors, and MoE routing capacity barriers."""

from __future__ import annotations

import io
import json
import math
import time
import zipfile
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
import safetensors.torch
import torch

from arah._canonical import canonical_dumps, canonical_loads
from arah.compress.certificate import certify
from arah.compress.formats import Keep
from arah.compress.plan import CompressionPlan
from arah.donor import handle as handle_mod
from arah.donor._pickle import DEFAULT_BUDGET, OpaqueObject, WalkBudget, iter_tree, walk_pickle
from arah.donor.handle import open as open_donor
from arah.donor.merge import (
    BezierSimplexManifold,
    CorrelatedFusionResult,
    GatedSpecialistResult,
    ManifoldEnsembleResult,
    TaskVectorMergeAudit,
    audit_task_vector_merge,
    certify_standalone_subprocess,
    evaluate_manifold_ensemble,
    fit_bezier_simplex,
    merge_parent_weights,
    optimal_correlated_fusion,
    reweight_subset_mass,
    sample_manifold_weights,
)
from arah.donor.stream import (
    MoEBlockSpec,
    MoERoutingCapacityReport,
    StreamBudget,
    moe_routing_capacity_audit,
    stream_moe_block,
)
from arah.donor.transplant import audit_teacher_signal
from arah.errors import DonorDigestError, DonorError, UnsafeFormatError

_HEX_A = "a" * 64
_HEX_B = "b" * 64


def _save_st(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    safetensors.torch.save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))
    return path


def _make_torch_zip_with_pickle(path: Path, data_pkl: bytes, storages: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/version", b"3\n")
        zf.writestr("archive/byteorder", b"little")
        zf.writestr("archive/data.pkl", data_pkl)
        for key, raw in storages.items():
            zf.writestr(f"archive/data/{key}", raw)
    return path


def _build_cyclic_lightning_ckpt(path: Path) -> tuple[Path, torch.Tensor]:
    """Build a torch zip checkpoint containing a real tensor in state_dict AND cyclic
    OmegaConf-style metadata in hyper_parameters without running pickle on load."""
    w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    raw = w.numpy().tobytes()
    # Build pickle v2 bytes manually:
    # {
    #   "state_dict": {"fc.weight": _rebuild_tensor_v2(storage_0, 0, (2, 2), (2, 1), False, {})},
    #   "hyper_parameters": DictConfig_instance (with state {"_parent": <self>, "lr": 1e-3}),
    # }
    buf = io.BytesIO()
    buf.write(b"\x80\x02}")  # PROTO 2, EMPTY_DICT
    # Key "state_dict"
    buf.write(b"\x8c\nstate_dict}")  # SHORT_BINUNICODE "state_dict", EMPTY_DICT
    buf.write(b"\x8c\tfc.weight")  # SHORT_BINUNICODE "fc.weight"
    # _rebuild_tensor_v2(BINPERSID(storage), 0, (2, 2), (2, 1), False, {})
    buf.write(b"ctorch._utils\n_rebuild_tensor_v2\n")
    buf.write(b"(")  # MARK
    # persistent id tuple:
    buf.write(b"(")
    buf.write(b"\x8c\x07storage")
    buf.write(b"ctorch\nFloatStorage\n")
    buf.write(b"\x8c\x010")
    buf.write(b"\x8c\x03cpu")
    buf.write(b"K\x04")  # BININT1 4
    buf.write(b"tQ")  # TUPLE, BINPERSID
    buf.write(b"K\x00")  # offset 0
    buf.write(b"K\x02K\x02\x86")  # (2, 2)
    buf.write(b"K\x02K\x01\x86")  # (2, 1)
    buf.write(b"\x89")  # NEWFALSE
    buf.write(b"}")  # empty hooks dict
    buf.write(b"tR")  # TUPLE, REDUCE
    buf.write(b"s")  # SETITEM state_dict["fc.weight"]
    buf.write(b"s")  # SETITEM root["state_dict"]

    # Key "hyper_parameters": cyclic OpaqueObject omegaconf.DictConfig referring to itself!
    buf.write(b"\x8c\x10hyper_parameters")
    buf.write(b"comegaconf.dictconfig\nDictConfig\n)\x81q\x05")  # NEWOBJ -> memo[5]
    buf.write(b"}\x8c\x07_parent h\x05s".replace(b" ", b""))  # {"_parent": memo[5]}
    buf.write(b"b")  # BUILD
    buf.write(b"s")  # SETITEM root["hyper_parameters"]
    buf.write(b".")  # STOP
    return _make_torch_zip_with_pickle(path, buf.getvalue(), {"0": raw}), w


def _build_cyclic_tensor_param_state_ckpt(path: Path) -> Path:
    """Build a torch zip where a Parameter's param_state contains a cycle (must be refused)."""
    w = torch.tensor([1.0, 2.0], dtype=torch.float32)
    raw = w.numpy().tobytes()
    buf = io.BytesIO()
    buf.write(b"\x80\x02}")
    buf.write(b"\x8c\x01w")
    buf.write(b"ctorch._utils\n_rebuild_parameter_with_state\n")
    buf.write(b"(")
    # inner tensor
    buf.write(b"ctorch._utils\n_rebuild_tensor_v2\n(")
    buf.write(b"(\x8c\x07storage")
    buf.write(b"ctorch\nFloatStorage\n\x8c\x010\x8c\x03cpuK\x02tQ")
    buf.write(b"K\x00K\x02\x85K\x01\x85\x89}tR")
    buf.write(b"\x88")  # requires_grad=True
    buf.write(b"}")  # hooks
    # cyclic param_state dict: d = {}; d["self"] = d
    buf.write(b"}q\x09\x8c\x04selfh\x09s")
    buf.write(b"tR")
    buf.write(b"s.")
    return _make_torch_zip_with_pickle(path, buf.getvalue(), {"0": raw})


# ------------------------------------------------------------------ Item 4: Donor Ergonomics


class TestZeroPickleCyclesSymlinksDDPAndErgonomics:
    def test_cycle_tolerant_lightning_ckpt_and_strict_tensor_meta_cycle_refusal(
        self, tmp_path: Path
    ) -> None:
        ckpt_path, expected_w = _build_cyclic_lightning_ckpt(tmp_path / "lightning.ckpt")

        # M2: Default donor.open() AND walk_budget=DEFAULT_BUDGET strictly refuse cycles
        # with a helpful hint pointing to cycles='opaque'.
        with pytest.raises(UnsafeFormatError, match="cycles='opaque'") as ei_def:
            open_donor(ckpt_path, root="state_dict", budget_bytes=16 * 1024 * 1024)
        assert "cycle" in str(ei_def.value)

        with pytest.raises(UnsafeFormatError, match="cycles='opaque'"):
            open_donor(
                ckpt_path,
                root="state_dict",
                budget_bytes=16 * 1024 * 1024,
                walk_budget=DEFAULT_BUDGET,
            )

        # Explicit cycles="opaque" tolerates non-tensor metadata cycles & records <cycle:...>
        with open_donor(
            ckpt_path, root="state_dict", budget_bytes=16 * 1024 * 1024, cycles="opaque"
        ) as d:
            assert d.names() == ("fc.weight",)
            assert torch.equal(d.materialize("fc.weight"), expected_w)
            assert any(name.startswith("<cycle:") for name in d.opaque)
            assert "omegaconf.dictconfig.DictConfig" in d.opaque

        # Also works without root= and via WalkBudget(cycles="opaque")
        with open_donor(
            ckpt_path,
            budget_bytes=16 * 1024 * 1024,
            walk_budget=WalkBudget(cycles="opaque"),
        ) as d_all:
            assert "state_dict.fc.weight" in d_all.names()
            assert any(name.startswith("<cycle:") for name in d_all.opaque)

        # Explicit cycles="error" refuses non-tensor cycles strictly.
        with pytest.raises(UnsafeFormatError, match="cycle"):
            open_donor(ckpt_path, budget_bytes=16 * 1024 * 1024, cycles="error")

        # Direct walk_pickle with WalkBudget(cycles="opaque") yields OpaqueObject at cycle edge.
        cyclic_list_pkl = b"]q\x00h\x00a."
        tree = walk_pickle(
            cyclic_list_pkl,
            persistent_load=lambda x: x,
            budget=WalkBudget(cycles="opaque"),
        )
        seen_opaque = [
            node
            for _, node in iter_tree(tree, WalkBudget(cycles="opaque"))
            if isinstance(node, OpaqueObject)
        ]
        assert len(seen_opaque) == 1
        assert seen_opaque[0].name == "<cycle:list>"

        # Cycles inside tensor metadata (Parameter param_state) MUST ALWAYS be refused!
        bad_ckpt = _build_cyclic_tensor_param_state_ckpt(tmp_path / "bad_tensor_cycle.ckpt")
        with pytest.raises(UnsafeFormatError, match="cycle"):
            open_donor(bad_ckpt, budget_bytes=16 * 1024 * 1024, cycles="opaque")

    def test_hf_hub_symlinks_allowed_within_root_and_escape_refused(self, tmp_path: Path) -> None:
        cache = tmp_path / "hf_cache"
        blobs = cache / "blobs"
        snap = cache / "snapshots" / "rev123"
        blobs.mkdir(parents=True)
        snap.mkdir(parents=True)

        w1 = torch.randn(4, 4)
        w2 = torch.randn(4, 4)
        blob1 = _save_st(blobs / "sha_blob_1", {"a.weight": w1})
        blob2 = _save_st(blobs / "sha_blob_2", {"b.weight": w2})
        idx_blob = blobs / "sha_index"
        idx_blob.write_text(
            canonical_dumps(
                {
                    "weight_map": {
                        "a.weight": "model-00001-of-00002.safetensors",
                        "b.weight": "model-00002-of-00002.safetensors",
                    }
                }
            ),
            encoding="utf-8",
        )
        link1 = snap / "model-00001-of-00002.safetensors"
        link2 = snap / "model-00002-of-00002.safetensors"
        link_idx = snap / "model.safetensors.index.json"
        link1.symlink_to("../../blobs/sha_blob_1")
        link2.symlink_to("../../blobs/sha_blob_2")
        link_idx.symlink_to("../../blobs/sha_index")

        # Without allow_symlink_within: refused!
        with pytest.raises(DonorError) as ei:
            open_donor(link1, budget_bytes=16 * 1024 * 1024)
        assert ei.value.code == "donor.unsafe_path"

        # Single symlink file inside cache root succeeds!
        with open_donor(link1, budget_bytes=16 * 1024 * 1024, allow_symlink_within=cache) as d:
            assert d.names() == ("a.weight",)
            assert torch.equal(d.materialize("a.weight"), w1)
            # Repointing the symlink after open is detected as donor.changed!
            link1.unlink()
            link1.symlink_to(blob2)
            with pytest.raises(DonorError) as ei_chg:
                d.materialize("a.weight")
            assert ei_chg.value.code == "donor.changed"

        # Restore link1 and test sharded index through HF Hub symlinks!
        link1.unlink()
        link1.symlink_to(blob1)
        with open_donor(link_idx, budget_bytes=16 * 1024 * 1024, allow_symlink_within=cache) as ds:
            assert ds.names() == ("a.weight", "b.weight")
            assert torch.equal(ds.materialize("a.weight"), w1)
            assert torch.equal(ds.materialize("b.weight"), w2)

        # Escaping symlink (and sibling prefix trap hf_cache_evil) MUST be refused!
        evil_dir = tmp_path / "hf_cache_evil"
        evil_dir.mkdir()
        evil_blob = _save_st(evil_dir / "secret.safetensors", {"x": torch.ones(2)})
        escape_link = snap / "escape.safetensors"
        escape_link.symlink_to(evil_blob)
        with pytest.raises(DonorError) as ei_esc:
            open_donor(escape_link, budget_bytes=16 * 1024 * 1024, allow_symlink_within=cache)
        assert ei_esc.value.code == "donor.unsafe_path"

        # H2: Parent-directory symlink escape where leaf is a REGULAR file MUST be refused!
        parent_escape = snap / "evil_subdir"
        parent_escape.symlink_to(evil_dir)
        with pytest.raises(DonorError) as ei_parent:
            open_donor(
                parent_escape / "secret.safetensors",
                budget_bytes=16 * 1024 * 1024,
                allow_symlink_within=cache,
            )
        assert ei_parent.value.code == "donor.unsafe_path"

        # H2: Sharded index whose parent directory escapes allow_symlink_within MUST be refused!
        evil_idx = evil_dir / "evil.safetensors.index.json"
        evil_idx.symlink_to(idx_blob)  # index leaf points inside cache, but parent is outside!
        with pytest.raises(DonorError) as ei_idx_parent:
            open_donor(evil_idx, budget_bytes=16 * 1024 * 1024, allow_symlink_within=cache)
        assert ei_idx_parent.value.code == "donor.unsafe_path"

        # H2 + L3: Symlink loop and dangling symlink raise donor.unsafe_path with accurate msg!
        loop_a = snap / "loop_a.safetensors"
        loop_b = snap / "loop_b.safetensors"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        with pytest.raises(DonorError) as ei_loop:
            open_donor(loop_a, budget_bytes=16 * 1024 * 1024, allow_symlink_within=cache)
        assert ei_loop.value.code == "donor.unsafe_path"
        assert "loop" in str(ei_loop.value).lower()
        assert "changed concurrently" not in str(ei_loop.value).lower()

        dangling = snap / "dangling.safetensors"
        dangling.symlink_to(blobs / "does_not_exist")
        with pytest.raises(DonorError) as ei_dang:
            open_donor(dangling, budget_bytes=16 * 1024 * 1024, allow_symlink_within=cache)
        assert ei_dang.value.code == "donor.unsafe_path"
        assert "changed concurrently" not in str(ei_dang.value).lower()

    def test_ddp_strip_prefix_dotted_root_and_donor_ergonomics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = torch.randn(4, 3)
        b = torch.randn(4)
        aux = torch.randn(2)
        p = _save_st(
            tmp_path / "ddp.safetensors",
            {
                "model.module.fc.weight": w,
                "model.module.fc.bias": b,
                "model.aux.scale": aux,
                "optimizer.step": torch.tensor([1.0]),
            },
        )

        # Dotted root="model.module" with exact partition accounting!
        with open_donor(p, root="model.module", budget_bytes=16 * 1024 * 1024) as d:
            assert d.keys() == ("fc.bias", "fc.weight")
            assert d.keys("*.weight") == ("fc.weight",)
            assert isinstance(d.tensors, MappingProxyType)
            assert d.tensors["fc.weight"].numel == 12
            assert d.info("fc.bias").numel == 4
            assert set(d.roots()) == {"model.module", "model.aux", "optimizer"}
            plan = CompressionPlan(d, exclude={"model.aux": "aux head", "optimizer": "opt state"})
            plan.assign("fc.weight", Keep(), why="keep")
            plan.assign("fc.bias", Keep(), why="keep")
            cert, _ = certify(plan, keep_packed=False)
            assert cert.partition_exact is True
            assert cert.donor_total_params == 12 + 4 + 2 + 1

        # root="model" + strip_prefix="module." (and strip_prefix="module")!
        with open_donor(
            p, root="model", strip_prefix="module.", budget_bytes=16 * 1024 * 1024
        ) as d2:
            keys = d2.keys()
            assert "fc.weight" in keys
            assert "fc.bias" in keys
            assert "aux.scale" in keys
            assert torch.equal(d2.materialize("fc.weight"), w)

        # pin_in_place avoids double-hashing!
        hash_calls = 0
        orig_hash = handle_mod._hash_fd

        def _count_hash(*args: Any, **kwargs: Any) -> Any:
            nonlocal hash_calls
            hash_calls += 1
            return orig_hash(*args, **kwargs)

        monkeypatch.setattr(handle_mod, "_hash_fd", _count_hash)
        with open_donor(p, budget_bytes=16 * 1024 * 1024) as d3:
            assert hash_calls == 1
            assert d3.pinned is False
            # L2: sibling with_layout() view shares pinned state via _SharedHandleState!
            d3_view = d3.with_layout()
            assert d3_view.pinned is False
            dig = d3.pin_in_place()
            assert d3.pinned is True
            assert d3_view.pinned is True
            assert d3_view.manifest()["pinned"] is True
            assert dig == d3.digest
            assert hash_calls == 1  # zero extra hashing!
            # Wrong explicit digest raises DonorDigestError.
            with pytest.raises(DonorDigestError):
                d3.pin_in_place("0" * 64)

        # L2: malformed strip_prefix and dotted root values are strictly rejected.
        for bad_prefix in ("", ".", "..", ".module", "a..b", "module.."):
            with pytest.raises(DonorError) as ei_sp:
                open_donor(p, strip_prefix=bad_prefix, budget_bytes=16 * 1024 * 1024)
            assert ei_sp.value.code == "donor.invalid"

        for bad_root in (".", ".model", "model.", "model.module.", "model..module"):
            with pytest.raises(DonorError) as ei_rt:
                open_donor(p, root=bad_root, budget_bytes=16 * 1024 * 1024)
            assert ei_rt.value.code == "donor.invalid"


# ------------------------------------------------------------------ Item 5: Merge & Transplant


class TestMergeAndTransplantUpgrades:
    def test_guarded_meta_path_allows_third_party_insert_behind_blocker(self) -> None:
        code = (
            "import importlib.abc, sys\n"
            "class ThirdPartyHook(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        return None\n"
            "hook = ThirdPartyHook()\n"
            "sys.meta_path.insert(0, hook)\n"
            "assert sys.meta_path[1] is hook\n"
            "try:\n"
            "    import statistics\n"
            "    raise AssertionError('blocked package should not import')\n"
            "except ImportError:\n"
            "    pass\n"
            "print('ok')\n"
        )
        res = certify_standalone_subprocess(
            code,
            blocked_packages=("statistics",),
            timeout_s=15.0,
        )
        assert res.passed is True, f"unexpected error: {res.error}"
        assert "statistics" in res.attempted_blocked_imports

        # Replacing index 0 directly is STILL rejected as tamper!
        tamper_code = "import sys\nsys.meta_path[0] = sys.meta_path[-1]\n"
        res_t = certify_standalone_subprocess(
            tamper_code, blocked_packages=("statistics",), timeout_s=15.0
        )
        assert res_t.passed is False
        assert res_t.error is not None
        assert "meta_path" in res_t.error

        # H3: __imul__ (*= 0) bypass attempt is caught and blocked by audit hook!
        imul_code = (
            "import sys\n"
            "saved = list(sys.meta_path)\n"
            "sys.meta_path *= 0\n"
            "sys.meta_path.extend(saved[1:])\n"
            "try:\n"
            "    import statistics\n"
            "    print('LEAKED')\n"
            "except ImportError:\n"
            "    pass\n"
            "sys.meta_path.clear()\n"
            "sys.meta_path += saved\n"
        )
        res_imul = certify_standalone_subprocess(
            imul_code, blocked_packages=("statistics",), timeout_s=15.0
        )
        assert res_imul.passed is False
        assert "statistics" in res_imul.attempted_blocked_imports

        # H3: C-level list.pop(sys.meta_path, 0) + restore cannot bypass sys.addaudithook!
        c_pop_code = (
            "import sys\n"
            "blocker = list.pop(sys.meta_path, 0)\n"
            "leaked = False\n"
            "try:\n"
            "    import statistics\n"
            "    leaked = True\n"
            "except ImportError:\n"
            "    pass\n"
            "list.insert(sys.meta_path, 0, blocker)\n"
            "assert not leaked, 'audit hook failed to block C-level list.pop bypass!'\n"
        )
        res_cpop = certify_standalone_subprocess(
            c_pop_code, blocked_packages=("statistics",), timeout_s=15.0
        )
        assert res_cpop.passed is False
        assert "statistics" in res_cpop.attempted_blocked_imports

        # H3: __index__ coercion in insert() works cleanly and keeps blocker at index 0.
        idx_code = (
            "import importlib.abc, sys\n"
            "class ZeroIdx:\n"
            "    def __index__(self):\n"
            "        return 0\n"
            "class Dummy(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        return None\n"
            "d = Dummy()\n"
            "sys.meta_path.insert(ZeroIdx(), d)\n"
            "assert sys.meta_path[1] is d\n"
        )
        res_idx = certify_standalone_subprocess(
            idx_code, blocked_packages=("statistics",), timeout_s=15.0
        )
        assert res_idx.passed is True, f"unexpected error: {res_idx.error}"

    def test_audit_task_vector_merge_exact_decomposition_sign_conflict_and_disjoint_subspace(
        self,
    ) -> None:
        # Opposite sign vectors: exact cancellation energy sum((d1 - d2)^2 / 4)
        d1 = torch.tensor([2.0, -4.0, 6.0, 0.0], dtype=torch.float64)
        d2 = torch.tensor([-2.0, 4.0, 6.0, 0.0], dtype=torch.float64)
        res = audit_task_vector_merge({"t1": d1, "t2": d2})
        assert isinstance(res, TaskVectorMergeAudit)
        assert res.decomposition_residual < 1e-12
        assert res.merged_norm_sq == pytest.approx(res.sum_individual_norm_sq + res.cross_term_sum)
        expected_cancel = float(torch.sum((d1 - d2) ** 2).item()) / 4.0
        assert res.pairwise_cancellation_energy["t1|t2"] == pytest.approx(expected_cancel)
        assert res.total_averaging_cancellation_energy == pytest.approx(expected_cancel)
        assert res.pairwise_sign_conflict_energy["t1|t2"] == pytest.approx(expected_cancel)
        assert res.pairwise_sign_conflict_fraction["t1|t2"] == pytest.approx(0.5)
        assert res.disjoint_subspace_zero_interference is False
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

        # Disjoint-subspace LoRA updates: Delta_1 acts only on coords 0..1, Delta_2 on coords 2..3
        m1 = torch.tensor([[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 0.0, 0.0]], dtype=torch.float64)
        m2 = torch.tensor([[0.0, 0.0, 5.0, 6.0], [0.0, 0.0, 7.0, 8.0]], dtype=torch.float64)
        x1 = torch.tensor([[1.0, -1.0, 0.0, 0.0]], dtype=torch.float64)
        x2 = torch.tensor([[0.0, 0.0, 2.0, 3.0]], dtype=torch.float64)
        res_dis = audit_task_vector_merge([m1, m2], inputs_by_task=[x1, x2])
        assert res_dis.weight_subspaces_orthogonal is True
        assert res_dis.functional_zero_interference is True
        assert res_dis.disjoint_subspace_zero_interference is True
        assert res_dis.cross_term_sum == pytest.approx(0.0, abs=1e-12)
        assert res_dis.functional_cross_interference is not None
        assert res_dis.functional_cross_interference[0][1] == 0.0
        assert res_dis.functional_cross_interference[1][0] == 0.0
        json.dumps(res_dis.to_json(), allow_nan=False)

        # H4: Strictly scale-invariant weight_subspaces_orthogonal and func_zero!
        tiny_p1 = torch.tensor([[1e-6, 0.0], [0.0, 0.0]], dtype=torch.float64)
        tiny_p2 = torch.tensor([[1e-6, 0.0], [0.0, 0.0]], dtype=torch.float64)
        tiny_x1 = torch.tensor([[1e-6, 0.0]], dtype=torch.float64)
        tiny_x2 = torch.tensor([[1e-6, 0.0]], dtype=torch.float64)
        res_tiny = audit_task_vector_merge([tiny_p1, tiny_p2], inputs_by_task=[tiny_x1, tiny_x2])
        assert res_tiny.max_abs_pairwise_cosine == pytest.approx(1.0)
        assert res_tiny.weight_subspaces_orthogonal is False
        assert res_tiny.functional_zero_interference is False
        assert res_tiny.disjoint_subspace_zero_interference is False
        json.dumps(res_tiny.to_json(), allow_nan=False)

        # H4: max_self == 0 with non-zero tiny cross interference -> func_zero is False!
        m_a = torch.tensor([[0.0, 1e-6], [0.0, 0.0]], dtype=torch.float64)
        m_b = torch.tensor([[1e-6, 0.0], [0.0, 0.0]], dtype=torch.float64)
        x_a = torch.tensor([[1e-6, 0.0]], dtype=torch.float64)  # m_a @ x_a^T = 0, m_b @ x_a^T != 0
        x_b = torch.tensor([[0.0, 1e-6]], dtype=torch.float64)  # m_b @ x_b^T = 0, m_a @ x_b^T != 0
        res_zero_self = audit_task_vector_merge([m_a, m_b], inputs_by_task=[x_a, x_b])
        assert res_zero_self.functional_zero_interference is False

        # L5: Reject '|' in user task names to prevent pairwise key collisions.
        with pytest.raises(DonorError) as ei_pipe:
            audit_task_vector_merge({"a|b": d1, "c": d2})
        assert ei_pipe.value.code == "donor.merge_invalid"

        # H5: Overflowing task-vector norm-squared raises donor.merge_overflow (never emits inf).
        with pytest.raises(DonorError) as ei_ovf:
            audit_task_vector_merge(
                [
                    torch.tensor([1e200], dtype=torch.float64),
                    torch.tensor([1e200], dtype=torch.float64),
                ]
            )
        assert ei_ovf.value.code == "donor.merge_overflow"

        # M4: Reject bool and complex inputs_by_task tensors/ndarrays.
        for bad_x in (
            torch.tensor([[True, False, True, False]]),
            torch.tensor([[1.0 + 1j, 0.0, 0.0, 0.0]], dtype=torch.complex64),
            np.array([[True, False, True, False]], dtype=np.bool_),
            np.array([[1.0 + 1j, 0.0, 0.0, 0.0]], dtype=np.complex64),
        ):
            with pytest.raises(DonorError) as ei_bx:
                audit_task_vector_merge([m1, m2], inputs_by_task=[bad_x, x2])
            assert ei_bx.value.code == "donor.merge_invalid"

    def test_merge_parent_weights_negative_coefficient_variance_inflation_warning(self) -> None:
        sd0 = {"w": torch.tensor([[1.0, 2.0]], dtype=torch.float32)}
        sd1 = {"w": torch.tensor([[3.0, 4.0]], dtype=torch.float32)}

        # Convex merge: no warning, sum(c_i^2) = 0.5 < 1, and M3 omits extrapolation keys in JSON!
        res_pos = merge_parent_weights([sd0, sd1], [0.5, 0.5], parent_digests=(_HEX_A, _HEX_B))
        assert res_pos.has_negative_coefficients is False
        assert res_pos.extrapolation_variance_factor == pytest.approx(0.5)
        assert res_pos.variance_inflation_warning is None
        pos_json = res_pos.to_json()
        assert "extrapolation_variance_factor" not in pos_json
        assert "has_negative_coefficients" not in pos_json
        assert "two_parent_extrapolation_reference" not in pos_json
        assert "variance_inflation_warning" not in pos_json
        json.dumps(pos_json, allow_nan=False)

        # Extrapolation (1 + alpha, -alpha) with alpha = 0.5: sum(c_i^2) = 1.5^2 + 0.5^2 = 2.5
        # == 1 + 2*0.5 + 2*0.25 = 2.5!
        with pytest.warns(UserWarning, match="negative merge coefficient"):
            res_neg = merge_parent_weights([sd0, sd1], [1.5, -0.5], parent_digests=(_HEX_A, _HEX_B))
        assert res_neg.has_negative_coefficients is True
        assert res_neg.extrapolation_variance_factor == pytest.approx(2.5)
        assert res_neg.two_parent_extrapolation_reference == pytest.approx(2.5)
        assert res_neg.variance_inflation_warning is not None
        neg_json = res_neg.to_json()
        assert neg_json["has_negative_coefficients"] is True
        assert canonical_loads(canonical_dumps(neg_json)) == neg_json
        json.dumps(neg_json, allow_nan=False)

    def test_reweight_subset_mass_exact_preservation_and_gating(self) -> None:
        base = [0.40, 0.25, 0.15, 0.20]
        # Subset {1, 2} has base mass 0.40 >= threshold 0.20 -> specialist re-splits ONLY 0.40!
        spec = [0.10, 0.90]
        res = reweight_subset_mass(base, spec, subset_indices=[1, 2], gate_threshold=0.20)
        assert isinstance(res, GatedSpecialistResult)
        assert res.gate_active is True
        assert res.base_subset_mass == pytest.approx(0.40)
        assert res.composed_subset_mass == pytest.approx(0.40)
        assert res.max_outside_delta == 0.0
        assert res.composed_probs[0] == base[0]
        assert res.composed_probs[3] == base[3]
        assert res.composed_probs[1] == pytest.approx(0.04)
        assert res.composed_probs[2] == pytest.approx(0.36)
        assert res.total_mass == pytest.approx(1.0)
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

        # Below threshold: gate inactive, base untouched!
        res_off = reweight_subset_mass(base, spec, subset_indices=[1, 2], gate_threshold=0.50)
        assert res_off.gate_active is False
        assert res_off.composed_probs == tuple(base)
        json.dumps(res_off.to_json(), allow_nan=False)

        # M4: Reject bool and complex tensors/ndarrays in reweight_subset_mass.
        for bad_probs in (
            torch.tensor([True, False, False, False]),
            torch.tensor([0.5 + 0j, 0.5 + 0j, 0.0, 0.0], dtype=torch.complex64),
            np.array([True, False, False, False], dtype=np.bool_),
            np.array([0.5 + 0j, 0.5 + 0j, 0.0, 0.0], dtype=np.complex64),
        ):
            with pytest.raises(DonorError) as ei_bp:
                reweight_subset_mass(bad_probs, spec, subset_indices=[1, 2])
            assert ei_bp.value.code == "donor.merge_invalid"

    def test_optimal_correlated_fusion_exact_formula_and_optimality(self) -> None:
        res = optimal_correlated_fusion(var_a=4.0, var_b=1.0, corr_rho=0.25)
        assert isinstance(res, CorrelatedFusionResult)
        # s0 = 2, sr = 1, cov = 0.5 -> w* = (4 - 0.5) / (4 + 1 - 1) = 3.5 / 4 = 0.875
        assert res.weight_b == pytest.approx(0.875)
        assert res.weight_a == pytest.approx(0.125)
        assert res.min_variance == pytest.approx((4.0 * 1.0 * (1.0 - 0.0625)) / 4.0)
        assert res.is_convex is True
        assert res.degenerate is False
        # Verify numerically no nearby w beats w*!
        for w in np.linspace(-0.5, 1.5, 41):
            v_w = (1 - w) ** 2 * 4.0 + w**2 * 1.0 + 2 * w * (1 - w) * 0.5
            assert res.min_variance <= v_w + 1e-12
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

        # High positive correlation triggers non-convex extrapolation (w* > 1)
        res_ext = optimal_correlated_fusion(var_a=4.0, var_b=1.0, corr_rho=0.8)
        assert res_ext.is_convex is False
        assert res_ext.min_variance < res_ext.convex_min_variance

        # Degenerate identical perfectly correlated estimators
        res_deg = optimal_correlated_fusion(var_a=2.0, var_b=2.0, corr_rho=1.0)
        assert res_deg.degenerate is True
        assert res_deg.min_variance == pytest.approx(2.0)
        json.dumps(res_deg.to_json(), allow_nan=False)

        # H5: Overflow-safe rescaled correlated fusion at 1e200 and 1e308!
        res_200 = optimal_correlated_fusion(1e200, 1e200, 0.5)
        assert res_200.weight_a == pytest.approx(0.5)
        assert res_200.weight_b == pytest.approx(0.5)
        assert res_200.min_variance == pytest.approx(7.5e199)
        json.dumps(res_200.to_json(), allow_nan=False)

        res_308 = optimal_correlated_fusion(1e308, 1e308, -1.0)
        assert res_308.weight_a == pytest.approx(0.5)
        assert res_308.weight_b == pytest.approx(0.5)
        assert res_308.min_variance == 0.0
        assert res_308.degenerate is False
        json.dumps(res_308.to_json(), allow_nan=False)

        res_zero = optimal_correlated_fusion(0.0, 0.0, 0.0)
        assert res_zero.degenerate is True
        assert res_zero.min_variance == 0.0
        json.dumps(res_zero.to_json(), allow_nan=False)

    def test_bezier_simplex_manifold_exact_fit_sampling_and_ensemble(self) -> None:
        w0 = {"w": torch.tensor([0.0, 0.0], dtype=torch.float64)}
        w1 = {"w": torch.tensor([2.0, 0.0], dtype=torch.float64)}
        w2 = {"w": torch.tensor([0.0, 2.0], dtype=torch.float64)}
        # Curved edge midpoints bending toward target [1.0, 1.0]
        m01 = {"w": torch.tensor([1.0, 0.5], dtype=torch.float64)}
        m02 = {"w": torch.tensor([0.5, 1.0], dtype=torch.float64)}
        m12 = {"w": torch.tensor([1.2, 1.2], dtype=torch.float64)}

        mf = fit_bezier_simplex(
            [w0, w1, w2],
            edge_midpoints={(0, 1): m01, (0, 2): m02, (1, 2): m12},
            vertex_names=("m0", "m1", "m2"),
        )
        assert isinstance(mf, BezierSimplexManifold)
        assert mf.fit_residual_fro == 0.0
        # Exact vertex and midpoint interpolation!
        assert torch.allclose(mf.evaluate([1.0, 0.0, 0.0])["w"], w0["w"])
        assert torch.allclose(mf.evaluate([0.0, 1.0, 0.0])["w"], w1["w"])
        assert torch.allclose(mf.evaluate([0.5, 0.5, 0.0])["w"], m01["w"])
        assert torch.allclose(mf.evaluate([0.0, 0.5, 0.5])["w"], m12["w"])
        assert len(mf.digest()) == 64

        # Least-squares fit recovers the exact same manifold from interior/edge samples!
        alphas = sample_manifold_weights(3, 10, seed=11, include_center=True)
        assert all(abs(sum(a) - 1.0) < 1e-12 for a in alphas)
        obs = [(a, mf.evaluate(a)) for a in alphas]
        mf_ls = fit_bezier_simplex([w0, w1, w2], samples=obs)
        assert mf_ls.fit_residual_fro < 1e-11
        assert torch.allclose(
            mf_ls.evaluate([0.2, 0.3, 0.5])["w"], mf.evaluate([0.2, 0.3, 0.5])["w"], atol=1e-10
        )

        # Ensemble evaluation finds interior point beating all vertices and checks flatness!
        target = torch.tensor([1.0, 1.0], dtype=torch.float64)

        def eval_fn(sd: Any) -> float:
            return -float(torch.sum((sd["w"] - target) ** 2).item())

        ens = evaluate_manifold_ensemble(
            mf, eval_fn, n_samples=24, seed=5, perturbation_radius=0.05, n_perturbations=6
        )
        assert isinstance(ens, ManifoldEnsembleResult)
        assert ens.best_score > ens.best_vertex_score
        assert ens.manifold_gain_over_best_vertex > 0.0
        assert ens.local_gradient_norm >= 0.0
        assert ens.perturbation_max_drop >= ens.perturbation_mean_drop >= 0.0
        assert canonical_loads(canonical_dumps(ens.to_json())) == ens.to_json()
        json.dumps(ens.to_json(), allow_nan=False)
        json.dumps(mf.to_json(), allow_nan=False)

        # H5: Overflow-safe Bezier norms at 1e200 (finite norms, zero intermediate overflow!)
        big0 = {"w": torch.tensor([1e200, 0.0], dtype=torch.float64)}
        big1 = {"w": torch.tensor([0.0, 1e200], dtype=torch.float64)}
        big_mid = {"w": torch.tensor([1e200, 1e200], dtype=torch.float64)}
        mf_big = fit_bezier_simplex([big0, big1], edge_midpoints={(0, 1): big_mid})
        j_big = mf_big.to_json()
        json.dumps(j_big, allow_nan=False)
        assert math.isfinite(j_big["edge_bend_fro_norms"]["0,1"])
        assert math.isfinite(mf_big.gradient_norm_at([0.5, 0.5]))

        # H5: Truly overflowing edge bend raises donor.merge_overflow cleanly.
        ovf0 = {"w": torch.tensor([-1e308], dtype=torch.float64)}
        ovf1 = {"w": torch.tensor([-1e308], dtype=torch.float64)}
        ovf_mid = {"w": torch.tensor([1e308], dtype=torch.float64)}
        with pytest.raises(DonorError) as ei_bo:
            fit_bezier_simplex([ovf0, ovf1], edge_midpoints={(0, 1): ovf_mid})
        assert ei_bo.value.code == "donor.merge_overflow"

        # H5: evaluate_manifold_ensemble rejects score-difference overflow cleanly.
        with pytest.raises(DonorError) as ei_eo:
            evaluate_manifold_ensemble(
                mf,
                lambda sd: (
                    1e308
                    if float(sd["w"][0].item()) > 0.5 and float(sd["w"][1].item()) > 0.2
                    else -1e308
                ),
                alphas=[[0.5, 0.5, 0.0]],
                n_perturbations=0,
            )
        assert ei_eo.value.code == "donor.merge_overflow"

        # M4: LinAlgError inside fit_bezier_simplex is wrapped as DonorError.
        with pytest.MonkeyPatch.context() as mp:

            def _boom(*args: Any, **kwargs: Any) -> Any:
                raise torch.linalg.LinAlgError("singular")

            mp.setattr(torch.linalg, "pinv", _boom)
            with pytest.raises(DonorError) as ei_la:
                fit_bezier_simplex([w0, w1, w2], samples=obs)
            assert ei_la.value.code == "donor.merge_invalid"

        # H6: Extreme concentration values complete in < 5ms with finite simplex points!
        t0 = time.perf_counter()
        pts_huge = sample_manifold_weights(3, 5, concentration=1e308, seed=0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0  # typically < 0.2ms; never hangs
        assert len(pts_huge) == 5
        for pt in pts_huge:
            assert all(math.isfinite(x) and x >= 0.0 for x in pt)
            assert math.fsum(pt) == pytest.approx(1.0, abs=1e-12)
            assert pt == pytest.approx((1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0))

        for conc in (1e15, 1e-4, 1e-300):
            pts = sample_manifold_weights(3, 8, concentration=conc, seed=7)
            assert len(pts) == 8
            for pt in pts:
                assert all(math.isfinite(x) and x >= 0.0 for x in pt)
                assert math.fsum(pt) == pytest.approx(1.0, abs=1e-9)

    def test_audit_teacher_signal_kl_excess_and_coverage_generalization_floors(self) -> None:
        # Exact KL: p = [0.5, 0.5], q_T = [0.25, 0.75] -> 0.5*ln(2) + 0.5*ln(2/3)
        p = [0.5, 0.5]
        qt = [0.25, 0.75]
        expected_kl = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
        res = audit_teacher_signal(
            0.85,
            0.85,
            true_probs=p,
            teacher_probs=qt,
            p_seen=0.7,
            ood_risk=0.4,
        )
        assert res.passed is True
        assert res.teacher_kl_excess_floor == pytest.approx(expected_kl, rel=1e-12)
        assert res.coverage_generalization_floor == pytest.approx(0.3 * 0.4, rel=1e-12)
        assert res.p_seen == pytest.approx(0.7)
        assert res.ood_risk == pytest.approx(0.4)
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()
        json.dumps(res.to_json(), allow_nan=False)

        # H5: Extreme subnormal teacher_probs=[1e-320, 1.0] avoids pi / qti overflow!
        res_ext = audit_teacher_signal(
            0.85,
            0.85,
            true_probs=[0.5, 0.5],
            teacher_probs=[1e-320, 1.0],
        )
        assert res_ext.teacher_kl_excess_floor is not None
        assert math.isfinite(res_ext.teacher_kl_excess_floor)
        expected_ext = 0.5 * (math.log(0.5) - math.log(1e-320)) + 0.5 * math.log(0.5)
        assert res_ext.teacher_kl_excess_floor == pytest.approx(expected_ext, rel=1e-12)
        json.dumps(res_ext.to_json(), allow_nan=False)

        # M3: v1 call without optional floors omits new keys from to_json().
        res_v1 = audit_teacher_signal(0.85, 0.85)
        j_v1 = res_v1.to_json()
        assert "teacher_kl_excess_floor" not in j_v1
        assert "coverage_generalization_floor" not in j_v1
        assert "p_seen" not in j_v1
        assert "ood_risk" not in j_v1
        json.dumps(j_v1, allow_nan=False)

        # M4: Reject bool and complex probability tensors/ndarrays.
        for bad_p in (
            torch.tensor([True, False]),
            torch.tensor([0.5 + 0j, 0.5 + 0j], dtype=torch.complex64),
            np.array([True, False], dtype=np.bool_),
            np.array([0.5 + 0j, 0.5 + 0j], dtype=np.complex64),
        ):
            with pytest.raises(DonorError) as ei_tp:
                audit_teacher_signal(0.85, 0.85, true_probs=bad_p, teacher_probs=[0.5, 0.5])
            assert ei_tp.value.code == "donor.teacher_audit_invalid"

        # Zero support where true_probs > 0 is refused cleanly.
        with pytest.raises(DonorError) as ei:
            audit_teacher_signal(0.85, 0.85, true_probs=[0.5, 0.5], teacher_probs=[1.0, 0.0])
        assert ei.value.code == "donor.teacher_support"


# ------------------------------------------------------------------ Item 6: MoE Capacity


class TestMoERoutingCapacityBarriers:
    def test_moe_routing_capacity_audit_exact_identities(self) -> None:
        # Uniform over E=4 experts -> L_aux = 1.0, N_eff = 4.0, speedup = 4/1 = 4.0
        rep_unif = moe_routing_capacity_audit(
            [0.25, 0.25, 0.25, 0.25], capacity_factor=1.0, top_k=1
        )
        assert isinstance(rep_unif, MoERoutingCapacityReport)
        assert rep_unif.switch_aux_loss == pytest.approx(1.0)
        assert rep_unif.load_variance == pytest.approx(0.0)
        assert rep_unif.renyi2_effective_experts == pytest.approx(4.0)
        assert rep_unif.total_token_drop_rate == 0.0
        assert rep_unif.active_flops_speedup == pytest.approx(4.0)
        assert canonical_loads(canonical_dumps(rep_unif.to_json())) == rep_unif.to_json()

        # Imbalanced distribution with C=0.8, top_k=2, and per-token router_probs!
        fracs = [0.60, 0.20, 0.15, 0.05]
        r_probs = [
            [0.50, 0.30, 0.15, 0.05],  # tail outside top-2 = 0.20 -> L1 = 0.40
            [0.70, 0.10, 0.10, 0.10],  # tail outside top-2 = 0.20 -> L1 = 0.40
        ]
        rep = moe_routing_capacity_audit(fracs, capacity_factor=0.8, top_k=2, router_probs=r_probs)
        # Switch identity: 1 + E * sum((f_i - 1/E)^2) == E * sum(f_i^2)
        assert rep.switch_aux_loss == pytest.approx(4.0 * sum(f * f for f in fracs), rel=1e-12)
        # Capacity drop bounds: C/E = 0.20 -> drops [0.40, 0, 0, 0], total 0.40 >= 1 - 0.8 = 0.20
        assert rep.max_single_expert_drop_bound == pytest.approx(0.40)
        assert rep.global_capacity_drop_floor == pytest.approx(0.20)
        assert rep.total_token_drop_rate == pytest.approx(0.40)
        assert rep.total_token_drop_rate >= rep.max_single_expert_drop_bound
        assert rep.total_token_drop_rate >= rep.global_capacity_drop_floor
        # Renyi-2 effective experts <= tight collapse bound <= 1 / p_max^2
        assert rep.renyi2_effective_experts <= rep.tight_collapse_upper_bound + 1e-12
        assert rep.tight_collapse_upper_bound <= rep.collapse_effective_experts_upper_bound + 1e-12
        assert rep.active_flops_speedup == pytest.approx(2.0)
        # Exact top-k tail L1 shift 2*tau verified against direct renormalized top-k vector!
        assert rep.tail_mass_tau == pytest.approx(0.20)
        assert rep.topk_l1_shift == pytest.approx(0.40)
        assert rep.topk_tv_shift == pytest.approx(0.20)
        q = np.array(r_probs[0])
        q_tilde = np.array([0.50 / 0.80, 0.30 / 0.80, 0.0, 0.0])
        assert float(np.sum(np.abs(q_tilde - q))) == pytest.approx(rep.topk_l1_shift)

    def test_stream_moe_block_attaches_capacity_report(self, tmp_path: Path) -> None:
        torch.manual_seed(0)
        router = torch.tensor(
            [
                [10.0, 0.0, 0.0, 0.0],
                [0.0, 10.0, 0.0, 0.0],
                [0.0, 0.0, 10.0, 0.0],
                [0.0, 0.0, 0.0, 10.0],
            ],
            dtype=torch.float32,
        )
        tensors: dict[str, torch.Tensor] = {"router": router}
        expert_map: dict[int, tuple[str, ...]] = {}
        for e in range(4):
            tensors[f"e{e}.w"] = torch.eye(4, dtype=torch.float32) * (e + 1)
            expert_map[e] = (f"e{e}.w",)
        p = _save_st(tmp_path / "moe.safetensors", tensors)

        spec = MoEBlockSpec(
            block_index=0,
            router_name="router",
            expert_tensor_map=expert_map,
            top_k=1,
            expert_forward_fn=lambda x, ws: x @ next(iter(ws.values())).T,
        )
        # Route 3 tokens to expert 0, 1 token to expert 1 (experts 2 and 3 untouched!)
        x = torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        with open_donor(p, budget_bytes=1024 * 1024) as d:
            # L1: Invalid capacity_factor rejected at entry BEFORE any Phase 1 donor.view() I/O!
            view_calls = 0
            orig_view = d.view

            def _spy_view(*args: Any, **kwargs: Any) -> torch.Tensor:
                nonlocal view_calls
                view_calls += 1
                return orig_view(*args, **kwargs)

            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(d, "view", _spy_view)
                for bad_cf in (0.0, -0.5, float("nan"), float("inf"), True, 10**400):
                    with pytest.raises(DonorError) as ei_cf:
                        stream_moe_block(
                            d,
                            spec,
                            x,
                            budget=StreamBudget(
                                ram_budget_bytes=1024 * 1024,
                                vram_budget_bytes=1024 * 1024,
                            ),
                            capacity_factor=bad_cf,  # type: ignore[arg-type]
                        )
                    assert ei_cf.value.code == "donor.invalid"
                assert view_calls == 0

            # M3: Without capacity_factor, v1 JSON schema omits capacity_report cleanly.
            res_v1 = stream_moe_block(
                d,
                spec,
                x,
                budget=StreamBudget(
                    ram_budget_bytes=1024 * 1024,
                    vram_budget_bytes=1024 * 1024,
                ),
            )
            assert res_v1.capacity_report is None
            assert "capacity_report" not in res_v1.to_json()
            json.dumps(res_v1.to_json(), allow_nan=False)

            res = stream_moe_block(
                d,
                spec,
                x,
                budget=StreamBudget(
                    ram_budget_bytes=1024 * 1024,
                    vram_budget_bytes=1024 * 1024,
                ),
                capacity_factor=1.0,
            )
            assert res.active_experts_touched == (0, 1)
            assert res.capacity_report is not None
            assert res.capacity_report.n_experts == 4
            assert res.capacity_report.top_k == 1
            assert res.capacity_report.expert_fractions == pytest.approx((0.75, 0.25, 0.0, 0.0))
            assert res.capacity_report.max_single_expert_drop_bound == pytest.approx(0.50)
            assert res.capacity_report.tail_mass_tau is not None
            assert res.capacity_report.topk_l1_shift == pytest.approx(
                2.0 * res.capacity_report.tail_mass_tau
            )
            assert "capacity_report" in res.to_json()
            assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()
            json.dumps(res.to_json(), allow_nan=False)
