"""Tests for Task 9: CompressionPlan, PartitionCertificate (Amendment D), and CompiledArtifact."""

from __future__ import annotations

import gc
import hashlib
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

import arah
from arah._canonical import canonical_dumps, canonical_loads
from arah.compress import (
    CERT_FORMAT,
    FORMAT,
    MANIFEST_FILE,
    WEIGHTS_FILE,
    AliasOf,
    Cast,
    CompressionPlan,
    Drop,
    Int4Group,
    Int8Channel,
    Int8Group,
    Keep,
    LowRank,
    PartitionCertificate,
    certify,
    commit_compiled,
    read_compiled,
    unpack,
    write_compiled,
)
from arah.donor import DonorResolver, imported_lazy
from arah.donor import open as open_donor
from arah.errors import (
    CanonicalFormError,
    CertificateError,
    CheckpointError,
    CompressionError,
)
from arah.recipe import full, imported, literal
from arah.store.fsck import fsck
from arah.store.repo import Store
from arah.tensor_id import TensorSpec

# --------------------------------------------------------------------------------------
# Helpers & fixtures


class _AuthoredAdapter(arah.Module):
    def __init__(self, *, with_import: bool = False) -> None:
        super().__init__()
        self.scale = arah.weight(
            full(0.25, shape=(4, 4)),
            why="adapter scaling matrix",
            author="tester",
            dtype=torch.float32,
        )
        self.bias = arah.weight(
            literal([-1.0, -0.5, 0.5, 1.0]),
            why="adapter linear bias",
            author="tester",
            dtype=torch.float32,
        )
        if with_import:
            raw = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
            self.gate = arah.buffer(
                imported(raw, source="unit-test-gate"),
                why="imported gate buffer",
                author="tester",
            )


class _LazyEmbeddedModule(arah.Module):
    def __init__(self, donor: Any, tensor_name: str) -> None:
        super().__init__()
        self.copied_row = arah.weight(
            imported_lazy(donor, tensor_name, (slice(0, 2), slice(None))),
            why="lazy donor slice embedded in authored module",
            author="tester",
        )


def _save_torch_donor(path: Path, payload: dict[str, Any]) -> Path:
    torch.save(payload, path)
    return path


def _save_st_donor(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    save_file(tensors, str(path))
    return path


def _make_synthetic_torch_donor(tmp_path: Path) -> Path:
    """Create a Lightning-style torch zip donor with tied weights, equal copies, various
    shapes/dtypes, and an excluded EMA subtree."""
    gen = torch.Generator().manual_seed(42)
    shared_w = torch.randn((32, 32), generator=gen, dtype=torch.float32)
    dup_content = torch.randn((16, 16), generator=gen, dtype=torch.float32)

    state_dict: dict[str, torch.Tensor] = {
        "embed.weight": shared_w,
        "lm_head.weight": shared_w,  # shared storage alias
        "alpha.proj": dup_content,
        "omega.mirror": dup_content.clone(),  # independent equal-content alias
        "block0.fc1.weight": torch.randn((64, 128), generator=gen, dtype=torch.float32),
        "block0.fc2.weight": torch.randn((32, 64), generator=gen, dtype=torch.float32),
        "block1.fc1.weight": torch.randn((32, 64), generator=gen, dtype=torch.float32),
        "block1.fc2.weight": torch.randn((16, 16), generator=gen, dtype=torch.float32),
        "block1.norm.weight": torch.randn((16,), generator=gen, dtype=torch.float32),
        "block1.bias": torch.randn((16,), generator=gen, dtype=torch.float32),
        "pos_ids": torch.arange(16, dtype=torch.int64),
    }
    ema: dict[str, torch.Tensor] = {
        "block0.fc1.weight": torch.randn((64, 128), generator=gen, dtype=torch.float32),
        "block1.bias": torch.randn((16,), generator=gen, dtype=torch.float32),
    }
    return _save_torch_donor(tmp_path / "synthetic.pt", {"state_dict": state_dict, "ema": ema})


# --------------------------------------------------------------------------------------
# 1. Partition identity (aliases, int8, int8group, int4group, low_rank, bf16, fp16, EMA)


def test_partition_identity_on_synthetic_donor(tmp_path: Path) -> None:
    donor_path = _make_synthetic_torch_donor(tmp_path)
    with open_donor(donor_path, budget_bytes=32 * 1024 * 1024) as donor:
        plan = CompressionPlan(
            donor,
            root="state_dict",
            exclude={"ema": "EMA shadow weights are training-only and unused at inference"},
        )
        plan.dedup_exact()
        plan.assign(
            "state_dict.block0.fc1.weight",
            Int8Channel(),
            why="quantize wide MLP layer per output channel",
        )
        plan.assign(
            "state_dict.block0.fc2.weight",
            Int8Group(group=32),
            why="quantize high-variance layer with group-32 INT8",
        )
        plan.assign(
            "state_dict.block1.fc1.weight",
            Int4Group(group=32, sym=False),
            why="quantize block1 fc1 with asymmetric INT4",
        )
        plan.assign(
            "state_dict.block1.fc2.weight",
            LowRank(rank=4),
            why="low-rank SVD factorize small square layer",
        )
        plan.assign(
            "state_dict.embed.weight",
            Cast("bfloat16"),
            why="keep embeddings in bf16",
        )
        plan.assign(
            "state_dict.alpha.proj",
            Cast("float16"),
            why="store alpha.proj in fp16",
        )
        plan.assign(
            "state_dict.block1.norm.weight",
            Keep(),
            why="keep norm scale verbatim",
        )
        plan.assign(
            "state_dict.block1.bias",
            Drop(reason="unreached"),
            why="drop unreached bias",
        )
        plan.assign(
            "state_dict.pos_ids",
            Keep(),
            why="keep integer position indices verbatim",
        )

        cert, packed = certify(plan)

        # Exact integer partition identity.
        assert cert.partition_exact is True
        assert cert.unaccounted == ()
        assert cert.sources == (donor.digest,)
        assert dict(cert.excluded_roots) == {
            "ema": "EMA shadow weights are training-only and unused at inference"
        }
        assert sum(p for _, p in cert.classes.values()) == cert.accounted_params
        assert cert.accounted_params == cert.donor_total_params

        # Verify all expected classes are present.
        assert set(cert.classes) == {
            "alias",
            "cast_bfloat16",
            "cast_float16",
            "drop",
            "excluded",
            "int4_group",
            "int8_channel",
            "int8_group",
            "keep",
            "low_rank",
        }
        # Alias class counts both deduplicated tensors with 0 packed bytes.
        assert cert.classes["alias"] == (2, 32 * 32 + 16 * 16)
        assert (
            cert.per_tensor["state_dict.lm_head.weight"].aliases_target == "state_dict.embed.weight"
        )
        assert cert.per_tensor["state_dict.lm_head.weight"].packed_bytes == 0
        assert cert.per_tensor["state_dict.omega.mirror"].aliases_target == "state_dict.alpha.proj"
        assert cert.per_tensor["state_dict.omega.mirror"].packed_bytes == 0
        assert len(packed["state_dict.lm_head.weight"]) == 0
        assert len(packed["state_dict.block1.bias"]) == 0

        # Excluded EMA params match exact EMA size.
        assert cert.classes["excluded"] == (2, 64 * 128 + 16)

        # Amendment D defaults.
        assert cert.theorem_links == ()
        assert cert.runtime_effective is False

        # Resident memory fully released.
        gc.collect()
        assert donor.resident_bytes() == 0


# --------------------------------------------------------------------------------------
# 2. Unaccounted non-empty raises (first 32 + total)


def test_unaccounted_nonempty_raises(tmp_path: Path) -> None:
    # Build a donor with 40 tensors and leave all 40 unassigned.
    tensors = {f"layer.{i:03d}.weight": torch.ones((4, 4), dtype=torch.float32) for i in range(40)}
    st_path = _save_st_donor(tmp_path / "many.safetensors", tensors)
    with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        with pytest.raises(CertificateError) as exc_info:
            certify(plan)
        err = exc_info.value
        assert err.code == "compress.certificate"
        msg = str(err)
        assert "40 unaccounted" in msg
        assert "first 32:" in msg
        assert "(+8 more)" in msg
        assert "layer.000.weight" in msg
        assert "layer.031.weight" in msg
        assert "layer.032.weight" not in msg

    # Also test donor.unaccounted (e.g. unviewed archive storage / opaque torch object) > 32 items.
    small_path = _save_st_donor(tmp_path / "small.safetensors", {"w": torch.ones((2, 2))})
    with open_donor(small_path, budget_bytes=4 * 1024 * 1024) as donor:
        # Simulate 35 opaque/unaccounted archive entries on the donor handle.
        donor._unaccounted = tuple(f"storage:orphan_{i:02d}" for i in range(35))
        plan = CompressionPlan(donor)
        plan.assign("w", Keep(), why="keep w")
        with pytest.raises(CertificateError) as exc_info2:
            certify(plan)
        msg2 = str(exc_info2.value)
        assert exc_info2.value.code == "compress.certificate"
        assert "35 unaccounted" in msg2
        assert "first 32:" in msg2
        assert "(+3 more)" in msg2
        assert "storage:orphan_00" in msg2
        assert "storage:orphan_31" in msg2
        assert "storage:orphan_32" not in msg2


# --------------------------------------------------------------------------------------
# 3. Alias found with unrelated names (content hash / shared storage, never name pattern)


def test_alias_found_with_unrelated_names(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(7)
    w_shared = torch.randn((8, 8), generator=gen, dtype=torch.float32)
    w_copy = torch.randn((8, 8), generator=gen, dtype=torch.float32)
    w_diff = torch.randn((8, 8), generator=gen, dtype=torch.float32)

    pt_path = _save_torch_donor(
        tmp_path / "unrelated.pt",
        {
            "aardvark_matrix": w_shared,
            "zephyr_table": w_shared,  # shared storage, unrelated name
            "cactus_kernel": w_copy,
            "quartz_filter": w_copy.clone(),  # equal content, unrelated name
            "embed.weight": w_diff,
            "lm_head.weight": w_diff + 1.0,  # classic tie names, DIFFERENT content!
        },
    )
    with open_donor(pt_path, budget_bytes=8 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        plan.dedup_exact()
        plan.assign(
            lambda _n, _i: True,
            Keep(),
            why="keep non-alias tensors",
            rule_text="all remaining",
        )
        cert, _ = certify(plan)
        assert cert.per_tensor["zephyr_table"].format == AliasOf("aardvark_matrix")
        assert cert.per_tensor["quartz_filter"].format == AliasOf("cactus_kernel")
        # Classic tie names with different content must NOT be aliased.
        assert cert.per_tensor["embed.weight"].format == Keep()
        assert cert.per_tensor["lm_head.weight"].format == Keep()
        assert cert.classes["alias"] == (2, 128)


# --------------------------------------------------------------------------------------
# 4. Baseline replica rule counts


def test_replica_rule_counts(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(11)
    big_shared = torch.randn((128, 128), generator=gen, dtype=torch.float32)  # 16384 elems
    tensors = {
        "model.big_a": big_shared,
        "model.big_b": big_shared.clone(),  # alias of big_a (equal content)
        "model.big_c": torch.randn((256, 128), generator=gen, dtype=torch.float32),  # 32768 -> int8
        "model.small_2d": torch.randn((64, 64), generator=gen, dtype=torch.float32),  # 4096 -> fp16
        "model.vec_1d": torch.randn((20000,), generator=gen, dtype=torch.float32),  # 1D -> fp16
        "model.conv_3d": torch.randn(
            (16, 32, 64), generator=gen, dtype=torch.float32
        ),  # 3D -> fp16
        "model.int_buf": torch.arange(32, dtype=torch.int64),  # non-float -> Keep
        "ema.shadow": torch.randn((128, 128), generator=gen, dtype=torch.float32),  # excluded
    }
    st_path = _save_st_donor(tmp_path / "replica.safetensors", tensors)
    with open_donor(st_path, budget_bytes=32 * 1024 * 1024) as donor:
        plan = CompressionPlan.baseline_replica(
            donor,
            root="model",
            exclude={"ema": "EMA weights not used for inference"},
            compute_dtype=torch.float16,
        )
        cert, _ = certify(plan)
        assert cert.partition_exact is True
        assert cert.unaccounted == ()
        # big_b is AliasOf(big_a); big_a (16384) & big_c (32768) -> Int8Channel;
        # small_2d (4096) + vec_1d (20000) + conv_3d (32768) -> Cast("float16");
        # int_buf (32) -> Keep; ema.shadow (16384) -> excluded.
        assert cert.classes["alias"] == (1, 16384)
        assert cert.classes["int8_channel"] == (2, 16384 + 32768)
        assert cert.classes["cast_float16"] == (3, 4096 + 20000 + 32768)
        assert cert.classes["keep"] == (1, 32)
        assert cert.classes["excluded"] == (1, 16384)
        assert cert.per_tensor["model.big_a"].format == Int8Channel(compute_dtype="float16")
        assert cert.per_tensor["model.small_2d"].format == Cast("float16", compute_dtype="float16")
        assert cert.per_tensor["model.int_buf"].format == Keep(compute_dtype=None)
        assert cert.donor_total_params == sum(t.numel() for t in tensors.values())


# --------------------------------------------------------------------------------------
# 5. Strict JSON roundtrip (PartitionCertificate & CompiledArtifact manifest + Amendment D)


def test_manifest_strict_json_roundtrip(tmp_path: Path) -> None:
    st_path = _save_st_donor(
        tmp_path / "rt.safetensors",
        {
            "m.w1": torch.randn((16, 32), dtype=torch.float32),
            "m.b1": torch.randn((16,), dtype=torch.float32),
        },
    )
    with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        plan.assign("m.w1", Int8Channel(), why="int8 channel")
        plan.assign("m.b1", Cast("float16"), why="fp16 bias")
        cert, packed = certify(plan)

        # Roundtrip PartitionCertificate with Amendment D fields populated.
        cert_d = PartitionCertificate(
            sources=cert.sources,
            excluded_roots=cert.excluded_roots,
            classes=cert.classes,
            per_tensor=cert.per_tensor,
            per_module=cert.per_module,
            donor_total_params=cert.donor_total_params,
            accounted_params=cert.accounted_params,
            partition_exact=cert.partition_exact,
            unaccounted=cert.unaccounted,
            theorem_links=("solved:quantization_and_widening", "solved:schur_fro_bound"),
            runtime_effective=True,
        )
        raw_cert_str = canonical_dumps(cert_d.to_json())
        cert_back = PartitionCertificate.from_json(canonical_loads(raw_cert_str))
        assert cert_back == cert_d
        assert cert_back.digest == cert_d.digest
        assert cert_back.theorem_links == (
            "solved:quantization_and_widening",
            "solved:schur_fro_bound",
        )
        assert cert_back.runtime_effective is True
        assert cert_d.to_json()["format"] == CERT_FORMAT

        # Strict rejection on malformed certificate JSON.
        bad_extra = cert_d.to_json()
        bad_extra["extra"] = 1
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_extra)

        bad_bool_int = cert_d.to_json()
        bad_bool_int["donor_total_params"] = True
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_bool_int)

        bad_rt_flag = cert_d.to_json()
        bad_rt_flag["runtime_effective"] = 1
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_rt_flag)

        # Full CompiledArtifact write + manifest strict roundtrip.
        dest = tmp_path / "compiled_rt"
        art = write_compiled(plan, cert, dest, packed=packed)
        assert art.format == FORMAT
        loaded = read_compiled(dest, verify="full")
        assert loaded.manifest_to_json() == art.manifest_to_json()
        assert loaded.manifest_digest == art.manifest_digest
        assert loaded.certificate == cert
        assert loaded.config_digest == plan.config_digest

        # Hostile deeply-nested manifest.json must raise CheckpointError, NEVER RecursionError.
        hostile_dir = tmp_path / "hostile_art"
        hostile_dir.mkdir()
        (hostile_dir / WEIGHTS_FILE).write_bytes((dest / WEIGHTS_FILE).read_bytes())
        (hostile_dir / MANIFEST_FILE).write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
        with pytest.raises(CheckpointError):
            read_compiled(hostile_dir, verify="header")


# --------------------------------------------------------------------------------------
# 6. Embedded module rebuilt and verified


def test_embedded_module_rebuilt_and_verified(tmp_path: Path) -> None:
    st_path = _save_st_donor(
        tmp_path / "donor_emb.safetensors",
        {"trunk.w": torch.randn((8, 8), dtype=torch.float32)},
    )
    with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
        adapter = _AuthoredAdapter(with_import=True)
        lazy_mod = _LazyEmbeddedModule(donor, "trunk.w")

        plan = CompressionPlan(donor)
        plan.assign("trunk.w", Int8Channel(), why="quantize trunk")
        plan.embed(adapter, "adapters.head")
        plan.embed(lazy_mod, "adapters.lazy_slice")

        cert, packed = certify(plan)
        dest = tmp_path / "compiled_emb"
        art = write_compiled(plan, cert, dest, packed=packed)
        assert set(art.embedded_modules) == {"adapters.head", "adapters.lazy_slice"}

        # Reading with DonorResolver verifies and rebuilds both authored + lazy embedded modules.
        loaded = read_compiled(dest, verify="full", donors=DonorResolver([donor]))
        assert loaded.verified == "full"
        assert loaded.embedded_modules["adapters.head"].origin_summary == "contains-imported"

        # Reading without donors fails because adapters.lazy_slice uses imported_lazy.
        with pytest.raises(CheckpointError):
            read_compiled(dest, verify="full")

        # Unauthored or drifted module is refused by plan.embed().
        drifted = _AuthoredAdapter()
        with torch.no_grad():
            drifted.scale.add_(1.0)
        plan2 = CompressionPlan(donor)
        with pytest.raises(CompressionError) as exc_d:
            plan2.embed(drifted, "bad.drifted")
        assert exc_d.value.code == "compress.embed"

        # Post-embed mutation before certify() is also caught.
        mut_mod = _AuthoredAdapter()
        plan3 = CompressionPlan(donor)
        plan3.assign("trunk.w", Keep(), why="keep trunk")
        plan3.embed(mut_mod, "mut.mod")
        with torch.no_grad():
            mut_mod.bias.zero_()
        with pytest.raises(CompressionError):
            certify(plan3)


# --------------------------------------------------------------------------------------
# 7. Artifact tamper detection (1 flipped byte raises CheckpointError)


def test_artifact_tamper_detected(tmp_path: Path) -> None:
    st_path = _save_st_donor(
        tmp_path / "tamper.safetensors",
        {"layer.w": torch.randn((16, 16), dtype=torch.float32)},
    )
    with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
        adapter = _AuthoredAdapter(with_import=False)
        plan = CompressionPlan(donor)
        plan.assign("layer.w", Int8Channel(), why="quantize")
        plan.embed(adapter, "adapter")
        cert, packed = certify(plan)
        dest = tmp_path / "compiled_tamper"
        write_compiled(plan, cert, dest, packed=packed)

        # Flip 1 byte in weights.safetensors payload (last byte).
        weights_p = dest / WEIGHTS_FILE
        raw = bytearray(weights_p.read_bytes())
        raw[-1] ^= 0x01
        weights_p.write_bytes(bytes(raw))
        with pytest.raises(CheckpointError):
            read_compiled(dest, verify="full")

        # Also update weights_sha256 in manifest.json so only per-blob digest catches tamper!
        new_sha = hashlib.sha256(bytes(raw)).hexdigest()
        manifest_p = dest / MANIFEST_FILE
        m = canonical_loads(manifest_p.read_text(encoding="utf-8"))
        m["weights_sha256"] = new_sha
        manifest_p.write_text(canonical_dumps(m), encoding="utf-8")
        with pytest.raises(CheckpointError):
            read_compiled(dest, verify="full")


# --------------------------------------------------------------------------------------
# 8. Commit records extension + fsck().ok == True


def test_commit_records_extension(tmp_path: Path) -> None:
    st_path = _save_st_donor(
        tmp_path / "commit_donor.safetensors",
        {
            "fc1.weight": torch.randn((32, 32), dtype=torch.float32),
            "fc1.bias": torch.randn((32,), dtype=torch.float32),
        },
    )
    store_dir = tmp_path / "proj"
    store_dir.mkdir()
    with (
        Store.init(store_dir) as store,
        open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor,
    ):
        adapter = _AuthoredAdapter()
        plan = CompressionPlan(donor)
        plan.assign("fc1.weight", Int8Channel(), why="quantize fc1")
        plan.assign("fc1.bias", Cast("float16"), why="fp16 bias")
        plan.embed(adapter, "adapter")
        cert, packed = certify(plan)
        dest = tmp_path / "compiled_for_commit"
        art = write_compiled(plan, cert, dest, packed=packed, store=store)

        cid1 = commit_compiled(store, art, why="initial donor compilation", author="alice")
        c1 = store.commit(cid1)
        assert "inh.compile" in c1.extensions
        manifest_oid = c1.extensions["inh.compile"]
        assert isinstance(manifest_oid, str)
        assert len(manifest_oid) == 64
        assert store.has_json(manifest_oid)

        # Verify manifest bytes stored in store match artifact manifest bit-for-bit.
        rec_obj = store.record(manifest_oid)
        assert rec_obj.pin is not None
        manifest_u8 = store.get_tensor(rec_obj.pin, verify=True)
        stored_manifest = canonical_loads(bytes(manifest_u8.tolist()).decode("utf-8"))
        assert stored_manifest == art.manifest_to_json()

        # Verify every packed tensor blob is in the store.
        for blobs in art.packed_tensors.values():
            for bm in blobs.values():
                assert store.has_tensor(bm.digest)

        # Verify fsck(full=True).ok is True!
        report1 = fsck(store, full=True)
        assert report1.ok is True, report1.summary()

        # Second compile commit on the SAME already-born branch also succeeds and passes fsck.
        plan2 = CompressionPlan(donor)
        plan2.assign("fc1.weight", Int8Group(group=32), why="switch to int8 group")
        plan2.assign("fc1.bias", Keep(), why="keep bias")
        cert2, packed2 = certify(plan2)
        art2 = write_compiled(plan2, cert2, tmp_path / "compiled_for_commit_2", packed=packed2)
        cid2 = commit_compiled(store, art2, why="second compile pass", author="alice")
        c2 = store.commit(cid2)
        assert c2.parents == (cid1,)
        assert c2.extensions["inh.compile"] != manifest_oid
        assert store.has_json(c2.extensions["inh.compile"])
        report2 = fsck(store, full=True)
        assert report2.ok is True, report2.summary()


# --------------------------------------------------------------------------------------
# 9. Overlay on outlier rows drops exact error


def test_overlay_outlier_rows_error_drops(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(123)
    w = torch.randn((16, 64), generator=gen, dtype=torch.float32) * 0.05
    # Inject massive outlier rows in rows 0 and 1 so quantization error is dominated by them.
    w[0] = torch.linspace(-50.0, 50.0, 64, dtype=torch.float32)
    w[1] = torch.linspace(40.0, -40.0, 64, dtype=torch.float32)

    st_path = _save_st_donor(tmp_path / "outliers.safetensors", {"proj.weight": w})
    with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
        plan_base = CompressionPlan(donor)
        plan_base.assign("proj.weight", Int4Group(group=64, sym=True), why="int4 baseline")
        cert_base, _ = certify(plan_base)

        plan_ov = CompressionPlan(donor)
        plan_ov.assign(
            "proj.weight", Int4Group(group=64, sym=True), why="int4 with outlier overlay"
        )
        plan_ov.overlay(
            "proj.weight",
            (slice(0, 2), slice(None)),
            imported_lazy(donor, "proj.weight", (slice(0, 2), slice(None))),
            why="keep outlier rows 0:2 exact via imported_lazy",
        )
        cert_ov, packed_ov = certify(plan_ov)

        err_base = cert_base.per_tensor["proj.weight"].error
        err_ov = cert_ov.per_tensor["proj.weight"].error
        assert cert_ov.per_tensor["proj.weight"].overlays_count == 1
        assert err_ov.norms.fro_sq < err_base.norms.fro_sq
        assert err_ov.rel_fro[1] < err_base.rel_fro[0]

        # Ensure artifact roundtrips overlay metadata cleanly.
        dest = tmp_path / "compiled_ov"
        write_compiled(plan_ov, cert_ov, dest, packed=packed_ov)
        loaded = read_compiled(dest, verify="full")
        assert len(loaded.overlays["proj.weight"]) == 1
        assert loaded.certificate.per_tensor["proj.weight"].overlays_count == 1


# --------------------------------------------------------------------------------------
# 10. Int8Group and LowRank roundtrip + load_packed


def test_int8group_and_lowrank_in_plan_and_artifact(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(99)
    w_grp = torch.randn((12, 70), generator=gen, dtype=torch.float32)  # non-divisible tail
    u = torch.randn((16, 3), generator=gen, dtype=torch.float32)
    v = torch.randn((3, 20), generator=gen, dtype=torch.float32)
    w_lr = u @ v

    st_path = _save_st_donor(
        tmp_path / "grp_lr.safetensors",
        {"a.grp": w_grp, "b.lr": w_lr},
    )
    with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        plan.assign("a.grp", Int8Group(group=32), why="group-32 int8")
        plan.assign("b.lr", LowRank(rank=3, factor_dtype="float16"), why="rank-3 SVD")
        cert, packed = certify(plan)

        assert cert.classes == {"int8_group": (1, 12 * 70), "low_rank": (1, 16 * 20)}
        assert cert.per_tensor["b.lr"].error.method_class == "fitted"
        assert cert.per_tensor["b.lr"].error.rel_fro[1] < 1e-2

        dest = tmp_path / "compiled_grp_lr"
        write_compiled(plan, cert, dest, packed=packed)
        loaded = read_compiled(dest, verify="full")
        pt_grp = loaded.load_packed("a.grp")
        pt_lr = loaded.load_packed("b.lr")
        assert pt_grp == packed["a.grp"]
        assert pt_lr == packed["b.lr"]
        rec_lr = unpack(
            LowRank(rank=3, factor_dtype="float16"), pt_lr, TensorSpec((16, 20), torch.float32)
        )
        assert rec_lr.shape == (16, 20)


# --------------------------------------------------------------------------------------
# 11. Circular, missing, dropped, excluded, and lying AliasOf refusal


def test_circular_missing_and_lying_alias_refused(tmp_path: Path) -> None:
    st_path = _save_st_donor(
        tmp_path / "alias_bad.safetensors",
        {
            "a": torch.ones((4, 4), dtype=torch.float32),
            "b": torch.ones((4, 4), dtype=torch.float32) * 2.0,
            "c": torch.ones((4, 4), dtype=torch.float32),
            "ema.x": torch.ones((4, 4), dtype=torch.float32),
        },
    )
    with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor, exclude={"ema": "excluded ema"})
        # Self-alias refused.
        with pytest.raises(CompressionError):
            plan.assign("a", AliasOf("a"), why="self")
        # Missing target refused.
        with pytest.raises(CompressionError):
            plan.assign("a", AliasOf("nonexistent"), why="missing")
        # Excluded target refused.
        with pytest.raises(CompressionError):
            plan.assign("a", AliasOf("ema.x"), why="excluded target")
        # 2-cycle refused.
        plan.assign("a", AliasOf("c"), why="a -> c")
        with pytest.raises(CompressionError):
            plan.assign("c", AliasOf("a"), why="c -> a cycle")

        # Alias to Drop refused at certify().
        plan_drop = CompressionPlan(donor, exclude={"ema": "excluded ema"})
        plan_drop.assign("a", AliasOf("c"), why="a -> c")
        plan_drop.assign("b", Keep(), why="keep b")
        plan_drop.assign("c", Drop(reason="unreached"), why="drop c")
        with pytest.raises(CertificateError):
            certify(plan_drop)

        # Lying AliasOf (different tensor bytes!) refused at certify().
        plan_lie = CompressionPlan(donor, exclude={"ema": "excluded ema"})
        plan_lie.assign("a", AliasOf("b"), why="false alias")
        plan_lie.assign("b", Keep(), why="keep b")
        plan_lie.assign("c", Keep(), why="keep c")
        with pytest.raises(CertificateError):
            certify(plan_lie)


# --------------------------------------------------------------------------------------
# 12. Excluded-root reasons validation & scoped sibling-root enforcement


def test_excluded_root_reasons_and_validation(tmp_path: Path) -> None:
    pt_path = _make_synthetic_torch_donor(tmp_path)
    with open_donor(pt_path, budget_bytes=16 * 1024 * 1024) as donor:
        with pytest.raises(CompressionError):
            CompressionPlan(donor, exclude={"ema": ""})
        with pytest.raises(CompressionError):
            CompressionPlan(donor, exclude={"ema": "   "})
        with pytest.raises(CompressionError):
            CompressionPlan(donor, exclude={"": "empty key"})
        with pytest.raises(CompressionError):
            CompressionPlan(donor, root="state_dict", exclude={"state_dict": "cannot exclude root"})

        plan = CompressionPlan(donor, root="state_dict", exclude={"ema": "training only"})
        with pytest.raises(CompressionError):
            plan.assign("ema.block1.bias", Keep(), why="cannot assign excluded")

        # If donor is opened without excluding sibling root `ema`, certify MUST refuse.
        plan_forgot = CompressionPlan(donor, root="state_dict")
        plan_forgot.assign(
            lambda _n, _i: True,
            Keep(),
            why="keep state_dict",
            rule_text="all state_dict",
        )
        with pytest.raises(CertificateError) as exc_f:
            certify(plan_forgot)
        assert "ema.block1.bias" in str(exc_f.value)

    # Also when donor itself is opened with root="state_dict", forgetting exclude={"ema": ...}
    # must still fail certify() rather than silently dropping EMA!
    with open_donor(pt_path, root="state_dict", budget_bytes=16 * 1024 * 1024) as scoped_donor:
        plan_scoped_forgot = CompressionPlan(scoped_donor)
        plan_scoped_forgot.assign(
            lambda _n, _i: True,
            Keep(),
            why="keep all",
            rule_text="all",
        )
        with pytest.raises(CertificateError) as exc_sf:
            certify(plan_scoped_forgot)
        assert "root:ema" in str(exc_sf.value)

        # Excluding ema makes scoped donor certify cleanly with exact total params.
        plan_scoped_ok = CompressionPlan(scoped_donor, exclude={"ema": "EMA shadow weights"})
        plan_scoped_ok.assign(
            lambda _n, _i: True,
            Keep(),
            why="keep all",
            rule_text="all",
        )
        cert_ok, _ = certify(plan_scoped_ok)
        assert cert_ok.partition_exact is True
        assert cert_ok.classes["excluded"] == (2, 64 * 128 + 16)


# --------------------------------------------------------------------------------------
# 13. Predicate requires rule_text, why required, config_digest deterministic


def test_predicate_requires_rule_text_and_config_digest_deterministic(tmp_path: Path) -> None:
    st_path = _save_st_donor(
        tmp_path / "det.safetensors",
        {"a": torch.randn((8, 8)), "b": torch.randn((8,))},
    )
    with open_donor(st_path, budget_bytes=4 * 1024 * 1024) as donor:
        plan1 = CompressionPlan(donor)
        with pytest.raises(CompressionError):
            plan1.assign(lambda _n, _i: True, Keep(), why="missing rule_text")
        with pytest.raises(CompressionError):
            plan1.assign("a", Keep(), why="   ")

        plan1.assign(
            lambda _n, info: len(info.shape) == 2,
            Int8Channel(),
            why="2d weights",
            rule_text="ndim == 2",
        )
        plan1.assign("b", Cast("float16"), why="1d bias")

        plan2 = CompressionPlan(donor)
        plan2.assign(
            lambda _n, info: len(info.shape) == 2,
            Int8Channel(),
            why="2d weights",
            rule_text="ndim == 2",
        )
        plan2.assign("b", Cast("float16"), why="1d bias")

        assert plan1.config_digest == plan2.config_digest
        # Rules never contain Python callables or code.
        raw_cfg = canonical_dumps(plan1.config_to_json())
        assert "lambda" not in raw_cfg
        assert "ndim == 2" in raw_cfg


# --------------------------------------------------------------------------------------
# 14. verify="header" vs verify="full", symlink & existing-dir refusal


def test_verify_header_vs_full_and_fs_safety(tmp_path: Path) -> None:
    st_path = _save_st_donor(
        tmp_path / "fs.safetensors",
        {"w": torch.randn((8, 8), dtype=torch.float32)},
    )
    with open_donor(st_path, budget_bytes=4 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        plan.assign("w", Cast("float16"), why="cast")
        cert, packed = certify(plan)

        dest = tmp_path / "art"
        write_compiled(plan, cert, dest, packed=packed)

        # Refuses existing directory, existing regular file, and symlink.
        with pytest.raises(CompressionError):
            write_compiled(plan, cert, dest, packed=packed)
        existing_file = tmp_path / "a_file"
        existing_file.write_text("hi", encoding="utf-8")
        with pytest.raises(CompressionError):
            write_compiled(plan, cert, existing_file, packed=packed)
        sym_dest = tmp_path / "sym_dest"
        sym_dest.symlink_to(tmp_path / "nonexistent_target")
        with pytest.raises(CompressionError):
            write_compiled(plan, cert, sym_dest, packed=packed)

        # read_compiled refuses symlinked artifact directory.
        sym_art = tmp_path / "sym_art"
        sym_art.symlink_to(dest)
        with pytest.raises(CheckpointError):
            read_compiled(sym_art, verify="header")

        # read_compiled refuses stray file inside artifact directory.
        stray_dir = tmp_path / "art_stray"
        stray_dir.mkdir()
        (stray_dir / MANIFEST_FILE).write_bytes((dest / MANIFEST_FILE).read_bytes())
        (stray_dir / WEIGHTS_FILE).write_bytes((dest / WEIGHTS_FILE).read_bytes())
        (stray_dir / "extra.txt").write_text("oops", encoding="utf-8")
        with pytest.raises(CheckpointError):
            read_compiled(stray_dir, verify="header")

        # read_compiled refuses symlinked weights.safetensors.
        sym_w_dir = tmp_path / "art_sym_w"
        sym_w_dir.mkdir()
        (sym_w_dir / MANIFEST_FILE).write_bytes((dest / MANIFEST_FILE).read_bytes())
        (sym_w_dir / WEIGHTS_FILE).symlink_to(dest / WEIGHTS_FILE)
        with pytest.raises(CheckpointError):
            read_compiled(sym_w_dir, verify="header")

        # verify="header" succeeds on payload bit-flip while verify="full" catches it!
        flipped_dir = tmp_path / "art_flipped"
        flipped_dir.mkdir()
        (flipped_dir / MANIFEST_FILE).write_bytes((dest / MANIFEST_FILE).read_bytes())
        w_bytes = bytearray((dest / WEIGHTS_FILE).read_bytes())
        w_bytes[-1] ^= 0xFF
        (flipped_dir / WEIGHTS_FILE).write_bytes(bytes(w_bytes))

        hdr_art = read_compiled(flipped_dir, verify="header")
        assert hdr_art.verified == "header"
        with pytest.raises(CheckpointError):
            read_compiled(flipped_dir, verify="full")


# --------------------------------------------------------------------------------------
# 15. Tight resident budget respected during certify() with overlays & zero after


def test_certify_resident_budget_bounded_and_zero_after(tmp_path: Path) -> None:
    # Two 1 MiB tensors; budget is 1.5 MiB so both can NEVER be resident simultaneously!
    t1 = torch.randn((512, 512), dtype=torch.float32)  # 1 MiB
    t2 = torch.randn((512, 512), dtype=torch.float32)  # 1 MiB
    st_path = _save_st_donor(tmp_path / "budget.safetensors", {"t1": t1, "t2": t2})
    budget = 1_500_000  # 1.5 MiB (< 2 MiB)
    with open_donor(st_path, budget_bytes=budget) as donor:
        plan = CompressionPlan(donor)
        plan.assign("t1", Int8Channel(), why="int8 t1")
        plan.assign("t2", Cast("float16"), why="fp16 t2")
        plan.overlay(
            "t1",
            (slice(0, 4), slice(None)),
            imported_lazy(donor, "t1", (slice(0, 4), slice(None))),
            why="keep first 4 rows exact",
        )
        cert, _ = certify(plan)
        assert cert.partition_exact is True
        gc.collect()
        assert donor.resident_bytes() == 0
        assert math.isfinite(cert.per_module[""].max_rel_fro)


# --------------------------------------------------------------------------------------
# 16. Resident memory is zero even when certify() fails mid-stream (frame clearing)


def test_certify_resident_zero_on_failure(tmp_path: Path) -> None:
    bad_w = torch.randn((32, 32), dtype=torch.float32)
    bad_w[0, 0] = float("nan")
    st_path = _save_st_donor(tmp_path / "nan_donor.safetensors", {"w": bad_w})
    with open_donor(st_path, budget_bytes=4 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        plan.assign("w", Int8Channel(), why="quantize bad tensor")
        with pytest.raises(CompressionError) as exc_info:
            certify(plan)
        # Keep exc_info alive while asserting resident bytes are already 0!
        gc.collect()
        assert donor.resident_bytes() == 0
        assert exc_info.value.code == "compress.nonfinite"


# --------------------------------------------------------------------------------------
# 17. Streaming write_compiled(packed=None) + Amendment D + overlay tamper & store commit


def test_streaming_write_amendment_d_and_overlay_tamper(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(2026)
    w = torch.randn((16, 64), generator=gen, dtype=torch.float32) * 0.05
    w[0] = torch.linspace(-40.0, 40.0, 64, dtype=torch.float32)
    st_path = _save_st_donor(tmp_path / "stream.safetensors", {"proj.weight": w})

    with open_donor(st_path, budget_bytes=2 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        plan.assign("proj.weight", Int8Channel(), why="int8 with outlier overlay")
        plan.overlay(
            "proj.weight",
            (slice(0, 1), slice(None)),
            imported_lazy(donor, "proj.weight", (slice(0, 1), slice(None))),
            why="preserve outlier row 0 exact",
        )
        cert_raw, empty_packed = certify(plan, keep_packed=False)
        assert empty_packed == {}

        # Attach Amendment D fields and write with packed=None (streaming re-pack!).
        cert_d = PartitionCertificate(
            sources=cert_raw.sources,
            excluded_roots=cert_raw.excluded_roots,
            classes=cert_raw.classes,
            per_tensor=cert_raw.per_tensor,
            per_module=cert_raw.per_module,
            donor_total_params=cert_raw.donor_total_params,
            accounted_params=cert_raw.accounted_params,
            partition_exact=cert_raw.partition_exact,
            unaccounted=cert_raw.unaccounted,
            theorem_links=("solved:quantization_and_widening",),
            runtime_effective=True,
        )
        dest = tmp_path / "stream_art"
        art = write_compiled(plan, cert_d, dest)
        gc.collect()
        assert donor.resident_bytes() == 0

        loaded = read_compiled(dest, verify="full")
        assert loaded.certificate.theorem_links == ("solved:quantization_and_widening",)
        assert loaded.certificate.runtime_effective is True
        ov_blocks = loaded.load_overlays("proj.weight")
        assert len(ov_blocks) == 1
        assert torch.equal(ov_blocks[0], w[0:1])

        # Commit artifact with overlays into a Store and verify fsck(full=True).ok!
        store_dir = tmp_path / "ov_store"
        store_dir.mkdir()
        with Store.init(store_dir) as store:
            commit_compiled(store, art, why="commit with overlay", author="alice")
            ov_digest = cert_d.per_tensor["proj.weight"].overlay_values[0].digest
            assert store.has_tensor(ov_digest)
            assert fsck(store, full=True).ok is True

        # Passing tampered packed bytes (same byte count, 1 bit flipped) to write_compiled fails!
        cert2, packed2 = certify(plan)
        tampered_q = packed2["proj.weight"]["q"].clone()
        tampered_q[0, 0] = int(tampered_q[0, 0].item()) ^ 1
        from arah.compress import PackedTensors

        bad_packed = {
            "proj.weight": PackedTensors(
                {"q": tampered_q, "scale": packed2["proj.weight"]["scale"]}
            )
        }
        with pytest.raises(CertificateError):
            write_compiled(plan, cert2, tmp_path / "should_not_exist", packed=bad_packed)
        assert not (tmp_path / "should_not_exist").exists()

        # Tampering the overlay blob bytes in weights.safetensors (even with weights_sha256
        # recomputed in manifest.json) is caught by verify="full" and load_overlays().
        w_path = dest / WEIGHTS_FILE
        raw = bytearray(w_path.read_bytes())
        # Locate overlay/proj.weight/0 data offset from safetensors header and flip 1 byte.
        import json as _json
        import struct as _struct

        hdr_len = _struct.unpack("<Q", raw[:8])[0]
        hdr = _json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
        ov_start = 8 + hdr_len + hdr["overlay/proj.weight/0"]["data_offsets"][0]
        raw[ov_start] ^= 0x01
        w_path.write_bytes(bytes(raw))
        m_path = dest / MANIFEST_FILE
        m = canonical_loads(m_path.read_text(encoding="utf-8"))
        m["weights_sha256"] = hashlib.sha256(bytes(raw)).hexdigest()
        m_path.write_text(canonical_dumps(m), encoding="utf-8")

        with pytest.raises(CheckpointError):
            read_compiled(dest, verify="full")
        with pytest.raises(CheckpointError):
            loaded.load_overlays("proj.weight")


# --------------------------------------------------------------------------------------
# 18. Strict PartitionCertificate.from_json rejects forged stats, surrogates, bad digests


def test_certificate_strict_json_rejects_invariants(tmp_path: Path) -> None:
    st_path = _save_st_donor(
        tmp_path / "strict_cert.safetensors",
        {"blk.w": torch.randn((16, 16), dtype=torch.float32)},
    )
    with open_donor(st_path, budget_bytes=4 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        plan.assign("blk.w", Int8Channel(), why="int8")
        cert, _ = certify(plan)
        base = cert.to_json()

        # Forged per_module stats (claiming 0 error when per_tensor has nonzero error).
        bad_pm = canonical_loads(canonical_dumps(base))
        bad_pm["per_module"]["blk"]["max_rel_fro"] = 0.0
        bad_pm["per_module"]["blk"]["mean_rel_fro"] = 0.0
        bad_pm["per_module"]["blk"]["median_rel_fro"] = 0.0
        bad_pm["per_module"]["blk"]["p95_rel_fro"] = 0.0
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_pm)

        # Non-finite float (NaN) in per_module.
        bad_nan = canonical_loads(canonical_dumps(base))
        bad_nan["per_module"]["blk"]["max_rel_fro"] = float("nan")
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_nan)

        # Bad source digest (not 64 lowercase hex).
        bad_dg = canonical_loads(canonical_dumps(base))
        bad_dg["sources"] = ["not-a-digest"]
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_dg)

        # Lone surrogate in theorem_links.
        bad_sur = canonical_loads(canonical_dumps(base))
        bad_sur["theorem_links"] = ["bad\ud800surrogate"]
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_sur)

        # Inconsistent partition counts (donor_total_params != accounted_params).
        bad_cnt = canonical_loads(canonical_dumps(base))
        bad_cnt["donor_total_params"] = bad_cnt["accounted_params"] + 1
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_cnt)

        # Excluded class without excluded_roots rationale.
        bad_ex = canonical_loads(canonical_dumps(base))
        bad_ex["classes"]["excluded"] = [1, 10]
        bad_ex["donor_total_params"] += 10
        bad_ex["accounted_params"] += 10
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_ex)


# --------------------------------------------------------------------------------------
# 19. Transitive dedup_exact when canonical member is excluded + parent-exclude refusal


def test_transitive_dedup_with_excluded_canonical_and_parent_exclude(tmp_path: Path) -> None:
    w = torch.randn((8, 8), dtype=torch.float32)
    pt_path = _save_torch_donor(
        tmp_path / "transitive.pt",
        {
            "aaa_ema": {"w": w},  # lexicographically smallest -> canonical, but excluded!
            "model": {
                "sub": {
                    "b": w,  # shared_storage with aaa_ema.w
                    "c": w.clone(),  # equal_content with aaa_ema.w
                }
            },
        },
    )
    with open_donor(pt_path, budget_bytes=8 * 1024 * 1024) as donor:
        # Excluding a parent prefix of root is refused.
        with pytest.raises(CompressionError):
            CompressionPlan(donor, root="model.sub", exclude={"model": "parent of root"})

        plan = CompressionPlan(donor, root="model", exclude={"aaa_ema": "excluded ema"})
        plan.dedup_exact()
        plan.assign("model.sub.b", Keep(), why="keep canonical active tensor")
        cert, _ = certify(plan)
        assert cert.per_tensor["model.sub.c"].format == AliasOf("model.sub.b")
        assert cert.classes["alias"] == (1, 64)


# --------------------------------------------------------------------------------------
# 20. Off-POSIX import hygiene: import arah & arah.compress without fcntl / arah.store


def test_off_posix_import_hygiene() -> None:
    code = (
        "import sys\n"
        "sys.modules['fcntl'] = None\n"
        "import arah\n"
        "import arah.compress\n"
        "assert 'arah.store' not in sys.modules, 'arah.store was eagerly imported'\n"
        "assert 'arah.compress.artifact' not in sys.modules, 'artifact was eagerly imported'\n"
        "assert hasattr(arah.compress, 'Int8Channel')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
