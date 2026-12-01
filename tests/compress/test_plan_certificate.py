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
            theorem_links=("formal:quantization_and_widening", "formal:schur_fro_bound"),
            runtime_effective=True,
        )
        raw_cert_str = canonical_dumps(cert_d.to_json())
        cert_back = PartitionCertificate.from_json(canonical_loads(raw_cert_str))
        assert cert_back == cert_d
        assert cert_back.digest == cert_d.digest
        assert cert_back.theorem_links == (
            "formal:quantization_and_widening",
            "formal:schur_fro_bound",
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
            theorem_links=("formal:quantization_and_widening",),
            runtime_effective=True,
        )
        dest = tmp_path / "stream_art"
        art = write_compiled(plan, cert_d, dest)
        gc.collect()
        assert donor.resident_bytes() == 0

        loaded = read_compiled(dest, verify="full")
        assert loaded.certificate.theorem_links == ("formal:quantization_and_widening",)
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


# --------------------------------------------------------------------------------------
# 21. [H1] Overlay specs bound into PartitionCertificate & strictly validated
# --------------------------------------------------------------------------------------


def test_h1_overlay_digest_binding_and_strict_manifest_validation(tmp_path: Path) -> None:
    from arah._canonical import canonical_digest
    from arah.basis import Basis
    from arah.claims import exact as exact_claim
    from arah.compress.artifact import CompiledArtifact
    from arah.compress.certificate import TensorCertEntry

    gen = torch.Generator().manual_seed(301)
    w = torch.randn((8, 16), generator=gen, dtype=torch.float32)
    st_path = _save_st_donor(tmp_path / "h1.safetensors", {"w": w})

    with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
        # 1. Valid overlay with Claim & basis roundtrips cleanly.
        claim = exact_claim("row 0 preserved exact")
        plan_a = CompressionPlan(donor)
        plan_a.assign("w", Int8Channel(), why="int8")
        plan_a.overlay(
            "w",
            (slice(0, 1), slice(None)),
            full(1.0, shape=(1, 16)),
            why="set row 0 to ones",
            op="set",
            claims=(claim,),
            basis=Basis.derived,
            derivation="unit derivation",
        )
        cert_a, packed_a = certify(plan_a)
        entry_a = cert_a.per_tensor["w"]
        assert entry_a.overlays_digest is not None
        assert len(entry_a.overlays_digest) == 64

        # 2. Swapping row 0:1/set for row 1:2/mul (same count, same shape, same block value!)
        #    MUST be refused by write_compiled(_validate_cert_against_plan)!
        plan_b = CompressionPlan(donor)
        plan_b.assign("w", Int8Channel(), why="int8")
        plan_b.overlay(
            "w",
            (slice(1, 2), slice(None)),
            full(1.0, shape=(1, 16)),
            why="mul row 1 by ones",
            op="mul",
            claims=(claim,),
            basis=Basis.derived,
            derivation="unit derivation",
        )
        with pytest.raises(CertificateError):
            write_compiled(plan_b, cert_a, tmp_path / "h1_swap_refused", packed=packed_a)
        assert not (tmp_path / "h1_swap_refused").exists()

        # 3. TensorCertEntry strict overlays_digest validation.
        raw_entry = entry_a.to_json()
        bad_none = canonical_loads(canonical_dumps(raw_entry))
        bad_none["overlays_digest"] = None
        with pytest.raises(CanonicalFormError):
            TensorCertEntry.from_json(bad_none)

        bad_hex = canonical_loads(canonical_dumps(raw_entry))
        bad_hex["overlays_digest"] = "Z" * 64
        with pytest.raises(CanonicalFormError):
            TensorCertEntry.from_json(bad_hex)

        plan_no_ov = CompressionPlan(donor)
        plan_no_ov.assign("w", Int8Channel(), why="int8")
        cert_no_ov, _ = certify(plan_no_ov)
        assert cert_no_ov.per_tensor["w"].overlays_digest is None
        bad_extra_dg = cert_no_ov.per_tensor["w"].to_json()
        bad_extra_dg["overlays_digest"] = "a" * 64
        with pytest.raises(CanonicalFormError):
            TensorCertEntry.from_json(bad_extra_dg)

        # 4. Write valid artifact and test manifest tampering against BOTH verify modes.
        dest = tmp_path / "h1_valid"
        write_compiled(plan_a, cert_a, dest, packed=packed_a)
        loaded = read_compiled(dest, verify="full")
        assert loaded.certificate.per_tensor["w"].overlays_digest == entry_a.overlays_digest

        m_path = dest / MANIFEST_FILE
        orig_manifest = canonical_loads(m_path.read_text(encoding="utf-8"))

        # 4a. Swapping overlay op/region in manifest without matching cert overlays_digest fails.
        m_swap = canonical_loads(canonical_dumps(orig_manifest))
        m_swap["overlays"]["w"][0]["op"] = "mul"
        m_path.write_text(canonical_dumps(m_swap), encoding="utf-8")
        for mode in ("header", "full"):
            with pytest.raises(CheckpointError):
                read_compiled(dest, verify=mode)

        # 4b. Forging BOTH manifest overlays AND cert overlays_digest with garbage
        #     claims / basis / citation / construction MUST still be rejected!
        for mut_name, mutator in [
            ("bad_claims_type", lambda ov: ov.__setitem__("claims", ["not-a-claim"])),
            ("bad_claims_dict", lambda ov: ov.__setitem__("claims", [{"garbage": 1}])),
            ("bad_basis", lambda ov: ov.__setitem__("basis", "invented_basis")),
            (
                "missing_citation",
                lambda ov: ov.update(
                    {"basis": "published_constant", "citation": None, "derivation": None}
                ),
            ),
            (
                "stray_citation",
                lambda ov: ov.update(
                    {"basis": "author_choice", "citation": "not allowed", "derivation": None}
                ),
            ),
            ("bad_construction_empty", lambda ov: ov.__setitem__("construction", {})),
            (
                "bad_construction_kind",
                lambda ov: ov.__setitem__(
                    "construction", {"kind": "nonexistent_kind", "params": {}}
                ),
            ),
            (
                "bad_construction_shape",
                lambda ov: ov.__setitem__(
                    "construction", {"kind": "full", "params": {"value": 1.0, "shape": [2, 16]}}
                ),
            ),
        ]:
            m_bad = canonical_loads(canonical_dumps(orig_manifest))
            mutator(m_bad["overlays"]["w"][0])
            m_bad["certificate"]["per_tensor"]["w"]["overlays_digest"] = canonical_digest(
                m_bad["overlays"]["w"]
            )
            with pytest.raises(CheckpointError):
                CompiledArtifact.manifest_from_json(m_bad, path=dest, verified="header")
            m_path.write_text(canonical_dumps(m_bad), encoding="utf-8")
            with pytest.raises(CheckpointError, match=r"."):
                read_compiled(dest, verify="header")
            assert mut_name  # keep mutation name bound for tracebacks


# --------------------------------------------------------------------------------------
# 22. [H2] Detect post-plan.embed() module re-authoring in certify() & write_compiled()
# --------------------------------------------------------------------------------------


def test_h2_post_embed_reauthoring_refused(tmp_path: Path) -> None:
    st_path = _save_st_donor(
        tmp_path / "h2.safetensors",
        {"trunk.w": torch.randn((8, 8), dtype=torch.float32)},
    )
    with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
        # Case A: Re-author after plan.embed() BEFORE certify() (audit & drift still pass!).
        mod_a = _AuthoredAdapter()
        plan_a = CompressionPlan(donor)
        plan_a.assign("trunk.w", Keep(), why="keep")
        plan_a.embed(mod_a, "adapter")

        mod_a.bias = arah.weight(
            literal([9.0, 8.0, 7.0, 6.0]),
            why="quietly re-authored after embed",
            author="mallory",
            dtype=torch.float32,
        )
        assert arah.audit(mod_a).ok
        assert arah.drift_report(mod_a, full=True) == []
        with pytest.raises(CompressionError) as exc_a:
            certify(plan_a)
        assert exc_a.value.code == "compress.embed"

        # Case B: Certify cleanly, THEN re-author before write_compiled()!
        mod_b = _AuthoredAdapter()
        plan_b = CompressionPlan(donor)
        plan_b.assign("trunk.w", Keep(), why="keep")
        plan_b.embed(mod_b, "adapter")
        cert_b, packed_b = certify(plan_b)

        mod_b.bias = arah.weight(
            literal([10.0, 20.0, 30.0, 40.0]),
            why="re-authored after certify",
            author="mallory",
            dtype=torch.float32,
        )
        assert arah.audit(mod_b).ok
        assert arah.drift_report(mod_b, full=True) == []
        dest_b = tmp_path / "h2_should_not_exist"
        with pytest.raises(CompressionError) as exc_b:
            write_compiled(plan_b, cert_b, dest_b, packed=packed_b)
        assert exc_b.value.code == "compress.embed"
        assert not dest_b.exists()


# --------------------------------------------------------------------------------------
# 23. [H3] commit_compiled verifies ALL blobs before writing ANY object to Store
# --------------------------------------------------------------------------------------


def test_h3_commit_compiled_tampered_persists_zero_objects(tmp_path: Path) -> None:
    import json as _json
    import struct as _struct

    gen = torch.Generator().manual_seed(404)
    st_path = _save_st_donor(
        tmp_path / "h3.safetensors",
        {
            "a.weight": torch.randn((8, 8), generator=gen, dtype=torch.float32),
            "b.weight": torch.randn((8, 8), generator=gen, dtype=torch.float32),
        },
    )
    with open_donor(st_path, budget_bytes=8 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        plan.assign("a.weight", Int8Channel(), why="int8 a")
        plan.assign("b.weight", Int8Channel(), why="int8 b")
        cert, packed = certify(plan)

        # Case 1: Tampered weights.safetensors (raw file flip) fails BEFORE any put_tensor.
        dest1 = tmp_path / "art_h3_1"
        art1 = write_compiled(plan, cert, dest1, packed=packed)
        w1 = dest1 / WEIGHTS_FILE
        raw1 = bytearray(w1.read_bytes())
        raw1[-1] ^= 0x01
        w1.write_bytes(bytes(raw1))

        store1_dir = tmp_path / "store_h3_1"
        store1_dir.mkdir()
        with Store.init(store1_dir) as store1:
            with pytest.raises(CheckpointError):
                commit_compiled(store1, art1, why="tampered commit 1", author="alice")
            rep1 = fsck(store1, full=True)
            assert rep1.ok is True
            assert rep1.unreachable == ()
            tensor_files1 = [
                p for p in (store1_dir / ".arah" / "objects" / "tensor").rglob("*") if p.is_file()
            ]
            assert tensor_files1 == []

        # Case 2: Multi-tensor artifact loaded with verify="header" where weights_sha256 IS
        #         updated to match tampered file, a.weight is valid, and ONLY b.weight is
        #         tampered. Pass 1 must catch b.weight BEFORE a.weight is written to store!
        dest2 = tmp_path / "art_h3_2"
        write_compiled(plan, cert, dest2, packed=packed)
        w2 = dest2 / WEIGHTS_FILE
        raw2 = bytearray(w2.read_bytes())
        hdr_len = _struct.unpack("<Q", raw2[:8])[0]
        hdr = _json.loads(raw2[8 : 8 + hdr_len].decode("utf-8"))
        b_start = 8 + hdr_len + hdr["packed/b.weight/q"]["data_offsets"][0]
        raw2[b_start] ^= 0x01
        w2.write_bytes(bytes(raw2))
        m2_path = dest2 / MANIFEST_FILE
        m2 = canonical_loads(m2_path.read_text(encoding="utf-8"))
        m2["weights_sha256"] = hashlib.sha256(bytes(raw2)).hexdigest()
        m2_path.write_text(canonical_dumps(m2), encoding="utf-8")

        art2_hdr = read_compiled(dest2, verify="header")
        store2_dir = tmp_path / "store_h3_2"
        store2_dir.mkdir()
        with Store.init(store2_dir) as store2:
            with pytest.raises(CheckpointError):
                commit_compiled(store2, art2_hdr, why="tampered commit 2", author="alice")
            rep2 = fsck(store2, full=True)
            assert rep2.ok is True
            assert rep2.unreachable == ()
            tensor_files2 = [
                p for p in (store2_dir / ".arah" / "objects" / "tensor").rglob("*") if p.is_file()
            ]
            assert tensor_files2 == []


# --------------------------------------------------------------------------------------
# 24. [M1] Bare donor tensors (name == "") & leading-dot sibling roots (exclude={"": ...})
# --------------------------------------------------------------------------------------


def test_m1_bare_donor_tensor_and_leading_dot_sibling_roots(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(505)
    bare_w = torch.randn((16, 32), generator=gen, dtype=torch.float32)
    bare_pt = tmp_path / "bare.pt"
    torch.save(bare_w, bare_pt)

    # 1. Bare torch.save(tensor, ...) end-to-end: assign, overlay, certify, cert JSON,
    #    write_compiled (packed & streaming), read_compiled, load_packed, load_overlays, commit!
    with open_donor(bare_pt, budget_bytes=8 * 1024 * 1024) as donor:
        assert donor.names() == ("",)
        plan = CompressionPlan(donor)
        plan.assign("", Int8Channel(), why="quantize bare tensor")
        plan.overlay(
            "",
            (slice(0, 2), slice(None)),
            imported_lazy(donor, "", (slice(0, 2), slice(None))),
            why="keep rows 0:2 exact on bare tensor",
        )
        cert, packed = certify(plan)
        assert cert.partition_exact is True
        assert "" in cert.per_tensor
        assert cert.per_tensor[""].overlays_count == 1
        cert_rt = PartitionCertificate.from_json(canonical_loads(canonical_dumps(cert.to_json())))
        assert cert_rt == cert

        dest = tmp_path / "bare_compiled"
        art = write_compiled(plan, cert, dest, packed=packed)
        assert art.packed_tensors[""]["q"].key == "packed//q"
        loaded = read_compiled(dest, verify="full")
        assert loaded.load_packed("") == packed[""]
        ovs = loaded.load_overlays("")
        assert len(ovs) == 1
        assert torch.equal(ovs[0], bare_w[0:2])

        # Also streaming packed=None + commit_compiled + fsck!
        dest_stream = tmp_path / "bare_compiled_stream"
        art_stream = write_compiled(plan, cert, dest_stream)
        store_dir = tmp_path / "bare_store"
        store_dir.mkdir()
        with Store.init(store_dir) as store:
            commit_compiled(store, art_stream, why="commit bare tensor", author="alice")
            assert fsck(store, full=True).ok is True

    # 2. Bare tensor opened with root="" also certifies and compiles cleanly.
    with open_donor(bare_pt, root="", budget_bytes=8 * 1024 * 1024) as donor_scoped:
        plan_s = CompressionPlan(donor_scoped, root="")
        plan_s.assign("", Keep(), why="keep bare tensor under root=''")
        cert_s, packed_s = certify(plan_s)
        dest_s = tmp_path / "bare_scoped_art"
        write_compiled(plan_s, cert_s, dest_s, packed=packed_s)
        loaded_s = read_compiled(dest_s, verify="full")
        assert loaded_s.compile_record["root"] == ""

    # 3. Verify no key collision among "", "/", "a", "a/b" (and dedup_exact with ""!).
    t_empty = torch.randn((4, 8), generator=gen, dtype=torch.float32)
    t_slash = torch.randn((4, 8), generator=gen, dtype=torch.float32)
    t_a = torch.randn((4, 8), generator=gen, dtype=torch.float32)
    t_ab = torch.randn((4, 8), generator=gen, dtype=torch.float32)
    coll_path = _save_st_donor(
        tmp_path / "keys_collision.safetensors",
        {"": t_empty, "/": t_slash, "a": t_a, "a/b": t_ab},
    )
    with open_donor(coll_path, budget_bytes=8 * 1024 * 1024) as donor_c:
        plan_c = CompressionPlan(donor_c)
        for nm in ("", "/", "a", "a/b"):
            plan_c.assign(nm, Int8Channel(), why=f"int8 {nm!r}")
            plan_c.overlay(nm, (slice(0, 1), slice(None)), full(0.5, shape=(1, 8)), why="ov")
        cert_c, packed_c = certify(plan_c)
        dest_c = tmp_path / "coll_art"
        write_compiled(plan_c, cert_c, dest_c, packed=packed_c)
        loaded_c = read_compiled(dest_c, verify="full")
        for nm in ("", "/", "a", "a/b"):
            assert loaded_c.load_packed(nm) == packed_c[nm]
            assert len(loaded_c.load_overlays(nm)) == 1

    # 3b. dedup_exact when "" has an equal-content twin "copy": "" aliases "copy".
    dup_bare_path = _save_st_donor(
        tmp_path / "dup_bare.safetensors",
        {"": t_empty, "copy": t_empty.clone()},
    )
    with open_donor(dup_bare_path, budget_bytes=8 * 1024 * 1024) as donor_d:
        plan_d = CompressionPlan(donor_d)
        plan_d.dedup_exact()
        plan_d.assign("copy", Keep(), why="keep canonical")
        cert_d, _ = certify(plan_d)
        assert cert_d.per_tensor[""].format == AliasOf("copy")

    # 4. Leading-dot sibling root: {".weight": ..., "model.w": ...} opened with root="model"
    #    can exclude {"": reason} and certify cleanly!
    dot_path = _save_st_donor(
        tmp_path / "leading_dot.safetensors",
        {
            ".weight": torch.randn((4, 4), generator=gen, dtype=torch.float32),
            "model.w": torch.randn((8, 8), generator=gen, dtype=torch.float32),
        },
    )
    with open_donor(dot_path, root="model", budget_bytes=8 * 1024 * 1024) as donor_dot:
        assert "" in donor_dot.roots()
        # Without excluding "", certify refuses!
        plan_forgot = CompressionPlan(donor_dot)
        plan_forgot.assign("w", Keep(), why="keep model.w")
        with pytest.raises(CertificateError):
            certify(plan_forgot)

        # With exclude={"": reason}, certify, JSON roundtrip, write & read succeed!
        plan_ok = CompressionPlan(donor_dot, exclude={"": "leading-dot sibling root unused"})
        plan_ok.assign("w", Keep(), why="keep model.w")
        cert_ok, packed_ok = certify(plan_ok)
        assert cert_ok.partition_exact is True
        assert dict(cert_ok.excluded_roots) == {"": "leading-dot sibling root unused"}
        assert cert_ok.classes["excluded"] == (1, 16)
        assert cert_ok.donor_total_params == 16 + 64
        cert_ok_rt = PartitionCertificate.from_json(
            canonical_loads(canonical_dumps(cert_ok.to_json()))
        )
        assert cert_ok_rt == cert_ok
        dest_dot = tmp_path / "leading_dot_art"
        write_compiled(plan_ok, cert_ok, dest_dot, packed=packed_ok)
        loaded_dot = read_compiled(dest_dot, verify="full")
        assert dict(loaded_dot.certificate.excluded_roots) == {
            "": "leading-dot sibling root unused"
        }


# --------------------------------------------------------------------------------------
# 25. [M2] plan.overlay() claims validation & pre-built Overlay extra-kwarg refusal
# --------------------------------------------------------------------------------------


def test_m2_plan_overlay_validation(tmp_path: Path) -> None:
    from arah.basis import Basis
    from arah.claims import exact as exact_claim
    from arah.recipe import Overlay
    from arah.region import Region

    st_path = _save_st_donor(
        tmp_path / "m2.safetensors",
        {"w": torch.randn((4, 8), dtype=torch.float32)},
    )
    with open_donor(st_path, budget_bytes=4 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        plan.assign("w", Int8Channel(), why="int8")

        # Non-sequence / string / bytes / non-Claim items in claims MUST raise CompressionError
        # (never raw TypeError).
        for bad_claims in (42, "not-a-seq", b"bytes", [123], {"k": "v"}):
            with pytest.raises(CompressionError):
                plan.overlay(
                    "w",
                    (slice(0, 1), slice(None)),
                    full(0.0, shape=(1, 8)),
                    why="bad claims",
                    claims=bad_claims,  # type: ignore[arg-type]
                )

        # Pre-built Overlay with NO extra kwargs succeeds.
        prebuilt = Overlay(
            region=Region.parse((slice(0, 1), slice(None)), (4, 8)),
            construction=full(1.0, shape=(1, 8)),
            why="prebuilt",
            author="alice",
            op="set",
        )
        plan.overlay("w", prebuilt)
        assert len(plan.overlays_for("w")) == 1

        # Pre-built Overlay with ANY non-default kwarg or construction MUST raise CompressionError.
        sample_claim = exact_claim("c")
        for extra_kwargs in (
            {"construction": full(0.0, shape=(1, 8))},
            {"why": "conflict"},
            {"author": "bob"},
            {"op": "add"},
            {"claims": (sample_claim,)},
            {"basis": Basis.derived},
            {"citation": "paper"},
            {"derivation": "proof"},
        ):
            with pytest.raises(CompressionError):
                plan.overlay("w", prebuilt, **extra_kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# 26. [M3] Preserve exact (hi, lo) split precision on untouched coordinates with overlays
# --------------------------------------------------------------------------------------


def test_m3_exact_split_precision_preserved_with_overlays(tmp_path: Path) -> None:
    from arah._exact import exact_diff_norms, matmul_exact
    from arah.compress.formats import _dequantize_split, pack

    # 1. Int4Group(sym=False, scale_dtype="float32", compute_dtype=None):
    #    Row 0 has huge offset (2**23) + tiny variation so TwoSum(q*scale, zero_point) has
    #    nonzero lo residual in float64! Row 1 is clean zeros (lo == 0).
    w_i4 = torch.zeros((2, 32), dtype=torch.float64)
    w_i4[0] = float(2**30) + torch.linspace(0.0, float(2**-16), 32, dtype=torch.float64)
    w_i4[1] = 0.0
    fmt_i4 = Int4Group(group=32, sym=False, scale_dtype="float32", compute_dtype=None)
    p_i4 = pack(fmt_i4, w_i4)
    hi_chk, lo_chk = _dequantize_split(
        fmt_i4, p_i4["q"], p_i4["scale"], p_i4["zero_point"], (2, 32)
    )
    assert lo_chk is not None
    assert bool((lo_chk[0] != 0).any()), (
        "test setup must trigger nonzero TwoSum lo residual in row 0"
    )
    # Confirm rounded float64 diff disagrees with exact split diff (so this test is non-trivial!).
    rounded_norms_i4 = exact_diff_norms(w_i4, hi_chk)

    st_i4 = _save_st_donor(tmp_path / "m3_i4.safetensors", {"w": w_i4})
    with open_donor(st_i4, budget_bytes=4 * 1024 * 1024) as donor:
        plan_no_ov = CompressionPlan(donor)
        plan_no_ov.assign("w", fmt_i4, why="asym int4")
        cert_no_ov, _ = certify(plan_no_ov)

        plan_ov = CompressionPlan(donor)
        plan_ov.assign("w", fmt_i4, why="asym int4")
        plan_ov.overlay(
            "w",
            (slice(1, 2), slice(None)),
            full(0.0, shape=(1, 32)),
            op="add",
            why="no-op add 0 on row 1",
        )
        cert_ov, _ = certify(plan_ov)

        err_no_ov = cert_no_ov.per_tensor["w"].error
        err_ov = cert_ov.per_tensor["w"].error
        assert err_no_ov.norms != rounded_norms_i4
        assert err_ov.norms == err_no_ov.norms
        assert err_ov.rel_fro == err_no_ov.rel_fro

    # 2. LowRank(factor_dtype="float16", compute_dtype=None) and bfloat16:
    #    Orthogonal rank-2 singular components with singular values 2**28 and 2**-26 give a
    #    54-bit exponent gap (> 53-bit float64 significand) on row 0 so exact U @ V has a
    #    nonzero split residual lo, while row 1 is identically zero!
    inv_s2 = 1.0 / math.sqrt(2.0)
    q0 = torch.tensor([inv_s2, 0.0, inv_s2, 0.0], dtype=torch.float64)
    q1 = torch.tensor([inv_s2, 0.0, -inv_s2, 0.0], dtype=torch.float64)
    p0 = torch.tensor([inv_s2, inv_s2, 0.0, 0.0], dtype=torch.float64)
    p1 = torch.tensor([inv_s2, -inv_s2, 0.0, 0.0], dtype=torch.float64)
    w_lr = (2.0**28) * torch.outer(q0, p0) + (2.0**-26) * torch.outer(q1, p1)

    for fdtype in ("float16", "bfloat16"):
        fmt_lr = LowRank(rank=2, factor_dtype=fdtype, compute_dtype=None)
        p_lr = pack(fmt_lr, w_lr)
        if fdtype == "float16":
            hi_lr, lo_lr = matmul_exact(p_lr["u"], p_lr["v"])
            assert bool((lo_lr[0] != 0).any()), "fp16 LowRank setup must have nonzero lo in row 0"
            rounded_lr = exact_diff_norms(w_lr, hi_lr)
        else:
            rounded_lr = exact_diff_norms(
                w_lr, unpack(fmt_lr, p_lr, TensorSpec((4, 4), torch.float64))
            )
        st_lr = _save_st_donor(tmp_path / f"m3_lr_{fdtype}.safetensors", {"w": w_lr})
        with open_donor(st_lr, budget_bytes=4 * 1024 * 1024) as donor_lr:
            p0_plan = CompressionPlan(donor_lr)
            p0_plan.assign("w", fmt_lr, why="low rank")
            c0, _ = certify(p0_plan)

            p1_plan = CompressionPlan(donor_lr)
            p1_plan.assign("w", fmt_lr, why="low rank")
            p1_plan.overlay(
                "w",
                (slice(1, 2), slice(None)),
                full(0.0, shape=(1, 4)),
                op="add",
                why="no-op add 0 on zero row 1",
            )
            c1, _ = certify(p1_plan)
            assert c0.per_tensor["w"].error.norms != rounded_lr
            assert c1.per_tensor["w"].error.norms == c0.per_tensor["w"].error.norms
            assert c1.per_tensor["w"].error.rel_fro == c0.per_tensor["w"].error.rel_fro


# --------------------------------------------------------------------------------------
# 27. [M4] Strict deserialization invariants (blob specs, excluded_roots, prefix collisions)
# --------------------------------------------------------------------------------------


def test_m4_strict_deserialization_invariants(tmp_path: Path) -> None:
    from arah.compress.artifact import CompiledArtifact

    st_path = _save_st_donor(
        tmp_path / "m4.safetensors",
        {"blk.w": torch.randn((16, 32), dtype=torch.float32)},
    )
    with open_donor(st_path, budget_bytes=4 * 1024 * 1024) as donor:
        adapter = _AuthoredAdapter()
        plan = CompressionPlan(donor)
        plan.assign("blk.w", Int8Channel(), why="int8")
        plan.embed(adapter, "adapter")
        cert, packed = certify(plan)

        # 1. Forging blobs["q"] = float32 [128] (same 512 bytes!) on Int8Channel (16, 32) fails!
        bad_blob = cert.to_json()
        bad_blob["per_tensor"]["blk.w"]["blobs"]["q"]["dtype"] = "float32"
        bad_blob["per_tensor"]["blk.w"]["blobs"]["q"]["shape"] = [128]
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_blob)

        # 2. Non-empty excluded_roots without an "excluded" class entry fails!
        bad_ex_only = cert.to_json()
        bad_ex_only["excluded_roots"] = {"ema": "forged rationale without excluded class"}
        with pytest.raises(CanonicalFormError):
            PartitionCertificate.from_json(bad_ex_only)
        with pytest.raises(CertificateError):
            PartitionCertificate(
                sources=cert.sources,
                excluded_roots={"ema": "forged"},
                classes=cert.classes,
                per_tensor=cert.per_tensor,
                per_module=cert.per_module,
                donor_total_params=cert.donor_total_params,
                accounted_params=cert.accounted_params,
                partition_exact=cert.partition_exact,
                unaccounted=cert.unaccounted,
            )

        # 3. CompiledArtifact.__post_init__ enforces pairwise _prefixes_collide across
        #    embedded_modules AND against certificate.per_tensor keys!
        dest = tmp_path / "m4_art"
        art = write_compiled(plan, cert, dest, packed=packed)
        base_m = art.manifest_to_json()

        # 3a. Two colliding embedded modules: "adapter" and "adapter.sub".
        m_emb_coll = canonical_loads(canonical_dumps(base_m))
        sub_spec = canonical_loads(canonical_dumps(m_emb_coll["embedded_modules"]["adapter"]))
        for pname, tmeta in sub_spec["tensors"].items():
            tmeta["key"] = f"embedded/adapter.sub/{pname}"
        m_emb_coll["embedded_modules"]["adapter.sub"] = sub_spec
        with pytest.raises(CheckpointError):
            CompiledArtifact.manifest_from_json(m_emb_coll, verified="header")

        # 3b. Embedded module prefix "blk" colliding with donor tensor "blk.w".
        m_donor_coll = canonical_loads(canonical_dumps(base_m))
        blk_spec = m_donor_coll["embedded_modules"].pop("adapter")
        for pname, tmeta in blk_spec["tensors"].items():
            tmeta["key"] = f"embedded/blk/{pname}"
        m_donor_coll["embedded_modules"]["blk"] = blk_spec
        with pytest.raises(CheckpointError):
            CompiledArtifact.manifest_from_json(m_donor_coll, verified="header")


# --------------------------------------------------------------------------------------
# 28. [M5] load_packed / load_overlays bool check & dtype/shape validation
# --------------------------------------------------------------------------------------


def test_m5_load_packed_and_load_overlays_hardening(tmp_path: Path) -> None:
    st_path = _save_st_donor(
        tmp_path / "m5.safetensors",
        {"w": torch.randn((8, 16), dtype=torch.float32)},
    )
    with open_donor(st_path, budget_bytes=4 * 1024 * 1024) as donor:
        plan = CompressionPlan(donor)
        plan.assign("w", Int8Channel(), why="int8")
        plan.overlay("w", (slice(0, 1), slice(None)), full(1.0, shape=(1, 16)), why="row 0")
        cert, packed = certify(plan)
        dest = tmp_path / "m5_art"
        art = write_compiled(plan, cert, dest, packed=packed)

        # Non-bool verify_digest rejected with CompressionError (including int 1 / 0!).
        for bad_flag in (1, 0, "true", None):
            with pytest.raises(CompressionError):
                art.load_packed("w", verify_digest=bad_flag)  # type: ignore[arg-type]
            with pytest.raises(CompressionError):
                art.load_overlays("w", verify_digest=bad_flag)  # type: ignore[arg-type]

        # Replace weights.safetensors with wrong dtype/shape for packed/w/q (same key!).
        save_file(
            {
                "packed/w/q": torch.zeros((4, 8), dtype=torch.float32),
                "packed/w/scale": packed["w"]["scale"],
                "overlay/w/0": torch.ones((1, 16), dtype=torch.float32),
            },
            str(dest / WEIGHTS_FILE),
        )
        # Even with verify_digest=False, load_packed MUST reject wrong dtype/shape!
        with pytest.raises(CheckpointError):
            art.load_packed("w", verify_digest=False)


# --------------------------------------------------------------------------------------
# 29. [L1] Reject non-finite individual overlay blocks (even if overwritten by later set)
# --------------------------------------------------------------------------------------


def test_l1_nonfinite_individual_overlay_block_refused(tmp_path: Path) -> None:
    from arah.compress.certificate import overlay_values

    st_path = _save_st_donor(
        tmp_path / "l1.safetensors",
        {"w": torch.randn((4, 8), dtype=torch.float32)},
    )
    with open_donor(st_path, budget_bytes=4 * 1024 * 1024) as donor:
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            plan = CompressionPlan(donor)
            plan.assign("w", Int8Channel(), why="int8")
            # First overlay has non-finite values; second overlay completely overwrites it!
            plan.overlay(
                "w",
                (slice(0, 1), slice(None)),
                full(bad_val, shape=(1, 8)),
                op="set",
                why="poison overlay",
            )
            plan.overlay(
                "w",
                (slice(0, 1), slice(None)),
                full(1.0, shape=(1, 8)),
                op="set",
                why="overwrite poison overlay",
            )
            with pytest.raises(CompressionError) as exc_c:
                certify(plan)
            assert exc_c.value.code == "compress.nonfinite"
            with pytest.raises(CompressionError) as exc_o:
                overlay_values(plan, "w")
            assert exc_o.value.code == "compress.nonfinite"
