"""Tests for arah.donor.open and the Donor handle API."""

from __future__ import annotations

import collections
import errno
import gc
import json
import os
import pickle
import stat
import sys
import threading
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import arah.donor as donor_mod
import arah.donor.handle as handle_mod
from arah import _io, tensor_id
from arah._canonical import canonical_dumps, canonical_loads
from arah.donor import (
    AliasGroup,
    AliasReport,
    Donor,
    DonorExposure,
    RootSummary,
    TensorInfo,
    WalkBudget,
)
from arah.errors import (
    BudgetError,
    DonorDigestError,
    DonorError,
    RegionError,
    ResidentBudgetError,
    UnsafeFormatError,
    UnsupportedPlatformError,
)
from arah.meter import DatasetRef, ExposureLedger, item_digest
from arah.region import Region

from . import fixtures as fx


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.view(torch.uint8) if a.dtype.itemsize == 1 else a,
            b.view(torch.uint8) if b.dtype.itemsize == 1 else b,
        )
    )


def _proc_maps_perms(addr: int) -> str | None:
    """Return the 4-char permission string (e.g. 'r--p') from /proc/self/maps for ``addr``."""
    maps_path = Path("/proc/self/maps")
    if not maps_path.exists():
        return None
    for line in maps_path.read_text().splitlines():
        rng, perms, *_ = line.split()
        lo_s, hi_s = rng.split("-")
        if int(lo_s, 16) <= addr < int(hi_s, 16):
            return perms
    return None


# --------------------------------------------------------------------------- open & lazy I/O


def test_open_reads_no_data_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """open() reads only the streaming hash pass + header, never calls read_bytes/torch.load,
    and does not retain the tensor payload in memory."""
    p = tmp_path / "big.safetensors"
    # 4 MiB float32 payload
    big = torch.arange(1024 * 1024, dtype=torch.float32).reshape(1024, 1024)
    save_file({"big": big}, str(p))
    file_size = p.stat().st_size
    with open(p, "rb") as f:
        header_len = int.from_bytes(f.read(8), "little")

    def forbid(*_a: object, **_k: object) -> Any:
        raise AssertionError("forbidden bulk loader was called")

    monkeypatch.setattr(Path, "read_bytes", forbid)
    monkeypatch.setattr(torch, "load", forbid)

    bytes_read = 0
    real_pread = os.pread

    def counting_pread(fd: int, n: int, offset: int) -> bytes:
        nonlocal bytes_read
        data = real_pread(fd, n, offset)
        bytes_read += len(data)
        return data

    monkeypatch.setattr(os, "pread", counting_pread)

    tracemalloc.start()
    try:
        with donor_mod.open(p, budget_bytes=8 * 1024 * 1024) as d:
            _cur, peak = tracemalloc.get_traced_memory()
            assert d.format == "safetensors"
            assert d.loader == "safetensors"
            assert d.pinned is False
            assert d.resident_bytes() == 0
            assert d.names() == ("big",)
            assert d.digest == _io.file_sha256(p)
    finally:
        tracemalloc.stop()

    # Exact hash pass (file_size) + 8-byte length + header_len (plus at most 4 KiB header peek).
    assert bytes_read <= file_size + 8 + header_len + 4096
    # Peak Python memory stays well below the 4 MiB tensor payload (1 MiB hash chunk + overhead).
    assert peak < 2 * 1024 * 1024


def test_digest_mismatch_raises_before_views(tmp_path: Path) -> None:
    p = tmp_path / "m.safetensors"
    save_file({"w": torch.arange(8, dtype=torch.float32)}, str(p))
    real_sha = _io.file_sha256(p)
    wrong = "0" * 64 if real_sha != "0" * 64 else "f" * 64

    with pytest.raises(DonorDigestError) as ei:
        donor_mod.open(p, digest=wrong, budget_bytes=1024)
    assert ei.value.code == "donor.digest"
    assert isinstance(ei.value, DonorError)

    with donor_mod.open(p, digest=None, budget_bytes=1024) as unpinned:
        assert unpinned.pinned is False
        pin = unpinned.pin()
        assert pin == real_sha

    with donor_mod.open(p, digest=pin, budget_bytes=1024) as pinned:
        assert pinned.pinned is True
        assert pinned.digest == real_sha


# --------------------------------------------------------------------------- resident budget


def test_resident_budget_refuses_and_releases(tmp_path: Path) -> None:
    p = tmp_path / "pair.safetensors"
    a_ref = torch.arange(256, dtype=torch.float32).reshape(16, 16)  # 1024 B
    b_ref = torch.arange(256, 512, dtype=torch.float32).reshape(16, 16)  # 1024 B
    save_file({"a": a_ref, "b": b_ref}, str(p))

    with donor_mod.open(p, budget_bytes=1536) as d:
        va = d.view("a")
        assert _same(va, a_ref)
        assert d.resident_bytes() == 1024

        # Verify OS kernel mapping is strictly read-only & private (r--p) on Linux.
        perms = _proc_maps_perms(va.data_ptr())
        if perms is not None:
            assert perms == "r--p"

        # Viewing B while A is live exceeds 1536 bytes.
        with pytest.raises(ResidentBudgetError) as ei:
            d.view("b")
        assert ei.value.code == "donor.resident_budget"
        assert isinstance(ei.value, BudgetError)
        assert isinstance(ei.value, DonorError)
        msg = str(ei.value)
        assert "1024" in msg
        assert "1536" in msg

        # Slicing va and dropping va MUST keep the mapping alive and budget charged (no SIGSEGV!).
        sub = va[0]
        del va
        gc.collect()
        assert d.resident_bytes() == 1024
        assert _same(sub, a_ref[0])

        # Once all views of A are dropped, resident bytes return to 0 and B succeeds.
        del sub
        gc.collect()
        assert d.resident_bytes() == 0

        vb = d.view("b")
        assert _same(vb, b_ref)
        assert d.resident_bytes() == 1024
        del vb
        gc.collect()
        assert d.resident_bytes() == 0

        # materialize() is also charged, owned, contiguous, writable, and released on GC.
        ma = d.materialize("a")
        assert ma.is_contiguous()
        assert d.resident_bytes() == 1024
        ma[0, 0] = -999.0  # owned writable copy (would SIGSEGV on PROT_READ mmap)
        assert ma[0, 0].item() == -999.0
        with pytest.raises(ResidentBudgetError):
            d.materialize("b")
        del ma
        gc.collect()
        assert d.resident_bytes() == 0
        # Original file untouched.
        assert _same(d.view("a"), a_ref)


# --------------------------------------------------------------------------- shards & index


def test_shards_one_namespace(tmp_path: Path) -> None:
    t1 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    t2 = torch.arange(10, dtype=torch.int64).reshape(2, 5)
    t3 = torch.ones(4, dtype=torch.float16)

    s1 = tmp_path / "model-00001-of-00002.safetensors"
    s2 = tmp_path / "model-00002-of-00002.safetensors"
    save_file({"layer1.weight": t1, "layer1.bias": t3}, str(s1))
    save_file({"layer2.weight": t2}, str(s2))

    # Explicit sequence in reversed order vs sorted order gives identical digest & files order.
    with (
        donor_mod.open([s2, s1], budget_bytes=4096) as d_rev,
        donor_mod.open([s1, s2], budget_bytes=4096) as d_fwd,
    ):
        assert d_rev.digest == d_fwd.digest
        assert d_rev.files == d_fwd.files == (s1.resolve(), s2.resolve())
        assert d_rev.names() == ("layer1.bias", "layer1.weight", "layer2.weight")
        assert _same(d_rev.view("layer1.weight"), t1)
        assert _same(d_rev.view("layer2.weight"), t2)
        assert _same(d_rev.view("layer1.bias"), t3)
        seq_digest = d_fwd.digest

    # Safetensors index JSON yields the exact same namespace and digest.
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(
        json.dumps(
            {
                "metadata": {"total_size": 136},
                "weight_map": {
                    "layer2.weight": s2.name,
                    "layer1.weight": s1.name,
                    "layer1.bias": s1.name,
                },
            }
        )
    )
    with donor_mod.open(idx, digest=seq_digest, budget_bytes=4096) as d_idx:
        assert d_idx.pinned is True
        assert d_idx.digest == seq_digest
        assert d_idx.names() == ("layer1.bias", "layer1.weight", "layer2.weight")
        assert _same(d_idx.view("layer1.weight"), t1)
        assert _same(d_idx.view("layer2.weight"), t2)

    # Path traversal and bad shard names in index.json are rejected.
    for bad_shard in (
        "../escape.safetensors",
        "sub/model.safetensors",
        "/etc/passwd.safetensors",
        "a..b.safetensors",
        "not_st.bin",
    ):
        bad_idx = tmp_path / "bad.safetensors.index.json"
        bad_idx.write_text(json.dumps({"weight_map": {"w": bad_shard}}))
        with pytest.raises(DonorError) as ei:
            donor_mod.open(bad_idx, budget_bytes=4096)
        assert ei.value.code == "donor.invalid"

    # Duplicate tensor across shards is rejected.
    s_dup = tmp_path / "dup.safetensors"
    save_file({"layer1.weight": t1}, str(s_dup))
    with pytest.raises(DonorError) as ei:
        donor_mod.open([s1, s_dup], budget_bytes=4096)
    assert ei.value.code == "donor.invalid"

    # Index listing a missing tensor or omitting a shard tensor is rejected.
    missing_idx = tmp_path / "missing.safetensors.index.json"
    missing_idx.write_text(json.dumps({"weight_map": {"layer1.weight": s1.name, "ghost": s1.name}}))
    with pytest.raises(DonorError) as ei:
        donor_mod.open(missing_idx, budget_bytes=4096)
    assert ei.value.code == "donor.invalid"

    unlisted_idx = tmp_path / "unlisted.safetensors.index.json"
    unlisted_idx.write_text(json.dumps({"weight_map": {"layer1.weight": s1.name}}))
    with pytest.raises(DonorError) as ei:
        donor_mod.open(unlisted_idx, budget_bytes=4096)
    assert ei.value.code == "donor.invalid"


def test_symlinks_and_fifos_refused(tmp_path: Path) -> None:
    real = tmp_path / "real.safetensors"
    save_file({"w": torch.zeros(4)}, str(real))

    link = tmp_path / "link.safetensors"
    link.symlink_to(real)
    with pytest.raises(DonorError) as ei:
        donor_mod.open(link, budget_bytes=1024)
    assert ei.value.code == "donor.unsafe_path"

    # Symlinked shard referenced by index.json is also refused.
    idx = tmp_path / "sym.safetensors.index.json"
    idx.write_text(json.dumps({"weight_map": {"w": link.name}}))
    with pytest.raises(DonorError) as ei:
        donor_mod.open(idx, budget_bytes=1024)
    assert ei.value.code == "donor.unsafe_path"

    # FIFO does not hang (O_NONBLOCK) and is refused by S_ISREG.
    fifo = tmp_path / "pipe.safetensors"
    os.mkfifo(fifo)
    with pytest.raises(DonorError) as ei:
        donor_mod.open(fifo, budget_bytes=1024)
    assert ei.value.code == "donor.invalid"

    # Directory is refused.
    with pytest.raises(DonorError) as ei:
        donor_mod.open(tmp_path, budget_bytes=1024)
    assert ei.value.code == "donor.invalid"


# --------------------------------------------------------------------------- aliases


def test_aliases_shared_storage_and_content(tmp_path: Path) -> None:
    """Tied Linear weights (shared_storage), independent equal copy with unrelated names
    (equal_content), and triple overlap without double-counting params_saved."""
    g = torch.Generator().manual_seed(42)
    tied = torch.randn(8, 6, generator=g)  # 48 params
    indep = torch.randn(5, 4, generator=g)  # 20 params
    unique = torch.randn(5, 4, generator=g)  # same shape, different content

    # Three-way: shared storage (emb, lm_head) PLUS independent equal copy (zzz_copy).
    # Two-way independent equal copy with deliberately unrelated names: alpha_foo vs zebra_bar.
    sd = collections.OrderedDict(
        [
            ("emb.weight", tied),
            ("lm_head.weight", tied),
            ("zzz_copy", tied.clone()),
            ("alpha_foo", indep),
            ("zebra_bar", indep.clone()),
            ("distinct_same_shape", unique),
        ]
    )
    ckpt = tmp_path / "tied.pt"
    torch.save(sd, ckpt)

    with donor_mod.open(ckpt, budget_bytes=4096) as d:
        report = d.aliases()
        assert isinstance(report, AliasReport)
        assert d.resident_bytes() == 0

        by_kind = {(g.kind, g.members): g for g in report.groups}
        assert ("shared_storage", ("emb.weight", "lm_head.weight")) in by_kind
        g_shared = by_kind[("shared_storage", ("emb.weight", "lm_head.weight"))]
        assert g_shared == AliasGroup(
            canonical="emb.weight",
            members=("emb.weight", "lm_head.weight"),
            kind="shared_storage",
            params_saved=48,
        )

        # Triple overlap: zzz_copy is paired with canonical representative emb.weight ONLY
        # (not lm_head.weight), so 48 + 48 = 96 == (3 - 1) * 48 (zero double-counting!).
        assert ("equal_content", ("emb.weight", "zzz_copy")) in by_kind
        g_triple = by_kind[("equal_content", ("emb.weight", "zzz_copy"))]
        assert g_triple.params_saved == 48

        # Unrelated names alpha_foo vs zebra_bar detected purely by content digest + bytes.
        assert ("equal_content", ("alpha_foo", "zebra_bar")) in by_kind
        g_content = by_kind[("equal_content", ("alpha_foo", "zebra_bar"))]
        assert g_content == AliasGroup(
            canonical="alpha_foo",
            members=("alpha_foo", "zebra_bar"),
            kind="equal_content",
            params_saved=20,
        )

        assert len(report.groups) == 3
        assert report.total_params_saved == 48 + 48 + 20

    # Tight budget: two 1024-byte equal-content tensors in safetensors under a 1536-byte
    # budget (each fits alone, both together exceed budget) still confirm via chunked reads.
    st_path = tmp_path / "tight_aliases.safetensors"
    big = torch.arange(256, dtype=torch.float32).reshape(16, 16)  # 1024 B
    save_file({"p_one": big, "q_two": big.clone()}, str(st_path))
    with donor_mod.open(st_path, budget_bytes=1536) as d_tight:
        rep = d_tight.aliases()
        assert len(rep.groups) == 1
        assert rep.groups[0] == AliasGroup(
            canonical="p_one",
            members=("p_one", "q_two"),
            kind="equal_content",
            params_saved=256,
        )
        assert rep.total_params_saved == 256
        assert d_tight.resident_bytes() == 0


# --------------------------------------------------------------------------- roots & scoping


def test_roots_lists_ema_and_optimizer(tmp_path: Path) -> None:
    ckpt = tmp_path / "train.ckpt"
    obj: dict[str, Any] = {
        "epoch": 5,
        "state_dict": collections.OrderedDict(
            [
                ("block.weight", torch.randn(4, 3)),  # 12 params, 48 B
                ("block.bias", torch.zeros(4)),  # 4 params, 16 B
            ]
        ),
        "ema": collections.OrderedDict(
            [
                ("block.weight", torch.randn(4, 3)),  # 12 params, 48 B
                ("block.bias", torch.zeros(4)),  # 4 params, 16 B
            ]
        ),
        "optimizer_states": [
            {
                "state": {0: {"exp_avg": torch.ones(4, 3), "exp_avg_sq": torch.ones(4, 3)}},
            }
        ],
        "hyper_parameters": fx.HyperParams(width=4, lr=1e-3, name="demo"),
    }
    torch.save(obj, ckpt)

    with donor_mod.open(ckpt, budget_bytes=4096) as d:
        roots = d.roots()
        assert set(roots) == {"ema", "optimizer_states", "state_dict"}
        assert roots["state_dict"] == RootSummary("state_dict", tensors=2, params=16, nbytes=64)
        assert roots["ema"] == RootSummary("ema", tensors=2, params=16, nbytes=64)
        assert roots["optimizer_states"] == RootSummary(
            "optimizer_states", tensors=2, params=24, nbytes=96
        )
        assert f"{fx.HyperParams.__module__}.HyperParams" in d.opaque
        assert d.unaccounted == ()

    # Scoping to root="state_dict" strips "state_dict." while roots() still reports all subtrees.
    with donor_mod.open(ckpt, budget_bytes=4096, root="state_dict") as d_sd:
        assert d_sd.root == "state_dict"
        assert d_sd.names() == ("block.bias", "block.weight")
        assert d_sd.names("*.weight") == ("block.weight",)
        info = d_sd.info("block.weight")
        assert isinstance(info, TensorInfo)
        assert info.name == "block.weight"
        assert _same(d_sd.view("block.weight"), obj["state_dict"]["block.weight"])
        assert set(d_sd.roots()) == {"ema", "optimizer_states", "state_dict"}

        # Missing name gives close suggestions.
        with pytest.raises(DonorError) as ei:
            d_sd.info("block.weigh")
        assert ei.value.code == "donor.not_found"
        assert "block.weight" in str(ei.value)

    # Unknown root raises donor.not_found.
    with pytest.raises(DonorError) as ei:
        donor_mod.open(ckpt, budget_bytes=4096, root="no_such_root")
    assert ei.value.code == "donor.not_found"


# --------------------------------------------------------------------------- DonorExposure


def test_exposure_claimed_none_requires_evidence() -> None:
    default = DonorExposure()
    assert default.exposed == "unknown"
    assert default.training_cutoff is None
    assert default.claimed_sources == ()
    assert default.evidence is None
    assert DonorExposure.from_json(default.to_json()) == default

    with pytest.raises(DonorError) as ei:
        DonorExposure(exposed="claimed-none")
    assert ei.value.code == "donor.exposure"

    with pytest.raises(DonorError) as ei:
        DonorExposure(exposed="claimed-none", evidence="   ")
    assert ei.value.code == "donor.exposure"

    valid = DonorExposure(
        exposed="claimed-none",
        training_cutoff="2025-06-01",
        claimed_sources=("FineWeb-2025", "SyntheticMath"),
        evidence="Model card section 3.2 cutoff audit",
    )
    j = valid.to_json()
    assert canonical_loads(canonical_dumps(j)) == j
    assert DonorExposure.from_json(j) == valid

    # Bad dates, types, extra/missing keys all rejected strictly.
    for bad_date in ("2025-02-30", "2025/06/01", "not-a-date", "2025-6-1"):
        with pytest.raises(DonorError) as ei:
            DonorExposure(training_cutoff=bad_date)
        assert ei.value.code == "donor.exposure"

    with pytest.raises(DonorError):
        DonorExposure.from_json({**j, "extra": 1})
    with pytest.raises(DonorError):
        DonorExposure.from_json({"exposed": "unknown"})
    with pytest.raises(DonorError):
        DonorExposure.from_json({**j, "claimed_sources": "not-a-list"})
    with pytest.raises(DonorError):
        DonorExposure.from_json({**j, "evidence": 123})
    with pytest.raises(DonorError):
        DonorExposure(claimed_sources=("",))

    # Structural compatibility with arah.meter.ExposureLedger.
    ledger = ExposureLedger()
    ids = [item_digest(b"item-1")]
    ref = DatasetRef.of("eval_panel", "evaluation", ids)
    ledger.register(ref, ids)
    label = ledger.label(ref, valid, earliest_item_date="2025-07-01")
    assert label.label == "session-unverified"  # in-memory ledger, validated donor_exposure


# --------------------------------------------------------------------------- file changed


def test_file_replaced_after_open_raises(tmp_path: Path) -> None:
    p = tmp_path / "donor.safetensors"
    save_file({"w": torch.ones(4, dtype=torch.float32)}, str(p))

    # Case 1: atomic replace with a different file (different inode).
    with donor_mod.open(p, budget_bytes=4096) as d:
        assert _same(d.view("w"), torch.ones(4))
        tmp = tmp_path / "replacement.safetensors"
        save_file({"w": torch.full((4,), 2.0, dtype=torch.float32)}, str(tmp))
        os.replace(tmp, p)

        with pytest.raises(DonorError) as ei:
            d.view("w")
        assert ei.value.code == "donor.changed"
        with pytest.raises(DonorError) as ei2:
            d.materialize("w")
        assert ei2.value.code == "donor.changed"

    # Case 2: in-place truncation.
    with donor_mod.open(p, budget_bytes=4096) as d:
        os.truncate(p, 0)
        with pytest.raises(DonorError) as ei:
            d.view("w")
        assert ei.value.code == "donor.changed"

    # Case 3: unlink after open.
    save_file({"w": torch.ones(4, dtype=torch.float32)}, str(p))
    with donor_mod.open(p, budget_bytes=4096) as d:
        p.unlink()
        with pytest.raises(DonorError) as ei:
            d.view("w")
        assert ei.value.code == "donor.changed"


# --------------------------------------------------------------------------- views, empty, region


def test_view_noncontiguous_and_empty_and_region_slice(tmp_path: Path) -> None:
    sd = fx.shared_state_dict()
    sd["empty_2d"] = torch.empty((0, 4), dtype=torch.float32)
    sd["empty_1d"] = torch.empty((0,), dtype=torch.int8)
    ckpt = tmp_path / "varied.pt"
    torch.save(sd, ckpt)

    with donor_mod.open(ckpt, budget_bytes=64 * 1024) as d:
        for name, ref in sd.items():
            v = d.view(name)
            m = d.materialize(name)
            assert _same(v, ref), name
            assert _same(m, ref), name
            assert m.is_contiguous(), name
            assert tensor_id.digest(v) == tensor_id.digest(ref), name
            del v, m
        gc.collect()
        assert d.resident_bytes() == 0

        # Region slices on contiguous, transposed, strided, and zero-stride tensors.
        for name in ("base", "transposed", "cols", "expanded"):
            ref = sd[name]
            r_slice = Region.parse((slice(0, 2), slice(0, None, 2)), ref.shape)
            v_slice = d.view(name, region=r_slice)
            m_slice = d.materialize(name, region=r_slice)
            expected_slice = ref[r_slice.apply(ref)]
            assert _same(v_slice, expected_slice)
            assert _same(m_slice, expected_slice)
            # Pure-slice view must remain PROT_READ mmap-backed.
            perms = _proc_maps_perms(v_slice.data_ptr())
            if perms is not None:
                assert perms == "r--p"
            del v_slice, m_slice

            # Raw Python key: integer index (becomes size-1 Index, still zero-copy PROT_READ!).
            v_row = d.view(name, region=(1, slice(None)))
            r_row = Region.parse((1, slice(None)), ref.shape)
            assert _same(v_row, ref[r_row.apply(ref)])
            perms_row = _proc_maps_perms(v_row.data_ptr())
            if perms_row is not None:
                assert perms_row == "r--p"
            del v_row

            # Empty slice region.
            v_empty = d.view(name, region=(slice(1, 1), slice(None)))
            assert v_empty.numel() == 0
            assert v_empty.shape == (0, ref.shape[1])
            del v_empty

        # Non-uniform fancy Index region on base (shape 4x6) and transposed (shape 6x4).
        fancy = ([0, 1, 3], [0, 2, 5])
        r_fancy = Region.parse(fancy, sd["base"].shape)
        assert _same(d.view("base", region=fancy), sd["base"][r_fancy.apply(sd["base"])])
        assert _same(d.materialize("base", region=fancy), sd["base"][r_fancy.apply(sd["base"])])

        # Out-of-bounds region raises RegionError.
        with pytest.raises(RegionError):
            d.view("base", region=(10, slice(None)))

        # 0-dim scalar with empty tuple region.
        assert _same(d.view("f64_scalar", region=()), sd["f64_scalar"])

    # Tight budget: pure-slice Region on a large safetensors tensor only charges the slice extent.
    big_p = tmp_path / "big_slice.safetensors"
    big = torch.arange(1024 * 16, dtype=torch.float32).reshape(1024, 16)  # 64 KiB
    save_file({"w": big}, str(big_p))
    with donor_mod.open(big_p, budget_bytes=2048) as d_small:
        with pytest.raises(ResidentBudgetError):
            d_small.view("w")
        sl = d_small.view("w", region=(slice(10, 14), slice(None)))  # 4 * 16 * 4 = 256 B
        assert _same(sl, big[10:14])
        assert d_small.resident_bytes() == 256
        del sl
        gc.collect()
        assert d_small.resident_bytes() == 0


# --------------------------------------------------------------------------- TorchScript


class _TwoLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(4, 3)
        self.l2 = nn.Linear(3, 2)
        self.scale = torch.tensor([1.5, 2.5])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l2(torch.relu(self.l1(x))) * self.scale


def test_torchscript_donor_open_and_view(tmp_path: Path) -> None:
    torch.manual_seed(7)
    mod = _TwoLayer()
    ts_path = tmp_path / "model.ts"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        scripted = torch.jit.script(mod)
        torch.jit.save(scripted, str(ts_path))

    b"a".decode("cp437")  # warm up stdlib codec cache before hooking __import__
    calls: list[str] = []
    with fx.tripwires(calls), donor_mod.open(ts_path, budget_bytes=64 * 1024) as d:
        assert d.format == "torchscript"
        assert d.loader == "torchscript"
        assert d.unaccounted == ()
        for pname, param in mod.named_parameters():
            assert pname in d.names()
            assert _same(d.view(pname), param.detach())
            assert _same(d.materialize(pname), param.detach())
    assert calls == []

    # Explicit loader="torchscript" succeeds on TorchScript and refuses plain pickle_zip.
    with donor_mod.open(ts_path, budget_bytes=64 * 1024, loader="torchscript") as d_ts:
        assert d_ts.format == "torchscript"

    plain_zip = tmp_path / "plain.pt"
    torch.save({"w": torch.zeros(2)}, plain_zip)
    with pytest.raises(DonorError) as ei:
        donor_mod.open(plain_zip, budget_bytes=4096, loader="torchscript")
    assert ei.value.code == "donor.invalid"


# --------------------------------------------------------------------------- close & lifecycle


def test_close_refuses_further_reads(tmp_path: Path) -> None:
    p = tmp_path / "c.safetensors"
    save_file({"w": torch.arange(4, dtype=torch.float32)}, str(p))

    d = donor_mod.open(p, budget_bytes=4096)
    held_fd = d._file_entries[0].fd
    assert stat.S_ISREG(os.fstat(held_fd).st_mode)

    d.close()
    d.close()  # idempotent
    with pytest.raises(OSError, match="Bad file descriptor") as os_ei:
        os.fstat(held_fd)
    assert os_ei.value.errno == errno.EBADF

    # Every read/query method refuses with donor.closed.
    for call in (
        lambda: d.names(),
        lambda: d.info("w"),
        lambda: d.roots(),
        lambda: d.view("w"),
        lambda: d.materialize("w"),
        lambda: list(d.iter_tensors()),
        lambda: d.aliases(),
        lambda: d.manifest(),
        lambda: d.pin(),
        lambda: d.__enter__(),
    ):
        with pytest.raises(DonorError) as ei:
            call()
        assert ei.value.code == "donor.closed"

    # resident_bytes() remains safe to inspect after close.
    assert d.resident_bytes() == 0

    # Context-manager exit closes held fds.
    with donor_mod.open(p, budget_bytes=4096) as d2:
        fd2 = d2._file_entries[0].fd
        assert stat.S_ISREG(os.fstat(fd2).st_mode)
    with pytest.raises(OSError, match="Bad file descriptor") as os_ei2:
        os.fstat(fd2)
    assert os_ei2.value.errno == errno.EBADF

    # GC finalizer closes fds even if close() was forgotten.
    d3 = donor_mod.open(p, budget_bytes=4096)
    fd3 = d3._file_entries[0].fd
    del d3
    gc.collect()
    with pytest.raises(OSError, match="Bad file descriptor") as os_ei3:
        os.fstat(fd3)
    assert os_ei3.value.errno == errno.EBADF


# --------------------------------------------------------------------------- iter & manifest


def test_iter_tensors_bounds_memory_and_max_bytes(tmp_path: Path) -> None:
    p = tmp_path / "many.safetensors"
    tensors = {f"t{i}": torch.full((256,), float(i), dtype=torch.float32) for i in range(4)}
    save_file(tensors, str(p))  # each is 1024 B

    # Budget fits 1 tensor (1536 B): iterating while dropping ref keeps peak bounded.
    with donor_mod.open(p, budget_bytes=1536) as d:
        it = d.iter_tensors()
        seen: list[str] = []
        while True:
            try:
                name, t = next(it)
            except StopIteration:
                break
            seen.append(name)
            assert _same(t, tensors[name])
            assert d.resident_bytes() == 1024
            del t
            gc.collect()
            assert d.resident_bytes() == 0
        assert seen == ["t0", "t1", "t2", "t3"]

        # max_bytes tighter than tensor size refuses with ResidentBudgetError.
        with pytest.raises(ResidentBudgetError):
            next(d.iter_tensors(max_bytes=512))

        # Explicit subset works when dropping ref; string argument is refused.
        sub_names: list[str] = []
        for n, t in d.iter_tensors(["t2", "t0"], max_bytes=2048):
            sub_names.append(n)
            del t
        assert sub_names == ["t2", "t0"]
        with pytest.raises(DonorError) as ei:
            d.iter_tensors("t0")
        assert ei.value.code == "donor.invalid"


def test_manifest_canonical_json_and_unsafe_formats(tmp_path: Path) -> None:
    p = tmp_path / "m.safetensors"
    save_file({"a.w": torch.zeros(3, 4), "b.v": torch.ones(2, dtype=torch.int16)}, str(p))
    exp = DonorExposure(
        exposed="claimed-none",
        training_cutoff="2025-01-15",
        claimed_sources=("PubData",),
        evidence="datasheet v1",
    )
    with donor_mod.open(p, budget_bytes=4096, exposure=exp) as d:
        m = d.manifest()
        encoded = canonical_dumps(m)
        assert canonical_loads(encoded) == m
        assert m["format"] == "safetensors"
        assert m["loader"] == "safetensors"
        assert m["digest"] == d.digest
        assert m["pinned"] is False
        assert m["tensors"] == 2
        assert m["params"] == 14
        assert m["nbytes"] == 3 * 4 * 4 + 2 * 2
        assert m["unaccounted"] == []
        assert m["opaque"] == []
        assert m["exposure"] == exp.to_json()
        assert set(m["roots"]) == {"a", "b"}
        assert len(m["files"]) == 1
        assert m["files"][0]["name"] == "m.safetensors"
        assert "Donor(" in repr(d)

    # Legacy tar and raw pickle are refused with UnsafeFormatError.
    tar_p = tmp_path / "legacy.tar"
    fx.legacy_tar(tar_p)
    with pytest.raises(UnsafeFormatError) as ei:
        donor_mod.open(tar_p, budget_bytes=4096)
    assert ei.value.code == "donor.unsafe_format"

    raw_pkl = tmp_path / "raw.pt"
    raw_pkl.write_bytes(pickle.dumps({"a": 1}, protocol=2))
    with pytest.raises(UnsafeFormatError) as ei:
        donor_mod.open(raw_pkl, budget_bytes=4096)
    assert ei.value.code == "donor.unsafe_format"

    # Hostile pickle inside a torch zip never executes code.
    sentinel = tmp_path / "SENTINEL"
    hostile_zip = tmp_path / "hostile.pt"
    fx.raw_zip(hostile_zip, [fx.RawEntry("archive/data.pkl", fx.system_call(sentinel))])
    b"a".decode("cp437")  # warm up stdlib codec cache before hooking __import__
    calls: list[str] = []
    with fx.tripwires(calls), donor_mod.open(hostile_zip, budget_bytes=4096) as d_h:
        assert "posix.system" in d_h.opaque
        assert d_h.names() == ()
    assert not sentinel.exists()
    assert calls == []

    # Custom WalkBudget is forwarded to the underlying format reader.
    with pytest.raises(UnsafeFormatError) as ei_wb:
        donor_mod.open(p, budget_bytes=4096, walk_budget=WalkBudget(max_alloc_units=1))
    assert ei_wb.value.code == "donor.budget"

    # Non-little-endian host check.
    assert isinstance(Donor, type)
    assert sys.byteorder == "little"


def test_non_page_aligned_offset_beyond_first_page(tmp_path: Path) -> None:
    """Tensors past byte 4096 at non-page-aligned offsets map cleanly via page_offset + delta."""
    pad = torch.arange(1500, dtype=torch.float32)  # 6000 B (past 4096, not page-aligned)
    second = torch.arange(200, dtype=torch.float32).reshape(20, 10) + 1000.0
    p = tmp_path / "paged.safetensors"
    save_file({"a_pad": pad, "z_second": second}, str(p))

    with donor_mod.open(p, budget_bytes=64 * 1024) as d:
        info_s = d.info("z_second")
        assert info_s.offset > 4096
        assert info_s.offset % 4096 != 0
        v = d.view("z_second")
        assert _same(v, second)
        assert _same(d.view("z_second", region=(slice(5, 15), slice(2, 8))), second[5:15, 2:8])
        assert _same(d.materialize("z_second"), second)
        del v


def test_aliases_byte_confirmation_rejects_hash_collision_and_cross_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Equal-content aliases require streaming byte confirmation (never trusting digest alone),
    work across safetensors shards, and distinguish same-storage transposed views."""
    # Cross-shard equal content + distinct same-shape tensor.
    w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    w_diff = w + 1.0
    s1 = tmp_path / "s1.safetensors"
    s2 = tmp_path / "s2.safetensors"
    save_file({"x_left": w, "diff_a": w.clone()}, str(s1))
    save_file({"y_right": w.clone(), "diff_b": w_diff}, str(s2))

    with donor_mod.open([s1, s2], budget_bytes=4096) as d:
        # Force a fake hash collision across all tensors: byte confirmation must still
        # separate diff_b from {diff_a, x_left, y_right}!
        monkeypatch.setattr(tensor_id, "digest", lambda _t: "a" * 64)
        rep = d.aliases()
        assert len(rep.groups) == 1
        assert rep.groups[0] == AliasGroup(
            canonical="diff_a",
            members=("diff_a", "x_left", "y_right"),
            kind="equal_content",
            params_saved=32,
        )
        assert rep.total_params_saved == 32

    # Symmetric matrix + its transpose share storage with different strides -> equal_content.
    monkeypatch.undo()
    sym = torch.tensor([[1.0, 2.0], [2.0, 3.0]])
    ckpt = tmp_path / "sym.pt"
    torch.save({"m": sym, "m_t": sym.t()}, ckpt)
    with donor_mod.open(ckpt, budget_bytes=4096) as d_sym:
        rep_sym = d_sym.aliases()
        assert len(rep_sym.groups) == 1
        assert rep_sym.groups[0] == AliasGroup(
            canonical="m",
            members=("m", "m_t"),
            kind="equal_content",
            params_saved=4,
        )


def test_unaccounted_propagated_and_argument_validation(tmp_path: Path) -> None:
    """Unaccounted archive storages propagate to Donor.unaccounted and manifest();
    bad arguments and zero budget behave strictly."""
    entries = fx.minimal_archive()
    entries.append(fx.RawEntry("archive/data/99", b"\x00" * 16))
    zp = tmp_path / "unacc.pt"
    fx.raw_zip(zp, entries)

    with donor_mod.open(zp, budget_bytes=0) as d:
        assert d.unaccounted == ("storage:data/99",)
        assert d.manifest()["unaccounted"] == ["storage:data/99"]
        assert d.names() == ("w",)
        # budget_bytes=0 refuses non-empty view.
        with pytest.raises(ResidentBudgetError):
            d.view("w")

    # Strict argument validation on open() and dataclasses.
    for bad_kwargs in (
        {"budget_bytes": -1},
        {"budget_bytes": True},
        {"budget_bytes": 1024, "loader": "unknown"},
        {"budget_bytes": 1024, "exposure": "bad"},
        {"budget_bytes": 1024, "walk_budget": "bad"},
        {"budget_bytes": 1024, "root": ""},
        {"budget_bytes": 1024, "digest": 123},
    ):
        with pytest.raises(DonorError):
            donor_mod.open(zp, **bad_kwargs)  # type: ignore[arg-type]

    with pytest.raises(DonorError) as ei:
        donor_mod.open([], budget_bytes=1024)
    assert ei.value.code == "donor.invalid"

    with pytest.raises(DonorError) as ei2:
        donor_mod.open(tmp_path / "missing.safetensors", budget_bytes=1024)
    assert ei2.value.code == "donor.not_found"

    with pytest.raises(DonorError):
        AliasGroup(canonical="b", members=("a", "b"), kind="shared_storage", params_saved=1)
    with pytest.raises(DonorError):
        AliasGroup(canonical="a", members=("b", "a"), kind="shared_storage", params_saved=1)
    with pytest.raises(DonorError):
        AliasReport(
            groups=(AliasGroup("a", ("a", "b"), "shared_storage", 4),),
            total_params_saved=99,
        )
    with pytest.raises(DonorError):
        RootSummary(name="r", tensors=True, params=0, nbytes=0)
    with pytest.raises(DonorError):
        RootSummary(name=123, tensors=0, params=0, nbytes=0)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- regression tests


def test_bare_tensor_checkpoint_and_empty_or_leading_dot_names(tmp_path: Path) -> None:
    """H1: bare torch.save(tensor, p) and safetensors with '' / '.weight' work end-to-end."""
    bare_t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    bare_p = tmp_path / "bare.pt"
    torch.save(bare_t, bare_p)

    with donor_mod.open(bare_p, budget_bytes=4096) as d:
        assert d.names() == ("",)
        assert d.roots() == {"": RootSummary(name="", tensors=1, params=12, nbytes=48)}
        assert d.info("").shape == (3, 4)
        assert _same(d.view(""), bare_t)
        assert _same(d.materialize(""), bare_t)
        assert d.aliases() == AliasReport(groups=(), total_params_saved=0)
        m = d.manifest()
        assert canonical_loads(canonical_dumps(m)) == m
        assert m["roots"] == {"": {"tensors": 1, "params": 12, "nbytes": 48}}

    with donor_mod.open(bare_p, budget_bytes=4096, root="") as d_root:
        assert d_root.root == ""
        assert d_root.names() == ("",)
        assert _same(d_root.view(""), bare_t)

    # Safetensors with "", ".weight", ".bias", and "model.weight".
    t_empty = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    t_bias = torch.ones(2, dtype=torch.float32)
    t_model = torch.full((4,), 7.0, dtype=torch.float32)
    st_p = tmp_path / "dots.safetensors"
    save_file(
        {
            "": t_empty,
            ".weight": t_empty.clone(),
            ".bias": t_bias,
            "model.weight": t_model,
        },
        str(st_p),
    )

    with donor_mod.open(st_p, budget_bytes=4096) as d_st:
        assert d_st.names() == ("", ".bias", ".weight", "model.weight")
        assert d_st.roots() == {
            "": RootSummary(name="", tensors=3, params=14, nbytes=56),
            "model": RootSummary(name="model", tensors=1, params=4, nbytes=16),
        }
        assert _same(d_st.view(""), t_empty)
        assert _same(d_st.view(".weight"), t_empty)
        assert _same(d_st.materialize(""), t_empty)
        assert _same(d_st.materialize(".weight"), t_empty)
        rep = d_st.aliases()
        assert rep.groups == (
            AliasGroup(canonical="", members=("", ".weight"), kind="equal_content", params_saved=6),
        )
        assert rep.total_params_saved == 6
        m = d_st.manifest()
        assert canonical_loads(canonical_dumps(m)) == m
        assert set(m["roots"]) == {"", "model"}

    # Scoping to root="" strips leading "." and keeps bare "".
    with donor_mod.open(st_p, budget_bytes=4096, root="") as d_empty_root:
        assert d_empty_root.root == ""
        assert d_empty_root.names() == ("", "bias", "weight")
        assert _same(d_empty_root.view(""), t_empty)
        assert _same(d_empty_root.view("weight"), t_empty)
        assert _same(d_empty_root.view("bias"), t_bias)
        rep_scoped = d_empty_root.aliases()
        assert rep_scoped.groups == (
            AliasGroup(canonical="", members=("", "weight"), kind="equal_content", params_saved=6),
        )

    # Scoping to root="model" excludes empty-root tensors cleanly.
    with donor_mod.open(st_p, budget_bytes=4096, root="model") as d_model_root:
        assert d_model_root.names() == ("weight",)
        assert _same(d_model_root.view("weight"), t_model)

    # Ambiguous scoping when both "" and "." exist under root="".
    ambig_p = tmp_path / "ambig.safetensors"
    save_file({"": t_bias, ".": t_bias + 1.0}, str(ambig_p))
    with pytest.raises(DonorError) as ei:
        donor_mod.open(ambig_p, budget_bytes=4096, root="")
    assert ei.value.code == "donor.ambiguous_path"

    # Non-str root raises donor.invalid.
    with pytest.raises(DonorError) as ei_bad_root:
        donor_mod.open(st_p, budget_bytes=4096, root=123)  # type: ignore[arg-type]
    assert ei_bad_root.value.code == "donor.invalid"


def test_posix_open_flags_direct_and_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """H2: security open flags are read directly from os and fail with UnsupportedPlatformError."""
    assert handle_mod._OPEN_FLAGS == (os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    assert handle_mod._DIR_FLAGS == (os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)

    for flag_name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC", "O_DIRECTORY"):
        with monkeypatch.context() as mp:
            mp.delattr(os, flag_name)
            with pytest.raises(UnsupportedPlatformError, match="POSIX"):
                handle_mod._build_posix_flags()


def test_aliases_chunked_concurrent_close_and_fd_reuse_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H3: chunked aliases() holds Donor._lock around _check_file + pread_exact so close()
    cannot close or reuse the fd mid-pread and the next chunk raises donor.closed."""
    p = tmp_path / "dup.safetensors"
    # Two 256-byte equal tensors under a 300-byte budget -> chunked path, take <= 150 (2 chunks).
    t = torch.arange(64, dtype=torch.float32)
    save_file({"a": t, "b": t.clone()}, str(p))

    decoy_path = tmp_path / "decoy.bin"
    decoy_path.write_bytes(b"\xff" * 4096)

    real_pread_exact = handle_mod.pread_exact
    calls = 0
    close_thread: threading.Thread | None = None
    decoy_fd: int | None = None

    with donor_mod.open(p, budget_bytes=300) as d:
        orig_fd = d._file_entries[0].fd

        def racing_pread_exact(fd: int, n: int, offset: int, what: str) -> bytes:
            nonlocal calls, close_thread, decoy_fd
            calls += 1
            if calls == 1:
                # Start close() while we are inside pread_exact (holding d._lock).
                close_thread = threading.Thread(target=d.close)
                close_thread.start()
                # Give close() time to contend on d._lock; it MUST remain blocked until we exit.
                time.sleep(0.03)
                assert close_thread.is_alive(), "close() must block while pread_exact holds _lock"
            return real_pread_exact(fd, n, offset, what)

        # After chunk 1's lock release, let close() finish and immediately reuse orig_fd.
        orig_release = handle_mod._ResidentLedger.release

        def release_and_reuse(self_ledger: handle_mod._ResidentLedger, nbytes: int) -> None:
            nonlocal decoy_fd
            orig_release(self_ledger, nbytes)
            if self_ledger is d._ledger and close_thread is not None and decoy_fd is None:
                close_thread.join(timeout=2.0)
                assert not close_thread.is_alive()
                # Re-open another file to reclaim the exact fd number just closed.
                decoy_fd = os.open(decoy_path, os.O_RDONLY)

        monkeypatch.setattr(handle_mod, "pread_exact", racing_pread_exact)
        monkeypatch.setattr(handle_mod._ResidentLedger, "release", release_and_reuse)

        try:
            with pytest.raises(DonorError) as ei:
                d.aliases()
            assert ei.value.code == "donor.closed"
            # Chunk 1 made both pread_exact calls safely; chunk 2 stopped before pread_exact.
            assert calls == 2
            assert d.resident_bytes() == 0
            # Verify the fd number was actually closed (and likely reused by decoy_fd).
            assert decoy_fd is not None
            assert orig_fd >= 0
        finally:
            if decoy_fd is not None:
                os.close(decoy_fd)


def test_utime_restored_inplace_overwrite_raises_changed(tmp_path: Path) -> None:
    """M1: in-place overwrite with restored mtime still changes st_ctime_ns -> donor.changed."""
    p = tmp_path / "inplace.safetensors"
    orig = torch.ones(4, dtype=torch.float32)
    save_file({"w": orig}, str(p))

    with donor_mod.open(p, budget_bytes=4096) as d:
        st0 = os.stat(p)
        assert _same(d.view("w"), orig)

        # Wait until filesystem ctime tick advances before overwriting in place.
        replacement_bytes = tmp_path / "tmp_same_size.safetensors"
        save_file({"w": torch.full((4,), 9.0, dtype=torch.float32)}, str(replacement_bytes))
        payload = replacement_bytes.read_bytes()
        assert len(payload) == st0.st_size

        deadline = time.monotonic() + 2.0
        while True:
            with open(p, "r+b") as f:
                f.seek(0)
                f.write(payload)
                f.flush()
            os.utime(p, ns=(st0.st_atime_ns, st0.st_mtime_ns))
            st1 = os.stat(p)
            if st1.st_ctime_ns != st0.st_ctime_ns or time.monotonic() >= deadline:
                break
            time.sleep(0.01)

        assert st1.st_dev == st0.st_dev
        assert st1.st_ino == st0.st_ino
        assert st1.st_size == st0.st_size
        assert st1.st_mtime_ns == st0.st_mtime_ns
        assert st1.st_ctime_ns != st0.st_ctime_ns

        with pytest.raises(DonorError) as ei:
            d.view("w")
        assert ei.value.code == "donor.changed"
        with pytest.raises(DonorError) as ei2:
            d.materialize("w")
        assert ei2.value.code == "donor.changed"


def test_extract_region_no_double_alloc_and_exception_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M2: fancy-index regions do not double-allocate via .clone(), and exceptions during
    extraction drop all views before mm.close() so no BufferError masks the real error."""
    p = tmp_path / "reg.safetensors"
    w = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    save_file({"w": w}, str(p))

    with donor_mod.open(p, budget_bytes=4096) as d:
        # 1) Fancy-index region must NOT call Tensor.clone() (selected is already owned).
        clone_calls = 0
        real_clone = torch.Tensor.clone

        def spy_clone(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            nonlocal clone_calls
            clone_calls += 1
            return real_clone(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "clone", spy_clone)

        fancy = ([0, 1, 3], [0, 2, 5])
        r_fancy = Region.parse(fancy, w.shape)
        expected_fancy = w[r_fancy.apply(w)]

        v_fancy = d.view("w", region=fancy)
        m_fancy = d.materialize("w", region=fancy)
        assert clone_calls == 0
        assert _same(v_fancy, expected_fancy)
        assert _same(m_fancy, expected_fancy)
        assert v_fancy.is_contiguous()
        assert m_fancy.is_contiguous()
        # Both are owned and writable (not pointing at mm).
        v_fancy[0, 0] = -1.0
        m_fancy[0, 0] = -2.0
        del v_fancy, m_fancy
        gc.collect()
        assert d.resident_bytes() == 0

        # 2) Exception inside .clone() on a pure-slice view into mm must NOT raise BufferError
        #    during mm.close(), and must release ledger reservation cleanly.
        def fail_clone(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            raise RuntimeError("injected clone failure")

        monkeypatch.setattr(torch.Tensor, "clone", fail_clone)
        with pytest.raises(RuntimeError, match="injected clone failure"):
            d.materialize("w", region=(slice(0, 2), slice(0, 3)))
        assert d.resident_bytes() == 0

        # 3) Exception inside torch.as_strided in _tensor_from_mmap must also close mm cleanly.
        monkeypatch.setattr(torch.Tensor, "clone", real_clone)

        def fail_as_strided(*_a: Any, **_k: Any) -> torch.Tensor:
            raise RuntimeError("injected as_strided failure")

        monkeypatch.setattr(torch, "as_strided", fail_as_strided)
        with pytest.raises(RuntimeError, match="injected as_strided failure"):
            d.view("w")
        assert d.resident_bytes() == 0


def test_aliases_chunked_respects_budget_and_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3: chunked aliases() reserves 2*take in _ResidentLedger, works when budget_bytes=4
    on 4-byte float32 tensors, raises ResidentBudgetError when budget_bytes=1, and allows
    empty tensors under budget_bytes=0."""
    # Case 1: two 4-byte float32 tensors with budget_bytes=4 -> chunk take=2, reserve=4.
    p4 = tmp_path / "f32_4b.safetensors"
    t4 = torch.tensor([3.25], dtype=torch.float32)  # 4 bytes
    save_file({"a": t4, "b": t4.clone()}, str(p4))

    real_pread_exact = handle_mod.pread_exact
    observed: list[tuple[int, int]] = []

    with donor_mod.open(p4, budget_bytes=4) as d4:

        def spy_pread_exact(fd: int, n: int, offset: int, what: str) -> bytes:
            observed.append((n, d4.resident_bytes()))
            assert d4.resident_bytes() <= d4.budget_bytes
            return real_pread_exact(fd, n, offset, what)

        monkeypatch.setattr(handle_mod, "pread_exact", spy_pread_exact)
        rep = d4.aliases()
        assert rep.groups == (
            AliasGroup(canonical="a", members=("a", "b"), kind="equal_content", params_saved=1),
        )
        assert rep.total_params_saved == 1
        assert d4.resident_bytes() == 0
        # 2 chunks x 2 sides = 4 calls, each reading 2 bytes with 4 bytes reserved on ledger.
        assert len(observed) == 4
        assert all(n == 2 and live == 4 for n, live in observed)

    monkeypatch.undo()

    # Case 2: two 1-byte uint8 tensors with budget_bytes=1 -> each digests under 1 B,
    # but byte comparison requires at least 2 B -> ResidentBudgetError (never exceeds budget).
    p1 = tmp_path / "u8_1b.safetensors"
    t1 = torch.tensor([42], dtype=torch.uint8)  # 1 byte
    save_file({"a": t1, "b": t1.clone()}, str(p1))

    with donor_mod.open(p1, budget_bytes=1) as d1:
        with pytest.raises(ResidentBudgetError) as ei:
            d1.aliases()
        assert ei.value.code == "donor.resident_budget"
        assert d1.resident_bytes() == 0

    # Case 3: two empty tensors under budget_bytes=0 still succeed without reserving.
    p0 = tmp_path / "empty.safetensors"
    t0 = torch.empty((0, 4), dtype=torch.float32)
    save_file({"a": t0, "b": t0.clone()}, str(p0))

    with donor_mod.open(p0, budget_bytes=0) as d0:
        rep0 = d0.aliases()
        assert rep0.groups == (
            AliasGroup(canonical="a", members=("a", "b"), kind="equal_content", params_saved=0),
        )
        assert d0.resident_bytes() == 0


def test_iter_tensors_invalid_names_and_non_ascii_iso_date(tmp_path: Path) -> None:
    """L1: iter_tensors rejects non-iterables and bytearray with DonorError(donor.invalid),
    and DonorExposure rejects non-ASCII digits in training_cutoff."""
    p = tmp_path / "m.safetensors"
    save_file({"w": torch.ones(2, dtype=torch.float32)}, str(p))

    with donor_mod.open(p, budget_bytes=1024) as d:
        for bad_names in (123, 3.14, object(), b"w", bytearray(b"w"), "w"):
            with pytest.raises(DonorError) as ei:
                d.iter_tensors(bad_names)  # type: ignore[arg-type]
            assert ei.value.code == "donor.invalid"

    # Non-ASCII digits (Arabic-Indic and fullwidth) must be rejected in training_cutoff.
    for non_ascii_date in (
        "\u0662\u0660\u0662\u0665-\u0660\u0666-\u0660\u0661",
        "\uff12\uff10\uff12\uff15-\uff10\uff16-\uff10\uff11",
    ):
        with pytest.raises(DonorError) as ei_exp:
            DonorExposure(training_cutoff=non_ascii_date)
        assert ei_exp.value.code == "donor.exposure"

    # PathLike returning a non-str/non-bytes raises DonorError(donor.invalid), not TypeError.
    class _BadPathLike:
        def __fspath__(self) -> object:
            return 123

    with pytest.raises(DonorError) as ei_path:
        donor_mod.open(_BadPathLike(), budget_bytes=1024)  # type: ignore[arg-type]
    assert ei_path.value.code == "donor.invalid"
