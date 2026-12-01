"""Tests for arah.donor.convert (streamed conversion to safetensors + sidecar)."""

from __future__ import annotations

import gc
import json
import os
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import arah.donor as donor_mod
import arah.donor.handle as handle_mod
from arah import _io
from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import DonorError

_EXPECTED_SIDECAR_KEYS = frozenset(
    {
        "format",
        "source_digest",
        "source_format",
        "loader",
        "root",
        "aliases",
        "excluded_roots",
        "dest_sha256",
        "environment",
    }
)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    ac = a.contiguous().reshape(-1)
    bc = b.contiguous().reshape(-1)
    if ac.numel() == 0:
        return True
    return torch.equal(ac.view(torch.uint8), bc.view(torch.uint8))


def _leftover_tmps(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if ".arah-convert-" in p.name)


class _ScriptableNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(6, 8)
        self.l2 = nn.Linear(8, 4)
        self.register_buffer("scale", torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l2(torch.relu(self.l1(x))) * self.scale


# --------------------------------------------------------------------------- required tests


def test_convert_equal_tensors_and_sidecar(tmp_path: Path) -> None:
    """torch.save zip and TorchScript convert to bit-identical safetensors with strict sidecar,
    re-open with digest=dest_sha256, and match safetensors.torch.save_file byte-for-byte."""
    torch.manual_seed(42)
    pt_tensors = {
        "layer.weight": torch.randn(8, 6, dtype=torch.float32),
        "layer.bias": torch.randn(8, dtype=torch.float16),
        "norm.scale": torch.randn(8, dtype=torch.bfloat16),
        "indices": torch.arange(10, dtype=torch.int64),
        "mask": torch.tensor([True, False, True, True], dtype=torch.bool),
    }
    pt_path = tmp_path / "donor.pt"
    torch.save(pt_tensors, pt_path)

    dest_pt = tmp_path / "converted_pt.safetensors"
    with donor_mod.open(pt_path, budget_bytes=1024 * 1024) as src:
        out = donor_mod.convert(src, dest_pt)
        assert out == dest_pt.resolve() or out == Path(os.path.abspath(dest_pt))
        assert out.exists()

        sidecar_path = dest_pt.with_suffix(".arah-convert.json")
        assert sidecar_path.is_file()
        raw_text = sidecar_path.read_text(encoding="utf-8")
        sidecar = canonical_loads(raw_text)
        assert canonical_dumps(sidecar) == raw_text
        assert set(sidecar) == _EXPECTED_SIDECAR_KEYS
        assert sidecar["format"] == "arah-convert-v1"
        assert sidecar["source_digest"] == src.digest
        assert sidecar["source_format"] == "pickle_zip"
        assert sidecar["loader"] == "torch_zip"
        assert sidecar["root"] is None
        assert sidecar["aliases"] == {}
        assert sidecar["excluded_roots"] == []
        assert sidecar["dest_sha256"] == _io.file_sha256(dest_pt)
        assert sidecar["environment"] == _io.environment()

    # Byte-identical layout to safetensors.torch.save_file when no aliases.
    ref_st = tmp_path / "ref_pt.safetensors"
    save_file(pt_tensors, str(ref_st), metadata=_io.ST_METADATA)
    assert dest_pt.read_bytes() == ref_st.read_bytes()

    # Re-opening dest with digest=dest_sha256 succeeds and yields bit-identical tensors.
    with donor_mod.open(dest_pt, digest=sidecar["dest_sha256"], budget_bytes=1024 * 1024) as dst:
        assert dst.pinned is True
        assert dst.format == "safetensors"
        assert dst.names() == tuple(sorted(pt_tensors))
        for name, expected in pt_tensors.items():
            assert _same_bits(dst.view(name), expected), f"mismatch on {name}"

    # TorchScript archive -> safetensors.
    torch.manual_seed(7)
    mod = _ScriptableNet()
    ts_path = tmp_path / "model.ts"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        scripted = torch.jit.script(mod)
        torch.jit.save(scripted, str(ts_path))

    dest_ts = tmp_path / "converted_ts.safetensors"
    with donor_mod.open(ts_path, budget_bytes=1024 * 1024) as ts_src:
        assert ts_src.format == "torchscript"
        assert ts_src.loader == "torchscript"
        ts_expected = {n: ts_src.materialize(n) for n in ts_src.names()}
        gc.collect()
        donor_mod.convert(ts_src, dest_ts)
        ts_sidecar = canonical_loads(
            dest_ts.with_suffix(".arah-convert.json").read_text(encoding="utf-8")
        )
        assert set(ts_sidecar) == _EXPECTED_SIDECAR_KEYS
        assert ts_sidecar["source_digest"] == ts_src.digest
        assert ts_sidecar["source_format"] == "torchscript"
        assert ts_sidecar["loader"] == "torchscript"
        assert ts_sidecar["aliases"] == {}
        assert ts_sidecar["dest_sha256"] == _io.file_sha256(dest_ts)

    ref_ts = tmp_path / "ref_ts.safetensors"
    save_file(ts_expected, str(ref_ts), metadata=_io.ST_METADATA)
    assert dest_ts.read_bytes() == ref_ts.read_bytes()

    with donor_mod.open(
        dest_ts, digest=ts_sidecar["dest_sha256"], budget_bytes=1024 * 1024
    ) as ts_dst:
        assert ts_dst.names() == tuple(sorted(ts_expected))
        for name, expected in ts_expected.items():
            assert _same_bits(ts_dst.view(name), expected)

    assert _leftover_tmps(tmp_path) == []


def test_convert_peak_resident_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Multi-tensor donor streams one tensor at a time: ledger high-water <= largest_tensor
    (well within largest_tensor + 16 MiB) and works even under a tight single-tensor budget."""
    # Six 2 MiB float32 tensors (12 MiB total); largest single tensor is 2 MiB.
    numel = 512 * 1024  # 2 MiB in float32
    largest_bytes = numel * 4
    tensors = {
        f"block_{i}.weight": torch.full((numel,), float(i), dtype=torch.float32) for i in range(6)
    }
    src_path = tmp_path / "multi.pt"
    torch.save(tensors, src_path)

    dest = tmp_path / "multi.safetensors"
    high_water = 0

    # Open with budget_bytes == largest_bytes (strictly smaller than 2 tensors!).
    with donor_mod.open(src_path, budget_bytes=largest_bytes) as src:
        orig_reserve = handle_mod._ResidentLedger.reserve

        def spy_reserve(
            ledger: handle_mod._ResidentLedger,
            nbytes: int,
            *,
            cap: int | None = None,
            name: str | None = None,
        ) -> None:
            nonlocal high_water
            orig_reserve(ledger, nbytes, cap=cap, name=name)
            if ledger is src._ledger:
                live = src.resident_bytes()
                if live > high_water:
                    high_water = live

        monkeypatch.setattr(handle_mod._ResidentLedger, "reserve", spy_reserve)
        donor_mod.convert(src, dest)
        assert src.resident_bytes() == 0

    assert high_water == largest_bytes
    assert high_water <= largest_bytes + 16 * 1024 * 1024

    sidecar = canonical_loads(dest.with_suffix(".arah-convert.json").read_text(encoding="utf-8"))
    with donor_mod.open(dest, digest=sidecar["dest_sha256"], budget_bytes=largest_bytes) as dst:
        assert dst.names() == tuple(sorted(tensors))
        for name in dst.names():
            v = dst.view(name)
            assert _same_bits(v, tensors[name])
            del v
        gc.collect()
        assert dst.resident_bytes() == 0


def test_convert_refuses_existing_dest(tmp_path: Path) -> None:
    """Refuses existing dest file/dir/symlink and existing sidecar file/dir/symlink."""
    src_path = tmp_path / "src.pt"
    torch.save({"w": torch.arange(4, dtype=torch.float32)}, src_path)

    with donor_mod.open(src_path, budget_bytes=64 * 1024) as src:
        # 1. Existing regular file at dest.
        existing_dest = tmp_path / "exists.safetensors"
        existing_dest.write_bytes(b"sentinel-dest")
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, existing_dest)
        assert ei.value.code == "donor.exists"
        assert existing_dest.read_bytes() == b"sentinel-dest"
        assert not existing_dest.with_suffix(".arah-convert.json").exists()

        # 2. Existing directory at dest.
        dest_dir = tmp_path / "dir_dest.safetensors"
        dest_dir.mkdir()
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, dest_dir)
        assert ei.value.code == "donor.invalid"

        # 3. Symlink at dest (pointing to existing file AND dangling).
        real_target = tmp_path / "real_target.bin"
        real_target.write_bytes(b"keep-me")
        link_dest = tmp_path / "link.safetensors"
        os.symlink(real_target, link_dest)
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, link_dest)
        assert ei.value.code == "donor.unsafe_path"
        assert real_target.read_bytes() == b"keep-me"

        dangling_dest = tmp_path / "dangling.safetensors"
        os.symlink(tmp_path / "nowhere.bin", dangling_dest)
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, dangling_dest)
        assert ei.value.code == "donor.unsafe_path"
        assert os.path.islink(dangling_dest)

        # 4. Existing regular file at sidecar.
        dest_with_sc = tmp_path / "has_sidecar.safetensors"
        sc_path = dest_with_sc.with_suffix(".arah-convert.json")
        sc_path.write_text("keep-sidecar", encoding="utf-8")
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, dest_with_sc)
        assert ei.value.code == "donor.exists"
        assert sc_path.read_text(encoding="utf-8") == "keep-sidecar"
        assert not dest_with_sc.exists()

        # 5. Symlink at sidecar (pointing to file AND dangling).
        dest_sc_link = tmp_path / "sc_link.safetensors"
        os.symlink(real_target, dest_sc_link.with_suffix(".arah-convert.json"))
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, dest_sc_link)
        assert ei.value.code == "donor.unsafe_path"
        assert real_target.read_bytes() == b"keep-me"
        assert not dest_sc_link.exists()

        dest_sc_dangling = tmp_path / "sc_dangling.safetensors"
        os.symlink(tmp_path / "no_sidecar.json", dest_sc_dangling.with_suffix(".arah-convert.json"))
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, dest_sc_dangling)
        assert ei.value.code == "donor.unsafe_path"
        assert not dest_sc_dangling.exists()

    assert _leftover_tmps(tmp_path) == []


def test_excluded_roots_listed(tmp_path: Path) -> None:
    """Lightning-style checkpoint with state_dict, ema, optimizer_states: converting
    root='state_dict' writes only stripped state_dict tensors and lists excluded roots."""
    sd_w = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    sd_b = torch.arange(3, dtype=torch.float32)
    ema_w = sd_w * 0.99
    opt_m = torch.zeros_like(sd_w)

    ckpt = {
        "state_dict": {"enc.weight": sd_w, "enc.bias": sd_b},
        "ema": {"enc.weight": ema_w},
        "optimizer_states": {"0": {"exp_avg": opt_m}},
    }
    ckpt_path = tmp_path / "lightning.ckpt"
    torch.save(ckpt, ckpt_path)

    # Case A: unscoped donor, pass root="state_dict" to convert().
    dest_a = tmp_path / "from_unscoped.safetensors"
    with donor_mod.open(ckpt_path, budget_bytes=1024 * 1024) as src:
        donor_mod.convert(src, dest_a, root="state_dict")
        sc_a = canonical_loads(dest_a.with_suffix(".arah-convert.json").read_text(encoding="utf-8"))
        assert sc_a["root"] == "state_dict"
        assert sc_a["excluded_roots"] == ["ema", "optimizer_states"]
        assert sc_a["source_digest"] == src.digest

    with donor_mod.open(dest_a, digest=sc_a["dest_sha256"], budget_bytes=1024 * 1024) as dst_a:
        assert dst_a.names() == ("enc.bias", "enc.weight")
        assert _same_bits(dst_a.view("enc.weight"), sd_w)
        assert _same_bits(dst_a.view("enc.bias"), sd_b)

    # Case B: donor pre-opened with root="state_dict", convert(..., root=None).
    dest_b = tmp_path / "from_prescoped.safetensors"
    with donor_mod.open(ckpt_path, budget_bytes=1024 * 1024, root="state_dict") as src_scoped:
        donor_mod.convert(src_scoped, dest_b)
        sc_b = canonical_loads(dest_b.with_suffix(".arah-convert.json").read_text(encoding="utf-8"))
        assert sc_b["root"] == "state_dict"
        assert sc_b["excluded_roots"] == ["ema", "optimizer_states"]
        assert sc_b["dest_sha256"] == sc_a["dest_sha256"]

    assert dest_a.read_bytes() == dest_b.read_bytes()


def test_convert_shared_storage_written_once_and_recorded_in_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared-storage groups are written once under canonical name and recorded in sidecar
    without running a full-file equal_content scan; distinct equal-content tensors stay separate."""
    shared = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    # Distinct storage with identical bytes: NOT shared_storage, must remain separate.
    clone_a = torch.ones(4, 6, dtype=torch.float32)
    clone_b = torch.ones(4, 6, dtype=torch.float32)
    # Non-identical view of `shared` (transposed): distinct stride/shape, must remain separate.
    shared_t = shared.T

    ckpt = {
        "z_head.weight": shared,
        "a_embed.weight": shared,
        "m_mid.weight": shared,
        "dup_1": clone_a,
        "dup_2": clone_b,
        "transposed": shared_t,
    }
    ckpt_path = tmp_path / "tied.pt"
    torch.save(ckpt, ckpt_path)

    dest = tmp_path / "tied.safetensors"
    viewed_names: list[str] = []

    with donor_mod.open(ckpt_path, budget_bytes=1024 * 1024) as src:
        # Ensure convert() does NOT invoke full src.aliases() (which scans equal_content).
        def forbid_full_aliases() -> Any:
            raise AssertionError("convert() must not run full equal_content scan via src.aliases()")

        monkeypatch.setattr(src, "aliases", forbid_full_aliases)

        orig_view = src.view

        def spy_view(name: str, region: object = None) -> torch.Tensor:
            viewed_names.append(name)
            return orig_view(name, region)

        monkeypatch.setattr(src, "view", spy_view)
        donor_mod.convert(src, dest)

    # Non-canonical shared-storage aliases were never even viewed; each canonical tensor is
    # viewed exactly once (single-pass header from descriptor metadata).
    assert "m_mid.weight" not in viewed_names
    assert "z_head.weight" not in viewed_names
    assert sorted(viewed_names) == ["a_embed.weight", "dup_1", "dup_2", "transposed"]

    sidecar = canonical_loads(dest.with_suffix(".arah-convert.json").read_text(encoding="utf-8"))
    assert sidecar["aliases"] == {
        "a_embed.weight": ["a_embed.weight", "m_mid.weight", "z_head.weight"]
    }

    with donor_mod.open(dest, digest=sidecar["dest_sha256"], budget_bytes=1024 * 1024) as dst:
        assert dst.names() == ("a_embed.weight", "dup_1", "dup_2", "transposed")
        assert _same_bits(dst.view("a_embed.weight"), shared)
        assert _same_bits(dst.view("dup_1"), clone_a)
        assert _same_bits(dst.view("dup_2"), clone_b)
        assert _same_bits(dst.view("transposed"), shared_t)


def test_convert_handles_noncontiguous_and_empty_tensors(tmp_path: Path) -> None:
    """Non-contiguous strided views, 0-d scalars, empty tensors, all ST_DTYPE dtypes,
    and empty checkpoints convert cleanly and reopen bit-identically."""
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    noncontig_t = base.T  # shape (6, 4), stride (1, 6)
    strided_slice = base[::2, 1::2]  # shape (2, 3), stride (12, 2)
    scalar = torch.tensor(3.25, dtype=torch.float64)
    empty_2d = torch.empty((0, 4), dtype=torch.float32)
    empty_3d = torch.empty((2, 0, 3), dtype=torch.int16)

    tensors: dict[str, torch.Tensor] = {
        "noncontig_t": noncontig_t,
        "strided_slice": strided_slice,
        "scalar": scalar,
        "empty_2d": empty_2d,
        "empty_3d": empty_3d,
    }
    for d in _io.ST_DTYPE:
        raw = torch.arange(6, dtype=torch.float64).reshape(2, 3)
        t = (raw > 2) if d is torch.bool else raw.to(d)
        tensors["dt_" + str(d).split(".")[-1]] = t

    pt_path = tmp_path / "varied.pt"
    torch.save(tensors, pt_path)

    dest = tmp_path / "varied.safetensors"
    with donor_mod.open(pt_path, budget_bytes=1024 * 1024) as src:
        assert not src.view("noncontig_t").is_contiguous()
        assert not src.view("strided_slice").is_contiguous()
        gc.collect()
        donor_mod.convert(src, dest)

    sidecar = canonical_loads(dest.with_suffix(".arah-convert.json").read_text(encoding="utf-8"))
    with donor_mod.open(dest, digest=sidecar["dest_sha256"], budget_bytes=1024 * 1024) as dst:
        assert dst.names() == tuple(sorted(tensors))
        for name, expected in tensors.items():
            got = dst.view(name)
            assert _same_bits(got, expected), f"mismatch on {name}"
            assert got.is_contiguous()

    # Empty checkpoint (0 tensors) converts and reopens cleanly.
    empty_pt = tmp_path / "empty.pt"
    torch.save({}, empty_pt)
    empty_dest = tmp_path / "empty.safetensors"
    with donor_mod.open(empty_pt, budget_bytes=1024) as src_empty:
        donor_mod.convert(src_empty, empty_dest)
    empty_sc = canonical_loads(
        empty_dest.with_suffix(".arah-convert.json").read_text(encoding="utf-8")
    )
    with donor_mod.open(empty_dest, digest=empty_sc["dest_sha256"], budget_bytes=1024) as dst_empty:
        assert dst_empty.names() == ()


# --------------------------------------------------------------------------- edge cases & security


def test_convert_dest_path_edge_cases(tmp_path: Path) -> None:
    """No-suffix dest, multi-dot dest, reserved sidecar suffix, bad paths, missing parent dir."""
    src_path = tmp_path / "src.pt"
    torch.save({"w": torch.arange(4, dtype=torch.float32)}, src_path)

    with donor_mod.open(src_path, budget_bytes=64 * 1024) as src:
        # No suffix -> model.arah-convert.json
        no_suffix = tmp_path / "model"
        out = donor_mod.convert(src, no_suffix)
        assert out == no_suffix
        assert (tmp_path / "model.arah-convert.json").is_file()

        # Multi-dot suffix -> foo.bar.arah-convert.json
        multi_dot = tmp_path / "foo.bar.safetensors"
        out2 = donor_mod.convert(src, multi_dot)
        assert out2 == multi_dot
        assert (tmp_path / "foo.bar.arah-convert.json").is_file()

        # Reserved sidecar suffix refused.
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, tmp_path / "bad.arah-convert.json")
        assert ei.value.code == "donor.invalid"

        # Invalid path types / strings.
        for bad in ("", "bad\x00name.safetensors", str(tmp_path) + os.sep, b"out.safetensors", 123):
            with pytest.raises(DonorError) as ei:
                donor_mod.convert(src, bad)  # type: ignore[arg-type]
            assert ei.value.code == "donor.invalid"

        # Non-existent parent directory refused cleanly.
        missing_parent = tmp_path / "does_not_exist" / "out.safetensors"
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, missing_parent)
        assert ei.value.code == "donor.not_found"

        # Parent path is a regular file refused cleanly.
        file_parent = tmp_path / "a_file"
        file_parent.write_bytes(b"x")
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, file_parent / "out.safetensors")
        assert ei.value.code == "donor.invalid"

    assert _leftover_tmps(tmp_path) == []


def test_convert_unsupported_dtype_and_zero_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Complex/unsupported dtypes raise DonorError with zero leftover temp files; mid-write
    errors also clean up all temp files and leave no orphan dest."""
    for dt in (torch.complex64, torch.complex128):
        c_path = tmp_path / f"cplx_{str(dt).split('.')[-1]}.pt"
        torch.save({"c": torch.zeros(4, dtype=dt)}, c_path)
        dest = tmp_path / f"out_{str(dt).split('.')[-1]}.safetensors"
        with donor_mod.open(c_path, budget_bytes=64 * 1024) as src:
            with pytest.raises(DonorError) as ei:
                donor_mod.convert(src, dest)
            assert ei.value.code == "donor.unsupported_dtype"
        assert not dest.exists()
        assert not dest.with_suffix(".arah-convert.json").exists()
        assert _leftover_tmps(tmp_path) == []

    # Mid-write failure on the 2nd tensor leaves zero temp files and zero output files.
    ok_path = tmp_path / "two.pt"
    torch.save({"a": torch.arange(8, dtype=torch.float32), "b": torch.ones(8)}, ok_path)
    dest_fail = tmp_path / "midfail.safetensors"
    with donor_mod.open(ok_path, budget_bytes=64 * 1024) as src:
        orig_view = src.view
        calls = 0

        def fail_later(name: str, region: object = None) -> torch.Tensor:
            nonlocal calls
            calls += 1
            # Fail on the 2nd tensor during the single streaming data pass.
            if calls == 2:
                raise RuntimeError("injected mid-stream failure")
            return orig_view(name, region)

        monkeypatch.setattr(src, "view", fail_later)
        with pytest.raises(RuntimeError, match="injected mid-stream failure"):
            donor_mod.convert(src, dest_fail)
        assert calls == 2
        assert src.resident_bytes() == 0

    assert not dest_fail.exists()
    assert not dest_fail.with_suffix(".arah-convert.json").exists()
    assert _leftover_tmps(tmp_path) == []

    # Oversize safetensors header fails with DonorError (not CheckpointError) and zero tmps.
    dest_hdr = tmp_path / "oversize_hdr.safetensors"
    with (
        donor_mod.open(ok_path, budget_bytes=64 * 1024) as src,
        monkeypatch.context() as mp,
    ):
        mp.setattr(_io, "ST_MAX_HEADER_BYTES", 8)
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, dest_hdr)
        assert ei.value.code == "donor.convert"
    assert not dest_hdr.exists()
    assert _leftover_tmps(tmp_path) == []


def test_convert_concurrent_link_race_refused_and_cleaned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a concurrent writer creates dest or sidecar before os.link, convert() refuses
    without clobbering, cleans up temp files, and rolls back dest if sidecar raced."""
    src_path = tmp_path / "race.pt"
    torch.save({"w": torch.arange(4, dtype=torch.float32)}, src_path)

    real_link = os.link

    # Race on dest publish: another process creates dest right before os.link.
    dest1 = tmp_path / "race_dest.safetensors"
    with donor_mod.open(src_path, budget_bytes=64 * 1024) as src:

        def race_dest_link(src_name: str, dst_name: str, **kwargs: Any) -> None:
            if dst_name == dest1.name:
                dest1.write_bytes(b"concurrent-dest")
            real_link(src_name, dst_name, **kwargs)

        monkeypatch.setattr(os, "link", race_dest_link)
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, dest1)
        assert ei.value.code == "donor.exists"

    assert dest1.read_bytes() == b"concurrent-dest"
    assert not dest1.with_suffix(".arah-convert.json").exists()
    assert _leftover_tmps(tmp_path) == []

    # Race on sidecar publish: dest was linked, then sidecar appeared concurrently -> dest MUST
    # be rolled back (unlinked) and sidecar left untouched!
    dest2 = tmp_path / "race_sc.safetensors"
    sc2 = dest2.with_suffix(".arah-convert.json")
    with donor_mod.open(src_path, budget_bytes=64 * 1024) as src:

        def race_sc_link(src_name: str, dst_name: str, **kwargs: Any) -> None:
            if dst_name == sc2.name:
                sc2.write_text("concurrent-sidecar", encoding="utf-8")
            real_link(src_name, dst_name, **kwargs)

        monkeypatch.setattr(os, "link", race_sc_link)
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, dest2)
        assert ei.value.code == "donor.exists"

    assert not dest2.exists()
    assert sc2.read_text(encoding="utf-8") == "concurrent-sidecar"
    assert _leftover_tmps(tmp_path) == []


def test_convert_multi_shard_safetensors_donor(tmp_path: Path) -> None:
    """Multi-shard safetensors index converts into a single safetensors file with combined
    source_digest and bit-identical tensors."""
    t1 = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    t2 = torch.arange(10, dtype=torch.int64).reshape(2, 5)
    t3 = torch.ones(4, dtype=torch.float16)

    s1 = tmp_path / "model-00001-of-00002.safetensors"
    s2 = tmp_path / "model-00002-of-00002.safetensors"
    save_file({"layer1.weight": t1, "layer1.bias": t3}, str(s1))
    save_file({"layer2.weight": t2}, str(s2))

    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(
        json.dumps(
            {
                "metadata": {"total_size": 136},
                "weight_map": {
                    "layer1.weight": s1.name,
                    "layer1.bias": s1.name,
                    "layer2.weight": s2.name,
                },
            }
        ),
        encoding="utf-8",
    )

    dest = tmp_path / "merged.safetensors"
    with donor_mod.open(idx, budget_bytes=64 * 1024) as src:
        donor_mod.convert(src, dest)
        sidecar = canonical_loads(
            dest.with_suffix(".arah-convert.json").read_text(encoding="utf-8")
        )
        assert sidecar["source_digest"] == src.digest
        assert sidecar["source_format"] == "safetensors"
        assert sidecar["loader"] == "safetensors"
        assert sidecar["aliases"] == {}
        assert sidecar["excluded_roots"] == []

    with donor_mod.open(dest, digest=sidecar["dest_sha256"], budget_bytes=64 * 1024) as dst:
        assert dst.names() == ("layer1.bias", "layer1.weight", "layer2.weight")
        assert _same_bits(dst.view("layer1.weight"), t1)
        assert _same_bits(dst.view("layer1.bias"), t3)
        assert _same_bits(dst.view("layer2.weight"), t2)


def test_convert_root_scoping_edge_cases(tmp_path: Path) -> None:
    """Root scoping handles pre-scoped mismatch, unknown root, bare-tensor '' root,
    and excludes aliases that live outside the chosen root."""
    shared = torch.arange(8, dtype=torch.float32)
    ckpt = {
        "state_dict": {"a": shared, "b": torch.ones(4, dtype=torch.float32)},
        "ema": {"a": shared},
    }
    p = tmp_path / "shared_across_roots.pt"
    torch.save(ckpt, p)

    # Alias across roots: when converting root="state_dict", ema.a is excluded so `a` has NO alias.
    dest_scoped = tmp_path / "scoped_no_alias.safetensors"
    with donor_mod.open(p, budget_bytes=64 * 1024) as src:
        donor_mod.convert(src, dest_scoped, root="state_dict")
        sc = canonical_loads(
            dest_scoped.with_suffix(".arah-convert.json").read_text(encoding="utf-8")
        )
        assert sc["aliases"] == {}
        assert sc["excluded_roots"] == ["ema"]

        # Unknown root raises donor.not_found.
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, tmp_path / "bad_root.safetensors", root="missing")
        assert ei.value.code == "donor.not_found"

    # Pre-scoped donor: passing the same root succeeds; passing a different root raises.
    dest_same = tmp_path / "same_root.safetensors"
    with donor_mod.open(p, budget_bytes=64 * 1024, root="state_dict") as src_sd:
        donor_mod.convert(src_sd, dest_same, root="state_dict")
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src_sd, tmp_path / "wrong_root.safetensors", root="ema")
        assert ei.value.code == "donor.invalid"

    # Bare tensor checkpoint (root == "").
    bare_t = torch.arange(6, dtype=torch.float32)
    bare_pt = tmp_path / "bare.pt"
    torch.save(bare_t, bare_pt)
    bare_dest = tmp_path / "bare.safetensors"
    with donor_mod.open(bare_pt, budget_bytes=64 * 1024) as src_bare:
        donor_mod.convert(src_bare, bare_dest, root="")
        sc_bare = canonical_loads(
            bare_dest.with_suffix(".arah-convert.json").read_text(encoding="utf-8")
        )
        assert sc_bare["root"] == ""
        assert sc_bare["excluded_roots"] == []

    with donor_mod.open(bare_dest, digest=sc_bare["dest_sha256"], budget_bytes=64 * 1024) as dst_b:
        assert dst_b.names() == ("",)
        assert _same_bits(dst_b.view(""), bare_t)


def test_convert_validation_errors(tmp_path: Path) -> None:
    """Closed donor, non-Donor src, unsupported target format, and bad root raise DonorError."""
    p = tmp_path / "v.pt"
    torch.save({"w": torch.arange(4, dtype=torch.float32)}, p)

    with pytest.raises(DonorError) as ei:
        donor_mod.convert("not-a-donor", tmp_path / "o.safetensors")  # type: ignore[arg-type]
    assert ei.value.code == "donor.invalid"

    d = donor_mod.open(p, budget_bytes=64 * 1024)
    try:
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(d, tmp_path / "o.safetensors", to="pt")  # type: ignore[arg-type]
        assert ei.value.code == "donor.invalid"

        with pytest.raises(DonorError) as ei:
            donor_mod.convert(d, tmp_path / "o.safetensors", root=123)  # type: ignore[arg-type]
        assert ei.value.code == "donor.invalid"
    finally:
        d.close()

    with pytest.raises(DonorError) as ei:
        donor_mod.convert(d, tmp_path / "o.safetensors")
    assert ei.value.code == "donor.closed"


# ----------------------------------------------------------------------- fix round 1 regressions


def test_convert_rejects_reserved_metadata_tensor_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rejects '__metadata__' tensor name (unscoped, root-stripped, and alias-canonical/member)
    with DonorError(code='donor.invalid') before touching the filesystem."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    def forbid_write(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("write_safetensors must not be called for invalid '__metadata__' name")

    monkeypatch.setattr(_io, "write_safetensors", forbid_write)

    # 1. Unscoped '__metadata__'
    p_unscoped = tmp_path / "unscoped_meta.pt"
    torch.save({"__metadata__": torch.arange(4, dtype=torch.float32)}, p_unscoped)
    with donor_mod.open(p_unscoped, budget_bytes=64 * 1024) as src:
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, out_dir / "unscoped.safetensors")
        assert ei.value.code == "donor.invalid"

    # 2. Root-stripped '__metadata__' (both via convert(root=...) and pre-scoped donor)
    p_scoped = tmp_path / "scoped_meta.pt"
    torch.save(
        {
            "state_dict": {"__metadata__": torch.arange(4, dtype=torch.float32)},
            "other": {"ok": torch.ones(2, dtype=torch.float32)},
        },
        p_scoped,
    )
    with donor_mod.open(p_scoped, budget_bytes=64 * 1024) as src:
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, out_dir / "scoped.safetensors", root="state_dict")
        assert ei.value.code == "donor.invalid"
    with donor_mod.open(p_scoped, budget_bytes=64 * 1024, root="state_dict") as src_pre:
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src_pre, out_dir / "prescoped.safetensors")
        assert ei.value.code == "donor.invalid"

    # 3. Alias-canonical ('__metadata__' < 'z_alias') and non-canonical ('0_a' < '__metadata__')
    shared = torch.arange(6, dtype=torch.float32)
    p_alias_canon = tmp_path / "alias_canon_meta.pt"
    torch.save({"__metadata__": shared, "z_alias": shared}, p_alias_canon)
    with donor_mod.open(p_alias_canon, budget_bytes=64 * 1024) as src:
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, out_dir / "alias_canon.safetensors")
        assert ei.value.code == "donor.invalid"

    p_alias_member = tmp_path / "alias_member_meta.pt"
    torch.save({"0_first": shared, "__metadata__": shared}, p_alias_member)
    with donor_mod.open(p_alias_member, budget_bytes=64 * 1024) as src:
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, out_dir / "alias_member.safetensors")
        assert ei.value.code == "donor.invalid"

    assert list(out_dir.iterdir()) == []


def test_convert_rejects_lone_surrogate_names_and_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rejects lone surrogates in tensor names, effective_root, excluded_roots, and alias members
    with DonorError(code='donor.invalid') and zero filesystem writes."""
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    def forbid_write(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("write_safetensors must not be called for lone-surrogate names")

    monkeypatch.setattr(_io, "write_safetensors", forbid_write)

    # 1. Lone surrogate in tensor name (high and low surrogates).
    for idx, bad_name in enumerate(("\ud800", "layer.\udc80.weight")):
        p = tmp_path / f"surr_name_{idx}.pt"
        torch.save({bad_name: torch.arange(4, dtype=torch.float32)}, p)
        with donor_mod.open(p, budget_bytes=64 * 1024) as src:
            with pytest.raises(DonorError) as ei:
                donor_mod.convert(src, out_dir / f"surr_{idx}.safetensors")
            assert ei.value.code == "donor.invalid"

    # 2. Lone surrogate in excluded_roots and in effective_root.
    p_roots = tmp_path / "surr_roots.pt"
    torch.save(
        {
            "ok": {"w": torch.arange(4, dtype=torch.float32)},
            "\ud800": {"x": torch.ones(4, dtype=torch.float32)},
        },
        p_roots,
    )
    with donor_mod.open(p_roots, budget_bytes=64 * 1024) as src:
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, out_dir / "excluded_surr.safetensors", root="ok")
        assert ei.value.code == "donor.invalid"

        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, out_dir / "effective_surr.safetensors", root="\ud800")
        assert ei.value.code == "donor.invalid"

    with donor_mod.open(p_roots, budget_bytes=64 * 1024, root="\ud800") as src_pre:
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src_pre, out_dir / "prescoped_surr.safetensors")
        assert ei.value.code == "donor.invalid"

    # 3. Lone surrogate in non-canonical alias member.
    shared = torch.arange(4, dtype=torch.float32)
    p_alias = tmp_path / "surr_alias.pt"
    torch.save({"a_clean": shared, "\ud800_alias": shared}, p_alias)
    with donor_mod.open(p_alias, budget_bytes=64 * 1024) as src:
        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, out_dir / "alias_surr.safetensors")
        assert ei.value.code == "donor.invalid"

    assert list(out_dir.iterdir()) == []


def test_convert_rejects_lone_surrogate_dest(tmp_path: Path) -> None:
    """Lone surrogates in dest raise DonorError(code='donor.invalid'), never UnicodeEncodeError."""
    p = tmp_path / "ok.pt"
    torch.save({"w": torch.arange(4, dtype=torch.float32)}, p)

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    bad_dests: list[str | Path] = [
        str(out_dir / "bad_\ud800.safetensors"),
        str(out_dir / "bad_\udc80.safetensors"),
        Path(str(out_dir / "bad_path_\ud800.safetensors")),
        Path(str(out_dir / "bad_path_\udc80.safetensors")),
    ]
    with donor_mod.open(p, budget_bytes=64 * 1024) as src:
        for bad_dest in bad_dests:
            with pytest.raises(DonorError) as ei:
                donor_mod.convert(src, bad_dest)
            assert ei.value.code == "donor.invalid"

    assert list(out_dir.iterdir()) == []


def test_convert_file_sha256_pinned_to_dir_fd_with_nofollow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """convert() passes a dir_fd O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC opener to _io.file_sha256 and
    remains pinned to dir_fd even if dest.parent is renamed right before hashing."""
    p = tmp_path / "pin.pt"
    tensors = {"w": torch.arange(16, dtype=torch.float32).reshape(4, 4)}
    torch.save(tensors, p)

    dest_dir = tmp_path / "dest_dir"
    dest_dir.mkdir()
    renamed_dir = tmp_path / "renamed_dir"
    dest = dest_dir / "out.safetensors"

    real_file_sha256 = _io.file_sha256
    real_os_open = os.open
    sha_open_calls: list[tuple[Any, int, int | None]] = []
    saw_opener = False

    def spy_file_sha256(path: Path, *, opener: _io.Opener | None = None) -> str:
        nonlocal saw_opener
        assert opener is not None, "convert() must pass dir_fd opener to file_sha256"
        saw_opener = True

        # Rename dest.parent BEFORE file_sha256 opens the temporary file!
        dest_dir.rename(renamed_dir)
        assert not dest_dir.exists()

        def tracking_os_open(
            file: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
        ) -> int:
            sha_open_calls.append((file, flags, dir_fd))
            return real_os_open(file, flags, mode, dir_fd=dir_fd)

        with monkeypatch.context() as mp:
            mp.setattr(os, "open", tracking_os_open)
            return real_file_sha256(path, opener=opener)

    monkeypatch.setattr(_io, "file_sha256", spy_file_sha256)

    with donor_mod.open(p, budget_bytes=64 * 1024) as src:
        donor_mod.convert(src, dest)

    assert saw_opener is True
    assert len(sha_open_calls) == 1
    opened_name, opened_flags, opened_dir_fd = sha_open_calls[0]
    assert isinstance(opened_dir_fd, int)
    assert opened_dir_fd >= 0
    assert os.sep not in str(opened_name)
    required_flags = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    assert (opened_flags & required_flags) == required_flags

    # Because both file_sha256 and os.link stayed pinned to dir_fd, outputs landed in renamed_dir.
    moved_dest = renamed_dir / "out.safetensors"
    moved_sc = moved_dest.with_suffix(".arah-convert.json")
    assert moved_dest.is_file()
    assert moved_sc.is_file()
    sc = canonical_loads(moved_sc.read_text(encoding="utf-8"))
    assert sc["dest_sha256"] == real_file_sha256(moved_dest)
    assert _leftover_tmps(renamed_dir) == []


def test_convert_single_pass_view_per_canonical_tensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """convert() calls src.view() exactly ONCE per canonical tensor (zero extra header pass)."""
    shared = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    ckpt = {
        "a_shared": shared,
        "z_shared": shared,
        "scalar": torch.tensor(1.5, dtype=torch.float64),
        "empty": torch.empty((0, 3), dtype=torch.int16),
        "weights": torch.arange(6, dtype=torch.float16).reshape(2, 3),
    }
    p = tmp_path / "single_pass.pt"
    torch.save(ckpt, p)

    dest = tmp_path / "single_pass.safetensors"
    view_counts: dict[str, int] = {}

    with donor_mod.open(p, budget_bytes=64 * 1024) as src:
        orig_view = src.view

        def spy_view(name: str, region: object = None) -> torch.Tensor:
            view_counts[name] = view_counts.get(name, 0) + 1
            return orig_view(name, region)

        monkeypatch.setattr(src, "view", spy_view)
        donor_mod.convert(src, dest)

    assert view_counts == {
        "a_shared": 1,
        "empty": 1,
        "scalar": 1,
        "weights": 1,
    }
    assert "z_shared" not in view_counts

    sc = canonical_loads(dest.with_suffix(".arah-convert.json").read_text(encoding="utf-8"))
    with donor_mod.open(dest, digest=sc["dest_sha256"], budget_bytes=64 * 1024) as dst:
        assert dst.names() == ("a_shared", "empty", "scalar", "weights")
        assert _same_bits(dst.view("a_shared"), shared)
        assert _same_bits(dst.view("scalar"), ckpt["scalar"])
        assert _same_bits(dst.view("empty"), ckpt["empty"])
        assert _same_bits(dst.view("weights"), ckpt["weights"])


def test_convert_rejects_reserved_dollar_f_alias_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A canonical alias named '$f' (reserved in canonical JSON) fails fast with
    DonorError(code='donor.invalid') BEFORE writing safetensors or viewing any tensors."""
    shared = torch.arange(8, dtype=torch.float32)
    p_alias = tmp_path / "dollar_f_alias.pt"
    torch.save({"$f": shared, "z_alias": shared}, p_alias)

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    view_called = 0
    write_called = 0

    def spy_write(*args: Any, **kwargs: Any) -> str:
        nonlocal write_called
        write_called += 1
        raise AssertionError("write_safetensors must not run when sidecar cannot be encoded")

    with (
        donor_mod.open(p_alias, budget_bytes=64 * 1024) as src,
        monkeypatch.context() as mp,
    ):
        orig_view = src.view

        def spy_view(name: str, region: object = None) -> torch.Tensor:
            nonlocal view_called
            view_called += 1
            return orig_view(name, region)

        mp.setattr(src, "view", spy_view)
        mp.setattr(_io, "write_safetensors", spy_write)

        with pytest.raises(DonorError) as ei:
            donor_mod.convert(src, out_dir / "fail_fast.safetensors")
        assert ei.value.code == "donor.invalid"

    assert view_called == 0
    assert write_called == 0
    assert list(out_dir.iterdir()) == []

    # Standalone (non-aliased) '$f' tensor has empty aliases dict and converts cleanly.
    p_solo = tmp_path / "dollar_f_solo.pt"
    torch.save({"$f": shared}, p_solo)
    solo_dest = out_dir / "solo.safetensors"
    with donor_mod.open(p_solo, budget_bytes=64 * 1024) as src_solo:
        donor_mod.convert(src_solo, solo_dest)
    sc = canonical_loads(solo_dest.with_suffix(".arah-convert.json").read_text(encoding="utf-8"))
    assert sc["aliases"] == {}
    with donor_mod.open(solo_dest, digest=sc["dest_sha256"], budget_bytes=64 * 1024) as dst:
        assert _same_bits(dst.view("$f"), shared)


def test_convert_rejects_view_metadata_mismatch_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If src.view() returns a tensor whose (dtype, shape) disagrees with src.info(),
    convert() fails cleanly with DonorError(code='donor.convert') and leaves zero temp files."""
    p = tmp_path / "mismatch.pt"
    torch.save({"w": torch.zeros((2, 3), dtype=torch.float32)}, p)
    dest = tmp_path / "mismatch.safetensors"

    with donor_mod.open(p, budget_bytes=64 * 1024) as src:
        monkeypatch.setattr(
            src,
            "view",
            lambda name, region=None: torch.zeros((3, 2), dtype=torch.float32),
        )
        with pytest.raises(DonorError, match="changed while") as ei:
            donor_mod.convert(src, dest)
        assert ei.value.code == "donor.convert"

    assert not dest.exists()
    assert not dest.with_suffix(".arah-convert.json").exists()
    assert _leftover_tmps(tmp_path) == []
