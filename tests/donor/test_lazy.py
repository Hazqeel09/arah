"""Tests for arah.donor.lazy: ImportedLazy, imported_lazy, and DonorResolver."""

from __future__ import annotations

import copy
import dataclasses
import gc
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

import arah
from arah._canonical import canonical_dumps, canonical_loads
from arah.donor import (
    Donor,
    DonorResolver,
    ImportedLazy,
    TensorInfo,
    imported_lazy,
)
from arah.donor import (
    open as open_donor,
)
from arah.errors import (
    BudgetError,
    CheckpointError,
    DonorDigestError,
    DonorError,
    RecipeError,
    ResidentBudgetError,
    StoreCorruptError,
)
from arah.module import audit, buffer, origin_of, records, weight
from arah.recipe import (
    EvalBudget,
    ImportCache,
    Recipe,
    Region,
    from_json,
    full,
    imported,
    to_json,
)
from arah.region import Slice
from arah.store import RecordObject, Store
from arah.tensor_id import TensorSpec, digest


def _write_st(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    save_file(tensors, str(path))
    return path


def _open_st(
    tmp_path: Path,
    tensors: dict[str, torch.Tensor],
    *,
    filename: str = "donor.safetensors",
    budget_bytes: int = 16 * 1024 * 1024,
) -> tuple[Path, Donor]:
    p = _write_st(tmp_path / filename, tensors)
    probe = open_donor(p, digest=None, budget_bytes=budget_bytes)
    dg = probe.pin()
    probe.close()
    return p, open_donor(p, digest=dg, budget_bytes=budget_bytes)


class _LayoutDemoDonor(Donor):
    """Minimal public-API Donor subclass simulating Task 4 logical names like 'qkv#q.h0'."""

    def __init__(self, inner: Donor, logical_map: dict[str, tuple[str, Region]]) -> None:
        # Delegate only via public API of inner; keep Donor isinstance contract.
        self._inner = inner
        self._logical_map = logical_map

    @property
    def digest(self) -> str:
        return self._inner.digest

    def info(self, name: str) -> TensorInfo:
        if name in self._logical_map:
            phys, reg = self._logical_map[name]
            base = self._inner.info(phys)
            sub_shape = reg.shape(base.shape)
            nbytes = int(torch.empty(sub_shape, dtype=base.dtype).numel() * base.dtype.itemsize)
            return TensorInfo(
                name=name,
                dtype=base.dtype,
                shape=sub_shape,
                file=base.file,
                offset=base.offset,
                nbytes=nbytes,
                stride=base.stride,
                storage_key=base.storage_key,
                extent_bytes=nbytes,
            )
        return self._inner.info(name)

    def view(self, name: str, region: object = None) -> torch.Tensor:
        if name in self._logical_map:
            phys, base_reg = self._logical_map[name]
            sub = self._inner.view(phys, base_reg)
            if region is None:
                return sub
            reg = region if isinstance(region, Region) else Region.parse(region, tuple(sub.shape))
            return sub[reg.apply(sub)]
        return self._inner.view(name, region)


class _TamperingDonor(Donor):
    """Public-API Donor subclass that returns altered bytes on view() while keeping digest."""

    def __init__(self, inner: Donor) -> None:
        self._inner = inner
        self.corrupt = False

    @property
    def digest(self) -> str:
        return self._inner.digest

    def info(self, name: str) -> TensorInfo:
        return self._inner.info(name)

    def view(self, name: str, region: object = None) -> torch.Tensor:
        t = self._inner.view(name, region)
        if self.corrupt:
            out = t.clone()
            out.view(-1)[0] = out.view(-1)[0] + 1
            return out
        return t


# --------------------------------------------------------------------------- required tests


def test_roundtrip_json_with_resolver(tmp_path: Path) -> None:
    w = torch.arange(24, dtype=torch.float32).reshape(4, 6) / 7.0
    path, donor = _open_st(tmp_path, {"lin.weight": w})
    try:
        lazy = imported_lazy(donor, "lin.weight")
        assert donor.resident_bytes() == 0
        assert lazy.kind == "imported_lazy"
        assert lazy.donor_digest == donor.digest
        assert lazy.name == "lin.weight"
        assert lazy.region is None
        assert lazy.spec == TensorSpec((4, 6), torch.float32)
        assert lazy.tensor_digest == digest(w)

        r = Recipe.of(lazy, why="inherit linear weight", author="alice")
        assert r.spec == TensorSpec((4, 6), torch.float32)
        d = r.to_json()
        # Verify canonical JSON shape of imported_lazy params.
        params = d["base"]["params"]
        assert set(params) == {"donor", "name", "region", "digest", "spec"}
        assert params["region"] is None
        text = canonical_dumps(d)

        # Round-trip with mapping, sequence, and .of() forms of DonorResolver.
        for resolver in (
            DonorResolver({donor.digest: donor}),
            DonorResolver([donor]),
            DonorResolver.of(donor),
        ):
            rebuilt = Recipe.from_json(canonical_loads(text), resolve_import=resolver)
            assert rebuilt == r
            assert hash(rebuilt) == hash(r)
            assert canonical_dumps(rebuilt.to_json()) == text
            assert donor.resident_bytes() == 0  # lazy: no bytes loaded on from_json

            out = rebuilt.materialize()
            assert donor.resident_bytes() == 0  # view dropped immediately after materialize
            assert out.dtype == torch.float32
            assert digest(out) == digest(w)
            assert torch.equal(out, w)

        # Equality & hashing exclude the live donor handle instance.
        donor2 = open_donor(path, digest=donor.digest, budget_bytes=16 * 1024 * 1024)
        try:
            lazy2 = imported_lazy(donor2, "lin.weight")
            assert lazy2 == lazy
            assert hash(lazy2) == hash(lazy)
        finally:
            donor2.close()
    finally:
        donor.close()


def test_wrong_donor_bytes_raise_digest(tmp_path: Path) -> None:
    w = torch.randn(4, 4, dtype=torch.float32)
    path, donor = _open_st(tmp_path, {"w": w})
    try:
        # 1. Tampered tensor_digest in JSON is caught lazily on materialize().
        lazy = imported_lazy(donor, "w")
        r = Recipe.of(lazy, why="pin", author="alice")
        bad_json = copy.deepcopy(r.to_json())
        bad_dg = "0" * 64 if lazy.tensor_digest != "0" * 64 else "1" * 64
        bad_json["base"]["params"]["digest"] = bad_dg
        loaded = Recipe.from_json(bad_json, resolve_import=DonorResolver.of(donor))
        with pytest.raises(DonorDigestError, match="digest mismatch"):
            loaded.materialize()
        assert donor.resident_bytes() == 0

        # 2. Tampered tensor values returned by a donor are caught by tensor_digest.
        tampering = _TamperingDonor(donor)
        lazy_t = imported_lazy(tampering, "w")
        tampering.corrupt = True
        with pytest.raises(DonorDigestError, match="digest mismatch"):
            lazy_t.evaluate((4, 4))

        # 3. Donor file modified on disk after open raises donor.changed on materialize.
        r_live = Recipe.of(imported_lazy(donor, "w"), why="live", author="alice")
        with path.open("r+b") as fh:
            fh.seek(-4, 2)
            orig = fh.read(4)
            fh.seek(-4, 2)
            fh.write(bytes(b ^ 0xFF for b in orig))
        with pytest.raises(DonorError) as exc_info:
            r_live.materialize()
        assert exc_info.value.code == "donor.changed"
        assert donor.resident_bytes() == 0
    finally:
        donor.close()


def test_origin_imported_and_audit_counts(tmp_path: Path) -> None:
    w = torch.randn(3, 5, dtype=torch.float32)
    b = torch.randn(3, dtype=torch.float32)
    _, donor = _open_st(tmp_path, {"w": w, "b": b})
    try:
        lazy_w = imported_lazy(donor, "w")
        lazy_b = imported_lazy(donor, "b")

        assert origin_of(Recipe.of(lazy_w, why="from donor", author="alice")) == "imported"
        # Composite expression containing ImportedLazy is still "imported".
        assert (
            origin_of(
                Recipe.of(
                    lazy_w + full(0.5, (3, 5)),
                    why="shifted donor",
                    author="alice",
                    dtype=torch.float32,
                )
            )
            == "imported"
        )
        # Authored base with an ImportedLazy overlay is also "imported".
        ov_recipe = Recipe.of(
            full(0.0, (3, 5)), why="zero base", author="alice", dtype=torch.float32
        ).overlay((slice(None), slice(None)), lazy_w, why="splice donor", author="alice")
        assert origin_of(ov_recipe) == "imported"

        class InheritedNet(arah.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = weight(lazy_w, why="donor weight", author="alice")
                self.b = weight(lazy_b, why="donor bias", author="alice")
                self.scale = weight(full(1.0, (3,)), why="authored scale", author="alice")

        m = InheritedNet()
        rep = audit(m)
        assert rep.ok
        assert rep.origins == {"w": "imported", "b": "imported", "scale": "authored"}
        assert "imported=2" in rep.summary()
        assert arah.verify(m).ok
        assert arah.drift(m) == []

        # copy.deepcopy on a model holding ImportedLazy records must succeed.
        m2 = copy.deepcopy(m)
        assert arah.drift(m2) == []
        assert records(m2)["w"].recipe == records(m)["w"].recipe
        assert torch.equal(m2.w, w)
    finally:
        donor.close()


def test_add_overlay_on_lazy_base_materializes_exactly(tmp_path: Path) -> None:
    base_t = torch.arange(1, 17, dtype=torch.float32).reshape(4, 4)
    _, donor = _open_st(tmp_path, {"mat": base_t})
    try:
        lazy = imported_lazy(donor, "mat")
        r = (
            Recipe.of(lazy, why="donor base", author="alice")
            .overlay((0, slice(0, 4)), full(10.0), why="set row 0", author="bob", op="set")
            .overlay(
                (slice(1, 3), slice(1, 3)), full(2.5), why="add inner", author="carol", op="add"
            )
            .overlay(
                (slice(2, 4), slice(0, 4)), full(0.5), why="halve bottom", author="dave", op="mul"
            )
        )

        # Manual float64 reference + single cast to float32.
        ref = base_t.to(torch.float64)
        ref[0, 0:4] = 10.0
        ref[1:3, 1:3] = ref[1:3, 1:3] + 2.5
        ref[2:4, 0:4] = ref[2:4, 0:4] * 0.5
        expected = ref.to(torch.float32)

        out = r.materialize()
        assert donor.resident_bytes() == 0
        assert torch.equal(out, expected)

        # Survives canonical JSON round-trip bit-identically.
        rebuilt = Recipe.from_json(r.to_json(), resolve_import=DonorResolver.of(donor))
        assert digest(rebuilt.materialize()) == digest(expected)
    finally:
        donor.close()


def test_resolver_required(tmp_path: Path) -> None:
    w = torch.randn(2, 3, dtype=torch.float32)
    _, donor = _open_st(tmp_path, {"w": w})
    _, other = _open_st(tmp_path, {"w": w + 1.0}, filename="other.safetensors")
    try:
        lazy = imported_lazy(donor, "w")
        r = Recipe.of(lazy, why="donor", author="alice")
        d = r.to_json()
        cd = to_json(lazy)

        # resolve_import=None
        with pytest.raises(RecipeError, match="DonorResolver") as e1:
            Recipe.from_json(d, resolve_import=None)
        assert "DonorResolver" in str(e1.value)

        with pytest.raises(RecipeError, match="DonorResolver"):
            from_json(cd, resolve_import=None)

        # Plain ImportCache (not DonorResolver)
        cache = ImportCache(lambda _dg: torch.zeros(1))
        with pytest.raises(RecipeError, match="DonorResolver"):
            Recipe.from_json(d, resolve_import=cache)
        with pytest.raises(RecipeError, match="DonorResolver"):
            from_json(cd, resolve_import=cache)

        # Plain callable
        with pytest.raises(RecipeError, match="DonorResolver"):
            Recipe.from_json(d, resolve_import=lambda _dg: torch.zeros(1))

        # DonorResolver missing this donor's digest
        with pytest.raises(DonorDigestError, match="not registered"):
            from_json(cd, resolve_import=DonorResolver.of(other))
        with pytest.raises(RecipeError, match="not registered"):
            Recipe.from_json(d, resolve_import=DonorResolver.of(other))
    finally:
        donor.close()
        other.close()


def test_budget_charged_during_materialize(tmp_path: Path) -> None:
    big = torch.randn(32, 32, dtype=torch.float32)  # 4096 bytes
    path, donor_ok = _open_st(tmp_path, {"big": big}, budget_bytes=64 * 1024)
    donor_tiny = open_donor(path, digest=donor_ok.digest, budget_bytes=1024)
    donor_exact = open_donor(path, digest=donor_ok.digest, budget_bytes=4096)
    try:
        # Tiny budget fails right in imported_lazy().
        with pytest.raises(ResidentBudgetError):
            imported_lazy(donor_tiny, "big")
        assert donor_tiny.resident_bytes() == 0

        # Build with generous donor, deserialize onto tiny donor -> fails on materialize.
        lazy = imported_lazy(donor_ok, "big")
        r_json = Recipe.of(lazy, why="big", author="alice").to_json()
        r_tiny = Recipe.from_json(r_json, resolve_import=DonorResolver.of(donor_tiny))
        with pytest.raises(ResidentBudgetError):
            r_tiny.materialize()
        assert donor_tiny.resident_bytes() == 0

        # Exact budget succeeds when nothing else is live, fails while a view is held.
        r_exact = Recipe.from_json(r_json, resolve_import=DonorResolver.of(donor_exact))
        live_view = donor_exact.view("big")
        assert donor_exact.resident_bytes() == 4096
        with pytest.raises(ResidentBudgetError):
            r_exact.materialize()
        del live_view
        gc.collect()
        assert donor_exact.resident_bytes() == 0

        out = r_exact.materialize()
        assert torch.equal(out, big)
        assert donor_exact.resident_bytes() == 0

        # EvalBudget static cost check also works on ImportedLazy.
        cost = lazy.cost()
        assert cost.peak_bytes > 0
        assert cost.element_ops > 0
        tiny_eval_budget = EvalBudget(peak_bytes=1024)
        with pytest.raises(BudgetError):
            r_exact.materialize(budget=tiny_eval_budget)
    finally:
        donor_ok.close()
        donor_tiny.close()
        donor_exact.close()


def test_blame_names_donor_and_region(tmp_path: Path) -> None:
    w = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    qkv = torch.arange(72, dtype=torch.float32).reshape(12, 6)
    _, donor = _open_st(tmp_path, {"layer.weight": w, "qkv": qkv, "qkv#q.h0": qkv[:2, :].clone()})
    try:
        short = donor.digest[:12]

        # 1. Whole tensor (region=None) + partial overlay.
        r_full = Recipe.of(
            imported_lazy(donor, "layer.weight"), why="base", author="alice"
        ).overlay((0, 0), full(99.0), why="patch corner", author="bob")
        hit = r_full.blame((0, 0))
        assert isinstance(hit, tuple)
        assert hit[0] == 0
        assert hit[1].why == "patch corner"
        assert r_full.blame((2, 3)) == f"donor:{short}/layer.weight"
        assert f"imported_lazy donor:{short}/layer.weight" in r_full.summary()

        # 2. Sliced tensor (region != None).
        r_slice = Recipe.of(
            imported_lazy(donor, "layer.weight", (slice(1, 3), slice(2, 6))),
            why="slice",
            author="alice",
        )
        assert r_slice.spec == TensorSpec((2, 4), torch.float32)
        assert r_slice.blame((0, 0)) == f"donor:{short}/layer.weight[1:3, 2:6]"
        assert f"donor:{short}/layer.weight[1:3, 2:6]" in r_slice.summary()
        assert torch.equal(r_slice.materialize(), w[1:3, 2:6])

        # 3. Logical name directly in safetensors ("qkv#q.h0").
        r_logical_direct = Recipe.of(imported_lazy(donor, "qkv#q.h0"), why="head 0", author="alice")
        assert r_logical_direct.blame((1, 2)) == f"donor:{short}/qkv#q.h0"
        assert torch.equal(r_logical_direct.materialize(), qkv[:2, :])

        # 4. Layout-wrapped Donor exposing logical name "qkv#q.h0" with a sub-region.
        layout_donor = _LayoutDemoDonor(
            donor,
            {"qkv#q.h0": ("qkv", Region((Slice(0, 4, 1), Slice(0, 6, 1))))},
        )
        lazy_head = imported_lazy(layout_donor, "qkv#q.h0", (slice(1, 3), slice(0, 4)))
        r_head = Recipe.of(lazy_head, why="head 0 slice", author="alice")
        assert r_head.blame((0, 0)) == f"donor:{short}/qkv#q.h0[1:3, 0:4]"
        assert torch.equal(r_head.materialize(), qkv[1:3, 0:4])
        rebuilt = Recipe.from_json(r_head.to_json(), resolve_import=DonorResolver.of(layout_donor))
        assert torch.equal(rebuilt.materialize(), qkv[1:3, 0:4])
        assert rebuilt.blame((0, 0)) == f"donor:{short}/qkv#q.h0[1:3, 0:4]"
    finally:
        donor.close()


def test_checkpoint_or_store_compat(tmp_path: Path) -> None:
    w = torch.randn(4, 4, dtype=torch.float32)
    extra_blob = torch.randn(4, dtype=torch.float32)
    _, donor = _open_st(tmp_path, {"w": w})
    try:

        class MixedNet(arah.Module):
            def __init__(self, init_w: Any, init_b: Any) -> None:
                super().__init__()
                self.w = weight(init_w, why="donor weight", author="alice")
                self.b = weight(init_b, why="embedded blob", author="alice")

        m = MixedNet(
            Recipe.of(imported_lazy(donor, "w"), why="donor weight", author="alice").overlay(
                (0, slice(None)), full(0.25), why="fix row 0", author="bob"
            ),
            imported(extra_blob, "local:blob"),
        )
        ckpt = tmp_path / "ckpt"
        manifest = arah.save(m, ckpt, allow_nonportable_class=True)
        assert manifest.origin_summary == "contains-imported"
        # Donor bytes are NOT duplicated into checkpoint imports; only the Imported blob is.
        assert list(manifest.imports) == [digest(extra_blob)]

        # Loading without donors= refuses with an actionable DonorResolver message.
        fresh_no_donor = MixedNet(full(0.0, (4, 4)), full(0.0, (4,)))
        with pytest.raises(CheckpointError, match="DonorResolver"):
            arah.load(fresh_no_donor, ckpt)

        # Loading with donors=[donor] (or DonorResolver) verifies and loads bit-identically.
        fresh = MixedNet(full(0.0, (4, 4)), full(0.0, (4,)))
        arah.load(fresh, ckpt, donors=[donor])
        assert torch.equal(fresh.w, m.w)
        assert torch.equal(fresh.b, m.b)
        assert arah.verify(fresh).ok
        assert arah.drift(fresh) == []
        assert donor.resident_bytes() == 0

        # Also works when passing DonorResolver directly to arah.load.
        fresh2 = MixedNet(full(0.0, (4, 4)), full(0.0, (4,)))
        arah.load(fresh2, ckpt, donors=DonorResolver.of(donor))
        assert torch.equal(fresh2.w, m.w)
        assert torch.equal(fresh2.b, m.b)

        # Store RecordObject + load_record compatibility.
        store_dir = tmp_path / "store"
        store_dir.mkdir()
        store = Store.init(store_dir)
        rec_w = records(m)["w"]
        store.put_tensor(m.w)
        ro = RecordObject(rec_w.to_json(), pin=rec_w.value_digest)
        store.put_json(ro)

        # Plain store.import_cache() refuses ImportedLazy with DonorResolver hint.
        with pytest.raises(StoreCorruptError, match="DonorResolver"):
            store.load_record(ro.oid, store.import_cache())

        # DonorResolver(ImportCache) loads the record cleanly through Store.load_record!
        resolver = DonorResolver([donor], resolver=store.get_tensor)
        loaded_rec = store.load_record(ro.oid, resolver)
        assert loaded_rec == rec_w
        assert torch.equal(loaded_rec.recipe.materialize(), m.w)
    finally:
        donor.close()


# --------------------------------------------------------------------------- additional coverage


@pytest.mark.parametrize(
    ("name", "tensor"),
    [
        ("bf16", torch.tensor([[1.5, -2.25], [0.125, 3.0]], dtype=torch.bfloat16)),
        ("fp16", torch.tensor([[0.5, -65504.0], [1e-4, 2.0]], dtype=torch.float16)),
        ("i64_exact", torch.tensor([[-(2**52), 0], [42, 2**52]], dtype=torch.int64)),
        ("i8", torch.tensor([[-128, -1], [0, 127]], dtype=torch.int8)),
        ("u8", torch.tensor([[0, 1], [128, 255]], dtype=torch.uint8)),
        ("flag", torch.tensor([[True, False], [False, True]], dtype=torch.bool)),
    ],
)
def test_non_float_and_narrow_dtypes_roundtrip_bit_identical(
    tmp_path: Path, name: str, tensor: torch.Tensor
) -> None:
    _, donor = _open_st(tmp_path, {name: tensor})
    try:
        lazy = imported_lazy(donor, name)
        assert lazy.spec == TensorSpec(tuple(tensor.shape), tensor.dtype)
        # Recipe.of must default dtype to the donor tensor's original dtype, not float32.
        r = Recipe.of(lazy, why="preserve dtype", author="alice")
        assert r.spec.dtype == tensor.dtype

        out = r.materialize()
        assert out.dtype == tensor.dtype
        assert digest(out) == digest(tensor)
        assert torch.equal(out, tensor)

        rebuilt = Recipe.from_json(r.to_json(), resolve_import=DonorResolver.of(donor))
        assert rebuilt == r
        assert digest(rebuilt.materialize()) == digest(tensor)
        assert donor.resident_bytes() == 0

        # Also works when bound as a buffer on an arah.Module.
        m = arah.Module()
        m.buf = buffer(r)
        assert audit(m).ok
        assert arah.verify(m).ok
    finally:
        donor.close()


def test_int64_above_exact_float64_limit_refused(tmp_path: Path) -> None:
    wide = torch.tensor([2**53 + 1, 0], dtype=torch.int64)
    _, donor = _open_st(tmp_path, {"wide": wide})
    try:
        with pytest.raises(RecipeError, match="2\\*\\*53"):
            imported_lazy(donor, "wide")
        assert donor.resident_bytes() == 0
    finally:
        donor.close()


def test_complex64_refused_cleanly(tmp_path: Path) -> None:
    # Safetensors has no complex64, so store complex64 in a torch zip archive.
    z = torch.tensor([1.0 + 2.0j, -3.5 + 0.25j], dtype=torch.complex64)
    ckpt_path = tmp_path / "complex.pt"
    torch.save({"z": z}, ckpt_path)
    donor = open_donor(ckpt_path, digest=None, budget_bytes=16 * 1024 * 1024)
    try:
        with pytest.raises(RecipeError, match="complex"):
            imported_lazy(donor, "z")
        assert donor.resident_bytes() == 0

        # Direct construction and hostile JSON also refuse complex64.
        with pytest.raises(RecipeError, match="complex"):
            ImportedLazy(
                donor_digest=donor.digest,
                name="z",
                region=None,
                tensor_digest="a" * 64,
                spec=TensorSpec((2,), torch.complex64),
                donor=donor,
            )
        hostile = {
            "kind": "imported_lazy",
            "params": {
                "donor": donor.digest,
                "name": "z",
                "region": None,
                "digest": "a" * 64,
                "spec": {"shape": [2], "dtype": "complex64"},
            },
        }
        with pytest.raises(RecipeError, match="complex"):
            from_json(hostile, resolve_import=DonorResolver.of(donor))
    finally:
        donor.close()


def test_closed_donor_raises_on_materialize(tmp_path: Path) -> None:
    w = torch.randn(3, 3, dtype=torch.float32)
    _, donor = _open_st(tmp_path, {"w": w})
    lazy = imported_lazy(donor, "w")
    r = Recipe.of(lazy, why="closed test", author="alice")
    donor.close()

    with pytest.raises(DonorError) as exc_info:
        r.materialize()
    assert exc_info.value.code == "donor.closed"

    with pytest.raises(DonorError) as exc_info2:
        imported_lazy(donor, "w")
    assert exc_info2.value.code == "donor.closed"


def test_multi_shard_donor(tmp_path: Path) -> None:
    w1 = torch.randn(4, 3, dtype=torch.float32)
    w2 = torch.randn(2, 5, dtype=torch.float16)
    s1 = _write_st(tmp_path / "model-00001-of-00002.safetensors", {"a.weight": w1})
    s2 = _write_st(tmp_path / "model-00002-of-00002.safetensors", {"b.weight": w2})
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(
        json.dumps(
            {
                "metadata": {"total_size": w1.nbytes + w2.nbytes},
                "weight_map": {"a.weight": s1.name, "b.weight": s2.name},
            }
        ),
        encoding="utf-8",
    )
    probe = open_donor(idx, digest=None, budget_bytes=16 * 1024 * 1024)
    dg = probe.pin()
    probe.close()
    donor = open_donor(idx, digest=dg, budget_bytes=16 * 1024 * 1024)
    try:
        la = imported_lazy(donor, "a.weight")
        lb = imported_lazy(donor, "b.weight", (slice(0, 2), slice(1, 4)))
        assert la.donor_digest == dg
        assert lb.donor_digest == dg

        ra = Recipe.of(la, why="shard 1", author="alice")
        rb = Recipe.of(lb, why="shard 2 slice", author="alice")
        resolver = DonorResolver.of(donor)
        ra2 = Recipe.from_json(ra.to_json(), resolve_import=resolver)
        rb2 = Recipe.from_json(rb.to_json(), resolve_import=resolver)

        assert torch.equal(ra2.materialize(), w1)
        assert torch.equal(rb2.materialize(), w2[0:2, 1:4])
        assert donor.resident_bytes() == 0
    finally:
        donor.close()


def test_composite_recipes_and_multi_donor_merge(tmp_path: Path) -> None:
    w1 = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    w2 = torch.arange(10, 16, dtype=torch.float32).reshape(2, 3)
    blob = torch.full((2, 3), 0.25, dtype=torch.float32)
    _, d1 = _open_st(tmp_path, {"w": w1}, filename="d1.safetensors")
    _, d2 = _open_st(tmp_path, {"w": w2}, filename="d2.safetensors")
    try:
        c1 = imported_lazy(d1, "w")
        c2 = imported_lazy(d2, "w")
        c_blob = imported(blob, "local:bias")

        merged = 0.5 * c1 + 0.5 * c2 + full(1.0, (2, 3)) + c_blob
        r = Recipe.of(merged, why="linear merge + bias", author="alice", dtype=torch.float32)
        assert origin_of(r) == "imported"

        expected = (
            0.5 * w1.to(torch.float64) + 0.5 * w2.to(torch.float64) + 1.0 + blob.to(torch.float64)
        ).to(torch.float32)
        assert torch.equal(r.materialize(), expected)

        blob_store = {c_blob.tensor_digest: blob.clone()}
        resolver = DonorResolver([d1, d2], resolver=blob_store.__getitem__)
        rebuilt = Recipe.from_json(r.to_json(), resolve_import=resolver)
        assert rebuilt == r
        assert torch.equal(rebuilt.materialize(), expected)

        # Transpose of ImportedLazy
        rt = Recipe.of(c1.T, why="transposed", author="alice", dtype=torch.float32)
        assert torch.equal(rt.materialize(), w1.T)
        assert d1.resident_bytes() == 0
        assert d2.resident_bytes() == 0
    finally:
        d1.close()
        d2.close()


def test_donor_resolver_validation_and_thread_safety(tmp_path: Path) -> None:
    w = torch.randn(2, 2, dtype=torch.float32)
    path, d1 = _open_st(tmp_path, {"w": w}, filename="d1.safetensors")
    d1_dup = open_donor(path, digest=d1.digest, budget_bytes=16 * 1024 * 1024)
    try:
        # Wrong digest key in mapping
        bad_key = "0" * 64 if d1.digest != "0" * 64 else "1" * 64
        with pytest.raises(DonorDigestError):
            DonorResolver({bad_key: d1})
        with pytest.raises(DonorDigestError):
            DonorResolver({"not-a-sha256": d1})

        # Non-str key or non-Donor value
        with pytest.raises(DonorError):
            DonorResolver({123: d1})  # type: ignore[dict-item]
        with pytest.raises(DonorError):
            DonorResolver({d1.digest: "not-a-donor"})  # type: ignore[dict-item]
        with pytest.raises(DonorError):
            DonorResolver(["not-a-donor"])  # type: ignore[list-item]
        with pytest.raises(DonorError):
            DonorResolver("not-a-sequence")  # type: ignore[arg-type]

        # Conflicting duplicate handles for same digest
        with pytest.raises(DonorError) as exc_info:
            DonorResolver([d1, d1_dup])
        assert exc_info.value.code == "donor.conflict"

        # Same handle twice is idempotent
        res = DonorResolver([d1, d1])
        assert res.donor(d1.digest) is d1
        assert isinstance(res, ImportCache)

        # Immutable internal mapping
        with pytest.raises(TypeError):
            res.donors[d1.digest] = d1  # type: ignore[index]

        # Malformed digest lookup
        with pytest.raises(DonorDigestError):
            res.donor("not-hex")

        # Concurrent lookups from multiple threads
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                for _ in range(50):
                    assert res.donor(d1.digest) is d1
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
    finally:
        d1.close()
        d1_dup.close()


def test_hostile_json_params_rejected(tmp_path: Path) -> None:
    w = torch.randn(4, 4, dtype=torch.float32)
    _, donor = _open_st(tmp_path, {"w": w})
    try:
        lazy = imported_lazy(donor, "w", (slice(0, 2), slice(1, 4)))
        good = to_json(lazy)
        resolver = DonorResolver.of(donor)

        def mutate(fn: Any) -> dict[str, Any]:
            d = copy.deepcopy(good)
            fn(d)
            return d

        bad_cases: list[tuple[str, dict[str, Any]]] = [
            ("extra key", mutate(lambda d: d["params"].update(extra=1))),
            ("missing donor", mutate(lambda d: d["params"].pop("donor"))),
            ("missing name", mutate(lambda d: d["params"].pop("name"))),
            ("missing region", mutate(lambda d: d["params"].pop("region"))),
            ("missing digest", mutate(lambda d: d["params"].pop("digest"))),
            ("missing spec", mutate(lambda d: d["params"].pop("spec"))),
            ("bad donor hex", mutate(lambda d: d["params"].update(donor="XYZ" + "0" * 61))),
            ("uppercase donor", mutate(lambda d: d["params"].update(donor=donor.digest.upper()))),
            ("int donor", mutate(lambda d: d["params"].update(donor=42))),
            ("nul name", mutate(lambda d: d["params"].update(name="a\x00b"))),
            ("surrogate name", mutate(lambda d: d["params"].update(name="\ud800"))),
            ("int name", mutate(lambda d: d["params"].update(name=7))),
            ("bad digest", mutate(lambda d: d["params"].update(digest="short"))),
            ("region list", mutate(lambda d: d["params"].update(region=[]))),
            (
                "region non-canonical slice",
                mutate(
                    lambda d: d["params"].update(
                        region={"axes": [{"slice": [0, 4, 2]}, {"slice": [1, 4, 1]}]}
                    )
                ),
            ),
            (
                "region shape mismatch spec",
                mutate(
                    lambda d: d["params"].update(
                        region={"axes": [{"slice": [0, 3, 1]}, {"slice": [1, 4, 1]}]}
                    )
                ),
            ),
            ("spec not dict", mutate(lambda d: d["params"].update(spec=["float32"]))),
            (
                "spec extra key",
                mutate(lambda d: d["params"]["spec"].update(extra=True)),
            ),
            (
                "spec bool shape",
                mutate(lambda d: d["params"]["spec"].update(shape=[True, 3])),
            ),
        ]

        for _label, payload in bad_cases:
            with pytest.raises(RecipeError, match="params"):
                from_json(payload, resolve_import=resolver)
            # Even with resolve_import=None, extra keys or bad fields fail with RecipeError.
            with pytest.raises(RecipeError):
                from_json(payload, resolve_import=None)

        # replace() is unsupported on ImportedLazy (private donor handle).
        with pytest.raises(RecipeError, match="replace"):
            dataclasses.replace(lazy, name="other")
        with pytest.raises(RecipeError, match="replace"):
            copy.replace(lazy, name="other")

        # Direct construction without donor fails with RecipeError.
        with pytest.raises(RecipeError, match="Donor"):
            ImportedLazy(
                donor_digest=donor.digest,
                name="w",
                region=None,
                tensor_digest=lazy.tensor_digest,
                spec=TensorSpec((4, 4), torch.float32),
            )
    finally:
        donor.close()


def test_imported_lazy_validates_inputs(tmp_path: Path) -> None:
    w = torch.randn(3, 4, dtype=torch.float32)
    _, donor = _open_st(tmp_path, {"w": w})
    try:
        with pytest.raises(DonorError) as e_not_donor:
            imported_lazy("not-a-donor", "w")  # type: ignore[arg-type]
        assert e_not_donor.value.code == "donor.invalid"

        with pytest.raises(DonorError) as e_nul:
            imported_lazy(donor, "a\x00b")
        assert e_nul.value.code == "donor.invalid"

        with pytest.raises(DonorError) as e_surr:
            imported_lazy(donor, "\ud800")
        assert e_surr.value.code == "donor.invalid"

        with pytest.raises(DonorError) as e_non_str:
            imported_lazy(donor, 123)  # type: ignore[arg-type]
        assert e_non_str.value.code == "donor.invalid"

        # Empty name is allowed syntactically and delegated to donor.info -> donor.not_found.
        with pytest.raises(DonorError) as e_empty:
            imported_lazy(donor, "")
        assert e_empty.value.code == "donor.not_found"

        with pytest.raises(DonorError) as e_missing:
            imported_lazy(donor, "missing_tensor")
        assert e_missing.value.code == "donor.not_found"

        with pytest.raises(arah.errors.RegionError):
            imported_lazy(donor, "w", (0, 10))
        with pytest.raises(arah.errors.RegionError):
            imported_lazy(donor, "w", Region((Slice(0, 10, 1), Slice(0, 1, 1))))
    finally:
        donor.close()


def test_empty_and_scalar_tensors_and_fancy_index_region(tmp_path: Path) -> None:
    scalar = torch.tensor(3.5, dtype=torch.float32)
    mat = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    empty = torch.empty((0, 3), dtype=torch.float32)
    _, donor = _open_st(tmp_path, {"scalar": scalar, "mat": mat, "empty": empty})
    try:
        resolver = DonorResolver.of(donor)

        # 0-D scalar
        ls = imported_lazy(donor, "scalar")
        rs = Recipe.of(ls, why="scalar", author="alice")
        assert torch.equal(rs.materialize(), scalar)
        assert torch.equal(
            Recipe.from_json(rs.to_json(), resolve_import=resolver).materialize(), scalar
        )

        # Empty tensor
        le = imported_lazy(donor, "empty")
        re_ = Recipe.of(le, why="empty", author="alice")
        assert torch.equal(re_.materialize(), empty)
        assert torch.equal(
            Recipe.from_json(re_.to_json(), resolve_import=resolver).materialize(), empty
        )

        # Non-uniform fancy index region
        lf = imported_lazy(donor, "mat", ([0, 2, 3], [1, 4]))
        rf = Recipe.of(lf, why="fancy", author="alice")
        expected = mat[[0, 2, 3]][:, [1, 4]]
        assert torch.equal(rf.materialize(), expected)
        assert torch.equal(
            Recipe.from_json(rf.to_json(), resolve_import=resolver).materialize(), expected
        )
        assert rf.blame((0, 0)) == f"donor:{donor.digest[:12]}/mat[{{0,2,3}}, {{1,4}}]"
        assert donor.resident_bytes() == 0
    finally:
        donor.close()


# --------------------------------------------------------------------------- regression tests


def test_bare_and_special_tensor_names_end_to_end(tmp_path: Path) -> None:
    """H1: bare torch.save tensor ('') and special safetensors keys ('', ' ', '.weight') work."""
    bare = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    bare_path = tmp_path / "bare.pt"
    torch.save(bare, bare_path)

    probe = open_donor(bare_path, digest=None, budget_bytes=16 * 1024 * 1024)
    bare_dg = probe.pin()
    probe.close()
    bare_donor = open_donor(bare_path, digest=bare_dg, budget_bytes=16 * 1024 * 1024)
    try:
        assert bare_donor.names() == ("",)
        short = bare_donor.digest[:12]

        lazy_full = imported_lazy(bare_donor, "")
        r_full = Recipe.of(lazy_full, why="bare tensor", author="alice")
        assert r_full.blame((0, 0)) == f"donor:{short}/"
        assert f"imported_lazy donor:{short}/" in r_full.summary()
        assert torch.equal(r_full.materialize(), bare)

        rebuilt_full = Recipe.from_json(
            r_full.to_json(), resolve_import=DonorResolver.of(bare_donor)
        )
        assert rebuilt_full == r_full
        assert torch.equal(rebuilt_full.materialize(), bare)

        lazy_slice = imported_lazy(bare_donor, "", (slice(0, 2), slice(1, 4)))
        r_slice = Recipe.of(lazy_slice, why="bare slice", author="alice")
        assert r_slice.blame((0, 0)) == f"donor:{short}/[0:2, 1:4]"
        assert f"donor:{short}/[0:2, 1:4]" in r_slice.summary()
        assert torch.equal(r_slice.materialize(), bare[0:2, 1:4])

        class BareNet(arah.Module):
            def __init__(self, init_w: Any) -> None:
                super().__init__()
                self.w = (
                    weight(init_w)
                    if isinstance(init_w, Recipe)
                    else weight(init_w, why="bare tensor", author="alice")
                )

        m = BareNet(r_full)
        ckpt = tmp_path / "bare_ckpt"
        arah.save(m, ckpt, allow_nonportable_class=True)
        fresh = BareNet(full(0.0, (3, 4)))
        arah.load(fresh, ckpt, donors=[bare_donor])
        assert torch.equal(fresh.w, bare)
        assert arah.verify(fresh).ok
        assert bare_donor.resident_bytes() == 0
    finally:
        bare_donor.close()

    # Safetensors with '', ' ', '   ', and '.weight'.
    special_tensors = {
        "": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        " ": torch.arange(6, 12, dtype=torch.float32).reshape(2, 3),
        "   ": torch.arange(12, 18, dtype=torch.float32).reshape(2, 3),
        ".weight": torch.arange(18, 24, dtype=torch.float32).reshape(2, 3),
    }
    _, st_donor = _open_st(tmp_path, special_tensors, filename="special.safetensors")
    try:
        short = st_donor.digest[:12]
        resolver = DonorResolver.of(st_donor)

        class SpecialNet(arah.Module):
            def __init__(self, a: Any, b: Any, c: Any, d: Any) -> None:
                super().__init__()
                self.a = (
                    weight(a)
                    if isinstance(a, Recipe)
                    else weight(a, why="empty key", author="alice")
                )
                self.b = (
                    weight(b)
                    if isinstance(b, Recipe)
                    else weight(b, why="single space key", author="alice")
                )
                self.c = (
                    weight(c)
                    if isinstance(c, Recipe)
                    else weight(c, why="spaces key", author="alice")
                )
                self.d = (
                    weight(d)
                    if isinstance(d, Recipe)
                    else weight(d, why="leading dot key", author="alice")
                )

        built: dict[str, Recipe] = {}
        for key, expected in special_tensors.items():
            lazy = imported_lazy(st_donor, key)
            rec = Recipe.of(lazy, why=f"key {key!r}", author="alice")
            assert rec.blame((0, 0)) == f"donor:{short}/{key}"
            assert f"donor:{short}/" in rec.summary()
            rebuilt = Recipe.from_json(
                canonical_loads(canonical_dumps(rec.to_json())),
                resolve_import=resolver,
            )
            assert rebuilt == rec
            assert torch.equal(rebuilt.materialize(), expected)
            built[key] = rec

        m_st = SpecialNet(built[""], built[" "], built["   "], built[".weight"])
        st_ckpt = tmp_path / "special_ckpt"
        arah.save(m_st, st_ckpt, allow_nonportable_class=True)
        fresh_st = SpecialNet(
            full(0.0, (2, 3)), full(0.0, (2, 3)), full(0.0, (2, 3)), full(0.0, (2, 3))
        )
        arah.load(fresh_st, st_ckpt, donors=[st_donor])
        assert torch.equal(fresh_st.a, special_tensors[""])
        assert torch.equal(fresh_st.b, special_tensors[" "])
        assert torch.equal(fresh_st.c, special_tensors["   "])
        assert torch.equal(fresh_st.d, special_tensors[".weight"])
        assert arah.verify(fresh_st).ok
        assert st_donor.resident_bytes() == 0
    finally:
        st_donor.close()


def test_fresh_process_import_arah_registers_imported_lazy_and_off_posix_safe(
    tmp_path: Path,
) -> None:
    """H2: fresh process with only `import arah` registers imported_lazy and is off-POSIX safe."""
    w = torch.randn(3, 4, dtype=torch.float32)
    _, donor = _open_st(tmp_path, {"w": w})
    try:

        class FreshNet(arah.Module):
            def __init__(self, init_w: Any) -> None:
                super().__init__()
                self.w = (
                    weight(init_w)
                    if isinstance(init_w, Recipe)
                    else weight(init_w, why="donor weight", author="alice")
                )

        lazy = imported_lazy(donor, "w")
        r = Recipe.of(lazy, why="donor weight", author="alice")
        m = FreshNet(r)
        ckpt = tmp_path / "ckpt"
        arah.save(m, ckpt, allow_nonportable_class=True)

        recipe_path = tmp_path / "recipe.json"
        recipe_path.write_text(canonical_dumps(r.to_json()), encoding="utf-8")

        store_dir = tmp_path / "store"
        store_dir.mkdir()
        store = Store.init(store_dir)
        rec_w = records(m)["w"]
        store.put_tensor(m.w)
        ro = RecordObject(rec_w.to_json(), pin=rec_w.value_digest)
        store.put_json(ro)
        oid = ro.oid
        store.close()
    finally:
        donor.close()

    # 1. Fresh subprocess importing ONLY `arah` (never `arah.donor`).
    probe_script = f"""
import sys
import arah
from arah._canonical import canonical_loads
from arah.errors import RecipeError, StoreCorruptError, StoreError

assert "imported_lazy" in arah.recipe.registered_kinds()
assert "arah.store" not in sys.modules
assert "arah.donor.handle" not in sys.modules

d = canonical_loads(open({str(recipe_path)!r}, encoding="utf-8").read())

# Recipe.from_json with resolve_import=None gives DonorResolver hint, never unknown kind.
try:
    arah.Recipe.from_json(d, resolve_import=None)
    raise AssertionError("expected RecipeError")
except RecipeError as exc:
    assert "DonorResolver" in str(exc), str(exc)
    assert "unknown construction kind" not in str(exc), str(exc)

# recipe.from_json with resolve_import=None gives DonorResolver hint.
try:
    arah.recipe.from_json(d["base"], resolve_import=None)
    raise AssertionError("expected RecipeError")
except RecipeError as exc:
    assert "DonorResolver" in str(exc), str(exc)
    assert "unknown construction kind" not in str(exc), str(exc)

# Store.load_record gives DonorResolver hint (never store.unsupported_format).
from arah.store import Store
st = Store.open({str(store_dir)!r})
try:
    try:
        st.load_record({oid!r}, st.import_cache())
        raise AssertionError("expected StoreCorruptError")
    except StoreCorruptError as exc:
        assert "DonorResolver" in str(exc), str(exc)
    except StoreError as exc:
        raise AssertionError(f"unexpected StoreError (code={{exc.code}}): {{exc}}")
finally:
    st.close()
"""
    res = subprocess.run(
        [sys.executable, "-c", probe_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"

    # 1b. Verify `arah.load(model, ckpt)` (with donors=None) in a fresh process.
    # Re-write manifest model_class to `__main__:FreshNet` in a copy so load reaches record parse.
    ckpt_main = tmp_path / "ckpt_main"
    ckpt_main.mkdir()
    (ckpt_main / "weights.safetensors").write_bytes((ckpt / "weights.safetensors").read_bytes())
    m_dict = canonical_loads((ckpt / "manifest.json").read_text(encoding="utf-8"))
    m_dict["model_class"] = "__main__:FreshNet"
    (ckpt_main / "manifest.json").write_text(canonical_dumps(m_dict), encoding="utf-8")

    load_script = f"""
import sys
import arah
from arah.errors import CheckpointError

assert "imported_lazy" in arah.recipe.registered_kinds()
assert "arah.store" not in sys.modules
assert "arah.donor.handle" not in sys.modules

class FreshNet(arah.Module):
    def __init__(self):
        super().__init__()
        self.w = arah.weight(arah.recipe.full(0.0, (3, 4)), why="init", author="alice")

try:
    arah.load(FreshNet(), {str(ckpt_main)!r})
    raise AssertionError("expected CheckpointError")
except CheckpointError as exc:
    assert "DonorResolver" in str(exc), str(exc)
    assert "unknown construction kind" not in str(exc), str(exc)
"""
    res_load = subprocess.run(
        [sys.executable, "-c", load_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_load.returncode == 0, f"stdout={res_load.stdout}\nstderr={res_load.stderr}"

    # 2. Fresh subprocess simulating a non-POSIX platform (no fcntl, no POSIX O_* flags).
    off_posix_script = """
import os, sys
sys.modules["fcntl"] = None
for attr in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC", "O_DIRECTORY"):
    if hasattr(os, attr):
        delattr(os, attr)
import arah
assert "imported_lazy" in arah.recipe.registered_kinds()
assert "arah.store" not in sys.modules
assert "arah.donor.handle" not in sys.modules
"""
    res_posix = subprocess.run(
        [sys.executable, "-c", off_posix_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_posix.returncode == 0, f"stdout={res_posix.stdout}\nstderr={res_posix.stderr}"


def test_resident_budget_released_inside_except_on_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H3: resident_bytes() == 0 inside except blocks on wide-int, digest, and hash errors."""
    w_i64 = torch.tensor([2**53 + 1, 0, 1, 2], dtype=torch.int64)  # 32 bytes
    w_u64 = torch.tensor([2**53 + 1, 0, 1, 2], dtype=torch.uint64)  # 32 bytes
    high_u64 = torch.tensor([2**63 + 7, 0, 1, 2], dtype=torch.uint64)  # 32 bytes
    other = torch.arange(8, dtype=torch.float32)  # 32 bytes

    # Tight budget: fits ONLY one 32-byte tensor at a time.
    _, donor = _open_st(
        tmp_path,
        {"i64": w_i64, "u64": w_u64, "high_u64": high_u64, "other": other},
        filename="tight.safetensors",
        budget_bytes=32,
    )

    def _check_no_leak_while_exc_alive(exc_type: type[BaseException], substr: str, fn: Any) -> None:
        caught = False
        try:
            fn()
        except exc_type as exc:
            caught = True
            msg = str(exc)
            # While `exc` (and `exc.__traceback__`) is still live in this frame,
            # resident_bytes() must be 0 and another full-budget view must succeed.
            gc.collect()
            assert donor.resident_bytes() == 0, f"leaked {donor.resident_bytes()} bytes on {msg}"
            v = donor.view("other")
            assert donor.resident_bytes() == 32
            del v
            gc.collect()
            assert donor.resident_bytes() == 0
            assert substr in msg
        assert caught, f"expected {exc_type.__name__} containing {substr!r}"

    try:
        resolver = DonorResolver.of(donor)

        # 1. imported_lazy wide int64 / uint64 refusals: budget free INSIDE except block.
        for name in ("i64", "u64", "high_u64"):
            _check_no_leak_while_exc_alive(
                RecipeError,
                "2**53",
                lambda n=name: imported_lazy(donor, n),
            )

        # 2. ImportedLazy._evaluate / Recipe.materialize wide int64 / uint64 refusals.
        for name, tensor in (("i64", w_i64), ("u64", w_u64), ("high_u64", high_u64)):
            dtype_str = str(tensor.dtype).split(".")[-1]
            recipe_json = {
                "format": "arah-recipe-v1",
                "spec": {"shape": [4], "dtype": dtype_str},
                "base": {
                    "kind": "imported_lazy",
                    "params": {
                        "donor": donor.digest,
                        "name": name,
                        "region": None,
                        "digest": digest(tensor),
                        "spec": {"shape": [4], "dtype": dtype_str},
                    },
                },
                "why": "wide int test",
                "author": "alice",
                "overlays": [],
            }
            r = Recipe.from_json(recipe_json, resolve_import=resolver)
            assert donor.resident_bytes() == 0
            _check_no_leak_while_exc_alive(RecipeError, "2**53", r.materialize)

        # 3. ImportedLazy._evaluate DonorDigestError: budget free INSIDE except block.
        bad_recipe_json = {
            "format": "arah-recipe-v1",
            "spec": {"shape": [8], "dtype": "float32"},
            "base": {
                "kind": "imported_lazy",
                "params": {
                    "donor": donor.digest,
                    "name": "other",
                    "region": None,
                    "digest": "0" * 64,
                    "spec": {"shape": [8], "dtype": "float32"},
                },
            },
            "why": "digest mismatch test",
            "author": "alice",
            "overlays": [],
        }
        r_bad = Recipe.from_json(bad_recipe_json, resolve_import=resolver)
        _check_no_leak_while_exc_alive(DonorDigestError, "digest mismatch", r_bad.materialize)

        # 4. Unexpected error inside tensor_id.digest while val is live in both paths.
        r_good = Recipe.of(imported_lazy(donor, "other"), why="good", author="alice")

        def _boom(t: torch.Tensor) -> str:
            # Intentionally hold a local ref in child frame to test clear_frames.
            _keep = t
            raise RuntimeError(f"injected digest failure ({_keep.shape})")

        monkeypatch.setattr("arah.tensor_id.digest", _boom)
        _check_no_leak_while_exc_alive(
            RuntimeError,
            "injected digest failure",
            lambda: imported_lazy(donor, "other"),
        )
        _check_no_leak_while_exc_alive(
            RuntimeError,
            "injected digest failure",
            r_good.materialize,
        )
    finally:
        donor.close()


def test_from_params_validates_donor_metadata_lazily(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M1: hostile name, OOB/wrong-rank region, forged dtype/shape fail at from_json with 0 I/O."""
    w = torch.randn(4, 4, dtype=torch.float32)
    _, donor = _open_st(tmp_path, {"w": w})
    try:
        lazy = imported_lazy(donor, "w")
        base_json = to_json(lazy)
        resolver = DonorResolver.of(donor)

        view_calls = 0
        orig_view = donor.view

        def _counting_view(*args: Any, **kwargs: Any) -> torch.Tensor:
            nonlocal view_calls
            view_calls += 1
            return orig_view(*args, **kwargs)

        monkeypatch.setattr(donor, "view", _counting_view)

        def mutate(fn: Any) -> dict[str, Any]:
            d = copy.deepcopy(base_json)
            fn(d)
            return d

        hostile_cases: list[tuple[str, str, dict[str, Any]]] = [
            ("missing name", "params.name", mutate(lambda d: d["params"].update(name="missing"))),
            ("absent empty name", "params.name", mutate(lambda d: d["params"].update(name=""))),
            ("absent spaces name", "params.name", mutate(lambda d: d["params"].update(name="   "))),
            (
                "oob slice region",
                "params.region",
                mutate(
                    lambda d: d["params"].update(
                        region={"axes": [{"slice": [0, 5, 1]}, {"slice": [0, 4, 1]}]},
                        spec={"shape": [5, 4], "dtype": "float32"},
                    )
                ),
            ),
            (
                "oob index region",
                "params.region",
                mutate(
                    lambda d: d["params"].update(
                        region={"axes": [{"index": [0, 4]}, {"slice": [0, 4, 1]}]},
                        spec={"shape": [2, 4], "dtype": "float32"},
                    )
                ),
            ),
            (
                "wrong-rank region",
                "params.region",
                mutate(
                    lambda d: d["params"].update(
                        region={"axes": [{"slice": [0, 2, 1]}]},
                        spec={"shape": [2], "dtype": "float32"},
                    )
                ),
            ),
            (
                "forged dtype",
                "params.spec",
                mutate(lambda d: d["params"].update(spec={"shape": [4, 4], "dtype": "float64"})),
            ),
            (
                "forged shape with region=None",
                "params.spec",
                mutate(lambda d: d["params"].update(spec={"shape": [2, 2], "dtype": "float32"})),
            ),
        ]

        for label, expected_field, payload in hostile_cases:
            with pytest.raises(RecipeError, match=expected_field):
                from_json(payload, resolve_import=resolver)
            assert view_calls == 0, f"{label} triggered donor.view()!"
            assert donor.resident_bytes() == 0

        # Direct construction also refuses forged metadata without reading bytes.
        with pytest.raises(RecipeError, match="float32"):
            ImportedLazy(
                donor_digest=donor.digest,
                name="w",
                region=None,
                tensor_digest=lazy.tensor_digest,
                spec=TensorSpec((4, 4), torch.float64),
                donor=donor,
            )
        with pytest.raises(RecipeError, match="not found"):
            ImportedLazy(
                donor_digest=donor.digest,
                name="missing",
                region=None,
                tensor_digest=lazy.tensor_digest,
                spec=TensorSpec((4, 4), torch.float32),
                donor=donor,
            )
        assert view_calls == 0
        assert donor.resident_bytes() == 0
    finally:
        donor.close()


def test_closed_donor_rejected_fail_fast(tmp_path: Path) -> None:
    """L1: closed Donor handles fail fast in DonorResolver, from_json, ImportedLazy, and load."""
    w = torch.randn(3, 3, dtype=torch.float32)
    _, donor = _open_st(tmp_path, {"w": w})
    dg = donor.digest
    lazy = imported_lazy(donor, "w")
    r = Recipe.of(lazy, why="closed fail-fast", author="alice")
    cd = to_json(lazy)
    rd = r.to_json()

    class ClosedNet(arah.Module):
        def __init__(self, init_w: Any) -> None:
            super().__init__()
            self.w = (
                weight(init_w)
                if isinstance(init_w, Recipe)
                else weight(init_w, why="closed fail-fast", author="alice")
            )

    ckpt = tmp_path / "closed_ckpt"
    arah.save(ClosedNet(r), ckpt, allow_nonportable_class=True)

    # Create a resolver while donor is still open, then close donor.
    resolver = DonorResolver.of(donor)
    donor.close()

    # 1. Constructing a new DonorResolver with a closed donor fails fast.
    for build in (
        lambda: DonorResolver([donor]),
        lambda: DonorResolver({dg: donor}),
        lambda: DonorResolver.of(donor),
    ):
        with pytest.raises(DonorError) as ei:
            build()
        assert ei.value.code == "donor.closed"

    # 2. Existing resolver whose donor was subsequently closed fails fast on lookup & from_json.
    with pytest.raises(DonorError) as ei_lookup:
        resolver.donor(dg)
    assert ei_lookup.value.code == "donor.closed"

    with pytest.raises(DonorError) as ei_from_json:
        from_json(cd, resolve_import=resolver)
    assert ei_from_json.value.code == "donor.closed"

    with pytest.raises(RecipeError, match="closed"):
        Recipe.from_json(rd, resolve_import=resolver)

    with pytest.raises(DonorError) as ei_direct:
        ImportedLazy(
            donor_digest=dg,
            name="w",
            region=None,
            tensor_digest=lazy.tensor_digest,
            spec=lazy.spec,
            donor=donor,
        )
    assert ei_direct.value.code == "donor.closed"

    # 3. arah.load with closed donor or resolver fails fast with CheckpointError.
    for arg in ([donor], resolver):
        with pytest.raises(CheckpointError, match="closed"):
            arah.load(ClosedNet(full(0.0, (3, 3))), ckpt, donors=arg)
