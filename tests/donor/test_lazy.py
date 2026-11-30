"""Tests for arah.donor.lazy: ImportedLazy, imported_lazy, and DonorResolver."""

from __future__ import annotations

import copy
import dataclasses
import gc
import json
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
        manifest = arah.save(m, ckpt)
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
            ("empty name", mutate(lambda d: d["params"].update(name=""))),
            ("blank name", mutate(lambda d: d["params"].update(name="   "))),
            ("nul name", mutate(lambda d: d["params"].update(name="a\x00b"))),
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
        with pytest.raises(DonorError):
            imported_lazy("not-a-donor", "w")  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            imported_lazy(donor, "")
        with pytest.raises(DonorError):
            imported_lazy(donor, "missing_tensor")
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
