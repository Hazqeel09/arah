"""Tests for arah.eval.cache (PredictionCache & CachedPredictionEntry)."""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from arah.errors import EvalError
from arah.eval.cache import (
    HARDWARE_TIERS,
    CachedPredictionEntry,
    HardwareTier,
    PredictionCache,
)


def test_cache_module_zero_eager_torch_fcntl_store_or_scipy() -> None:
    import arah.eval.cache as cache_mod

    tree = ast.parse(inspect.getsource(cache_mod))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for forbidden in ("torch", "fcntl", "arah.store", "arah._io", "scipy"):
        assert not any(m == forbidden or m.startswith(f"{forbidden}.") for m in imported)

    code = (
        "import sys, tempfile\n"
        "sys.modules['fcntl'] = None\n"
        "import arah.eval.cache as c\n"
        "assert sys.modules['fcntl'] is None\n"
        "assert 'arah.store' not in sys.modules\n"
        "with tempfile.TemporaryDirectory() as d:\n"
        "    cache = c.PredictionCache(d)\n"
        "    entry = cache.put([1.0, 2.0, 3.0], stream_name='s0', model_digest='m0', "
        "dataset_digest='d0', hardware_tier='cpu')\n"
        "    vals, meta = cache.get(entry.cache_key)\n"
        "    assert meta.cache_key == entry.cache_key\n"
        "    assert vals.tolist() == [1.0, 2.0, 3.0]\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_in_memory_and_disk_roundtrip_all_tiers(tmp_path: Path) -> None:
    mem_cache = PredictionCache()
    disk_cache = PredictionCache(cache_dir=tmp_path)

    for idx, tier in enumerate(HARDWARE_TIERS):
        arr = np.array([[0.1 * (idx + 1), -0.0], [1e-200, 1e200]], dtype=np.float64)
        cfg = {"seed": idx, "temp": 0.1, "nested": {"flag": True, "tags": ["a", "b"]}}
        meta_in = {"note": f"tier-{tier}", "step": idx}

        e_mem = mem_cache.put(
            arr,
            stream_name=f"stream_{tier}",
            model_digest=f"model_{idx}",
            dataset_digest="dataset_panel_0",
            config=cfg,
            hardware_tier=tier,
            compute_seconds=1.5 * (idx + 1),
            cost_usd=2.25 * (idx + 1),
            metadata=meta_in,
        )
        e_disk = disk_cache.put(
            arr,
            stream_name=f"stream_{tier}",
            model_digest=f"model_{idx}",
            dataset_digest="dataset_panel_0",
            config=cfg,
            hardware_tier=tier,
            compute_seconds=1.5 * (idx + 1),
            cost_usd=2.25 * (idx + 1),
            metadata=meta_in,
        )
        assert e_mem.cache_key == e_disk.cache_key
        assert e_mem.payload_digest == e_disk.payload_digest
        assert isinstance(e_mem.metadata, MappingProxyType)
        assert e_mem.shape == (2, 2)
        assert e_mem.dtype == "float64"
        json.dumps(e_mem.to_json(), allow_nan=False)

        # Mutating caller input must not affect cached payload
        arr[0, 0] = 999.0
        vals_mem, got_mem = mem_cache.get(e_mem.cache_key)
        assert vals_mem[0, 0] == pytest.approx(0.1 * (idx + 1))
        assert str(vals_mem[0, 1]) == "0.0"  # -0.0 canonicalized to +0.0
        assert got_mem == e_mem

        # Mutating returned array must not corrupt cache
        vals_mem[0, 0] = -123.0
        vals_mem2, _ = mem_cache.get(e_mem.cache_key)
        assert vals_mem2[0, 0] == pytest.approx(0.1 * (idx + 1))

    # Reload completely fresh cache instance from disk
    reloaded = PredictionCache(cache_dir=tmp_path)
    listed = reloaded.list_entries()
    assert len(listed) == len(HARDWARE_TIERS)
    for entry in listed:
        assert reloaded.has(entry.cache_key)
        vals, meta = reloaded.get(entry.cache_key, verify_digest=True)
        assert meta == entry
        assert vals.shape == (2, 2)
        assert np.all(np.isfinite(vals))

    # Verify atomic persistence left zero temp files behind
    tmp_leftovers = [p for p in tmp_path.iterdir() if ".tmp." in p.name]
    assert tmp_leftovers == []


def test_immutability_idempotence_and_collision_rejection(tmp_path: Path) -> None:
    cache = PredictionCache(cache_dir=tmp_path)
    base = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    e1 = cache.put(
        base,
        stream_name="baseline",
        model_digest="m_a",
        dataset_digest="d_a",
        config={"k": 1},
        hardware_tier="cpu",
        compute_seconds=2.0,
        cost_usd=0.5,
    )
    # Re-inserting identical payload is idempotent
    e2 = cache.put(
        [1.0, 2.0, 3.0],
        stream_name="baseline",
        model_digest="m_a",
        dataset_digest="d_a",
        config={"k": 1},
        hardware_tier="cpu",
    )
    assert e2 == e1

    # Re-inserting different payload under same key must fail
    with pytest.raises(EvalError) as exc:
        cache.put(
            [1.0, 2.0, 3.00001],
            stream_name="baseline",
            model_digest="m_a",
            dataset_digest="d_a",
            config={"k": 1},
            hardware_tier="cpu",
        )
    assert exc.value.code == "eval.cache_immutability_violation"

    # Also enforce across reload from disk
    reloaded = PredictionCache(cache_dir=tmp_path)
    with pytest.raises(EvalError) as exc2:
        reloaded.put(
            [9.0, 9.0, 9.0],
            stream_name="baseline",
            model_digest="m_a",
            dataset_digest="d_a",
            config={"k": 1},
            hardware_tier="cpu",
        )
    assert exc2.value.code == "eval.cache_immutability_violation"


def test_tamper_detection_on_disk_payload_and_manifest(tmp_path: Path) -> None:
    cache = PredictionCache(cache_dir=tmp_path)
    entry = cache.put(
        np.array([0.25, 0.5, 0.75], dtype=np.float64),
        stream_name="sensor_a",
        model_digest="m1",
        dataset_digest="d1",
        hardware_tier="local_gpu",
    )
    npz_path = tmp_path / f"{entry.cache_key}.npz"
    json_path = tmp_path / f"{entry.cache_key}.json"
    assert npz_path.is_file()
    assert json_path.is_file()

    # Tamper with payload .npz bytes
    np.savez(npz_path, values=np.array([0.25, 0.5, 0.99], dtype=np.float64))
    reloaded = PredictionCache(cache_dir=tmp_path)
    with pytest.raises(EvalError) as exc:
        reloaded.get(entry.cache_key, verify_digest=True)
    assert exc.value.code == "eval.cache_corrupt"

    # Tamper with manifest JSON field (breaks cache_key canonical verification)
    manifest = json.loads(json_path.read_text(encoding="utf-8"))
    manifest["stream_name"] = "tampered_stream"
    json_path.write_text(json.dumps(manifest), encoding="utf-8")
    reloaded2 = PredictionCache(cache_dir=tmp_path)
    with pytest.raises(EvalError) as exc2:
        reloaded2.get(entry.cache_key, verify_digest=True)
    assert exc2.value.code == "eval.cache_corrupt"


def test_get_or_compute_tracks_hits_misses_and_savings(tmp_path: Path) -> None:
    cache = PredictionCache(cache_dir=tmp_path)
    calls = 0

    def expensive_fn() -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.array([1.2, 3.4, 5.6], dtype=np.float64)

    vals1, entry1, hit1 = cache.get_or_compute(
        expensive_fn,
        stream_name="remote_probe",
        model_digest="m_large",
        dataset_digest="panel_v1",
        config={"beam": 4},
        hardware_tier="remote_pod",
        estimated_cost_usd=18.5,
        metadata={"gpu_count": 4},
    )
    assert hit1 is False
    assert calls == 1
    assert entry1.cost_usd == 18.5
    assert vals1.tolist() == [1.2, 3.4, 5.6]

    vals2, entry2, hit2 = cache.get_or_compute(
        expensive_fn,
        stream_name="remote_probe",
        model_digest="m_large",
        dataset_digest="panel_v1",
        config={"beam": 4},
        hardware_tier="remote_pod",
        estimated_cost_usd=18.5,
    )
    assert hit2 is True
    assert calls == 1
    assert entry2 == entry1
    assert np.array_equal(vals2, vals1)

    _, _, hit3 = cache.get_or_compute(
        expensive_fn,
        stream_name="remote_probe",
        model_digest="m_large",
        dataset_digest="panel_v1",
        config={"beam": 4},
        hardware_tier="remote_pod",
        estimated_cost_usd=18.5,
    )
    assert hit3 is True
    assert calls == 1

    st = cache.stats()
    assert st["hits"] == 2
    assert st["misses"] == 1
    assert st["entries"] == 1
    assert st["cost_usd_saved"] == pytest.approx(37.0)
    assert st["compute_seconds_saved"] >= 0.0
    json.dumps(st, allow_nan=False)


def test_scalar_and_torch_tensor_conversion() -> None:
    import torch

    cache = PredictionCache()
    # 0-D scalar payload
    e_scalar = cache.put(
        3.5,
        stream_name="scalar_metric",
        model_digest="m_s",
        dataset_digest="d_s",
    )
    val_s, _ = cache.get(e_scalar.cache_key)
    assert val_s.shape == ()
    assert float(val_s) == 3.5

    # Real PyTorch tensors across float32, int64, bfloat16
    t_f32 = torch.tensor([0.5, -1.5, 2.0], dtype=torch.float32)
    t_bf16 = torch.tensor([0.5, -1.5, 2.0], dtype=torch.bfloat16)
    e_t1 = cache.put(
        t_f32,
        stream_name="torch_stream",
        model_digest="m_t",
        dataset_digest="d_t",
        hardware_tier="local_gpu",
    )
    # Exact dyadic values match identically in float64 -> idempotent put
    e_t2 = cache.put(
        t_bf16,
        stream_name="torch_stream",
        model_digest="m_t",
        dataset_digest="d_t",
        hardware_tier="local_gpu",
    )
    assert e_t1.payload_digest == e_t2.payload_digest
    vals, _ = cache.get(e_t1.cache_key)
    assert vals.dtype == np.float64
    assert vals.tolist() == [0.5, -1.5, 2.0]

    # Reject bool and complex torch tensors
    with pytest.raises(EvalError):
        cache.put(
            torch.tensor([True, False]),
            stream_name="bad_bool",
            model_digest="m_t",
            dataset_digest="d_t",
        )
    with pytest.raises(EvalError):
        cache.put(
            torch.tensor([1.0 + 2.0j]),
            stream_name="bad_complex",
            model_digest="m_t",
            dataset_digest="d_t",
        )


def test_cache_validation_rejects_invalid_inputs() -> None:
    cache = PredictionCache()
    with pytest.raises(EvalError):
        cache.put([], stream_name="s", model_digest="m", dataset_digest="d")
    with pytest.raises(EvalError):
        cache.put([float("nan")], stream_name="s", model_digest="m", dataset_digest="d")
    with pytest.raises(EvalError):
        cache.put([float("inf")], stream_name="s", model_digest="m", dataset_digest="d")
    with pytest.raises(EvalError):
        cache.put([True, False], stream_name="s", model_digest="m", dataset_digest="d")
    with pytest.raises(EvalError):
        cache.put(
            [1.0],
            stream_name="s",
            model_digest="m",
            dataset_digest="d",
            hardware_tier="unknown_tier",  # type: ignore[arg-type]
        )
    with pytest.raises(EvalError):
        cache.put(
            [1.0],
            stream_name="s",
            model_digest="m",
            dataset_digest="d",
            cost_usd=-1.0,
        )
    with pytest.raises(EvalError):
        cache.put(
            [1.0],
            stream_name="s",
            model_digest="m",
            dataset_digest="d",
            metadata={"$f": "reserved"},
        )
    with pytest.raises(EvalError) as exc_miss:
        cache.get("0" * 64)
    assert exc_miss.value.code == "eval.cache_miss"
    assert cache.has("not-a-hex-key") is False

    # Entry from_json rejects bad version or tampered key
    bad_tier: HardwareTier = "cpu"
    key = cache.make_key(
        stream_name="s1",
        model_digest="m1",
        dataset_digest="d1",
        hardware_tier=bad_tier,
    )
    assert len(key) == 64
    with pytest.raises(EvalError):
        CachedPredictionEntry.from_json({"version": "wrong"})


def test_cache_hardening_stats_saturation_cycles_dtype_and_orphan_manifest(
    tmp_path: Path,
) -> None:
    # Repeated hits on extreme-cost entries saturate cleanly so stats() stays RFC-8259 JSON-safe
    cache = PredictionCache(cache_dir=tmp_path)
    _, entry_big, hit0 = cache.get_or_compute(
        lambda: [1.0, 2.0],
        stream_name="extreme_cost",
        model_digest="m_big",
        dataset_digest="d_big",
        estimated_cost_usd=1e308,
    )
    assert hit0 is False
    for _ in range(3):
        _, _, hit_n = cache.get_or_compute(
            lambda: [1.0, 2.0],
            stream_name="extreme_cost",
            model_digest="m_big",
            dataset_digest="d_big",
            estimated_cost_usd=1e308,
        )
        assert hit_n is True
    st = cache.stats()
    assert st["cost_usd_saved"] == sys.float_info.max
    json.dumps(st, allow_nan=False)

    # Cyclic lists/tuples and overly deep nesting raise EvalError(code='eval.invalid')
    cyc_list: list[object] = []
    cyc_list.append(cyc_list)
    with pytest.raises(EvalError) as exc_cyc_list:
        cache.put(cyc_list, stream_name="cyc_l", model_digest="m", dataset_digest="d")
    assert exc_cyc_list.value.code == "eval.invalid"

    holder: list[object] = []
    cyc_tuple = (holder,)
    holder.append(cyc_tuple)
    with pytest.raises(EvalError) as exc_cyc_tup:
        cache.put(cyc_tuple, stream_name="cyc_t", model_digest="m", dataset_digest="d")
    assert exc_cyc_tup.value.code == "eval.invalid"

    deep: object = [1.0]
    for _ in range(1500):
        deep = [deep]
    with pytest.raises(EvalError) as exc_deep:
        cache.put(deep, stream_name="deep", model_digest="m", dataset_digest="d")
    assert exc_deep.value.code == "eval.invalid"

    # Shared non-cyclic sublists remain valid
    shared_row = [1.0, 0.0]
    entry_bin = cache.put(
        [shared_row, shared_row],
        stream_name="bin",
        model_digest="m",
        dataset_digest="d",
    )
    assert entry_bin.shape == (2, 2)

    # Tampering .npz dtype to bool or int64 must be rejected even when numeric values match
    npz_path = tmp_path / f"{entry_bin.cache_key}.npz"
    for tampered in (
        np.array([[True, False], [True, False]], dtype=np.bool_),
        np.array([[1, 0], [1, 0]], dtype=np.int64),
    ):
        np.savez(npz_path, values=tampered)
        reloaded = PredictionCache(cache_dir=tmp_path)
        with pytest.raises(EvalError) as exc_dt:
            reloaded.get(entry_bin.cache_key, verify_digest=True)
        assert exc_dt.value.code == "eval.cache_corrupt"

    # Orphaned .json (missing .npz) must fail upfront in get_or_compute before running compute_fn
    npz_path.unlink()
    reloaded_orphan = PredictionCache(cache_dir=tmp_path)
    invoked = False

    def _expensive_compute() -> list[list[float]]:
        nonlocal invoked
        invoked = True
        return [[1.0, 0.0], [1.0, 0.0]]

    with pytest.raises(EvalError) as exc_orph:
        reloaded_orphan.get_or_compute(
            _expensive_compute,
            stream_name="bin",
            model_digest="m",
            dataset_digest="d",
        )
    assert exc_orph.value.code == "eval.cache_corrupt"
    assert invoked is False
    assert entry_big.cache_key != entry_bin.cache_key
