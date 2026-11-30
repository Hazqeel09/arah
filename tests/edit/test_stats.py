"""Exact change statistics and the sparse high-magnitude diff alarm."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from arah import tensor_id
from arah._canonical import canonical_loads
from arah.edit.stats import (
    AlarmPolicy,
    DeltaStats,
    build_changes,
    delta_stats,
    enforce_alarms,
    modified_change,
)
from arah.errors import RecipeError, TransactionError
from arah.store import objects
from arah.store.objects import (
    CHANGES_FORMAT,
    FORMAT_MAX_BYTES,
    Changes,
    TensorChange,
    changes_parts_problem,
)

NO_OVERLAYS = {"kept": 0, "added": 0, "removed": 0}


def ref_rms(x: torch.Tensor) -> float:
    v = x.detach().to(torch.float64).flatten()
    v = v[torch.isfinite(v)]
    if v.numel() == 0:
        return 0.0
    return math.sqrt(math.fsum(float(e) ** 2 for e in v) / v.numel())


# --------------------------------------------------------------------------- delta_stats


def test_counts_bitwise_changes() -> None:
    old = torch.tensor([1.0, 2.0, 0.0, 4.0, 5.0], dtype=torch.float32)
    new = old.clone()
    new[1] = 2.5
    new[2] = -0.0  # -0 differs from +0 bitwise
    s = delta_stats(old, new)
    assert s.numel == 5
    assert s.changed == 2
    assert s.max_abs_delta == 0.5
    assert s.old_rms == pytest.approx(ref_rms(old), rel=1e-15)
    assert s.nonfinite_introduced == 0
    assert s.nonfinite_old == 0
    assert s.nonfinite_new == 0
    assert s.changed_finite == 2
    assert delta_stats(old, old.clone()).changed == 0


def test_nan_equal_nan_not_changed() -> None:
    old = torch.tensor([float("nan"), 1.0, float("inf"), 3.0])
    new = old.clone()
    s = delta_stats(old, new)
    assert s.changed == 0
    assert s.nonfinite_old == 2
    assert s.nonfinite_new == 2
    assert s.nonfinite_introduced == 0
    # rms is over finite old values only and is never NaN
    assert s.old_rms == pytest.approx(math.sqrt((1 + 9) / 2), rel=1e-15)
    assert s.max_abs_delta == 0.0


def test_nan_in_old_repaired_is_finite_and_not_introduced() -> None:
    old = torch.ones(1000)
    old[3] = float("nan")
    new = old.clone()
    new[3] = 1.0  # a repair: old NaN, new finite
    s = delta_stats(old, new)
    assert s.changed == 1
    assert s.changed_finite == 0
    assert s.max_abs_delta == 0.0  # only finite-on-both-sides elements contribute
    assert math.isfinite(s.old_rms)
    assert s.nonfinite_old == 1
    assert s.nonfinite_new == 0
    assert s.nonfinite_introduced == 0
    assert not AlarmPolicy().fires(s)
    # and it fits the store format
    modified_change(s, alarm=False, overlays=NO_OVERLAYS)


def test_all_nan_old_repair_does_not_fire() -> None:
    old = torch.full((100,), float("nan"))
    new = old.clone()
    new[0] = 7.0
    s = delta_stats(old, new)
    assert s.old_rms == 0.0
    assert not AlarmPolicy().fires(s)


def test_six_large_changes_in_1m_fire() -> None:
    g = torch.Generator().manual_seed(0)
    old = torch.randn(1000, 1000, generator=g)
    new = old.clone()
    idx = torch.tensor([5, 77, 1234, 99_999, 500_000, 999_999])
    new.view(-1)[idx] += 50.0
    s = delta_stats(old, new)
    assert s.changed == 6
    assert s.max_abs_delta > 8 * s.old_rms
    assert AlarmPolicy().fires(s)


def test_dense_small_change_does_not_fire() -> None:
    g = torch.Generator().manual_seed(1)
    old = torch.randn(1000, 1000, generator=g)
    new = old + 0.01 * torch.randn(1000, 1000, generator=g)
    s = delta_stats(old, new)
    assert s.changed > 900_000
    assert not AlarmPolicy().fires(s)
    # sparse but small: does not fire either
    new2 = old.clone()
    new2.view(-1)[:6] += 0.01
    assert not AlarmPolicy().fires(delta_stats(old, new2))


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_inf_introduced_fires(bad: float) -> None:
    old = torch.randn(10_000, generator=torch.Generator().manual_seed(2))
    new = old.clone()
    new[17] = bad
    s = delta_stats(old, new)
    assert s.nonfinite_introduced == 1
    assert s.nonfinite_new == 1
    assert s.nonfinite_old == 0
    assert math.isfinite(s.max_abs_delta)
    assert AlarmPolicy().fires(s)


def test_inf_flip_counts_as_introduced() -> None:
    old = torch.tensor([float("inf"), 1.0, 2.0])
    new = torch.tensor([float("-inf"), 1.0, 2.0])
    s = delta_stats(old, new)
    assert s.nonfinite_introduced == 1
    assert AlarmPolicy().fires(s)


def test_old_rms_zero_fires_on_finite_change() -> None:
    old = torch.zeros(1000)
    new = old.clone()
    new[0] = 1e-30
    s = delta_stats(old, new)
    assert s.old_rms == 0.0
    assert AlarmPolicy().fires(s)


def test_float64_extremes_stay_finite() -> None:
    big = torch.tensor([1.7e308, -1.7e308, 1e-320, 0.0], dtype=torch.float64)
    new = big.clone()
    new[0] = -1.7e308
    s = delta_stats(big, new)
    assert s.max_abs_delta == math.inf  # overflow of a finite-finite delta: inf is allowed
    assert math.isfinite(s.old_rms)
    assert s.old_rms == pytest.approx(1.7e308 * math.sqrt(2 / 4), rel=1e-15)
    modified_change(s, alarm=True, overlays=NO_OVERLAYS)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.int8,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.bool,
        torch.complex64,
        torch.complex128,
    ],
)
def test_dtypes(dtype: torch.dtype) -> None:
    base = torch.arange(-20, 20, dtype=torch.float64) / 4
    if dtype in (torch.uint8, torch.uint16, torch.uint32):
        base = base.abs()
    if dtype == torch.bool:
        base = (base > 0).to(torch.float64)
    edited = base.clone()
    edited[3] = 1 - edited[3] if dtype == torch.bool else edited[3] + 3
    if dtype.is_complex:
        base, edited = base + 1j * base.flip(0), edited + 1j * base.flip(0)
    old, new = base.to(dtype), edited.to(dtype)  # float8/uint16/uint32 have no add kernel
    s = delta_stats(old, new)
    assert s.changed == 1
    assert s.numel == 40
    if dtype.is_complex:
        assert s.max_abs_delta == pytest.approx(3.0)
        mags = old.to(torch.complex128).abs()
        assert s.old_rms == pytest.approx(ref_rms(mags), rel=1e-12)
    else:
        d = new[3].to(torch.float64) - old[3].to(torch.float64)
        assert s.max_abs_delta == abs(float(d))
        assert s.old_rms == pytest.approx(ref_rms(old.to(torch.float64)), rel=1e-12)


def test_rms_is_correctly_summed() -> None:
    # Values whose naive float sum loses precision: the streamed exact sum does not.
    x = torch.tensor([1e8] + [1e-4] * 100_000, dtype=torch.float64)
    s = delta_stats(x, x)
    assert s.old_rms == pytest.approx(ref_rms(x), rel=1e-15)


def test_chunk_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator().manual_seed(3)
    cases = []
    for dtype in (torch.float32, torch.float16, torch.float64, torch.complex64, torch.int16):
        old = (torch.randn(37, 23, generator=g) * 3).to(dtype)
        new = old.clone()
        new.view(-1)[::7] += 1
        new.view(-1)[5] = float("nan") if dtype.is_floating_point else new.view(-1)[5]
        old.view(-1)[11] = float("inf") if dtype.is_floating_point else old.view(-1)[11]
        cases.append((old, new))
    whole = [delta_stats(o, n) for o, n in cases]
    monkeypatch.setattr(tensor_id, "CHUNK_BYTES", 64)
    chunked = [delta_stats(o, n) for o, n in cases]
    assert chunked == whole
    # mixed layouts: the two sides are walked in different chunk shapes and re-aligned
    mixed = [delta_stats(o.t().contiguous().t(), n) for o, n in cases]
    assert mixed == whole


def test_noncontiguous_and_cuda() -> None:
    g = torch.Generator().manual_seed(4)
    old = torch.randn(64, 48, generator=g)
    new = old.clone()
    new[3, 5] += 100
    ref = delta_stats(old.contiguous(), new.contiguous())
    assert delta_stats(old.t().contiguous().t(), new) == ref
    old_nc, new_nc = old.t(), new.t()
    assert delta_stats(old_nc, new_nc) == delta_stats(old_nc.contiguous(), new_nc.contiguous())
    assert delta_stats(old[:, ::2], new[:, ::2]).changed == 0
    assert delta_stats(old[:, 1::2], new[:, 1::2]).changed == 1


@pytest.mark.cuda
def test_cuda_matches_cpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    g = torch.Generator().manual_seed(5)
    old = torch.randn(300, 300, generator=g)
    new = old.clone()
    new[7, 9] = float("inf")
    new[1, 2] += 5
    ref = delta_stats(old, new)
    assert delta_stats(old.cuda(), new.cuda()) == ref
    assert delta_stats(old, new.cuda()) == ref
    assert delta_stats(old.cuda().t(), new.cuda().t()) == delta_stats(old.t(), new.t())


def test_mismatch_and_unsupported_refused() -> None:
    a = torch.zeros(3)
    with pytest.raises(TransactionError) as e:
        delta_stats(a, torch.zeros(4))
    assert e.value.code == "edit.stats"
    with pytest.raises(TransactionError) as e:
        delta_stats(a, torch.zeros(3, dtype=torch.float64))
    assert e.value.code == "edit.stats"
    with pytest.raises(TransactionError):
        delta_stats(a, torch.zeros(1, 3))
    with pytest.raises(RecipeError):
        delta_stats(torch.zeros(3, device="meta"), torch.zeros(3, device="meta"))


def test_empty_and_scalar() -> None:
    s = delta_stats(torch.zeros(0, 4), torch.zeros(0, 4))
    assert (s.numel, s.changed, s.old_rms, s.max_abs_delta) == (0, 0, 0.0, 0.0)
    assert not AlarmPolicy().fires(s)
    t = delta_stats(torch.tensor(2.0), torch.tensor(3.0))
    assert (t.numel, t.changed, t.max_abs_delta, t.old_rms) == (1, 1, 1.0, 2.0)


def test_delta_stats_validation() -> None:
    DeltaStats(4, 1, 0.5, 1.0, 0, 0, 0, 1)
    DeltaStats(4, 0, 0.0, 1.0, 1, 1, 0, 0)  # unchanged, with a kept NaN
    with pytest.raises(TypeError):
        DeltaStats(4, 1, 0.5, 1.0)  # type: ignore[call-arg]  # every count is required
    bad: list[tuple[object, ...]] = [
        (4, 5, 0.5, 1.0, 0, 0, 0, 1),  # changed > numel
        (4, -1, 0.5, 1.0, 0, 0, 0, 0),
        (True, 1, 0.5, 1.0, 0, 0, 0, 1),
        (4, 1, float("nan"), 1.0, 0, 0, 0, 1),
        (4, 1, 0.5, -1.0, 0, 0, 0, 1),
        (4, 1, 0.5, 1.0, 0, 0, False, 1),  # a count, never a bool
        (4, 1, 0.5, 1.0, 0, 0, 1, 1),  # introduced, but nothing is non-finite
        (4, 1, 0.5, 1.0, 5, 0, 0, 1),  # nonfinite_old > numel
        (4, 1, 0.5, 1.0, 0, 0, 0, 2),  # changed_finite > changed
        (4, 0, 0.5, 1.0, 0, 0, 0, 0),  # a delta with nothing changed
    ]
    for args in bad:
        with pytest.raises(TransactionError, match="DeltaStats"):
            DeltaStats(*args)  # type: ignore[arg-type]


@given(
    st.lists(
        st.tuples(
            st.sampled_from([0.0, -0.0, 1.0, -2.5, 1e30, float("nan"), float("inf"), -math.inf]),
            st.sampled_from([0.0, -0.0, 1.0, -2.5, 1e30, float("nan"), float("inf"), -math.inf]),
        ),
        max_size=40,
    ),
    st.sampled_from([torch.float16, torch.float32, torch.float64, torch.bfloat16]),
)
def test_real_stats_always_fit_the_store(
    pairs: list[tuple[float, float]], dtype: torch.dtype
) -> None:
    old = torch.tensor([p[0] for p in pairs], dtype=torch.float64).to(dtype)
    new = torch.tensor([p[1] for p in pairs], dtype=torch.float64).to(dtype)
    s = delta_stats(old, new)  # DeltaStats checks the store's consistency rules itself
    c = modified_change(s, alarm=AlarmPolicy().fires(s), overlays=NO_OVERLAYS)
    assert TensorChange.from_json(c.to_json()) == c


# --------------------------------------------------------------------------- AlarmPolicy


def test_policy_validation() -> None:
    AlarmPolicy()
    AlarmPolicy(0, 0.0, 0.0)
    bad: list[dict[str, object]] = [
        {"max_changed_elements": -1},
        {"max_changed_elements": True},
        {"max_changed_elements": 1.5},
        {"max_changed_fraction": -0.1},
        {"max_changed_fraction": 1.5},
        {"max_changed_fraction": True},
        {"max_changed_fraction": float("nan")},
        {"magnitude_ratio": -1.0},
        {"magnitude_ratio": False},
        {"magnitude_ratio": float("inf")},
    ]
    for kw in bad:
        with pytest.raises(TransactionError) as e:
            AlarmPolicy(**kw)  # type: ignore[arg-type]
        assert e.value.code == "edit.stats"


def test_policy_sparse_threshold() -> None:
    p = AlarmPolicy()
    big = 10_000_000  # 0.02% of this is 2000 > 64

    def s(changed: int, numel: int) -> DeltaStats:
        return DeltaStats(numel, changed, 100.0, 1.0, 0, 0, 0, changed)

    assert p.fires(s(64, 1000))
    assert not p.fires(s(65, 1000))
    assert p.fires(s(2000, big))
    assert not p.fires(s(2001, big))
    assert not p.fires(DeltaStats(1000, 0, 0.0, 1.0, 0, 0, 0, 0))
    assert not p.fires(DeltaStats(1000, 3, 8.0, 1.0, 0, 0, 0, 3))  # not strictly greater
    assert p.fires(DeltaStats(1000, 3, 8.000001, 1.0, 0, 0, 0, 3))
    # a dense non-finite edit is not sparse, so it does not fire
    assert not p.fires(DeltaStats(1000, 900, 0.0, 1.0, 0, 900, 900, 0))


def test_enforce_alarms() -> None:
    enforce_alarms([], "block")
    enforce_alarms(["a.w"], "record")
    with pytest.raises(TransactionError) as e:
        enforce_alarms(["b.w", "a.w"], "block")
    assert e.value.code == "edit.alarm"
    assert "a.w" in str(e.value)
    assert "on_alarm" in str(e.value)
    with pytest.raises(TransactionError):
        enforce_alarms([], "ignore")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- store records


def test_modified_change_maps_stats() -> None:
    old = torch.randn(100, generator=torch.Generator().manual_seed(6))
    new = old.clone()
    new[0] = float("inf")
    s = delta_stats(old, new)
    c = modified_change(
        s, alarm=AlarmPolicy().fires(s), overlays={"kept": 1, "added": 1, "removed": 0}
    )
    assert c.change == "modified"
    assert c.changed == 1
    assert c.nonfinite_introduced == 1
    assert c.alarm is True
    assert TensorChange.from_json(c.to_json()) == c
    # bit-identical value: the record changed, the value did not
    same = modified_change(delta_stats(old, old.clone()), alarm=False, overlays=NO_OVERLAYS)
    assert same.change == "record_only"
    assert same.changed is None
    with pytest.raises(TransactionError):
        modified_change(delta_stats(old, old.clone()), alarm=True, overlays=NO_OVERLAYS)


def _change(i: int) -> TensorChange:
    return TensorChange("modified", 10 + i, 1, 0.5 * i, 1.0, 0, 0, 0, 1, i % 3 == 0, NO_OVERLAYS)


def test_build_changes_single_and_empty() -> None:
    assert build_changes({}) == ()
    entries = {f"m.l{i}.w": _change(i) for i in range(50)}
    (only,) = build_changes(entries)
    assert only == Changes(entries)


def test_build_changes_chunks_under_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = {f"layer{i:05d}.weight": _change(i) for i in range(2000)}
    cap = 20_000
    parts = build_changes(entries, max_bytes=cap)
    assert len(parts) > 1
    assert all(len(p.to_bytes()) <= cap for p in parts)
    names = [n for p in parts for n in p.tensors]
    assert names == sorted(entries)  # deterministic: contiguous sorted name ranges, in order
    merged = {n: c for p in parts for n, c in p.tensors.items()}
    assert merged == entries
    assert build_changes(dict(reversed(entries.items())), max_bytes=cap) == parts
    assert changes_parts_problem(parts) is None
    monkeypatch.setattr(objects, "CHANGES_MAX_PARTS", len(parts) - 1)
    with pytest.raises(TransactionError, match="parts"):
        build_changes(entries, max_bytes=cap)
    # packed greedily: no part could take the next part's first entry
    for a, b in itertools.pairwise(parts):
        first = next(iter(b.tensors))
        assert len(Changes({**a.tensors, first: b.tensors[first]}).to_bytes()) > cap


def test_build_changes_rejects_bad_input() -> None:
    with pytest.raises(TransactionError):
        build_changes({"a": "not a change"})  # type: ignore[dict-item]
    with pytest.raises(TransactionError):
        build_changes({}, max_bytes=10)
    with pytest.raises(TransactionError):
        build_changes({"a": _change(1)}, max_bytes=FORMAT_MAX_BYTES[CHANGES_FORMAT] + 1)


def test_build_changes_root_commit_over_80k_tensors() -> None:
    n = 100_000
    c = TensorChange("added", 1_000_000, *(None,) * 7, False, NO_OVERLAYS)
    entries = {f"model.layers.{i // 10}.block.attention.proj_{i % 10}.weight": c for i in range(n)}
    parts = build_changes(entries)
    cap = FORMAT_MAX_BYTES[CHANGES_FORMAT]
    assert len(parts) >= 2
    assert all(len(p.to_bytes()) <= cap for p in parts)
    assert sum(len(p.tensors) for p in parts) == n
    roundtrip = canonical_loads(parts[0].to_bytes().decode())
    assert Changes.from_json(roundtrip) == parts[0]


# --------------------------------------------------------------------------- memory


_MEM_SCRIPT = textwrap.dedent(
    """
    import json, resource, sys
    import torch
    from arah.edit.stats import delta_stats

    n = 100_000_000
    old = torch.empty(n, dtype=torch.float16)
    old.uniform_(-1, 1, generator=torch.Generator().manual_seed(0))
    new = old.clone()
    new[12345] = 9.0
    # touch both and warm up the code path on a small tensor
    delta_stats(old[:1000], new[:1000])
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    s = delta_stats(old, new)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"delta_kib": after - before, "changed": s.changed}))
    """
)


def test_streamed_memory_bounded_on_1e8_elements() -> None:
    # A float64 copy of 1e8 elements is 800 MB; streaming keeps the peak far below that.
    out = subprocess.run(
        [sys.executable, "-c", _MEM_SCRIPT], capture_output=True, text=True, check=True, timeout=600
    )
    res = json.loads(out.stdout.strip().splitlines()[-1])
    assert res["changed"] == 1
    assert res["delta_kib"] < 200 * 1024, res


def test_delta_stats_result_is_plain() -> None:
    s = delta_stats(torch.ones(3), torch.ones(3) * 2)
    for v in (s.numel, s.changed, s.nonfinite_old, s.nonfinite_new):
        assert type(v) is int
    assert type(s.max_abs_delta) is float
    assert type(s.old_rms) is float
    assert np.isfinite(s.old_rms)
