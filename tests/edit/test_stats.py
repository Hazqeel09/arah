"""Exact change statistics and the sparse high-magnitude diff alarm."""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import textwrap
import time
from fractions import Fraction

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from arah import _exact, tensor_id
from arah._canonical import canonical_loads
from arah._exact import Dyadic
from arah.edit import stats as stats_mod
from arah.edit.stats import (
    AlarmPolicy,
    DeltaStats,
    build_changes,
    delta_stats,
    enforce_alarms,
    modified_change,
)
from arah.errors import RecipeError, TransactionError, UnsupportedPlatformError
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


# --------------------------------------------------------------------------- fix round 1


def test_zero_magnitude_changes_do_not_fire() -> None:
    p = AlarmPolicy()
    zeros = torch.zeros(1000)
    flipped = zeros.clone()
    flipped[5] = -0.0
    s = delta_stats(zeros, flipped)
    assert (s.changed, s.changed_finite, s.max_abs_delta, s.old_rms) == (1, 1, 0.0, 0.0)
    assert not p.fires(s)
    # a -0.0 flip on a non-zero tensor neither
    ones = torch.ones(10)
    ones[0] = 0.0
    other = ones.clone()
    other[0] = -0.0
    assert not p.fires(delta_stats(ones, other))
    # a NaN payload change: changed bits, but NaN -> NaN is neither introduced nor finite
    bits = torch.tensor([0x7FC00000, 0, 0], dtype=torch.int32)
    old = bits.view(torch.float32)
    new_bits = bits.clone()
    new_bits[0] = 0x7FC00001
    s2 = delta_stats(old, new_bits.view(torch.float32))
    assert (s2.changed, s2.changed_finite, s2.nonfinite_introduced) == (1, 0, 0)
    assert s2.max_abs_delta == 0.0
    assert not p.fires(s2)
    # but a real change on an all-zero tensor still fires
    tiny = zeros.clone()
    tiny[5] = 1e-30
    assert p.fires(delta_stats(zeros, tiny))


def test_int64_deltas_exact_above_2_53() -> None:
    big = 2**62
    old = torch.tensor([big, 0, 0, 0], dtype=torch.int64)
    new = old.clone()
    new[0] = big + 1
    s = delta_stats(old, new)
    assert s.changed == 1
    assert s.max_abs_delta == 1.0  # through float64 this would be 0
    assert s.old_rms == float(math.isqrt(big * big // 4))  # sqrt(2**124 / 4) = 2**61
    lo, hi = -(2**63), 2**63 - 1
    ext = torch.tensor([lo, hi, 0], dtype=torch.int64)
    flip = torch.tensor([hi, lo, 0], dtype=torch.int64)
    s2 = delta_stats(ext, flip)
    assert s2.max_abs_delta == float(2**64 - 1)  # exact 2**64 - 1, rounded once
    exact_ms = Fraction(lo * lo + hi * hi, 3)
    assert s2.old_rms == _sqrt_fraction(exact_ms)
    u = torch.tensor([0, 2**64 - 1], dtype=torch.uint64)
    v = torch.tensor([2**64 - 1, 2**64 - 1], dtype=torch.uint64)
    s3 = delta_stats(u, v)
    assert s3.max_abs_delta == float(2**64 - 1)
    assert s3.old_rms == _sqrt_fraction(Fraction((2**64 - 1) ** 2, 2))


def test_int_rms_exact_for_every_width() -> None:
    for dtype, top in (
        (torch.int8, 127),
        (torch.int16, 2**15 - 1),
        (torch.int32, 2**31 - 1),
        (torch.int64, 2**63 - 1),
        (torch.uint8, 255),
        (torch.uint16, 2**16 - 1),
        (torch.uint32, 2**32 - 1),
        (torch.uint64, 2**64 - 1),
    ):
        vals = [top, top - 1, 3, 0]
        old = torch.tensor(vals, dtype=torch.int64 if top < 2**63 else torch.uint64).to(dtype)
        s = delta_stats(old, old.clone())
        assert s.old_rms == _sqrt_fraction(Fraction(sum(x * x for x in vals), 4)), dtype


def _sqrt_fraction(q: Fraction) -> float:
    """Correctly rounded (to nearest, ties to even) sqrt of a non-negative Fraction: the
    reference. A high-precision Decimal root gives a near float; the answer is the float
    ``c`` whose rounding interval (between the midpoints to its neighbours) holds
    ``sqrt(q)``, decided exactly by comparing ``q`` with the squared midpoints."""
    import decimal

    if q == 0:
        return 0.0
    with decimal.localcontext() as ctx:
        ctx.prec = 200
        root = (decimal.Decimal(q.numerator) / decimal.Decimal(q.denominator)).sqrt()
    x = float(root)
    for c in (math.nextafter(x, -math.inf), x, math.nextafter(x, math.inf)):
        if c <= 0:
            continue
        lo = (Fraction(math.nextafter(c, 0.0)) + Fraction(c)) / 2
        hi = (Fraction(c) + Fraction(math.nextafter(c, math.inf))) / 2
        even = math.frexp(c)[0] * 2**53 % 2 == 0 if c >= 2.0**-1022 else (c / 2.0**-1074) % 2 == 0
        if lo * lo < q < hi * hi or (q in (lo * lo, hi * hi) and even):
            return c
    raise AssertionError(f"no correctly rounded root found near {x!r}")


def test_complex_max_delta_exact_against_fraction() -> None:
    g = torch.Generator().manual_seed(9)
    for dtype in (torch.complex64, torch.complex128):
        re, im = torch.randn(200, generator=g) * 1e3, torch.randn(200, generator=g) * 1e-3
        old = torch.complex(re, im).to(dtype)
        new = old.clone()
        new[::7] = new[::7] * 1.0001 + (0.3 - 0.7j)
        s = delta_stats(old, new)
        ref = Fraction(0)
        for a, b in zip(old.tolist(), new.tolist(), strict=True):
            if a != b:
                dr = Fraction(b.real) - Fraction(a.real)
                di = Fraction(b.imag) - Fraction(a.imag)
                ref = max(ref, dr * dr + di * di)
        assert s.max_abs_delta == _sqrt_fraction(ref), dtype
    # a hard case: parts with exponents far apart, differences inexact in float64
    a = torch.tensor([complex(1e300, 1e-300)], dtype=torch.complex128)
    b = torch.tensor([complex(-1e-300, 3e-300)], dtype=torch.complex128)
    dr, di = Fraction(-1e-300) - Fraction(1e300), Fraction(3e-300) - Fraction(1e-300)
    assert delta_stats(a, b).max_abs_delta == _sqrt_fraction(dr * dr + di * di)
    # overflowing finite difference is inf, as for real tensors
    c = torch.tensor([complex(1.5e308, 1.5e308)], dtype=torch.complex128)
    d = torch.tensor([complex(-1.5e308, 0.0)], dtype=torch.complex128)
    assert delta_stats(c, d).max_abs_delta == math.inf


def test_rms_correctly_rounded() -> None:
    g = torch.Generator().manual_seed(10)
    for x in (
        torch.randn(1001, generator=g, dtype=torch.float64),
        torch.tensor([1e-310, 3e-311], dtype=torch.float64),  # subnormal result
        torch.tensor([3.0, 4.0, 12.0], dtype=torch.float32),
    ):
        exact = sum(Fraction(v) ** 2 for v in x.tolist()) / x.numel()
        assert delta_stats(x, x).old_rms == _sqrt_fraction(exact)


def test_enforce_alarms_refuses_str_and_non_iterables() -> None:
    for bad in ("a.w", b"a.w", 3, None, ["a.w", 1]):
        with pytest.raises(TransactionError) as e:
            enforce_alarms(bad, "block")  # type: ignore[arg-type]
        assert e.value.code == "edit.stats"
    enforce_alarms(iter(["a"]), "record")
    enforce_alarms(("a",), "record")


def test_alarm_small_tensors_and_ratio_boundaries_from_real_tensors() -> None:
    p = AlarmPolicy()
    one = torch.tensor([2.0], dtype=torch.float64)
    assert not p.fires(delta_stats(one, torch.tensor([3.0], dtype=torch.float64)))
    assert not p.fires(delta_stats(one, torch.tensor([18.0], dtype=torch.float64)))  # 16 = 8*2
    assert p.fires(delta_stats(one, torch.tensor([18.000001], dtype=torch.float64)))
    assert p.fires(delta_stats(one, torch.tensor([float("nan")], dtype=torch.float64)))
    assert not p.fires(delta_stats(one, one.clone()))
    two = torch.tensor([1.0, -1.0], dtype=torch.float64)  # rms exactly 1
    assert not p.fires(delta_stats(two, torch.tensor([9.0, -1.0], dtype=torch.float64)))
    assert p.fires(delta_stats(two, torch.tensor([9.0000001, -1.0], dtype=torch.float64)))
    assert p.fires(delta_stats(two, torch.tensor([1.0, -9.5], dtype=torch.float64)))
    # both elements changed: still sparse (2 <= 64), so magnitude decides
    assert not p.fires(delta_stats(two, torch.tensor([2.0, -2.0], dtype=torch.float64)))
    # larger tensor: rms exactly 1, boundary exactly 8
    base = torch.ones(10_000, dtype=torch.float64)
    at = base.clone()
    at[0] = 9.0
    above = base.clone()
    above[0] = 9.000000001
    s_at, s_above = delta_stats(base, at), delta_stats(base, above)
    assert (s_at.old_rms, s_at.max_abs_delta) == (1.0, 8.0)
    assert not p.fires(s_at)
    assert p.fires(s_above)
    # a custom ratio and a sparse-limit boundary on real tensors
    assert p.fires(delta_stats(base, at)) is False
    assert AlarmPolicy(magnitude_ratio=7.5).fires(s_at)
    many = base.clone()
    many[:64] = 100.0
    more = base.clone()
    more[:65] = 100.0
    assert p.fires(delta_stats(base, many))
    assert not p.fires(delta_stats(base, more))


# --------------------------------------------------------------------------- fix round 2


def _ref_complex_max(old: torch.Tensor, new: torch.Tensor) -> float:
    best = Fraction(0)
    for a, b in zip(old.tolist(), new.tolist(), strict=True):
        if a != b and all(math.isfinite(v) for v in (a.real, a.imag, b.real, b.imag)):
            dr = Fraction(b.real) - Fraction(a.real)
            di = Fraction(b.imag) - Fraction(a.imag)
            best = max(best, dr * dr + di * di)
    return _sqrt_fraction(best)


def _rotated_units(n: int, seed: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    phase = torch.rand(n, generator=g, dtype=torch.float64) * 2 * math.pi
    old = torch.polar(torch.ones(n, dtype=torch.float64), phase).to(dtype)
    rot = torch.tensor(complex(math.cos(0.3), math.sin(0.3)), dtype=dtype)
    return old, old * rot


def test_complex_phase_rotation_exact() -> None:
    for dtype in (torch.complex64, torch.complex128):
        old, new = _rotated_units(20_000, 11, dtype)
        assert delta_stats(old, new).max_abs_delta == _ref_complex_max(old, new), dtype


def test_complex_far_apart_parts_exact() -> None:
    g = torch.Generator().manual_seed(12)
    n = 5_000
    re = (torch.rand(n, generator=g, dtype=torch.float64) + 0.5) * 1e300
    im = (torch.rand(n, generator=g, dtype=torch.float64) + 0.5) * 1e-300
    old = torch.complex(re, im)
    rot = torch.tensor(complex(math.cos(0.3), math.sin(0.3)), dtype=torch.complex128)
    new = old * rot
    assert delta_stats(old, new).max_abs_delta == _ref_complex_max(old, new)
    # the same far-apart parts, also inside one difference (re large, im tiny change)
    old2 = torch.complex(re, im)
    new2 = torch.complex(re, im * 3)
    assert delta_stats(old2, new2).max_abs_delta == _ref_complex_max(old2, new2)


def test_complex_exact_ties() -> None:
    # 1105 = 4**2 + 33**2 = 9**2 + 32**2 = 12**2 + 31**2 = 23**2 + 24**2
    reps = [(4, 33), (9, 32), (12, 31), (23, 24), (33, 4), (-24, 23), (31, -12)]
    near = [(33, 3), (32, 8), (1, 33)]  # 1098, 1088, 1090: just below
    pairs = reps + near
    for scale in (1.0, 2.0**-1074, 2.0**500, 0.1):
        old = torch.zeros(len(pairs), dtype=torch.complex128)
        new = torch.tensor(
            [complex(x * scale, y * scale) for x, y in pairs], dtype=torch.complex128
        )
        got = delta_stats(old, new).max_abs_delta
        assert got == _ref_complex_max(old, new), scale
    old = torch.zeros(len(pairs), dtype=torch.complex128)
    new = torch.tensor([complex(x, y) for x, y in pairs], dtype=torch.complex128)
    assert delta_stats(old, new).max_abs_delta == math.sqrt(1105)


def test_complex_subnormal_differences() -> None:
    t = 2.0**-1074
    # |d| = sqrt(5)~2.24 t, 2 t, sqrt(8)~2.83 t, 3 t, sqrt(6.76)... on the subnormal grid
    cases = [
        [(2, 1), (2, 0)],  # exact 5 vs 4
        [(2, 1), (1, 2), (0, 2)],  # ties at 5
        [(2, 2), (3, 0)],  # 8 vs 9: the hypot of both rounds to 3 t
        [(1, 1), (0, 1)],
    ]
    for case in cases:
        old = torch.zeros(len(case), dtype=torch.complex128)
        new = torch.tensor([complex(x * t, y * t) for x, y in case], dtype=torch.complex128)
        assert delta_stats(old, new).max_abs_delta == _ref_complex_max(old, new), case
    # differences of subnormal values whose float64 difference is exact but tiny
    a = torch.tensor([complex(5 * t, 3 * t), complex(2 * t, 2 * t)], dtype=torch.complex128)
    b = torch.tensor(
        [complex(2.4 * 2**-1070, -t), complex(-t, 2.6 * 2**-1070)], dtype=torch.complex128
    )
    assert delta_stats(a, b).max_abs_delta == _ref_complex_max(a, b)
    # a subnormal winner next to a normal element that did not change
    c = torch.tensor([complex(1.0, 1.0), complex(0.0, 0.0)], dtype=torch.complex128)
    d = torch.tensor([complex(1.0, 1.0), complex(3 * t, 2 * t)], dtype=torch.complex128)
    assert delta_stats(c, d).max_abs_delta == _ref_complex_max(c, d)


def test_complex_overflow_then_more_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stats_mod, "_SUB_ELEMENTS", 4)
    old = torch.zeros(20, dtype=torch.complex128)
    old[0] = complex(1.5e308, 1.5e308)
    new = old.clone()
    new[0] = complex(-1.5e308, 0.0)
    new[5:] = complex(1.0, 1.0)
    assert delta_stats(old, new).max_abs_delta == math.inf


def test_complex_rotation_is_fast() -> None:
    old, new = _rotated_units(1_000_000, 13, torch.complex128)
    best = math.inf
    for _ in range(3):
        start = time.perf_counter()
        delta_stats(old, new)
        best = min(best, time.perf_counter() - start)
    # the target is 0.5 s on a desktop CPU; the bound is generous so a loaded CI host
    # does not flake, while the old Fraction-per-candidate path took over 5 s
    assert best < 2.0, best


def test_complex_uniform_and_far_apart_rotations_are_fast() -> None:
    n = 1_000_000
    rot = torch.tensor(complex(math.cos(0.3), math.sin(0.3)), dtype=torch.complex128)
    same = torch.full((n,), 1 + 1j, dtype=torch.complex128)  # every element ties exactly
    old, _ = _rotated_units(n, 14, torch.complex128)
    far = torch.complex(old.real * 1e300, old.imag * 1e-300)
    for o in (same, far):
        start = time.perf_counter()
        delta_stats(o, o * rot)
        assert time.perf_counter() - start < 3.0  # generous; about 0.2 s on a desktop CPU


# --------------------------------------------------------------------------- fix round 3


def test_flush_to_zero_refused_by_every_public_entry() -> None:
    t = 2.0**-1074
    old_c = torch.zeros(1, dtype=torch.complex128)
    new_c = torch.tensor([complex(5 * t, 3 * t)], dtype=torch.complex128)
    old_r = torch.tensor([0.0, 1.0], dtype=torch.float64)
    new_r = torch.tensor([3 * t, 1.0], dtype=torch.float64)
    good = delta_stats(old_r, new_r)
    assert good.max_abs_delta == 3 * t
    assert delta_stats(old_c, new_c).max_abs_delta == _ref_complex_max(old_c, new_c)
    change = modified_change(good, alarm=False, overlays=NO_OVERLAYS)
    if not torch.set_flush_denormal(True):
        pytest.skip("this CPU cannot flush denormals")
    try:
        calls = [
            lambda: delta_stats(old_r, new_r),
            lambda: delta_stats(old_c, new_c),
            lambda: AlarmPolicy().fires(good),
            lambda: build_changes({"w": change}),
            lambda: modified_change(good, alarm=False, overlays=NO_OVERLAYS),
            lambda: DeltaStats(2, 1, 3 * t, 0.5, 0, 0, 0, 1),
            lambda: AlarmPolicy(),
        ]
        for call in calls:
            with pytest.raises(UnsupportedPlatformError) as e:
                call()
            assert e.value.code == "fp.flush_to_zero"
    finally:
        torch.set_flush_denormal(False)
    assert delta_stats(old_r, new_r) == good


def test_adversarial_survivors_linear_and_pinned(monkeypatch: pytest.MonkeyPatch) -> None:
    """Differences 1 + k * 2**-120 all lie within 2**-95 of each other, so every element
    survives the filter: the exact pass is linear in them, and fast per survivor."""
    n = 20_000
    seen: list[int] = []
    real = _exact._exact_max_sq  # the exact decision moved to arah._exact (Task 1b)

    def spy(*cols: torch.Tensor) -> Dyadic:
        seen.append(len(cols[0]))
        return real(*cols)

    monkeypatch.setattr(_exact, "_exact_max_sq", spy)
    e = (torch.arange(n, dtype=torch.float64) + 1) * 2.0**-120
    old = torch.complex(-e, torch.zeros(n, dtype=torch.float64))
    new = torch.ones(n, dtype=torch.complex128)
    start = time.perf_counter()
    s = delta_stats(old, new)
    elapsed = time.perf_counter() - start
    assert sum(seen) == n  # every element survives (pinned: the filter cannot separate them)
    assert s.max_abs_delta == _ref_complex_max(old[-5:], new[-5:])
    assert elapsed < 2.0, elapsed  # measured about 0.03 s; generous for a loaded host


# --------------------------------------------------------------------------- one exact module

_FORBIDDEN_CALLS = {
    "isqrt",  # integer square roots: arah._exact.sqrt_ratio / Dyadic.sqrt
    "frexp",  # exponent bucketing: arah._exact.ExactSumSq
    "ldexp",
    "bincount",
    "fsum",
    "scatter_add_",
    "as_integer_ratio",
}
_FORBIDDEN_NAMES = {"Fraction", "Decimal", "decimal", "fractions"}
_HELPER_WORDS = (
    "sum_sq",
    "squares",
    "sqrt",
    "two_sum",
    "two_diff",
    "two_product",
    "max_sq",
    "magnitude",
    "abs_diff",
    "limb",
    "exact",
    "splitter",
    "dyadic",
)


def test_stats_uses_exact_module() -> None:
    """arah._exact is arah's only exact-arithmetic implementation: stats delegates every
    exact sum, maximum and square root to it and defines no helpers of its own."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(stats_mod))
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            low = node.name.lower()
            if any(word in low for word in _HELPER_WORDS):
                problems.append(f"defines {node.name}")
        elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_CALLS:
            problems.append(f"uses .{node.attr}")
        elif isinstance(node, ast.Name) and (node.id in _FORBIDDEN_CALLS | _FORBIDDEN_NAMES):
            problems.append(f"uses {node.id}")
        elif isinstance(node, ast.ImportFrom) and node.module in ("fractions", "decimal"):
            problems.append(f"imports {node.module}")
        elif isinstance(node, ast.Import) and any(
            a.name in ("fractions", "decimal") for a in node.names
        ):
            problems.append("imports fractions/decimal")
    for stmt in tree.body:  # module constants of an exact method (splitters, bounds)
        if isinstance(stmt, ast.Assign | ast.AnnAssign):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            for t in targets:
                if isinstance(t, ast.Name) and any(w in t.id.lower() for w in _HELPER_WORDS):
                    problems.append(f"defines constant {t.id}")
    assert not problems, problems
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "arah._exact"
        for alias in node.names
    }
    assert {"ExactSumSq", "ExactMaxAbsDiff", "sqrt_ratio"} <= imported, imported


def test_f64_rms_exact_against_fraction() -> None:
    """float64 squares are no longer rounded: old_rms is the correctly rounded root of the
    exact mean of the exact squares."""
    g = torch.Generator().manual_seed(31)
    cases = [
        torch.randn(1001, generator=g, dtype=torch.float64),
        torch.randn(500, generator=g, dtype=torch.float64)
        * torch.ldexp(
            torch.ones(500, dtype=torch.float64), torch.randint(-900, 900, (500,), generator=g)
        ),
        torch.tensor([1e-310, 3e-311], dtype=torch.float64),
        torch.tensor([1.7e308, -1.7e308, 1e-320, 0.0], dtype=torch.float64),
        torch.tensor([1.0 + 2.0**-52, 3.0, float("nan"), -math.inf], dtype=torch.float64),
        torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64),
    ]
    differs = 0
    for x in cases:
        finite = [v for v in x.tolist() if math.isfinite(v)]
        exact = sum((Fraction(v) ** 2 for v in finite), Fraction(0)) / len(finite)
        s = delta_stats(x, x)
        assert s.old_rms == _sqrt_fraction(exact)
        if all(math.isfinite(v * v) for v in finite):  # what per-square rounding gave
            rounded_once = sum((Fraction(v * v) for v in finite), Fraction(0)) / len(finite)
            differs += _sqrt_fraction(rounded_once) != s.old_rms
    # the change is observable: per-square rounding gave a different root on some inputs
    assert differs >= 1
    z = torch.complex(cases[0][:500], cases[1])
    zs = sum((Fraction(v.real) ** 2 + Fraction(v.imag) ** 2 for v in z.tolist()), Fraction(0))
    assert delta_stats(z, z).old_rms == _sqrt_fraction(zs / 500)


@pytest.mark.cuda
def test_cpu_cuda_stats_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    g = torch.Generator().manual_seed(32)
    cases = []
    for dtype in (
        torch.float64,
        torch.float32,
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.complex128,
        torch.complex64,
    ):
        old = (torch.randn(257, 129, generator=g, dtype=torch.float64) * 2.0**40).to(dtype)
        new = old.clone()
        new[::3, ::2] = (
            new[::3, ::2].to(torch.complex128 if dtype.is_complex else torch.float64) * 1.25
        ).to(dtype)
        if dtype.is_floating_point or dtype.is_complex:
            new[4, 4] = float("inf")
            old[5, 5] = float("nan")
        cases.append((old, new))
    ints = torch.randint(-(2**63), 2**63 - 1, (300, 70), generator=g, dtype=torch.int64)
    cases.append((ints, ints.flip(0)))
    cases.append((ints > 0, ints.flip(0) > 0))
    for chunk in (tensor_id.CHUNK_BYTES, 4096):
        monkeypatch.setattr(tensor_id, "CHUNK_BYTES", chunk)
        for old, new in cases:
            ref = delta_stats(old, new)
            assert delta_stats(old.cuda(), new.cuda()) == ref, old.dtype
            assert delta_stats(old.cuda().t(), new.cuda().t()) == delta_stats(old.t(), new.t())
            assert delta_stats(old, new.cuda()) == ref
