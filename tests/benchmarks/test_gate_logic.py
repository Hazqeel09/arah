"""Tests for the INH 7a benchmark harness: donor discovery, cold probe, and gate logic."""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from benchmarks.inh7a import find_donor, gate, probe
from benchmarks.inh7a.find_donor import (
    MAGIC_READ_BYTES,
    DonorCandidate,
    scan_roots,
    select_candidate,
    sniff_format,
)
from benchmarks.inh7a.gate import (
    ArmMeasurement,
    BaselineRecord,
    BenchmarkResults,
    CheckResult,
    CompositeComparisonError,
    GateError,
    GateReport,
    RemeasuredAbsolutes,
    RequiredAdditions,
    evaluate,
    median_and_mad,
)
from benchmarks.inh7a.probe import ArmSpec, ProbeError, ProbeResult, run_probe

from arah._canonical import canonical_dumps, canonical_loads
from arah._io import Entry, write_safetensors
from arah.errors import ArahError, DonorError
from arah.tensor_id import digest as tensor_digest

# --------------------------------------------------------------------------- helpers

_WORKLOAD_A = "a" * 64
_WORKLOAD_B = "b" * 64
_CFG_DONOR = "1" * 64
_CFG_REPLICA = "2" * 64
_CFG_PARETO = "3" * 64
_CFG_COMP = "4" * 64
_CFG_RAND = "5" * 64


def _baseline(
    *,
    disk_reduction_pct: float = 60.0,
    weight_vram_reduction_pct: float = 60.0,
    peak_vram_reduction_pct: float = 50.0,
    cold_load_speedup: float = 2.0,
    remeasured_absolutes: RemeasuredAbsolutes | None = None,
) -> BaselineRecord:
    return BaselineRecord(
        disk_reduction_pct=disk_reduction_pct,
        weight_vram_reduction_pct=weight_vram_reduction_pct,
        peak_vram_reduction_pct=peak_vram_reduction_pct,
        cold_load_speedup=cold_load_speedup,
        raw_param_count=100_000,
        int8_param_count=80_000,
        int8_tensor_count=16,
        total_tensor_count=24,
        alias_count=2,
        remeasured_absolutes=remeasured_absolutes,
    )


def _additions(**overrides: Any) -> RequiredAdditions:
    base: dict[str, Any] = {
        "partition_exact": True,
        "unaccounted_count": 0,
        "has_exact_errors": True,
        "has_selection_record": True,
        "has_oracle_arm": True,
        "has_random_arm": True,
        "has_reach_report": True,
        "training_free_verdict": "no-training-observed",
        "exposure_label": "fresh-to-author",
        "pareto_or_replica_recorded": True,
    }
    base.update(overrides)
    return RequiredAdditions(**base)


def _passing_results(
    *,
    comparator_remeasured: ArmMeasurement | None = None,
    arah_random: ArmMeasurement | None = None,
    fidelity_higher_is_better: bool = True,
) -> BenchmarkResults:
    donor = ArmMeasurement(
        arm_name="donor_fp32",
        workload_digest=_WORKLOAD_A,
        config_digest=_CFG_DONOR,
        disk_mb=(1000.0, 1000.0, 1000.0, 1000.0, 1000.0),
        weight_vram_mb=(1000.0, 1000.0, 1000.0, 1000.0, 1000.0),
        peak_vram_mb=(1500.0, 1500.0, 1500.0, 1500.0, 1500.0),
        load_s=(4.00, 4.02, 3.98, 4.01, 3.99),
        fidelity=(1.0, 1.0, 1.0, 1.0, 1.0),
    )
    replica = ArmMeasurement(
        arm_name="arah_replica",
        workload_digest=_WORKLOAD_A,
        config_digest=_CFG_REPLICA,
        disk_mb=(400.0, 400.0, 400.0, 400.0, 400.0),
        weight_vram_mb=(400.0, 400.0, 400.0, 400.0, 400.0),
        peak_vram_mb=(750.0, 750.0, 750.0, 750.0, 750.0),
        load_s=(2.00, 2.01, 1.99, 2.00, 2.02),
        fidelity=(0.950, 0.951, 0.949, 0.950, 0.952),
    )
    candidate = ArmMeasurement(
        arm_name="arah_pareto",
        workload_digest=_WORKLOAD_A,
        config_digest=_CFG_PARETO,
        disk_mb=(350.0, 350.0, 350.0, 350.0, 350.0),  # 65% > 60%
        weight_vram_mb=(349.0, 350.0, 351.0, 350.0, 349.5),  # 65% > 60%, tiny MAD
        peak_vram_mb=(600.0, 601.0, 599.0, 600.0, 600.5),  # 60% > 50%, tiny MAD
        load_s=(1.50, 1.51, 1.49, 1.50, 1.505),  # ~2.667x > 2.0x, tiny MAD
        fidelity=(0.955, 0.956, 0.954, 0.955, 0.955),  # >= replica
    )
    return BenchmarkResults(
        donor_fp32=donor,
        arah_replica=replica,
        arah_candidate=candidate,
        additions=_additions(),
        comparator_remeasured=comparator_remeasured,
        arah_random=arah_random,
        fidelity_higher_is_better=fidelity_higher_is_better,
    )


def _make_safetensors_bytes(header_obj: dict[str, Any], payload: bytes = b"") -> bytes:
    header = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + payload


# --------------------------------------------------------------------------- gate tests


def test_median_and_mad_exact() -> None:
    med, mad = median_and_mad([10.0, 2.0, 4.0, 6.0, 8.0])
    assert med == 6.0
    assert mad == 2.0

    # Even length
    med_e, mad_e = median_and_mad([1.0, 2.0, 4.0, 9.0])
    assert med_e == 3.0
    assert mad_e == 1.5

    # Single value
    med_1, mad_1 = median_and_mad([3.5])
    assert med_1 == 3.5
    assert mad_1 == 0.0

    with pytest.raises(GateError):
        median_and_mad([])
    with pytest.raises(GateError):
        median_and_mad([1.0, math.nan])
    with pytest.raises(GateError):
        median_and_mad([1.0, math.inf])


def test_gate_pass_synthetic() -> None:
    results = _passing_results()
    baseline = _baseline()
    report = evaluate(results, baseline)

    assert report.overall == "strictly-better"
    assert report.workload_digest == _WORKLOAD_A
    assert report.comparator_status == "not-remeasured"
    assert all(c.status == "pass" for c in report.checks)

    # Canonical JSON round-trip is exact.
    raw = report.to_canonical_json()
    roundtripped = GateReport.from_canonical_json(raw)
    assert roundtripped == report
    assert canonical_dumps(report.to_json()) == raw

    # held-out exposure label passes when non-empty evidence is provided.
    res_held = replace(
        results,
        additions=_additions(
            exposure_label="held-out", exposure_evidence="split-manifest:sha256:01"
        ),
    )
    assert evaluate(res_held, baseline).overall == "strictly-better"


def test_gate_regression_fails() -> None:
    results = _passing_results()
    baseline = _baseline()

    # One reduction 0.7 percentage points below recorded (59.3% vs 60.0% recorded).
    regressed_candidate = replace(
        results.arah_candidate,
        weight_vram_mb=(407.0, 407.0, 407.0, 407.0, 407.0),
    )
    regressed = replace(results, arah_candidate=regressed_candidate)
    report = evaluate(regressed, baseline)

    assert report.overall == "fail"
    by_name = {c.name: c for c in report.checks}
    assert by_name["reduction.weight_vram_pct"].status == "fail"
    assert by_name["reduction.weight_vram_pct"].margin is not None
    assert math.isclose(by_name["reduction.weight_vram_pct"].margin, -0.7, abs_tol=1e-9)
    assert by_name["reduction.disk_pct"].status == "pass"


def test_gate_margin_below_noise_inconclusive() -> None:
    results = _passing_results()
    baseline = _baseline(cold_load_speedup=2.0)

    # Speedup median is ~2.05x (+0.05 margin), while load_s noise makes speedup MAD ~0.10.
    noisy_load_candidate = replace(
        results.arah_candidate,
        load_s=(1.80, 1.88, 1.95, 2.05, 2.15),  # median=1.95 -> speedup=4.0/1.95=2.051, MAD=0.10
    )
    noisy = replace(results, arah_candidate=noisy_load_candidate)
    report = evaluate(noisy, baseline)

    assert report.overall == "inconclusive"
    by_name = {c.name: c for c in report.checks}
    chk = by_name["reduction.cold_load_speedup"]
    assert chk.status == "inconclusive"
    assert chk.margin is not None
    assert chk.margin > 0.0
    assert chk.margin_in_mad is not None
    assert chk.margin_in_mad < 2.0

    # Fidelity dipping slightly below replica within 2 MAD is also inconclusive.
    dip_candidate = replace(
        results.arah_candidate,
        fidelity=(0.948, 0.949, 0.950, 0.947, 0.951),  # median 0.949 vs replica 0.950 (MAD~0.0014)
    )
    report_dip = evaluate(replace(results, arah_candidate=dip_candidate), baseline)
    assert report_dip.overall == "inconclusive"
    assert {c.name: c for c in report_dip.checks}["fidelity.vs_replica"].status == "inconclusive"

    # Fidelity dipping far below replica (>= 2 MAD) fails.
    bad_fid_candidate = replace(
        results.arah_candidate,
        fidelity=(0.930, 0.931, 0.929, 0.930, 0.930),
    )
    report_bad = evaluate(replace(results, arah_candidate=bad_fid_candidate), baseline)
    assert report_bad.overall == "fail"
    assert {c.name: c for c in report_bad.checks}["fidelity.vs_replica"].status == "fail"


def test_gate_fidelity_lower_is_better_and_fail_beats_inconclusive() -> None:
    results = _passing_results(fidelity_higher_is_better=False)
    # Lower is better: replica has 0.050, candidate has 0.045 -> passes.
    res_lower = replace(
        results,
        arah_replica=replace(results.arah_replica, fidelity=(0.050, 0.051, 0.049, 0.050, 0.050)),
        arah_candidate=replace(
            results.arah_candidate, fidelity=(0.045, 0.046, 0.044, 0.045, 0.045)
        ),
    )
    assert evaluate(res_lower, _baseline()).overall == "strictly-better"

    # Fail takes precedence over inconclusive.
    both = replace(
        results,
        arah_candidate=replace(
            results.arah_candidate,
            disk_mb=(450.0, 450.0, 450.0, 450.0, 450.0),  # 55% < 60% -> fail
            load_s=(1.80, 1.88, 1.95, 2.05, 2.15),  # inconclusive
        ),
    )
    rep = evaluate(both, _baseline())
    assert rep.overall == "fail"
    statuses = {c.name: c.status for c in rep.checks}
    assert statuses["reduction.disk_pct"] == "fail"
    assert statuses["reduction.cold_load_speedup"] == "inconclusive"


def test_gate_composite_arms_refused() -> None:
    results = _passing_results()
    baseline = _baseline()

    # Candidate digest differs from donor.
    bad_cand = replace(
        results,
        arah_candidate=replace(results.arah_candidate, workload_digest=_WORKLOAD_B),
    )
    with pytest.raises(CompositeComparisonError) as exc_info:
        evaluate(bad_cand, baseline)
    assert exc_info.value.code == "bench.composite"
    assert isinstance(exc_info.value, ArahError)

    # Replica digest differs from donor.
    bad_rep = replace(
        results,
        arah_replica=replace(results.arah_replica, workload_digest=_WORKLOAD_B),
    )
    with pytest.raises(CompositeComparisonError):
        evaluate(bad_rep, baseline)

    # Remeasured comparator digest differs.
    bad_comp = ArmMeasurement(
        arm_name="comparator_remeasured",
        workload_digest=_WORKLOAD_B,
        config_digest=_CFG_COMP,
        disk_mb=(400.0,) * 5,
        weight_vram_mb=(400.0,) * 5,
        peak_vram_mb=(750.0,) * 5,
        load_s=(2.0,) * 5,
        fidelity=(0.95,) * 5,
    )
    with pytest.raises(CompositeComparisonError):
        evaluate(replace(results, comparator_remeasured=bad_comp), baseline)

    # Random arm digest differs.
    bad_rand = ArmMeasurement(
        arm_name="arah_random",
        workload_digest=_WORKLOAD_B,
        config_digest=_CFG_RAND,
        disk_mb=(350.0,) * 5,
        weight_vram_mb=(350.0,) * 5,
        peak_vram_mb=(600.0,) * 5,
        load_s=(1.5,) * 5,
        fidelity=(0.90,) * 5,
    )
    with pytest.raises(CompositeComparisonError):
        evaluate(replace(results, arah_random=bad_rand), baseline)


@pytest.mark.parametrize(
    ("override", "expected_check"),
    [
        ({"partition_exact": False}, "addition.partition_exact"),
        ({"unaccounted_count": 1}, "addition.unaccounted"),
        ({"has_exact_errors": False}, "addition.exact_errors"),
        ({"has_selection_record": False}, "addition.selection_record"),
        ({"has_oracle_arm": False}, "addition.oracle_arm"),
        ({"has_random_arm": False}, "addition.random_arm"),
        ({"has_reach_report": False}, "addition.reach_report"),
        ({"training_free_verdict": "trained"}, "addition.training_free_verdict"),
        ({"training_free_verdict": "fitted-at-inference"}, "addition.training_free_verdict"),
        ({"training_free_verdict": "modified-without-gradient"}, "addition.training_free_verdict"),
        ({"exposure_label": "session-unverified"}, "addition.exposure_label"),
        ({"exposure_label": "exposed"}, "addition.exposure_label"),
        ({"pareto_or_replica_recorded": False}, "addition.pareto_or_replica_recorded"),
    ],
)
def test_gate_missing_addition_fails(override: dict[str, Any], expected_check: str) -> None:
    results = replace(_passing_results(), additions=_additions(**override))
    report = evaluate(results, _baseline())

    assert report.overall == "fail"
    by_name = {c.name: c for c in report.checks}
    assert by_name[expected_check].status == "fail"


def test_gate_remeasured_comparator_checked() -> None:
    # 1. Comparator remeasured as an ArmMeasurement: arah beats all 4 absolutes -> pass.
    comp_pass = ArmMeasurement(
        arm_name="comparator_remeasured",
        workload_digest=_WORKLOAD_A,
        config_digest=_CFG_COMP,
        disk_mb=(400.0, 400.0, 400.0, 400.0, 400.0),
        weight_vram_mb=(400.0, 401.0, 399.0, 400.0, 400.0),
        peak_vram_mb=(750.0, 751.0, 749.0, 750.0, 750.0),
        load_s=(2.00, 2.01, 1.99, 2.00, 2.02),
        fidelity=(0.950, 0.950, 0.950, 0.950, 0.950),
    )
    rep_pass = evaluate(_passing_results(comparator_remeasured=comp_pass), _baseline())
    assert rep_pass.overall == "strictly-better"
    assert rep_pass.comparator_status == "remeasured"
    names = {c.name for c in rep_pass.checks}
    assert {
        "remeasured.disk_mb",
        "remeasured.weight_vram_mb",
        "remeasured.peak_vram_mb",
        "remeasured.load_s",
    }.issubset(names)

    # 2. Comparator remeasured is faster than arah (1.2s vs 1.5s) -> fail.
    comp_faster = replace(comp_pass, load_s=(1.20, 1.21, 1.19, 1.20, 1.20))
    rep_fail = evaluate(_passing_results(comparator_remeasured=comp_faster), _baseline())
    assert rep_fail.overall == "fail"
    assert {c.name: c for c in rep_fail.checks}["remeasured.load_s"].status == "fail"

    # 3. Comparator remeasured via BaselineRecord.remeasured_absolutes: pass and fail.
    base_abs_pass = _baseline(
        remeasured_absolutes=RemeasuredAbsolutes(
            workload_digest=_WORKLOAD_A,
            disk_mb=400.0,
            weight_vram_mb=400.0,
            peak_vram_mb=750.0,
            load_s=2.0,
        )
    )
    rep_abs_pass = evaluate(_passing_results(), base_abs_pass)
    assert rep_abs_pass.overall == "strictly-better"
    assert rep_abs_pass.comparator_status == "remeasured"

    base_abs_fail = _baseline(
        remeasured_absolutes=RemeasuredAbsolutes(
            workload_digest=_WORKLOAD_A,
            disk_mb=300.0,  # smaller than arah's 350.0 MB -> fail
            weight_vram_mb=400.0,
            peak_vram_mb=750.0,
            load_s=2.0,
        )
    )
    rep_abs_fail = evaluate(_passing_results(), base_abs_fail)
    assert rep_abs_fail.overall == "fail"
    assert {c.name: c for c in rep_abs_fail.checks}["remeasured.disk_mb"].status == "fail"

    # 4. Providing both comparator_remeasured AND baseline.remeasured_absolutes is refused.
    with pytest.raises(GateError):
        evaluate(_passing_results(comparator_remeasured=comp_pass), base_abs_pass)


def test_gate_strict_validation_and_cli(tmp_path: Path) -> None:
    # Insufficient repeats refused.
    short_donor = replace(
        _passing_results().donor_fp32,
        disk_mb=(1000.0, 1000.0),
        weight_vram_mb=(1000.0, 1000.0),
        peak_vram_mb=(1500.0, 1500.0),
        load_s=(4.0, 4.0),
        fidelity=(1.0, 1.0),
    )
    with pytest.raises(GateError) as exc_info:
        evaluate(replace(_passing_results(), donor_fp32=short_donor), _baseline())
    assert exc_info.value.code == "bench.insufficient_repeats"

    # Strict deserialization rejects extra/missing keys and wrong types (bool as int).
    b_dict = _baseline().to_json()
    assert BaselineRecord.from_json(b_dict) == _baseline()
    with pytest.raises(GateError):
        BaselineRecord.from_json({**b_dict, "unexpected": 1})
    with pytest.raises(GateError):
        BaselineRecord.from_json({**b_dict, "raw_param_count": True})

    r_dict = _passing_results().to_json()
    assert BenchmarkResults.from_json(r_dict) == _passing_results()
    with pytest.raises(GateError):
        BenchmarkResults.from_json({**r_dict, "extra": 0})

    # CLI end-to-end: pass (exit 0), fail (exit 1), inconclusive (exit 2).
    res_path = tmp_path / "results.json"
    base_path = tmp_path / "baseline.json"
    res_path.write_text(_passing_results().to_canonical_json(), encoding="utf-8")
    base_path.write_text(_baseline().to_canonical_json(), encoding="utf-8")

    out = io.StringIO()
    err = io.StringIO()
    code = gate.main(["--results", str(res_path), "--baseline", str(base_path)], out=out, err=err)
    assert code == 0
    assert err.getvalue() == ""
    cli_report = GateReport.from_canonical_json(out.getvalue().strip())
    assert cli_report.overall == "strictly-better"

    # Fail exit code = 1
    bad_res = replace(_passing_results(), additions=_additions(unaccounted_count=2))
    res_path.write_text(bad_res.to_canonical_json(), encoding="utf-8")
    out2 = io.StringIO()
    code2 = gate.main(["--results", str(res_path), "--baseline", str(base_path)], out=out2)
    assert code2 == 1
    assert GateReport.from_canonical_json(out2.getvalue().strip()).overall == "fail"

    # Inconclusive exit code = 2
    inc_res = replace(
        _passing_results(),
        arah_candidate=replace(
            _passing_results().arah_candidate,
            load_s=(1.80, 1.88, 1.95, 2.05, 2.15),
        ),
    )
    res_path.write_text(inc_res.to_canonical_json(), encoding="utf-8")
    out3 = io.StringIO()
    code3 = gate.main(["--results", str(res_path), "--baseline", str(base_path)], out=out3)
    assert code3 == 2
    assert GateReport.from_canonical_json(out3.getvalue().strip()).overall == "inconclusive"

    # Composite mismatch exit code = 3
    comp_bad = replace(
        _passing_results(),
        arah_candidate=replace(_passing_results().arah_candidate, workload_digest=_WORKLOAD_B),
    )
    res_path.write_text(comp_bad.to_canonical_json(), encoding="utf-8")
    out4 = io.StringIO()
    err4 = io.StringIO()
    code4 = gate.main(
        ["--results", str(res_path), "--baseline", str(base_path)], out=out4, err=err4
    )
    assert code4 == 3
    assert "composite" in err4.getvalue().lower()

    # Exact zero-MAD tie on disk_mb (60.0% == 60.0% recorded) passes non-inferiority.
    tie_res = replace(
        _passing_results(),
        arah_candidate=replace(
            _passing_results().arah_candidate,
            disk_mb=(400.0, 400.0, 400.0, 400.0, 400.0),
        ),
    )
    tie_rep = evaluate(tie_res, _baseline())
    assert tie_rep.overall == "strictly-better"
    assert {c.name: c for c in tie_rep.checks}["reduction.disk_pct"].margin == 0.0

    # Zero donor VRAM denominator raises GateError cleanly (no ZeroDivisionError).
    zero_vram = replace(
        _passing_results(),
        donor_fp32=replace(_passing_results().donor_fp32, weight_vram_mb=(0.0,) * 5),
    )
    with pytest.raises(GateError) as exc_zero:
        evaluate(zero_vram, _baseline())
    assert exc_zero.value.code == "bench.gate.zero_denominator"

    # CheckResult round-trip
    chk = CheckResult(
        name="reduction.disk_pct",
        status="pass",
        margin=5.0,
        noise_mad=0.0,
        margin_in_mad=None,
        detail="ok",
    )
    assert CheckResult.from_json(chk.to_json()) == chk


# --------------------------------------------------------------------------- find_donor tests


def test_find_donor_never_reads_past_magic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a fake tree with zip (.ckpt), safetensors (.safetensors), pickle (.pt),
    # ignored (.txt), symlinked file, and symlinked directory.
    sub = tmp_path / "nested"
    sub.mkdir()
    outside = tmp_path / "outside_target"
    outside.mkdir()

    zip_file = sub / "donor_zip.ckpt"
    zip_payload = b"PK\x03\x04" + b"\x00" * 4096
    zip_file.write_bytes(zip_payload)

    st_file = sub / "weights.safetensors"
    st_payload = _make_safetensors_bytes({"__metadata__": {"format": "pt"}}, b"\x01" * 1024)
    st_file.write_bytes(st_payload)

    pkl_file = sub / "legacy.pt"
    pkl_payload = b"\x80\x04\x95" + b"A" * 2048  # legacy pickle header; must never be read past 8B
    pkl_file.write_bytes(pkl_payload)

    txt_file = sub / "notes.txt"
    txt_file.write_text("not a checkpoint", encoding="utf-8")

    # Symlink to a real checkpoint outside root, and symlinked dir inside root.
    outside_ckpt = outside / "secret.ckpt"
    outside_ckpt.write_bytes(b"PK\x03\x04" + b"\xff" * 8192)
    file_link = sub / "linked.ckpt"
    file_link.symlink_to(outside_ckpt)
    dir_link = sub / "linked_dir"
    dir_link.symlink_to(outside)

    # Patch builtins.open to track every byte read per file.
    real_open = builtins.open
    bytes_read_by_path: dict[Path, int] = {}

    class _CountingWrapper:
        def __init__(self, f: Any, p: Path) -> None:
            self._f = f
            self._p = p

        def read(self, size: int = -1) -> Any:
            data = self._f.read(size)
            bytes_read_by_path[self._p] = bytes_read_by_path.get(self._p, 0) + len(data)
            return data

        def readinto(self, buf: Any) -> Any:
            n = self._f.readinto(buf)
            if n:
                bytes_read_by_path[self._p] = bytes_read_by_path.get(self._p, 0) + n
            return n

        def __getattr__(self, name: str) -> Any:
            return getattr(self._f, name)

        def __enter__(self) -> _CountingWrapper:
            self._f.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._f.__exit__(*args)

    def _patched_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        f = real_open(file, mode, *args, **kwargs)
        if "b" in mode and "r" in mode:
            return _CountingWrapper(f, Path(os.fspath(file)))
        return f

    monkeypatch.setattr(builtins, "open", _patched_open)

    candidates = scan_roots([sub])

    # Symlinks (both file and directory) were NOT followed; .txt was ignored.
    found_map = {c.path: c for c in candidates}
    assert set(found_map) == {zip_file, st_file, pkl_file}
    assert found_map[zip_file].fmt == "zip"
    assert found_map[st_file].fmt == "safetensors"
    assert found_map[pkl_file].fmt == "unknown"

    # Sorted deterministically by (-size, str(path)).
    assert [c.path for c in candidates] == [zip_file, pkl_file, st_file]

    # Every opened file had AT MOST 8 bytes read without --hash!
    assert bytes_read_by_path
    for p, count in bytes_read_by_path.items():
        assert count <= MAGIC_READ_BYTES, (
            f"read {count} bytes from {p}, limit is {MAGIC_READ_BYTES}"
        )
    assert outside_ckpt not in bytes_read_by_path

    # Direct sniff_format refuses symlinks cleanly.
    with pytest.raises(DonorError):
        sniff_format(file_link)

    # CLI listing without --hash reads <= 8 bytes and formats tab-separated lines.
    bytes_read_by_path.clear()
    out = io.StringIO()
    err = io.StringIO()
    rc = find_donor.main(["--root", str(sub)], out=out, err=err)
    assert rc == 0
    assert err.getvalue() == ""
    lines = out.getvalue().strip().splitlines()
    assert len(lines) == 3
    assert lines[0] == f"{zip_file}\t{len(zip_payload)}\tzip"
    for p, count in bytes_read_by_path.items():
        assert count <= MAGIC_READ_BYTES, f"CLI read {count} bytes from {p}"

    # --pick-size + --pick-name selects uniquely; --hash hashes ONLY the chosen file.
    bytes_read_by_path.clear()
    out_h = io.StringIO()
    err_h = io.StringIO()
    rc_h = find_donor.main(
        [
            "--root",
            str(sub),
            "--pick-size",
            str(len(st_payload)),
            "--pick-name",
            "weights.safetensors",
            "--hash",
        ],
        out=out_h,
        err=err_h,
    )
    assert rc_h == 0
    expected_sha = hashlib.sha256(st_payload).hexdigest()
    assert out_h.getvalue().strip() == f"{st_file}\t{len(st_payload)}\tsafetensors\t{expected_sha}"
    # Non-chosen files still had <= 8 bytes read; chosen file read magic + full payload.
    assert bytes_read_by_path[zip_file] <= MAGIC_READ_BYTES
    assert bytes_read_by_path[pkl_file] <= MAGIC_READ_BYTES

    # Non-matching --pick-size exits non-zero with clear message.
    out_miss = io.StringIO()
    err_miss = io.StringIO()
    rc_miss = find_donor.main(
        ["--root", str(sub), "--pick-size", "999999", "--pick-name", "nope.ckpt"],
        out=out_miss,
        err=err_miss,
    )
    assert rc_miss != 0
    assert err_miss.getvalue().strip()

    # Ambiguous selection (2 files with same size & basename in different dirs) exits non-zero.
    dup_a = tmp_path / "dup_a"
    dup_b = tmp_path / "dup_b"
    dup_a.mkdir()
    dup_b.mkdir()
    (dup_a / "same.ckpt").write_bytes(b"PK\x03\x04" + b"\x00" * 16)
    (dup_b / "same.ckpt").write_bytes(b"PK\x03\x04" + b"\x00" * 16)
    with pytest.raises(DonorError) as exc_ambig:
        select_candidate(scan_roots([dup_a, dup_b]), pick_size=20, pick_name="same.ckpt")
    assert exc_ambig.value.code == "donor.ambiguous"

    # Output cap of at most 20 lines even when >20 files exist.
    many = tmp_path / "many"
    many.mkdir()
    for i in range(25):
        (many / f"m_{i:02d}.ckpt").write_bytes(b"PK\x03\x04" + b"\x00" * (10 + i))
    out_many = io.StringIO()
    assert find_donor.main(["--root", str(many)], out=out_many) == 0
    assert len(out_many.getvalue().strip().splitlines()) == 20

    # Truncated or oversized-header .safetensors sniffs as unknown without reading past 8 bytes.
    trunc_st = tmp_path / "trunc.safetensors"
    trunc_st.write_bytes(b"\x01\x02\x03")
    assert sniff_format(trunc_st) == "unknown"
    bogus_st = tmp_path / "bogus.safetensors"
    bogus_st.write_bytes(struct.pack("<Q", 999999) + b"{}")
    assert sniff_format(bogus_st) == "unknown"

    # DonorCandidate validation
    c = DonorCandidate(path=zip_file, size=10, fmt="zip")
    assert c.size == 10
    with pytest.raises(DonorError):
        DonorCandidate(path=zip_file, size=-1, fmt="zip")


# --------------------------------------------------------------------------- probe tests


def test_probe_page_cache_and_cpu_json(tmp_path: Path) -> None:
    # Create a real synthetic safetensors file using arah._io.write_safetensors.
    st_path = tmp_path / "arm_weights.safetensors"
    t = torch.arange(256, dtype=torch.float32).reshape(16, 16)
    entries: list[Entry] = [("layer.weight", lambda: t, tensor_digest(t))]
    write_safetensors(st_path, entries)
    expected_bytes = st_path.stat().st_size

    spec = ArmSpec(
        arm_name="synthetic_cpu",
        files=(str(st_path),),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="safetensors",
        warmup_runs=1,
        seed=7,
    )

    # 1. Direct Python invocation
    res = run_probe(spec)
    assert isinstance(res, ProbeResult)
    assert res.arm_name == "synthetic_cpu"
    assert res.workload_digest == _WORKLOAD_A
    assert res.device == "cpu"
    assert res.disk_bytes == expected_bytes
    assert math.isclose(res.disk_mb, expected_bytes / 1_000_000.0, rel_tol=0.0, abs_tol=1e-12)
    assert res.load_s >= 0.0
    assert res.workload_s >= 0.0
    assert res.weight_vram_mb == 0.0
    assert res.peak_vram_mb == 0.0
    if sys.platform.startswith("linux"):
        assert res.page_cache_dropped is True
        assert res.cached_kb_before is not None
        assert res.cached_kb_before >= 0
        assert res.cached_kb_after is not None
        assert res.cached_kb_after >= 0

    # Round-trip canonical JSON
    raw = res.to_canonical_json()
    assert ProbeResult.from_canonical_json(raw) == res
    assert canonical_loads(raw) == res.to_json()

    # 2. Isolated subprocess invocation: `python -I benchmarks/inh7a/probe.py --arm <json>`
    probe_script = Path(__file__).resolve().parents[2] / "benchmarks" / "inh7a" / "probe.py"
    spec_file = tmp_path / "arm.json"
    spec_file.write_text(spec.to_canonical_json(), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-I", str(probe_script), "--arm", str(spec_file)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"probe.py failed: stderr={proc.stderr!r}"
    sub_res = ProbeResult.from_canonical_json(proc.stdout.strip())
    assert sub_res.arm_name == "synthetic_cpu"
    assert sub_res.disk_bytes == expected_bytes
    assert sub_res.disk_mb == res.disk_mb
    assert sub_res.weight_vram_mb == 0.0
    assert sub_res.peak_vram_mb == 0.0

    # 3. Also test inline canonical JSON on --arm with mode="read_bytes"
    spec_rb = ArmSpec(
        arm_name="synthetic_read",
        files=(str(st_path),),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="read_bytes",
        warmup_runs=1,
        seed=0,
    )
    out = io.StringIO()
    err = io.StringIO()
    rc = probe.main(["--arm", spec_rb.to_canonical_json()], out=out, err=err)
    assert rc == 0
    assert err.getvalue() == ""
    rb_res = ProbeResult.from_canonical_json(out.getvalue().strip())
    assert rb_res.disk_bytes == expected_bytes

    # 4. Symlink file in ArmSpec is refused cleanly.
    link_path = tmp_path / "link.safetensors"
    link_path.symlink_to(st_path)
    bad_spec = ArmSpec(
        arm_name="bad_symlink",
        files=(str(link_path),),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="noop",
    )
    with pytest.raises(ProbeError):
        run_probe(bad_spec)

    # 5. Missing /proc/meminfo and custom loader_fn/workload_fn work cleanly.
    calls: list[str] = []
    custom_res = run_probe(
        ArmSpec(
            arm_name="custom_cpu",
            files=(str(st_path),),
            workload_digest=_WORKLOAD_A,
            device="cpu",
            mode="noop",
            warmup_runs=2,
        ),
        loader_fn=lambda s: calls.append("load") or "loaded",
        workload_fn=lambda obj, s: calls.append(f"work:{obj}"),
        meminfo_path=tmp_path / "missing_meminfo",
    )
    assert custom_res.cached_kb_before is None
    assert custom_res.cached_kb_after is None
    assert calls == ["load", "work:loaded", "work:loaded", "work:loaded"]


# --------------------------------------------------------------------------- fix round 1 tests


def _test_callable_loader(spec: ArmSpec) -> str:
    return f"loaded:{spec.arm_name}"


def _test_callable_workload(loaded: Any, spec: ArmSpec) -> str:
    return f"ran:{loaded}:{spec.seed}"


def test_gate_held_out_exposure_evidence() -> None:
    results = _passing_results()
    baseline = _baseline()

    # held-out without evidence FAILS addition.exposure_label.
    res_no_ev = replace(
        results,
        additions=_additions(exposure_label="held-out", exposure_evidence=None),
    )
    rep_no_ev = evaluate(res_no_ev, baseline)
    assert rep_no_ev.overall == "fail"
    assert {c.name: c for c in rep_no_ev.checks}["addition.exposure_label"].status == "fail"

    # held-out with empty or whitespace-only evidence FAILS addition.exposure_label.
    for blank in ("", "   ", "\t\n "):
        res_blank = replace(
            results,
            additions=_additions(exposure_label="held-out", exposure_evidence=blank),
        )
        rep_blank = evaluate(res_blank, baseline)
        assert rep_blank.overall == "fail"
        assert {c.name: c for c in rep_blank.checks}["addition.exposure_label"].status == "fail"

    # held-out with non-empty evidence PASSES.
    ev = "held-out-split-manifest:sha256:deadbeef"
    res_with_ev = replace(
        results,
        additions=_additions(exposure_label="held-out", exposure_evidence=ev),
    )
    rep_with_ev = evaluate(res_with_ev, baseline)
    assert rep_with_ev.overall == "strictly-better"
    assert {c.name: c for c in rep_with_ev.checks}["addition.exposure_label"].status == "pass"

    # fresh-to-author without evidence PASSES.
    res_fresh = replace(
        results,
        additions=_additions(exposure_label="fresh-to-author", exposure_evidence=None),
    )
    assert evaluate(res_fresh, baseline).overall == "strictly-better"

    # Strict validation & JSON round-trip for exposure_evidence.
    assert RequiredAdditions.from_json(res_with_ev.additions.to_json()) == res_with_ev.additions
    assert RequiredAdditions.from_json(res_fresh.additions.to_json()) == res_fresh.additions
    for bad_ev in (123, True, ["ev"], {"k": "v"}):
        with pytest.raises(GateError):
            _additions(exposure_evidence=bad_ev)
        bad_dict = {**res_fresh.additions.to_json(), "exposure_evidence": bad_ev}
        with pytest.raises(GateError):
            RequiredAdditions.from_json(bad_dict)


def test_gate_remeasured_absolutes_workload_digest_parity() -> None:
    results = _passing_results()
    mismatched_base = _baseline(
        remeasured_absolutes=RemeasuredAbsolutes(
            workload_digest=_WORKLOAD_B,
            disk_mb=400.0,
            weight_vram_mb=400.0,
            peak_vram_mb=750.0,
            load_s=2.0,
        )
    )
    with pytest.raises(CompositeComparisonError) as exc_info:
        evaluate(results, mismatched_base)
    assert exc_info.value.code == "bench.composite"

    # Strict 64-hex validation on RemeasuredAbsolutes.workload_digest.
    for bad_digest in ("", "short", "A" * 64, "g" * 64, 123, None):
        with pytest.raises(GateError):
            RemeasuredAbsolutes(
                workload_digest=bad_digest,  # type: ignore[arg-type]
                disk_mb=400.0,
                weight_vram_mb=400.0,
                peak_vram_mb=750.0,
                load_s=2.0,
            )

    # Round-trip includes workload_digest.
    ra = RemeasuredAbsolutes(
        workload_digest=_WORKLOAD_A,
        disk_mb=400.0,
        weight_vram_mb=400.0,
        peak_vram_mb=750.0,
        load_s=2.0,
    )
    assert RemeasuredAbsolutes.from_json(ra.to_json()) == ra


def test_gate_zero_noise_exact_percentage_ties() -> None:
    """All 99 integer percentages (1%..99% with donor=1000.0) must pass exact zero-noise ties."""
    base_results = _passing_results()
    for pct in range(1, 100):
        arah_disk = float(1000 - 10 * pct)
        res = replace(
            base_results,
            arah_candidate=replace(
                base_results.arah_candidate,
                disk_mb=(arah_disk,) * 5,
            ),
        )
        base = _baseline(disk_reduction_pct=float(pct))
        rep = evaluate(res, base)
        chk = {c.name: c for c in rep.checks}["reduction.disk_pct"]
        assert chk.status == "pass", f"exact {pct}% tie falsely failed: {chk}"
        assert chk.margin == 0.0
        assert chk.noise_mad == 0.0
        assert rep.overall == "strictly-better"


def test_fifo_nonblocking_rejected_no_hang(tmp_path: Path) -> None:
    fifo = tmp_path / "trap.safetensors"
    os.mkfifo(fifo)

    # find_donor.sniff_format and hash_file_nofollow reject without hanging.
    with pytest.raises(DonorError) as exc_sniff:
        sniff_format(fifo)
    assert exc_sniff.value.code == "donor.unsafe_format"

    with pytest.raises(DonorError) as exc_hash:
        find_donor.hash_file_nofollow(fifo)
    assert exc_hash.value.code == "donor.unsafe_format"

    with pytest.raises(DonorError) as exc_open:
        find_donor._nofollow_opener(str(fifo), os.O_RDONLY)
    assert exc_open.value.code == "donor.unsafe_format"

    # probe.drop_page_cache and _default_load reject FIFOs without hanging.
    with pytest.raises(ProbeError) as exc_drop:
        probe.drop_page_cache([fifo])
    assert exc_drop.value.code == "bench.probe.invalid"

    spec_rb = ArmSpec(
        arm_name="fifo_rb",
        files=(str(fifo),),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="read_bytes",
    )
    with pytest.raises(ProbeError) as exc_rb:
        probe._default_load(spec_rb, [fifo])
    assert exc_rb.value.code == "bench.probe.invalid"

    spec_st = ArmSpec(
        arm_name="fifo_st",
        files=(str(fifo),),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="safetensors",
    )
    with pytest.raises(ProbeError) as exc_st:
        probe._default_load(spec_st, [fifo])
    assert exc_st.value.code == "bench.probe.invalid"


def test_malformed_inputs_raise_domain_errors_not_type_error() -> None:
    # 1. CheckResult.from_json with unhashable status=[]
    valid_chk = CheckResult(
        name="reduction.disk_pct",
        status="pass",
        margin=1.0,
        noise_mad=0.0,
        margin_in_mad=None,
        detail="ok",
    ).to_json()
    with pytest.raises(GateError):
        CheckResult.from_json({**valid_chk, "status": []})

    # 2 & 3. GateReport.from_json with unhashable overall=[] / comparator_status={}
    valid_rep = evaluate(_passing_results(), _baseline()).to_json()
    with pytest.raises(GateError):
        GateReport.from_json({**valid_rep, "overall": []})
    with pytest.raises(GateError):
        GateReport.from_json({**valid_rep, "comparator_status": {}})

    # 4. median_and_mad with non-sequence / str / bytes
    for bad_seq in (None, 123, "123", b"123"):
        with pytest.raises(GateError):
            median_and_mad(bad_seq)  # type: ignore[arg-type]

    # 5. run_probe with non-mapping / non-ArmSpec
    for bad_spec in (123, None, ["not", "a", "mapping"]):
        with pytest.raises(ProbeError):
            run_probe(bad_spec)  # type: ignore[arg-type]

    # Also ArmSpec.from_json with unhashable mode/device
    valid_arm = ArmSpec(
        arm_name="arm",
        files=(),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="noop",
    ).to_json()
    with pytest.raises(ProbeError):
        ArmSpec.from_json({**valid_arm, "mode": []})
    with pytest.raises(ProbeError):
        ArmSpec.from_json({**valid_arm, "device": {}})


def test_gate_extreme_floats_no_zero_div_or_inf() -> None:
    base_res = _passing_results()
    base = _baseline()

    # 1. Very small values (1e-200) whose square would underflow IEEE-754 float64 to 0.0.
    tiny_res = replace(
        base_res,
        donor_fp32=replace(
            base_res.donor_fp32,
            disk_mb=(1e-200, 1.01e-200, 0.99e-200, 1.01e-200, 0.99e-200),
            load_s=(4e-200, 4.01e-200, 3.99e-200, 4.01e-200, 3.99e-200),
        ),
        arah_candidate=replace(
            base_res.arah_candidate,
            disk_mb=(3e-201, 3e-201, 3e-201, 3e-201, 3e-201),  # 70% > 60%
            load_s=(1.5e-200, 1.505e-200, 1.495e-200, 1.5e-200, 1.5e-200),  # 2.67x > 2.0x
        ),
    )
    rep_tiny = evaluate(tiny_res, base)
    assert rep_tiny.overall == "strictly-better"
    by_name = {c.name: c for c in rep_tiny.checks}
    assert by_name["reduction.disk_pct"].status == "pass"
    assert by_name["reduction.cold_load_speedup"].status == "pass"

    # 2. Subnormal noise_mad (1e-318) or 1e-120 with huge margin (1e200): ratio overflows float
    # and must become None cleanly without raising OverflowError or GateError.
    for noise_val in (1e-318, 1e-120):
        huge_comp = RemeasuredAbsolutes(
            workload_digest=_WORKLOAD_A,
            disk_mb=2e200,
            weight_vram_mb=400.0,
            peak_vram_mb=750.0,
            load_s=2.0,
        )
        # Candidate disk_mb has median=1e200 and exact MAD=noise_val -> margin = 1e200.
        # Wait: 1e200 + 1e-318 == 1e200 in float64, so use candidate near 0 with comparator=1e200!
        cand_tiny = replace(
            base_res.arah_candidate,
            disk_mb=(
                2.0 * noise_val,
                noise_val,
                2.0 * noise_val,
                3.0 * noise_val,
                3.0 * noise_val,
            ),
        )
        donor_huge = replace(
            base_res.donor_fp32,
            disk_mb=(1e200,) * 5,
        )
        res_huge = replace(base_res, donor_fp32=donor_huge, arah_candidate=cand_tiny)
        rep_huge = evaluate(res_huge, _baseline(remeasured_absolutes=huge_comp))
        assert rep_huge.overall == "strictly-better"
        rem_chk = {c.name: c for c in rep_huge.checks}["remeasured.disk_mb"]
        assert rem_chk.status == "pass"
        assert rem_chk.margin_in_mad is None  # overflowed float range -> None, never inf
        # Canonical JSON serialization succeeds (no inf/nan).
        assert GateReport.from_canonical_json(rep_huge.to_canonical_json()) == rep_huge

    # 3. Direct check for negative huge margin over subnormal noise -> fail, margin_in_mad=None.
    neg_chk = gate._check_positive_margin(
        name="test.neg_overflow",
        margin_f=gate.Fraction(-1e200),
        noise_t1=gate.Fraction(1e-318),
        noise_t2=gate.Fraction(0),
        min_mad_margin=2.0,
        detail_prefix="extreme",
    )
    assert neg_chk.status == "fail"
    assert neg_chk.margin_in_mad is None


def test_probe_callable_mode_opt_in_and_module_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec_test_mod = ArmSpec(
        arm_name="callable_test",
        files=(),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="callable",
        warmup_runs=1,
        seed=42,
        loader="tests.benchmarks.test_gate_logic:_test_callable_loader",
        workload="tests.benchmarks.test_gate_logic:_test_callable_workload",
    )

    # 1. Refused by default in Python API.
    with pytest.raises(ProbeError) as exc_dis:
        run_probe(spec_test_mod)
    assert exc_dis.value.code == "bench.probe.callable_disabled"

    # 2. Refused by default in CLI.
    out_dis = io.StringIO()
    err_dis = io.StringIO()
    rc_dis = probe.main(["--arm", spec_test_mod.to_canonical_json()], out=out_dis, err=err_dis)
    assert rc_dis == 2
    assert "callable" in err_dis.getvalue().lower()

    # 3. Even with allow_callable=True, disallowed modules (e.g. os:getcwd) are refused by default.
    spec_evil = ArmSpec(
        arm_name="callable_os",
        files=(),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="callable",
        loader="os:getcwd",
        workload="os:getcwd",
    )
    with pytest.raises(ProbeError) as exc_mod:
        run_probe(spec_evil, allow_callable=True)
    assert exc_mod.value.code == "bench.probe.import"

    out_evil = io.StringIO()
    err_evil = io.StringIO()
    rc_evil = probe.main(
        ["--arm", spec_evil.to_canonical_json(), "--allow-callable"],
        out=out_evil,
        err=err_evil,
    )
    assert rc_evil == 2
    assert "allowed_modules" in err_evil.getvalue()

    # 4. Succeeds in Python with explicit opt-in and allowed_modules.
    ok_res = run_probe(
        spec_test_mod,
        allow_callable=True,
        allowed_modules=("tests.benchmarks.",),
    )
    assert ok_res.arm_name == "callable_test"

    # 5. Succeeds via CLI --allow-callable for a target inside DEFAULT_ALLOWED_MODULES.
    monkeypatch.setattr(probe, "_cli_test_loader", _test_callable_loader, raising=False)
    monkeypatch.setattr(probe, "_cli_test_workload", _test_callable_workload, raising=False)
    spec_allowed = ArmSpec(
        arm_name="callable_cli_ok",
        files=(),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="callable",
        loader="benchmarks.inh7a.probe:_cli_test_loader",
        workload="benchmarks.inh7a.probe:_cli_test_workload",
    )
    out_ok = io.StringIO()
    err_ok = io.StringIO()
    rc_ok = probe.main(
        ["--arm", spec_allowed.to_canonical_json(), "--allow-callable"],
        out=out_ok,
        err=err_ok,
    )
    assert rc_ok == 0, f"stderr={err_ok.getvalue()!r}"
    assert ProbeResult.from_canonical_json(out_ok.getvalue().strip()).arm_name == "callable_cli_ok"


def test_cli_invalid_utf8_and_oserror_clean_exit(tmp_path: Path) -> None:
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe")

    valid_res = tmp_path / "results.json"
    valid_base = tmp_path / "baseline.json"
    valid_res.write_text(_passing_results().to_canonical_json(), encoding="utf-8")
    valid_base.write_text(_baseline().to_canonical_json(), encoding="utf-8")

    # gate.py CLI with invalid UTF-8 results file
    out1, err1 = io.StringIO(), io.StringIO()
    rc1 = gate.main(["--results", str(bad_utf8), "--baseline", str(valid_base)], out=out1, err=err1)
    assert rc1 == 3
    assert err1.getvalue().startswith("error:")

    # gate.py CLI with invalid UTF-8 baseline file
    out2, err2 = io.StringIO(), io.StringIO()
    rc2 = gate.main(["--results", str(valid_res), "--baseline", str(bad_utf8)], out=out2, err=err2)
    assert rc2 == 3
    assert err2.getvalue().startswith("error:")

    # probe.py CLI with invalid UTF-8 --arm file
    out3, err3 = io.StringIO(), io.StringIO()
    rc3 = probe.main(["--arm", str(bad_utf8)], out=out3, err=err3)
    assert rc3 == 2
    assert err3.getvalue().startswith("error:")

    # probe._default_load mode="read_bytes" converts OSError to ProbeError
    missing = tmp_path / "does_not_exist.bin"
    spec_missing = ArmSpec(
        arm_name="missing_rb",
        files=(str(missing),),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="read_bytes",
    )
    with pytest.raises(ProbeError) as exc_io:
        probe._default_load(spec_missing, [missing])
    assert exc_io.value.code == "bench.probe.io"


def test_probe_safetensors_shard_key_no_collision(tmp_path: Path) -> None:
    dir_a = tmp_path / "shard_a"
    dir_b = tmp_path / "shard_b"
    dir_a.mkdir()
    dir_b.mkdir()
    shard_a = dir_a / "model.safetensors"
    shard_b = dir_b / "model.safetensors"

    t_a = torch.full((4,), 1.0, dtype=torch.float32)
    t_b = torch.full((4,), 2.0, dtype=torch.float32)
    write_safetensors(shard_a, [("w", lambda: t_a, tensor_digest(t_a))])
    write_safetensors(shard_b, [("w", lambda: t_b, tensor_digest(t_b))])

    spec = ArmSpec(
        arm_name="two_shards",
        files=(str(shard_a), str(shard_b)),
        workload_digest=_WORKLOAD_A,
        device="cpu",
        mode="safetensors",
        warmup_runs=1,
    )
    loaded = probe._default_load(spec, [shard_a, shard_b])
    assert set(loaded) == {"0:model.safetensors:w", "1:model.safetensors:w"}
    assert torch.equal(loaded["0:model.safetensors:w"], t_a)
    assert torch.equal(loaded["1:model.safetensors:w"], t_b)

    res = run_probe(spec)
    assert res.disk_bytes == shard_a.stat().st_size + shard_b.stat().st_size
