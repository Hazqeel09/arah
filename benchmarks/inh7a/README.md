# INH 7a Benchmark Harness

CPU-testable tooling for local donor discovery, cold-cache measurement probes, and the
strictly-better acceptance gate.

No downstream model names, weights, paths, or comparator numbers are committed to this
repository. Local comparator numbers live in git-ignored `benchmarks/inh7a/*.local.json`,
and benchmark outputs go to git-ignored `benchmarks/out/`.

## Memory-Capped Execution

Run all Python commands under the project virtual environment with a systemd memory cap:

```bash
systemd-run --user --scope -q --slice=claude-agents.slice -p MemoryMax=5G \
  .venv/bin/python <script-or-module> ...
```

## 1. Local Baseline Schema (`benchmarks/inh7a/baseline.local.json`)

`BaselineRecord` is serialized as **arah canonical JSON** (sorted keys, no whitespace,
exact `{"$f": float.hex()}` floats). Generate `benchmarks/inh7a/baseline.local.json` via
Python so floats are encoded canonically:

```python
from pathlib import Path
from benchmarks.inh7a.gate import BaselineRecord, RemeasuredAbsolutes

record = BaselineRecord(
    disk_reduction_pct=60.0,
    weight_vram_reduction_pct=60.0,
    peak_vram_reduction_pct=50.0,
    cold_load_speedup=2.0,
    raw_param_count=100_000,
    int8_param_count=80_000,
    int8_tensor_count=16,
    total_tensor_count=24,
    alias_count=2,
    remeasured_absolutes=None,  # or RemeasuredAbsolutes(disk_mb=..., ...)
)
Path("benchmarks/inh7a/baseline.local.json").write_text(
    record.to_canonical_json() + "\n",
    encoding="utf-8",
)
```

Fields:
- `disk_reduction_pct`, `weight_vram_reduction_pct`, `peak_vram_reduction_pct`:
  recorded percentage reductions against the donor FP32 arm (`[0.0, 100.0)`).
- `cold_load_speedup`: recorded `donor_load_s / compressed_load_s` ratio (`> 0.0`).
- `raw_param_count`, `int8_param_count`, `int8_tensor_count`, `total_tensor_count`,
  `alias_count`: recorded partition and deduplication counts.
- `remeasured_absolutes`: `null`, or an object with `disk_mb`, `weight_vram_mb`,
  `peak_vram_mb`, `load_s` (omit when supplying a full `comparator_remeasured` arm in
  `BenchmarkResults`).

## 2. Donor Discovery (`find_donor.py`)

Walks candidate directories using only `os.scandir` and `lstat` (never following symlinks),
sniffs container format from at most the first 8 bytes (`zip`, `safetensors`, or `unknown`),
and prints at most 20 tab-separated lines (`path\tsize\tformat`) sorted by `(-size, path)`.

```bash
# List up to 20 candidate files under default or custom roots
.venv/bin/python benchmarks/inh7a/find_donor.py --root /path/to/cache

# Select one exact file and stream its SHA-256 (16 MiB chunks) without reading other files past 8 bytes
.venv/bin/python benchmarks/inh7a/find_donor.py \
  --root /path/to/cache \
  --pick-size 123456789 \
  --pick-name checkpoint.ckpt \
  --hash
```

Format sniffing strictly obeys the 8-byte read budget (`buffering=0`, `O_NOFOLLOW`):
- `zip`: starts with `PK\x03\x04`.
- `safetensors`: `.safetensors` suffix whose 8-byte little-endian `uint64` header length `L`
  satisfies `2 <= L <= min(100_000_000, file_size - 8)`.
- `unknown`: all other files (legacy pickles are never read past byte 8).

## 3. Cold-Cache Subprocess Probe (`probe.py`)

Runs in a fresh isolated interpreter (`python -I`) to measure one benchmark arm:

```bash
.venv/bin/python -I benchmarks/inh7a/probe.py --arm benchmarks/out/arm_spec.json
```

`--arm` accepts either a path to a canonical JSON `ArmSpec` file or an inline canonical JSON
string. Execution order:
1. `lstat` all regular arm files (refusing symlinks) and sum `disk_bytes` (`disk_mb = disk_bytes / 1e6`).
2. Record `/proc/meminfo` `Cached` kB, drop arm files from page cache via
   `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)`, and record `Cached` kB again.
3. Time load (`perf_counter` + `torch.cuda.synchronize` when `device="cuda"`) and measure
   `weight_vram_mb` (`torch.cuda.memory_allocated() / 1e6`, `0.0` on CPU).
4. Execute `warmup_runs`, reset peak CUDA stats, execute the workload, and measure
   `peak_vram_mb` (`torch.cuda.max_memory_allocated() / 1e6`, `0.0` on CPU).
5. Emit canonical JSON (`ProbeResult`) to stdout.

## 4. Strictly-Better Gate (`gate.py`)

Evaluates canonical JSON `BenchmarkResults` against `baseline.local.json`:

```bash
.venv/bin/python benchmarks/inh7a/gate.py \
  --results benchmarks/out/inh7a_results.json \
  --baseline benchmarks/inh7a/baseline.local.json
```

Gate checks:
- **(f) Workload parity**: every present arm (`donor_fp32`, `arah_replica`,
  `arah_candidate`, and optional `comparator_remeasured` / `arah_random`) must share the
  exact same `workload_digest`; any mismatch raises `CompositeComparisonError`
  (`code="bench.composite"`).
- **(a) Reductions vs `donor_fp32`**: disk %, weight VRAM %, peak VRAM %, and cold load
  speedup computed from exact medians and quadrature-propagated MADs (default `>= 5`
  repeats). Negative margin is `fail`; non-negative margin `< 2 MAD` when noise `> 0` is
  `inconclusive`; zero-noise non-negative margin is an exact `pass`.
- **(b) Optional re-measured comparator**: when `comparator_remeasured` (or
  `baseline.remeasured_absolutes`) is present, checks `arah <= comparator` on all four
  absolutes with the same MAD rule. Otherwise `comparator_status` is `"not-remeasured"`.
- **(c) Fidelity vs `arah_replica`**: non-negative margin is `pass`; negative margin
  strictly within `(-2 MAD, 0)` is `inconclusive`; negative margin at or beyond `-2 MAD`
  (or any deterministic drop at zero noise) is `fail`.
- **(d) Required arah additions**: verifies exact partition, zero unaccounted parameters,
  exact errors, selection record with oracle and matched random arms, reach report,
  `training_free_verdict == "no-training-observed"`, acceptable exposure label
  (`"fresh-to-author"` or `"held-out"`), and recorded Pareto config or replica fallback.

Overall verdict and CLI exit codes:
- `0`: `"strictly-better"` (every check is `"pass"`)
- `1`: `"fail"` (at least one check is `"fail"`)
- `2`: `"inconclusive"` (no `"fail"`, at least one `"inconclusive"`)
- `3`: validation error or composite-comparison refusal
