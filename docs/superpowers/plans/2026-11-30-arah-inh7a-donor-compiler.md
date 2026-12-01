# arah INH 7a (Donor Compiler) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `arah.donor.open(path, digest=…, budget_bytes=…)` opens a pretrained donor lazily and safely. `arah.compress.compile(donor, …)` re-owns it as an inherited model with no training:
- exact deduplication by content hash;
- a per-tensor storage format (keep / fp16 / bf16 / INT8-per-channel / INT4-group / low-rank / drop) chosen by a measured Pareto search;
- exact per-tensor error;
- a partition certificate with an empty `unaccounted` set;
- an embedded written module;
- a measured training-free verdict;
- outcome capture with oracle and random arms;
- reach tracing;
- donor-aware exposure labels.

On the case-study donor it must be strictly better than the hand-built baseline compiler: no regression on disk −77.58%, weight VRAM −74.44%, peak VRAM −38.67% or cold load 1.85×, and every addition listed above.

**Architecture:**
- **Two new packages and four new modules:**
  - `arah.donor`: handles, format readers, layouts, lazy imports, convert, inspect.
  - `arah.compress`: formats, exact error, plan, certificate, Pareto, artifact, runtime.
  - `arah._exact`: exact dyadic arithmetic.
  - `arah.meter`: forward budgets, dataset roles, exposure ledger.
  - `arah.reach`: reach tracing.
  - `arah.training_free`: training-free certification.
- **Formats are recipes.** Every compressed value is an arah `Recipe` whose base is a registered construction (`imported_lazy`, `quant_rtn`, `dequant`, `low_rank`). Edits on top are ordinary `set` / `add` / `mul` overlays.
- **Storage.** Packed bytes go to one safetensors file through `_io.write_safetensors` (streamed) and to store blobs through `Store.put_tensor`. The manifest is canonical JSON.
- **History.** A compile result is committed through the Phase 2a transaction under `Commit.extensions["inh.compile"]`.

**Tech Stack:** Python ≥3.12; torch ≥2.9 (2.15 installed); numpy; safetensors. Stdlib only for new code (`zipfile` central directory, `pickletools`, `mmap`, `struct`, `hashlib`, `os.posix_fadvise`). No new runtime dependencies. Dev: pytest, hypothesis, ruff, mypy --strict. Benchmark only, never imported by `src/`: a separate `.venv-bench` holding whatever the external workload adapter needs.

**Spec:** `docs/roadmap.md`:
- INH items 1, 2, 6, 8 and 9 (milestone 7a);
- the case-study box (lessons 1, 2, 6, 7, 10);
- EVAL 9, 14, 15 and 17–22 (only the hooks 7a must emit);
- CAP.3 (the authored-to-inherited ratio of reached parameters);
- TGT 1, 2 and 4 (measured, never predicted, efficiency);
- Build order row 3.

Research inputs: `.superpowers/research/knowledge-inheritance.md`, and the private case-study notes.

## Prior art (research check, 2026-11-30)

The Verified column says whether I fetched the primary source this session.

| Topic | Source | What arah takes | What arah does differently | Verified |
|---|---|---|---|---|
| torch safe loading | [PyTorch 2.15 serialization notes](https://docs.pytorch.org/docs/2.15/notes/serialization.html) | From 2.6, `torch.load` uses `weights_only=True` unless `pickle_module` is passed. `add_safe_globals` allowlists globals. `get_unsafe_globals_in_checkpoint` lists them statically. `mmap=True` loads storages lazily (`MAP_PRIVATE`). `skip_data` is a prototype. | arah never calls `torch.load` on a donor. Its own opcode walker never calls any global, so weights-only safety does not depend on torch's unpickler being bug-free. | Yes |
| The weights-only hole | [NVD CVE-2025-32434](https://nvd.nist.gov/vuln/detail/cve-2025-32434), via search summary plus Red Hat Bugzilla | RCE through `weights_only=True` in torch ≤2.5.1, using the legacy tar format path. Fixed in 2.6.0. | Legacy tar and non-zip pickles are refused with `donor.unsafe_format`. Only the zip format is parsed. | Search result only (NVD page not fetched) |
| Pickle risk mitigation | [HF Hub pickle scanning](https://huggingface.co/docs/hub/security-pickle) | Read opcodes with `pickletools.genops` without executing anything. The dangerous opcodes are `GLOBAL`/`STACK_GLOBAL`/`REDUCE`. Allowlists beat custom Unpicklers, which have been bypassed (the CTF exploit cited there). Convert to safetensors. | arah interprets a strict opcode subset itself. Unknown globals become inert `Opaque(name)` values that are never imported or called. `convert(to="safetensors")` is a one-time, streamed, digest-recording conversion. | Yes |
| safetensors | [docs index](https://huggingface.co/docs/safetensors/index), [metadata parsing](https://huggingface.co/docs/safetensors/metadata_parsing) | An 8-byte little-endian u64 header length, then a JSON header with `dtype`/`shape`/`data_offsets`. Readable with range reads and no data. Zero-copy. Sharded models use `weight_map` in an index JSON. | arah parses the header itself (bounded by `_io.ST_MAX_HEADER_BYTES`) and mmaps through a checked fd, the same pattern as `Store.get_tensor`. Shards become one logical namespace. | Yes |
| Big-model loading | [accelerate: big model inference](https://huggingface.co/docs/accelerate/concept_guides/big_model_inference) | `init_empty_weights` (meta device, no RAM, no random init). Per-shard loading. The guide itself warns that "load_checkpoint_and_dispatch … do not perform any check on the correctness of your state dict". | arah builds on meta with `torch.device("meta")` and no accelerate. It assigns with `load_state_dict(assign=True, strict=True)` and then verifies ties and coverage. Anything missing raises. | Yes |
| Quantization formats | [Transformers GPTQ doc](https://huggingface.co/docs/transformers/main/quantization/gptq) | Bits 2/3/4/8, `group_size` default 128 (−1 = per column), `sym`, `desc_act`. Calibrated and fitted (block-wise Hessian updates). | GPTQ is a **fitted** method with a pinned-result interface (7a leaves the slot open and does not implement it). 7a's INT4 group format uses the same group semantics, closed-form RTN. | Yes (qweight/qzeros/g_idx packing **not** confirmed from this page) |
| | [bitsandbytes LLM.int8 / Linear8bitLt](https://huggingface.co/docs/bitsandbytes/main/en/reference/nn/linear8bit) | INT8 weights with fp16 outlier decomposition on **activations** (threshold), quantized on `.to(cuda)`. | arah's INT8 is weight-only and per output channel, matching the baseline. The activation-outlier path is out of scope. | Yes |
| | [torchao](https://github.com/pytorch/ao) README | `Int4WeightOnlyConfig(group_size=32, int4_packing_format=…, int4_choose_qparams_algorithm="hqq")` and `Int8WeightOnlyConfig(granularity=PerGroup(128))`. Tensor-subclass quantized weights. | arah stores plain int8/uint8 plus scale tensors in safetensors, so files never need a tensor-subclass unpickler. Using torchao kernels is a later opt-in. | README only. The serialization docs URL returned 404. |
| | [AWQ 2306.00978](https://arxiv.org/abs/2306.00978) | Salient channels found from activations; equivalent per-channel scaling; "does not rely on any backpropagation or reconstruction". | This is a **calibrated** method (it needs activations). It is listed in the method taxonomy, and its slot is left open for 7b. | Abstract only |
| Mixed precision, closed-form | [HAWQ-V2 1911.03852](https://arxiv.org/abs/1911.03852) | Sensitivity (average Hessian trace) and "a Pareto frontier based method for selecting the exact bit precision". | arah's data-free stage uses **exact** weight error, not a Hessian. Hessian or activation sensitivity is a *calibrated* arm with metered forward and backward passes, and 7a does not ship it. | Abstract only |
| | [HIGGS / linearity theorem 2411.17525](https://arxiv.org/abs/2411.17525) | Layer-wise ℓ2 reconstruction error relates linearly to the perplexity increase. Data-free. Non-uniform per-layer bit widths come from dynamic programming (optimal in the medium-bitwidth regime). | This justifies Stage 1's objective, a sum of relative Frobenius² errors. arah then **measures** the frontier instead of trusting the proxy. | Abstract only |
| | [AlphaPruning 2410.10912](https://arxiv.org/abs/2410.10912) | Allocation by the shape of each layer's empirical spectral density (HT-SR α). | `inspect` reports α with an entry-shuffled baseline, labelled descriptive. An α-weighted allocation is an optional *arm*, never a rule. | Abstract only (the mapping function was not on the page) |
| Mixed precision, searched and fitted | [AMQ 2509.12019](https://arxiv.org/abs/2509.12019) | Layer-wise bit search to "reach the Pareto frontier" over >10^100 configurations, using a quantization proxy and a quality predictor. | Predictors are labelled fitted and are not needed here. Stage 1 is a separable exact table, so its frontier is computed and not searched. | Abstract only |
| | [ScaleBITS 2602.17698](https://arxiv.org/abs/2602.17698) | Global bitwidth allocation under a memory budget by "a scalable approximation to the greedy algorithm", with hardware-aligned blocks. | arah uses the exact greedy on the lower convex hull, which is optimal at the hull vertices for a separable objective, and builds and measures each vertex. | Abstract only |
| Exact products | Ozaki et al., error-free matrix multiplication by integer splitting | Splitting into integer slices makes matmul exact. | Used in `_exact.matmul_exact` for fp16 low-rank factors. | **Not verified** (from memory). Tests check it against `fractions.Fraction`. |

Decisions that follow from this table:
- arah ships its own opcode walker and never calls `torch.load`.
- Plain-tensor packed formats are stored in safetensors.
- Fitting is split three ways: closed-form (RTN, dedup, cast), fitted-and-pinned (SVD), and calibrated or fitted methods left as open slots (GPTQ, AWQ).
- The objective is computed exactly and the frontier is measured.

## Global Constraints

Copied from `.superpowers/sdd/2026-11-30-arah-phase2a-history/common-context.md`. All of them are binding.

- **MANDATORY memory-capped Python.** Every python / pytest / ruff / mypy / uv command runs under systemd-run with MemoryMax, using the project venv:
  `cd /home/hazq/Documents/arah && systemd-run --user --scope -q --slice=claude-agents.slice -p MemoryMax=8G .venv/bin/python -m pytest -q`
  Use the same prefix for `-m ruff check .`, `-m ruff format --check .`, `-m mypy src` and `uv sync` / `uv add`. `uv run` is blocked by a hook; do not use it. No PYTHONPATH tricks.
- Runtime dependencies are only torch, numpy, safetensors.
- No silent fallbacks: no `strict=False`, no bare `except`, no default rationale. Every error is a subclass of `arah.errors.ArahError` with an actionable message.
- Floats in manifests are serialized exactly (`float.hex()` strings).
- Constructions evaluate on CPU in torch.float64 using only exact elementwise/indexing ops; transcendental constructions set `transcendental = True`.
- The digest covers ("arah-tensor-v1", dtype name, shape, "le") plus the raw bytes; big-endian hosts raise `UnsupportedPlatformError`.
- Nothing proportional to element count is stored in metadata; regions are slice/index based; hashing streams in 16 MiB chunks.
- ruff check, ruff format --check, mypy --strict src, and the full test suite stay green at every commit.
- NO AI attribution anywhere: no Co-Authored-By trailers, no "Generated with Claude" lines, no AI authors in metadata (owner rule). Commit messages are plain.
- Python >=3.12, torch>=2.9 (2.15 installed). Use modern typing (X | None, collections.abc). Docstrings on public API.
- Controller rulings (binding):
  - `recipe.base.from_json(d, *, resolve_import=None)` is threaded to children.
  - `weight()` takes `claims: Sequence[Claim]`.
  - `install_record(owner, local_name, recipe, claims, kind, *, root=)`.
  - `cast` uses `dataclasses.replace(recipe, spec=TensorSpec(shape, dtype))`.
  - The digest chunk is `max(1, CHUNK_BYTES // element_size)`.
  - cuda-marked tests must pass on the controller's RTX 3090.
  - STRICT DESERIALIZATION everywhere: exact keys and types, canonical forms, and arithmetic never leaks a non-Arah error.
  - Canonical NaN after any cast, on any device.
  - Add is n-ary; trees are bounded by MAX_DEPTH/MAX_NODES.
  - Bit-exact rebuild only for trees with no transcendental and no user_code node.
  - Every WeightRecord has a `basis`, and "fitted" is not a basis for written weights.
  - `audit()` flags unchecked state.
  - The FTZ probe runs on every materialization path; `cast_exact` is the reusable exact cast.
  - No GitHub Actions.
  - arah installs no global torch hooks or process-wide side effects on import.
- **Added for 7a:**
  - A donor pickle is never unpickled by `pickle`/`torch.load`.
  - Scoped instrumentation is allowed: `TorchFunctionMode` contexts, per-instance forward hooks, and the removable optimizer step hook. It is installed only inside an explicit `with` and always removed (`conftest` checks the mode stack).
  - The benchmark and its venv never enter `src/` or the wheel.

## Review Focus: the failure modes most likely to bite users

1. **Executing donor code, or reading moved bytes.**
   - A crafted `.pt`/`.ckpt` with `GLOBAL os system` + `REDUCE`, a legacy tar checkpoint, a compressed zip entry, a header claiming offsets past EOF, or overlapping `data_offsets` must each raise `DonorError` with nothing imported or called.
   - A file whose sha256 differs from the pin must raise before any tensor is handed out.
   - Tests: Tasks 2 and 3. These include a sentinel global whose call would write a file; the tests assert the file never appears.
2. **A certificate that lies.**
   - A broken tie, an alias found by name and not by content, a dropped tensor that something still reads, an EMA or optimizer subtree silently ignored, or a partition sum that does not hold must make `certify()` fail or `unaccounted` non-empty.
   - At runtime a dropped tensor raises on read, and a tie that could not be restored raises. The baseline's swallowed `except AttributeError: pass` re-link must be impossible.
   - Tests: Tasks 9 and 10.
3. **"Exact" error that is a float accumulation.** Every reported norm must equal a `fractions.Fraction` reference bit-for-bit (as a rational) on hypothesis-generated tensors, including subnormals, mixed exponents, ±0 and tensors larger than one chunk. Test: Task 1.
4. **Memory blowups on a 2.3 GB donor.**
   - `open` never calls `read_bytes`.
   - `inspect`, `convert` and `compile` respect `budget_bytes`. The resident ledger counts every live tensor handed out and raises before going over.
   - Runtime peak VRAM is bounded by the dequant block size.
   - Tests: Tasks 3, 6, 7 and 10, which count bytes and do not time anything.
5. **A benchmark that flatters.**
   - **Composite arms.** The baseline's −39% peak compared different step counts, K and selector together.
   - **Warm page cache**, which inflates the cold-load ratio.
   - **Picking the frontier point on the evaluation probes.**
   - **Thresholds finer than the noise floor.**

   Task 17's gate must refuse each of these: every arm runs the same workload, in fresh processes, after `POSIX_FADV_DONTNEED`. Selection probes are disjoint from evaluation probes. A margin smaller than the measured noise is reported as `inconclusive`. Gate logic has CPU unit tests on synthetic numbers (Task 16).
6. **A training-free verdict that is declared, not measured.** An Adam loop, LBFGS, a manual `autograd.grad` descent loop or an in-place `p.data -=` inside `run` must change the verdict. Anything the meter cannot observe is listed in `blind_spots`, not assumed clean. Test: Task 13.

## File Structure

```
src/arah/errors.py               + DonorError (donor.*), UnsafeFormatError, DonorDigestError,
                                   ResidentBudgetError(DonorError, BudgetError), CompressionError
                                   (compress.*), CertificateError, ForwardBudgetError(BudgetError),
                                   RoleError (role.*)
src/arah/_exact.py               NEW exact dyadic arithmetic: Dyadic, exact_sum_sq, exact_abs_sums,
                                   exact_diff_norms, matmul_exact (fp16 factors), round_up/down
src/arah/donor/__init__.py       open, Donor, TensorInfo, DonorExposure, convert, inspect, layouts
src/arah/donor/_safetensors.py   own header parser, shard index, checked-fd mmap slices
src/arah/donor/_pickle.py        restricted opcode interpreter (never imports, never calls)
src/arah/donor/_torchzip.py      zip central directory, data.pkl / constants.pkl, stored-only
                                   entries, TorchScript archives (tensors only, code/ ignored)
src/arah/donor/handle.py         Donor: digest pin, manifest, roots, views, resident ledger,
                                   aliases() (shared storage + content hash)
src/arah/donor/layout.py         LayoutSpec, register_layout, built-ins (fused_qkv, gate_up_glu,
                                   moe_expert_stack, tied), reach()
src/arah/donor/lazy.py           ImportedLazy construction, imported_lazy(), DonorResolver
src/arah/donor/convert.py        convert(src, dest, to="safetensors") streamed + sidecar manifest
src/arah/donor/inspect.py        inspect() -> InspectionRecord (bounded, shuffled baseline)
src/arah/compress/__init__.py    re-exports
src/arah/compress/formats.py     TensorFormat variants; QuantRTN, Dequant, LowRank constructions;
                                   pack/unpack int4; bytes_of(format, spec)
src/arah/compress/error.py       ExactError per tensor/module; method class labels
src/arah/compress/plan.py        CompressionPlan (dedup_exact, assign formats, overlays), apply
src/arah/compress/certificate.py PartitionCertificate, certify()
src/arah/compress/artifact.py    write_compiled / read_compiled (safetensors + canonical manifest,
                                   embedded written module), store commit
src/arah/compress/runtime.py     Int8ChannelLinear, Int4GroupLinear, LowRankLinear, build_runtime
src/arah/compress/pareto.py      CandidateTable, hull allocation, arms, FormatSelection,
                                   OutcomeCapture (capture fraction), DoF ledger
src/arah/meter.py                with_budget(forward=N), ForwardMeter, DatasetRef roles,
                                   ExposureLedger (per-decision query counts)
src/arah/reach.py                trace_reach(model, inputs) -> ReachReport
src/arah/training_free.py        certify_training_free(run, model=…) -> TrainingFreeVerdict
src/arah/__init__.py             exports
tests/test_exact.py, tests/donor/…, tests/compress/…, tests/test_meter.py, tests/test_reach.py,
tests/test_training_free.py, tests/benchmarks/test_gate_logic.py
benchmarks/inh7a/find_donor.py   discovery by metadata and magic bytes only
benchmarks/inh7a/workload.py      workload-adapter protocol (concrete adapters live outside the repo)
benchmarks/inh7a/probe.py        per-arm subprocess measurer (disk, weight VRAM, peak VRAM, load)
benchmarks/inh7a/run.py          builds the arms, runs them, writes results JSON
benchmarks/inh7a/gate.py         strictly-better gate (pure functions, unit tested)
benchmarks/inh7a/README.md       manual procedure
pyproject.toml                   sdist exclude += "benchmarks"; pytest markers += "benchmark"
.gitignore                       + .venv-bench/, benchmarks/out/
```

## Interfaces left open for 7b

- **Selection (INH.3).** `pareto.OutcomeCapture` is the general record (every candidate's signal and outcome, random and oracle arms, capture fraction, cluster bootstrap). 7b's `SelectionRecord` wraps it and adds the magnitude and calibration-swap controls. `Candidate.unit` uses layout logical names (`name#q`, `name#expert7`).
- **Transplant (INH.4).** `imported_lazy(donor, logical_name, region)` plus `Donor.layout.reach()` and tie groups are what `plan_transplant` needs. `DonorResolver` already resolves several donors.
- **Growth (INH.5).** Growth is expressed with new constructions through `arah.recipe.register`. The runtime builder accepts any module whose parameters are fully assigned.
- **Merge (INH.7).** A merge is a recipe with several `ImportedLazy` parents, each with its own donor digest. The certificate's `sources` field is already a list.
- **Fitted and calibrated compression (GPTQ, AWQ, SpinQuant).** `TensorFormat.method_class ∈ {closed_form, calibrated, fitted}`. Fitted results enter as `Imported` blobs pinned by hash. `meter.DatasetRef(role="calibration")` is already enforced.
- **EVAL.** `ExposureLedger` entries, `DoFLedger`, `config_digest` and cluster labels are emitted in the EVAL 17–22 shapes, but no gate is enforced in 7a beyond the benchmark gate.
- **Licensing** is out of scope. Donor provenance (digests, path, size, loader) is recorded.

---

### Task 1: Exact dyadic arithmetic and new errors

**Files:** Create `src/arah/_exact.py`, `tests/test_exact.py`. Modify `src/arah/errors.py`.

**Interfaces:**
- `Dyadic(num: int, exp2: int)`, frozen and normalized (num odd, or 0 with exp2 0). Methods:
  - `to_json() -> {"num": hex str, "exp2": int}` and a strict `from_json`;
  - `round_nearest() -> float`, `round_up() -> float`, `round_down() -> float` (overflow becomes `inf` only for `round_up`, and is recorded);
  - `__add__`, `__mul__`, `__lt__`, and `ratio(other) -> (float_nearest, float_up)`.
- `exact_sum(t: torch.Tensor) -> Dyadic` for a float64 CPU input. Implementation:
  - `frexp` gives a 53-bit integer mantissa and an exponent;
  - the mantissa is split into three 18-bit limbs;
  - limbs are summed in int64 with `scatter_add` into distinct-exponent buckets, chunked at ≤2^26 elements so nothing can overflow;
  - buckets are combined in Python ints.
- `exact_sum_sq(t)`: squares via limb products (each ≤2^36, summed per bucket), so no 106-bit intermediate is ever rounded.
- `exact_abs_sums(t2d, dim) -> list[Dyadic]`: per row or column, for ‖·‖∞ and ‖·‖₁.
- `exact_diff(a, b) -> tuple[Tensor, Tensor]`: a pair of float64 tensors `hi + lo == a − b` exactly (TwoSum; a and b are any supported float dtype, upcast exactly).
- `exact_diff_norms(ref, approx) -> ExactNorms(fro_sq, max_abs, l1, linf, spectral_upper)`:
  - `l1` = max column abs sum and `linf` = max row abs sum;
  - `spectral_upper` = `isqrt`-based √(l1·linf), rounded up.
- `matmul_exact(u_f16, v_f16) -> tuple[Tensor, Tensor]`: hi/lo float64 with hi+lo == U·V exactly. fp16 values are scaled by 2^24 to integers below 2^40, split into 20-bit limbs, multiplied with 4 int64 matmuls (r ≤ 2^22 enforced), and recombined.
- Errors: `DonorError` (code `donor.*`), `UnsafeFormatError(DonorError)`, `DonorDigestError(DonorError)`, `ResidentBudgetError(DonorError, BudgetError)`, `CompressionError` (code `compress.*`), `CertificateError(CompressionError)`, `ForwardBudgetError(BudgetError)`, `RoleError` (code `role.*`).

- [ ] Step 1 (tests):
  - `test_exact_sum_matches_fraction`: hypothesis float64 arrays (subnormals, ±0, mixed exponents spanning 2^-1074..2^1023, lengths 0..5000). `Fraction(exact_sum(t))` equals `sum(map(Fraction, t.tolist()))`.
  - `test_exact_sum_sq_matches_fraction`, and `test_abs_sums_rows_cols`.
  - `test_chunking_invariant`: monkeypatch the chunk to 7 elements; same Dyadic.
  - `test_exact_diff_is_exact`: `Fraction(hi)+Fraction(lo) == Fraction(a)-Fraction(b)` for fp32/bf16/fp16 `a` against float64 `b`.
  - `test_matmul_exact_vs_fraction`: random fp16 U (5×3), V (3×4), including values near 65504 and subnormal fp16.
  - `test_spectral_upper_bounds_true_norm`: `spectral_upper >= torch.linalg.matrix_norm(Δ, 2)` for 200 random cases.
  - `test_round_up_never_below`: `Fraction(d.round_up()) >= Fraction(d)`.
  - `test_dyadic_json_strict`: extra keys, bool for int and non-canonical hex all raise `CanonicalFormError`.
  - `test_error_hierarchy`: `issubclass(ResidentBudgetError, BudgetError)`.
- [ ] Step 2: Implement. Run `systemd-run --user --scope -q --slice=claude-agents.slice -p MemoryMax=8G .venv/bin/python -m pytest -q tests/test_exact.py`, then ruff check, ruff format --check and mypy src.
- [ ] Step 3: Commit `exact: dyadic error norms and exact fp16 matmul; donor, compress and role errors`.

### Task 2: Donor format readers (safetensors, restricted pickle, torch zip, TorchScript)

**Files:** Create `src/arah/donor/_safetensors.py`, `_pickle.py`, `_torchzip.py`, `tests/donor/test_formats.py`, `tests/donor/fixtures.py` (builders for malicious files, written to `tmp_path` at test time).

**Interfaces:**
- `TensorInfo(name: str, dtype: torch.dtype, shape: tuple[int, ...], file: int, offset: int, nbytes: int, stride: tuple[int, ...], storage_key: str)`, frozen.
- `read_safetensors_header(fd) -> dict[str, TensorInfo]`:
  - it reads the u64 length, refuses a length above `ST_MAX_HEADER_BYTES` or past EOF, and requires strict JSON with exact keys per entry;
  - offsets must be contiguous with no overlap and stay within the file, and `nbytes == numel*itemsize`;
  - dtypes come from `_io.ST_DTYPE`;
  - `read_index(path)` handles `*.safetensors.index.json` (`weight_map`).
- `walk_pickle(data: bytes, *, persistent_load) -> object`:
  - allowed opcodes: PROTO, FRAME, MARK, STOP, the container ops, the memo ops, numbers, strings, `GLOBAL`/`STACK_GLOBAL`, `REDUCE`/`NEWOBJ`/`BUILD` and `BINPERSID`;
  - `GLOBAL` resolves only through `_ALLOWED = {torch._utils._rebuild_tensor_v2, torch._utils._rebuild_parameter, torch._utils._rebuild_parameter_with_state, collections.OrderedDict, torch.<X>Storage dtype tags, torch.dtype names, builtins.set/frozenset}`. These are mapped to arah's own pure-Python *descriptor builders*, never to the real functions;
  - any other global becomes `Opaque(module, name)`; `REDUCE`/`BUILD` on an Opaque gives `OpaqueObject(name, args, state)`, inert;
  - unknown opcodes raise `UnsafeFormatError`;
  - recursion, memo size and element count are bounded.
- `read_torch_zip(fd) -> TorchArchive(roots: object tree, tensors: dict[path, TensorInfo], opaque: tuple[str, ...], kind: "pickle_zip" | "torchscript")`:
  - the zip central directory is parsed with `zipfile` on the fd, and every `data/<key>` entry must be `ZIP_STORED` (otherwise `UnsafeFormatError("compressed entry …")`);
  - the storage byte offset is the local header offset plus the header length;
  - a non-zip file (legacy tar or raw pickle) raises `UnsafeFormatError(code="donor.unsafe_format", hint="convert it in a sandbox with a trusted torch>=2.6 …")`;
  - TorchScript: `constants.pkl` and `data.pkl` are walked the same way, `code/` is never read, and tensor paths come from attribute paths of `OpaqueObject` states.

- [ ] Step 1 (tests):
  - `test_safetensors_header_matches_safe_open` (byte offsets equal `safe_open` slices).
  - `test_header_rejects_overlap_eof_oversize`.
  - `test_pickle_global_never_called`: a pickle with `GLOBAL posix system` + `REDUCE("touch SENTINEL")` parses to `OpaqueObject`, and the sentinel file does not exist.
  - `test_unknown_opcode_raises`.
  - `test_torch_save_state_dict_roundtrip`: `torch.save` of a dict of 12 tensors (shared storage, non-contiguous strides, bf16, int8). The descriptors give tensors equal to `torch.load(weights_only=True)` in the test only.
  - `test_lightning_style_ckpt_with_custom_class`: a dataclass in hyper_parameters becomes Opaque, and the state_dict tensors are readable.
  - `test_compressed_entry_refused`, and `test_legacy_tar_refused`.
  - `test_torchscript_archive_tensors`: a scripted 2-layer module; its parameters are found by attribute path and are equal.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `donor: safetensors header parser, restricted pickle walker, torch zip and TorchScript readers`.

### Task 3: Donor handles (`arah.donor.open`)

**Files:** Create `src/arah/donor/handle.py`, `src/arah/donor/__init__.py`, `tests/donor/test_handle.py`.

**Interfaces:**
- `open(path: str | PathLike | Sequence[...], *, digest: str | None, budget_bytes: int, root: str | None = None, exposure: DonorExposure = DonorExposure(), loader: Literal["auto", "safetensors", "torch_zip", "torchscript"] = "auto") -> Donor`:
  - `digest` is the sha256 of the file bytes, combined over shards in sorted order. It is streamed with `_io.file_sha256` through a held fd. `digest=None` is allowed but recorded as `pinned=False`, and `Donor.pin()` returns the value to paste;
  - a mismatch raises `DonorDigestError` before anything is returned;
  - the file is kept open by fd, and a later inode or size change makes reads raise.
- `DonorExposure(exposed: Literal["unknown", "claimed-none", "claimed-overlap"] = "unknown", training_cutoff: str | None = None, claimed_sources: tuple[str, ...] = (), evidence: str | None = None)`. `claimed-none` requires `evidence`.
- `Donor` has:
  - attributes `digest`, `pinned`, `format`, `loader`, `files`, `exposure`;
  - `names(pattern=None)`, `info(name) -> TensorInfo`, `roots() -> dict[str, RootSummary]` (top-level subtrees with tensor and param counts: e.g. `state_dict`, `ema`, `optimizer_states`);
  - `view(name, region=None) -> torch.Tensor`, a read-only mmap-backed CPU tensor (`MAP_PRIVATE`), charged to the resident ledger and released by `weakref.finalize`;
  - `materialize(name, region=None) -> Tensor`, an owned copy, also charged;
  - `resident_bytes()`, `iter_tensors(names, *, max_bytes)`, which yields one tensor at a time and drops it;
  - `aliases() -> AliasReport(groups: tuple[AliasGroup, ...])`. `AliasGroup(canonical, members, kind: "shared_storage" | "equal_content", params_saved)`. Shared storage is found by storage key, offset, stride and shape. Equal content is found by `tensor_id.digest` (streamed) and confirmed by a streaming byte comparison;
  - `manifest() -> dict` (canonical JSON, bounded: no per-element data) and `close()`.
- Going over `budget_bytes` raises `ResidentBudgetError` with the live total and the request.

- [ ] Step 1 (tests):
  - `test_open_reads_no_data_bytes`: wrap the fd reads, assert bytes read ≤ header + hash pass, and that `read_bytes` is never called (monkeypatch `Path.read_bytes` to raise).
  - `test_digest_mismatch_raises_before_views`.
  - `test_resident_budget_refuses_and_releases`: view A, then view B over budget raises; after `del A` + gc, B succeeds.
  - `test_shards_one_namespace`.
  - `test_aliases_shared_storage_and_content`: tied Linear plus an independent equal copy. Both groups are found, `params_saved` is exact, and a name-pattern-free check uses deliberately unrelated names.
  - `test_roots_lists_ema_and_optimizer`.
  - `test_exposure_claimed_none_requires_evidence`.
  - `test_file_replaced_after_open_raises`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `donor: digest-pinned lazy handles with resident budget and content-hash aliases`.

### Task 4: Layout adapters and `reach()`

**Files:** Create `src/arah/donor/layout.py`, `tests/donor/test_layout.py`.

**Interfaces:**
- `LayoutSpec` protocol: `logical_names(physical) -> tuple[str, ...]`, `region_of(logical) -> tuple[str, Region]`, `reach(physical, region) -> tuple[str, ...]`.
- `register_layout(name, spec)`. Built-ins:
  - `fused_qkv(pattern, heads, head_dim, order="qkv" | "interleaved")` gives `#q`, `#k`, `#v` and `#q.h3`;
  - `gate_up_glu(pattern, order)` gives `#gate`, `#up`;
  - `moe_expert_stack(pattern, n_experts, dim=0)` gives `#expert7`;
  - `tied(groups from Donor.aliases())`;
  - `block_scaled(group)`: the reach of an element is its whole scale group.
- `Donor.with_layout(*specs) -> Donor`: logical names appear in `names()`, and `view("x#k")` is a `Region` slice of the physical tensor.
- `reach(donor, logical, region=None) -> ReachSet(physical, logical_touched, tied_with, scale_groups)`.

- [ ] Step 1 (tests):
  - `test_fused_qkv_views_equal_manual_split` (both orders).
  - `test_reach_of_q_head_lists_shared_tensor_and_tie`.
  - `test_moe_expert_view`.
  - `test_block_scaled_reach_covers_group`.
  - `test_unknown_logical_name_raises_with_suggestions`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `donor: layout adapters, logical names and reach`.

### Task 5: `imported_lazy` and `DonorResolver`

**Files:** Create `src/arah/donor/lazy.py`, `tests/donor/test_lazy.py`.

**Interfaces:**
- `@register class ImportedLazy(Construction)`, kind `imported_lazy`:
  - params are `{"donor": sha256, "name": logical, "region": region JSON | null, "digest": tensor digest of the slice, "spec": …}`;
  - evaluation reads through the donor handle (charged to the ledger) and checks the digest on first read;
  - `origin_of` treats it as imported. Extend `_is_imported` to `isinstance(node, Imported | ImportedLazy)`; this is a one-line change in `module.py`.
- `imported_lazy(donor, name, region=None) -> ImportedLazy`.
- `DonorResolver(ImportCache)`: built with `{digest: Donor}` and passed as `resolve_import`. `ImportedLazy._from_params` requires `isinstance(r.resolve_import, DonorResolver)`; any other resolver raises with a hint. The `from_json` signature is unchanged.
- `Recipe.blame` for an imported_lazy base reports `donor:<digest>/<name>[region]`. Recipe summary text is extended, and no format change is needed.

- [ ] Step 1 (tests):
  - `test_roundtrip_json_with_resolver`.
  - `test_wrong_donor_bytes_raise_digest`.
  - `test_origin_imported_and_audit_counts`.
  - `test_add_overlay_on_lazy_base_materializes_exactly` (`add` and `mul` overlays).
  - `test_resolver_required`.
  - `test_budget_charged_during_materialize`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `recipe: imported_lazy construction resolved through pinned donors`.

### Task 6: `convert(src, to="safetensors")`, streamed

**Files:** Create `src/arah/donor/convert.py`, `tests/donor/test_convert.py`.

**Interfaces:**
- `convert(src: Donor, dest: Path, *, to: Literal["safetensors"] = "safetensors", root: str | None = None) -> Path`:
  - the entries are getters over `src.view` (one tensor resident at a time), written by `_io.write_safetensors`, so the output is byte-identical to `save_file`;
  - shared-storage aliases are written once, and the alias map goes in the sidecar;
  - the sidecar `dest.with_suffix(".arah-convert.json")` is canonical `{"format": "arah-convert-v1", "source_digest", "source_format", "loader", "root", "aliases", "excluded_roots", "dest_sha256", "environment"}`;
  - re-opening `dest` with `digest=dest_sha256` works.

- [ ] Step 1 (tests):
  - `test_convert_equal_tensors_and_sidecar`.
  - `test_convert_peak_resident_bounded` (ledger high-water ≤ largest tensor + 16 MiB).
  - `test_convert_refuses_existing_dest`.
  - `test_excluded_roots_listed`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `donor: streamed conversion to safetensors with source digest`.

### Task 7: `inspect(donor)` for an LLM reader

**Files:** Create `src/arah/donor/inspect.py`, `tests/donor/test_inspect.py`.

**Interfaces:**
- `inspect(donor, *, units=None, spectrum: Literal["none", "topk", "full"] = "topk", k=16, seed: int, max_rows=200) -> InspectionRecord`.
- Each unit gets a `UnitSummary` with: kind, shape, dtype, n_params, exact sparsity, fro norm, rms, max_abs, row/column norm quantiles (p0/p50/p90/p99/p100), top-k singular values, stable rank, effective rank, PL α (MLE on eigenvalues of WᵀW above xmin, Clauset-style), outlier channels (≤16 indices, norm > 6× median), and `shuffled` (the same statistics on a seeded entry permutation).
- `method` records the SVD kind (exact or randomized with oversampling and seed) and the dtype.
- Every field carries the label `descriptive`; `approximate` is set when the SVD is randomized.
- `forward_passes_used = 0`.
- `to_json()` is canonical and has a digest. `to_markdown(max_rows, max_chars=20000)` is deterministic and bounded and ends with "N more units omitted".
- Memory: one unit at a time within `budget_bytes`.

- [ ] Step 1 (tests):
  - `test_bounded_markdown` (a 1,000-unit synthetic donor gives ≤ max_rows rows and ≤ max_chars).
  - `test_shuffled_baseline_differs_for_lowrank` (a rank-2 matrix has stable rank near 2 and its shuffle is much higher).
  - `test_deterministic_given_seed`.
  - `test_record_digest_stable`.
  - `test_budget_respected`.
  - `test_labels_descriptive_no_claim_fields`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `donor: bounded inspection records with shuffled baselines`.

### Task 8: Compression formats as constructions with exact error

**Files:** Create `src/arah/compress/formats.py`, `src/arah/compress/error.py`, `tests/compress/test_formats.py`.

**Interfaces:**
- `TensorFormat` is a frozen union:
  - `Keep()`;
  - `Cast(dtype: fp16 | bf16)`;
  - `Int8Channel(axis=0, scale_dtype=fp16)`;
  - `Int4Group(group: 32 | 64 | 128, sym: bool, scale_dtype=fp16)`;
  - `LowRank(rank, factor_dtype=fp16)`;
  - `Drop(reason: Literal["unreached"])`;
  - `AliasOf(name)`.
- Each variant has `method_class`: `closed_form` for all except LowRank, which is `fitted` (pinned).
- Constructions:
  - `QuantRTN(src: Construction, scheme)`, portable: scale = amax/qmax with amax an exact reduction, IEEE division, then `cast_exact` to fp16; q = round-half-even(W/s) clamped. It evaluates to the dequantized float64 value q·s, which is exact. It is bit-reproducible and its kind is not transcendental;
  - `Dequant(q: Imported, scale: Imported, scheme)` rebuilds from stored packed blobs;
  - `LowRank(u: Imported, v: Imported)` evaluates `hi + lo` from `_exact.matmul_exact`, then rounds to nearest once into float64. The exact error uses hi/lo directly.
- `pack(fmt, w) -> PackedTensors` (dict name → tensor; int4 packs two per uint8, low nibble first) and `unpack`.
- `bytes_of(fmt, spec) -> int`, exact, including the scales.
- `exact_error(donor_tensor, fmt, packed) -> ExactError(norms: ExactNorms, rel_fro: Dyadic ratio pair, numel)`.

- [ ] Step 1 (tests):
  - `test_rtn_int8_matches_baseline_formula`: equals `scale=|W|.amax(-1)/127; q=round(W/scale).clamp(-127,127)` with the fp16 scale.
  - `test_rtn_rebuild_bit_identical_twice_and_from_json`.
  - `test_int4_pack_roundtrip_and_bytes`.
  - `test_dequant_equals_quant_rtn`.
  - `test_lowrank_exact_error_vs_fraction` (small).
  - `test_error_zero_for_keep_and_alias`.
  - `test_cast_error_exact` (fp32 to bf16 against a Fraction reference).
  - `test_bytes_of_exact`.
  - `test_lowrank_marked_fitted_and_pinned`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `compress: closed-form and pinned formats as recipe constructions with exact error`.

### Task 9: Compression plan, partition certificate and compiled artifact

**Files:** Create `src/arah/compress/plan.py`, `certificate.py`, `artifact.py`, `tests/compress/test_plan_certificate.py`.

**Interfaces:**
- `CompressionPlan(donor, root: str, *, exclude: Mapping[str, str])`. Each `exclude` entry maps a root to its reason, which is required.
  - `.dedup_exact(donor.aliases())`.
  - `.assign(name_or_predicate, fmt, why: str)`. `why` is required, and predicates are recorded as their text, not code.
  - `.overlay(name, Overlay)`, for example keeping outlier rows exact as a `set` from `imported_lazy`.
  - `.embed(module: arah.Module, prefix: str)`.
  - `.baseline_replica()` is the classmethod rule: content-hash dedup, then Int8Channel for `ndim == 2 and numel >= 16384`, then Cast(fp16) for the rest.
- `certify(plan) -> PartitionCertificate`:
  - `classes: dict[class, (tensors, params)]` and `per_tensor: name → (format, ExactError, recipe digest)`;
  - `per_module` gives the mean, median, p95 and max relative error;
  - `excluded_roots` and `sources` (donor digests);
  - `partition_exact` is the integer identity donor params == Σ classes;
  - `unaccounted` must be empty, or `certify` raises `CertificateError` listing the first 32 names and the total.
- `write_compiled(plan, cert, dest_dir) -> CompiledArtifact`:
  - `weights.safetensors` is streamed (packed tensors and embedded module values);
  - `manifest.json` uses format `arah-compiled-v1` and holds the certificate, recipes, the compile record, `config_digest` and environment;
  - every packed blob is also `Store.put_tensor`'d when a store is given, and `commit_compiled(store, artifact, why, author)` records it in a Phase 2a transaction under `extensions["inh.compile"] = manifest oid`.
- `read_compiled(dir, *, verify: Literal["full", "header"]) -> CompiledArtifact` rebuilds embedded-module recipes and verifies them against the stored values.

- [ ] Step 1 (tests):
  - `test_partition_identity_on_synthetic_donor` (aliases, int8, fp16, excluded EMA).
  - `test_unaccounted_nonempty_raises`.
  - `test_alias_found_with_unrelated_names`.
  - `test_replica_rule_counts`.
  - `test_manifest_strict_json_roundtrip`.
  - `test_embedded_module_rebuilt_and_verified`.
  - `test_artifact_tamper_detected` (one byte flipped gives `CheckpointError`/`StoreCorruptError`).
  - `test_commit_records_extension` (needs Phase 2a).
  - `test_overlay_outlier_rows_error_drops`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `compress: plans, partition certificates and compiled artifacts`.

### Task 10: Runtime model from a compiled artifact

**Files:** Create `src/arah/compress/runtime.py`, `tests/compress/test_runtime.py` (CPU, plus a `@pytest.mark.cuda` variant).

**Interfaces:**
- `Int8ChannelLinear`, `Int4GroupLinear` and `LowRankLinear` (`nn.Module`). Buffers hold packed tensors. `forward` dequantizes in row blocks of `block_bytes` (default 64 MiB) into the activation dtype and accumulates the output, so the transient is bounded and no full dequantized weight is kept. `kernel: Literal["dequant"] = "dequant"`; other kernels are a later explicit opt-in.
- `build_runtime(factory: Callable[[], nn.Module], artifact, *, device, dtype) -> nn.Module`:
  - the factory runs under `torch.device("meta")`, then the listed submodules are swapped by qualified name;
  - `load_state_dict(assign=True, strict=True)`;
  - tie groups are restored as the same Parameter object and verified by identity, otherwise `CompressionError("compress.tie", …)`;
  - `Drop` tensors stay meta, wrapped so that any read raises `CompressionError("compress.dropped_read", name)`;
  - every parameter and persistent buffer must be accounted for.
- `load_compiled(dir, factory, device, *, verify)` combines `read_compiled` and `build_runtime`.

- [ ] Step 1 (tests):
  - `test_runtime_output_matches_dequant_reference` (a small MLP with a tied head).
  - `test_tie_identity_restored_or_raises` (sabotage the tie, assert it raises).
  - `test_dropped_tensor_read_raises`.
  - `test_missing_param_raises`.
  - `test_block_bound_peak_cpu` (count the largest allocation via a TorchDispatchMode in the test).
  - `test_cuda_weight_bytes_equal_packed` (cuda: `memory_allocated` delta == packed bytes ± allocator rounding).
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `compress: runtime modules, meta build and verified ties`.

### Task 11: Budgets, dataset roles and exposure ledger

**Files:** Create `src/arah/meter.py`, `tests/test_meter.py`.

**Interfaces:**
- `with_budget(model, *, forward: int) -> ContextManager[ForwardMeter]`. A per-instance forward pre-hook on the root counts *observed* root forwards and raises `ForwardBudgetError` before the (N+1)-th one. It is removed on exit. `ForwardMeter.count` and `.events`.
- `DatasetRef(name, role: Literal["calibration", "selection", "evaluation", "holdout"], items_digest, n, groups_digest | None)`.
- `check_roles(*refs, item_ids: Mapping[str, frozenset[str]])` refuses holdout used as calibration or selection, refuses any overlap between selection and evaluation, and refuses evaluation overlapping calibration.
- `ExposureLedger`: `.query(ref, decision: str, n_items)` increments a count. `.label(ref, donor_exposure) -> "held-out" | "fresh-to-author"`; it gives `held-out` only if `exposed == "claimed-none"` with evidence and the item dates are after the cutoff, otherwise `fresh-to-author`. `.to_json()`.
- `DoFLedger`: `.author_choice(name, value, why)`, `.fitted(name)`, and `.verdict(n_eff) -> "determined" | "underdetermined"`.

- [ ] Step 1 (tests):
  - `test_forward_budget_raises_before_call`.
  - `test_hooks_removed_on_exit_and_on_error`.
  - `test_role_overlaps_refused`.
  - `test_unknown_exposure_never_held_out`.
  - `test_ledger_counts_per_decision`.
  - `test_dof_underdetermined`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `meter: forward budgets, dataset roles, exposure and DoF ledgers`.

### Task 12: Reach tracing

**Files:** Create `src/arah/reach.py`, `tests/test_reach.py`.

**Interfaces:**
- `trace_reach(model, run: Callable[[], Tensor | tuple], *, ablate: bool = True, max_ablations: int) -> ReachReport`. A scoped `TorchFunctionMode` records which parameters and buffers (by object identity) are passed to any torch function, which gives *read* versus *never read*. With `ablate`, each read tensor group is zeroed in turn under `no_grad` and restored bit-exactly with `_atomic`-style snapshots. If the output is bit-identical, the group is `diagnostic-only`; otherwise it is `reached`.
- `ReachReport(reached, diagnostic_only, never_read, inputs_digest, label="measured on these inputs")`.
- `authored_to_inherited(reached, records)` gives the CAP.3 ratio.

- [ ] Step 1 (tests):
  - `test_three_classes` (a module with a used branch, a logging-only buffer, and an unused param).
  - `test_mode_stack_clean_after`.
  - `test_weights_bit_identical_after_ablation`.
  - `test_ratio`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `reach: reached, diagnostic-only and never-read weights`.

### Task 13: `certify_training_free`

**Files:** Create `src/arah/training_free.py`, `tests/test_training_free.py`.

**Interfaces:**
- `certify_training_free(run: Callable[[], object], *, model: nn.Module) -> TrainingFreeVerdict(verdict, optimizer_steps, backward_calls, grad_calls, weights_changed: tuple[str, ...], blind_spots: tuple[str, ...], evidence_digest)`. Inside the call only:
  - `torch.optim.optimizer.register_optimizer_step_pre_hook` (removable handle) counts optimizer steps;
  - a `TorchFunctionMode` counts `Tensor.backward`, `torch.autograd.backward` and `torch.autograd.grad`;
  - `drift_report(model, full=True)` and per-tensor digests are taken before and after.
- Verdicts:
  - `trained` if any stored weight changed through optimizer steps or a gradient;
  - `fitted-at-inference` if gradient or optimizer events happened but stored weights are unchanged;
  - `modified-without-gradient` for in-place edits;
  - `no-training-observed` otherwise.
- `blind_spots` always lists the paths the meter cannot see (C++ extensions; `torch.func` transforms if a test shows they are not observed). There is no settable field.

- [ ] Step 1 (tests):
  - `test_adam_loop_trained`, `test_lbfgs_fitted_at_inference` (fitting a non-parameter tensor), `test_manual_autograd_grad_loop_detected` and `test_inplace_edit_modified`.
  - `test_clean_forward_no_training`.
  - `test_torch_func_grad_detected_or_listed`: asserts either a nonzero count or `"torch.func"` in `blind_spots`, never both absent.
  - `test_hooks_removed`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `training_free: measured training-free certification`.

### Task 14: Pareto format search with outcome capture

**Files:** Create `src/arah/compress/pareto.py`, `tests/compress/test_pareto.py`.

**Interfaces:**
- `candidate_table(plan, formats: Sequence[TensorFormat], *, budget_bytes) -> CandidateTable`. For each (tensor, format) it stores exact bytes and the exact relative Frobenius² (Dyadic). Rows are canonical JSON, and their digest is recorded. `Drop` is a candidate only for tensors that a given `ReachReport` lists as `never_read`.
- `frontier(table, *, weights: Mapping[str, float] | None = None, points: int) -> tuple[Allocation, ...]`:
  - dominated formats are pruned per tensor;
  - per-tensor lower convex hulls are merged by global marginal slope (exact rational comparisons);
  - it returns `points` hull vertices spread by bytes;
  - `weights=None` is closed-form and data-free; non-None weights are labelled `calibrated` and need a `DatasetRef(role="calibration")`.
  - The baseline replica is always added as an explicit point.
- `random_allocation(table, like: Allocation, seed)`: the same bytes per layer (±1 tensor), with formats drawn at random among the feasible ones.
- `measure(alloc, *, build, probe_sel: DatasetRef, probe_eval: DatasetRef, metric, meter) -> ArmOutcome(bytes, fidelity_sel, fidelity_eval per cluster, forwards)`.
- `select(arms, rule: Literal["min_bytes_no_worse_than_replica"], noise_units: float) -> FormatSelection`. The rule is applied only to selection probes. Records:
  - every arm's selection *and* evaluation outcome;
  - `oracle` (best on evaluation) and `random` (the random arm);
  - `capture_fraction = (picked − random) / (oracle − random)` on evaluation, with a cluster-bootstrap CI over probe groups;
  - the DoF ledger, the exposure ledger, `config_digest` of the picked allocation, and the rule source hash.
- If no frontier point dominates the replica beyond noise, the pick is the replica and the record says so.
- Fidelity is measured against the donor (labelled `fidelity-to-donor`), never as accuracy.

- [ ] Step 1 (tests):
  - `test_hull_greedy_optimal_vs_bruteforce` (≤6 tensors × 4 formats; every vertex equals the brute-force optimum at its byte budget).
  - `test_replica_always_present`.
  - `test_drop_requires_never_read`.
  - `test_random_arm_matches_bytes_per_layer`.
  - `test_selection_uses_only_selection_probes` (mutating the evaluation outcomes never changes the pick).
  - `test_capture_fraction_formula_and_cluster_ci`.
  - `test_fallback_to_replica_when_inconclusive`.
  - `test_calibrated_weights_require_calibration_role`.
  - `test_config_digest_bound`.
- [ ] Step 2: Implement. Run tests, ruff, mypy. Commit `compress: measured Pareto format search with oracle and random arms`.

### Task 15: Public API, docs, roadmap status

**Files:** Modify `src/arah/__init__.py`, `README.md`, `docs/roadmap.md` (INH status 🔨 and lines for items 1, 2, 6, 8, 9), `pyproject.toml` (sdist exclude `benchmarks`; marker `benchmark`), `.gitignore`. Create `tests/test_inh7a_e2e.py`.

**Interfaces:** Exports: `arah.donor` (module), `arah.compress` (module), `arah.with_budget`, `arah.trace_reach`, `arah.certify_training_free`. No import-time side effects.

- [ ] Step 1 (tests): `test_e2e_synthetic_donor`. Run the whole flow on a 3-layer synthetic transformer saved by `torch.save` as a Lightning-style dict:
  - open and pin;
  - inspect;
  - convert;
  - candidate table;
  - frontier;
  - measure arms;
  - select;
  - certify;
  - write;
  - load runtime;
  - `certify_training_free(load + forward)` is `no-training-observed`;
  - `trace_reach`;
  - commit.

  Assert `unaccounted == ()`, `partition_exact`, a non-null capture fraction, and the exposure label `fresh-to-author`.
- [ ] Step 2: Write the docs. Run the full suite, ruff, format and mypy. Commit `inh7a: public API, docs and roadmap status`.

### Task 16: Benchmark harness and gate logic (CPU-testable)

**Files:** Create `benchmarks/inh7a/find_donor.py`, `probe.py`, `gate.py`, `README.md`, `tests/benchmarks/test_gate_logic.py`. Add `benchmarks/inh7a/*.local.json` and `benchmarks/out/` to `.gitignore`.

**Interfaces:**
- `find_donor.py`:
  - Scans the roots given by `--root` (repeatable; default: `~/.cache/huggingface/hub`, `~/.cache/torch/hub/checkpoints`). It looks for `.ckpt/.pt/.pth/.bin/.safetensors` using only `os.scandir` and `lstat`.
  - Sniffs the format from the first 8 bytes: zip `PK\x03\x04`, safetensors length followed by `{`, otherwise `unknown`.
  - `--hash` streams the sha256 of the chosen file only.
  - Prints at most 20 lines of `path\tsize\tformat`.
  - `--pick-size N --pick-name NAME` selects exactly one file or exits with a message.
  - It never reads a pickle beyond 8 bytes and never prints tensor data.
- `probe.py`: run as `python -I probe.py --arm <json>` in a fresh process.
  - First it drops the arm's files from the page cache with `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)`, recording `/proc/meminfo` Cached before and after.
  - Then it measures:
    - `load_s` (`perf_counter` plus `torch.cuda.synchronize`);
    - `weight_vram_mb` (`memory_allocated` after load);
    - `peak_vram_mb` (`reset_peak_memory_stats` after warmup, then the workload);
    - `disk_mb` (sum of `st_size`, MB = 1e6).
  - It emits JSON.
- `gate.py`: `evaluate(results, baseline: BaselineRecord, noise) -> GateReport`. Each check is `pass | fail | inconclusive`.
  - `BaselineRecord` holds the comparator's recorded reductions, load speedup, partition counts and tensor counts.
  - It is loaded from `benchmarks/inh7a/baseline.local.json`, which is git-ignored and supplied by whoever runs the benchmark. Nothing about a specific downstream model is committed.
  - Checks:
    - (a) Reductions measured against the donor fp32 arm in the same run are ≥ the recorded values.
    - (b) Where the comparator is re-measured, arah's absolute values are ≤ the comparator's.
    - (c) Fidelity is no worse than the replica arm, within the noise band.
    - (d) The additions are present: a certificate with an empty `unaccounted`, exact errors, a selection record with oracle and random arms, a reach report, a training-free verdict, exposure labels, and a Pareto-chosen config (or the replica fallback recorded).
    - (e) Margins are in noise units (median of 5, MAD). A margin under 2 MAD is `inconclusive`.
    - (f) All arms share the workload digest; otherwise the comparison is refused as composite.
  - The overall result is `strictly-better` only if every check passes.

- [ ] Step 1 (tests):
  - `test_gate_pass_synthetic`
  - `test_gate_regression_fails`: one reduction 0.7 points below the recorded value.
  - `test_gate_margin_below_noise_inconclusive`
  - `test_gate_composite_arms_refused`: the workload digests differ.
  - `test_gate_missing_addition_fails`
  - `test_find_donor_never_reads_past_magic`: a fake tree in tmp; a patched `open` asserts that reads are ≤8 bytes without `--hash`.
- [ ] Step 2: Implement. Run the tests, ruff and mypy. Commit `bench: donor discovery, probe and strictly-better gate`.

### Task 17: MANUAL GPU-gated benchmark against a recorded comparator

**Not part of the test suite.** It runs on the local GPU, with Python under the memory cap.

**Files:** Create `benchmarks/inh7a/run.py` and a workload-adapter protocol, `benchmarks/inh7a/workload.py`. The protocol is `load_reference(path) -> nn.Module`, `run(model, seed) -> outputs` and `fidelity(a, b) -> float`. Concrete adapters for specific downstream models live outside the repository, are passed in with `--workload module:Class`, and need their own environment.

**Arms.** Every arm runs the *same* workload, recorded by digest.
1. `donor_fp32`: the reference, loaded by the adapter's own loader in a subprocess.
2. `comparator_recorded`: the numbers from `baseline.local.json`.
3. `comparator_remeasured` (optional): only when `--baseline-python` and `--baseline-artifact` can load the comparator under the matched workload. Otherwise it is marked `not-remeasured`.
4. `arah_replica`: the comparator's fixed rule rebuilt in arah (content-hash dedup, then per-channel INT8 on 2-D tensors ≥ 16,384 elements, then FP16 for the rest).
5. `arah_pareto`: the selected configuration.
6. `arah_random`: a matched-random allocation.

The arah arms are built from `arah.donor.open(<donor>, digest=<pin>, budget_bytes=..., root=..., exclude={...: reason})`. Load time is reported for both `verify="header"` and `verify="full"`.

**Steps:**
- [ ] Step 1: Run `find_donor.py --hash --pick-size N --pick-name NAME`. Record the sha256 in `benchmarks/inh7a/donor_pin.local.json`.
- [ ] Step 2: Reproduce the comparator's partition. `run.py --stage replica` prints the partition, which must match `baseline.local.json` exactly:
  - the raw parameter count and the INT8 parameter and tensor counts are equal;
  - the alias set is a superset of the comparator's, and extra aliases found by content hash are reported as an improvement;
  - `unaccounted == ()`;
  - disk is within ±0.5%.

  On a mismatch the run stops and the diff is reported.
- [ ] Step 3: Run `run.py --stage search --sel-probes ... --eval-probes ...`. The selection and evaluation inputs must be disjoint, and both are labelled `fresh-to-author`.
- [ ] Step 4: Run `run.py --stage measure --repeats 5`, with fresh subprocesses and a cold cache, writing `benchmarks/out/inh7a_results.json` (fingerprint, versions, workload digest).
- [ ] Step 5: Run `gate.py`. Acceptance is overall `strictly-better`. On `fail` or `inconclusive`, never tune on the evaluation probes. Each re-run is a new configuration with its own digest (EVAL.21).
- [ ] Step 6: Commit only the generic gate report: the reductions, verdicts and digests, with no weights, paths or model names. Update the roadmap Build-order row 3 with the measured numbers, cited by the artifact digest.

---

## Dependencies and parallel worktrees

**Precondition:** Phase 2a is merged into the working branch (store, `edit` transactions, `Commit.extensions`), because Task 9's commit step needs it.

| Wave | Tasks, in parallel worktrees | Needs |
|---|---|---|
| A | 1 (exact), 2 (readers), 11 (meter), 12 (reach), 13 (training-free) | none; they share only `errors.py`. Task 1 owns the error additions; the others rebase on it or add their own classes in a separate hunk. |
| B | 3 (handles) | 2 |
| C | 4 (layout), 5 (lazy), 6 (convert) | 3 (5 also needs 1 only for test helpers) |
| D | 7 (inspect) after 4; 8 (formats) after 1 and 5 | as noted |
| E | 9 (plan, certificate, artifact), then 10 (runtime), then 14 (Pareto; also needs 11 and 12) | sequential |
| F | 15 (API and e2e) and 16 (gate logic) in parallel, then 17 (manual GPU benchmark) | 14; 17 needs 15 and 16 |

The worktrees follow `superpowers:using-git-worktrees`: one branch per task (`inh7a-taskN`), merged in wave order. Each task ends green under the capped commands.

## Self-review checklist

| Requirement | Where |
|---|---|
| Lazy, mmap, digest-pinned handles with a resident budget and safe loading (never `torch.load(weights_only=False)`) | Tasks 2 and 3 |
| Layout adapters (fused QKV, GLU, MoE, TorchScript) and `reach()` | Tasks 2 and 4 |
| `convert(to="safetensors")`, streamed | Task 6 |
| `inspect` with bounded summaries and shuffled baselines | Task 7 |
| Compression as recipe steps; exact error; fitted results pinned by hash | Tasks 1, 5 and 8 |
| Partition certificate (content-hash aliases, empty `unaccounted`) | Task 9 |
| Budgets and roles | Task 11 |
| Measured training-free status | Task 13 |
| Per-tensor Pareto search (INT8/INT4/low-rank/keep/drop), measured | Task 14 |
| Outcome capture with oracle and random arms | Task 14 |
| Reach tracing | Task 12 |
| Donor-aware exposure labels; EVAL 17–22 hooks | Tasks 3, 11 and 14 |
| Reuse of `imported`, `ImportCache`, `_io` writer and mmap reader, store blobs, overlays, `cast_exact`, budgets, atomic apply | Tasks 5, 6, 8, 9, 10 and 12 |
| Reproduction of the baseline numbers and the strictly-better gate on a real donor | Tasks 16 and 17 |
| 7b interfaces left open | Dedicated section |

### Critical Files for Implementation
- /home/hazq/Documents/arah/src/arah/recipe/external.py
- /home/hazq/Documents/arah/src/arah/_io.py
- /home/hazq/Documents/arah/src/arah/module.py
- /home/hazq/Documents/arah/src/arah/recipe/recipe.py
- /home/hazq/Documents/arah/src/arah/store/repo.py

Sources: [PyTorch serialization notes](https://docs.pytorch.org/docs/2.15/notes/serialization.html), [NVD CVE-2025-32434](https://nvd.nist.gov/vuln/detail/cve-2025-32434), [HF pickle scanning](https://huggingface.co/docs/hub/security-pickle), [safetensors](https://huggingface.co/docs/safetensors/index), [safetensors metadata parsing](https://huggingface.co/docs/safetensors/metadata_parsing), [accelerate big model inference](https://huggingface.co/docs/accelerate/concept_guides/big_model_inference), [Transformers GPTQ](https://huggingface.co/docs/transformers/main/quantization/gptq), [bitsandbytes LLM.int8](https://huggingface.co/docs/bitsandbytes/main/en/reference/nn/linear8bit), [torchao](https://github.com/pytorch/ao), [AWQ](https://arxiv.org/abs/2306.00978), [HAWQ-V2](https://arxiv.org/abs/1911.03852), [HIGGS](https://arxiv.org/abs/2411.17525), [AlphaPruning](https://arxiv.org/abs/2410.10912), [AMQ](https://arxiv.org/abs/2509.12019), [ScaleBITS](https://arxiv.org/abs/2602.17698)
## Follow-up task added during execution

### Task 11b: Store-backed exposure log (after Phase 2a merges)

Task 11 ships `ExposureLedger.load/save` over a strict, flock-guarded JSON file. That file is the durable path for now. Task 11b moves it into the content-addressed store without changing the public API:
- a new object `arah-exposure-v1`, which holds an append-only batch of exposure and label records keyed by item digest;
- a ref `refs/arah/exposure`, updated with CAS and recorded in the reflog;
- `ExposureLedger.load(store)` and `save(store)`;
- fsck coverage.

Tests:
- `test_exposure_survives_process_restart`
- `test_concurrent_writers_serialise`
- `test_label_retracted_after_later_query_across_sessions`

### Task 1b: One exact-arithmetic module (after Task 1 and Phase 2a Task 5 merge, before any release tag)

`arah._exact` is the only exact-arithmetic implementation in arah. Port `arah.edit.stats` onto its streaming accumulators:
- `ExactSum` / `ExactSumSq` with `nonfinite="exclude"`;
- `exact_max_abs`;
- `sqrt_ratio`.

Then delete the duplicated helpers in stats. For float64 tensors the sum of squares becomes truly exact; today each square is rounded once. This changes `Changes` object ids, which is acceptable only because no release tag has been cut. Re-pin the goldens.

Tests:
- `test_stats_uses_exact_module`: grep-style, so stats has no private exact helpers left;
- `test_f64_rms_exact_against_fraction`;
- `test_cpu_cuda_stats_identical`.

## Amendments from the `../solved` update (2026-11-30)

These come from the owner's Lean-verified catalogue, entries 20–39. They bind the tasks named.

- **A, Tasks 8 and 10 (correctness).** Task 8 certifies the error of `q·s`, but Task 10 dequantizes into the *activation* dtype. In fp16 or bf16, `q·s` can carry up to 18 significant bits for INT8 with an fp16 scale, so it gets rounded, and the certified error would not describe the weights actually multiplied. To fix this:
  - Every format carries a `compute_dtype`.
  - The exact error is computed against the value rounded into that dtype.
  - Task 10 tests that the runtime dequantized block equals the certified value bit for bit.
  - The quantizer gets a half-step error-ceiling test (`quantization_and_widening`). It catches fp16 scales that underflow to subnormal or zero, which happens for a row max below about 7.8e-3.
- **B, Task 1.** `spectral_upper` is `min(√(‖Δ‖₁‖Δ‖∞), ‖Δ‖_F)`. On quantization error, the Schur bound alone was 8.5–21× the true norm. A ΔᵀΔ variant is tighter, but it needs a `rigorous-float` evidence label, so it is deferred.
- **D, Task 9.** The partition certificate stays about weights only. It gains a theorem-link field and a `runtime_effective` flag, which is set when A's bit-for-bit runtime check passed.
- **E, Task 14.**
  - Every best-of-K number gets a winner's-curse deflation: E[max] ≤ σ√(2 ln K), or σ√(K−1) with no distribution assumption. This covers the oracle arm, the capture fraction and selection scores.
  - Low-rank candidates come from one SVD per tensor, which gives the Eckart–Young error floor at every rank. The floor is approximate, because the singular values are floats.
  - Arms are chosen by a strict-Pareto check plus Chebyshev scalarization and hypervolume. Weighted sums are never used, since they provably miss non-convex Pareto points.
- **F, Task 11.** `DoFLedger.fitted` accepts a fractional df, i.e. the effective degrees of freedom of a ridge fit, df(λ). Panels expose their selection count K for E's deflation.
- **G, Task 12.** Ablations are never pooled: reach is too common for pooling to pay off, and pooled zeroing can cancel.
- **H, 7b note.** `widen_replicate` is value-exact over ℝ, but not bit-exact in floats, even for power-of-two splits. Label it accordingly.
- **I, Tasks 8, 10 and 14 (sensitivity-aware mixed precision, native BF16 and kernel latency).**
  - Task 8 adds `Int8Group(group: 32 | 64 | 128, scale_dtype=fp16)` (symmetric group-wise INT8 for high-outlier layers) alongside `Cast(bf16/fp16)`, `Int8Channel`, `Int4Group`, `LowRank`, `Keep`, `Drop` and `AliasOf`.
  - Task 10 adds native `BF16Linear` / `FP16Linear` and `Int8GroupLinear` alongside `Int8ChannelLinear`, `Int4GroupLinear` and `LowRankLinear`, so deep sequential residual trunks can run at native Tensor Core throughput without unfused dequantization overhead.
  - Task 14 supports **leave-one-module-restored causal sensitivity** (because per-tensor weight error alone can miss compounding drift in deep sequential trunks), **measured per-layer latency** alongside bytes in the Pareto frontier (because unfused quantization can be slower than native BF16), and reports **generator solvability rate** next to **conditional selector capture** when a solvability threshold is provided.
- **Test oracle.** The `solved` Python package (pure `Fraction`) is a small-case test oracle for arah's bounds. It is not a runtime dependency.
