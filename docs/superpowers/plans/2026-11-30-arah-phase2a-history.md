# arah Phase 2a (Edit Transactions and Weight History) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `with model.edit(why, author=...) as tx:` stages edits, checks them, and writes one immutable, content-addressed commit to a multi-process-safe store under `.arah/`. On any failure, both the live model and the store are left exactly as they were. History can be logged, diffed (with a sparse/high-magnitude alarm), blamed across commits, checked out in place, reverted and branched, from Python and from a stdlib CLI.

**Architecture:** A git-like object model with arah's own digests.
- **Object types.** Tensor blobs are single-tensor safetensors files whose id is `arah.digest(t)`. JSON objects (record, tree, commit, changes) are canonical JSON whose id is the sha256 of their canonical bytes.
- **Structure.** Commits form a DAG. Trees are nested by module path, so unchanged subtrees are shared.
- **What gets stored.** Recipes are stored; values are not, except where they cannot be rebuilt (imported content, and records whose origin is not `authored`).
- **Refs.** Small files updated by compare-and-swap under `fcntl.flock`.
- **Transactions.** They reuse the batch-author pattern (validate everything → budgets → materialise everything → write), plus a new snapshot/rollback engine shared with `author()` and checkout.
- **Gradient label.** Measured by `register_post_accumulate_grad_hook` on the tracked model's own parameters only.

**Tech Stack:** Python ≥3.12, torch ≥2.9 (2.15 installed), numpy, safetensors. Stdlib only for the new code: `fcntl`, `argparse`, `os`, `hashlib`, `secrets`, `time`. No new runtime dependencies. Dev: pytest, hypothesis, ruff, mypy --strict.

**Spec:** `docs/superpowers/specs/2026-11-30-arah-design.md`: §2 goal 5 (transactions and ledger), goal 9 (no silent training, gradient-informed), §6a.5 (gradient label), §6a.7 (concurrency), §6a.8 (checkout/revert in place), §5 (`edit/`, `store/`, `cli`). Roadmap: Phase 2 bullets 1, 4, 5, 6 and the CLI. Phase 8 and 8b are consumers. Phase 2b covers edit-shape constructions, value-relative `delta`/`project_out`, lazy donors, layout-aware regions, symmetry-aware edits, fitted-at-inference origins and algorithmic stages; Phase 7 is the other later consumer. Neither is part of this plan (see "Interfaces left open").

## Prior art (research check, 2026-11-30)

The **Verified** column says whether I fetched the source myself. "Search result only" means the claim comes from a search-engine summary and was not read at the source.

| System | What arah takes | What arah does differently | Verified |
|---|---|---|---|
| git internals: [`git update-ref`](https://git-scm.com/docs/git-update-ref) and [Git Internals: References](https://git-scm.com/book/en/v2/Git-Internals-Git-References) | Immutable content-addressed objects. Commit → tree → entries. Refs are small files naming an object id. Symbolic `HEAD` (`ref: refs/heads/main`). **CAS ref updates**: update only if the current value equals `<old-oid>`, and a zero old value means "must not exist". All-or-nothing ref transactions. A reflog line `old new committer\tmessage`. | sha256 everywhere. Locking uses `flock` on one store lock file instead of per-ref `.lock` files, so a crashed process cannot leave a stale lock. JSON and tensor objects live in separate namespaces. | Yes (both pages fetched). The `.lock`-file detail comes from git's `update-ref` doc ("create lock files for all queued reference updates"). |
| Git-Theta ([Kandpal et al., ICML 2023, PMLR 202:15708–15719](https://proceedings.mlr.press/v202/kandpal23b.html); [arXiv 2306.04529](https://arxiv.org/html/2306.04529v1)) | Store **per parameter group**, not per checkpoint file, and reference unchanged groups. A metadata file records shape, dtype and pointer per group. Update types (dense, sparse, low-rank, IA³) are rebuilt from history. A diff reports which groups were added, modified or removed. | Git-Theta detects change with an LSH (16 hashes, about 1e-8 distance) plus `allclose`. arah uses **exact digests**: values are rebuilt deterministically, and a tolerance would hide the tiny edits the diff alarm exists to catch. Git-Theta's "update types" become arah's overlays (`set`/`add`/`mul` over regions). No merge drivers in v1. | Paper fetched. Venue confirmed by a search hit on the PMLR page; the PMLR page itself was not fetched. |
| DVC ([internal files](https://doc.dvc.org/user-guide/project-structure/internal-files)) | A content-addressed cache sharded by the first 2 hex characters (`aa/rest`). A directory manifest maps hash to path (the analogue of arah's tree). | sha256, not md5. Strict canonical JSON. | Yes. |
| lakeFS (Graveler; [versioning internals](https://docs.lakefs.io/understand/how/versioning-internals/)) | A commit is a two-level tree (metarange → ranges), and a commit rewrites only the ranges it touches, reusing about 99% of blocks. arah gets the same reuse from nested trees keyed by module path. | Local files, not an object-store KV. | Search result only. The docs URL redirected and then returned 404 when fetched. |
| Hugging Face Xet ([dedup docs](https://huggingface.co/docs/hub/xet/deduplication); [From Files to Chunks](https://huggingface.co/blog/from-files-to-chunks), 2024-11-20; [From Chunks to Blocks](https://huggingface.co/blog/from-chunks-to-blocks), 2025-02-12) | Content-defined chunking at about 64 KB with a rolling hash. New chunks are packed into blocks of up to 64 MB, stored in a CAS keyed by hash. Two GPT-2 `model.safetensors` versions shrank 1.2 GB → 645 MB. | **Not adopted for the local store.** arah stores few blobs, addresses each by its whole-tensor value digest, and most tensors are never stored at all (recipes rebuild them). CDC pays off when byte-level insertions shift data inside a file, and arah's blobs are never patched in place. Chunking stays a future *transport* concern for remote sync. A blob's id is its tensor digest, so a chunked physical layout can be added later without changing commits. | Yes (all three pages). The Xet chunk hash function was **not** confirmed. |
| Tensor-level dedup: [ZipLLM, arXiv 2505.06252](https://arxiv.org/abs/2505.06252); MGit (arXiv 2307.07507); tensorcas | ZipLLM finds tensor-level dedup "fits model storage workloads" with low metadata overhead (54% storage reduction with its delta compression). MGit keys parameters by sha256 of values and shape. Both support arah's choice of whole-tensor digests. | arah adds no delta compression in 2a. | ZipLLM abstract fetched. MGit and tensorcas: search result only. |

Out of this table, five decisions follow:
- the git object/ref/reflog model with CAS;
- Git-Theta's per-tensor granularity, but with exact equality;
- DVC's sharded layout;
- lakeFS-style structural sharing via nested trees;
- no CDC locally.

## Global Constraints

Copied from `.superpowers/sdd/2026-11-30-arah-phase1-core/common-context.md`. All of them are binding.

- **MANDATORY memory-capped Python.** Every python / pytest / ruff / mypy / uv command runs under systemd-run with MemoryMax, using the project venv:
  `cd /home/hazq/Documents/arah && systemd-run --user --scope -q --slice=claude-agents.slice -p MemoryMax=8G .venv/bin/python -m pytest -q`
  Use the same prefix for `-m ruff check .`, `-m ruff format --check .`, `-m mypy src`, and `uv sync` / `uv add`. `uv run` is blocked by a hook; do not use it. No PYTHONPATH tricks.
- Runtime dependencies are only torch, numpy, safetensors.
- No silent fallbacks: no `strict=False`, no bare `except`, no default rationale. Every error is a subclass of `arah.errors.ArahError` with an actionable message, and with `code`/`path`/`hint` where useful.
- Floats in manifests and store objects are serialized exactly (`float.hex()`, via `arah._canonical`).
- Constructions evaluate on CPU in torch.float64 using only exact elementwise/indexing ops; transcendental constructions set `transcendental = True`.
- The digest covers ("arah-tensor-v1", dtype name, shape, "le") plus the raw bytes; big-endian hosts raise `UnsupportedPlatformError`.
- Nothing proportional to element count is stored in metadata. Regions are slice/index based. Hashing streams in 16 MiB chunks.
- ruff check, ruff format --check, mypy --strict src, and the full test suite stay green at every commit.
- NO AI attribution anywhere: no Co-Authored-By trailers, no "Generated with" lines, no AI authors in metadata (owner rule). Commit messages are plain.
- Python ≥3.12, torch ≥2.9. Modern typing. Docstrings on the public API.
- STRICT DESERIALIZATION for every store object: exact key sets, exact types (bool is not int), canonical forms. Arithmetic never leaks OverflowError/ValueError/TypeError/KeyError.
- NaN canonical form (`arah._nan`). The FTZ probe (`arah._fpenv.exact_fp`) guards every materialization path.
- NO GitHub Actions / hosted CI.
- arah installs no global torch hooks and no process-wide side effects. Gradient hooks are per-parameter, on tracked instances only, and removable.
- Every recipe's budget is checked before any recipe is evaluated (the existing invariant).

## Review Focus: the 5 failure modes most likely to bite users

1. **A half-applied edit.** A `copy_` fails mid-batch (CUDA OOM, a value the dtype can't hold), or a `KeyboardInterrupt` lands during apply, or the ref CAS loses a race after apply. In every case the model must end bit-identical to before, with:
   - the **same Parameter objects**, records equal, `requires_grad` and parameter order restored;
   - an optimizer built before the edit still valid.

   If rollback itself fails, `RollbackError` names every tensor it could not restore and the tracker is marked dirty. Tests: Tasks 3 and 7.
2. **Two writers on one branch.** Two processes edit from the same base. Exactly one commit lands; the other gets `StoreConflictError` with both ids and its model rolled back. A ref is never torn, and a killed process never leaves a lock behind. Test: Task 12, spawned processes.
3. **The store and the model drift apart silently.** Any of these must be refused at `edit` entry or exit, never committed under a wrong parent:
   - a direct `arah.author` or `p.data +=` between commits or inside the `with` body;
   - `load_state_dict`;
   - a `copy.deepcopy`'d model reusing the original's tracker;
   - `functional_call`, which bypasses the hooks: it must never yield a "clean" gradient label, only `unknown`.

   Tests: Tasks 6 and 7.
4. **History that cannot be rebuilt later.** A commit must not reference imported content or computed (user-code) values without a stored blob. A function whose source changed must still check out from its pinned blob. `fsck` reports missing required blobs as errors. Tests: Tasks 4, 7 and 10.
5. **Silent O(model) cost per commit.** A one-element overlay on a 10k-tensor model must write O(depth) tree objects plus one record, with no value blobs for authored tensors. Checkout between neighbouring commits must rebuild only the changed records. Full-drift hashing cost is visible and selectable (`drift_check="full" | "fast"`, recorded in the commit). Tests: Tasks 7 and 10, which count objects and materialize calls rather than measuring wall-clock time.

## File Structure

```
src/arah/_io.py                 NEW (refactor out of checkpoint.py): safetensors dtype table,
                                header/layout, streaming writer, atomic file helpers
                                (write_bytes, fsync_dir, file_sha256), safe_open wrappers,
                                environment(), name grammar, schema-entry check, model_schema
src/arah/checkpoint.py          imports the above from _io (no behaviour change)
src/arah/errors.py              + StoreError, StoreConflictError, StoreCorruptError,
                                TransactionError, RollbackError
src/arah/module.py              + _apply_batch / _Snapshot (atomic apply + rollback); author()
                                batch uses it; Module.edit() method (lazy import)
src/arah/store/__init__.py      re-exports
src/arah/store/objects.py       RecordObject, TreeObject, TreeEntry, Commit, Changes,
                                TensorChange, Harness, GradientInfo, CheckResults
                                (strict JSON, ids)
src/arah/store/repo.py          Store: init/open/discover, objects, refs, HEAD, lock, reflog,
                                rev resolution, flatten trees
src/arah/store/fsck.py          fsck() -> FsckReport
src/arah/edit/__init__.py       re-exports
src/arah/edit/stats.py          DeltaStats, delta_stats(), AlarmPolicy (pure, chunked)
src/arah/edit/tracking.py       Tracker, track(), gradient hooks, committed-state cache
src/arah/edit/checks.py         ClaimVerifier protocol, VerifyContext, VerifierResult,
                                structural_claims, CommitLimits
src/arah/edit/transaction.py    Transaction, edit(), staged ops, exit pipeline, commit write
src/arah/history/__init__.py    re-exports
src/arah/history/log.py         log/show text (bounded, deterministic)
src/arah/history/diff.py        Diff, TensorDiff, diff()
src/arah/history/blame.py       HistoryBlame, blame()
src/arah/history/checkout.py    checkout(), switch(), revert(), verify_commit()
src/arah/cli.py                 argparse CLI; [project.scripts] arah = "arah.cli:main"
src/arah/__init__.py            public exports (see Task 12)
tests/store/…, tests/edit/…, tests/history/…, tests/test_cli.py, tests/test_io.py
```

**On-disk layout** (`FORMAT = "arah-store-v1"`):

```
.arah/format                    "arah-store-v1\n"
.arah/genesis                   canonical JSON {"created_ns": int, "id": 32 hex}
.arah/config                    canonical JSON {"pin": "auto"|"all"}
.arah/HEAD                      "ref: refs/heads/main\n" or a 64-hex commit id (CLI default only)
.arah/refs/heads/<branch>       64-hex commit id + "\n"
.arah/logs/refs/heads/<branch>  reflog lines: old new time_ns author\tmessage
.arah/objects/json/ab/<62 hex>  canonical JSON (UTF-8); id = sha256(bytes)
.arah/objects/tensor/ab/<62 hex>.safetensors   one tensor, key "tensor"; id = arah.digest(tensor)
.arah/tmp/                      staging for atomic writes (fsck reports leftovers)
.arah/LOCK                      flock target for ref transactions
```

**JSON objects.** Every object has a `"format"` key; ids are `canonical_digest` of the object.

- `arah-record-v1`: `{"format", "record": WeightRecord.to_json(), "pin": <tensor id>|null}`.
  - `pin` is the value blob, required iff `origin != "authored"` or `config.pin == "all"`.
  - Imported blobs are found by walking the recipe's `imported` nodes. Each must exist as a tensor object whose id is its `tensor_digest`.
- `arah-tree-v1`: `{"format", "entries": {segment: {"tree": id} | {"tensor": {"record": id, "kind", "shape", "dtype", "aliases", "requires_grad"}}}}`.
  - Nested by dotted-name segments. The tensor entry reuses checkpoint's `_SCHEMA_KEYS` plus `record`.
- `arah-commit-v1`: `{"format", "parents": [ids], "tree", "model_class", "why", "message", "author", "time_ns", "environment", "store_genesis", "gradient": GradientInfo, "harness": Harness, "checks": CheckResults, "changes": id, "unchecked_allowed": [names], "extensions": {dotted-key: canonical JSON}}`.
- `arah-changes-v1`: `{"format", "tensors": {name: TensorChange}}`.
  - Kept separate so `log` reads only small commits.
  - A `TensorChange` is `{"change": "added"|"modified"|"deleted"|"record_only", "numel", "changed": int|null, "max_abs_delta": float|null, "old_rms": float|null, "nonfinite_introduced": bool|null, "alarm": bool, "overlays": {"kept": int, "added": int, "removed": int}}`.

**Scale decision (Phase 2a scope item 5): store recipes, pin what cannot be rebuilt.**

- **What is stored.** Recipes are a few KB, and `literal` is capped at `LITERAL_MAX_ELEMENTS`. Values are 4 bytes × numel. Storing only recipes makes history grow by changed-record JSON plus about `depth` tree objects plus two small objects per commit, independent of model size.
- **Pinned values.** Value blobs are written only where a rebuild is not guaranteed:
  - origin `computed` (user code: the source can change, and the registry may be absent);
  - any future origin that is not `authored` (Phase 8b's `fitted` is pinned automatically by the same rule).
- **Imported content.** Stored once per digest, deduplicated across all commits, because the recipe cannot rebuild without it.
- **Transcendental constructions** (`givens`, `dft`) are correctly rounded in pure Python and bit-identical everywhere, so they are not pinned.
- **Checkout** materialises only the records whose id differs from the live model's committed state. A fresh model pays one full rebuild, the same as `checkpoint.load`.
- **Opt-in alternative.** `Store.init(..., pin="all")` trades disk for checkout CPU.

## Interfaces left open for Phase 2b / 7 / 8 / 8b

- **New construction kinds** (`rank_one`, `low_rank`, `sparse_table`, …) register through `arah.recipe.register`. The store is kind-agnostic (records parse via `Recipe.from_json`), and `tx.overlay`/`tx.replace` accept any `Construction`.
- **Value-relative overlays** (`delta`, `project_out(current)`): `Transaction` resolves the current recipe per name (`tx.current(name) -> Recipe`) before composing, so a construction that needs "the current value" can be built from it.
- **Lazy donors** (Phase 7): `Store.get_tensor(oid, *, mmap=False)`. Blob ids are tensor digests, so a sharded or chunked physical layout can be added under a new `objects/` subdirectory without changing any commit.
- **Layout-aware regions**: diff and blame work on `Region` objects and qualified names only. A layout adapter can map logical segment names to Regions on top.
- **Fitted / fitted-at-inference origins**: the pin rule is "origin != authored", so a new origin is pinned without store changes. Record JSON is versioned by `WeightRecord`'s strict keys, so a new key means a format bump.
- **Algorithmic stages, Phase 8 ledger and run metadata**:
  - `Commit.extensions`: dotted namespaced keys, canonical JSON, at most 64 KiB, stored and shown but never interpreted by core;
  - `Harness` (`tools_allowed`, `forward_passes`, `eval_queries`), filled by Phase 8;
  - `Store.put_json(RecordObject)` lets the Phase 8 ledger content-address *rejected* proposals without committing them.
- **Phase 3 verifiers** implement `ClaimVerifier`.
- **Phase 8 run budgets** plug in as an extra `ClaimVerifier`-shaped check, or through `CommitLimits`.
- **Phase 8b** reads `Changes` (per-tensor counts, max|Δ|, alarms), `blame` across history, and `revert` for "effect of reverting each edit".
- **Not done here:** `gc` of unreachable objects (fsck lists them; Phase 8 ledger compaction adds `gc`). `checkpoint.load` keeps its existing "may be partly loaded" error rather than holding old-value copies of a whole model.

---

### Task 1: Shared I/O module and new error classes

**Files:** Create `src/arah/_io.py`, `tests/test_io.py`. Modify `src/arah/checkpoint.py` and `src/arah/errors.py`.

**Interfaces:**
- `_io` moves these items verbatim from `checkpoint.py`, with no change in behaviour:
  - `ST_DTYPE`, `ST_ORDER`, `ST_MAX_HEADER_BYTES`, `ST_METADATA`;
  - `Entry = tuple[str, Callable[[], torch.Tensor], str]`;
  - `st_header(entries) -> tuple[bytes, list[Entry]]`;
  - `write_safetensors(path: Path, entries: list[Entry]) -> str` (returns the file sha256; refuses an existing path, as with `"xb"`);
  - `write_bytes(path, data)`, `fsync_dir(path)`, `file_sha256(path)`;
  - `open_safetensors(path, what: str)`, `get_tensor(f, key, what: str)`;
  - `environment() -> dict[str, str]`;
  - `NAME_RE`, `check_name(name, where, error=CheckpointError)`;
  - `check_schema_entry(name, e, fail)`;
  - `model_schema(model, named=frozenset(), fail=...) -> tuple[dict, dict[str, _Group]]`.
- `checkpoint.py` keeps its private aliases (`_write_weights = ...`) so existing tests keep passing.
- `errors.py` adds:
  - `StoreError(ArahError)`, with codes `store.*`;
  - `StoreConflictError(StoreError)`, code `store.conflict`;
  - `StoreCorruptError(StoreError)`, code `store.corrupt`;
  - `TransactionError(ArahError)`, with codes `edit.audit | edit.drift | edit.out_of_band | edit.claims | edit.limits | edit.alarm | edit.empty | edit.untracked | edit.dirty | edit.staging`;
  - `RollbackError(TransactionError)`, code `edit.rollback_failed`.

- [ ] Step 1 (tests):
  - `test_io_writer_byte_identical_to_save_file`: one tensor per supported dtype; bytes equal `safetensors.torch.save_file`.
  - `test_checkpoint_suite_unchanged`: run the existing `tests/test_checkpoint.py`; it must pass unmodified.
  - `test_error_codes_and_hierarchy`: `issubclass(StoreConflictError, StoreError)` and `issubclass(RollbackError, TransactionError)`.
- [ ] Step 2: Move the code and re-point checkpoint's imports.
- [ ] Step 3: Run `... -m pytest -q tests/test_io.py tests/test_checkpoint.py`, then ruff, format and mypy.
- [ ] Step 4: Commit `io: shared safetensors writer and atomic file helpers; store and edit errors`.

### Task 2: Store object formats

**Files:** Create `src/arah/store/objects.py`, `tests/store/test_objects.py`.

**Interfaces (frozen dataclasses with strict `to_json`/`from_json`; `oid` is a property, the sha256 of the canonical bytes):**
- `RecordObject(record: dict, pin: str | None)`. `record` is validated with `module.check_record_json`.
- `TreeEntry(record: str, kind: Kind, shape: tuple[int, ...], dtype: str, aliases: tuple[str, ...], requires_grad: bool)`.
- `TreeObject(entries: Mapping[str, str | TreeEntry])`: a str value is a subtree id. Segments match `[A-Za-z0-9_]+`.
- `build_trees(flat: Mapping[str, TreeEntry]) -> tuple[str, list[TreeObject]]`: returns the root id and every tree object, children first.
- `Harness(tools_allowed: tuple[str, ...] | None = None, forward_passes: int | None = None, eval_queries: int | None = None)`. Ints must be ≥ 0; bool is refused.
- `GradientInfo(label: Literal["detected", "declared", "unknown"], hook_events: int, grad_present: tuple[str, ...], grad_present_total: int, declared_note: str | None, tracked: bool)`.
  - `grad_present` holds at most 32 names; the total is kept separately.
  - `label == "declared"` requires `declared_note`.
- `CheckResults(audit_ok: bool, drift_check: Literal["full", "fast"], verifiers: tuple[VerifierOutcome, ...], alarms: tuple[str, ...], on_alarm: Literal["record", "block"])`.
- `TensorChange`, `Changes(tensors: Mapping[str, TensorChange])`.
- `Commit(parents, tree, model_class, why, message, author, time_ns, environment, store_genesis, gradient, harness, checks, changes, unchecked_allowed, extensions)`.
  - `parents` has length 0 or 1 in v1; the format allows more, for future merges.
  - `extensions` keys match `[a-z0-9_]+(\.[a-z0-9_]+)+`, and the total canonical size is at most 64 KiB.
- `OBJECT_MAX_BYTES = 256 * 1024 * 1024`.
- `parse_object(data: bytes, expected_oid: str) -> RecordObject | TreeObject | Commit | Changes`:
  - checks the sha256, UTF-8, canonical form, the `format` key and strict keys;
  - raises `StoreCorruptError(code="store.corrupt", path=oid)`.

- [ ] Step 1 (tests):
  - `test_roundtrip_each_object`: hypothesis-generated objects survive `from_json(to_json())`.
  - `test_oid_is_sha256_of_canonical_bytes`.
  - `test_strict_keys_and_types`: extra/missing keys raise; `True` for an int raises.
  - `test_build_trees_shares_unchanged_subtrees`: changing `a.b.w` changes the ids of `a.b`, `a` and the root only; the `c` subtree id is unchanged.
  - `test_declared_requires_note`.
  - `test_extensions_bounded`: 64 KiB + 1 raises.
  - `test_parse_rejects_tampered_bytes`: one flipped byte raises `StoreCorruptError` with `.path == oid`.
- [ ] Step 2: Implement, run, lint and type-check. Commit `store: strict content-addressed object formats`.

### Task 3: Atomic apply and rollback in module.py

**Files:** Modify `src/arah/module.py`. Create `tests/test_apply_atomic.py`.

**Interfaces:**
- `_Snapshot` (private dataclass) holds, per touched slot:
  - `owner`, `local`, `tensor` (the same object), `old_values` (a CPU clone, or None if the slot is new), `old_record`, `requires_grad`;
  - for a delete: `owner._parameters` / `owner._buffers` order, and the `_non_persistent_buffers_set` membership.
- `_apply_batch(plans: Sequence[_Plan], deletes: Sequence[tuple[nn.Module, str]] = (), *, write: Callable[[torch.Tensor, torch.Tensor], None] = _write_values) -> list[WeightRecord]`.
  - It snapshots everything, then applies the plans in order (`_commit`) and the deletes.
  - On any `BaseException` it rolls back the applied steps in reverse (values with `copy_` under `no_grad`, records, `requires_grad`, dict order), then re-raises.
  - If restoring any tensor fails, it raises `RollbackError` (with the cause chained) listing the unrestored names.
- `_write_values(t, values)` is the single `copy_` seam that tests monkeypatch.
- `author()` batch: the existing `for p in plans: _commit(p)` loop becomes `_apply_batch(plans)`. The docstring gains: "atomic, also if a write fails mid-batch; it holds a CPU copy of every overwritten tensor until the batch completes".

- [ ] Step 1 (tests):
  - `test_author_batch_mid_copy_failure_restores_everything`: the seam fails on the 3rd write. Assert all values are bit-equal (by digest) to before, `records(m)` is equal, `p is old_p` for every parameter, `requires_grad` is unchanged, and `drift(m) == []`.
  - `test_keyboard_interrupt_mid_batch_rolls_back`.
  - `test_delete_rollback_restores_order_and_object`: `list(m.named_parameters())` is identical, by name and identity.
  - `test_optimizer_still_valid_after_rollback`: an SGD built before the edit can still `step()`, and the values change only through it.
  - `test_rollback_failure_raises_rollback_error`: the seam fails on apply and again on restore; the error's `.path` lists the names.
  - `test_cuda_rollback` (marked `cuda`).
- [ ] Step 2: Implement, run the full suite and lint. Commit `module: atomic batch writes with rollback (mid-batch failure)`.

### Task 4: Store repository (objects, refs, lock, reflog)

**Files:** Create `src/arah/store/repo.py`, `src/arah/store/__init__.py`, `tests/store/test_repo.py`.

**Interfaces (`class Store`):**
- Construction:
  - `Store.init(project_dir: str | os.PathLike[str], *, initial_branch: str = "main", pin: Literal["auto", "all"] = "auto") -> Store`. Refuses if `.arah` exists or is a symlink, using checkpoint's path policy.
  - `Store.open(project_dir) -> Store`, which checks `format`.
  - `Store.discover(start=".") -> Store`, which walks parents.
- Properties: `.root: Path`, `.genesis: str`, `.pin: str`.
- Objects:
  - `put_json(obj) -> str`, `get_json(oid) -> object` (cached LRU of parsed objects, bounded to 4096), `has_json(oid) -> bool`.
  - `put_tensor(t: torch.Tensor) -> str`: id = `digest(t)`. It writes via `_io.write_safetensors` to `tmp/`, fsyncs, then `os.replace`s to `objects/tensor/aa/rest.safetensors`, and is idempotent.
  - `get_tensor(oid, *, verify: bool = True) -> torch.Tensor`: CPU; checks the layout (one key `"tensor"`, `ST_METADATA`), and with `verify` that the digest equals `oid`.
- Refs:
  - `BRANCH_RE = r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}"`; refuses names containing `..` or ending in `.lock`.
  - `head() -> Head(branch: str | None, commit: str | None)`; `set_head(target: str) -> None`.
  - `resolve(rev: str) -> str` accepts `HEAD`, a branch, a full id, a unique prefix of at least 7 characters, and `~N` suffixes along first parents. An ambiguous prefix raises `StoreError(code="store.ambiguous")`.
  - `branches() -> dict[str, str | None]`.
  - `update_ref(branch: str, new: str, *, expected: str | None, author: str, message: str) -> None`:
    - takes `fcntl.flock(LOCK_EX)` on `LOCK`, plus a per-process `threading.Lock`;
    - reads the ref; `expected=None` means "must not exist"; a mismatch raises `StoreConflictError(path=branch, hint=...)` carrying both ids;
    - requires that `new` exists and is a commit;
    - appends the reflog line and fsyncs; writes `refs/heads/<b>.tmp-<rand>` and fsyncs; `os.replace`s it; fsyncs the directory;
    - on a non-POSIX platform raises `UnsupportedPlatformError` for writes.
  - `create_branch(name, start: str | None)` and `delete_branch(name, *, expected: str)` are both CAS.
  - `reflog(branch, limit=50) -> list[RefLogEntry]`.
- History: `commit(oid) -> Commit`; `flat_tree(tree_oid) -> dict[str, TreeEntry]`; `record(oid) -> RecordObject`.
- `load_record(oid, cache: ImportCache) -> WeightRecord` (the resolver is `get_tensor`) and `import_cache() -> ImportCache`.

- [ ] Step 1 (tests):
  - `test_init_open_discover`; `test_init_refuses_existing_and_symlink`.
  - `test_tensor_blob_id_is_digest_and_readable_by_safetensors`.
  - `test_put_is_idempotent_and_atomic`: `os.replace` is monkeypatched to raise; no file in `objects/`, and `tmp/` is cleaned.
  - `test_update_ref_cas`: a stale `expected` raises `StoreConflictError`; the ref is unchanged; the reflog is unchanged on failure.
  - `test_create_branch_refuses_existing`; `test_branch_name_grammar`.
  - `test_resolve_prefix_ambiguity_and_tilde`; `test_head_symbolic_and_detached`.
  - `test_get_tensor_detects_corruption`: a flipped data byte raises `StoreCorruptError`.
  - `test_lock_released_when_holder_dies`: a child process takes the lock and calls `os._exit`; the parent's `update_ref` then succeeds.
- [ ] Step 2: Implement, run and lint. Commit `store: content-addressed objects, CAS refs under flock, reflog`.

### Task 5: Change statistics and the diff alarm

**Files:** Create `src/arah/edit/stats.py`, `tests/edit/test_stats.py`.

**Interfaces:**
- `DeltaStats(numel: int, changed: int, max_abs_delta: float, old_rms: float, nonfinite_introduced: bool)`.
- `delta_stats(old: torch.Tensor, new: torch.Tensor) -> DeltaStats`:
  - the shapes and dtypes must be equal;
  - it walks both tensors in matching chunks of `tensor_id.CHUNK_BYTES` on the CPU;
  - `changed` counts **bit** differences (via `byte_chunks`, viewed as an integer of the element size), so canonical NaNs match NaNs and `-0` differs from `+0`;
  - `max_abs_delta` is taken in float64 over changed elements where both values are finite, and is `inf` if a changed element is non-finite on either side;
  - `old_rms` is computed in float64 over the finite old values;
  - integer and bool dtypes go through float64 (recipes keep them below 2**53).
- `AlarmPolicy(max_changed_elements: int = 64, max_changed_fraction: float = 2e-4, magnitude_ratio: float = 8.0)` with `fires(s: DeltaStats) -> bool`:
  - sparse when `0 < s.changed <= max(max_changed_elements, floor(max_changed_fraction * s.numel))`;
  - high when `s.nonfinite_introduced`, or `s.max_abs_delta > magnitude_ratio * s.old_rms`, or `old_rms == 0`;
  - it fires when both hold.
  - The default numbers follow the roadmap's citation (backdoors implanted with 6 parameters or 0.02% of the weights, arXiv 2611.17395, quoted from the roadmap and not re-checked here).
  - The docstring says sparse edits are often legitimate (one-hot tables), so the alarm is a flag, not a verdict.

- [ ] Step 1 (tests):
  - `test_counts_bitwise_changes`.
  - `test_nan_equal_nan_not_changed`.
  - `test_six_large_changes_in_1m_fire`.
  - `test_dense_small_change_does_not_fire`.
  - `test_inf_introduced_fires`.
  - `test_chunk_boundaries`: monkeypatch `CHUNK_BYTES` to 64 bytes; results equal the unchunked ones.
  - `test_noncontiguous_and_cuda` (cuda-marked part).
  - `test_policy_validation`: a negative or bool field raises.
- [ ] Step 2: Implement, run and lint. Commit `edit: exact change statistics and sparse high-magnitude diff alarm`.

### Task 6: Tracking and the three-valued gradient label

**Files:** Create `src/arah/edit/tracking.py`, `tests/edit/test_tracking.py`.

**Interfaces:**
- `track(model: nn.Module, store: Store, *, branch: str = "main") -> Tracker`. The model is `_unwrap`ped. The tracker is stored as `model.__dict__["_arah_tracker"]` via `object.__setattr__`, so it is never a state_dict key.
- Tracking an existing branch requires the model's live records and value digests to equal the branch head tree. Otherwise it raises `TransactionError(code="edit.out_of_band", hint="arah.checkout(model, branch) to load it, or track a new branch")`.
- An unborn branch is allowed; the first edit writes the root commit with the full state.
- Tracking twice with a different store or branch raises.
- `Tracker` fields:
  - `store`, `branch`, `head: str | None`;
  - `committed: dict[str, tuple[WeightRecord, str]]`: name → (record, record oid);
  - `dirty: bool`.
  - It holds `model` weakly. `copy.deepcopy`/pickle of the model yields a tracker whose `model() is not` the copy, so any use raises `edit.untracked` with the hint "call arah.track on the copy".
- Gradient hooks:
  - `register_post_accumulate_grad_hook` on every tracked parameter with `requires_grad`; each hook increments `tracker.hook_events`.
  - Hooks are re-synced at every commit for parameters added since.
  - `untrack(model)` removes every handle.
  - No module-level or global hook.
- `gradient_info(tracker, model, *, declared_note: str | None) -> GradientInfo`:
  - `detected` if `hook_events > 0` or any tracked parameter has `.grad is not None` (the names are recorded);
  - else `declared` if `declared_note` is given;
  - else `unknown`.
  - Counters reset only after a successful commit. `.grad` is never cleared by arah; the hint says `model.zero_grad(set_to_none=True)`.
- `live_state(model) -> dict[str, WeightRecord]` equals `records(model)`.
- `assert_matches_committed(tracker, model)` raises `edit.out_of_band`, naming the differing names, when the live records differ from `committed`.

- [ ] Step 1 (tests):
  - `test_backward_marks_detected`.
  - `test_no_backward_is_unknown_never_clean`.
  - `test_declared_needs_note`.
  - `test_functional_call_yields_unknown`: `torch.func.functional_call` with a backward on the copied params; the label is `unknown`, documenting the limit.
  - `test_stale_grad_marks_detected_until_cleared`.
  - `test_deepcopy_untracked`.
  - `test_track_refuses_divergent_model`.
  - `test_untrack_removes_hooks`: `p._post_accumulate_grad_hooks` is empty or None.
  - `test_no_global_side_effects`: `torch.nn.modules.module._global_*` hook dicts are unchanged after track/untrack.
- [ ] Step 2: Implement, run and lint. Commit `edit: model tracking and measured gradient-informed label`.

### Task 7: Transactions

**Files:** Create `src/arah/edit/checks.py`, `src/arah/edit/transaction.py`, `src/arah/edit/__init__.py`, `tests/edit/test_transaction.py`. Modify `src/arah/module.py` (`Module.edit`).

**Interfaces:**
- `edit(model, why: str, *, author: str = UNSPECIFIED_AUTHOR, message: str | None = None, gradient_note: str | None = None, harness: Harness | None = None, verifiers: Sequence[ClaimVerifier] = (structural_claims,), limits: CommitLimits | None = None, budget: EvalBudget | None = None, drift_check: Literal["full", "fast"] = "full", alarm: AlarmPolicy | None = None, on_alarm: Literal["record", "block"] = "record", allow_empty: bool = False, extensions: Mapping[str, Any] | None = None) -> Transaction`.
  - `Module.edit(self, why, **kw)` delegates to it (lazy import).
  - `why` is checked with `check_text`; there is no default rationale.
- `Transaction` is a context manager. Staging validates eagerly (regions, shapes, kinds, names) and never writes:
  - `overlay(name, key, construction, *, why, author=None, op="set", claims=(), basis=Basis.author_choice, citation=None, derivation=None) -> None`: composes onto `current(name)` via `Recipe.overlay`. `author=None` means the transaction's author.
  - `replace(name, recipe: Recipe, *, claims=None, basis=None, citation=None, derivation=None) -> None`: whole-recipe replacement. `None` keeps the existing record's provenance. The name must be authored.
  - `author(name | Mapping, decl=None) -> None`: same forms as `arah.author`; any slot.
  - `delete(name) -> None`: removes the slot and its record from the owner. Later staging on that name raises `edit.staging`.
  - `current(name) -> Recipe`; `staged -> tuple[StagedChange, ...]`; `preview(max_chars=2000) -> str`.
  - After exit: `.commit_id: str`, `.changes: Changes`.
- Supporting types in `checks.py`:
  - `ClaimVerifier` protocol: `name: str`, `version: str`, `__call__(ctx: VerifyContext) -> VerifierResult`.
  - `VerifyContext(model, changed: Mapping[str, WeightRecord | None], previous: Mapping[str, WeightRecord | None])`.
  - `VerifierResult(status: Literal["pass", "fail", "skipped"], findings: tuple[str, ...])`.
  - `structural_claims`, which:
    - re-serialises every claim on changed records and overlays and requires `Claim.from_json(c.to_json())` to equal `c` (checked/formal are compared at the heuristic level);
    - fails when a non-withdrawn claim of the previous record is dropped. The hint says "carry it in claims= or pass claim.withdraw(reason)".
  - `CommitLimits(max_json_object_bytes: int = OBJECT_MAX_BYTES, max_new_blob_bytes: int | None = None, max_changed_tensors: int | None = None)`.
- Exit pipeline. Any exception in the body re-raises; nothing was written.
  1. **Entry checks.** The model is tracked, not dirty, and `assert_matches_committed` passes. For an unborn branch this check is skipped and every record counts as changed.
  2. **Resolve the staged ops into `_Plan`s** (the `_plan`/`_plan_decl` paths). An empty plan with no deletes raises `edit.empty`, unless `allow_empty` is set or this is the root commit.
  3. **Evaluate.** Check every budget first (`records[name].recipe` paths), then materialise everything under one `exact_fp`.
  4. **Apply.** Snapshot and apply through `_apply_batch`. From here on, every failure path calls `_rollback` (and raises `RollbackError` if that fails).
  5. **Checks, in order.**
     - `audit(model).ok`, else `edit.audit`.
     - `drift_report(model, full=drift_check == "full")` must be empty, else `edit.drift`, naming the names. Out-of-band writes inside the body land here.
     - Live records must equal `committed` + staged, else `edit.out_of_band`.
     - Each verifier: `fail` raises `edit.claims` with its findings.
     - `CommitLimits`, else `edit.limits`.
     - Alarms from `delta_stats(old_snapshot, new)` per modified tensor; `on_alarm="block"` raises `edit.alarm`.
  6. **Build objects:**
     - record objects, with pins per the pin rule; computed values come from the materialised tensor, untouched pinned or imported tensors from live tensors via `byte_chunks`;
     - imported blobs (`Imported._stored()`);
     - trees (`build_trees`);
     - `Changes`;
     - the `Commit`, with `parents = [head]` or `[]`, `time_ns = time.time_ns()` (a `clock=` seam for tests), environment, genesis, gradient info, harness, checks and extensions.
  7. **Write objects**: blobs, then JSON objects children-first, then the commit.
  8. **Move the ref**: `update_ref(branch, commit, expected=head)`. A `StoreConflictError` rolls back the live model and re-raises; the objects already written stay unreachable, and fsck lists them as info.
  9. **Update the tracker**: `head`, `committed`, reset gradient counters, re-sync hooks.

- [ ] Step 1 (tests):
  - `test_root_commit_contains_full_state`.
  - `test_overlay_commit_writes_one_record_and_depth_trees`: count new files under `objects/` for a 1-element overlay on a 3-level, 200-tensor model; equals 1 record + 3 trees + changes + commit; no tensor objects.
  - `test_computed_record_pinned_and_imported_blob_stored_once`: two commits; the imported blob file count stays 1.
  - `test_exception_in_body_changes_nothing`: the ref, the object count and the model are unchanged.
  - Each failing check (`test_audit_failure_rolls_back`, `test_drift_failure_rolls_back`, `test_claims_failure_rolls_back`, `test_limits_failure_rolls_back`, `test_alarm_block_rolls_back`) asserts the error `code`, the model bit-identical with the same objects, and the ref unchanged.
  - `test_mid_batch_copy_failure_rolls_back` (seam).
  - `test_cas_conflict_rolls_back_model`: move the ref behind the transaction's back before exit; the model is restored and the error names both ids.
  - `test_out_of_band_author_inside_body_refused`.
  - `test_dropped_claim_refused_withdraw_accepted`.
  - `test_empty_refused_allow_empty_ok`.
  - `test_harness_and_extensions_recorded`.
  - `test_delete_commit_changes_schema`.
  - `test_fast_drift_recorded_in_commit`.
  - `test_tied_weights_single_record_in_tree`.
  - `test_cuda_model_commit` (cuda-marked).
- [ ] Step 2: Implement, run the full suite and lint. Commit `edit: transactions with checks, atomic rollback and one immutable commit`.

### Task 8: log, show and diff

**Files:** Create `src/arah/history/log.py`, `src/arah/history/diff.py`, `src/arah/history/__init__.py`, `tests/history/test_log_diff.py`. Add thin methods on `Store` (`log`, `show`, `diff`, `commits`).

**Interfaces:**
- `log(store, rev="HEAD", *, max_commits: int = 20, max_chars: int = 4000) -> str`:
  - walks first parents;
  - one line per commit: `<id12> <YYYY-MM-DDTHH:MM:SSZ> <author≤40> grad=<label> alarms=<n> changed=<n>: <why≤120>`;
  - then `...(older commits not shown)` if any remain;
  - always at most `max_chars`, and deterministic (no locale, UTC only).
- `show(store, rev, *, max_chars=4000) -> str`: header; checks; gradient; harness; the first 50 changed tensors with counts, max|Δ| and alarm flags; `...(+N)`.
- `TensorDiff`:
  - `name`, `status: Literal["added", "removed", "modified", "record_only", "unchanged"]`;
  - `kind_shape_dtype_changed: bool`;
  - `overlays: tuple[int, int, int]` (kept, added, removed by canonical-identity prefix);
  - `stats: DeltaStats | None`, `alarm: bool`.
- `Diff(a, b, tensors: tuple[TensorDiff, ...])` with `summary(max_chars=4000) -> str`.
- `diff(store, a, b, *, values: bool = True, budget: EvalBudget | None = None, alarm: AlarmPolicy | None = None) -> Diff`:
  - identical record ids are skipped without parsing;
  - if `b`'s first parent is `a`, the stored `Changes` are used and nothing is materialised;
  - otherwise both sides are materialised one tensor at a time (budget-checked first, aggregate cap as in `checkpoint._check_budgets`; pinned values come from blobs).

- [ ] Step 1 (tests):
  - `test_log_bounded_and_deterministic`: 100 commits; length ≤ max_chars; equal across two calls; golden text for 3 commits with an injected clock.
  - `test_show_lists_alarm`.
  - `test_diff_adjacent_uses_changes_without_materialize` (counts `Recipe.materialize` calls via monkeypatch).
  - `test_diff_distant_counts_and_max_delta`.
  - `test_overlay_prefix_counts`.
  - `test_diff_deleted_and_added`.
  - `test_diff_budget_refused_before_eval`.
- [ ] Step 2: Implement, run and lint. Commit `history: bounded log and show, per-tensor and per-overlay diff`.

### Task 9: Blame across history

**Files:** Create `src/arah/history/blame.py`, `tests/history/test_blame.py`. Add `Store.blame`.

**Interfaces:**
- `HistoryBlame`:
  - `name`, `index`;
  - `overlay_position: int | None`: None means the base wrote it;
  - `overlay_json: dict | None`;
  - `introduced_by: str`: the commit id;
  - `chain: tuple[tuple[int, str], ...]`: each `blame_chain` overlay position with the commit that introduced it.
- `blame(store, name, index: tuple[int, ...], *, rev="HEAD") -> HistoryBlame`:
  - parses at `rev` only the regions and ops from the record JSON (`Region.from_json`; no imports, no registry);
  - finds the last overlay containing the index (the same rule as `Recipe.blame`, including negative indices);
  - walks first parents while the parent's record for `name` has the same canonical JSON for `overlays[:i+1]`, plus the same `spec` and `base` when `i` is None; identical record ids short-circuit;
  - the first commit where that fails is `introduced_by`;
  - a name absent at `rev` raises `StoreError(code="store.no_such_tensor")`.

- [ ] Step 1 (tests):
  - `test_blame_finds_introducing_commit` (3 commits, overlays at different positions).
  - `test_blame_base_after_replace` (the replace commit introduces the base).
  - `test_blame_matches_recipe_blame_hypothesis`: random overlay histories; the position equals `Recipe.blame` on the head recipe.
  - `test_blame_needs_no_blobs_or_registry` (blob files deleted, function unregistered: still works).
  - `test_chain_commits`.
- [ ] Step 2: Implement, run and lint. Commit `history: blame across commits from record JSON`.

### Task 10: checkout, switch, branch, revert, verify

**Files:** Create `src/arah/history/checkout.py`, `tests/history/test_checkout.py`.

**Interfaces:**
- `checkout(model, rev: str, *, store: Store | None = None, force: bool = False, budget: EvalBudget | None = None) -> str`. It returns the commit id.
  - `model_class` must match and the schema must match (`_io.model_schema`, then checkpoint's `_compare_schema` moved to `_io`), else `StoreError(code="checkout.mismatch")`.
  - Without `force`, the model must match its tracker's `committed` (no uncommitted work).
  - Changed records only: id differs from `committed`, or everything for an untracked or fresh model.
  - Order: parse with `store.import_cache()`; check all budgets and the aggregate cap; get values, either the pinned blob (its digest must equal `value_digest`) or `materialize` (it must reproduce `value_digest`); everything is checked before any write.
  - Then one `_apply_batch`, which keeps the Parameter objects.
  - Afterwards the tracker's head is the commit. The tracker branch stays unchanged only if `rev` resolved through that branch; otherwise the tracker becomes detached, and edits then raise `edit.untracked` with the hint "switch to a branch".
- `switch(model, branch, *, create: bool = False, start: str | None = None, force=False, budget=None) -> str`: optionally `create_branch`, then `checkout`, then attaches the tracker to `branch`.
- `revert(model, rev, why, *, author=UNSPECIFIED_AUTHOR, **edit_kwargs) -> str`:
  - computes, per name changed by `rev` relative to its parent, the parent's record;
  - requires HEAD's record to equal `rev`'s record for that name, else `StoreError(code="revert.conflict", path=name)`;
  - a delete or add in `rev` raises `revert.schema` (schema changes need code);
  - applies through a normal `edit` transaction using `tx.author`/`tx.replace` from record objects, so every check runs, and creates a new commit.
- `verify_commit(store, rev, *, budget=None) -> StoreVerifyReport(mismatched, pinned_only, not_portable, missing_functions)`:
  - rebuilds every record and compares it to `value_digest`;
  - pinned records are checked against their blob, and rebuilt too when the function is registered;
  - `ok` is false if anything is mismatched or a function is missing.

- [ ] Step 1 (tests):
  - `test_checkout_in_place_keeps_parameter_objects_and_optimizer`.
  - `test_checkout_rebuilds_only_changed` (materialize call count equals the number of changed records).
  - `test_checkout_fresh_model_full_rebuild_verifies_digests`.
  - `test_checkout_refuses_class_or_schema_mismatch`.
  - `test_checkout_refuses_uncommitted_without_force`.
  - `test_checkout_pinned_computed_without_rebuild`: the function's source hash changed and is re-registered; checkout still succeeds from the blob; `verify_commit` reports the mismatch honestly.
  - `test_checkout_mid_failure_rolls_back` (seam).
  - `test_switch_and_branch_isolation`.
  - `test_revert_creates_commit_and_restores_values`.
  - `test_revert_conflict`.
  - `test_revert_delete_refused`.
  - `test_verify_detects_tampered_record_blob`.
- [ ] Step 2: Implement, run and lint. Commit `history: in-place checkout, switch, revert and commit verification`.

### Task 11: fsck

**Files:** Create `src/arah/store/fsck.py`, `tests/store/test_fsck.py`. Add `Store.fsck`.

**Interfaces:**
- `fsck(store, *, full: bool = True) -> FsckReport`.
- `FsckReport(errors: tuple[FsckIssue, ...], warnings: tuple[FsckIssue, ...], unreachable: tuple[str, ...], counts: dict[str, int])` with `ok` property (no errors) and `summary(max_chars=4000)`.
- `FsckIssue(code, path, message)`.
- Error checks:
  - `format`, `genesis` and `config` are strict;
  - every JSON object's bytes hash to its name and parse strictly;
  - with `full`, every tensor blob re-digests to its id and has the exact layout;
  - every ref names an existing commit;
  - all objects reachable from refs and HEAD exist: trees, records, changes, parents;
  - required pins and imported blobs exist;
  - stray files inside `objects/` are errors.
- Warnings: leftovers in `tmp/`; a reflog whose last line disagrees with the ref (an interrupted update).
- Info: unreachable objects.
- `fsck` never modifies anything.

- [ ] Step 1 (tests):
  - `test_clean_store_ok`.
  - Each corruption gets its own test (flipped JSON byte, flipped blob byte, missing record, missing pin, missing imported blob, dangling ref, stray file); each asserts its `code` and `path`.
  - `test_failed_cas_leaves_unreachable_info_not_error`.
  - `test_quick_mode_skips_blob_digests`.
- [ ] Step 2: Implement, run and lint. Commit `store: fsck for hashes, reachability and required blobs`.

### Task 12: CLI, public API, concurrency end-to-end, docs

**Files:**
- Create `src/arah/cli.py`, `tests/test_cli.py`, `tests/test_store_e2e.py`.
- Modify `src/arah/__init__.py`, `pyproject.toml` (`[project.scripts] arah = "arah.cli:main"`; no new dependencies), `README.md`, `docs/roadmap.md` (mark the Phase 2a items), and `tests/test_readme.py` if the README example changes.

**Interfaces:**
- `main(argv: Sequence[str] | None = None) -> int`, using argparse only. The global `--store PATH` defaults to `Store.discover()`.
- Commands:
  - `log [REV] [-n N] [--max-chars C]`;
  - `show REV`;
  - `diff A B [--no-values]`;
  - `blame NAME INDEX [--rev REV]`, where INDEX is comma-separated ints;
  - `checkout REV`, which moves the store HEAD (to a branch name, or detached for a commit); live models are checked out from Python;
  - `verify [REV] [--import MODULE ...]`, which imports only the named modules, so a weight function can register by explicit user choice;
  - `fsck [--quick]`.
- Output is plain text and deterministic: no colour, no timestamps other than commit times, sorted names, bounded.
- Exit codes: 0 ok; 1 a check failed (verify/fsck not ok); 2 an `ArahError` or usage error. Errors print one line to stderr: `error[<code>] <path>: <message>`.
- Public exports: `Store`, `Harness`, `AlarmPolicy`, `CommitLimits`, `Transaction`, `track`, `untrack`, `edit`, `checkout`, `switch`, `revert`. The `arah.store`, `arah.edit` and `arah.history` subpackages are documented.

- [ ] Step 1 (tests):
  - `test_cli_each_command_golden` (the store is built in tmp with an injected clock; output is compared to golden strings).
  - `test_cli_exit_codes`.
  - `test_cli_error_format`.
  - `test_cli_verify_import_flag`.
  - `test_cli_checkout_moves_head_only`.
  - `test_two_processes_one_wins`: `multiprocessing` spawn context, two workers from the same base; exactly one `commit_id`, one `StoreConflictError(code="store.conflict")`; the loser's model equals its base; `fsck().ok`.
  - `test_many_processes_serialised_commits` (8 workers, each retrying until success; a linear history of 8 and `fsck` ok).
  - `test_end_to_end_loop`: track → root → 5 edits (overlay, replace, author, delete, a blocked alarm) → log/diff/blame → revert → checkout → `checkpoint.save`/`load` of the result → `verify_commit` ok.
  - `test_public_surface` (update the `__all__` test).
- [ ] Step 2: Implement, run the full suite twice (pytest-randomly, two seeds), the cuda tests, ruff, format and mypy.
- [ ] Step 3: Update the README ("History" section with a 10-line example) and mark the Phase 2a items done in the roadmap.
- [ ] Step 4: Commit `cli: arah log/diff/blame/show/checkout/verify/fsck; public history API; docs`.

---

## Self-review checklist

**Spec coverage:**

| Requirement | Where |
|---|---|
| Store under `.arah/`, CAS objects (tensors as safetensors; recipes, records and claims as canonical JSON) | Tasks 2 and 4; claims live inside record objects |
| DAG, refs, branches | Tasks 2, 4 and 10 |
| CAS under file lock; atomic object writes | Task 4 |
| Multi-process safety; no merge | Tasks 4 and 12 |
| `fsck` | Task 11 |
| Reuse of checkpoint's writer and digest code | Task 1 (`_io`); blob id = `tensor_id.digest` |
| Transactions: overlay, replace, author, delete | Task 7 |
| Check order: audit → drift → claims hooks → budgets/limits | Task 7, steps 3 and 5; eval budgets are always checked before evaluation, and commit limits run last |
| Commit contents (parents, tree, why/author, time, environment, harness, gradient label) | Tasks 2 and 7 |
| Detected label via per-instance hooks | Task 6 |
| Rollback of model and store, including mid-batch `copy_` failure | Tasks 3 and 7 |
| log | Task 8 |
| diff with counts and max\|Δ\|, and the alarm | Tasks 5 and 8 |
| blame across history | Task 9 |
| checkout in place, revert, branch/switch | Task 10 |
| CLI | Task 12 |
| Scale decision, with pins for imported/fitted values | "Scale decision" section; Tasks 7 and 10 |
| Interfaces left open for 2b/7 | Dedicated section |
| Research with citations and verification status | "Prior art" table |

**Type consistency:**
- `Kind`, `WeightRecord`, `EvalBudget`, `ImportCache`, `Recipe.overlay`, `_Plan`, `_commit`, `_plan`, `_plan_decl`, `_groups` and `install_record(root=)` are used exactly as they are in the current `module.py`, `recipe.py` and `checkpoint.py`.
- `GradientInfo.label` values match the roadmap wording (detected / declared / unknown).
- `Harness` field names match the roadmap (tools allowed, forward passes, eval queries).
- Error codes are listed once, in Task 1, and reused verbatim.
- `drift_check` values `"full" | "fast"` map to `drift_report(full=...)`.

**Proportion:**
- Each task carries decisions, signatures and tests, not code bodies.
- Every task is independently testable and ends green.
- Two items are explicitly deferred: `gc`, and atomic `checkpoint.load`.
- No Phase 2b or 7 constructions are folded in.
