# arah Phase 1 (Core) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the core of `arah`. Every parameter of a PyTorch model is produced by a
serializable, deterministic recipe, carries claims and provenance, and survives a
self-verifying checkpoint round trip. Any out-of-band change to a weight is detected.

**Architecture:** A layer on `torch.nn`. Constructions are frozen dataclasses evaluated on
CPU in float64 and then cast. A `Recipe` is a base construction plus ordered region
overlays. `arah.Module` (and `arah.author` for plain `nn.Module`s) binds each
`nn.Parameter` or buffer to its recipe. Checkpoints are safetensors plus a canonical JSON
manifest, and they are verified by rebuilding every recipe.

**Tech Stack:** Python ≥3.12, torch ≥2.9 (developed on 2.15), safetensors ≥0.8, numpy ≥2.1;
dev: pytest 9, hypothesis 6, ruff, mypy (strict); uv; hatchling build backend.

**Spec:** `docs/superpowers/specs/2026-11-30-arah-design.md`. This plan covers phase 1
(§7.1), plus drift detection (§2 goal 9, §6a.3) and the claim data model (§2 goal 4).
Transactions, the store, contracts, evaluation and theorem links have their own later plans.

## Global Constraints

- Runtime dependencies are only `torch`, `numpy`, `safetensors`.
- Every Python, pytest or uv invocation runs memory-capped:
  `export PATH=<scratchpad>/capped-bin:$PATH;` (owner rule). Commands below write `uvr` for
  `uv run`, which must run under that PATH.
- No silent fallbacks: no `strict=False`, no bare `except`, no default rationale. Every
  error is a subclass of `arah.errors.ArahError` with an actionable message.
- Floats in manifests are serialized exactly, as `float.hex()` strings.
- Constructions evaluate on CPU in `torch.float64` using only exact elementwise and
  indexing ops. Transcendental constructions set `transcendental = True`.
- The digest is computed over (`"arah-tensor-v1"`, dtype name, shape, `"le"`) plus the raw
  bytes. Big-endian hosts raise `UnsupportedPlatformError`.
- Nothing proportional to element count is stored in metadata. Regions are slice/index
  based, and hashing is streamed in 16 MiB chunks.
- `ruff check`, `ruff format --check`, `mypy --strict src` and the full test suite stay
  green at every commit.
- Commit message trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Tied parameters** (one `Parameter` under two names, e.g. tied embeddings): save must
   succeed and store the tensor once, and load must restore the tie. Test in Task 9.
2. **`p.data.add_()` / `p.data = …`**: these bypass the autograd version counter, so the
   fast drift check misses them. The full check (the default for save and verify) must
   catch them. Test in Task 8.
3. **`model.to("cuda")` and `.to("cpu")`**: these are not drift, because the digest is
   device-independent. `model.half()` *is* drift, until `arah.cast` re-materializes.
   Test in Task 8.
4. **A checkpoint whose tensor bytes were edited while the manifest was left alone**, or
   the reverse: load must refuse, naming the parameter. Test in Task 9.
5. **Zero-size and non-contiguous tensors, and bf16/bool/complex dtypes** in digests and
   regions: they must hash and serialize without special cases leaking to users. Tests
   in Tasks 2 and 3.

## File Structure

```
pyproject.toml                 package metadata, deps, ruff/mypy/pytest config
.github/workflows/ci.yml       CPU CI: lint, type-check, tests
README.md                      what arah is, quickstart, status of phases
src/arah/__init__.py           public API re-exports, __version__
src/arah/errors.py             ArahError hierarchy
src/arah/_canonical.py         canonical JSON encode/decode (exact floats)
src/arah/tensor_id.py          digest(), TensorSpec
src/arah/region.py             Region (normalize, apply, shape, serialize)
src/arah/recipe/__init__.py    re-exports
src/arah/recipe/base.py        Construction base, registry, (de)serialization, arithmetic
src/arah/recipe/elementary.py  zeros, full, eye, diag, one_hot, permutation, literal
src/arah/recipe/composite.py   block, kron, givens, dft
src/arah/recipe/external.py    from_function, imported
src/arah/recipe/recipe.py      Overlay, Recipe, materialize
src/arah/claims.py             Status, Exactness, Claim, constructors
src/arah/module.py             weight(), buffer(), Module, author(), audit(), cast()
src/arah/drift.py              drift(), baseline bookkeeping
src/arah/checkpoint.py         save(), load(), verify(), manifest, environment
tests/…                        one test module per source module, plus tests/test_e2e.py
```

---

### Task 1: Project scaffold, errors, canonical JSON

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/arah/__init__.py`, `src/arah/errors.py`,
  `src/arah/_canonical.py`, `tests/test_canonical.py`, `.github/workflows/ci.yml`

**Interfaces:**
- Produces:
  - `ArahError(Exception)`, and the subclasses `RecipeError`, `RegionError`,
    `ClaimError`, `AuthoringError`, `DriftError`, `CheckpointError`,
    `UnsupportedPlatformError`.
  - `canonical_dumps(obj) -> str`. Sorted keys, no whitespace, UTF-8, `allow_nan=False`.
    Every Python `float` is encoded as `{"$f": float.hex(x)}`, which covers nan and inf.
    Tuples are encoded as lists.
  - `canonical_loads(s) -> Any`, the inverse.
  - `canonical_digest(obj) -> str`, the sha256 hex of `canonical_dumps(obj)`.

- [ ] **Step 1: Write `pyproject.toml`.**
  - Project `arah` 0.1.0, `requires-python=">=3.12"`.
  - Dependencies: `torch>=2.9`, `numpy>=2.1`, `safetensors>=0.8`.
  - Dependency group `dev`: pytest, hypothesis, ruff, mypy.
  - ruff rules `E,F,I,UP,B,SIM,RUF,PT`, line length 100.
  - mypy strict on `src`.
  - pytest `testpaths=["tests"]`, `-ra --strict-markers`, and a `cuda` marker.
- [ ] **Step 2:** `uv sync`, then check that `uvr python -c "import torch;print(torch.__version__)"` prints 2.15.x.
- [ ] **Step 3: Write `tests/test_canonical.py`.**
  - `test_float_exact_roundtrip`: a hypothesis test over `floats(allow_nan=True)`. Round
    tripping returns the same value bitwise, and nan stays nan.
  - `test_key_order_irrelevant`: `canonical_dumps({"b":1,"a":2}) == canonical_dumps({"a":2,"b":1})`.
  - `test_rejects_unknown_types`: a `set` or an `object()` raises `TypeError`.
  - `test_int_not_float`: `1` and `1.0` encode differently.
  - `test_reserved_key_collision`: a user dict with key `"$f"` raises `ValueError`.
- [ ] **Step 4:** Run it and watch it fail; implement; run it and watch it pass.
- [ ] **Step 5: Write the CI workflow.** It runs on ubuntu, Python 3.12 and 3.13, using
  `uv sync` with torch from `https://download.pytorch.org/whl/cpu` (via
  `[tool.uv.sources]` with an explicit CPU index restricted to the CI job's
  `UV_INDEX` env var). Steps: ruff check, ruff format --check, mypy, pytest.
- [ ] **Step 6:** Commit: `scaffold: package, error hierarchy, exact canonical JSON`.

### Task 2: Tensor digests

**Files:** Create `src/arah/tensor_id.py`, `tests/test_tensor_id.py`

**Interfaces:**
- Produces:
  - `digest(t: torch.Tensor) -> str`: 64-char hex.
  - `TensorSpec(shape: tuple[int, ...], dtype: torch.dtype)`: frozen, with
    `to_json()` and `from_json()`. The dtype is serialized by name
    (`"float32"`, `"bfloat16"`, …) through an explicit table. An unknown name raises.
  - `dtype_from_name(name: str) -> torch.dtype` and `dtype_name(dtype: torch.dtype) -> str`.

- [ ] **Step 1: Write the tests.**
  - `test_dtype_sensitive`: the same values in f32 and f64 give different digests.
  - `test_shape_sensitive`: `arange(6).reshape(2,3)` and `reshape(3,2)` differ.
  - `test_noncontiguous_equals_contiguous`: `t.T` equals `t.T.contiguous()`.
  - `test_zero_size`: shapes `(0,)` and `(0,3)` give different, stable digests.
  - `test_all_dtypes`: f16/bf16/f32/f64/i8/i16/i32/i64/u8/bool/complex64/complex128 all
    hash, and the results are stable for a fixed tensor. This includes golden digests
    for `torch.arange(4, dtype=torch.float32)` and `torch.tensor([True, False])`,
    computed once and pinned in the test.
  - `test_chunking_invariant`: monkeypatching the chunk size to 7 bytes gives the same
    digest.
  - `test_cuda_equals_cpu`: marked `cuda`; skipped when CUDA is unavailable.
  - `test_requires_grad_ignored`.
  - `test_big_endian_refused`: monkeypatch `sys.byteorder`.
- [ ] **Step 2:** Run it and watch it fail.
- [ ] **Step 3: Implement.**
  - Flatten with `t.detach().reshape(-1)`.
  - For each chunk of elements, run `.cpu().contiguous().view(torch.uint8).numpy()`
    and feed `memoryview` into sha256.
  - Quantized and sparse tensors are not supported: raise `RecipeError`.
- [ ] **Step 4:** Run it and watch it pass, then commit: `tensor_id: streamed dtype/shape-bound digests`.

### Task 3: Regions

**Files:** Create `src/arah/region.py`, `tests/test_region.py`

**Interfaces:**
- Produces:
  - `Region`: frozen. It holds a tuple of per-axis selectors, each `Slice(start, stop,
    step)` (normalized, nonnegative, step ≥ 1) or `Index(tuple[int, ...])` (sorted, unique).
  - `Region.parse(key, shape) -> Region` accepts `int`, `slice`, `Sequence[int]`,
    `Ellipsis`, or a tuple of those.
  - `.shape(base_shape) -> tuple[int, ...]`: integer axes are kept as size-1 axes, so
    overlays never change rank.
  - `.apply(t: torch.Tensor) -> tuple` returns an indexing tuple usable for in-place
    assignment.
  - `.to_json()` and `Region.from_json()`.
  - `.overlaps(other) -> bool` (exact, per axis).
  - `.contains(index: tuple[int, ...]) -> bool`.

- [ ] **Step 1: Write the tests.**
  - `test_negative_indices_normalized`.
  - `test_out_of_bounds_raises` (an `int` out of range, or an index list with out-of-range
    members). Slices clamp the way Python does.
  - `test_empty_slice_ok_zero_size_region`.
  - `test_duplicate_index_raises`: duplicates would make "last write wins" ambiguous.
  - `test_step_slices`.
  - `test_ellipsis_expands`.
  - `test_too_many_axes_raises`.
  - `test_overlaps_matches_bruteforce`: a hypothesis test on small shapes, comparing
    against an independent boolean-mask oracle built with numpy.
  - `test_json_roundtrip`.
  - `test_apply_assign_matches_numpy`.
  - `test_multiple_index_axes_are_outer_product`. Two `Index` axes select the cartesian
    block (applied with `np.ix_` semantics), not numpy's zipped fancy-indexing.
    Document this.
- [ ] **Step 2:** Run it and watch it fail.
- [ ] **Step 3: Implement.** Outer-product semantics are implemented by converting `Index`
  axes to `torch.tensor` index arrays broadcast with `ix_`-style reshapes.
- [ ] **Step 4:** Run it and watch it pass, then commit: `region: normalized, serializable, outer-product regions`.

### Task 4: Construction base and elementary constructions

**Files:** Create `src/arah/recipe/__init__.py`, `src/arah/recipe/base.py`,
`src/arah/recipe/elementary.py`, `tests/recipe/test_base.py`, `tests/recipe/test_elementary.py`

**Interfaces:**
- Produces, in `base.py`:
  - `class Construction` (abstract, frozen dataclass), with:
    - `kind: ClassVar[str]` and `transcendental: ClassVar[bool] = False`;
    - `shape(self, expected: tuple[int, ...] | None) -> tuple[int, ...]`, which raises
      `RecipeError` on a mismatch or when the shape cannot be inferred;
    - `evaluate(self, shape: tuple[int, ...]) -> torch.Tensor`, which returns a
      float64 CPU tensor;
    - `params(self) -> dict[str, Any]` (JSON-able);
    - `free_constants(self) -> tuple[float, ...]`;
    - `children(self) -> tuple[Construction, ...]`.
  - `register(cls)`, a decorator. A duplicate `kind` raises.
  - `to_json(c) -> dict` / `from_json(d) -> Construction`, as `{"kind":…, "params":…}`
    with children nested.
  - The arithmetic combinators `Scale(c, x)`, `Add(a, b)`, `Neg`, and `Transpose(x,
    dims)`, exposed through `__mul__`/`__rmul__` (a scalar only), `__add__`,
    `__sub__`, `__neg__` and `.T` (2-D only).
- Produces, in `elementary.py` (and every one of these is a `Construction`):
  - `zeros(shape=None)`;
  - `full(value, shape=None)`;
  - `eye(n, m=None, k=0)`;
  - `diag(values)`;
  - `one_hot(length, index)`, of shape `(length,)`;
  - `permutation(perm)`, where `P[i, perm[i]] = 1` and a non-permutation raises;
  - `literal(values)`: a nested list. Ragged input raises, and so does a value with more
    than `LITERAL_MAX_ELEMENTS = 4096` elements (rationale in the docstring: authored
    literals stay readable; anything larger should be a structured construction or
    `imported`).

- [ ] **Step 1: Write the tests.**
  - `test_elementary_match_numpy`: each construction matches an independent numpy
    reference (`np.eye`, `np.diag`, …) on hypothesis-drawn sizes 0–6.
  - `test_json_roundtrip_all`: a hypothesis strategy builds random expression trees from
    every registered kind; `from_json(to_json(c)) == c`, and the evaluated tensors are
    identical.
  - `test_shape_inference_errors`: `full(1.0)` with no shape raises; `eye(3)` with an
    expected shape of (4,4) raises.
  - `test_scalar_only_multiplication`: `eye(2) * eye(2)` raises `TypeError`.
  - `test_add_shape_mismatch_raises`.
  - `test_free_constants`: `(0.5 * eye(2) + full(1.5, (2,2))).free_constants() == (0.5, 1.5)`;
    the ints in `eye` are not free constants.
  - `test_unknown_kind_raises`, and `test_duplicate_register_raises`.
  - `test_evaluate_is_float64_cpu`.
  - `test_bool_and_nan_params_rejected`: `full(True)` raises; `full(nan)` is allowed
    and round-trips.
- [ ] **Step 2:** Run it and watch it fail.
- [ ] **Step 3: Implement.** Use `dataclass(frozen=True, eq=True)` with params as tuples,
  so constructions are hashable.
- [ ] **Step 4:** Run it and watch it pass, then commit: `recipe: construction algebra base and elementary constructions`.

### Task 5: Composite and external constructions

**Files:** Create `src/arah/recipe/composite.py`, `src/arah/recipe/external.py`,
`tests/recipe/test_composite.py`, `tests/recipe/test_external.py`, and a fixture module
`tests/recipe/_funcs.py`.

**Interfaces:**
- Produces:
  - `block(rows: Sequence[Sequence[Construction | int]])`. The literal `0` means a zero
    block whose shape is inferred from its row and column. Inconsistent heights or
    widths raise, and so does a row or column with no inferable size.
  - `kron(a, b)`: an exact elementwise outer product.
  - `givens(n, i, j, angle)`: `transcendental=True`, with `i != j` required.
  - `dft(n, part: Literal["real","imag"], norm: Literal["backward","ortho"])`:
    `transcendental=True`. Angles reduce `(j*k) % n` with exact integers before calling
    `torch.cos` and `torch.sin` on float64.
  - `from_function(fn, shape, **kwargs)`:
    - `fn` must be a module-level function, found by import (`module` + `qualname`, no
      `<locals>` and no lambda).
    - It records `source_sha256` (from `inspect.getsource`) and calls
      `fn(shape, **kwargs) -> Tensor`.
    - The result must be float64 with exactly that shape. Anything else raises.
    - On deserialization it re-imports the function and raises if the source hash
      differs.
    - kwargs must be canonical-JSON-able.
  - `imported(tensor, source: str)`:
    - It pins `digest(tensor)`, `TensorSpec` and `source`. The tensor is held in memory
      (detached, CPU, a clone).
    - Serialization stores only the digest, spec and source.
    - `from_json` needs a resolver: `from_json(d, resolve_import: Callable[[str], torch.Tensor] | None)`.
      With `None`, an imported node raises `RecipeError("needs tensor blob …")`.
    - `evaluate` returns the stored tensor cast to float64, which is exact for every
      float dtype up to f64 and for ints with magnitude below 2**53. Anything else
      raises.
    - The spec's dtype is kept for the final cast.

- [ ] **Step 1: Write the tests.**
  - `test_block_inferred_zeros`: the spec example,
    `block([[eye(4), 0], [0, one_hot(4,2)…]])`, using a 2-D one-hot via
    `literal` or `diag`, against `np.block`.
  - `test_block_inconsistent_raises`.
  - `test_kron_matches_numpy`.
  - `test_givens_orthogonal`: within 4·eps, and it equals an independent
    `math.cos`/`math.sin` reference built element by element.
  - `test_dft_matches_numpy_fft`: within 8·n·eps.
  - `test_dft_angle_reduction_exact`: for n=10^4, `dft` at entry (j,k) equals the
    `cos(2π((jk) mod n)/n)` reference.
  - `test_from_function_roundtrip_and_hash_guard`: monkeypatching the source text makes
    loading raise.
  - `test_from_function_rejects_lambda_and_closure`.
  - `test_from_function_wrong_dtype_or_shape_raises`.
  - `test_imported_requires_resolver`.
  - `test_imported_resolver_digest_mismatch_raises`.
  - `test_imported_int64_large_raises`.
  - `test_transcendental_flags`.
- [ ] **Step 2:** Run it and watch it fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run it and watch it pass, then commit: `recipe: block, kron, givens, dft, from_function, imported`.

### Task 6: Recipes and overlays

**Files:** Create `src/arah/recipe/recipe.py`, `tests/recipe/test_recipe.py`

**Interfaces:**
- Produces:
  - `Overlay(region: Region, construction: Construction, why: str, author: str)`, frozen.
    An empty or whitespace `why` or `author` raises `AuthoringError`.
  - `Recipe(spec: TensorSpec, base: Construction, why: str, author: str, overlays: tuple[Overlay, ...] = ())`,
    frozen. It provides:
    - `materialize() -> torch.Tensor`: evaluate the base at `spec.shape`, assign each
      overlay at `region.shape(spec.shape)` in order, then cast once to `spec.dtype`.
      The cast is the only rounding step after the float64 evaluation.
    - `with_overlay(o) -> Recipe`;
    - `to_json()` / `from_json(d, resolve_import=None)`;
    - `digest() -> str` (`canonical_digest(to_json())`);
    - `transcendental -> bool` (true if any node is);
    - `shadowed() -> list[tuple[int, int]]` (overlay pairs `(earlier, later)` that
      overlap);
    - `blame(index) -> Overlay | None` (`None` means the base).
  - A cast to an int or bool dtype requires every value to be exactly representable.
    Otherwise `RecipeError` is raised; nothing is rounded silently.

- [ ] **Step 1: Write the tests.**
  - `test_overlay_last_wins`.
  - `test_blame_matches_bruteforce`: hypothesis-drawn overlays checked against a
    per-element oracle.
  - `test_shadowed_reports_overlap`.
  - `test_materialize_deterministic_bytes`: two materializations have the same digest.
  - `test_bf16_cast_single_rounding`: base `full(1/3)` matches `torch.tensor(1/3, dtype=f64).to(bf16)`.
  - `test_int_cast_inexact_raises`.
  - `test_recipe_json_roundtrip_with_imported`.
  - `test_empty_why_raises`.
  - `test_zero_size_spec`.
- [ ] **Step 2:** Run it and watch it fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run it and watch it pass, then commit: `recipe: ordered overlays, blame, exact single-rounding materialize`.

### Task 7: Claims

**Files:** Create `src/arah/claims.py`, `tests/test_claims.py`

**Interfaces:**
- Produces:
  - `Status(StrEnum)`: `speculative`, `heuristic`, `checked`, `formal`, `withdrawn`.
  - `Exactness(StrEnum)`: `exact`, `approximate`, `empirical`.
  - `Claim`: frozen, with `statement: str`, `exactness: Exactness`,
    `status: Status`, `error_bound: float | None`, `evidence: tuple[dict, ...]`,
    `withdrawn_reason: str | None`.
  - The constructors `exact(statement)`, `approximate(statement, bound)` (bound finite
    and > 0, required) and `empirical(statement)`. All three start as `heuristic`.
    `speculative(statement, exactness)` is also provided.
  - `Claim.withdraw(reason) -> Claim`.
  - `to_json` / `from_json`.
  - Building a `Claim` with status `checked` or `formal` raises `ClaimError`, unless it
    comes from `Claim._from_verified(…, token)`, where `token` is a module-private
    sentinel reserved for phase-3/4 verifiers. `from_json` of a `checked` or `formal`
    claim yields `heuristic` and keeps the stored evidence under
    `"unverified_since_load"`. Status is never trusted from disk.

- [ ] **Step 1: Write the tests.**
  - `test_cannot_construct_checked`.
  - `test_loaded_checked_is_downgraded`.
  - `test_approximate_requires_positive_finite_bound`.
  - `test_withdraw_requires_reason_and_is_terminal`: withdrawing twice raises.
  - `test_json_roundtrip`.
  - `test_empty_statement_raises`.
- [ ] **Step 2:** Run it and watch it fail; implement; run it and watch it pass.
- [ ] **Step 3:** Commit: `claims: status ladder that cannot be self-promoted`.

### Task 8: `arah.Module`, `weight`, `buffer`, `author`, `audit`, drift, `cast`

**Files:** Create `src/arah/module.py`, `src/arah/drift.py`, `tests/test_module.py`, `tests/test_drift.py`

**Interfaces:**
- Consumes: `Recipe`, `TensorSpec`, `Claim`, `digest`.
- Produces:
  - `weight(source: Construction | Recipe, *, why: str, author: str = "unspecified", dtype=torch.float32, shape=None, claims: Sequence[Claim] = (), requires_grad=True) -> WeightDecl`.
    The `author` default is deliberate: a quick sketch stays one call, and `audit`
    lists unspecified authors.
  - `buffer(…) -> BufferDecl`, with the same signature minus `requires_grad`, plus
    `persistent=True`.
  - `class Module(nn.Module)`: assigning a `WeightDecl` or `BufferDecl` in `__setattr__`
    materializes it and registers it as a Parameter or buffer. Construction goes on the
    CPU; the user moves the module afterwards.
  - `author(module: nn.Module, name: str, decl: WeightDecl | BufferDecl) -> None`
    attaches a recipe to an existing parameter or buffer of any `nn.Module`. The shape
    must match, and the dtype comes from the existing tensor. It overwrites the values
    in place under `no_grad`.
  - The per-module record lives on the owning module as `_arah_records: dict[str,
    WeightRecord]`. `WeightRecord(recipe, claims, kind: Literal["parameter","buffer"],
    origin: Literal["authored","imported"], digest, version, data_ptr)`. The origin is
    `imported` if any node in the recipe is `imported`.
  - `records(model) -> dict[str, WeightRecord]`, keyed by fully qualified names. Tied
    tensors resolve to the first name, and their aliases are listed.
  - `audit(model) -> AuditReport`, with `.unauthored: list[str]` (persistent buffers
    and params with no record), `.unspecified_author`, `.free_constants: dict[str,
    tuple[float, ...]]`, `.transcendental`, `.non_finite`, `.origins`, and `.ok`
    (no unauthored entries).
  - `drift(model, *, full=True) -> list[str]`.
    - Fast path: unchanged `_version` and `data_ptr` means clean.
    - Otherwise, and always when `full=True`, recompute the digest.
    - A matching digest refreshes the baseline; a mismatch is reported.
    - A changed dtype is always drift.
  - `cast(model, dtype) -> None` rewrites the recipe dtype of every floating record and
    re-materializes in place, keeping devices.

- [ ] **Step 1: Write the tests.**
  - `test_spec_example_router`: the design doc's `Router`, in which `forward` works,
    gradients reach `proj`, and the record holds the recipe.
  - `test_plain_parameter_is_unauthored_in_audit`.
  - `test_author_on_nn_linear`.
  - `test_author_shape_mismatch_raises`.
  - `test_nested_modules_qualified_names`.
  - `test_tied_parameters_aliases`.
  - `test_optimizer_step_is_drift`: `SGD.step` is reported by both the fast and the full
    check.
  - `test_data_inplace_drift_caught_by_full_only`: `p.data.add_(1)` is caught by
    `full=True`. The test also asserts what the fast path does on the installed torch,
    so a torch behaviour change is noticed.
  - `test_device_move_not_drift`: marked `cuda`.
  - `test_half_is_drift_until_cast`.
  - `test_cast_rematerializes_single_rounding`.
  - `test_imported_origin`.
  - `test_redeclare_replaces_record`.
  - `test_deleting_attribute_removes_record`.
  - `test_state_dict_unchanged_by_arah`: the keys are identical to a plain
    `nn.Module` equivalent.
- [ ] **Step 2:** Run it and watch it fail.
- [ ] **Step 3: Implement.** Records are module-local, so `copy.deepcopy` and
  `state_dict` work. `__delattr__` removes the record.
- [ ] **Step 4:** Run it and watch it pass, then commit: `module: recipe-bound parameters, author/audit, drift detection, cast`.

### Task 9: Checkpoints

**Files:** Create `src/arah/checkpoint.py`, `tests/test_checkpoint.py`

**Interfaces:**
- Consumes: `records`, `audit`, `drift`, the Recipe/Claim JSON, `digest`.
- Produces:
  - `save(model, path: str | os.PathLike) -> Manifest`. It writes a directory holding
    `weights.safetensors` and `manifest.json`, atomically: build a temp directory, then
    `os.replace`. An existing target raises unless `overwrite=True`. Saving refuses on
    `audit` problems (unauthored entries) and on drift.
  - The manifest holds:
    - `format: "arah-checkpoint-v1"` and `arah_version`;
    - `model_class` (qualname) and `parameter_schema` (name → kind, shape, dtype,
      aliases);
    - `records` (name → recipe JSON, claims JSON, origin, digest);
    - `imports` (digest → tensor key);
    - `environment` (python, torch, numpy, safetensors versions, platform, byteorder);
    - `origin_summary`, which is `authored` only if every record is.

    Imported blobs are stored under `__arah_import__/<digest>`. Tied tensors are stored
    once.
  - `load(model, path) -> Manifest`. It is strict:
    - The class qualname, every name, kind, shape, dtype and alias set must match.
    - Every stored tensor's digest must equal the manifest's.
    - Every recipe is rebuilt from the manifest and its digest must equal the stored
      one.
    - Only then are values copied in place and records replaced.
    - On any failure nothing is mutated.
  - `verify(model) -> VerifyReport`, with `mismatched: list[str]`, `transcendental:
    list[str]` and `ok: bool`. It rebuilds every record and compares digests against
    the live tensors. A mismatch on a transcendental recipe carries the note
    `"platform libm/vector-math may differ; recipe is transcendental"`; it is still a
    failure.

- [ ] **Step 1: Write the tests.**
  - `test_roundtrip_bytes_identical`.
  - `test_load_into_fresh_model_replaces_recipes`.
  - `test_tampered_tensor_refused`: rewrite one tensor with safetensors, keeping the
    manifest; the parameter is named.
  - `test_tampered_manifest_recipe_refused`.
  - `test_schema_mismatch_refused_and_model_untouched`.
  - `test_save_refuses_drift`.
  - `test_save_refuses_unauthored`.
  - `test_tied_saved_once_and_restored`.
  - `test_imported_blob_roundtrip`.
  - `test_existing_dir_requires_overwrite`.
  - `test_interrupted_save_leaves_no_partial` (monkeypatch `os.replace` to raise).
  - `test_verify_detects_data_mutation`.
  - `test_loaded_claims_downgraded`.
  - `test_manifest_is_canonical_json`.
- [ ] **Step 2:** Run it and watch it fail; implement; run it and watch it pass.
- [ ] **Step 3:** Commit: `checkpoint: atomic, strict, self-verifying save/load`.

### Task 10: Public API, end-to-end test, README

**Files:** Modify `src/arah/__init__.py`; create `tests/test_e2e.py` and `README.md`

**Interfaces:**
- Produces: `arah.{Module, weight, buffer, author, audit, drift, cast, save, load, verify,
  exact, approximate, empirical, speculative, Claim, Status, Exactness, errors, recipe,
  __version__}`.

- [ ] **Step 1: Write `test_e2e.py`.**
  - `test_small_authored_mlp_end_to_end`: author a 2-layer XOR MLP entirely from
    recipes. The weights come from `literal`, with rationale.
  - The test checks, in order:
    1. it computes XOR exactly on all 4 inputs;
    2. `audit.ok`;
    3. save, then load into a fresh instance, then verify;
    4. an SGD step makes save refuse;
    5. reloading restores clean.
  - `test_public_api_surface`: `arah.__all__` matches the list above.
- [ ] **Step 2:** Run it and watch it fail, implement the exports, then run it and watch it pass.
- [ ] **Step 3: Write the README.** It covers the intent, the quickstart (the XOR
  example), the phase status table (phase 1 done; 2–4 planned), and a "What arah does
  not claim" section: rebuild determinism covers weights, not forward kernels; the
  holdout guard is bookkeeping, not security.
- [ ] **Step 4: Run the full gate:** `uvr ruff check . && uvr ruff format --check . && uvr mypy src && uvr pytest`.
  All must be green.
- [ ] **Step 5:** Commit: `api: public surface, end-to-end XOR test, README`.
