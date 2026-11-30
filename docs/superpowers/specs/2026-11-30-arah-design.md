# arah — design

**Date:** 2026-11-30 · **Status:** awaiting approval

## 1. Intent

PyTorch made *training* AI a solved engineering problem: you declare a model, and a loop
of data, loss and gradient descent fills its weights. `arah` is the equivalent toolkit
for a different way of making models. **The weights are written, not trained.** An LLM
agent, a person or a mathematical derivation decides what each weight is and why.

Today every project that does this rebuilds the same scaffolding by hand. The
`../medicine` AegisNet work, for example, hand-rolls hashing, provenance tables,
checkpoints, random/shuffled controls and theorem specs. Doing it by hand produces
predictable failures, all present in that code today:

- A docstring claims "exact δ/3 optimal projection", but the code clamps the step and
  moves one edge. The claim and the computation have drifted apart, and nothing checks
  them.
- Constants such as `25.0` are written into weights with no recorded reason.
- `load_state_dict(strict=False)` quietly skips missing weights.
- Proven, approximate and speculative parts sit side by side with no label.
- Hashes cast every tensor to float64, so a float32 and a float64 checkpoint can hash
  alike.

`arah` makes the correct way the easy way, so that a written-weight model is
**reproducible, auditable and honest by construction**. AegisNet will be rebuilt on it
later, as its first serious user.

### What makes it different

The training loop is replaced by an **authoring loop**:

```
inspect → propose edit (with reason + claims) → check contracts → evaluate vs controls → commit | reject
```

Every step of that loop is a first-class, recorded object. A model's history becomes a
DAG of weight commits that can be inspected, diffed, blamed and reverted, much like a
git history.

## 2. Goals, non-goals, anti-goals

**Goals**

1. A drop-in layer on PyTorch. Every `arah` model is a normal `torch.nn.Module`
   with real `nn.Parameter`s and working autograd, so CUDA, `torch.compile` and
   export keep working.
2. **Weights as programs.** Every parameter is produced by a deterministic,
   serializable *recipe* built from a small algebra of named constructions (identity,
   one-hot, rotation, block, Kronecker, DFT, `from_function`, a short literal, …).
   This is the authoring surface for LLMs: they write small structured statements,
   never thousand-number dumps. This matches how LLMs actually write weights:
   LLM-written networks are about 93% zeros, and most of the remaining values are
   small integers or powers of two ([arXiv 2611.16981](https://arxiv.org/abs/2611.16981)).
   Given a free choice, LLMs build sparse associative tables
   ([arXiv 2611.22055](https://arxiv.org/abs/2611.22055)). Having the LLM write a
   program that builds the weights makes exactness certifiable
   ([Spec2Weights, arXiv 2611.34711](https://arxiv.org/abs/2611.34711)).
   *Correction, 2026-11-30:* an earlier draft claimed that LLMs "lose count writing
   long matrices". No primary source we checked supports that claim, so it has been
   removed.
3. **Region-level provenance.** A parameter is a base construction plus ordered
   overlays on sub-regions (rows, columns, slices, masks). Each overlay carries an
   author, a reason and claims. `blame(param, index)` answers "which edit set this
   weight, and why".
4. **Claims with a status ladder**, modelled on `../solved`'s vocabulary:
   - `speculative`: an idea, no evidence;
   - `heuristic`: a reasoned choice, rationale only;
   - `checked`: passes a registered independent oracle or property test;
   - `formal`: linked to a proof-assistant declaration whose axiom check passes;
   - `withdrawn`: kept for traceability, no longer asserted.

   Every claim also says whether the computation is `exact`, `approximate` (with a
   stated error bound) or `empirical`. Status can only be **raised by evidence the
   tool itself verifies**; an author asserting it is not enough. Every free numeric
   constant needs a recorded rationale, or the model will not commit.
5. **Edit transactions and a ledger.** `with model.edit("reason") as tx:` stages
   changes, runs the model's contracts, and on success writes an immutable,
   content-addressed commit (tensors by hash, recipe, diff, claims, check results,
   environment). Operations: `log`, `diff`, `blame`, `checkout`, `revert`, `branch`.
6. **Exact reproducibility.** `rebuild()` regenerates every tensor from recipes, and
   `verify()` proves the rebuilt bytes equal the stored hashes. Hashes cover dtype,
   shape, byte order and raw bytes. Checkpoints are safetensors plus a JSON manifest.
   Loading is always strict.
7. **Contracts.** Each module can declare checks:
   - shape and dtype specs;
   - invariances and equivariances under group actions;
   - identities against an *independent reference implementation*;
   - numerical-stability bounds.

   These run as property-based tests, with tolerances derived from dtype and
   condition number, not picked by hand.
8. **Honest evaluation.**
   - Built-in control models (random, shuffled, zeroed, per-construction ablation)
     are evaluated alongside the real model.
   - Registered datasets have roles (`dev`, `holdout`).
   - Holdout access goes through a guard that counts and logs every query. Results
     are reported as `adaptively reused` once the access budget is spent.
   - Every result is written to an experiment ledger, failures included.
9. **No silent training.** Any change to parameter values made outside a transaction
   (for example by an optimizer step) is detected as *drift*: saving refuses, and
   `verify()` fails. Gradients remain available as **diagnostics** for authors. An edit
   whose proposal used gradients is labelled `gradient-informed`, so a gradient-descent
   loop dressed up as edits is visible. There is a separate, explicitly opt-in pathway
   for trained variants. Its checkpoints are labelled `trained` and can never pass as
   authored.
10. **Imported weights are allowed and labelled.** `from_tensor(t, source=…)` pins an
    external tensor (for example a pretrained model being repaired) by hash. Its origin
    is recorded as `imported`, so "zero training" claims stay honest.

**Non-goals (for this design)**

- Our own model language or compiler (Tracr/ALTA style). It is planned as a recipe
  source in a later phase (§7), not as part of the core.
- An MCP server or agent service. That comes later, on top of the Python API and CLI.
- Any domain-specific (biomolecular) layers. Those belong in AegisNet, not in `arah`.

**Anti-goals: failure even if it works**

- A status label that the tool cannot back with evidence it checked itself.
- Any path where a weight value exists without a reproducible recipe or a pinned
  import.
- Silent fallbacks: `strict=False`, swallowed exceptions, defaulting a missing
  rationale.
- An API so ceremonial that a small experiment takes longer in `arah` than in raw
  PyTorch. A quick sketch must stay one call: `arah.weight(eye(4), why="identity
  pass-through")`.

## 3. Constraints

- Python ≥ 3.12; PyTorch ≥ 2.9. Minimal runtime dependencies: `torch`, `numpy`,
  `safetensors`. Dev dependencies: `pytest`, `hypothesis`, `ruff`, `mypy`.
- Managed with `uv`. Every Python run on this machine goes through a memory cap
  (owner rule).
- The core stays domain-agnostic and does not depend on `../solved`. Proof-assistant
  links go through a pluggable `TheoremSource` interface. `../solved` is the first
  adapter: it reads `catalogue.json` and the formalization registry, and checks that
  the named declaration exists, is complete and has an accepted axiom report.
- Repository: `git@github.com:Hazqeel09/arah.git`. Focused commits on verified
  milestones.

## 4. Approaches considered

1. **Layer on PyTorch (chosen).** Models stay `nn.Module`; `arah` adds recipes,
   provenance, transactions, contracts and evaluation discipline. It is useful
   immediately, AegisNet can adopt it gradually, and nothing is thrown away.
2. **Own model language and compiler.** The most principled option, but slow to reach
   real models and walled off from PyTorch. Kept as a later recipe source inside (1).
3. **Agent service first.** Ideal for LLM authors, but thin without a solid library.
   Kept as a later layer on (1).

The owner chose (1). (2) and (3) are folded in as later phases.

## 5. Shape of the system

```
arah/
  tensor_id      content hash (dtype, shape, endianness, bytes); canonical JSON
  recipe/        construction algebra; Recipe = base + ordered region overlays;
                 deterministic evaluate(); serialize/deserialize; registry of kinds
  claims/        Claim, status ladder, exactness, rationale; evidence objects;
                 promotion rules (who can raise what, with what evidence)
  module         arah.Module(nn.Module) + arah.weight(...) declaration; binds
                 nn.Parameter <-> Recipe; drift detection
  edit/          Transaction (stage, check, commit, abort); diff; blame
  store/         content-addressed object store + commit DAG under .arah/
                 (refs, branches, atomic writes, integrity check)
  contracts/     shape/dtype, invariance/equivariance, reference-identity,
                 stability checks; tolerance model; hypothesis strategies
  evaluate/      datasets with roles, holdout guard + budget, controls,
                 experiment ledger, effect-size reporting
  theorems/      TheoremSource protocol; solved adapter
  checkpoint     safetensors + manifest; strict load; rebuild-and-compare verify
  cli            arah log | diff | blame | verify | show | checkout
```

User-facing sketch:

```python
import arah
from arah.recipe import eye, one_hot, block

class Router(arah.Module):
    def __init__(self):
        super().__init__()
        self.proj = arah.weight(
            block([[eye(4), 0], [0, one_hot(4, 2)]]),
            why="route features 0-3 straight through; slot 4 reads token class 2",
            claims=[arah.exact("proj restricted to x[:4] is the identity")],
        )
    def forward(self, x): return x @ self.proj

m = Router()
with m.edit("strengthen class-2 read-out", author="claude") as tx:
    tx.overlay("proj", (slice(4, 8), 2), arah.recipe.full(1.5),
               why="dev recall on class 2 was 0.61; scale chosen as …",
               claims=[arah.exact("proj[4:8, 2] reads token class 2 at scale 1.5")])
arah.log(m); arah.blame(m, "proj", (5, 2)); arah.verify(m)
```

## 6. Decided vs. left to the builder

**Decided:** option 1; the goals above; the status vocabulary; strict loading; recipes
as the only source of weight values (other than pinned imports); hashes over raw bytes
with the dtype; the ledger layout is content-addressed; the solved adapter is optional.

**Left to the builder:** exact module boundaries; the initial set of constructions
(the minimum is enough to express identity, permutation, one-hot, block, Kronecker,
diagonal, rotation, DFT, a bounded literal and `from_function` with a pinned source
hash); the region syntax; the tolerance-model details; CLI formatting; the object-store
file format.

## 6a. Resolved design decisions (from builder review)

Settled by the author unless marked *owner*.

1. **Evidence for `checked` cannot be gamed cheaply.** An oracle is a registered
   callable with a pinned source hash. It is accepted as evidence only if both of
   these hold:
   - *Independence:* while the oracle runs, `sys.monitoring` call tracing must show
     that it never calls the subject module's `forward` or any function defined in
     the subject's source file.
   - *Falsifiability:* arah applies seeded mutations to the subject's weights (sign
     flips, a scaled region, a permuted row) and requires the oracle comparison to
     fail on at least a stated fraction of them. An oracle that always passes is
     rejected.

   Claims are re-verified on every commit. A failing claim blocks the commit unless
   the edit withdraws or downgrades it.
2. **Recipes and values.**
   - Constructions are evaluated on CPU in float64, using only exact elementwise
     and indexing ops (no reductions that depend on BLAS), then cast to the target
     dtype.
   - The hash is taken of the cast bytes.
   - *Revised 2026-11-30, after the research review.* Float64 `sin`/`cos` in NumPy and
     PyTorch depend on the CPU: NumPy has used SVML on AVX-512 since 1.22, and PyTorch
     disclaims cross-platform reproducibility. Exact elementwise constructions are
     therefore bit-identical everywhere. Transcendental constructions (`givens`,
     `dft`) compute each distinct cos/sin value in pure Python, correctly rounded to
     float64 with exact decimal arithmetic, and so are bit-identical everywhere too.
   - `from_function` (`user_code`) carries no cross-machine guarantee, and the tool
     reports it as such.
   - Forward-pass kernels are not covered by any of these guarantees, and none is
     claimed for them.
   - `from_function` records the function's qualified name and a hash of its source
     text. Only functions that the user's own code has registered with
     `@weight_function` can be resolved. Loading never imports a module named in a
     file, and code is never stored in, or executed from, the ledger.
   - Overlays apply in order, later ones winning. Overlap is legal, and `diff` and
     `blame` report what is shadowed.
3. **Drift detection** uses each parameter's autograd version counter and
   `data_ptr`. This is O(#params tensors) and catches in-place optimizer steps. The
   full content hash on save, verify and commit is authoritative.
4. **Scale (owner): built to scale, tested on one GPU.**
   - Regions are slice and index based, never dense masks.
   - Hashing is streamed in chunks.
   - No metadata grows with the element count.
   - The test suite covers models that fit one machine (up to about 1B
     parameters). Sharded and FSDP editing is a later phase.
5. **`gradient-informed` is detected, not declared.** The module registers
   post-accumulate-grad hooks. If any backward pass reached the model's parameters
   since its last commit, or `.grad` was read, the next commit is labelled
   `gradient-informed`.
6. **Holdout guard.**
   - The budget lives in the store, keyed by the dataset's content hash, and is
     shared across all branches, checkouts and reverts of a project. The default is
     one access per holdout; it is configurable.
   - After the budget is spent, results are labelled `adaptively-reused`.
   - Deleting `.arah/` resets it locally. The guard is honest bookkeeping, not
     security, and the manifest records the store's genesis, so a reset is visible.
7. **Concurrency.** Ref updates use compare-and-swap under a file lock, and object
   writes are atomic (temp file + rename). Conflicting commits are rejected with a
   clear error. Multi-process use is supported. There is no merge in v1.
8. **Checkout and revert** copy values into the live parameters in place, under
   `no_grad`, so references held by optimizers and compiled graphs survive. Each
   commit records the module class's qualified name and a parameter schema (names,
   shapes, dtypes); a mismatch raises rather than reshaping.
9. **Evaluation interface.**
   - A metric is `metric(model, batch) -> Tensor[per-example]`, run over a registered
     dataset.
   - Controls: *random* matches each tensor's shape, dtype, mean and std (seeded);
     *shuffled* permutes each tensor's entries; *zeroed*; and *ablation* resets one
     construction or overlay to zero.
   - Effect size is a paired per-example difference, with a seeded bootstrap 95% CI.
10. **Exactness checks.**
    - `exact` claims are checked against the reference within a dtype-derived
      tolerance: k·eps·‖value‖, where k is a stated op count.
    - `approximate` claims must give an error bound, and the bound is checked.
    - `empirical` claims carry only a measured value plus the dataset hash.

## 7. Phases

1. **Core**: tensor_id, recipe algebra, claims, `arah.Module`, rebuild, checkpoint,
   drift detection.
2. **Authoring loop**: transactions, store and DAG, diff, blame, CLI.
3. **Contracts and evaluation**: contracts, tolerance model, controls, datasets,
   holdout guard, experiment ledger.
4. **Theorem links**: `TheoremSource` and the `../solved` adapter; `formal` promotion.
5. **Later (separate designs)**: program-to-weights compiler and algorithm unrolling
   as recipe sources; MCP agent server; migrating AegisNet onto `arah`.

Each phase ends with a full test suite (edge cases: empty and zero-size tensors,
mixed dtypes, non-contiguous and CUDA tensors, overlapping overlays, conflicting
concurrent commits, corrupted store objects, interrupted writes), lint and type
checks, and a commit.
