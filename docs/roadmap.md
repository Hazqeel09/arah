# arah roadmap

This roadmap is built from three studies done on 2026-11-30:

- an audit of a real written-weight research codebase that was built without a framework;
- a review of the 2024–2026 literature on weight-space programming, compilation, verification, adaptive evaluation, provenance and reproducibility;
- a study of a Lean-formalized mathematics catalogue and of current LLM architectures.

Each item below names the **failure it prevents** and the **evidence** behind it. Items marked
*beyond current practice* are things we found no existing tool doing.

Status legend: ✅ done · 🔨 in progress · ⬜ planned.

## Lineage, and what is actually new

- **Networks that write networks' weights are old.** Schmidhuber's 1991 *fast weight programmers* had a slow network learn to program another network's weights through outer products ([overview](https://people.idsia.ch/~juergen/fast-weight-programmer-1991-transformer.html)). Linear Transformers have been shown to be fast weight programmers ([Schlag, Irie & Schmidhuber 2021](https://arxiv.org/abs/2102.11174)). Compilers such as Tracr and ALTA write weights from programs. arah does not claim the idea.
- **What is new is the programmer and its accountability.** An LLM, a person or a mathematical derivation now writes the weights, through recipes that a human or tool can read. arah's contribution is the engineering that makes those weights trustworthy:
  - provenance down to the region of a weight;
  - claims the author cannot promote themselves;
  - bit-identical rebuilds;
  - detection of hidden training;
  - honest evaluation with controls;
  - theorem links that are actually checked.

  None of the systems above provides this layer.

## The whole picture: one loop, not a toolbox

Every phase below is one part of a single loop. Training has a fixed shape: data → loss → gradient → update, repeated for epochs. arah keeps that shape and replaces each piece:

| Training loop | arah loop | Where it lives |
|---|---|---|
| Random initialisation | **Written structure**: recipes, inherited donor parts, compiled programs, exact math | Phases 1, 5, 7 |
| Loss on a batch | **Contracts plus a three-tier evaluation**: practice, gate and a sealed holdout | Phases 3, 8 |
| Gradient | **Located feedback (Phase 8b).** Which region, unit or constant causes which failures, measured by forward-only attribution, ablation and probes, and written as fix-it errors the LLM can act on | Phases 3, 7, 8 |
| Optimizer step | **A proposed edit with a reason**: an overlay (set, add or mul), a transplant, growth, or a closed-form solve that arah computes and labels as *fitted* | Phases 2, 7 |
| Early stopping, regularisation, model selection | **Anytime-valid gates against matched-noise controls**, a capacity diagnosis, selection-deflated curves, and value-of-information stopping | Phases 3, 8, capacity |
| Loss curve | **Honest curves**: gate best-so-far against the control band, with sealed-holdout markers | Phase 8 |
| Checkpoint | **A self-verifying checkpoint that rebuilds from recipes**, with full provenance | Phase 1 |

Two notes on wording:

- **"Zero training needed"** means arah is built so that, almost always, no gradient-descent loop is needed. It does not mean arah forbids training or inference.
  - **Inference is the main instrument.** Forward passes are how arah checks which weights and numbers are right (Phase 8b), and they are metered rather than avoided.
  - **Numbers estimated from data are allowed.** A closed-form least-squares head or a calibration is labelled *fitted*.
  - **Training is a supported, first-class step.** It is for the rare case where it genuinely helps: a short fine-tune of one region, or distillation. It is recorded with full provenance (optimiser, steps, data hash, seeds) and labelled *trained*, so claims stay honest.
  - **arah-bench measures how often training is actually needed.** The aim is 99–100% of runs without it.
- **Underfitting and overfitting become measured quantities** instead of a sweet spot found by hand. Underfitting shows up as a capacity diagnosis with growth suggestions. Overfitting shows up as the gap between practice and gate, the selection-deflated curve, and holdout markers.

### Walkthrough: "build the AI for my rambutan-picking robot"

A user tells a mid-tier LLM:

> "Build the vision and grasp model for my rambutan-picking arm. Here is my robot setup (camera intrinsics, 6-DoF arm, gripper), some labelled rambutan images, and two open models I have: a general object detector and a depth estimator."

The LLM drives arah. Each step uses one part of the system.

1. **Setup.** `arah.run` creates the task.
   - The images are split into **practice, gate and a sealed holdout** by content hash (Phase 3).
   - The user's limits become a `Budget`: epochs, tokens, forward passes, cost and time (Phase 8).
   - The preflight planner reports how many candidate edits that budget can actually decide.
2. **What can be written exactly is written exactly.** Camera projection and arm kinematics are geometry, not learning.
   - The LLM writes them as recipes: rotations as `givens`, plus translations and projections.
   - arah proves them with **exact contracts** against an independent reference, such as forward and inverse kinematics round trips (Phases 1, 3).
   - These weights never drift, and their claims can reach *checked*.
3. **What already exists is inherited, not retrained.** The LLM calls `arah.donor.open` on both models.
   - It reads the **bounded inspection summaries** and selects the detector backbone and the depth trunk (Phase 7).
   - Each selection is a record with **matched random and magnitude-only controls**.
   - Each transplant carries a **local-equivalence contract**.
4. **The task-specific part starts small and grows when measured to need it.** The ripe-versus-unripe head and the grasp-point head start as written structure:
   - a colour-space rule as an exact construction;
   - a linear head solved in closed form, labelled *fitted*.

   When `diagnose_capacity` reports the head saturated, the LLM **grows it without changing its behaviour**, then continues (capacity section).
5. **Epochs.** Each epoch the LLM receives a **deterministic brief** (Phase 8) containing:
   - state;
   - the frontier of best recipes;
   - "do not repeat" failure signatures;
   - located feedback: for example, "62% of gate misses are occluded fruit; units 40–47 of head layer 2 fire on leaves".

   It proposes a few small edits. arah:
   - **blocks rule-breaking actions** with fix-it errors;
   - runs the cheap-first **cascade**;
   - **commits only when an edit beats both the incumbent and matched noise** under an anytime-valid gate.

   arah does the numeric tuning: closed forms and guarded sweeps. The LLM chooses structure.
6. **The curves show the truth.**
   - Gate best-so-far rises against the random-edit control band.
   - The practice–gate gap flags overfitting early.
   - Holdout ✓/✗ markers appear only when the budget allows.
   - The run stops when value-of-information says another epoch is not worth its cost.
7. **The result is accountable.** `save` writes a self-verifying checkpoint. `audit` shows, for every weight:
   - written, fitted or inherited;
   - which donor it came from;
   - why it exists;
   - which claims are checked.

   **arah-bench** has already measured how often this harness lets a mid-tier model reach the frontier model's result, so the user knows how much to trust the run.

Everything in this walkthrough maps to a phase below. Anything that does not fit the loop does not get built.

---

## Phase 1: Core (✅)

Every weight comes from a deterministic, serializable recipe with provenance. Checkpoints verify
themselves, and hidden training is detected.

| Item | Prevents | Status |
|---|---|---|
| Content digests bound to dtype, shape, byte order and bytes; streamed in chunks of about 16 MiB | Hashes that ignore dtype (the audit found three hand-rolled copies using two different schemes) | ✅ |
| Strict canonical JSON (exact floats, no silent leniency) | Tampered or non-canonical manifests being accepted | ✅ |
| Regions: normalized, exact overlap math, outer-product semantics | Ambiguous "which weights did this edit touch" | ✅ |
| Construction algebra (n-ary add, bounded trees, canonical NaN) | Raw number dumps; unbounded or hostile recipes | ✅ |
| Block, Kronecker, Givens, DFT, `from_function`, `imported` | Hand-written structured matrices | ✅ |
| **Correctly rounded trig in Givens and DFT**, so rebuilds are bit-identical on every machine. NumPy uses SVML on AVX-512 and PyTorch disclaims cross-platform reproducibility. *Beyond current practice.* | "Reproducible" weights that differ by CPU | ✅ |
| **Default-deny `@weight_function` registry.** Loading never imports code named in a file. | Recipes that execute arbitrary installed functions on load | ✅ |
| Pinned canonical NaN bits for every dtype, on every device (a CUDA f16/bf16 cast gives `0x7fff`, the CPU gives `0x7e00`/`0x7fc0`) | Digests that depend on the device | ✅ |
| Claims with a status ladder that authors cannot promote themselves; checked/formal are sealed behind verifiers; loaded claims are downgraded | Self-declared "verified" | ✅ |
| Recipes with ordered overlays and blame; single rounding at the final cast | Lost edit provenance; double rounding | ✅ |
| `arah.Module`, `weight()`, `author()`, `audit()`. Every weight records its **basis**: published constant (citation required), derived (derivation required) or author choice. Audit flags state that is not saved with the model. | Arbitrary constants with no rationale; buffers and tables escaping the checkpoint | ✅ |
| **Measured** drift detection (version counters plus full hashes) | "Zero training" stated as a hard-coded literal instead of being measured (the audit found exactly this) | ✅ |
| Atomic, strict, self-verifying checkpoints (safetensors plus manifest; recipes rebuilt on load) | `strict=False`; checkpoints that cannot reproduce themselves | ✅ |
| Overlay ops `set` / `add` / `mul`, each overlay carrying its own claims and basis; `blame_chain` | Phase-2 relative edits would otherwise break the format | ✅ |
| Origin is three-valued (authored / computed / imported). Unrecorded forward-affecting state fails `audit` | User code or stray tensors passing as "zero training" | ✅ |
| Evaluation budgets (peak memory, element ops) checked before any rebuild | Hostile checkpoints forcing out-of-memory or hours of CPU | ✅ |
| Flush-to-zero detected on the calling thread *and* torch's worker pool | Silent zeros from FTZ state inherited by worker threads | ✅ |

Phase 1 passed 10 task reviews and a whole-branch review (831 tests, property-based, shuffled order, CUDA). That review benchmarked a 200M-parameter model: save 1.3 s, load 3.1 s, verify 1.9 s, `audit` 0.09 s, full `drift` 0.34 s. Logged follow-up: `Recipe.materialize` still peaks at several times the tensor size for a single huge tensor; chunked evaluation is next.

## Phase 2: The authoring loop (⬜)

This phase replaces the training loop with an inspect → propose → check → evaluate → commit loop.

- **Edit transactions and a content-addressed commit DAG**, with `log`, `diff`, `blame`, `checkout`, `revert` and `branch`. Ref updates use compare-and-swap; writes are atomic.
- **Edit-shape constructions** matching how weights are actually edited: `rank_one`, `low_rank`, `project_out`, `scale_rows`/`scale_cols`, `permute`, `sparse_table`, `block_diag`, `band`/`tril`, `rope`, `hadamard`, `centering`, `index_table`, `stack`, `alias`. Evidence: W-ISA 2611.13232, ROME/MEMIT, and the Qwen edit in the MIT "Sparks" study.
- **Value-relative overlays** (`delta`, `project_out(current)`), so an edit can be stated relative to the current weights and still rebuild deterministically.
- **The gradient-informed label has three values: detected, declared, unknown.** Hooks miss deepcopies, `functional_call` and other processes, so values computed outside the module default to *unknown*.
- **Per-edit harness record**: which tools were allowed, how many forward passes were used and how many eval queries were spent. wsplab found editors secretly running forbidden forward passes.
- **Diff alarm for sparse, high-magnitude edits.** Backdoors have been implanted with 6 parameters or 0.02% of the weights (2611.17395).
- **Lazy, memory-mapped imports** with shards treated as views of one logical tensor, needed at DeepSeek-V3 scale. Also **layout-aware regions** that name the logical segments of packed weights (fused QKV, MLA latent/rope, per-head interleaving, MoE expert stacks). Blame reports how far an edit reaches when it touches a block-scaled quantized weight.
- **Symmetry-aware edits.** Permuting experts permutes the router rows, the selection bias and the hash table with them, checked by an equivariance contract. Tied and aliased weights stay tied.
- **Origins beyond authored and imported.** *Fitted-at-inference* components, such as statistics estimated from the input, are first-class, labeled and **never stored as written weights**. Any metric citation requires an ablation that compares against the written-weights-only model. *Beyond current practice.*
- **Algorithmic stages as provenance objects**: unrolled solvers, Sinkhorn, projections and annealing. Each records its iteration budget, tolerance, stopping rule, residual certificate and whether it converged. Following the deep-unfolding guidelines (2512.03768), an `unroll(step, K)` recipe is checked against K solver iterations.
- CLI: `arah log | diff | blame | verify | show | checkout`.

## Phase 3: Contracts and honest evaluation (⬜)

- **Contracts** check shapes and dtypes, invariances and equivariances, identities against independent references, and stability. Tolerances come from dtype and condition number.
- **Oracle gates.**
  - *Independence* (traced): the oracle never receives the subject's parameter tensors.
  - *Falsifiability* (seeded mutations must make the oracle fail). This is the primary gate, because tracing misses direct tensor reads and C calls.
- **Evidence kinds** that split today's single `checked` rung:
  - `sampled` (property tests);
  - `exhaustive(domain)` (full enumeration over finite float domains, as in Spec2Weights 2611.34711);
  - `bound-verified(tool, version, hardware)` (α,β-CROWN / auto_LiRPA, the VNN-COMP 2025 winner);
  - `model-checked` (Storm/PCTL for policies; accuracy-only repair broke safety in 2611.11604).

  Each kind carries a replayable counterexample and its environment, because VNN-COMP 2025 saw floating-point results flip across hardware.
- **Two-layer claims.** An exact statement over ℝ (its status comes from the theorem link) is kept separate from its float realization (what is bounded, the norm, the input domain, the method). The weight-level gap is computed **exactly**, because stored floats are dyadic rationals. Discrete decisions such as top-k and argmax need margin certificates. *Beyond current practice.*
- **Per-edit matched controls.** Each edit is compared with a random overlay of the same region, size and magnitude distribution. Whole-model random, shuffled and zeroed controls remain. The main failure documented in the weight-space-programming literature is edits that are no better than matched noise (wsplab; replications). Verdicts include `no_fix_found` and `not_significant`.
- **Anytime-valid commit gating.** Dev data is peeked at constantly, so commit decisions use paired e-processes rather than a per-step bootstrap CI (CELEUS 2606.20820; Ramdas & Wang 2410.23614; Ville's inequality). The bootstrap CI is kept for reports and labeled *fixed-horizon*.
- **Holdout guard.**
  - Returns *decision-only* feedback: pass/fail against a pre-registered threshold, with the score sealed in the store (Ladder; REUSE 2609.33180).
  - The budget is keyed by the dataset's content hash, across every branch.
  - The guard reports statistical power. For example, certifying a violation rate ≤ α with zero failures needs ⌈ln δ / ln(1−α)⌉ cases: 59 at 5%/95%, 299 at 1%/95%.
- **Benchmark freeze specs.** Content-addressed and citable. They record case and input hashes, allowed budgets, a freeze date and the effective sample size, and their reuse labels propagate into reports.
- **Comparison records.** Each arm records its inputs, information budget, compute budget, metric implementation hash and case set. Comparisons with mismatched case sets, unlabeled budget asymmetry or stale cached numbers are refused.
- **Protected metric names.** Established metric names can only be written by registered computations, so an internal score cannot be published under a well-known metric's name. Calibration is a separate, labeled empirical post-processor with its own dataset hash.
- **Pipeline roles.** Generator, reranker, judge and reporter are recorded separately, so a reranker's quality is never credited to the generator. The tool also detects when a model appears in its own evaluation path.
- **Stochastic discipline.** Declared seed sources, per-stage seeds, an execution-environment record, and independence or ESS accounting for ensembles.

## Phase 4: Claims you can't fake (⬜)

- **Capability registry.** An evidence-gated state machine: not implemented → prototype → implemented-unvalidated → dev-validated → independently validated → competitive / superior *on a named frozen benchmark*. States are set only by promotion records that the tool reads from artifacts. They decay when the evidence changes.
- **Report guard.** Documents declare the claims they make, and every number is rendered from a ledger record ID, never typed. Undeclared or overstated claims fail the build. Evidence: agents misattribute about 4 in 5 of their unsupported numbers (2610.38691), and their final reports are not dependable records (2609.20812).
- **TheoremSource adapters.**
  - **Lean catalogue adapter.** A static check of both registries, the toolchain, the manifest, the declaration and the statement-text hash yields `registered`. Only an **arah-run kernel audit** (`lake build` and `#print axioms` ⊆ {propext, Classical.choice, Quot.sound}) yields `audited`, with a receipt keyed by file hashes. Upstream changes mark links `stale`. That demotes the displayed status and stops reports from citing the link, but does not block commits. Unresolved names fail loudly; the audit found 7 of 41 cited theorem names that did not exist.
  - **TorchLean adapter** (2602.22631). A `formal` claim can then be about the actual network, including finite precision.
- **Provenance interop.**
  - Checkpoints can be signed unmodified with OpenSSF `model_signing` (Sigstore/DSSE/in-toto). The arah manifest is emitted as an in-toto predicate.
  - Export CycloneDX 1.7 ML-BOM and HF model cards generated from claims.
  - Export to claim graphs (RigorGraph, Mareforma).

## Phase 5: Sources of weights and agents (⬜)

- **Compiled recipe sources.** Tracr and ALTA programs act as recipe sources, and their interpreters serve as the independent oracle. The required dtype is recorded as a claim; analytic circuits needed an FP32 sidecar under BF16 (2611.26450).
- **Theorem-derived constructions.** Centering and double-centering, zero-sum gauges, Chow–Liu tree masks (the tree selection is a fitted step) and Hadamard. Each is linked to its theorem and carries a two-layer claim.
- **Interop.** Reads go through TransformerLens 4 `TransformerBridge` and nnsight. ROME, MEMIT and AlphaEdit results become `rank_one` overlays labeled `computed-by(method, version)`, and gradient-informed where the method optimizes. wsplab patches are imported as pinned overlays.
- **MCP agent server.** A WeightBench-style harness: sandbox, metered forward passes, hidden evaluation, verdicts (2611.18553).
- **Optional reproducible-forward mode** (RepDL, batch-invariant kernels), labeled separately from rebuild reproducibility.

## Phase 6: Cross-model transfer, with Plato's Key and UNLOCK made exact (⬜)

**Sources.**
- [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, 2026-11-25). It moves a factual-recall "key" from one LLM into another with an orthogonal Procrustes rotation plus one global scale, fitted in closed form on paired keys.
  - Across 20 model pairs, median transfer is 41%, against 0.6–2.2% for controls.
  - Chained A→B→C transfer keeps 99% of the direct A→C result.
  - Picking layers by representational similarity (mKNN) gives about a tenth of the transfer that picking by function gives.
- [UNLOCK / the Master Key Hypothesis](https://arxiv.org/abs/2604.06377) (v3, May 2026). It moves a contrastive "capability direction" through a low-rank least-squares map between models and adds it at inference, for example taking a model from 8.0% to 20.1% on MATH.
  - It only elicits capabilities the model already has. It cannot add missing ones.
  - Its hyperparameters have no universal optimum.

**What these methods share.** Both work at inference time in **activation space**, and both rely on quantities fitted from data: means, rotations, least-squares maps and layer choices. Neither changes weights. Both papers are explicit that they are empirical, and the blog's scale formula as published reads inverted relative to its stated goal.

**Prior art, credited honestly.** The core alignment math is not new, and arah should not present it as new:

- [Bansal, Nakkiran & Barak 2021](https://arxiv.org/abs/2106.07682) introduced **model stitching**: a small stitch layer, trained by gradient descent, joins two networks. Independently trained networks stitch with little loss. That paper also notes that a learned 1×1 stitcher can be folded into the neighbouring weights. [Mai et al., CVPR 2026](https://zheda-mai.github.io/Model-Stitch/) extends stitching to vision foundation models.
- [Moschella et al., ICLR 2023](https://arxiv.org/abs/2209.15430) introduced **relative representations**. Each embedding is described by its cosine similarity to a set of anchor points, which needs no fitted map and is invariant to rotation and rescaling.
- [Maiorca et al., NeurIPS 2023](https://arxiv.org/abs/2311.00664) gave **closed-form latent translation** from parallel anchors (least squares, orthogonal Procrustes via SVD). They found the transformation "mostly orthogonal".
- [Achara et al. 2026](https://arxiv.org/abs/2602.06205) aligned **N models at once** through a shared universe space, using generalized Procrustes analysis.
- [Bakker & Louizos 2026](https://arxiv.org/abs/2610.28366) moved **probes between LLMs** through anchored relative representations, with no learned map.
- [Latent Cache Flow 2026](https://arxiv.org/abs/2605.22863) learns a translation between LLM KV caches. It is gradient-trained and marked *patent pending*; arah will not implement it.

Plato's Key and UNLOCK contribute evidence specific to **LLM residual streams** (functional transfer of facts and capabilities, chaining, the similarity-versus-function gap). The closed-form map itself is prior art.

**What arah adds:**

1. **Alignment as a provenance-carrying fitted artifact.**
   - `arah.align` implements the published closed-form maps:
     - pairwise: Procrustes with scale, whitened rotation, low-rank least squares, and the unpaired Wasserstein Procrustes;
     - **N-model generalized Procrustes**, so that any pair map is the composition Ωₘ Ωₙᵀ through one universe and is consistent by construction;
     - **relative representations**, which use anchors and no fitted map, and are recorded as *derived* once the anchor set is pinned by hash.
   - Each fit is a sealed record: digests of both checkpoints, layer pair, token position, fit-data hash, centering means, and the full hyperparameter search history. Dev-set queries are counted by the holdout guard.
   - Its origin is **fitted**, so it can never pass as written weights.
   - The scale is derived from its stated objective and checked by a contract. It is not copied from the blog's rendered formula.
2. **Built-in controls with every transfer:** a matched random rotation, shuffled pairings and a self-swap ceiling. Verdicts use the anytime-valid gate.
3. **Baking transfers into weights exactly.** *Beyond current practice.*
   - The residual stream of an RMSNorm transformer is invariant under orthogonal rotation once the norm scales are folded into the next linear layer. Inserting Q before the norm and Qᵀ after it leaves the function unchanged; this is the computational invariance of [SliceGPT](https://arxiv.org/pdf/2401.15024) and [QuaRot](https://arxiv.org/pdf/2404.00456).
   - arah will provide `rotate_residual(model, Q)` as a **weight-space** transform, with an exactness contract: the outputs before and after match within a dtype-derived bound, and Q's orthogonality is certified.
   - Combined with a Procrustes fit, this rewrites model B into model A's coordinate frame. Plato's Key then becomes a written-weight edit with full provenance, rather than a runtime hidden-state swap.
   - When a steering direction is a constant addition at a point that feeds a linear map, it can likewise be baked into a bias as an exact overlay. Where the intervention is nonlinear, as with UNLOCK's norm-preserving add, arah refuses to bake it and keeps it a declared runtime component.
4. **Certified alignment quality, using the formal mathematics catalogue.**
   - Alignment residuals are reported with the sharp dRMSD–Procrustes bounds and Schoenberg/Gram consistency checks (Pareto–Procrustes geometry; distance-geometry entries).
   - The number of paired facts needed comes from the certification sample-size theorem.
   - Chained maps (A→B→C) get composed error bounds through the triangle inequality, instead of being measured case by case.
   - A transfer's reliability under distribution shift uses the weighted-conformal ESS barrier, which refuses to give an interval when the effective sample size is too small.
5. **Representation-similarity metrics are kept apart from transfer.** Both sources show that geometric similarity (mKNN, CKA) and functional interchangeability come apart. arah will not let a similarity score be reported as evidence of transfer; only a measured transfer with controls counts.

## Phase 7: Knowledge inheritance by reasoning, not training (⬜)

**The goal.** A user hands arah one or more pretrained *donor* models. An LLM, working through arah, reads them and decides which parts are worth keeping, then transplants and compresses those parts into a target. This does the work distillation and quantization do, but through reasoning and closed-form analysis, without a GPU training loop.

**Status in the field.** Every step of this has published precedent; what is missing is the tooling. Examples:
- Selecting a subset of a larger model's weights: [Xu et al., ICLR 2024](https://arxiv.org/abs/2311.18823).
- Training-free pruning: Wanda, FLAP, SlimGPT, SliceGPT.
- Expert pruning: REAP, FN-Prune.
- Function-preserving growth: Net2Net, LLaMA Pro, MSG.
- Merging: TIES, DARE, Git Re-Basin.

Each comes as a one-off script. None records which donor weights were used, why, against which controls, or whether the transplanted part still computes what it computed in the donor.

1. **Donor handles: lazy, pinned and bounded.**
   - `arah.donor.open(path, digest=…, budget_bytes=…)` reads the header only and streams the content digest. It never calls `read_bytes()` on a multi-gigabyte file and never uses `torch.load(weights_only=False)`.
   - Layout adapters give **logical names** for fused or packed storage (fused QKV, gated MLPs, MoE expert stacks, TorchScript archives), and `reach()` shows what an edit to a packed tensor really touches.
   - Tied and fused groups are tracked, so a transplant cannot silently break a tie.
   - `convert(src, to="safetensors")` streams the conversion and records the source digest.
   - Inside a recipe, `slice_of(imported_lazy(donor, unit), region)` rebuilds transplanted weights from the pinned donor, and blame points into the donor.
2. **Inspection built for an LLM reader.** `inspect(donor, units=…)` returns a compact, bounded summary of each module: shapes, norms, spectra (power-law α, stable and effective rank), outlier channels, and the same statistics for an entry-shuffled baseline. Everything is labelled *descriptive*, and none of it can back a capability claim.
3. **Selection records with mandatory controls.**
   - `select(candidates, signal=…, rule=…, controls=…)` produces a `SelectionRecord` holding:
     - the donor digest and the unit grammar;
     - **every** candidate's signal value, not only the winners, so the rule can be re-run;
     - **every** candidate's measured *outcome*, so the selection reports capture fraction against random-pick and oracle-pick arms (see "lessons from a real inheritance breakthrough");
     - the rule's source hash;
     - the calibration-data hash;
     - forward and backward pass counts;
     - seeds;
     - the operator that replaces removed units. MoE gate renormalisation alone swings results by 0.8–8.5 points ([2610.41366](https://arxiv.org/abs/2610.41366)).
   - Required controls:
     - **a random selection of the same size, matched per layer;**
     - **magnitude-only selection**, a classically strong baseline;
     - **a calibration swap.**

     Selections justified by an LLM reading weights get a blinded, permuted-label control as well ([2611.08070](https://arxiv.org/abs/2611.08070)). Selections justified by SAE features get a random-init-model control ([2501.17727](https://arxiv.org/abs/2501.17727)).
   - A selection justified only by reading, SAE features or knowledge neurons stays **heuristic** until it beats these controls under the anytime-valid gate.
4. **Transplants with local-equivalence contracts.** `plan_transplant(...)` followed by `check_local_equivalence(plan, probes=…)` verifies that a transplanted unit, behind its interface maps, computes on probe inputs at the donor's input site what it computed in the donor.
   - With exact interfaces (identity, permutation, a certified rotation), the claim is **exact**.
   - With fitted interfaces, it is **empirical**, using n ≥ ⌈ln δ / ln(1−α)⌉ probes (59 at 5%/95%).
   - Local equivalence is never reported as whole-model quality; that is a separate claim.
5. **Function-preserving growth with float-level preconditions.** These are *beyond current practice*; the papers state their guarantees over ℝ only. Each transform declares the conditions under which it is exact:
   - `widen_replicate`: dyadic splits only.
   - `insert_identity_block`: value-exact but not bit-exact, since −0 + 0 = +0, and inner activations must be finite because 0·∞ = NaN.
   - `permute_units`: bit-exact only for elementwise operations.
   - `rotate_residual`: orthogonality certified exactly.

   Initialization-only methods (weight selection, depth up-scaling, Learngene) carry no function claim.
6. **Compression as recipe steps with exact error.**
   - The weight-level error is computed **exactly**, since stored floats are dyadic rationals: Frobenius, max, ‖·‖₁ and ‖·‖∞. The spectral norm gets the rigorous upper bound √(‖ΔW‖₁‖ΔW‖∞).
   - Methods fall into three classes, which are recorded:
     - closed-form: SVD, round-to-nearest, magnitude;
     - calibrated: Wanda, ASVD, SVD-LLM, SliceGPT;
     - fitted: GPTQ, AWQ, SpinQuant. Fitted results are pinned by hash, because BLAS and LAPACK fits are not bit-reproducible.
   - Function error is empirical and must be measured on probes **disjoint from the calibration set**.
7. **Merges as multi-parent recipes.** Each records its parents, the per-parent alignment, coefficients and seeds. The alignment step is exact; the averaging is empirical. Before merging, the ensemble-ambiguity identity (Krogh–Vedelsby) shows whether a merge can beat its best parent at all.
8. **Budgets and roles.**
   - `with_budget(forward=N)` meters forward passes by instrumentation, not by declaration.
   - Calibration data is its own dataset role. Using holdout data for calibration is refused, and calibration overlap taints later metrics.
   - Comparison records mark every arm as *measured* or *cached*, with a cache key and input hash, so cached and measured numbers are never mixed unlabeled.
   - Information budgets are matched by default. Each arm's inputs are converted from the same parsed source, which is better than common practice in the literature.
9. **Training-free certification by measurement.**
   - `certify_training_free(model, run=…)` detects optimizer steps, LBFGS or Adam inner loops, and backward passes during a run. There is no author-settable "zero training" field.
   - Inference-time optimization is legitimate, but it is labelled *fitted at inference*.
   - The verdict is `elicited-only` when the donor already had the capability and the target only exposes it, and `inherited` when a capability moves to a target that lacked it. Each verdict is checked against a donor-ceiling arm and a matched-noise floor.
10. **Signal discipline**, from the formal math catalogue:
    - Spearman–Brown replicate counts for stable importance scores.
    - The surrogate-paradox cone (ρ₁² + ρ₂² > 1) before a proxy chain is trusted.
    - Smith-rule cascades: cheap signals first, expensive ablations last.
    - Value-of-information stopping.
    - A χ²/ESS Goodhart bound on top-k proxy selection.
11. **Rationale bound to evidence.** `Rationale(author, text, inputs=<digests of the records read>)` ties an LLM's stated reasoning to exactly the inspection and selection records it saw. Every free hyperparameter (k, rank, bits, thresholds) needs either a reason or a guarded sweep record.
12. **Distillation and short fine-tunes** are supported steps on the labelled *trained* pathway. Its minimum record is:
    - teacher and student-init digests;
    - trainable regions;
    - data and teacher-cache hashes;
    - optimizer configuration, steps and seeds;
    - hardware.

    A distilled model can never be presented as written.

Licensing is out of scope. The project using arah owns license compliance for its donors; arah records only donor provenance (digests and sources).

## Phase 8: Run it like training, so a mid-tier LLM can build an outstanding model (⬜)

**The goal.** Weight authoring should feel like training. You set the limits, arah runs in **epochs**, and you watch the **curves**. arah's guidance, constraints and feedback carry the intelligence, so a fast, cheap model such as DeepSeek V4 Flash can still produce excellent models.

**What the evidence says, honestly.**
- **No published work yet shows a mid-tier model matching a frontier model at weight-space programming.** On [WeightBench](https://arxiv.org/abs/2611.18553), DeepSeek v4-flash scored 0.215 against Opus 0.535, and 0 on writing networks from scratch. About a third of its runs were quarantined for breaking rules, not for lacking skill.
- **In evaluator-driven search, strong harnesses do let cheap models match frontier results.** Examples: [LEVI](https://arxiv.org/abs/2605.09764) on a 30B model, ThetaEvolve, [ACE](https://arxiv.org/abs/2510.04618), [RelayEvolve](https://arxiv.org/abs/2608.05651), and FrugalEvo reaching the state of the art for $0.55.
- **Interface design matters as much as model choice.** In [SWE-agent](https://arxiv.org/abs/2405.15793), the linter and the windowed viewer alone moved results 15 → 18%. A study of 39 open models found transport failures (36%) outweigh capability failures (17%) ([2609.21341](https://arxiv.org/abs/2609.21341)).
- **arah therefore shapes authoring as structured search.** It removes failure modes and then **measures** whether the gap closes, without assuming it will.

**Design.**

1. **`arah.run(...)` and `arah.Loop(...)`, the training loop for written weights.**
   - **Budget.** `arah.Budget` caps epochs, edits, forward passes, gate examples, LLM tokens, USD, wall time and holdout checks.
   - **Epoch.** An epoch is one synchronous generation with a fixed resource quantum, measured by default in tokens, because proposals vary 16k–39k tokens each ([2610.23977](https://arxiv.org/abs/2610.23977)).
   - **Per-epoch cycle.** Each epoch runs: deterministic brief → K proposals → cascade → gate → commit → ledger compaction → curves → stopping check.
   - **Decision points.** All decisions happen at epoch boundaries, so optional stopping stays valid.
2. **A structured action interface where breaking the rules is impossible by construction.**
   - **Actions.** The typed actions are `inspect` (bounded, paginated views), `probe` (the only way to run a forward pass, metered), `propose` (small value-relative overlays with a reason and expected effect), `submit`, `note` and `finish` (`done | no_fix_found | impossible`).
   - **Validation.** Each action is checked before it runs. Bad actions get a fix-it error saying what to do next.
   - **State header.** Every response ends with one line of state.
   - **Strong models.** A sandboxed Python kernel is available as an opt-in mode for strong models only.
3. **Three data tiers.**
   - **Practice** gives rich feedback.
   - **Gate** gives a decision plus a coarse bucket ([REUSE](https://arxiv.org/abs/2609.33180); [one-bit feedback](https://arxiv.org/abs/2606.11045)).
   - **Holdout** is sealed and shows only pass/fail markers.

   The model never sees gate items or holdout data.
4. **A cascade, then an anytime-valid commit.**
   - **Cascade.** Checks run from cheapest rejection to most expensive: static checks, contracts, practice probe, gate, holdout, ordered by Smith's rule from the formal catalogue.
   - **Survivors.** Successive halving inside the gate decides which candidates continue.
   - **Commit.** A commit requires a paired e-process to beat **both** the incumbent **and** a matched random overlay.
   - **False commits.** The false-commit rate is controlled across the whole run with online e-value FDR (e-LOND).
5. **Control arms on every run.**
   - **Random search.** A matched-budget random-search arm runs alongside.
   - **Independent sampling.** An independent-sampling arm runs at token parity.
   - **Scripted baseline.** An optional scripted baseline can be added.

   In replications, random edits often came close to LLM edits ([wsplab](https://github.com/Ahmedn1/wsplab)), so a run claims nothing until it beats these.
6. **Search structure that weak models need.**
   - **Frontier.** The frontier is a Pareto set of the best recipes, with branches as islands. It is shown in ascending score order with the best last ([OPRO](https://arxiv.org/abs/2309.03409)).
   - **Novelty.** Near-duplicate proposals are rejected by edit signature. Diversity was the largest ablation effect in LEVI.
   - **Proposals.** K small proposals are made per epoch.
   - **Escalation.** Optional escalation to a stronger model happens only on stagnation. The default is single-model.
7. **Deterministic memory, written by arah, not the weak model.**
   - **The brief.** The per-epoch brief is built from the ledger: state, frontier, *do-not-repeat* failure signatures, lessons with helpful/harmful counts, unexplored regions, last-epoch funnel, and failing practice items.
   - **Size.** It is bounded, and older history collapses.
   - **Why.** Self-reflection only works for stronger models ([Reflexion](https://arxiv.org/abs/2303.11366); [ACE](https://arxiv.org/abs/2510.04618)).
   - **Repeats and usage.** Exact repeats of failed edits are blocked. Whether the model actually used the brief is measured.
8. **arah does the arithmetic; the LLM chooses structure.**
   - **arah's job.** Numeric fitting is done by arah: closed forms, guarded sweeps, and exact constructions.
   - **The LLM's job.** The LLM decides *where* and *what kind*.
   - **Why.** Weak models fail at writing numbers from scratch.
9. **Honest curves.**
   - **Plotted per epoch.** Each epoch plots:
     - gate best-so-far;
     - control-arm best-so-far as a band;
     - a *selection-deflated* best (labelled heuristic);
     - sealed holdout ✓/✗ markers;
     - practice best;
     - the cascade funnel;
     - e-values;
     - budget burn;
     - diversity;
     - edit size and diff alarms;
     - claim status;
     - memory use.
   - **X-axes.** X-axes are epochs, tokens and forward passes. The area under the best-so-far-vs-cost curve is reported.
   - **Outputs.** The JSONL ledger is the source of truth, with TensorBoard event files and an offline single-file HTML report. Every number traces to a ledger record. No hosted service is needed.
10. **Principled stopping.**
    - **When a run stops.** A run stops at the first of: a hard cap; patience; the value-of-information ceiling (√(Δ²+σ̃²)−Δ)/2 falling below the marginal cost; e-process futility; or holdout checks exhausted.
    - **Before a run.** A preflight planner tells you how many candidates your budget can actually decide.
11. **Evaluator hardening.** Winners are re-executed. Scoring is exact or interval-based. Degenerate solutions are checked for. AlphaEvolve-style systems are known to exploit verifiers ([Tao, 2025](https://terrytao.wordpress.com/2025/11/05/mathematical-exploration-and-discovery-at-scale/)), and one reported "5×" speedup was really 1.02×.
12. **arah-bench: proving the claim, not asserting it.**
    - **Tasks.** Frozen tasks, regenerated per seed: planted faults, write-from-spec, policy steer-out, localized LM edits, and **null tasks** (fault-free models, impossible edits).
    - **Grid.** The grid crosses model tiers × harnesses (naive kernel, arah-full, ablations) × controls.
    - **Budgets.** Tokens, forward passes and gate examples are matched, with the same scaffold and sample count throughout. At least 5 seeds per cell.
    - **Pre-registered claim.** "Harness X lets model Y reach Z" holds only if all of these hold:
      - Y with X is non-inferior to a frontier model with a naive harness on the sealed holdout;
      - it beats random search on each task;
      - its false-commit rate on null tasks is no higher than the frontier's.

## Phase 8b: Located feedback, the part that replaces the gradient (⬜)

**Goal.** Tell the LLM *where* the errors are, *which* units, regions or constants cause them, *which numbers are right*, and *which need tuning, in which direction and by about how much*. Do it with forward-only causal measurement and closed-form math, not gradient descent.

**Evidence.**
- Locating the error is what matters. Given an error's location, LLMs fix far more: +43.9 points, against +20.4 with a random location ([Tyen et al.](https://arxiv.org/abs/2311.08516)).
- Several candidate locations beat one. [FLARE](https://arxiv.org/abs/2606.03852) took DeepSeek-V4-Flash from 76.6 to 89.7 on LiveCodeBench by searching 10 candidate locations instead of one. The same study found no evidence that small models gain more (Qwen3-8B got worse).
- LLM-written critique was the *worst* feedback type tested ([FeedbackEval](https://arxiv.org/abs/2504.06939)). So **arah computes the feedback; the LLM does not write it**.
- We found no tool that gives a weight-writing LLM located feedback with controls and multiple-testing correction. The pieces exist separately; arah combines them. *Beyond current practice.*

**Design (`arah.feedback`).**

1. **Findings, not prose.**
   - Each epoch, arah emits ranked findings, one per line, each with:
     - a location;
     - an effect size with an interval;
     - the matched control;
     - an e-value;
     - stability across a split;
     - a suggested edit family;
     - what was already tried there.
   - Showing what was already tried counters models' resistance to feedback ([2506.11930](https://arxiv.org/abs/2506.11930)).
   - Proposals cite the findings they address (`addresses="F9"`), and arah tracks which kinds of finding actually lead to committed edits.
2. **Forward-only causal measurement is the core.**
   - Methods: activation patching, mean and resample ablation, and Shapley values over ablations.
   - Gradient approximations such as attribution patching only decide what to test first. The [MIB benchmark](https://arxiv.org/abs/2504.13151) shows they approximate causal effects poorly, so a gradient-only finding stays unconfirmed until an ablation confirms it.
   - Faulty units are found by **group testing over pooled ablations**: pooling pays only below about 31% prevalence, and at least log₂C(N,d) tests are needed (formal catalogue). Each hit is then confirmed alone.
3. **"Is this number right?"**
   - For every constant that is the author's choice or fitted, arah takes paired central differences per practice item, under an anytime-valid confidence sequence on slope and curvature.
   - The verdict is one of: *tune up*, *tune down*, *locally optimal at resolution h*, *unused*, or *inconclusive*, with an approximate step size and its interval.
   - Cost: 2 forward passes per constant per item.
   - Published or derived constants, and anything under an exact contract, are reported by contract status instead.
4. **arah does the numeric tuning; the LLM never types tuned numbers.** The LLM *requests* an operation and arah runs it, recording it as *fitted* with its degrees of freedom. Available operations:
   - a guarded 1-D sweep;
   - a ridge head, with the penalty chosen by exact leave-one-out, as RanPAC does ([2307.02251](https://arxiv.org/abs/2307.02251));
   - OBS-style layer reconstruction from activation covariance ([OBC](https://arxiv.org/abs/2208.11580));
   - bias correction ([Nagel et al.](https://arxiv.org/abs/1906.04721)).

   A **fitted-degrees-of-freedom ledger** shows the expected spurious fit accumulated across the run, so overfitting by stacking fits is visible. MEMIT-style edits are split: the closed-form update is *fitted*, and gradient-optimised targets are *gradient-informed*.
5. **Zeroth-order methods only where they are cheap.**
   - They are used for single constants and small regions.
   - MeZO needed about 100× the steps of fine-tuning ([2305.17333](https://arxiv.org/abs/2305.17333)). Repeated evolution-strategies updates count as *training* ([2509.24372](https://arxiv.org/abs/2509.24372)) and are not allowed.
   - arah keeps only one-off low-rank probes that test whether a region has *any* improving direction.
6. **Capacity and overfitting without training curves.** Signals used:
   - a probe ceiling: a closed-form probe on cached activations, compared with the current head;
   - learning curves over practice-set size for fitted parts;
   - effective rank of activations;
   - dead units;
   - the practice–gate gap;
   - the effect of reverting each committed edit.

   These feed `diagnose_capacity`.
7. **Every signal is validated before the LLM sees it.**
   - Matched random, permutation and placebo controls.
   - e-BH across the findings in an epoch.
   - Split-half stability.
   - Sensitivity to the ablation method.
   - Selection-deflated effects (Goodhart bounds).
   - A check that a smooth stand-in metric points the same way as the true metric (the surrogate-paradox cone) before it is used to choose a direction.

   Slice discovery proposes *hypotheses*. The best 2022 method recovered only 36% of planted slices ([Domino](https://arxiv.org/abs/2203.14960)), so a slice must be confirmed on held-back practice data before it becomes a finding.
8. **Budget and isolation.**
   - Feedback gets a fixed share of each epoch's forward passes, for example 25%. The preflight planner reports how many units and constants that share can decide.
   - Feedback runs on *practice* data only, split into a finding half and a confirming half. The gate and the sealed holdout never feed findings.
9. **arah-bench measures it.** A "no feedback" arm runs at matched forward passes, and null tasks count false findings. Whether this closes the mid-tier gap on weight-space tasks is still unmeasured, and arah reports that honestly.

## Phase 9: Architecture creation, e.g. "give it BERT, get a better BERT" (⬜)

**Goal.** An LLM working through arah proposes *architecture* changes, not only weight edits. The aim is a model that is better on the user's task: more accurate, faster, or both. Old weights are inherited into the new structure, so nothing restarts from scratch.

**What the evidence says, honestly.**
- **LLM-discovered architectures have gained little so far.** Measured gains are 0.4–2 benchmark points at ≤400M parameters, from single runs, often with an LLM judge inside the fitness score. In [ASI-Arch](https://arxiv.org/abs/2507.18074), the gains shrank as the models grew. No independent replication exists.
- **Random search is a near-equal baseline whenever anyone runs it.** Examples: [Li & Talwalkar](https://arxiv.org/abs/1902.07638); [Yang et al.](https://arxiv.org/abs/1912.12522); random search 93.70 vs GPT-4-guided search 93.79 on NAS-Bench-201. Agents also recover under 20% of human architecture speedups ([2506.22419](https://arxiv.org/abs/2506.22419)).
- **Training-free architecture wins are mostly about efficiency.** Pruning BERT took 3 minutes for 2.0× fewer FLOPs and 1.56× lower latency at under 1% loss ([Kwon et al.](https://arxiv.org/abs/2204.09656)). Other examples: layer and head drops, MoE carving, local windows, and quantisation.
- **Mechanism swaps need a short training step.** RoPE, linear attention, MLA and new tokenizers are examples (LoLCATs, Liger, MHA2MLA). ModernBERT's core features needed 2T tokens of pretraining. And at matched data, DeBERTaV3 beats ModernBERT on accuracy ([2504.08716](https://arxiv.org/abs/2504.08716)).

So "a better BERT" honestly means one of two things: **Pareto-better at the user's operating point** (faster or smaller at equal accuracy), or a **trained-short** mechanism change that is labelled as such. Swapping to ModernBERT is a baseline to beat, not an arah result.

**Design.**

1. **`ArchSpec`: architecture as data.** A canonical, typed block graph. Each block declares:
   - its mixer;
   - its heads;
   - its FFN kind;
   - norm placement;
   - its position scheme;
   - its widths.

   The spec is content-addressed, with a hash of its forward code, and is recorded in every commit next to `model_class`. Blocks are built through a default-deny registry, as `@weight_function` is. Prior art for declarative architecture genomes: [STAR](https://arxiv.org/abs/2411.17800).
2. **`ArchOp`: a typed architecture diff.** Each op carries:
   - its preconditions, for example "pre-norm only" (SliceGPT-style rotation does not apply to post-LN BERT);
   - an **inheritance map** from old regions to new regions, via `slice_of(imported(…))`;
   - an **equivalence class computed by arah**, never declared by the author: exact-bit, exact-value, approximate-training-free (with measured per-layer deviation), fitted (counted in the degrees-of-freedom ledger), trained-short, or retrained.

   Diffs, not whole models: diff-based LLM NAS raised the share of valid architectures from 50.6% to 66–75% ([2605.04903](https://arxiv.org/abs/2605.04903)).
3. **Starter op catalogue (BERT-class encoders).**
   - **Approximate, with optional least-squares repair:** `drop_head`, `drop_layer`, `drop_ffn_units`.
   - **Local attention:** `local_window(layer, w)`.
   - **MoE carving:** `moefy_ffn(E, k)`, with a fitted router.
   - **Fitted:** `quantize`; `early_exit(layer)` with a fitted head.
   - **Exact:** `widen_replicate`, `insert_identity_block`, and `glu_morph` (an exact FFN → GLU morph using a gate bias).
   - **Trained-short only:** `linearize_attention`, `rope_convert`.

   `swap_donor(ModernBERT)` is a *baseline arm*.
4. **Located feedback at architecture level** (Phase 8b). Each finding carries a matched control and an e-value:
   - the per-block share of latency on the target hardware, which gives each op's Amdahl ceiling;
   - layer, head and FFN ablation effects;
   - attention mass that falls outside a window;
   - FFN sparsity;
   - per-layer probe ceilings, which suggest early exit or layer drops;
   - Block Influence as a cheap pre-signal, confirmed by ablation.
5. **The search loop** is the same epoch runner (Phase 8):
   - K small ArchOps per epoch, each citing findings.
   - A cheap-first cascade: static cost → equivalence contract → latency micro-benchmark → practice → gate → holdout.
   - A **Pareto archive** over quality, measured p50/p95 latency, peak memory and parameters.
   - A commit must extend the front **and** beat a matched random ArchOp, under an anytime-valid gate.
   - Novelty is judged by mechanism signature, and there is **no LLM judge in fitness**.
   - The model is evaluated at its real size, not a proxy, because weights are inherited. That removes the proxy-to-scale instability ASI-Arch showed.
6. **Accountability.**
   - Lineage is a DAG of ArchSpec digests.
   - Every weight records whether it was inherited, transformed exactly, fitted, written or trained.
   - Every edit has a revert-delta on quality and latency.
   - The share of the improvement attributed to each op comes from a factorial design whenever several factors moved.
7. **arah-bench, "better BERT".**
   - **Incumbent:** the user's fine-tuned BERT.
   - **Baselines:** fine-tuned ModernBERT, DistilBERT, Kwon-pruned BERT, INT8 BERT, random search and average-architecture search over the same op catalogue, a frontier LLM with arah, and a mid-tier LLM with a naive harness.
   - **Budgets:** matched forward passes, fitted degrees of freedom, and training steps.
   - **Claim:** pre-registered. A Pareto improvement on the sealed holdout, with a hypervolume CI against every arm, on ≥2 hardware targets plus CPU, and ≥5 seeds for any trained arm.

**Beyond current practice:** computed equivalence classes with float preconditions, per-weight origin that survives architecture changes, matched-random architecture controls, anytime-valid Pareto commits, and architecture-level feedback with multiplicity control. **Not new:** LLM-driven architecture evolution, growth, pruning and conversion operators, and search from a pretrained parent (Puzzle, Jet-Nemotron).

## Cross-cutting: target-aware profiling, so efficiency feedback is about where the model actually runs

**The idea.** arah includes a profiler, so the LLM learns *which part* of the model is slow or wasteful and can tune that part immediately. Efficiency becomes located feedback in the same loop as quality.

**The trap it must avoid.** People author on a PC and deploy on a phone, a Raspberry Pi or a microcontroller. A block that is cheap on a desktop GPU can dominate on an edge CPU, because memory bandwidth, cache and operator support all differ. Arm's own ExecuTorch guidance warns that timings describe the system that captured them and will differ elsewhere ([Arm](https://learn.arm.com/learning-paths/cross-platform/explore-model-artifacts-with-model-explorer/8-etrecord-etdump-overlays/)).

So arah profiles **deployment targets**. The dev machine is just one target among them.

1. **`arah.Target`, declared up front.** Each target is a named device with a runtime, for example `"rtx3090-fp16"`, `"x86-cpu"` or `"rpi5-executorch-int8"`. It carries:
   - its constraints: latency budget, memory, power;
   - how to measure on it:
     - local measurement via `torch.profiler` / Kineto;
     - a remote device through the ExecuTorch runner over adb or ssh, with ETDump and ETRecord taken from the *same export*;
     - for targets that cannot be reached, a calibrated predictor.

   Every measurement records a hardware fingerprint, the runtime version, the export digest, batch size, sequence length and thermal/clock notes.
2. **Measure first; predict only when you must.**
   - When the device can't be reached, arah uses a per-target latency predictor. Options are kernel-aware ([PM2Lat](https://arxiv.org/pdf/2603.00549): under 10% error on transformers across dtypes and hardware) or few-shot transfer to a new device ([NASFLAT](https://arxiv.org/html/2403.02446v1); [CloserToMe](https://ojs.aaai.org/index.php/AAAI/article/view/39779)).
   - Predictions are labelled *fitted*, carry prediction intervals and their measured rank correlation, and are recalibrated whenever the real device is reachable.
   - A predicted latency never becomes an efficiency *claim*. Only a measured one does.
3. **Profiles map back to the model, not just to kernels.**
   - Per-operator timings, from Kineto or from ETDump nodes, are attributed to arah regions, recipes and ArchSpec blocks.
   - The brief can then say: "on `rpi5-int8`, block 7's FFN is 42% of p95 latency and memory-bound (roofline); Amdahl ceiling 1.7×; suggested ops: `drop_ffn_units`, `quantize`, `moefy_ffn`".
   - Roofline classification marks each hotspot compute-bound or memory-bound, because the right fix differs.
4. **Efficiency is a gated objective, per target.**
   - Latency (p50/p95), peak memory, model size and energy where available are measured with repeated runs and confidence intervals.
   - Commits must improve the **Pareto front on the declared targets** and beat a matched random edit, under the same anytime-valid gate as quality (Phases 8 and 9).
   - FLOPs are never accepted in place of a measurement ([Efficiency Misnomer](https://arxiv.org/abs/2110.12894)).
5. **Deployment parity checks.**
   - The same recipe is exported for each target and its outputs are compared against the reference within a stated tolerance, so an edge runtime's numerical differences are caught before they are shipped.
   - Quantized or edge-specific variants are separate, recorded branches of the same lineage.
6. **For the LLM.**
   - Efficiency findings join the Phase 8b brief, ranked by impact on the *declared* target.
   - A mid-tier model then tunes the part that matters on the device the user actually ships to.

## Cross-cutting: written models must not stay too small

**The failure.** Hand-written models drift toward being tiny, for example a few hundred parameters. Every number an LLM writes costs it attention and tokens. Studies of LLM-written networks find them about 93% zeros and built as small sparse tables ([2611.16981](https://arxiv.org/abs/2611.16981), [2611.22055](https://arxiv.org/abs/2611.22055)). The size then reflects authoring effort, not the task, and capacity quietly caps what the model can learn to do.

**What arah does about it.** Size becomes a deliberate, measured decision.

1. **Authoring cost scales with structure, not size.**
   - Recipes describe large tensors in a few lines: `kron`, `block`, tiling, `from_function` programs, `imported` and donor slices, and compiled programs (Phase 5).
   - A 4096×4096 weight costs the author the same as a 4×4 one, so an LLM never has to choose "small" to save effort.
   - Following [Spec2Weights](https://arxiv.org/abs/2611.34711), authors write programs that build weights, not the weights themselves.
2. **A capacity check, done by measurement.** `diagnose_capacity(model, practice)` reports whether the model is capacity-limited. It looks at:
   - practice performance plateauing while edits keep failing in the same layers;
   - saturated activations, low effective rank, and dead or collapsed units;
   - every candidate region already being used.
   
   The Phase-8 brief surfaces this as an explicit "capacity-limited" flag, with the suggested next actions below.
3. **Inherit capacity first** (Phase 7). This is the primary answer to capacity, ahead of growth.
   - In practice, inheriting a pretrained donor raised fold similarity from 0.29 to 0.86 in under an hour, with no growth step. Every result here is from the case study.
   - The brief reports the authored-to-inherited ratio of the parameters that are actually reached, so the trade-off stays visible. In that case study, about 2×10⁻⁶ of the reached parameters were authored.
4. **Grow without losing what works.** Function-preserving growth (Phase 7) widens or deepens a model while keeping its current behaviour exactly, using widen-replicate, identity blocks, masked insertion or residual rotation.
   - Growth is a normal edit: committed, recorded, and checked by the equivalence contract.
   - The authoring loop then continues with the added room.
5. **Sizing is an experiment, not a guess.**
   - A run can branch into size variants: the incumbent, plus grown width and grown depth.
   - Each variant gets the same budget, and arah compares them under the same gate and controls.
   - The brief reports which size won and by how much.
   - There are no scaling laws for written models yet, so arah measures where the size frontier is, task by task, instead of assuming one.
6. **Planning ahead.** The preflight planner reports parameters per layer next to the task's input and output dimensions. It warns when a design is narrower than the information it has to carry, for example a hidden width smaller than the number of distinct classes or features it must keep apart.

## Cross-cutting: lessons from a real inheritance breakthrough

Case study, 2026-11-30. A downstream project built an analytical donor compiler with no training:
- it deduplicates a 2.3 GB pretrained donor at exactly zero error;
- quantizes 2,708 weights to per-channel INT8;
- rebuilds a runnable model with a written scorer embedded.

Measured results: disk −78%, weight VRAM −74%, peak VRAM −39%, cold load 1.85× faster. The comparison harness was matched and the parameter partition was exact.

Its headline accuracy claim, however, came from a small written selector choosing among inherited candidates. That claim was underpowered and could not be checked afterwards.

Each gap below is something arah would have caught. Each one now amends the phase that owns it.

1. **Partition certificates for donor compilers** (Phase 7.6). A compression or deduplication result carries a certificate, not a ratio:
   - aliases found by content hash, not by hard-coded name patterns;
   - exact error per tensor and per module;
   - an `unaccounted` set that must be empty.
2. **Record every candidate's outcome, not only its signal** (amends Phase 7.3).
   - Selections store the measured outcome of *every* candidate.
   - They report **capture fraction** = (picked − random) / (oracle − random) against random-pick and oracle-pick arms.
   - Without the rejected candidates' outcomes, "the selector chose better" cannot be verified later.
3. **A new verdict for the mechanism that actually worked: "written selector over an inherited pool"** (Phase 7.9). It requires:
   - a donor-at-matched-K ceiling, i.e. the donor given the same number of samples;
   - a random-pick arm.

   It is distinct from *elicited* and *inherited*.
4. **Composite comparisons cannot credit one factor** (Phases 3 and 8). `arah.compare(..., factors=[...])` refuses to attribute a result to a single factor when the arms differ in several. It suggests the factorial or ablation arms that would.
5. **Honest panel statistics** (Phases 3 and 8). Every panel mean comes with:
   - per-item deltas and sign counts;
   - a `mean_driven_by` field;
   - leave-one-out sign stability;
   - a metric floor, so two outright failures cannot average into an apparent gain.

   "Underpowered" is a default verdict that fires on sample counts.
6. **Reach tracing.** `arah.trace_reach(model, inputs)` sorts written weights into *reached*, *diagnostic-only* and *never read*.
   - Claims that cite unreached recipes are refused.
   - In the case study, this check would have reduced a "14 verified circuits" claim to the 4 that actually affect predictions.
   - It is also capacity feedback. *Beyond current practice.*
7. **Donor-aware holdouts** (Phases 3 and 7.1). Each donor records what it claims about its training data, with `donor_exposed="unknown"` as the default.
   - Evaluation items are labelled *fresh-to-author*, not *held out*, unless donor exposure is ruled out.
   - An **exposure ledger** counts every use of every item and blocks the label "sealed holdout" on reused items.
8. **Claims bound to artifacts** (Phase 4). Claim metrics cite an artifact digest plus a field path, never hand-copied numbers. Evaluation status is derived from the controls actually on file, so a selector with no oracle arm stays *heuristic*.
9. **Multiplicity applies to certification too** (Phases 3 and 4). e-BH correction extends from feedback findings to families of certified descriptors. In the case study, eight descriptors were certified without any correction.
10. **Training-free status is measured, not declared** (Phase 7.9, restated). The project's own verifier compared the author's literal "zero training" against itself. That happened to be true this time; one version earlier it was false.

---

## What arah does not claim

- Rebuild reproducibility covers **weights**, not forward-pass kernels.
- The holdout guard is honest bookkeeping, not security. Deleting the store resets it locally, but the reset is visible.
- A theorem link certifies the **mathematical statement**. It does not certify that a model built with it is accurate.
- Formal float proofs of whole-LLM forward passes, and verified compilation in general, remain research problems. arah records which layer each claim covers.
