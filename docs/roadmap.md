# arah roadmap

This roadmap is built from three studies done on 2026-11-30:

- an audit of a real written-weight research codebase that was built without a framework;
- a review of the 2024–2026 literature on weight-space programming, compilation, verification, adaptive evaluation, provenance and reproducibility;
- a study of a Lean-formalized mathematics catalogue and of current LLM architectures.

Each item below names the **failure it prevents** and the **evidence** behind it. Items marked
*beyond current practice* are things we found no existing tool doing.

Status legend: ✅ done · 🔨 in progress · ⬜ planned.

**How to read this document.**

1. [Lineage, and what is actually new](#1-lineage-and-what-is-actually-new): where arah sits.
2. [The whole picture: one loop](#2-the-whole-picture-one-loop): the loop arah runs instead of training, a worked example, and a map of the components that make up the loop.
3. [Components, in dependency order](#3-components-in-dependency-order): one section per component, each with its purpose, evidence, design and status.
4. [Build order](#4-build-order): which component is built when, and why.
5. [What arah does not claim](#5-what-arah-does-not-claim).

Earlier versions of this roadmap were organised by phase (Phase 1 to Phase 9, plus cross-cutting sections). Every component below keeps its old phase number in parentheses, and numbered items keep their old numbers, so references such as "Phase 8b" or "Phase 7.6" in earlier commits and plans still resolve. The full mapping is in [Component IDs and old phase numbers](#component-ids-and-old-phase-numbers).

## 1. Lineage, and what is actually new

- **Networks that write networks' weights are old.** Schmidhuber's 1991 *fast weight programmers* had a slow network learn to program another network's weights through outer products ([overview](https://people.idsia.ch/~juergen/fast-weight-programmer-1991-transformer.html)). Linear Transformers have been shown to be fast weight programmers ([Schlag, Irie & Schmidhuber 2021](https://arxiv.org/abs/2102.11174)). Compilers such as Tracr and ALTA write weights from programs. arah does not claim the idea.
- **What is new is the programmer and its accountability.** An LLM, a person or a mathematical derivation now writes the weights, through recipes that a human or tool can read. arah's contribution is the engineering that makes those weights trustworthy:
  - provenance down to the region of a weight;
  - claims the author cannot promote themselves;
  - bit-identical rebuilds;
  - detection of hidden training;
  - honest evaluation with controls;
  - theorem links that are actually checked.

  None of the systems above provides this layer.

## 2. The whole picture: one loop

Every component in this roadmap is one part of a single loop. Training has a fixed shape: data → loss → gradient → update, repeated for epochs. arah keeps that shape and replaces each piece:

| Training loop | arah loop | Where it lives |
|---|---|---|
| Random initialisation | **Written structure**: recipes, inherited donor parts, compiled programs, exact math | CORE, INH, SRC (Phases 1, 7, 5) |
| Loss on a batch | **Contracts plus a three-tier evaluation**: practice, gate and a sealed holdout | EVAL (Phases 3, 8) |
| Gradient | **Located feedback.** Which region, unit or constant causes which failures, measured by forward-only attribution, ablation and probes, and written as fix-it errors the LLM can act on | FB (Phase 8b), using EVAL, INH and RUN (Phases 3, 7, 8) |
| Optimizer step | **A proposed edit with a reason**: an overlay (set, add or mul), a transplant, growth, or a closed-form solve that arah computes and labels as *fitted* | CORE, HIST, INH (Phases 1, 2, 7) |
| Early stopping, regularisation, model selection | **Anytime-valid gates against matched-noise controls**, a capacity diagnosis, selection-deflated curves, and value-of-information stopping | EVAL, RUN, CAP (Phases 3, 8, capacity) |
| Loss curve | **Honest curves**: gate best-so-far against the control band, with sealed-holdout markers | RUN (Phase 8) |
| Checkpoint | **A self-verifying checkpoint that rebuilds from recipes**, with full provenance | CORE, HIST (Phases 1, 2) |

Two notes on wording:

- **"Zero training needed"** means arah is built so that, almost always, no gradient-descent loop is needed. It does not mean arah forbids training or inference.
  - **Inference is the main instrument.** Forward passes are how arah checks which weights and numbers are right (FB, Phase 8b), and they are metered rather than avoided.
  - **Numbers estimated from data are allowed.** A closed-form least-squares head or a calibration is labelled *fitted*.
  - **Training is a supported, first-class step.** It is for the rare case where it genuinely helps: a short fine-tune of one region, or distillation. It is recorded with full provenance (optimiser, steps, data hash, seeds) and labelled *trained*, so claims stay honest.
  - **arah-bench measures how often training is actually needed.** The aim is 99–100% of runs without it.
- **Underfitting and overfitting become measured quantities** instead of a sweet spot found by hand. Underfitting shows up as a capacity diagnosis with growth suggestions (CAP). Overfitting shows up as the gap between practice and gate, the selection-deflated curve, and holdout markers (EVAL, RUN).

### Walkthrough: "build the AI for my rambutan-picking robot"

A user tells a mid-tier LLM:

> "Build the vision and grasp model for my rambutan-picking arm. Here is my robot setup (camera intrinsics, 6-DoF arm, gripper), some labelled rambutan images, and two open models I have: a general object detector and a depth estimator."

The LLM drives arah. Each step uses one part of the system.

1. **Setup.** `arah.run` creates the task.
   - The images are split into **practice, gate and a sealed holdout** by content hash (EVAL, Phase 3).
   - The user's limits become a `Budget`: epochs, tokens, forward passes, cost and time (RUN, Phase 8).
   - The preflight planner reports how many candidate edits that budget can actually decide.
2. **What can be written exactly is written exactly.** Camera projection and arm kinematics are geometry, not learning.
   - The LLM writes them as recipes: rotations as `givens`, plus translations and projections.
   - arah proves them with **exact contracts** against an independent reference, such as forward and inverse kinematics round trips (CORE and EVAL, Phases 1, 3).
   - These weights never drift, and their claims can reach *checked*.
3. **What already exists is inherited, not retrained.** The LLM calls `arah.donor.open` on both models.
   - It reads the **bounded inspection summaries** and selects the detector backbone and the depth trunk (INH, Phase 7).
   - Each selection is a record with **matched random and magnitude-only controls**.
   - Each transplant carries a **local-equivalence contract**.
4. **The task-specific part starts small and grows when measured to need it.** The ripe-versus-unripe head and the grasp-point head start as written structure:
   - a colour-space rule as an exact construction;
   - a linear head solved in closed form, labelled *fitted*.

   When `diagnose_capacity` reports the head saturated, the LLM **grows it without changing its behaviour**, then continues (CAP).
5. **Epochs.** Each epoch the LLM receives a **deterministic brief** (RUN, Phase 8) containing:
   - state;
   - the frontier of best recipes;
   - "do not repeat" failure signatures;
   - located feedback (FB, Phase 8b): for example, "62% of gate misses are occluded fruit; units 40–47 of head layer 2 fire on leaves".

   It proposes a few small edits. arah:
   - **blocks rule-breaking actions** with fix-it errors;
   - runs the cheap-first **cascade**;
   - **commits only when an edit beats both the incumbent and matched noise** under an anytime-valid gate.

   arah does the numeric tuning: closed forms and guarded sweeps. The LLM chooses structure. Every commit lands in the edit history (HIST).
6. **The curves show the truth.**
   - Gate best-so-far rises against the random-edit control band.
   - The practice–gate gap flags overfitting early.
   - Holdout ✓/✗ markers appear only when the budget allows.
   - The run stops when value-of-information says another epoch is not worth its cost.
7. **The result is accountable.** `save` writes a self-verifying checkpoint. `audit` shows, for every weight:
   - written, fitted or inherited;
   - which donor it came from;
   - why it exists;
   - which claims are checked (CLAIM).

   **arah-bench** (BENCH) has already measured how often this harness lets a mid-tier model reach the frontier model's result, so the user knows how much to trust the run.

Everything in this walkthrough maps to a component below. Anything that does not fit the loop does not get built.

### Component map

Each component consumes what earlier components produce. Read top to bottom, this is also the dependency order of section 3.

| ID (old phase) | Component | Consumes | Produces | Loop step it serves |
|---|---|---|---|---|
| **CORE** (1, 2b) | Recipes and weights | Constructions, constants with a basis, imported tensors | Deterministic weights with provenance, self-verifying checkpoints, drift detection | Initialisation; checkpoint |
| **HIST** (2a) | History: transactions and commit DAG | Staged edits from CORE | Atomic commits, `log`/`diff`/`blame`/`revert`, per-edit harness records, diff alarms | Optimizer step (recorded); checkpoint |
| **EVAL** (3) | Contracts and evaluation | Models from CORE/HIST, datasets, oracles | Contract results, controlled comparisons, three data tiers, anytime-valid verdicts | Loss; early stopping and model selection |
| **CLAIM** (4) | Claims and theorem links | Evidence records from EVAL, theorem catalogues | Evidence-gated claims, capability states, rendered reports, signed provenance | Model selection; the final report |
| **INH** (7) | Inheritance: donors, selection, transplant, compression | Pinned donor models, EVAL controls | Selection records, transplants with equivalence contracts, function-preserving growth, compressed weights with exact error | Initialisation; optimizer step |
| **FB** (8b) | Located feedback | Practice data, forward passes, EVAL controls | Ranked findings with locations, effect sizes and e-values; arah-run fits; reach traces | Gradient |
| **CAP** (cross-cutting) | Capacity | FB signals, INH donors and growth | A capacity diagnosis, growth and sizing suggestions | Regularisation (underfitting) |
| **TGT** (cross-cutting) | Targets and profiling | Declared deployment targets, exported models | Per-target measured latency and memory, mapped back to regions and blocks | Loss (efficiency objective); gradient (efficiency findings) |
| **RUN** (8) | Runner: epochs, budgets, curves, briefs, action interface | Everything above | Epochs, commits, the brief, honest curves, stopping decisions | The training loop itself |
| **ARCH** (9) | Architecture: ArchSpec and ArchOp | INH inheritance maps, FB findings, TGT profiles, RUN | Typed architecture diffs with computed equivalence classes, a Pareto archive | Optimizer step at the architecture level |
| **XFER** (6) | Cross-model transfer | Two or more models, paired data | Fitted alignments with controls; transfers baked exactly into weights | Initialisation (from another model) |
| **SRC** (5) | Compiled sources and agents | Programs, theorems, edits from other tools, an MCP client | Recipe sources with their own oracles; an agent server | Initialisation; the action interface |
| **BENCH** (8.12, 8b.9, 9.7) | arah-bench | RUN with every arm and control | Pre-registered measurements of whether the harness works | Validates the whole loop |

## 3. Components, in dependency order

> **Case study: a downstream donor compiler (2026-11-30).** A downstream project built an analytical donor compiler with no training:
> - it deduplicates a 2.3 GB pretrained donor at exactly zero error;
> - quantizes 2,708 weights to per-channel INT8;
> - rebuilds a runnable model with a written scorer embedded.
>
> Measured results: disk −78%, weight VRAM −74%, peak VRAM −39%, cold load 1.85× faster. The comparison harness was matched and the parameter partition was exact.
>
> Its headline accuracy claim, however, came from a small written selector choosing among inherited candidates. That claim was underpowered and could not be checked afterwards. Each gap is something arah would have caught, and each lesson now amends the component that owns it:
>
> | # | Lesson | Landed in |
> |---|---|---|
> | 1 | Partition certificates for donor compilers | INH.6 (Phase 7.6) |
> | 2 | Record every candidate's outcome, not only its signal | INH.3 (Phase 7.3) |
> | 3 | A verdict for "written selector over an inherited pool" | INH.9 (Phase 7.9) |
> | 4 | Composite comparisons cannot credit one factor | EVAL.9 (Phases 3, 8) |
> | 5 | Honest panel statistics | EVAL.14 (Phases 3, 8) |
> | 6 | Reach tracing | FB.10, used by CLAIM and CAP |
> | 7 | Donor-aware holdouts and an exposure ledger | EVAL.15, INH.1 (Phases 3, 7.1) |
> | 8 | Claims bound to artifacts | CLAIM.3 (Phase 4) |
> | 9 | Multiplicity applies to certification too | CLAIM.4 (Phases 3, 4) |
> | 10 | Training-free status is measured, not declared | INH.9 (Phase 7.9, restated) |
>
> The same project also supplied the capacity evidence in CAP.3. Its compiler is the baseline that INH milestone 7a must exceed (see [Build order](#4-build-order)).

---

### CORE: Recipes and weights (Phase 1 ✅, Phase 2b ⬜)

**Purpose.** Every weight comes from a deterministic, serializable recipe with provenance. Checkpoints verify themselves, and hidden training is detected. This prevents raw number dumps, constants with no rationale, "reproducible" weights that differ by machine, and "zero training" that is asserted instead of measured.

**Evidence.** The audit found three hand-rolled hash copies using two different schemes, and "zero training" stated as a hard-coded literal. NumPy uses SVML on AVX-512 and PyTorch disclaims cross-platform reproducibility. A CUDA f16/bf16 cast gives NaN bits `0x7fff` where the CPU gives `0x7e00`/`0x7fc0`.

**Design, done (Phase 1).**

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

**Design, planned (Phase 2b ⬜).** These extend the recipe format so that the edits the runner (RUN) and inheritance (INH) propose can be stated directly.

- **Edit-shape constructions** matching how weights are actually edited: `rank_one`, `low_rank`, `project_out`, `scale_rows`/`scale_cols`, `permute`, `sparse_table`, `block_diag`, `band`/`tril`, `rope`, `hadamard`, `centering`, `index_table`, `stack`, `alias`. Evidence: W-ISA 2611.13232, ROME/MEMIT, and the Qwen edit in the MIT "Sparks" study.
- **Value-relative overlays** (`delta`, `project_out(current)`), so an edit can be stated relative to the current weights and still rebuild deterministically.
- **Symmetry-aware edits.** Permuting experts permutes the router rows, the selection bias and the hash table with them, checked by an equivariance contract. Tied and aliased weights stay tied.
- **Origins beyond authored and imported.** *Fitted-at-inference* components, such as statistics estimated from the input, are first-class, labeled and **never stored as written weights**. Any metric citation requires an ablation that compares against the written-weights-only model. *Beyond current practice.*
- **Algorithmic stages as provenance objects**: unrolled solvers, Sinkhorn, mirror-descent, projections and annealing. Each records its iteration budget, tolerance, stopping rule, residual certificate (including Lean-verified `mirror-descent-barriers` convergence bounds from `../solved`) and whether it converged. Following the deep-unfolding guidelines (2512.03768), an `unroll(step, K)` recipe is checked against K solver iterations.
- Lazy, memory-mapped imports and layout-aware regions are also Phase 2b items. They are specified with donor handles in INH.1.

**Status.** Phase 1 is done ✅. It passed 10 task reviews and a whole-branch review (831 tests, property-based, shuffled order, CUDA). That review benchmarked a 200M-parameter model: save 1.3 s, load 3.1 s, verify 1.9 s, `audit` 0.09 s, full `drift` 0.34 s. Logged follow-up: `Recipe.materialize` still peaks at several times the tensor size for a single huge tensor; chunked evaluation is next. Phase 2b is planned ⬜.

---

### HIST: History, transactions and the commit DAG (Phase 2a ✅)

**Purpose.** Replace the training loop's invisible updates with an inspect → propose → check → evaluate → commit loop in which every edit is an atomic, recorded transaction. This prevents lost edit history, half-applied edits, edits that secretly used forbidden tools, and sparse backdoors that slip through review.

**Evidence.**
- wsplab found editors secretly running forbidden forward passes.
- Backdoors have been implanted with 6 parameters or 0.02% of the weights (2611.17395).
- Gradient hooks miss deepcopies, `functional_call` and other processes.

**Design.**

1. **Edit transactions and a content-addressed commit DAG**, with `log`, `diff`, `blame`, `checkout`, `revert` and `branch`. Ref updates use compare-and-swap; writes are atomic.
2. **The gradient-informed label has three values: detected, declared, unknown.** Hooks miss deepcopies, `functional_call` and other processes, so values computed outside the module default to *unknown*.
3. **Per-edit harness record**: which tools were allowed, how many forward passes were used and how many eval queries were spent.
4. **Diff alarm for sparse, high-magnitude edits**, against backdoors of the size cited above.
5. CLI: `arah log | show | diff | blame | checkout | verify | fsck`.

**Consumers.** RUN commits through HIST. FB reads diffs, `blame` across history, and `revert` to measure the effect of reverting each committed edit; Milestone 5 extends HIST with **behavioral patch composition** (detecting cross-edit interference) and **e-value-gated behavioral `git-bisect`** to pinpoint regression-inducing commits automatically. INH and ARCH record their lineage here.

**Status.** ✅ Done (Phase 2a: Phase 2 bullets 1, 4, 5, 6 and the CLI). The remaining Phase 2 items are Phase 2b, listed under CORE and INH.1.

---

### EVAL: Contracts and evaluation (Phase 3 ✅)

**Purpose.** Give the loop an honest loss: contracts for what can be checked exactly, and a three-tier evaluation with matched controls for everything else. This prevents edits that are no better than noise, peeked-at dev sets, reused holdouts, mismatched comparisons and evaluators that can be gamed.

**Evidence.**
- The main failure documented in the weight-space-programming literature is edits that are no better than matched noise (wsplab; replications).
- VNN-COMP 2025 saw floating-point verification results flip across hardware.
- AlphaEvolve-style systems are known to exploit verifiers ([Tao, 2025](https://terrytao.wordpress.com/2025/11/05/mathematical-exploration-and-discovery-at-scale/)), and one reported "5×" speedup was really 1.02×.
- The case study's headline claim was underpowered and its comparisons varied several factors at once (lessons 4, 5 and 7).

**Design.**

1. **Contracts** check shapes and dtypes, invariances and equivariances, identities against independent references, and stability. Tolerances come from dtype and condition number.
2. **Oracle gates.**
   - *Independence* (traced): the oracle never receives the subject's parameter tensors.
   - *Falsifiability* (seeded mutations must make the oracle fail). This is the primary gate, because tracing misses direct tensor reads and C calls.
3. **Evidence kinds** that split today's single `checked` rung:
   - `sampled` (property tests);
   - `exhaustive(domain)` (full enumeration over finite float domains, as in Spec2Weights 2611.34711);
   - `bound-verified(tool, version, hardware)` (α,β-CROWN / auto_LiRPA, the VNN-COMP 2025 winner);
   - `model-checked` (Storm/PCTL for policies; accuracy-only repair broke safety in 2611.11604).

   Each kind carries a replayable counterexample and its environment, because VNN-COMP 2025 saw floating-point results flip across hardware.
4. **Two-layer claims** are specified in CLAIM.5.
5. **Per-edit matched controls and WSP-12 baselines.** Each edit is compared with a matched random overlay of the same region, size and norm distribution, plus **WSP-12 mandatory baselines**: an **inference-only** arm (prompting/steering without weight edits) and a **mechanical edit** baseline, alongside whole-model random, shuffled and zeroed controls. Verdicts include `no_fix_found`, `not_significant`, and `elicited_by_inference_only`.
6. **Anytime-valid commit gating.** Dev data is peeked at constantly, so commit decisions use paired e-processes (`grapa_eprocess`, `paired_eb_eprocess`) and online e-GAI / e-LOND / `O(log t)` e-closure controllers (`OnlineEController`, `e_closure`; Lean-verified in `../solved` `online-elond-barriers`; CELEUS 2606.20820; Ramdas & Wang 2410.23614; Ville's inequality) rather than a per-step bootstrap CI. The bootstrap CI is kept for reports and labeled *fixed-horizon*.
7. **Holdout guard (single unified adaptive-reuse protocol).**
   - Returns *decision-only* feedback: pass/fail against a pre-registered threshold, with the score sealed in the store (Ladder; REUSE 2609.33180) under a single unified adaptive-reuse ledger (`ExposureLedger`) shared across all tiers and branches.
   - The budget is keyed by the dataset's content hash, across every branch.
   - The guard reports statistical power. For example, certifying a violation rate ≤ α with zero failures needs ⌈ln δ / ln(1−α)⌉ cases: 59 at 5%/95%, 299 at 1%/95%.
8. **Benchmark freeze specs and immutable pre-registered scorecards.** Content-addressed and citable. They record case and input hashes, allowed budgets, a freeze date and the effective sample size, and their reuse labels propagate into reports. Multi-gate scorecards are frozen immutably before evaluation, explicitly separating fresh post-cutoff tiers from regression tiers and preserving failed gates verbatim.
9. **Comparison records.**
   - Each arm records its inputs, information budget, compute budget, metric implementation hash and case set. Comparisons with mismatched case sets, unlabeled budget asymmetry or stale cached numbers are refused.
   - Every arm is marked *measured* or *cached*, with a cache key and input hash, so cached and measured numbers are never mixed unlabeled (was Phase 7.8).
   - Information budgets are matched by default. Each arm's inputs are converted from the same parsed source, which is better than common practice in the literature (was Phase 7.8).
   - **Composite comparisons cannot credit one factor** (case-study lesson 4; Phases 3 and 8). `arah.compare(..., factors=[...])` refuses to attribute a result to a single factor when the arms differ in several. It suggests the factorial or ablation arms that would.
10. **Protected metric names.** Established metric names can only be written by registered computations, so an internal score cannot be published under a well-known metric's name. Calibration is a separate, labeled empirical post-processor with its own dataset hash.
11. **Pipeline roles and generator–selector barriers.** Generator, reranker, judge and reporter are recorded separately, so a reranker's quality is never credited to the generator. Whenever a pipeline selects among K generated candidates, arah reports **both** the **generator solvability rate** (share of cases where `oracle@K` meets the bar) and the **conditional selector capture** on solvable cases—along with exact noisy-scorer regret ceilings ($2\varepsilon$) and Best-of-K diminishing-returns sample sandwiches (Lean-verified in `../solved` `generator-selector-barriers`)—so the LLM immediately knows whether to improve the generator or the selector instead of tuning a saturated selector. The tool also detects when a model appears in its own evaluation path.
12. **Stochastic discipline.** Declared seed sources, per-stage seeds, an execution-environment record, and independence or ESS accounting for ensembles.
13. **Four isolated data tiers** (was Phase 8.3).
    - **Practice** gives rich feedback.
    - **Gate** gives a decision plus a coarse bucket ([REUSE](https://arxiv.org/abs/2609.33180); [one-bit feedback](https://arxiv.org/abs/2606.11045)).
    - **Calibration** is a separate unseen split reserved exclusively for post-hoc confidence/temperature calibration, never mixed with selection or holdout.
    - **Holdout** is sealed, audited for zero cross-split similarity violations (and strictly post-cutoff for any inherited donor where temporal cutoffs apply), evaluated strictly once after checkpoint freeze, and shows only pass/fail markers against immutable pre-registered gates (failed gates stay recorded verbatim).

    The model never sees gate, calibration or holdout data during authoring.
14. **Honest panel statistics** (case-study lesson 5; Phases 3 and 8). Every panel mean comes with:
    - per-item deltas and sign counts;
    - a `mean_driven_by` field;
    - leave-one-out sign stability;
    - a metric floor, so two outright failures cannot average into an apparent gain.

    "Underpowered" is a default verdict that fires on sample counts.
15. **Donor-aware holdouts** (case-study lesson 7; Phases 3 and 7.1). Each donor records what it claims about its training data, with `donor_exposed="unknown"` as the default (see INH.1).
    - Evaluation items are labelled *fresh-to-author*, not *held out*, unless donor exposure is ruled out.
    - An **exposure ledger** counts every use of every item and blocks the label "sealed holdout" on reused items.
16. **Evaluator hardening & standalone certification** (was Phase 8.11). Winners are re-executed. Scoring is exact or interval-based. Degenerate solutions are checked for, because of the verifier exploits cited above. Claims of standalone execution are certified in an **isolated subprocess with `sys.meta_path` import-blocking** proving zero donor/external-teacher runtime dependency, paired with **complete end-to-end parameter accounting** (forbidding hidden frozen feature-extractor parameters).

#### Generalization by design, from a second case study

**The case study (2026-11-30).** A downstream project reported results that held on development data but failed on fresh data. A standalone model scored 0.641 on development data and 0.164 on fresh data, *below* its own untrained baseline. A compiled model's whole gain sat on development items: 82% of it came from one item, the same item that a design decision had been taken on. A selector's advantage changed sign across generator settings; it was negative in 8 of 18 cells, yet the best 2 cells were the ones reported.

The dominant cause was **adaptive reuse**. A 5-item tuning panel was queried 39 times, and 4 of those 5 items reappeared inside the "generalization" panel. Around 20–25 author-chosen constants were set against an effective sample size of about 4. A split check reported "0 violations" on a similarity metric, while the covariate that actually drove prediction had *zero* overlap between splits.

The items below make each of those failures detectable, or impossible.

17. **Single unified adaptive-reuse protocol: exposure is counted per decision, follows items through rebundling, and deflates the result.**
    - Every query of an item by a selection, tuning or design decision is recorded in one unified store-backed `ExposureLedger` shared across practice, gate, calibration, and holdout tiers.
    - When items are regrouped into a new panel, that panel inherits their exposure.
    - Reported effects are deflated by the selection that happened, using the selection-deflated estimate.
    - A panel whose items fed earlier decisions cannot be labelled *generalization*, *fresh* or *held out*.
18. **The degrees-of-freedom ledger counts author choices, not just fits.** Every free constant counts toward model complexity: fitted constants, and typed `author_choice` constants alike. The ledger is compared with the *effective* sample size (`N_eff = G m / (1 + (m - 1) ρ)` under intra-cluster correlation `ρ`, with saturated items discounted), and every linear/ridge smoother reports its exact **Y-randomization null $R^2$ floor**—scoped strictly to **`tr(P)/n` for idempotent projection smoothers ($P^2 = P$)** and **`tr(H^T H)/n` (`linear_smoother_null_r2`) for general ridge/linear smoothers $H$**—plus the exact **LOO leverage identity** `(yᵢ - ŷᵢ)/(1 - Hᵢᵢ)` (Lean-verified in `SplitLeakage.lean`). When `DoFLedger` and `certification_sample_size` detect a `data_starved` regime, the runner freezes undetermined constants and constrains authoring to low-DOF exact circuits or closed-form ridge/null-space fits instead of unconstrained neural heads.
19. **Leave-one-family-out and leave-one-generator-out are first-class designs.**
    - Clustered resampling by family, generator, donor, sequence-length bin or any declared grouping is the default, with exact **cluster-split memorization leakage floors** `p_coll ≥ f(1 - 1/m̄)` flagging unsafe random splits.
    - Reporting one mean over a panel that mixes splits is refused.
    - A written component validated on one generator's outputs gets a **claimable scope** limited to that generator until it is validated across generators.
20. **Shift and applicability domain are checked before evaluation.** arah checks covariate shift between tiers on several declared covariates (sequence length, recency, family and similarity metrics), not one.
    - With disjoint support on any covariate, the TV-shift envelope makes development numbers vacuous for the evaluation tier, and arah reports exactly that.
    - Weighted-conformal intervals are refused when the effective sample size n_eff < 1/α (the Kish-ESS triviality barrier, Lean-verified in `../solved`); a non-trivial interval is guaranteed only at n_eff ≥ 1/α². Shift is also bounded with a Wasserstein-1 interval (exactly checkable whatever solver produced the transport plan) through a Lipschitz bound, which stays informative under disjoint support where the TV envelope is vacuous.
    - For individual test inputs, arah computes the exact **McShane–Whitney Lipschitz minimax envelope** `[f₋(z), f₊(z)]` (width `≤ 2 L minᵢ d(z, xᵢ)`, Lean-verified in `SplitLeakage.lean`) to certify whether an input lies inside or outside the model's applicability domain.
    - Shift found becomes a finding, not a footnote.
21. **The certified configuration must equal the shipped configuration.** Every claim binds the digest of the exact configuration it measured: recipes, constants and selector settings. If the shipped model's digest differs, the claim does not carry over. Re-tuned constants make a new configuration that needs its own evidence.
22. **Stability gates run before any claim.**
    - Margins are reported in units of their own noise (seed and resample spread).
    - Pass/fail thresholds finer than the noise floor are refused.
    - A pre-registered threshold must come with a power statement.
    - A "pass by 0.008 standard errors" is reported as *inconclusive*, never *pass*.
23. **Calibration is its own claim.** Confidence or out-of-distribution claims must report:
    - discrimination (rank correlation and AUROC) next to calibration error (MAE/ECE);
    - correlation with nuisance covariates such as length;
    - every panel, not the best one.

    A single offset fitted on two items cannot be called *conformal*.

**Status.** ✅ Done.

---

### CLAIM: Claims and theorem links (Phase 4 🔨)

**Purpose.** Make every claim about a model traceable to evidence it cannot fake. This prevents self-declared "verified", numbers typed into reports, overstated capability claims, and theorem citations that do not exist or no longer match.

**Evidence.**
- Agents misattribute about 4 in 5 of their unsupported numbers (2610.38691), and their final reports are not dependable records (2609.20812).
- The audit found 7 of 41 cited theorem names that did not exist.
- In the case study, eight descriptors were certified without any multiplicity correction, and claim metrics were hand-copied (lessons 8 and 9).

**Design.** The status ladder itself (speculative → heuristic → checked → formal, with verifier-sealed rungs and downgrade on load) is done in CORE ✅. CLAIM builds on it.

1. **Capability registry ✅.** An evidence-gated state machine: not implemented → prototype → implemented-unvalidated → dev-validated → independently validated → competitive / superior *on a named frozen benchmark*. States are set only by promotion records that the tool reads from artifacts and re-verifies after serialization (`reverify`). They decay automatically when the evidence or config digest changes, and **executable `AssumptionSpec` assumption-dependency graphs** (`plan_revalidation`) compute the minimal set of capabilities/checks invalidated by any change.
2. **Report guard ✅.** Documents declare the claims they make, and every number is rendered from a verifier-sealed ledger record ID, never typed. Undeclared, unlinked-number, unreached-weight, or overstated claims fail the build, and `wsp12_checklist` / `require_wsp12=True` enforces mandatory **WSP-12 disclosure checklists**.
3. **Claims bound to artifacts ✅** (case-study lesson 8). Claim metrics cite an artifact digest plus a field path and exact configuration digest, never hand-copied numbers. Evaluation status is derived from the controls actually on file, so a selector with no oracle arm stays *heuristic*. Claims that cite recipes FB.10 finds unreached are refused.
4. **Multiplicity applies to certification too ✅** (case-study lesson 9; Phases 3 and 4). e-BH correction (`certify_claim_family`) extends from feedback findings (FB.7) to families of certified descriptors.
5. **Two-layer claims ✅** (was Phase 3). An exact statement over ℝ (its status comes from the theorem link) is kept separate from its float realization (what is bounded, the norm, the input domain, the method). The weight-level gap is computed **exactly**, because stored floats are dyadic rationals (`verify_weight_gap`), supporting **exact-fit in dyadic rationals $\mathbb{Q}$** for head-sized solves. Discrete decisions such as top-k and argmax carry exact `2δ` margin certificates (`certify_topk_margin`), paired with the **ULP-stability spectrum** (`check_sub_ulp_stagnation`) and Lean-verified `precision-diffusion-barriers` (`../solved`, bounding stage-1 multiplicative drift vs late-stage rounding floor $u_2$). *Beyond current practice.*
6. **TheoremSource adapters ⬜.**
   - **Lean catalogue adapter.** A static check of both registries, the toolchain, the manifest, the declaration and the statement-text hash yields `registered` (covering `../solved` entries including 40–50: `online-elond-barriers`, `generator-selector-barriers`, `precision-diffusion-barriers`, `attention-geometry-barriers`, `orthogonal-gauge-transfer`, `se3-frame-equivariance`, `spectral-graph-barriers`, `mirror-descent-barriers`). Only an **arah-run kernel audit** (`lake build` and `#print axioms` ⊆ {propext, Classical.choice, Quot.sound}) yields `audited`, with a receipt keyed by file hashes. Upstream changes mark links `stale`. That demotes the displayed status and stops reports from citing the link, but does not block commits. Unresolved names fail loudly.
   - **TorchLean adapter** (2602.22631). A `formal` claim can then be about the actual network, including finite precision.
7. **Provenance interop ⬜.**
   - Checkpoints can be signed unmodified with OpenSSF `model_signing` (Sigstore/DSSE/in-toto). The arah manifest is emitted as an in-toto predicate.
   - Export CycloneDX 1.7 ML-BOM and HF model cards generated from claims.
   - Export to claim graphs (RigorGraph, Mareforma).

**Status.** 🔨 In progress. Items 1–5 are done ✅ (built with EVAL); theorem links and provenance interop (6, 7) are planned ⬜ (see [Build order](#4-build-order)).

---

### INH: Inheritance by reasoning, not training (Phase 7 🔨)

**Purpose.** A user hands arah one or more pretrained *donor* models. An LLM, working through arah, reads them and decides which parts are worth keeping, then transplants and compresses those parts into a target. This does the work distillation and quantization do, but through reasoning and closed-form analysis, without a GPU training loop. It prevents selections that are no better than random, transplants that silently stop computing what they computed in the donor, and compression results that cannot be checked.

**Evidence.** Every step of this has published precedent; what is missing is the tooling. Examples:
- Selecting a subset of a larger model's weights: [Xu et al., ICLR 2024](https://arxiv.org/abs/2311.18823).
- Training-free pruning: Wanda, FLAP, SlimGPT, SliceGPT.
- Expert pruning: REAP, FN-Prune.
- Function-preserving growth: Net2Net, LLaMA Pro, MSG.
- Merging: TIES, DARE, Git Re-Basin.

Each comes as a one-off script. None records which donor weights were used, why, against which controls, or whether the transplanted part still computes what it computed in the donor. The case study (lessons 1, 2, 3, 7, 10) showed which records a real donor compiler needed.

**Design.** Items are split into two milestones: **7a, the donor compiler** (items 1, 2, 6, 8, 9) and **7b, selection, out-of-core dissection and cross-family synthesis** (items 3, 4, 5, 7, 10, 11, 12, 13).

1. **Donor handles: lazy, pinned and bounded** (7a ✅; includes the Phase 2b lazy-import and layout items).
   - `arah.donor.open(path, digest=…, budget_bytes=…)` reads the header only and streams the content digest. It never calls `read_bytes()` on a multi-gigabyte file and never uses `torch.load(weights_only=False)`.
   - Imports are lazy and memory-mapped, with shards treated as views of one logical tensor, as needed at DeepSeek-V3 scale.
   - Layout adapters give **logical names** for fused or packed storage (fused QKV, gated MLPs, MLA latent/rope, per-head interleaving, MoE expert stacks, TorchScript archives), and `reach()` shows what an edit to a packed tensor really touches. Blame reports how far an edit reaches when it touches a block-scaled quantized weight.
   - Tied and fused groups are tracked, so a transplant cannot silently break a tie.
   - `convert(src, to="safetensors")` streams the conversion and records the source digest.
   - Inside a recipe, `slice_of(imported_lazy(donor, unit), region)` rebuilds transplanted weights from the pinned donor, and blame points into the donor.
   - Each donor records what it claims about its training data, with `donor_exposed="unknown"` as the default; EVAL.15 uses this for donor-aware holdouts (case-study lesson 7).
2. **Inspection and representation grounding built for an LLM reader** (7a ✅, 7b ⬜).
   - `inspect(donor, units=…)` (7a) returns a compact, bounded summary of each module: shapes, norms, spectra (power-law α, stable and effective rank), outlier channels, the same statistics for an entry-shuffled baseline, and **which intermediate internal representations** (1D embeddings, 2D attention/pair maps, intermediate hidden states) the donor exposes—because a smaller donor exposing structured intermediate maps often beats a much larger donor exposing only final embeddings. Everything is labelled *descriptive*, and none of it can back a capability claim.
   - `ground(donors, practice, budget=…)` (7b) runs a single metered forward pass per candidate donor and evaluates exact Woodbury leave-one-out ridge probes across intermediate representations against matched random-projection controls, immediately ranking *which layer of which donor* already linearly carries each task signal (and flagging where no donor carries a required feature). *Beyond current practice.*
3. **Selection records with mandatory controls** (7b).
   - `select(candidates, signal=…, rule=…, controls=…)` produces a `SelectionRecord` holding:
     - the donor digest and the unit grammar;
     - **every** candidate's signal value, not only the winners, so the rule can be re-run;
     - **every** candidate's measured *outcome*, so the selection reports **capture fraction** = (picked − random) / (oracle − random) against random-pick and oracle-pick arms. Without the rejected candidates' outcomes, "the selector chose better" cannot be verified later (case-study lesson 2);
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
   - A selection justified only by reading, SAE features or knowledge neurons stays **heuristic** until it beats these controls under the anytime-valid gate (EVAL.6).
4. **Transplants with local-equivalence contracts** (7b). `plan_transplant(...)` followed by `check_local_equivalence(plan, probes=…)` verifies that a transplanted unit, behind its interface maps, computes on probe inputs at the donor's input site what it computed in the donor.
   - With exact interfaces (identity, permutation, a certified rotation), the claim is **exact**.
   - With fitted interfaces, it is **empirical**, using n ≥ ⌈ln δ / ln(1−α)⌉ probes (59 at 5%/95%).
   - Local equivalence is never reported as whole-model quality; that is a separate claim.
5. **Function-preserving growth with float-level preconditions** (7b). These are *beyond current practice*; the papers state their guarantees over ℝ only. Each transform declares the conditions under which it is exact:
   - `widen_replicate`: dyadic splits only.
   - `insert_identity_block`: value-exact but not bit-exact, since −0 + 0 = +0, and inner activations must be finite because 0·∞ = NaN.
   - `permute_units`: bit-exact only for elementwise operations.
   - `rotate_residual`: orthogonality certified exactly (specified in XFER.3).

   Initialization-only methods (weight selection, depth up-scaling, Learngene) carry no function claim. CAP uses these transforms to grow a model that is too small.
6. **Compression as recipe steps with exact error** (7a ✅).
   - The weight-level error is computed **exactly**, since stored floats are dyadic rationals: Frobenius, max, ‖·‖₁ and ‖·‖∞. The spectral norm gets the rigorous upper bound `min(√(‖ΔW‖₁‖ΔW‖∞), ‖ΔW‖_F)`.
   - Formats span native `BF16`/`FP16`, per-channel INT8, group-wise symmetric INT8 (`group=64`), group-wise INT4, low-rank and exact `Keep`/`Drop`/`AliasOf`. Methods fall into three classes, which are recorded:
     - closed-form: SVD, round-to-nearest, magnitude;
     - calibrated: Wanda, ASVD, SVD-LLM, SliceGPT;
     - fitted: GPTQ, AWQ, SpinQuant. Fitted results are pinned by hash, because BLAS and LAPACK fits are not bit-reproducible.
   - **Causal sensitivity, step-aware mixed precision, and measured kernel latency, not weight error alone.** Per-tensor weight error can misidentify which module drives end-to-end drift (deep sequential residual trunks compound small per-layer errors across hundreds of blocks while noise-tolerant heads absorb much larger errors), and unfused dequantization or dynamic activation quantization can be slower per step than native BF16 Tensor Cores. Format selection therefore combines **leave-one-module-restored causal sensitivity** with **measured per-layer latency on the target hardware** (TGT), never assuming smaller bytes imply faster inference. For iterative/refinement pipelines, arah combines the ULP-stability spectrum with Lean-verified `precision-diffusion-barriers` (`../solved`, stage-1 multiplicative drift vs late-stage rounding floor $u_2$) to build **step-aware dynamic precision schedules**—running coarse early steps in fast quantized/BF16 Tensor Cores and promoting only precision-critical tail steps/layers to FP32 dequantized execution.
   - Function error is empirical and must be measured on probes **disjoint from the calibration set**.
   - **Partition certificates and complete end-to-end parameter accounting** (case-study lesson 1). A compression or deduplication result carries a certificate, not a ratio:
     - aliases found by content hash, not by hard-coded name patterns;
     - exact error per tensor and per module;
     - an `unaccounted` set that must be empty across the entire end-to-end runtime (forbidding hidden frozen feature-extractor parameters), paired with isolated subprocess `sys.meta_path` zero-dependency certification whenever standalone execution is claimed.
7. **Merges as multi-parent recipes** (7b). Each records its parents, the per-parent alignment, coefficients and seeds. The alignment step is exact; the averaging is empirical. Before merging, the ensemble-ambiguity identity (Krogh–Vedelsby) shows whether a merge can beat its best parent at all.
8. **Budgets and roles** (7a ✅).
   - `with_budget(forward=N)` meters forward passes by instrumentation, not by declaration. RUN's `arah.Budget` builds on the same meter.
   - Calibration data is its own dataset role. Using holdout data for calibration is refused, and calibration overlap taints later metrics.
   - Measured-versus-cached labelling and matched information budgets for comparison arms are specified in EVAL.9.
9. **Training-free certification by measurement** (7a ✅).
   - `certify_training_free(model, run=…)` detects optimizer steps, LBFGS or Adam inner loops, and backward passes during a run. There is no author-settable "zero training" field.
   - Inference-time optimization is legitimate, but it is labelled *fitted at inference*.
   - The verdict is `elicited-only` when the donor already had the capability and the target only exposes it, and `inherited` when a capability moves to a target that lacked it. Each verdict is checked against a donor-ceiling arm and a matched-noise floor.
   - A third verdict, **"written selector over an inherited pool"** (case-study lesson 3), covers the mechanism that actually worked in the case study. It is distinct from *elicited* and *inherited*, and requires:
     - a donor-at-matched-K ceiling, i.e. the donor given the same number of samples;
     - a random-pick arm.
   - Evidence (case-study lesson 10): the project's own verifier compared the author's literal "zero training" against itself. That happened to be true this time; one version earlier it was false.
10. **Signal discipline** (7b), from the formal math catalogue:
    - Spearman–Brown replicate counts for stable importance scores.
    - The surrogate-paradox cone (ρ₁² + ρ₂² > 1) before a proxy chain is trusted.
    - Smith-rule cascades: cheap signals first, expensive ablations last.
    - Value-of-information stopping.
    - A χ²/ESS Goodhart bound on top-k proxy selection.
11. **Rationale bound to evidence** (7b). `Rationale(author, text, inputs=<digests of the records read>)` ties an LLM's stated reasoning to exactly the inspection and selection records it saw. Every free hyperparameter (k, rank, bits, thresholds) needs either a reason or a guarded sweep record.
12. **Distillation, multi-objective representation transfer, and short fine-tunes** (7b) are supported steps on the labelled *trained* pathway. Before transfer, arah runs a **pre-flight teacher signal audit** (`surrogate_paradox_check` $\rho_{TS}^2 + \rho_{SY}^2 > 1$, `ground()` Woodbury LOO probes, and `linear_smoother_null_r2`) to refuse noisy single-input teacher targets and recommend richer intermediate/multi-context representations. Its minimum record is:
    - teacher and student-init digests;
    - trainable regions;
    - data and teacher-cache hashes;
    - optimizer configuration, steps and seeds;
    - hardware;
    - a **mandatory 3-arm teacher ablation** at matched budget (**`ground-truth`-only** vs **`unfiltered` teacher** vs **`soft-confidence-weighted` teacher**), because noisy teacher pseudo-labels or hard binary gating can actively degrade global generalization relative to clean targets.

    A distilled model can never be presented as written.
13. **Out-of-core partial-model dissection, surgical subgraph compilation & cross-family mechanistic synthesis** (7b; *beyond current practice*). Enables an LLM to inspect, selectively activate small slices of, and synthesize strengths across giant heterogeneous donors (e.g. combining DeepSeek-style MLA/MoE, GLM-style dense/GQA, and Kimi-style long-context/MoE models) on consumer hardware (e.g. 8 GB VRAM GPU + 16 GB system RAM) where no full donor fits in memory:
    - **Zero-forward static circuit & expert geometry** (`0 VRAM`, `< 512 MB RAM`): streamed virtual QK/OV and MLA latent circuit spectra (`W_Q^T W_K`, `W_O W_V`, `W_DKV`/`W_UK`/`W_UV`, checked against Lean-verified `attention-geometry-barriers` in `../solved`), MoE router cosine geometry, inter-expert principal angles, dead/redundant expert detection, and single-pass `O(mn)` Schur spectral-norm & depth-`L` residual perturbation amplification certificates (`WeightPerturb`).
    - **Progressive surgical subgraph compilation ladder**: instead of an all-or-nothing cliff between a heavy donor and a tiny student from scratch, uses `trace_reach`, `donor.stream`, `ground()`, and leave-one-unit-out causal sensitivity to extract the minimal load-bearing donor subgraph (`100% -> 50% -> 20% -> standalone`), verifying quality, latency, and VRAM at every rung while replacing non-essential subnetworks with zero-parameter exact circuits (`SRC`/`ARCH`) and $O(1)$ hashed motif tables.
    - **Out-of-core streaming slice & sparse-MoE activation (`arah.donor.stream`)**: streams one block or `[a..b]` window at a time from mmap (`Donor.view()`) into a strictly budgeted VRAM staging buffer scheduled by TGT's exact live-buffer schedule (`one-shot-registers`), running a compact Kiefer–Wolfowitz D-optimal probe set (`ExperimentalDesign`) and caching compact boundary activations `H_l` on disk while evicting block weights back to `resident_bytes == 0`. For MoE blocks, runs the tiny router first and **pages only the triggered active expert byte-ranges off disk**, skipping 90–97% of the checkpoint while producing bit-exact activations, per-expert skill/routing maps, and single-head/single-expert causal ablations.
    - **Cross-tokenizer anchor alignment & comparative dissection (`arah.donor.compare_donors`)**: aligns heterogeneous vocabularies via UTF-8 byte-span / semantic anchor pooling, compares layers across different architectures and widths via debiased linear CKA (with Lean-verified `orthogonal-gauge-transfer` Theorem 5 CKA-vs-direct-transfer decoupling warning), canonical principal angles, and Procrustes residuals, computes marginal information gain across donors (`PortfolioBounds`), and computes the exact **multi-target Bayes-conflict floor** `C(π, P, y)` (`DistributionShift`) to distinguish complementary circuits (safe to project/graft) from conflicting skills (must be routed via an MoE gate or dedicated `ARCH.3` branch rather than averaged).
    - **Training-free cross-family synthesis & Beyond Plato's Imprint**: translates mechanistic profiles (effective rank -> MLA `d_c`, head entropy -> GQA/sliding-window split, expert co-activation -> compact MoE topology) into a novel target `ArchSpec` sized for the user's GPU (`ARCH` + `TGT`), runs automatic sink/geometry preflight + spectrally whitened trajectory Procrustes (`XFER`), and imprints multi-donor skills sequentially into preserved joint activation null spaces (`FB.4` `null_space_fit` + `arah.xfer.imprint`) across `W_down`, `W_O`, and MLA projections using multi-phrasing D-optimal keys and Woodbury/PRESS auto-$\lambda$. Verifies discrete top-k token stability via exact `2δ` argmax margin certificates (`WeightPerturb` + `CLAIM.5`) and proves the unplugged recipient runs 100% standalone via **isolated subprocess `sys.meta_path` zero-donor certification**.
    - **Epistemic honesty guard**: partial-slice outputs are tagged `"static-weight-only"` or `"local-slice-activated"` (never `"end-to-end-verified"`); superiority claims require full end-to-end execution of the synthesized compact model on sealed `EVAL` tiers against matched controls.

Licensing is out of scope. The project using arah owns license compliance for its donors; arah records only donor provenance (digests and sources).

**Status.** 🔨 In progress. Milestone 7a (donor compiler: items 1, 2 (`inspect`), 6, 8, 9) is implemented ✅; milestone 7b (selection, transplant, growth, merges, representation grounding, out-of-core partial-model dissection & cross-family synthesis) is planned ⬜.

---

### FB: Located feedback, the part that replaces the gradient (Phase 8b ✅)

**Purpose.** Tell the LLM *where* the errors are, *which* units, regions or constants cause them, *which numbers are right*, and *which need tuning, in which direction and by about how much*. Do it with forward-only causal measurement and closed-form math, not gradient descent. This prevents blind edits, LLM-written guesses presented as feedback, and fits that silently overfit by stacking.

**Evidence.**
- Locating the error is what matters. Given an error's location, LLMs fix far more: +43.9 points, against +20.4 with a random location ([Tyen et al.](https://arxiv.org/abs/2311.08516)).
- Several candidate locations beat one. [FLARE](https://arxiv.org/abs/2606.03852) took DeepSeek-V4-Flash from 76.6 to 89.7 on LiveCodeBench by searching 10 candidate locations instead of one. The same study found no evidence that small models gain more (Qwen3-8B got worse).
- LLM-written critique was the *worst* feedback type tested ([FeedbackEval](https://arxiv.org/abs/2504.06939)). So **arah computes the feedback; the LLM does not write it**.
- We found no tool that gives a weight-writing LLM located feedback with controls and multiple-testing correction. The pieces exist separately; arah combines them. *Beyond current practice.*

**Design (`arah.fb`).**

1. **Findings with counterfactual previews, not prose.**
   - Each epoch, arah emits ranked findings, one per line, each with:
     - a location;
     - an effect size with an interval;
     - the matched control;
     - an e-value;
     - stability across a split;
     - a suggested edit family;
     - what was already tried there;
     - **pre-computed counterfactual previews** for the top legal structured edits (predicted practice delta, exact `df(λ)` cost, exact collateral-drift bound on already-passing items, and `TGT` target-hardware latency delta), so a mid-tier LLM selects structural hypotheses from verified options instead of guessing numeric edits. *Beyond current practice.*
   - Showing what was already tried counters models' resistance to feedback ([2506.11930](https://arxiv.org/abs/2506.11930)).
   - Proposals cite the findings they address (`addresses="F9"`), and arah tracks **`location × construction` decomposition** (separating whether an edit failed because it targeted the wrong location vs wrote the wrong construction) and which kinds of finding actually lead to committed edits.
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
   - **exact-fit in dyadic rationals $\mathbb{Q}$** for head-sized linear solves (eliminating BLAS/LAPACK non-determinism and yielding bit-identical exact rational certificates);
   - **exact Woodbury / PRESS leave-one-out ridge solves** (`ridge_fit`), computing one SVD of the activation matrix and evaluating exact analytical LOO error and exact effective degrees of freedom `df(λ) = Σ σᵢ²/(σᵢ² + λ)` across the full regularization spectrum in zero extra forward passes, automatically locating the underfit/overfit sweet spot `λ*` (generalizing [RanPAC](https://arxiv.org/abs/2307.02251));
   - **null-space-projected zero-regression edits & sequential imprinting** (`null_space_fit`, inspired by [AlphaEdit](https://arxiv.org/abs/2410.02355), ICLR 2025 Outstanding Paper, and extended in `XFER` Beyond Plato's Imprint): projects closed-form layer updates across `W_down`, `W_O`, and MLA `W_UV`/`W_DKV` onto the joint null space (or Woodbury/PRESS auto-$\lambda$ regularized near-null space) of preserved background and prior-donor activations `K₀` using multi-phrasing D-optimal keys, with an exact `arah._exact` collateral-drift certificate `‖(ΔW) K₀‖_F` and **behavioral patch composition** interference checks triggering `AssumptionSpec` smart revalidation. *Beyond current practice.*;
   - OBS-style layer reconstruction from activation covariance ([OBC](https://arxiv.org/abs/2208.11580));
   - bias correction ([Nagel et al.](https://arxiv.org/abs/1906.04721)).

   A **fitted-degrees-of-freedom ledger** shows the expected spurious fit accumulated across the run, so overfitting by stacking fits is visible. MEMIT-style edits are split: the closed-form update is *fitted*, and gradient-optimised targets are *gradient-informed*.
5. **Zeroth-order methods only where they are cheap.**
   - They are used for single constants and small regions.
   - MeZO needed about 100× the steps of fine-tuning ([2305.17333](https://arxiv.org/abs/2305.17333)). Repeated evolution-strategies updates count as *training* ([2509.24372](https://arxiv.org/abs/2509.24372)) and are not allowed.
   - arah keeps only one-off low-rank probes that test whether a region has *any* improving direction.
6. **Capacity and overfitting without training curves.** FB measures the capacity signals; the full list and the `diagnose_capacity` diagnosis are in CAP.2.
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
9. **Measured by arah-bench.** See BENCH.2.
10. **Reach tracing and causal component pruning** (case-study lesson 6). `arah.trace_reach(model, inputs)` sorts written weights into *reached*, *read-without-effect* (diagnostic-only) and *never read*. Paired with leave-one-component-out causal ablation on practice data, arah classifies every authored or formally verified component into four states: `retained_active`, `optional_diagnostic`, `pruned_harmful` (measured negative effect) and `pruned_unreached`. Formally verified mathematics is never exempt from end-to-end causal ablation.
    - CLAIM.3 refuses claims that cite unreached recipes.
    - It is also capacity feedback for CAP. *Beyond current practice.*

Efficiency findings join the same brief from TGT, and architecture-level findings from ARCH.4.

**Status.** ✅ Done (`arah.fb`: forward-only causal attribution, 2×2 location × construction decomposition, counterfactual edit previews, 1-ULP stability spectra, Woodbury/PRESS ridge, AlphaEdit null-space projection, exact dyadic-rational solves, Walsh–Hadamard epistasis, Kiefer–Wolfowitz D-optimal probes, correlated hit-portfolio envelopes, and e-BH finding selection).

---

### CAP: Capacity, so written models do not stay too small (cross-cutting ✅)

**Purpose.** Hand-written models drift toward being tiny, for example a few hundred parameters. Every number an LLM writes costs it attention and tokens. The size then reflects authoring effort, not the task, and capacity quietly caps what the model can learn to do. CAP makes size a deliberate, measured decision.

**Evidence.**
- Studies of LLM-written networks find them about 93% zeros and built as small sparse tables ([2611.16981](https://arxiv.org/abs/2611.16981), [2611.22055](https://arxiv.org/abs/2611.22055)).
- From the case study: inheriting a pretrained donor raised fold similarity from 0.29 to 0.86 in under an hour, with no growth step, and about 2×10⁻⁶ of the reached parameters were authored.

**Design.**

1. **Authoring cost scales with structure, not size.**
   - Recipes describe large tensors in a few lines: `kron`, `block`, tiling, `from_function` programs, `imported` and donor slices, and compiled programs (SRC).
   - A 4096×4096 weight costs the author the same as a 4×4 one, so an LLM never has to choose "small" to save effort.
   - Following [Spec2Weights](https://arxiv.org/abs/2611.34711), authors write programs that build weights, not the weights themselves.
2. **A capacity check, done by measurement** (merges Phase 8b.6). `diagnose_capacity(model, practice)` reports whether the model is capacity-limited. Its signals, measured by FB without training curves:
   - a probe ceiling: a closed-form probe on cached activations, compared with the current head;
   - learning curves over practice-set size for fitted parts;
   - practice performance plateauing while edits keep failing in the same layers;
   - saturated activations, low effective rank of activations, and dead or collapsed units;
   - every candidate region already being used, with reached parameters taken from reach tracing (FB.10);
   - the practice–gate gap;
   - the effect of reverting each committed edit (via HIST).

   The RUN brief surfaces this as an explicit "capacity-limited" flag, with the suggested next actions below.
3. **Inherit capacity first** (INH). This is the primary answer to capacity, ahead of growth.
   - In the case study, inheriting a donor closed most of the gap with no growth step (numbers above).
   - The brief reports the authored-to-inherited ratio of the parameters that are actually reached, so the trade-off stays visible.
4. **Grow without losing what works.** Function-preserving growth (INH.5) widens or deepens a model while keeping its current behaviour exactly, using widen-replicate, identity blocks, masked insertion or residual rotation.
   - Growth is a normal edit: committed, recorded, and checked by the equivalence contract.
   - The authoring loop then continues with the added room.
5. **Sizing is an experiment, not a guess.**
   - A run can branch into size variants: the incumbent, plus grown width and grown depth.
   - Each variant gets the same budget, and arah compares them under the same gate and controls.
   - The brief reports which size won and by how much.
   - There are no scaling laws for written models yet, so arah measures where the size frontier is, task by task, instead of assuming one.
6. **Planning ahead.** The preflight planner reports parameters per layer next to the task's input and output dimensions. It warns when a design is narrower than the information it has to carry, for example a hidden width smaller than the number of distinct classes or features it must keep apart.

7. **Five distinct generalization diagnoses: underfit, capacity-limited, data-limited, corpus-memory-limited, and representation/inductive-bias-limited.**
   - When capacity diagnostics show room but more parameters or edits stop helping on fresh data while practice keeps improving, `diagnose_capacity` reports *data-limited*, not *capacity-limited*.
   - **Controlled capacity-vs-data scaling diagnostics** run `compact` vs `2×` width on identical splits alongside `N` vs `kN` data curves: when doubling dense student width degrades generalization while a massive donor's corpus-scale statistical memory cannot fit through small sample counts, `diagnose_capacity` flags **`corpus_memory_limited`** *before* proposing wider dense layers—directing the loop toward retrieval-augmented external-memory hybrid blocks (`ARCH.1`) or surgical donor subgraph compilation (`INH.13`) instead of parameter bloat.
   - When scaling practice data across nested sample sizes collapses the practice–gate gap while unseen performance remains flat—or when the donor representation hits a Lean-verified **sharp TV-overlap ranking ceiling** (`AUC ≤ 1 - (1 - δ)²/2`, plus exact PR-AUC and Top-χ enrichment ceilings)—`diagnose_capacity` proves *representation/inductive-bias-limited*, directing the loop to switch donor representations (INH) or architecture (ARCH) instead of scaling parameters blindly.
   - Inheritance buys capacity, but it also brings the donor's exposure to public data. Until a post-exposure panel exists, an inherited model's generalization claims stay blocked at the exposure ledger.
8. **Probe-class-scoped certified capacity verdicts** (Lean-verified in `../solved` entries 37–39). Every verdict is explicitly scoped to the **tested probe class** (e.g. linear/ridge probe class on cached activations—certifying linear-probe saturation rather than impossibility for nonlinear heads) and comes with a certificate, not a heuristic:
   - *underfit (for probe class)*: a large ridge excess over the ridge optimum;
   - *capacity-limited (for probe class)*: the ridge optimum, or the Eckart–Young rank floor of the layer's best low-rank fit, stays high;
   - *data-limited*: a large leave-one-out gap, or effective degrees of freedom df(λ) high against n_eff.

   Optimal Brain Surgeon saliency is exact for layer-wise reconstruction ‖XΔw‖², not a Taylor approximation, so it certifies GPTQ-style pruning and quantization steps too.
9. **Certified output-change bounds** (`arah.bounds`). Exact ‖ΔW‖ (from `arah._exact`) becomes a per-layer bound ‖ΔW‖·‖x‖ over the declared inputs. A depth composition shows how much of the total bound each tensor accounts for, and an argmax-agreement certificate covers classifiers.
   - These results are proved over ℝ for affine and ReLU layers. GELU, SiLU, LayerNorm and attention need their own lemmas before arah claims them.
   - The composed bound is informative for small written models and vacuous at LLM depth; arah says which.
   - Float forward error is a separate bound.

**Status.** ✅ Done (`arah.cap`: probe-class-scoped capacity diagnostics, ERT-style editability scoring, controlled capacity-vs-data scaling with DoF freezing, and competing-hypothesis Shannon-MI/VoI/Smith diagnostic experiment planning).

---

### TGT: Targets and profiling, so efficiency feedback is about where the model runs (cross-cutting ⬜)

**Purpose.** arah includes a profiler, so the LLM learns *which part* of the model is slow or wasteful and can tune that part immediately. Efficiency becomes located feedback in the same loop as quality.

The trap it must avoid: people author on a PC and deploy on a phone, a Raspberry Pi or a microcontroller. A block that is cheap on a desktop GPU can dominate on an edge CPU, because memory bandwidth, cache and operator support all differ. So arah profiles **deployment targets**. The dev machine is just one target among them.

**Evidence.**
- Arm's own ExecuTorch guidance warns that timings describe the system that captured them and will differ elsewhere ([Arm](https://learn.arm.com/learning-paths/cross-platform/explore-model-artifacts-with-model-explorer/8-etrecord-etdump-overlays/)).
- FLOPs are a poor stand-in for measured efficiency ([Efficiency Misnomer](https://arxiv.org/abs/2110.12894)).

**Design.**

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
   - Peak memory is decomposed into **weight memory vs per-stage activation memory**, using exact one-shot DAG minimum-register / live-buffer scheduling to flag live tensors retained across pipeline stages so the brief can suggest stage-boundary eviction or sparse attention when activations dominate compressed weights.
   - The brief can then say: "on `rpi5-int8`, block 7's FFN is 42% of p95 latency and memory-bound (roofline); Amdahl ceiling 1.7×; suggested ops: `drop_ffn_units`, `quantize`, `moefy_ffn`".
   - **Step-aware mixed-precision scheduling for iterative/refinement models** (`precision-diffusion-barriers`, `../solved`): combines per-step ULP-stability profiling with target kernel latency so coarse early steps run in fast quantized/BF16 Tensor Cores while only precision-critical tail steps/layers promote to FP32 dequantized execution.
   - Roofline classification marks each hotspot compute-bound or memory-bound, because the right fix differs.
4. **Efficiency is a gated objective, per target.**
   - Latency (p50/p95), peak memory, model size and energy where available are measured with repeated runs and confidence intervals.
   - Commits must improve the **Pareto front on the declared targets** and beat a matched random edit, under the same anytime-valid gate as quality (RUN and ARCH, Phases 8 and 9).
   - FLOPs are never accepted in place of a measurement.
5. **Deployment parity checks.**
   - The same recipe is exported for each target and its outputs are compared against the reference within a stated tolerance, so an edge runtime's numerical differences are caught before they are shipped.
   - Quantized or edge-specific variants are separate, recorded branches of the same lineage.
6. **For the LLM.**
   - Efficiency findings join the FB brief (Phase 8b), ranked by impact on the *declared* target.
   - A mid-tier model then tunes the part that matters on the device the user actually ships to.

**Status.** ⬜ Planned.

---

### RUN: The runner, run it like training (Phase 8 ✅)

**Purpose.** Weight authoring should feel like training. You set the limits, arah runs in **epochs**, and you watch the **curves**. arah's guidance, constraints and feedback carry the intelligence, so a fast, cheap model such as DeepSeek V4 Flash can still produce excellent models. RUN prevents rule-breaking agents, repeated failed edits, false commits from constant peeking, and curves that flatter the result.

**Evidence, honestly.**
- **No published work yet shows a mid-tier model matching a frontier model at weight-space programming.** On [WeightBench](https://arxiv.org/abs/2611.18553), DeepSeek v4-flash scored 0.215 against Opus 0.535, and 0 on writing networks from scratch. About a third of its runs were quarantined for breaking rules, not for lacking skill.
- **In evaluator-driven search, strong harnesses do let cheap models match frontier results.** Examples: [LEVI](https://arxiv.org/abs/2605.09764) on a 30B model, ThetaEvolve, [ACE](https://arxiv.org/abs/2510.04618), [RelayEvolve](https://arxiv.org/abs/2608.05651), and FrugalEvo reaching the state of the art for $0.55.
- **Interface design matters as much as model choice.** In [SWE-agent](https://arxiv.org/abs/2405.15793), the linter and the windowed viewer alone moved results 15 → 18%. A study of 39 open models found transport failures (36%) outweigh capability failures (17%) ([2609.21341](https://arxiv.org/abs/2609.21341)).
- **arah therefore shapes authoring as structured search.** It removes failure modes and then **measures** whether the gap closes (BENCH), without assuming it will.

**Design.** Item numbers match the old Phase 8 numbering.

1. **`arah.run(...)` and `arah.Loop(...)`, the training loop for written weights.**
   - **Budget.** `arah.Budget` caps epochs, edits, forward passes, gate examples, LLM tokens, USD, wall time and holdout checks.
   - **Epoch.** An epoch is one synchronous generation with a fixed resource quantum, measured by default in tokens, because proposals vary 16k–39k tokens each ([2610.23977](https://arxiv.org/abs/2610.23977)).
   - **Per-epoch cycle.** Each epoch runs: deterministic brief → K proposals → cascade → gate → commit → ledger compaction → curves → stopping check.
   - **Decision points.** All decisions happen at epoch boundaries, so optional stopping stays valid.
   - **Phased objective and constraint schedules.** Runs support staged phases (e.g. coarse structure before tightening stiff physical or safety penalties) so stiff constraints at initialization do not cause destabilizing early rejections; every phase transition is recorded in HIST.
   - **Exploratory multi-edit branches, behavioral bisect & `write-then-polish`.** Runs can open exploratory multi-edit branches (with `location × construction` attribution and **e-value-gated behavioral `git-bisect`** isolating regression-inducing commits) and support an explicitly labeled **`write-then-polish`** pathway (authoring exact/closed-form structure first, then optionally polishing a narrow region under full provenance and matched-budget controls).
2. **A structured action interface where breaking the rules is impossible by construction.**
   - **Actions.** The typed actions are `inspect` (bounded, paginated views), `probe` (the only way to run a forward pass, metered), `propose` (small value-relative overlays with a reason and expected effect), `acquire` (a **VoI-priced diagnostic action** reporting whether collecting new diverse data families, adding external retrieval memory, or extracting a surgical donor subgraph has higher value of information than further weight edits), `submit`, `note` and `finish` (`done | no_fix_found | impossible`).
   - **Validation.** Each action is checked before it runs. Bad actions get a fix-it error saying what to do next.
   - **State header.** Every response ends with one line of state.
   - **Strong models.** A sandboxed Python kernel is available as an opt-in mode for strong models only.
3. **Four isolated data tiers.** Specified in EVAL.13.
4. **A cascade, then an anytime-valid commit.**
   - **Cascade and multi-fidelity control variates.** Checks run from cheapest rejection to most expensive: static checks, contracts, practice probe, gate, holdout, ordered by Lean-verified Smith's rule `cₖ/(1 - rₖ)`. When cheap low-fidelity proxy scores (`c_Y`) and expensive gate checks (`c_X`) satisfy the exact phase-transition threshold `c_Y / c_X < (1 - √(1 - ρ²)) / (1 + √(1 - ρ²))` (`MultiFidelity.lean`), arah combines them as an unbiased control variate with optimal allocation `n₂*/n₁* = √(c_X ρ² / (c_Y(1 - ρ²)))` to cut gate variance under tight forward-pass budgets.
   - **Survivors.** Successive halving inside the gate decides which candidates continue.
   - **Commit.** A commit requires a paired e-process (EVAL.6) to beat **both** the incumbent **and** a matched random overlay.
   - **False commits.** The false-commit rate is controlled across the whole run with online e-value generalized alpha-investing (**e-GAI / e-LORD** with `O(log t)` **e-closure**, Lean-verified in `../solved` `online-elond-barriers`; [Zhang et al., ICML 2025](https://proceedings.mlr.press/); [Xu, Fischer et al., 2025](https://arxiv.org/abs/2311.06412)), preserving exact arbitrary-dependence online FDR control while re-investing wealth on genuine commits instead of suffering static e-LOND power decay over long runs.
5. **Control arms on every run (including WSP-12 baselines).**
   - **Random search.** A matched-budget random-search arm runs alongside.
   - **Independent sampling.** An independent-sampling arm runs at token parity.
   - **WSP-12 inference-only & mechanical baselines.** An inference-only arm (prompting/steering without weight edits) and a mechanical edit baseline run alongside every weight-editing claim.
   - **Scripted baseline.** An optional scripted baseline can be added.

   In replications, random edits often came close to LLM edits ([wsplab](https://github.com/Ahmedn1/wsplab)), so a run claims nothing until it beats these.
6. **Search structure that weak models need.**
   - **Frontier.** The frontier is a Pareto set of the best recipes, with branches as islands. It is shown in ascending score order with the best last ([OPRO](https://arxiv.org/abs/2309.03409)).
   - **Novelty.** Near-duplicate proposals are rejected by edit signature. Diversity was the largest ablation effect in LEVI.
   - **Active probe design and correlated portfolio accounting.** Under tight forward-pass budgets, arah selects which practice probes to evaluate next via **Kiefer–Wolfowitz D/G-optimal active design** (exact Sherman–Morrison rank-1 MI gain `½ ln(1 + vᵀ A⁻¹ v)` with an online Minoux–Leskovec optimality gap certificate; `ExperimentalDesign.lean`). For each epoch's `K` proposals, arah measures pairwise correlation `ρ` and reports the exact **equicorrelated batch MI loss** and **sharp two-sided correlated hit-portfolio envelope** (`PortfolioBounds.lean`), forcing island diversification whenever correlated proposals hit an irreducible ceiling; **Walsh–Hadamard interaction checks** detect non-additive edit epistasis when multiple edits are combined.
   - **Escalation.** Optional escalation to a stronger model happens only on stagnation. The default is single-model.
7. **Deterministic memory, written by arah, not the weak model.**
   - **The brief.** The per-epoch brief is built from the ledger: state, frontier, *do-not-repeat* failure signatures, lessons with helpful/harmful counts, unexplored regions, last-epoch funnel, failing practice items, FB findings, TGT efficiency findings and the CAP flag.
   - **Size.** It is bounded, and older history collapses.
   - **Why.** Self-reflection only works for stronger models ([Reflexion](https://arxiv.org/abs/2303.11366); [ACE](https://arxiv.org/abs/2510.04618)).
   - **Repeats and usage.** Exact repeats of failed edits are blocked. Whether the model actually used the brief is measured.
8. **arah does the arithmetic; the LLM chooses structure.**
   - **arah's job.** Numeric fitting is done by arah: closed forms, guarded sweeps, and exact constructions (FB.4).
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
10. **Principled stopping, Statistical CEGIS & VoI diagnostic planner.**
    - **When a run stops.** A run stops at the first of: a hard cap; patience; the value-of-information ceiling (√(Δ²+σ̃²)−Δ)/2 falling below the marginal cost; e-process futility; or holdout checks exhausted.
    - **Statistical CEGIS & VoI diagnostic experiment planner.** Synthesizes targeted counterexample probes (from exact contracts and zero-parameter `POCS`/symmetry circuits) and ranks candidate diagnostic experiments by expected value of information per forward pass.
    - **Before a run.** A preflight planner tells you how many candidates your budget can actually decide.
11. **Evaluator hardening.** Specified in EVAL.16.
12. **arah-bench.** Specified in BENCH.1.

**Status.** ✅ Done (`arah.run`: epoch-like authoring runner with isolated tiers, matched + WSP-12 controls, online e-GAI gating, exploratory multi-edit branches, Hedge / KL mirror-descent edit-family prior, deterministic bounded epoch briefs, VoI stopping, and behavioral `git-bisect`).

---

### ARCH: Architecture creation, e.g. "give it BERT, get a better BERT" (Phase 9 ⬜)

**Purpose.** An LLM working through arah proposes *architecture* changes, not only weight edits. The aim is a model that is better on the user's task: more accurate, faster, or both. Old weights are inherited into the new structure, so nothing restarts from scratch. ARCH prevents untracked architecture changes, equivalence claimed by the author instead of computed, and "better" architectures that do not beat random search.

**Evidence, honestly.**
- **LLM-discovered architectures have gained little so far.** Measured gains are 0.4–2 benchmark points at ≤400M parameters, from single runs, often with an LLM judge inside the fitness score. In [ASI-Arch](https://arxiv.org/abs/2507.18074), the gains shrank as the models grew. No independent replication exists.
- **Random search is a near-equal baseline whenever anyone runs it.** Examples: [Li & Talwalkar](https://arxiv.org/abs/1902.07638); [Yang et al.](https://arxiv.org/abs/1912.12522); random search 93.70 vs GPT-4-guided search 93.79 on NAS-Bench-201. Agents also recover under 20% of human architecture speedups ([2506.22419](https://arxiv.org/abs/2506.22419)).
- **Training-free architecture wins are mostly about efficiency.** Pruning BERT took 3 minutes for 2.0× fewer FLOPs and 1.56× lower latency at under 1% loss ([Kwon et al.](https://arxiv.org/abs/2204.09656)). Other examples: layer and head drops, MoE carving, local windows, and quantisation.
- **Mechanism swaps need a short training step.** RoPE, linear attention, MLA and new tokenizers are examples (LoLCATs, Liger, MHA2MLA). ModernBERT's core features needed 2T tokens of pretraining. And at matched data, DeBERTaV3 beats ModernBERT on accuracy ([2504.08716](https://arxiv.org/abs/2504.08716)).

So "a better BERT" honestly means one of two things: **Pareto-better at the user's operating point** (faster or smaller at equal accuracy), or a **trained-short** mechanism change that is labelled as such. Swapping to ModernBERT is a baseline to beat, not an arah result.

**Design.**

1. **`ArchSpec`: architecture as compositional data.** A canonical, typed DAG of blocks—supporting linear encoder/decoder stacks (e.g., BERT-class models), **retrieval-augmented / external-memory-native hybrid blocks** (a compact reasoning core coupled via lightweight cross-attention to an indexed/quantized external memory bank, decoupling reasoning weights from corpus-scale memorization), and **multi-branch multimodal graphs** (combining inherited vision/depth/language trunks with **zero-parameter exact constraint & symmetry circuits** such as `POCSProjectionLayer` alternating projections and Lean-verified `se3-frame-equivariance` camera/kinematics blocks plus written/fitted fusion heads). Each neural block declares:
   - its mixer;
   - its heads;
   - its FFN kind;
   - norm placement;
   - its position scheme;
   - its widths.

   The spec is content-addressed, with a hash of its forward code, and is recorded in every commit next to `model_class`. Blocks are built through a default-deny registry, as `@weight_function` is. Prior art for declarative architecture genomes: [STAR](https://arxiv.org/abs/2411.17800).
2. **`ArchOp`: a typed architecture diff.** Each op carries:
   - its preconditions, for example "pre-norm only" (SliceGPT-style rotation does not apply to post-LN BERT);
   - an **inheritance map** from old regions to new regions, via `slice_of(imported(…))` (INH.1);
   - an **equivalence class computed by arah**, never declared by the author: exact-bit, exact-value, approximate-training-free (with measured per-layer deviation), fitted (counted in the degrees-of-freedom ledger), trained-short, or retrained.

   Diffs, not whole models: diff-based LLM NAS raised the share of valid architectures from 50.6% to 66–75% ([2605.04903](https://arxiv.org/abs/2605.04903)).
3. **Starter op catalogue (encoders and multimodal DAGs).**
   - **Approximate, with optional least-squares repair:** `drop_head`, `drop_layer`, `drop_ffn_units`.
   - **Closed-form attention & latent KV compression:** `kq_svd_compress(layer, rank)` (exact closed-form joint `QKᵀ` low-rank compression with exact weight error certificate; [KQ-SVD](https://arxiv.org/abs/2512.05916)), `mha_to_mla(layer, kv_rank)` (joint KV SVD + contribution-aware partial-RoPE, evaluable training-free or paired with a labelled short fine-tune; [MHA2MLA](https://arxiv.org/abs/2502.14837), [TransMLA](https://arxiv.org/abs/2502.07864)), audited against Lean-verified `attention-geometry-barriers` (`../solved`).
   - **Closed-form depth-bypass rewiring:** `add_ridge_skip(src_layer, dst_layer)` (exact Woodbury-LOO ridge bypass from an intermediate peak-probe layer to eliminate deep-layer over-smoothing without training, guided by Lean-verified `spectral-graph-barriers` in `../solved`).
   - **Local attention:** `local_window(layer, w)`.
   - **MoE carving:** `moefy_ffn(E, k)`, with a fitted router.
   - **Fitted:** `quantize`; `early_exit(layer)` with a fitted head.
   - **Exact:** `widen_replicate`, `insert_identity_block`, `glu_morph` (an exact FFN → GLU morph using a gate bias), and `attach_exact_branch` (attaching zero-parameter `POCSProjectionLayer` alternating-projection constraint circuits or `se3-frame-equivariance` geometric/kinematic/algebraic branches with exact contracts).
   - **Trained-short only:** `linearize_attention`, `rope_convert`.

   `swap_donor(ModernBERT)` is a *baseline arm*.
4. **Located feedback at architecture level** (FB, Phase 8b). Each finding carries a matched control and an e-value:
   - the per-block share of latency on the target hardware (TGT), which gives each op's Amdahl ceiling;
   - layer, head and FFN ablation effects;
   - attention mass that falls outside a window;
   - FFN sparsity;
   - per-layer probe ceilings, which suggest early exit or layer drops;
   - Block Influence as a cheap pre-signal, confirmed by ablation.
5. **The search loop** is the same epoch runner (RUN, Phase 8):
   - K small ArchOps per epoch, each citing findings.
   - A cheap-first cascade: static cost → equivalence contract → latency micro-benchmark → practice → gate → holdout.
   - A **Pareto archive** over quality, measured p50/p95 latency, peak memory and parameters.
   - A commit must extend the front **and** beat a matched random ArchOp, under an anytime-valid gate.
   - Novelty is judged by mechanism signature, and there is **no LLM judge in fitness**.
   - **Matched-capacity architecture shootouts.** Candidate architectures are compared at strictly matched parameter count, matched donor representations, matched data and matched compute budget so true inductive-bias gains are never confounded with size or data.
   - The model is evaluated at its real size, not a proxy, because weights are inherited. That removes the proxy-to-scale instability ASI-Arch showed.
6. **Accountability.**
   - Lineage is a DAG of ArchSpec digests (HIST).
   - Every weight records whether it was inherited, transformed exactly, fitted, written or trained.
   - Every edit has a revert-delta on quality and latency.
   - The share of the improvement attributed to each op comes from a factorial design whenever several factors moved (EVAL.9).
7. **arah-bench, "better BERT".** Specified in BENCH.3.

**Beyond current practice:** computed equivalence classes with float preconditions, per-weight origin that survives architecture changes, matched-random architecture controls, anytime-valid Pareto commits, and architecture-level feedback with multiplicity control. **Not new:** LLM-driven architecture evolution, growth, pruning and conversion operators, and search from a pretrained parent (Puzzle, Jet-Nemotron).

**Status.** ⬜ Planned.

---

### XFER: Cross-model transfer, Beyond Plato's Imprint & exact weight imprinting (Phase 6 ⬜)

**Purpose.** Move knowledge or capabilities from one or more donor models into a recipient with fitted maps and closed-form null-space updates that are recorded, controlled, and—where possible—imprinted permanently into the recipient's weights so the donor can be unplugged completely. This prevents transfers reported without controls, similarity scores passed off as transfer, dark-memory elicitation passed off as new knowledge, and runtime hidden-state swaps with no provenance.

**Evidence: sources.**
- [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, 2026-11-25). It moves a factual-recall "key" from one LLM into another with an orthogonal Procrustes rotation plus one global scale, fitted in closed form on paired keys.
  - Across 20 model pairs, median transfer is 41%, against 0.6–2.2% for controls.
  - Chained A→B→C transfer keeps 99% of the direct A→C result.
  - Picking layers by representational similarity (mKNN) gives about a tenth of the transfer that picking by function gives.
- **Plato's Imprint** (Nov 2026). Extends Plato's Key from online single-layer activation patching to **spectrally whitened multi-layer trajectory alignment + sequential Woodbury null-space imprinting into `W_down`** so the donor can be unplugged completely, while identifying three boundaries: single-phrasing key generalization, single-donor memory limits, and MLP-only imprinting.
- [UNLOCK / the Master Key Hypothesis](https://arxiv.org/abs/2604.06377) (v3, May 2026). It moves a contrastive "capability direction" through a low-rank least-squares map between models and adds it at inference, for example taking a model from 8.0% to 20.1% on MATH.
  - It only elicits capabilities the model already has. It cannot add missing ones.
  - Its hyperparameters have no universal optimum.

**What these methods share.** Both work at inference time in **activation space**, and both rely on quantities fitted from data: means, rotations, least-squares maps and layer choices. Neither changes weights. Both papers are explicit that they are empirical, and the blog's scale formula as published reads inverted relative to its stated goal.

**Evidence: prior art, credited honestly.** The core alignment math is not new, and arah should not present it as new:

- [Bansal, Nakkiran & Barak 2021](https://arxiv.org/abs/2106.07682) introduced **model stitching**: a small stitch layer, trained by gradient descent, joins two networks. Independently trained networks stitch with little loss. That paper also notes that a learned 1×1 stitcher can be folded into the neighbouring weights. [Mai et al., CVPR 2026](https://zheda-mai.github.io/Model-Stitch/) extends stitching to vision foundation models.
- [Moschella et al., ICLR 2023](https://arxiv.org/abs/2209.15430) introduced **relative representations**. Each embedding is described by its cosine similarity to a set of anchor points, which needs no fitted map and is invariant to rotation and rescaling.
- [Maiorca et al., NeurIPS 2023](https://arxiv.org/abs/2311.00664) gave **closed-form latent translation** from parallel anchors (least squares, orthogonal Procrustes via SVD). They found the transformation "mostly orthogonal".
- [Achara et al. 2026](https://arxiv.org/abs/2602.06205) aligned **N models at once** through a shared universe space, using generalized Procrustes analysis.
- [Bakker & Louizos 2026](https://arxiv.org/abs/2610.28366) moved **probes between LLMs** through anchored relative representations, with no learned map.
- [Latent Cache Flow 2026](https://arxiv.org/abs/2605.22863) learns a translation between LLM KV caches. It is gradient-trained and marked *patent pending*; arah will not implement it.

Plato's Key and UNLOCK contribute evidence specific to **LLM residual streams** (functional transfer of facts and capabilities, chaining, the similarity-versus-function gap). The closed-form map itself is prior art.

**Design: what arah adds.**

1. **Automatic sink & geometry preflight (`arah.xfer.geometry`) and provenance-carrying alignment (`arah.align`).**
   - Preflight computes Participation Ratio $\mathrm{PR} = (\sum \sigma_i^2)^2 / \sum \sigma_i^4$, Entity Superposition Interference $\mathrm{IE}$, Linear CKA (paired with the Lean-verified `orthogonal-gauge-transfer` Theorem 5 CKA-vs-direct-transfer decoupling warning in `../solved`), and Native MLP Neuron Selectivity ($\max_i |k_{ij}| / \mathrm{RMS}_i(k_{ij})$ + top-5% energy concentration). It automatically detects position-0 attention-sink rank collapse (`PR ~ 1.0`, CKA collapse) on no-BOS models and tests clean neutral sink prefixing (`"\n"` vs destructive special tokens).
   - `arah.align` implements the published closed-form maps:
     - pairwise: **Spectrally Whitened Trajectory Procrustes** $M_\ell = s_\ell V_A (\Sigma_A^2 + \gamma_A I)^{-\alpha/2} R_\ell (\Sigma_B^2 + \gamma_B I)^{+\alpha/2} V_B^\top$ (reducing identically to centered Orthogonal Procrustes at $\alpha = 0$, with exact optimal scalar $s^* = \langle u, y \rangle / \|u\|^2$ from `orthogonal-gauge-transfer` Theorem 2), low-rank least squares, and unpaired Wasserstein Procrustes;
     - **N-model cycle-consistent generalized Procrustes** (`orthogonal-gauge-transfer` Theorem 3: $T_{b \to c} T_{a \to b} = T_{a \to c}$ through one shared universe space);
     - **multi-layer trajectory alignment with ghost-token masking** across contiguous enrichment-and-extraction bands (e.g. 20%–80% proportional depth), preserving rotary positions during counterfactual trajectory validation;
     - **relative representations**, which use anchors and no fitted map, and are recorded as *derived* once the anchor set is pinned by hash.
   - Each fit is a sealed record: digests of both checkpoints, layer pair, token position, fit-data hash, centering means, and the full hyperparameter search history. Dev-set queries are counted by the holdout guard (EVAL.7).
   - Its origin is **fitted**, so it can never pass as written weights.
   - The scale is derived from its stated objective and checked by a contract. It is not copied from a blog's rendered formula.
2. **Built-in controls with every transfer (including shuffled-target dark-memory vs strictly-absent):** a matched random rotation, shuffled pairings, a **shuffled-target imprint control ($R \to R_\pi$)** separating `elicited-dark-memory` (already ranked near top-k in recipient) from `imprinted-strictly-absent` (genuinely new knowledge transferred from the donor), inference-only controls, and a self-swap ceiling. Verdicts use the anytime-valid gate.
3. **Baking transfers & sequential null-space imprinting into weights (`arah.xfer.imprint`, Beyond Plato's Imprint).** *Beyond current practice.*
   - **Exact residual rotation:** The residual stream of an RMSNorm transformer is invariant under orthogonal rotation once the norm scales are folded into the next linear layer (`SliceGPT`, `QuaRot`). `rotate_residual(model, Q)` provides a **weight-space** transform with certified orthogonality defect $\|Q^\top Q - I\|$ and dtype-derived output bounds. Constant linear-input steering directions bake into biases as exact overlays; nonlinear runtime interventions (e.g. UNLOCK's norm-preserving add) stay declared runtime components.
   - **Multi-phrasing optimal-design sequential null-space imprinting:** Walks sequentially layer by layer (`20% -> 80%`), computes the propagated residual gap $R_\ell = \hat{h}_{B \leftarrow A}^{(\ell)} - h_B^{(\ell)}$, and solves $\min_{\Delta W} \|\Delta W K - R\|_F^2 + \lambda \|\Delta W B_{\text{bg}}\|_F^2$ across **MLP `W_down`, attention OV (`W_O`), and MLA latent projections (`W_UV`/`W_DKV`)** using **multi-phrasing / paraphrase-averaged edit keys** over Kiefer–Wolfowitz D-optimal anchors (`ExperimentalDesign.lean`) and **exact Woodbury/PRESS LOO auto-$\lambda$** (`FB.4`) per layer—plus behavioral patch composition interference checks and `AssumptionSpec` smart revalidation.
   - **Out-of-core multi-donor joint-null-space imprinting:** Combines `arah.donor.stream` with cycle-consistent `N`-model alignment to imprint Donor B into the joint null space of background + Donor A anchors (and Donor C into background + A + B), gated by the Lean-verified **multi-target Bayes-conflict floor $C(\pi, P, y)$** (`DistributionShift.lean`) so genuinely conflicting donor behaviors route into separate MoE experts or `ARCH.3` `attach_exact_branch` instead of colliding.
4. **Certified alignment quality, ULP stability & zero-donor standalone verification.**
   - Alignment residuals carry exact orthogonality defect $\|R^\top R - I\|$, sharp dRMSD–Procrustes bounds and Schoenberg/Gram consistency checks (`orthogonal-gauge-transfer`), exact dyadic weight deltas (`arah._exact`), exact `2δ` argmax margin preservation (`WeightPerturb.lean`), and the ULP-stability spectrum (`precision-diffusion-barriers`).
   - The number of paired facts needed comes from the certification sample-size theorem; chained maps (A→B→C) get composed error bounds; distribution shift uses the weighted-conformal Kish-ESS barrier.
   - Every permanent imprint passes **isolated subprocess `sys.meta_path` zero-donor certification** proving the unplugged recipient executes 100% standalone.
5. **Representation-similarity metrics are kept apart from transfer.** Both empirical sources and Lean-verified `orthogonal-gauge-transfer` Theorem 5 prove that geometric similarity (mKNN, CKA) and functional interchangeability come apart. arah will not let a similarity score be reported as evidence of transfer; only a measured transfer with controls counts.

**Status.** ⬜ Planned.

---

### SRC: Compiled sources and agents (Phase 5 ⬜)

**Purpose.** Let weights come from programs, theorems and other editing tools, and let any agent drive arah through a sandboxed server. This prevents compiled circuits recorded without their precision requirements, imported edits with no provenance, and agents that bypass the metered interface.

**Evidence.** Analytic circuits needed an FP32 sidecar under BF16 (2611.26450). WeightBench defines the sandboxed, metered harness shape (2611.18553).

**Design.**

1. **Compiled recipe sources.** Tracr and ALTA programs act as recipe sources, and their interpreters serve as the independent oracle (EVAL.2). The required dtype is recorded as a claim.
2. **Theorem-derived & zero-parameter exact constraint constructions.** Centering and double-centering, zero-sum gauges, Chow–Liu tree masks (the tree selection is a fitted step), Hadamard, exact log-odds prior-shift consensus fusion (`consensus-scoring-barriers`), discrete kinematic-chain reachability / loop-closure contracts (`backbone-kinematics-barriers`), first-class zero-parameter **`POCSProjectionLayer`** alternating-projection constraint circuits (soft inequality push followed by inner exact constraint projection), and Lean-verified `se3-frame-equivariance`, `spectral-graph-barriers`, and `mirror-descent-barriers` circuits (`../solved`). Each is linked to its theorem, carries a two-layer claim (CLAIM.5), and doubles as a synthetic counterexample generator for **Statistical CEGIS**.
3. **Interop.** Reads go through TransformerLens 4 `TransformerBridge` and nnsight. ROME, MEMIT and AlphaEdit results become `rank_one` overlays labeled `computed-by(method, version)`, and gradient-informed where the method optimizes. wsplab patches are imported as pinned overlays.
4. **MCP agent server.** A WeightBench-style harness: sandbox, metered forward passes, hidden evaluation, verdicts (2611.18553). It exposes RUN's action interface (RUN.2).
5. **Optional reproducible-forward mode** (RepDL, batch-invariant kernels), labeled separately from rebuild reproducibility.

**Status.** ⬜ Planned.

---

### BENCH: arah-bench, proving the claim, not asserting it (Phases 8.12, 8b.9, 9.7 ⬜)

**Purpose.** Measure whether the harness actually lets a mid-tier model reach frontier results, whether located feedback helps, and how often training is needed, instead of asserting any of it. This prevents a framework that claims more than it has shown.

**Evidence.** See RUN: no published work yet shows a mid-tier model matching a frontier model at weight-space programming, and random edits often come close to LLM edits.

**Design.**

1. **Core suite** (was Phase 8.12).
   - **Tasks.** Frozen tasks, regenerated per seed: planted faults, write-from-spec, policy steer-out, localized LM edits, and **null tasks** (fault-free models, impossible edits).
   - **Grid.** The grid crosses model tiers × harnesses (naive kernel, arah-full, ablations) × controls.
   - **Budgets.** Tokens, forward passes and gate examples are matched, with the same scaffold and sample count throughout. At least 5 seeds per cell.
   - **Pre-registered claim.** "Harness X lets model Y reach Z" holds only if all of these hold:
     - Y with X is non-inferior to a frontier model with a naive harness on the sealed holdout;
     - it beats random search on each task;
     - its false-commit rate on null tasks is no higher than the frontier's.
   - It also reports how often runs needed the *trained* pathway; the aim is 99–100% of runs without it.
2. **Located-feedback arm** (was Phase 8b.9). A "no feedback" arm runs at matched forward passes, and null tasks count false findings. Whether this closes the mid-tier gap on weight-space tasks is still unmeasured, and arah reports that honestly.
3. **"Better BERT" suite** (was Phase 9.7).
   - **Incumbent:** the user's fine-tuned BERT.
   - **Baselines:** fine-tuned ModernBERT, DistilBERT, Kwon-pruned BERT, INT8 BERT, random search and average-architecture search over the same op catalogue, a frontier LLM with arah, and a mid-tier LLM with a naive harness.
   - **Budgets:** matched forward passes, fitted degrees of freedom, and training steps.
   - **Claim:** pre-registered. A Pareto improvement on the sealed holdout, with a hypervolume CI against every arm, on ≥2 hardware targets plus CPU, and ≥5 seeds for any trained arm.
- **Memorisable-task arm.** Some tasks are deliberately unlearnable from the given data: too few items, or a disjoint shift. On those, the only correct output is "data-limited, do not claim". A harness that claims success there fails the bench.
- **Walking-skeleton vertical slice & external WSP benchmarks.** Tracks an end-to-end walking-skeleton vertical slice from Milestone 5 onward and evaluates arah harnesses on external weight-space programming suites (**OpenWSP**, **Bench the Weights**, and **WeightBench**) under matched budgets and WSP-12 controls.

**Status.** ⬜ Planned. Runs alongside development from the runner milestone onward.

---

### Component IDs and old phase numbers

| Old reference | Now |
|---|---|
| Phase 1 | CORE (done) |
| Phase 2, bullets 1, 4, 5, 6 and the CLI (Phase 2a) | HIST.1–5 (done) |
| Phase 2, other bullets (Phase 2b) | CORE, planned items; lazy imports and layout-aware regions in INH.1 |
| Phase 3 | EVAL (two-layer claims moved to CLAIM.5) |
| Phase 4 | CLAIM |
| Phase 5 | SRC |
| Phase 6 | XFER (item numbers unchanged) |
| Phase 7.1–7.12 | INH.1–12 (7a: 1, 2, 6, 8, 9; 7b: 3, 4, 5, 7, 10, 11, 12) |
| Phase 8.1–8.10 | RUN.1–10 (8.3 → EVAL.13) |
| Phase 8.11 | EVAL.16 |
| Phase 8.12 | BENCH.1 |
| Phase 8b.1–8b.8 | FB.1–8 (8b.6 → CAP.2) |
| Phase 8b.9 | BENCH.2 |
| Phase 9.1–9.6 | ARCH.1–6 |
| Phase 9.7 | BENCH.3 |
| Cross-cutting: target-aware profiling | TGT |
| Cross-cutting: written models must not stay too small | CAP |
| Cross-cutting: lessons from a real inheritance breakthrough | Case-study box at the top of section 3 |

## 4. Build order

Each milestone is placed where the components it depends on already exist and where it unblocks the next one.

| # | Milestone | Components (old phase) | Status | Why this position |
|---|---|---|---|---|
| 1 | Core | CORE (Phase 1) | ✅ | Everything else stores, edits or evaluates recipes. |
| 2 | History | HIST (Phase 2a) | ✅ | Every later step commits, diffs or reverts through it. |
| 3 | Donor compiler | INH 7a (Phase 7.1, 7.2, 7.6, 7.8, 7.9), with the Phase 2b lazy imports and layout-aware regions | 🔨 | The most concrete near-term use, with a real baseline: it must exceed the existing hand-built donor compiler from the case study, at least matching its exact zero-error deduplication and every measured gain (disk −78%, weight VRAM −74%, peak VRAM −39%, cold load 1.85×) on the same donor, beating it where measurement allows (per-tensor format chosen by measured Pareto search instead of fixed INT8), and adding what it lacked: a partition certificate, exact per-tensor error, outcome capture with oracle and random arms, reach tracing, donor-aware holdouts and measured training-free status. "Strictly better" means no regression on any of its measured numbers plus every one of those additions. It needs only CORE and HIST. |
| 4 | Contracts and evaluation | EVAL (Phase 3), with CLAIM 1–5 (Phase 4) | ✅ | Selection, transplants and every runner commit need controls, gates and holdouts before any quality claim is allowed. Claims bound to artifacts land here so nothing measured is ever reported by hand. |
| 5 | Runner with located feedback | RUN (Phase 8) ✅, FB (Phase 8b) ✅, CAP ✅; INH 7b ⬜, remaining CORE 2b constructions ⬜ | 🔨 | The loop needs EVAL to commit. FB is the runner's gradient, CAP its underfitting signal, and 7b its main edit source. Milestone 5a (`RUN`, `FB`, `CAP` and the end-to-end walking skeleton) is done; INH 7b and remaining CORE 2b constructions follow. **BENCH starts here** and runs alongside every later milestone. |
| 6 | Targets and profiling | TGT | ⬜ | Efficiency findings and per-target Pareto gates plug into a runner that already exists, and are a prerequisite for architecture search. |
| 7 | Architecture | ARCH (Phase 9) | ⬜ | Needs inheritance maps (INH), feedback (FB), measured latency (TGT) and the runner (RUN). |
| 8 | Theorem links, transfer, compiled sources and the MCP agent | CLAIM 6–7 (Phase 4), XFER (Phase 6), SRC (Phase 5) | ⬜ | Each extends a working loop: theorem links raise claim status, transfer and compiled sources add weight sources, and the MCP server exposes the finished action interface to any agent. |
| — | arah-bench | BENCH | ⬜ | Runs alongside from milestone 5 onward, adding the feedback arm with FB and the "better BERT" suite with ARCH. |

Items not named in the decided order (CLAIM 1–5, INH 7b, CAP, the rest of CORE 2b) are placed by dependency.

## 5. What arah does not claim

- Generalization beyond the measured shift envelope. arah measures and reports shift between data tiers; it does not certify performance under shift it has not measured.
- Rebuild reproducibility covers **weights**, not forward-pass kernels.
- The holdout guard is honest bookkeeping, not security. Deleting the store resets it locally, but the reset is visible.
- A theorem link certifies the **mathematical statement**. It does not certify that a model built with it is accurate.
- Formal float proofs of whole-LLM forward passes, and verified compilation in general, remain research problems. arah records which layer each claim covers.
