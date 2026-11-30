# arah roadmap

This roadmap is built from three studies done on 2026-11-30:

- an audit of a real written-weight research codebase that was built without a framework;
- a review of the 2024–2026 literature on weight-space programming, compilation, verification, adaptive evaluation, provenance and reproducibility;
- a study of a Lean-formalized mathematics catalogue and of current LLM architectures.

Each item below names the **failure it prevents** and the **evidence** behind it. Items marked
*beyond current practice* are things we found no existing tool doing.

Status legend: ✅ done · 🔨 in progress · ⬜ planned.

---

## Phase 1: Core (🔨)

Every weight comes from a deterministic, serializable recipe with provenance. Checkpoints verify
themselves, and hidden training is detected.

| Item | Prevents | Status |
|---|---|---|
| Content digests bound to dtype, shape, byte order and bytes; streamed in chunks of about 16 MiB | Hashes that ignore dtype (the audit found three hand-rolled copies using two different schemes) | ✅ |
| Strict canonical JSON (exact floats, no silent leniency) | Tampered or non-canonical manifests being accepted | ✅ |
| Regions: normalized, exact overlap math, outer-product semantics | Ambiguous "which weights did this edit touch" | ✅ |
| Construction algebra (n-ary add, bounded trees, canonical NaN) | Raw number dumps; unbounded or hostile recipes | ✅ |
| Block, Kronecker, Givens, DFT, `from_function`, `imported` | Hand-written structured matrices | 🔨 |
| **Correctly rounded trig in Givens and DFT**, so rebuilds are bit-identical on every machine. NumPy uses SVML on AVX-512 and PyTorch disclaims cross-platform reproducibility. *Beyond current practice.* | "Reproducible" weights that differ by CPU | 🔨 |
| **Default-deny `@weight_function` registry.** Loading never imports code named in a file. | Recipes that execute arbitrary installed functions on load | 🔨 |
| Pinned canonical NaN bits for every dtype, on every device (a CUDA f16/bf16 cast gives `0x7fff`, the CPU gives `0x7e00`/`0x7fc0`) | Digests that depend on the device | 🔨 |
| Claims with a status ladder that authors cannot promote themselves; checked/formal are sealed behind verifiers; loaded claims are downgraded | Self-declared "verified" | ✅ |
| Recipes with ordered overlays and blame; single rounding at the final cast | Lost edit provenance; double rounding | ⬜ |
| `arah.Module`, `weight()`, `author()`, `audit()`. Every weight records its **basis**: published constant (citation required), derived (derivation required) or author choice. Audit flags state that is not saved with the model. | Arbitrary constants with no rationale; buffers and tables escaping the checkpoint | ⬜ |
| **Measured** drift detection (version counters plus full hashes) | "Zero training" stated as a hard-coded literal instead of being measured (the audit found exactly this) | ⬜ |
| Atomic, strict, self-verifying checkpoints (safetensors plus manifest; recipes rebuilt on load) | `strict=False`; checkpoints that cannot reproduce themselves | ⬜ |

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

---

## What arah does not claim

- Rebuild reproducibility covers **weights**, not forward-pass kernels.
- The holdout guard is honest bookkeeping, not security. Deleting the store resets it locally, but the reset is visible.
- A theorem link certifies the **mathematical statement**. It does not certify that a model built with it is accurate.
- Formal float proofs of whole-LLM forward passes, and verified compilation in general, remain research problems. arah records which layer each claim covers.
