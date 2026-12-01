# Arah Roadmap

**Arah** is an open-source PyTorch toolkit for building and editing neural networks directly in weight space. Instead of relying solely on gradient-descent training loops, an engineer, mathematical derivation, or LLM authors and refines weights through readable, deterministic recipes with end-to-end accountability.

Networks that write other networks' weights have a long lineage—from Schmidhuber's fast weight programmers to weight-space compilers like Tracr and ALTA and modern mechanistic model editing. Arah's contribution is the **engineering and accountability layer** that makes authored, inherited, and edited weights trustworthy:

- region-level provenance and blame chains;
- bit-identical deterministic weight rebuilds across platforms;
- verifier-sealed claims that authors cannot self-promote;
- measured drift and training-free certification;
- honest evaluation with isolated data tiers, adaptive-reuse tracking, and matched controls;
- formal theorem links and open provenance interoperability.

---

## The Authoring Loop

Arah preserves the iterative structure of model development while replacing each stage of a conventional training loop with inspectable, controlled primitives:

| Conventional Training Loop | Arah Weight-Space Loop | Components |
|---|---|---|
| Random initialization | **Structured initialization**: exact recipes, inherited donor modules, compiled circuits, mathematical constructions | `CORE`, `INH`, `SRC` |
| Batch loss | **Contracts + isolated multi-tier evaluation**: exact identities, practice feedback, coarse gate, calibration, and sealed holdout | `EVAL` |
| Backpropagated gradient | **Forward-only located feedback**: causal ablation, activation patching, 1-ULP stability, and counterfactual edit previews | `FB`, `TGT` |
| Optimizer step | **Recorded structured edit**: value-relative overlays, closed-form solves, surgical transplants, function-preserving growth, or typed architecture diffs | `CORE`, `HIST`, `INH`, `ARCH` |
| Early stopping & regularization | **Anytime-valid gates & diagnostics**: e-process commit gating against matched controls, scoped capacity diagnosis, DoF ledgers, and VoI stopping | `EVAL`, `CAP`, `RUN` |
| Training / validation curves | **Honest epoch curves**: gate best-so-far vs. control bands, practice–gate gap, selection-deflated estimates, and sealed-holdout markers | `RUN` |
| Model checkpoint | **Self-verifying checkpoint**: safetensors + canonical manifest that rebuilds and verifies every weight from recipes | `CORE`, `HIST` |

### Core Design Principles

1. **Deterministic, safe rebuilds.** Recipes evaluate in float64 with correctly rounded trigonometry and low-precision casts, pinned canonical NaN bit patterns across devices, strict canonical JSON, budgeted memory/work checks before evaluation, and default-deny code registries.
2. **Accountability by measurement, not declaration.** Weight drift, training-free execution, parameter reachability, compression partitions, and claim status are measured and verifier-sealed—never self-declared strings.
3. **Honest evaluation against adaptive reuse.** Practice, gate, calibration, and sealed holdout splits are strictly isolated. Every item query is tracked in a durable exposure ledger that survives panel rebundling, and every weight edit must beat matched random, inference-only, and mechanical baselines under anytime-valid statistical gates.
4. **Structure for the author, arithmetic for the framework.** Authors choose *where* and *what kind* of structural edit to apply; Arah performs closed-form numerical solves, guarded sweeps, and exact rational arithmetic, recording every fitted or author-chosen constant in a degrees-of-freedom ledger.
5. **Training as an explicit, labeled pathway.** Arah targets workflows that need zero gradient descent, while treating short fine-tuning and distillation as supported, first-class steps—fully recorded with optimizer/data provenance and explicitly labeled `trained`.

---

## Roadmap Status Overview

Legend: ✅ Shipped · 🚧 In Progress · 📋 Planned

| Pillar | Scope | Status | Depends On |
|---|---|---|---|
| **CORE (1)** | Deterministic recipe algebra, canonical JSON, exact casts/trig, drift detection, self-verifying checkpoints | ✅ Shipped | — |
| **HIST (2a)** | Transactional edits, content-addressed commit DAG, `log`/`diff`/`blame`/`revert`, diff alarms, CLI | ✅ Shipped | `CORE (1)` |
| **INH (7a)** | Donor compiler: lazy pinned loader, descriptive inspection, certified compression, verified runtime, reachability, training-free certification | ✅ Shipped | `CORE (1)`, `HIST` |
| **EVAL** | Contracts, falsifiable oracle gates, sequential e-processes, 4 isolated tiers, holdout guard, shift/conformal/causal guards, panels, controls, comparisons | ✅ Shipped | `CORE (1)`, `INH (7a)` |
| **CLAIM (1–5)** | Artifact-bound claims, two-layer ℝ/float certificates, e-BH family certification, capability registry, `ReportGuard` | ✅ Shipped | `EVAL` |
| **FB** | Forward-only causal ablation, counterfactual previews, 1-ULP stability, Woodbury/PRESS ridge, AlphaEdit null-space & exact-ℚ solvers, epistasis & D-optimal probes | ✅ Shipped | `EVAL`, `HIST` |
| **CAP** | Probe-class-scoped capacity diagnostics, controlled capacity-vs-data scaling, competing-hypothesis experiment planner | ✅ Shipped | `FB`, `EVAL` |
| **RUN** | Epoch-based authoring runner, exploratory branches, Hedge edit-family prior, bounded deterministic briefs, VoI stopping, behavioral `git-bisect` | ✅ Shipped | `EVAL`, `CLAIM (1–5)`, `FB`, `CAP` |
| **INH (7b)** | Out-of-core streaming dissection, representation grounding, controlled selection, surgical transplant, function-preserving growth, multi-parent merges | 🚧 In Progress | `INH (7a)`, `EVAL`, `FB` |
| **CORE (2b)** | Rebuildable edit-shape algebra (`low_rank`, `project_out`, `rope`, `hadamard`, etc.), value-relative overlays, symmetry-aware edits, algorithmic stage provenance | 🚧 In Progress | `CORE (1)`, `HIST` |
| **BENCH** | Pre-registered benchmark suite (`arah-bench`) measuring harness efficacy, feedback lift, null-task false-commit rates, and external WSP suites | 📋 Planned | `RUN`, `FB`, `INH (7b)` |
| **TGT** | Deployment target profiling (local & edge), roofline attribution, exact DAG live-buffer memory scheduling, step-aware mixed precision | 📋 Planned | `RUN`, `FB` |
| **ARCH** | Compositional `ArchSpec` DAGs, typed `ArchOp` diffs with computed equivalence classes, Pareto archive, matched-capacity architecture shootouts | 📋 Planned | `INH (7b)`, `TGT`, `RUN` |
| **XFER** | Sink/geometry preflight, multi-layer trajectory Procrustes alignment, multi-donor null-space weight imprinting, zero-donor standalone verification | 📋 Planned | `INH (7b)`, `FB`, `CLAIM (1–5)` |
| **CLAIM (6–7)** | Pluggable formal theorem adapters (Lean 4 kernel audit, TorchLean) and provenance interop (Sigstore/in-toto, CycloneDX ML-BOM, model cards) | 📋 Planned | `CLAIM (1–5)` |
| **SRC** | Neural decompilation & compiled recipe sources (Tracr/ALTA), exact constraint circuits, Statistical CEGIS, automated authoring loop & MCP agent server | 📋 Planned | `CORE (2b)`, `RUN`, `CLAIM (6–7)` |

---

## Shipped Foundation (✅)

### CORE (Phase 1): Deterministic Recipes & Self-Verifying Checkpoints
Every tracked parameter is generated from a bounded, serializable recipe (`eye`, `one_hot`, `permutation`, `diag`, `block`, `kron`, `givens`, `dft`, `literal`, `full`, arithmetic, pinned `imported` tensors, and default-deny `@weight_function` builders) with ordered `set`/`add`/`mul` overlays and exact region overlap math.

- **Cross-platform determinism:** float64 evaluation, pure-Python correctly rounded `sin`/`cos`, round-to-odd low-precision casts (`fp16`/`bf16`/`fp8`), pinned canonical NaN bit patterns across CPU and CUDA, and flush-to-zero detection on both calling threads and PyTorch worker pools.
- **Provenance & integrity:** mandatory weight basis (`published_constant`, `derived`, or `author_choice`), three-valued origin (`authored`, `computed`, `imported`), `blame` / `blame_chain`, unrecorded-state auditing, streamed 16 MiB content digests bound to dtype/shape/byte order, measured drift detection, and strict self-verifying checkpoints.

### HIST (Phase 2a): Transactional History & Commit DAG
Replaces untracked parameter mutations with atomic `with model.edit(...)` transactions backed by a content-addressed `.arah/` store.

- **Git-like operations:** `log`, `show`, `diff`, `blame`, `checkout`, `switch`, `revert`, `verify_commit`, `fsck`, and the `arah` CLI, with compare-and-swap ref updates and in-place rollback on failure.
- **Safety & audit metadata:** three-valued gradient provenance (`detected`, `declared`, `unknown`), per-edit tool/query harness records, and diff alarms flagging sparse, high-magnitude weight modifications associated with targeted backdoors.

### INH 7a: Donor Compiler
Enables safe, bounded, training-free compilation of pretrained third-party checkpoints into verified compact runtimes.

- **Safe lazy ingestion:** `arah.donor.open` inspects safetensors, sharded checkpoints, PyTorch zip archives, and TorchScript archives without executing pickle code, pinning sources by streamed SHA-256 and tracking logical layouts (fused projections, tied weights, packed storage).
- **Descriptive inspection & conversion:** `arah.donor.inspect` produces bounded module summaries (shapes, norms, spectra, outlier channels) paired with entry-shuffled baselines and explicitly labeled `descriptive`; `arah.donor.convert` streams checkpoints to safetensors with source provenance.
- **Certified compression & runtime:** exact content-hash deduplication, per-tensor format selection (`Keep`, `Drop`, `AliasOf`, per-channel/group-wise INT8/INT4, low-rank) with exact dyadic weight-error certificates and empty-`unaccounted` parameter partitions, meta-built low-memory runtimes (`build_runtime`, `verify_runtime_effective`), metered forward-pass budgets (`with_budget`), reachability tracing (`trace_reach`), measured training-free certification (`certify_training_free`), and `.arah/` commit integration.

### EVAL: Contracts, Isolated Tiers, Controls & Statistical Guards
Provides the verification and statistical discipline that makes iterative weight authoring trustworthy.

- **Exact & numeric contracts:** shape, dtype, invariance/equivariance, stability, and identity checks behind independent, mutation-falsifiable oracle gates (`run_oracle_gate`), distinguishing `sampled`, `exhaustive`, `bound-verified`, and `model-checked` evidence kinds.
- **Anytime-valid gating & controls:** paired GRAPA and empirical-Bernstein e-processes with online `e-GAI` / `e-LOND` / `O(log t)` e-closure controllers; mandatory matched random, inference-only, and mechanical-edit controls; multi-fidelity Smith-rule cascades and optimal control-variate allocation.
- **Four isolated tiers & adaptive-reuse protection:** strict separation of `practice`, coarse `gate`, `calibration`, and single-use sealed `holdout` tiers backed by a durable `ExposureLedger` that tracks item exposure across rebundling, enforces donor-exposure labeling (`fresh-to-author` vs. `held-out`), and computes exact certification power.
- **Generalization & comparison guards:** degrees-of-freedom ledgers covering both fitted and author-chosen constants, exact linear-smoother null $R^2$ floors and LOO leverage identities, cluster-aware LOFO/LOGO splits with memorization-leakage checks, multi-covariate shift detection (TV, Wasserstein-1, Kish-ESS conformal barriers, McShane–Whitney Lipschitz envelopes), honest panel statistics (leave-one-out stability, metric floors, underpowered verdicts), generator–selector separation, and refusal of confounded multi-factor or self-judging comparisons.

### CLAIM 1–5: Evidence-Gated Claims, Registry & Report Guard
Binds every model claim directly to verifiable artifacts and prevents hand-typed or overstated reporting.

- **Artifact-bound & two-layer claims:** metrics cite exact artifact digests, field paths, and configuration digests; exact mathematical statements over $\mathbb{R}$ are separated from finite-precision realizations with exact dyadic weight gaps and discrete `2δ` top-$k$/argmax margin certificates.
- **Multiplicity & maturity:** e-BH family certification across claim sets; an evidence-gated `CapabilityRegistry` with automatic decay on digest change and executable `AssumptionSpec` minimal revalidation planning; and `ReportGuard` rendering verified ledger values with mandatory methodological disclosure checklists.

### FB: Forward-Only Located Feedback & Closed-Form Solvers
Replaces backpropagation with causal fault localization and framework-executed numerical solves.

- **Causal attribution & previews:** forward-only activation patching, ablation, 2×2 location × construction attribution, 1-ULP stability spectra, reach-based component pruning (`retained_active`, `optional_diagnostic`, `pruned_harmful`, `pruned_unreached`), and pre-computed counterfactual edit previews (predicted practice gain, DoF cost, collateral-drift bound).
- **Framework-executed solvers:** guarded 1-D sweeps, exact Woodbury/PRESS leave-one-out ridge regression with automatic $\lambda^*$ selection, AlphaEdit-style null-space-projected zero-regression updates with exact collateral-drift certificates, bit-identical exact dyadic-rational (`ℚ`) solves for head-sized systems, Walsh–Hadamard edit epistasis checks, Kiefer–Wolfowitz D-optimal active probe selection, correlated hit-portfolio envelopes, and e-BH finding selection.

### CAP: Scoped Capacity Diagnostics & Experiment Planning
Prevents authored models from staying artificially small while distinguishing capacity bottlenecks from data, memory, or representation limits.

- **Five-way diagnosis:** classifies bottlenecks strictly within the declared probe class as `underfit`, `capacity_limited`, `data_limited`, `corpus_memory_limited`, or `representation_limited` using ridge/rank floors, LOO gaps, DoF-to-$N_{\text{eff}}$ ratios, and controlled capacity-vs-data scaling curves.
- **Diagnostic experiment planner:** ranks competing-hypothesis experiments by expected Shannon mutual information, value of information, and Smith cascade cost, freezing undetermined constants automatically in data-starved regimes.

### RUN: Epoch-Based Authoring Runner & Behavioral Bisect
Orchestrates weight authoring as an inspectable, budgeted, epoch-driven loop.

- **Structured epoch execution:** `AuthoringRun` and `RunLimits` enforce token, forward-pass, edit, wall-time, and holdout budgets; run cheap-first cascades and online `e-GAI` commit gates against matched controls; support exploratory multi-edit branches over `HIST` and explicitly labeled `write-then-polish` pathways; and adapt edit-family selection with a Hedge / KL mirror-descent prior.
- **Bounded memory & debugging:** deterministic, bounded per-epoch briefs built directly from ledger state (frontier, do-not-repeat signatures, located feedback, capacity flags); value-of-information stopping; and `O(log N)` e-value-gated behavioral `git-bisect` (`bisect_regression`, `bisect_store_commits`) to isolate regression-inducing commits.

---

## In Progress & Upcoming Pillars (🚧 / 📋)

### INH 7b: Out-of-Core Dissection, Surgical Transplant, Growth & Merging (🚧)
Extends the donor compiler from whole-checkpoint compression to selective inheritance and cross-family synthesis—even when donors exceed local VRAM.

- **Representation grounding (`ground`)**: single metered forward pass per donor with Woodbury LOO ridge probes against random-projection controls to identify which intermediate layers carry task-relevant signals.
- **Controlled selection (`select`)**: records every candidate's signal *and* measured outcome (reporting capture fraction vs. random and oracle arms), enforcing matched-per-layer random, magnitude-only, and calibration-swap controls.
- **Surgical transplants & function-preserving growth**: `plan_transplant` with exact or probe-certified local-equivalence contracts; float-exact growth transforms (`widen_replicate` on dyadic splits, `insert_identity_block`, `permute_units`, certified residual rotation) with explicit floating-point preconditions.
- **Multi-parent merges & labeled distillation**: alignment-tracked merges gated by Krogh–Vedelsby ensemble ambiguity; optional labeled `trained` distillation preceded by surrogate-paradox signal audits and mandatory 3-arm teacher ablations.
- **Out-of-core streaming dissection (`donor.stream`, `compare_donors`)**: zero-VRAM static circuit and MoE router geometry inspection; progressive surgical subgraph extraction (`100% → 50% → 20% → standalone`); block-by-block mmap streaming into a strictly budgeted VRAM staging buffer (paging only triggered MoE experts); cross-tokenizer anchor alignment; multi-target Bayes-conflict detection to route conflicting skills into separate branches/experts; and isolated subprocess `sys.meta_path` zero-donor standalone verification.

### CORE 2b: Rebuildable Edit Algebra & Algorithmic Provenance (🚧)
Expands the recipe language so high-level edits from `FB`, `INH`, and `RUN` remain compact, expressive, and deterministically rebuildable.

- **Edit-shape constructions:** `rank_one`, `low_rank`, `project_out`, `scale_rows`/`scale_cols`, `permute`, `sparse_table`, `block_diag`, `band`/`tril`, `rope`, `hadamard`, `centering`, `index_table`, `stack`, and `alias`.
- **Value-relative & symmetry-aware overlays:** deterministic relative updates (`delta`, `project_out(current)`) and equivariance-checked coupled edits (e.g., permuting experts jointly with router rows and biases; preserving tied weights).
- **Fitted-at-inference & unrolled-stage provenance:** first-class tracking of inference-time fitted components (requiring written-weights-only ablations) and unrolled algorithmic stages (Sinkhorn, mirror descent, alternating projections) with iteration budgets, tolerances, and convergence certificates; chunked materialization for huge single tensors.

### BENCH: Pre-Registered Benchmark Harness (`arah-bench`) (📋)
Empirically tests whether Arah's harness and located feedback improve weight-space authoring, rather than asserting it.

- **Core & feedback suites:** frozen tasks (planted faults, write-from-spec, policy steering, localized edits, deliberately unlearnable/shifted data-limited tasks, and null tasks) across model tiers × harnesses × controls at matched token, forward-pass, and gate budgets (≥ 5 seeds per cell).
- **Pre-registered non-inferiority & null-task criteria:** verifies non-inferiority against frontier baselines on sealed holdouts, superiority over matched random search, controlled false-commit rates on null tasks, and measured fraction of runs requiring zero gradient descent.
- **External suite compatibility:** matched-budget evaluation adapters for public weight-space programming benchmarks (e.g., WeightBench and successor suites) plus a Pareto efficiency benchmark suite for architecture editing (`ARCH`).

### TGT: Deployment Target Profiling, Roofline & Memory Scheduling (📋)
Brings hardware-grounded efficiency feedback into the same authoring loop as quality.

- **Declared `arah.Target` profiles:** named device/runtime targets (e.g., `gpu-fp16`, `x86-cpu`, `edge-executorch-int8`) measured via `torch.profiler`/Kineto or remote edge runners (ETDump/ETRecord) with hardware fingerprints and parity checks; calibrated latency predictors are allowed only as `fitted` estimates and never as efficiency claims.
- **Model-attributed bottlenecks:** maps kernel timings and roofline classification (compute- vs. memory-bound) back to Arah regions, recipes, and blocks, reporting per-block Amdahl ceilings.
- **Memory & precision scheduling:** decomposes peak memory into weights vs. per-stage activations via exact DAG minimum-register / live-buffer scheduling, and pairs per-step ULP stability with target kernel latency for step-aware mixed-precision execution in iterative models.
- **Pareto-gated efficiency commits:** requires measured multi-target Pareto improvements beating matched random controls—never accepting FLOPs alone as a proxy for latency.

### ARCH: Typed Architecture Editing & Matched-Capacity Shootouts (📋)
Supports architecture-level edits that inherit weights from existing models rather than restarting from scratch.

- **`ArchSpec` & `ArchOp`:** content-addressed, default-deny declarative DAGs (supporting standard stacks, external-memory/retrieval-hybrid blocks, and multi-branch multimodal/exact-constraint graphs) edited via typed diffs carrying preconditions, region inheritance maps, and **framework-computed** equivalence classes (`exact-bit`, `exact-value`, `approximate-training-free`, `fitted`, `trained-short`).
- **Operator catalogue:** approximate pruning with least-squares repair (`drop_head`, `drop_layer`, `drop_ffn_units`), closed-form attention/KV compression (`kq_svd_compress`, `mha_to_mla`), Woodbury-LOO depth-bypass skips (`add_ridge_skip`), `local_window`, `moefy_ffn`, `early_exit`, exact structural transforms (`widen_replicate`, `insert_identity_block`, `glu_morph`, `attach_exact_branch`), and explicitly labeled `trained-short` mechanism conversions (`linearize_attention`, `rope_convert`).
- **Honest architecture search:** Pareto archive over quality, measured p50/p95 latency, peak memory, and size; matched-random `ArchOp` controls; no LLM-judge fitness; and strictly matched-capacity architecture shootouts so inductive-bias gains are never confounded with parameter or data scale.

### XFER: Multi-Layer Trajectory Procrustes & Null-Space Imprinting (📋)
Transfers representations and knowledge across models with full provenance, strict controls, and permanent weight-space imprinting so donors can be unplugged at runtime.

- **Geometry & sink preflight (`arah.xfer.geometry`):** diagnoses participation ratio, superposition interference, attention-sink rank collapse, and native MLP selectivity before alignment, keeping geometric similarity (CKA/mKNN) strictly separate from verified functional transfer.
- **Closed-form alignment (`arah.align`):** spectrally whitened multi-layer trajectory Procrustes (reducing to centered orthogonal Procrustes at $\alpha = 0$), cycle-consistent $N$-model generalized Procrustes, ghost-token-masked trajectory validation, and anchor-pinned relative representations—all sealed with checkpoint digests, search history, and holdout-guard accounting.
- **Controlled weight imprinting (`arah.xfer.imprint`):** certified exact RMSNorm residual rotations (`rotate_residual`); sequential layer-by-layer null-space imprinting across MLP (`W_down`), attention (`W_O`), and MLA projections using paraphrase-averaged D-optimal edit keys and Woodbury/PRESS auto-$\lambda$; out-of-core multi-donor joint-null-space imprinting gated by multi-target Bayes conflict; shuffled-target controls separating dark-memory elicitation from genuinely new imprinted knowledge; and isolated subprocess zero-donor standalone verification.

### CLAIM 6–7: Formal Theorem Adapters & Provenance Interop (📋)
Connects Arah's claim system to external proof checkers and open ML supply-chain standards.

- **`TheoremSource` adapters:** pluggable formal verification backends including a Lean 4 adapter (distinguishing static declaration registration from kernel-audited `lake build` + axiom checks with hash-keyed receipts and staleness demotion) and a TorchLean adapter for finite-precision network proofs.
- **Open provenance interop:** unmodified checkpoint signing via OpenSSF `model_signing` (Sigstore / DSSE / in-toto predicates), CycloneDX 1.7 ML-BOM export, auto-generated model cards derived strictly from verified claims, and structured claim-graph export.

### SRC: Compiled Sources, Exact Circuits, CEGIS & MCP Agent Server (📋)
Broadens weight authorship sources and standardizes safe agent access.

- **Compiled & decompiled sources:** Tracr and ALTA program compilers as recipe sources (with their interpreters serving as independent oracles and explicit dtype claims), plus neural decompilation workflows.
- **Exact constraint & geometric circuits:** reusable zero-parameter constructions (centering, double-centering, zero-sum gauges, Hadamard, Chow–Liu masks, alternating-projection `POCSProjectionLayer`, and `SE(3)`-equivariant geometric/kinematic blocks) carrying two-layer claims and doubling as counterexample generators for **Statistical CEGIS**.
- **External editor interop, automated authoring loop & MCP server:** read/import adapters for TransformerLens, nnsight, ROME, MEMIT, AlphaEdit, and wsplab patches labeled with tool provenance; a sandboxed, metered **MCP agent server** driving automated authoring loops over `RUN`'s structured action interface (`inspect`, `probe`, `propose`, `acquire`, `submit`, `finish`) with fix-it validation; and an opt-in reproducible-forward mode labeled separately from rebuild determinism.

---

## Milestone Build Order

| # | Milestone | Pillars | Status | Rationale |
|---|---|---|---|---|
| 1 | Core | `CORE (1)` | ✅ Shipped | Foundation for recipe storage, deterministic rebuilds, and self-verifying checkpoints. |
| 2 | History | `HIST (2a)` | ✅ Shipped | Every subsequent edit, diff, blame, and revert commits through the DAG. |
| 3 | Donor Compiler | `INH (7a)` | ✅ Shipped | Safe lazy loading, certified compression, reach tracing, and measured training-free verification. |
| 4 | Evaluation & Claims | `EVAL`, `CLAIM (1–5)` | ✅ Shipped | Controls, isolated tiers, holdout guards, and artifact-bound claims before iterative editing. |
| 5a | Runner, Feedback & Capacity | `FB`, `CAP`, `RUN` | ✅ Shipped | Forward-only causal localization, closed-form solvers, capacity diagnosis, and epoch runner. |
| 5b | Inheritance & Edit Algebra | `INH (7b)`, `CORE (2b)` | 🚧 In Progress | Out-of-core dissection, transplants, growth, merges, and rich value-relative recipe ops. |
| 6 | Targets & Profiling | `TGT`, `BENCH` | 📋 Planned | Hardware-grounded efficiency feedback and pre-registered harness validation. |
| 7 | Architecture Search | `ARCH` | 📋 Planned | Typed architecture diffs over inherited weights, gated by `TGT`, `FB`, and `RUN`. |
| 8 | Verification, Transfer & Sources | `CLAIM (6–7)`, `XFER`, `SRC` | 📋 Planned | Formal proof adapters, supply-chain signing, cross-model weight imprinting, compiled sources, and MCP server. |

---

## Trust Guarantees & What Arah Does Not Claim

Arah makes narrow, verifiable engineering guarantees and explicitly avoids overclaiming:

- **Weight rebuild determinism ≠ forward-kernel determinism.** Bit-identical rebuilds guarantee identical parameter tensors across machines; forward-pass outputs can still vary across GPU architectures, BLAS backends, or library versions unless an explicit deterministic-kernel mode is used and verified.
- **No generalization claims beyond measured shift envelopes.** Arah measures and reports covariate shift and applicability domains between tiers; it never certifies behavior under unmeasured distribution shift.
- **Holdout tracking is honest bookkeeping, not cryptographic security.** Deleting or resetting a local `.arah/` store clears local exposure history, though unanchored or session-only ledgers are explicitly flagged and blocked from `held-out` status.
- **Theorem links certify mathematics, not downstream accuracy.** A checked or formal theorem link verifies a mathematical property (and, when two-layer certified, its finite-precision gap); task performance still requires controlled empirical evaluation.
- **Full-LLM formal float verification remains an open research problem.** Arah records the exact scope and evidence kind of every claim rather than extrapolating small-model proofs to frontier-scale models.

---

## Public References

- **Fast Weights & Weight-Space Compilation:** Schmidhuber (1991), *Learning to Control Fast-Weight Memories*; Schlag, Irie & Schmidhuber (2021), *Linear Transformers Are Secretly Fast Weight Programmers* ([arXiv:2102.11174](https://arxiv.org/abs/2102.11174)); Lindner et al. (2023), *Tracr: Compiled Transformers as a Laboratory for Interpretability* ([arXiv:2301.05062](https://arxiv.org/abs/2301.05062)).
- **Direct Weight Editing & Closed-Form Solvers:** Meng et al. (2022/2023), *ROME* / *MEMIT*; Fang et al. (2025), *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models* ([arXiv:2410.02355](https://arxiv.org/abs/2410.02355)); Frantar & Alistarh (2022), *Optimal Brain Compression* ([arXiv:2208.11580](https://arxiv.org/abs/2208.11580)); McDonnell et al. (2023), *RanPAC* ([arXiv:2307.02251](https://arxiv.org/abs/2307.02251)); Nagel et al. (2019), *Data-Free Quantization Through Weight Equalization and Bias Correction* ([arXiv:1906.04721](https://arxiv.org/abs/1906.04721)).
- **Inheritance, Pruning, Growth & Compression:** Xu et al. (2024), *Initializing Models with Larger Ones* ([arXiv:2311.18823](https://arxiv.org/abs/2311.18823)); Kwon et al. (2022), *A Fast Post-Training Pruning Framework for Transformers* ([arXiv:2204.09656](https://arxiv.org/abs/2204.09656)); SliceGPT, Wanda, Net2Net, TIES, DARE, Git Re-Basin; *MHA2MLA* ([arXiv:2502.14837](https://arxiv.org/abs/2502.14837)); *TransMLA* ([arXiv:2502.07864](https://arxiv.org/abs/2502.07864)).
- **Cross-Model Alignment & Transfer:** Bansal, Nakkiran & Barak (2021), *Revisiting Model Stitching* ([arXiv:2106.07682](https://arxiv.org/abs/2106.07682)); Moschella et al. (2023), *Relative Representations* ([arXiv:2209.15430](https://arxiv.org/abs/2209.15430)); Maiorca et al. (2023), *Latent Space Translation via Semantic Alignment* ([arXiv:2311.00664](https://arxiv.org/abs/2311.00664)); Hazy Research (2026), *Plato's Key* ([blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)); *Plato's Imprint* (2026).
- **Sequential Testing, Controls & Evaluation Rigor:** Ramdas & Wang (2024), *Hypothesis Testing with E-values* ([arXiv:2410.23614](https://arxiv.org/abs/2410.23614)); Xu, Fischer et al. (2025), *Online Multiple Testing with E-values* ([arXiv:2311.06412](https://arxiv.org/abs/2311.06412)); Dehghani et al. (2021), *The Efficiency Misnomer* ([arXiv:2110.12894](https://arxiv.org/abs/2110.12894)); Eyuboglu et al. (2022), *Domino* ([arXiv:2203.14960](https://arxiv.org/abs/2203.14960)); Mueller et al. (2025), *MIB: A Mechanistic Interpretability Benchmark* ([arXiv:2504.13151](https://arxiv.org/abs/2504.13151)); Tyen et al. (2024), *LLMs Cannot Find Reasoning Errors, but Can Correct Them Given the Error Location* ([arXiv:2311.08516](https://arxiv.org/abs/2311.08516)); Yang et al. (2024), *SWE-agent* ([arXiv:2405.15793](https://arxiv.org/abs/2405.15793)); Tao (2025), *Mathematical Exploration and Discovery at Scale* ([blog](https://terrytao.wordpress.com/2025/11/05/mathematical-exploration-and-discovery-at-scale/)); `wsplab` ([GitHub](https://github.com/Ahmedn1/wsplab)).
- **Architecture Search & Hardware Profiling:** Li & Talwalkar (2019), *Random Search and Reproducibility for Neural Architecture Search* ([arXiv:1902.07638](https://arxiv.org/abs/1902.07638)); Yang et al. (2020), *NAS Evaluation Is Frustratingly Hard* ([arXiv:1912.12522](https://arxiv.org/abs/1912.12522)); *STAR* ([arXiv:2411.17800](https://arxiv.org/abs/2411.17800)); *ASI-Arch* ([arXiv:2507.18074](https://arxiv.org/abs/2507.18074)); Arm ExecuTorch ETRecord/ETDump profiling guides; OpenSSF `model_signing` & CycloneDX 1.7 ML-BOM.
