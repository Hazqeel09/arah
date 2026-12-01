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
| **CAP** | Probe-class-scoped capacity diagnostics, controlled capacity-vs-data scaling, 3-axis measurement-noise scaling law, competing-hypothesis experiment planner | ✅ Shipped | `FB`, `EVAL` |
| **RUN** | Epoch-based authoring runner, exploratory branches, Hedge edit-family prior, bounded deterministic briefs (with 3-axis & readout verdicts), VoI stopping, behavioral `git-bisect` | ✅ Shipped | `EVAL`, `CLAIM (1–5)`, `FB`, `CAP` |
| **INH (7b)** | Out-of-core streaming dissection, representation grounding, controlled selection, surgical transplant, function-preserving growth, multi-parent merges | ✅ Shipped | `INH (7a)`, `EVAL`, `FB` |
| **CORE (2b)** | Rebuildable edit-shape algebra (`add`, `scale`, `rank1_update`, `project_out`, `prune_mask`, `write_key`), bit-identical recipe compilation, behavioral patch composition | ✅ Shipped | `CORE (1)`, `HIST` |
| **BENCH** | Pre-registered benchmark suite (`arah-bench`) measuring harness efficacy, feedback lift, null-task false-commit rates, and external WSP suites | ✅ Shipped | `RUN`, `FB`, `INH (7b)` |
| **TGT** | Deployment target profiling (local & edge), roofline/Amdahl/successive-halving bounds, exact DAG live-buffer memory scheduling, step-aware mixed precision | ✅ Shipped | `RUN`, `FB` |
| **ARCH** | Multimodal `ArchSpec` DAGs, typed `ArchOp` transforms, attention-geometry barriers, verification-aware Pareto archive, certified shortcuts, matched-capacity shootouts | ✅ Shipped | `INH (7b)`, `TGT`, `RUN` |
| **XFER** | Geometry/sink preflight, auto-whitened trajectory Procrustes, reusable causal interfaces, null-space & multi-donor imprinting, exact RMSNorm rotation, zero-hook dark folding | ✅ Shipped | `INH (7b)`, `FB`, `CLAIM (1–5)` |
| **CLAIM (6–7)** | Formal theorem adapters (Lean 4 kernel audit, TorchLean), Experimental Protocol Compiler, and open provenance interop (in-toto/DSSE, CycloneDX 1.7 ML-BOM, model cards, claim graphs) | ✅ Shipped | `CLAIM (1–5)` |
| **SRC** | Zero-parameter geometric/constraint/Fourier circuits, portable inverse compiler, Statistical CEGIS, reusable repair procedure library, protocol-checked `run_authoring_loop`, 12-tool MCP server | ✅ Shipped | `CORE (2b)`, `RUN`, `CLAIM (6–7)` |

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

### CAP: Scoped Capacity Diagnostics, 3-Axis Noise Scaling & Experiment Planning
Prevents authored models from staying artificially small while distinguishing capacity bottlenecks from data, memory, measurement-noise, or representation limits.

- **Five-way diagnosis & 3-axis noise scaling (`arah.cap.diagnose`, `arah.cap.noise_scaling`):** classifies bottlenecks strictly within the declared probe class as `underfit`, `capacity_limited`, `data_limited`, `corpus_memory_limited`, or `representation_limited` using ridge/rank floors, LOO gaps, DoF-to-$N_{\text{eff}}$ ratios, and controlled capacity-vs-data scaling curves; adds the 3rd scaling axis — measurement SNR — via `fit_noise_scaling_law`, calibrated `probe_noise_scaling`, architecture robustness frontier comparison (`compare_architecture_noise_robustness`), and unified 3-axis bottleneck attribution (`diagnose_three_axis_bottleneck`).
- **Diagnostic experiment planner:** ranks competing-hypothesis experiments by expected Shannon mutual information, value of information, and Smith cascade cost, freezing undetermined constants automatically in data-starved regimes.

### RUN: Epoch-Based Authoring Runner & Behavioral Bisect
Orchestrates weight authoring as an inspectable, budgeted, epoch-driven loop.

- **Structured epoch execution:** `AuthoringRun` and `RunLimits` enforce token, forward-pass, edit, wall-time, and holdout budgets; run cheap-first cascades and online `e-GAI` commit gates against matched controls; support exploratory multi-edit branches over `HIST` and explicitly labeled `write-then-polish` pathways; and adapt edit-family selection with a Hedge / KL mirror-descent prior.
- **Bounded memory & debugging:** deterministic, bounded per-epoch briefs built directly from ledger state (frontier, do-not-repeat signatures, located feedback, capacity, 3-axis noise, and readout verdicts with strict anti-leak guards); value-of-information stopping; and `O(log N)` e-value-gated behavioral `git-bisect` (`bisect_regression`, `bisect_store_commits`) to isolate regression-inducing commits.

### INH 7b: Out-of-Core Dissection, Surgical Transplant, Growth & Merging
Extends the donor compiler from whole-checkpoint compression to selective inheritance and cross-family synthesis—even when donors exceed local VRAM.

- **Out-of-core streaming & static dissection (`arah.donor.stream`, `arah.donor.dissect`)**: block-by-block safetensors streaming into strictly budgeted RAM/VRAM staging (`stream_layers`, `stream_moe_block`) with zero resident retention between blocks and sparse MoE expert skipping; zero-forward static virtual QK/OV circuit, Schur spectral bound, MoE router geometry, and Cheeger modularity dissection (`dissect_static_circuits`, `cheeger_spectral_conductance`); representation grounding (`ground_donors`) with Woodbury LOO ridge probes against random controls; and cross-family comparative dissection (`compare_donors`, `align_cross_tokenizer_anchors`) with Bayes-conflict routing.
- **Controlled selection, surgical transplants & float-exact growth (`arah.donor.select`, `arah.donor.transplant`, `arah.donor.growth`)**: grounded `Rationale`-backed unit selection under matched random, magnitude-only, and calibration-swap controls (`select_donor_units`); `plan_transplant`, `check_local_equivalence`, surgical pruning cliff ladders (`evaluate_surgical_ladder`), and 3-arm teacher ablations; and float-exact structural growth transforms (`widen_replicate`, `insert_identity_block`, `permute_units`, `verify_on_probes`).
- **Multi-parent merges & standalone certification (`arah.donor.merge`)**: Krogh–Vedelsby ensemble ambiguity verification (`krogh_vedelsby_check`), weight-gap-certified parent merges (`merge_parent_weights`), and isolated `sys.meta_path` subprocess standalone certification (`certify_standalone_subprocess`).

### CORE 2b: Rebuildable Edit Algebra & Behavioral Patch Composition
Expands the edit layer so high-level edits from `FB`, `INH`, and `RUN` remain compact, serializable, and deterministically rebuildable.

- **Typed edit algebra (`arah.edit.algebra`)**: canonical-JSON-serializable edit operations (`AddOp`, `ScaleOp`, `Rank1UpdateOp`, `ProjectOutOp`, `PruneMaskOp`, `WriteKeyOp`) compiled via `compile_edit_recipe` into bit-identical `Recipe`s with exact dyadic weight-gap certification (`apply_edit_op_certified`).
- **Behavioral patch composition (`compose_patches`)**: verifies individual target and preservation contracts, detects cross-patch weight and behavioral interference, performs dependency-respecting automatic reordering when order resolves conflict, and emits structured `ConflictDiagnosis` reports when joint solves or routing are required.

### BENCH: Pre-Registered Benchmark Harness (`arah-bench`)
Empirically tests whether Arah's harness and located feedback improve weight-space authoring, rather than asserting it.

- **Frozen diagnostic & external WSP tasks (`arah.bench.tasks`)**: deterministic built-in tasks (`make_null_noise_task`, `make_impossible_rank_task`, `make_interacting_fault_task`, `make_repairable_linear_task`, `make_memorisable_tiny_task`) plus external WSP benchmark adapters (`load_external_wsp_tasks`).
- **Pre-registered scorecards & holdout-isolated evaluation (`arah.bench.scorecard`, `arah.bench.harness`)**: immutable, digest-locked `PreRegisteredScorecard`s separating `fresh_sealed` from `regression_only` and `efficiency` gates, evaluated by `run_benchmark_suite` with automatic holdout stripping, single-use `HoldoutGuard` enforcement, matched controls, null false-commit rate, and impossible-task diagnosis accuracy.

### TGT: Deployment Target Profiling, Roofline & Exact Scheduling
Brings hardware-grounded efficiency feedback into the same authoring loop as quality.

- **Declared target profiles (`arah.tgt.profile`)**: named hardware presets (`rtx_5060_8gb_16gb_ram`, `rtx_3090_24gb`, `edge_cpu_4gb`, `datacenter_h100_80gb`) and `profile_model_on_target` reporting per-module weight/activation VRAM, FLOPs, measured wall latency, roofline floor, streaming recommendations, and bottleneck attribution.
- **Analytical ceilings & exact scheduling (`arah.tgt.roofline`, `arah.tgt.schedule`)**: Amdahl speedup bounds (`amdahl_speedup_bound`), compute/memory/PCIe roofline analysis (`roofline_analysis`), budget-conserved successive halving plans (`successive_halving_budget`), exact minimum live-buffer DAG execution scheduling (`minimum_live_buffer_schedule`), and Lipschitz-certified step-aware mixed-precision planning (`plan_step_aware_precision`).

### ARCH: Typed Architecture Editing, Certified Shortcuts & Matched-Capacity Shootouts
Supports architecture-level edits that inherit weights from existing models rather than restarting from scratch, gated by mathematical attention barriers and strict capacity matching.

- **Multimodal `ArchSpec` DAGs & typed operators (`arah.arch.spec`, `arah.arch.ops`):** content-addressed declarative DAGs supporting vision, proprioception, sequence, latent, and memory modalities (`build_module`, `to_dag_schedule`) edited via typed transforms (`ffn_to_glu`, `kq_svd_compress`, `mha_to_mla`, `add_ridge_skip`, `attach_exact_branch`, `attach_retrieval_memory_track`, `insert_pocs_circuit`, `matched_random_arch_op`).
- **Attention-geometry barriers & certified shortcuts (`arah.arch.diagnostics`, `arah.arch.ops`):** analytical checks for Dobrushin rank collapse, Eckart–Young linear-attention rank walls, sliding-window truncation bounds, log-sum-exp Lipschitz stability, and multi-head pruning error; plus `CertifiedShortcutRouter` and `evaluate_certified_shortcut` routing high-margin inputs through fast paths with exact `ParameterAccounting` and reference-agreement guarantees.
- **Verification-aware Pareto archive & matched-capacity shootouts (`arah.arch.shootout`):** `ParetoArchive` strictly partitions candidates by framework-computed verification equivalence class (`exact-bit`, `exact-value`, `approximate-training-free`, `fitted`, `trained-short`) so empirical models never evict exact ones; `run_architecture_shootout` evaluates candidates (such as `make_bert_encoder_spec` vs. `propose_better_bert_spec`) under matched parameter budgets and matched random `ArchOp` controls.

### XFER: Trajectory Procrustes, Causal Interfaces, Null-Space Imprinting & Zero-Hook Dark Folding
Transfers representations and knowledge across models with full provenance, strict controls, and permanent weight-space folding so donors and hooks can be unplugged at runtime.

- **Geometry preflight, auto-whitened alignment & reusable causal interfaces (`arah.xfer.geometry`, `arah.xfer.procrustes`):** diagnoses participation ratio, superposition interference, attention-sink collapse, and CKA-vs-transfer decoupling (`audit_geometric_cleanliness`); aligns multi-layer trajectories with automatic spectral whitening on sink collapse (`fit_procrustes_map`, `fit_trajectory_maps`, `check_n_model_cycle_consistency`); and fits reusable `CausalInterface` / `CausalABI` bridges (`fit_causal_interface`, `compose_via_causal_interface`) composing multiple independent capabilities on a single recipient interface.
- **Null-space weight imprinting & RMSNorm rotation (`arah.xfer.imprint`, `arah.xfer.rotate`):** sequential layer-by-layer Woodbury null-space imprinting (`imprint_trajectory_into_layers`), preservation–plasticity curves (`preservation_plasticity_curve`), post-freeze strict-absence verification (`generate_post_freeze_facts`, `verify_strict_absence_transfer`), shuffled controls (`run_shuffled_imprint_control`), multi-donor joint-null-space imprinting (`imprint_multi_donor_joint_null_space`), and exact RMSNorm orthogonal residual rotations (`rotate_residual_block`).
- **Readout diagnosis & zero-hook dark folding (`arah.xfer.dark_fold`):** distinguishes recoverable readout bottlenecks from latent reasoning absence (`diagnose_readout_vs_reasoning`), transfers linear probes across aligned models (`transfer_linear_probe`), and folds rank-1 self-gated amplification permanently into weights (`fold_self_gated_amplification`) with optional null-space preservation, zero runtime hooks, and isolated subprocess standalone certification.

### CLAIM 6–7: Formal Theorem Adapters, Experimental Protocol Compiler & Provenance Interop
Connects Arah's claim system to external proof checkers, static statistical protocol verification, and open ML supply-chain standards.

- **Formal theorem adapters (`arah.claim.theorems`):** pluggable `LeanTheoremAdapter` and `TorchLeanAdapter` linking declarations by content hash, auditing `#print axioms` output against standard axioms, demoting stale receipts automatically on file mutation, and promoting verified receipts to `Status.formal` (`promote_formal_claim`).
- **Experimental Protocol Compiler (`arah.claim.protocol`):** statically and trace-verifies authoring and evaluation transcripts (`ProtocolSpec`, `ProtocolStep`, `compile_and_verify_protocol`) against raw-gate leakage, panel rebundling, human-feedback leakage, holdout contamination, calibration reuse, and decision-budget overruns, emitting verifier-sealed `ProtocolComplianceCertificate`s.
- **Open provenance interop (`arah.claim.interop`):** exports in-toto v1 statements (`export_in_toto_statement`) wrapped and verified in DSSE envelopes (`wrap_dsse_envelope`, `verify_dsse_envelope`), CycloneDX 1.7 ML-BOMs with zero license fabrication (`export_cyclonedx_ml_bom`), `ReportGuard`-backed Hugging Face model cards (`export_hf_model_card`), and structured claim graphs (`export_claim_graph`).

### SRC: Exact Circuits, Inverse Compiler, Statistical CEGIS, Repair Procedures & MCP Agent Harness
Completes the weight-space authoring stack with exact zero-parameter circuits, portable decompilation, counterexample-guided synthesis, cross-family procedure transfer, and sandboxed LLM tooling.

- **Exact circuits & portable inverse compiler (`arah.src_comp.circuits`):** zero-parameter `SE3FrameCircuit` (with `verify_se3_equivariance`), alternating-projection `POCSProjectionLayer`, `FourierModAddCircuit`, `LinearThresholdCircuit`, and `FiniteStateTransitionCircuit`; plus `decompile_mod_add_circuit`, `decompile_to_symbolic_ir`, and `recompile_portable` targeting portable Python and exact Torch recipes with exhaustive verification.
- **Statistical CEGIS & reusable repair procedures (`arah.src_comp.cegis`, `arah.src_comp.procedures`):** McShane–Whitney counterexample-ball repair (`run_cegis`) gated by contracts and anytime-valid e-processes; and `ProcedureLibrary` mining model-agnostic diagnostic-and-edit procedures from winning runs (strictly forbidding raw weight deltas), matching and transferring them across unseen model families, and freezing libraries against mutation.
- **Turnkey authoring loop & sandboxed MCP server (`arah.src_comp.mcp_server`):** `run_authoring_loop` and `verify_run_protocol` drive LLM callbacks over bounded epoch briefs with automatic procedure recommendations and protocol compliance enforcement; `ArahMCPServer` exposes 12 sandboxed, default-deny JSON-RPC 2.0 tools (closed-form solvers, capacity/noise/readout diagnostics, shift & surrogate checks, protocol verification, briefs, procedures, and `ReportGuard`) ready for any MCP-compatible LLM client.

---

## Milestone Build Order

| # | Milestone | Pillars | Status | Rationale |
|---|---|---|---|---|
| 1 | Core | `CORE (1)` | ✅ Shipped | Foundation for recipe storage, deterministic rebuilds, and self-verifying checkpoints. |
| 2 | History | `HIST (2a)` | ✅ Shipped | Every subsequent edit, diff, blame, and revert commits through the DAG. |
| 3 | Donor Compiler | `INH (7a)` | ✅ Shipped | Safe lazy loading, certified compression, reach tracing, and measured training-free verification. |
| 4 | Evaluation & Claims | `EVAL`, `CLAIM (1–5)` | ✅ Shipped | Controls, isolated tiers, holdout guards, and artifact-bound claims before iterative editing. |
| 5a | Runner, Feedback & Capacity | `FB`, `CAP`, `RUN` | ✅ Shipped | Forward-only causal localization, closed-form solvers, capacity & 3-axis noise diagnosis, and epoch runner. |
| 5b | Inheritance & Edit Algebra | `INH (7b)`, `CORE (2b)` | ✅ Shipped | Out-of-core dissection, transplants, growth, merges, and rebuildable typed edit algebra. |
| 6 | Targets & Profiling | `TGT`, `BENCH` | ✅ Shipped | Hardware-grounded efficiency feedback, exact scheduling, and pre-registered harness validation. |
| 7 | Architecture Search | `ARCH` | ✅ Shipped | Multimodal DAG specs, typed architecture transforms, attention barriers, Pareto partitioning, certified shortcuts, and matched-capacity shootouts. |
| 8 | Verification, Transfer & Sources | `CLAIM (6–7)`, `XFER`, `SRC` | ✅ Shipped | Formal proof adapters, Experimental Protocol Compiler, supply-chain interop, cross-model causal interfaces & zero-hook dark folding, inverse compiler, CEGIS, repair procedures, and 12-tool MCP server. |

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
