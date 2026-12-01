# Milestone 5a Plan: Walking Skeleton + FB (Phase 8b) + RUN (Phase 8) + CAP + Behavioral git-bisect

## Goal
Ship the complete, honest, gradient-free authoring loop (`arah.fb`, `arah.cap`, `arah.run`) built directly on `CORE`, `HIST`, `INH 7a`, `EVAL`, and `CLAIM`, plus the **end-to-end Walking Skeleton vertical slice** proving the entire loop commits real, verified, control-beating edits and refuses null/noise edits.

## Parallel Wave Breakdown

### Wave 1 (3 Disjoint Worktrees)
- **M5a.1 — Located Feedback, Closed-Form Solvers & Active Probes (`src/arah/fb/`):**
  - `ablation.py`: Forward-only per-region/layer/head causal attribution (reusing `trace_reach` & `with_budget`), **Location × Construction** factorial decomposition (WeightCode Table 10), counterfactual edit previews (`preview_edit`), and **ULP-stability spectrum** (`±1-ULP` flip rates + `check_sub_ulp_stagnation`).
  - `solvers.py`: Exact Woodbury/PRESS LOO auto-regularized `ridge_fit`, AlphaEdit / Plato's Imprint **null-space-projected** `null_space_fit` (with certified background preservation residual), and **Exact-Fit in Dyadic Rationals `Q`** (`exact_rational_ridge_fit` for head-sized `d <= 256`, rounded once at final cast with exact residual certificate — 100% deterministic across CPU/CUDA).
  - `epistasis.py`: Walsh–Hadamard edit interaction & sign-epistasis diagnostics (`epistasis-fourier-barriers`), Kiefer–Wolfowitz D-optimal active probe selection (`ExperimentalDesign.lean`), correlated batch MI & portfolio envelopes (`PortfolioBounds.lean`), and `e-BH` multi-finding selection.
- **M5a.2 — Capacity, Controlled Scaling & Diagnostic Experiment Planner (`src/arah/cap/`):**
  - `diagnose.py`: Scoped, evidence-gated capacity diagnoses (`underfitting_head`, `representation_limited`, `data_starved`, `corpus_memory_limited`, `task_conditional_sparsity`, `editability_score`) — never overclaiming beyond the tested probe class.
  - `scaling.py`: Controlled capacity-vs-data scaling diagnostics (`compact` vs `2x` width, `N` vs `kN` curves, `DoFLedger` + `N_eff` + `linear_smoother_null_r2` + `loo_leverage_residuals`), automatically freezing undetermined constants when complexity outruns evidence.
  - `planner.py`: Competing-hypothesis **Diagnostic Experiment Planner** choosing the cheapest VoI-optimal experiment separating rival failure explanations (head vs representation vs data vs noise vs shift vs search) via `voi_stopping_bound` + `smith_cascade_order`.
- **M5a.3 — Epoch-Like Authoring Runner, Deterministic LLM Brief & Behavioral `git-bisect` (`src/arah/run/`):**
  - `loop.py`: `RunLimits`, `AuthoringRun`, unified adaptive-reuse protocol (`practice` -> coarse `gate` -> single-use sealed `holdout`), honest epoch curves, **exploratory multi-edit branches** over `HIST` (`Store` branch -> joint promotion to `main` so interacting repairs aren't killed mid-fix!), `write-then-polish` labeled pathway, `OnlineEController` (`e-gai`/`e-lond` + `O(log t)` `e-closure`) commit gating, `voi_stopping_bound` + VoI-priced `acquire` action, and Hedge / KL mirror-descent / curvature-sharpened submodular edit-family prior (`mirror-descent-barriers`).
  - `brief.py`: Bounded, deterministic, LLM-actionable Markdown/JSON **Epoch Brief** designed so even mid-tier LLMs receive exact located diagnostics, counterfactual previews, ULP fragility, capacity diagnoses, and budget headroom.
  - `bisect.py`: **Behavioral `git-bisect`** over the `HIST` commit DAG using anytime-valid paired e-processes (`bisect_regression`), locating the exact culprit commit and emitting a replayable `Contract` regression test.

### Wave 2
- **M5a.4 — Public Lazy API (`arah.fb`, `arah.cap`, `arah.run`, `arah.__init__`), Off-POSIX Verification, End-to-End Walking Skeleton Test (real task + null-task control + behavioral `git-bisect`), Docs & Roadmap Update, Independent Adversarial Review, Full 6G Gate & Merge to `main`.**
