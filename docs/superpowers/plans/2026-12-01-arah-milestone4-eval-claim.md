# Milestone 4 Plan: EVAL (Phase 3) + CLAIM 1–5 (Phase 4)

## Goal
Build the honest, mathematically verified evaluation and evidence-gated claim layer (`arah.eval` and `arah.claim`) that powers `RUN`, `FB`, `CAP`, `INH 7b`, and `ARCH` — grounded in primary 2024–2026 literature and Lean-4-verified theorems from `../solved`, reusing `arah._exact`, `arah.meter`, `arah.claims`, `arah.reach`, and `arah.store` with zero duplication.

## Task Breakdown (Parallelizable Waves)

### Wave 1 (Disjoint Modules)
- **M4.1 — Exact Contracts, Oracle Gates & Split Evidence Kinds (`src/arah/eval/contracts.py`, `oracles.py`):**
  - Shape/dtype, invariance/equivariance, algebraic/geometric identity contracts with dtype & condition-number tolerances and replayable counterexamples + hardware fingerprint.
  - Oracle independence tracing (`TorchDispatchMode` / pointer check ensuring oracle never reads subject parameter tensors) + falsifiability gate (seeded mutations MUST make oracle fail).
  - Split `checked` evidence kinds: `sampled`, `exhaustive(domain)`, `bound_verified(tool, version, hardware)`, `model_checked`, sealed via `Claim._from_verified` + `_VERIFIER_TOKEN`.
- **M4.2 — Anytime-Valid Sequential Gating, Online e-GAI/e-LORD & Multi-Fidelity Cascades (`src/arah/eval/sequential.py`):**
  - Paired empirical-Bernstein / GRAPA betting e-processes (Ville's inequality; anytime-valid optional stopping).
  - Online FDR via `e-GAI` / `e-LORD` with `O(log t)` `e-closure` (Zhang et al. ICML 2025; Xu, Fischer et al. 2025) + batch `e-BH` & `e-Bonferroni` (`anytime-evalue-barriers`).
  - Lean-verified `MultiFidelity.lean`: Smith's rule `c_k / (1 - r_k)` cascade ordering, multi-fidelity control-variate phase-transition gate `c_Y / c_X < (1 - sqrt(1 - rho^2)) / (1 + sqrt(1 - rho^2))` + optimal split `n2*/n1*`, and distribution-free VoI stopping ceiling `(sqrt(Delta^2 + sigma_tilde^2) - Delta) / 2`.
  - Exact certification sample-size theorem `ceil(ln(delta) / ln(1 - alpha))` (`certification-samples`) and noise-unit stability gates (refuses thresholds finer than noise floor -> `"inconclusive"`).
- **M4.3 — Four Isolated Data Tiers, Holdout Guard & Generalization/Shift Barriers (`src/arah/eval/tiers.py`, `shift.py`):**
  - Content-hashed, cluster-aware four-tier splitter (`practice`, `gate`, `calibration`, `holdout`) with leave-one-family-out / leave-one-generator-out designs.
  - Decision-only HoldoutGuard backed by `ExposureLedger` (store or file), blocking `"sealed holdout"` on reused items or `donor_exposed="unknown"`.
  - Lean-verified `SplitLeakage.lean`, `conformal-shift-barriers`, `separability-ceiling`:
    - Multi-covariate TV shift + exact Wasserstein-1 Lipschitz interval;
    - Kish ESS triviality barrier (`n_eff < 1/alpha` refuses weighted conformal intervals) & intra-cluster `N_eff = G m / (1 + (m-1) rho)` + cluster-split leakage floor `p_coll >= f(1 - 1/m_bar)`;
    - Exact Y-randomization null `R^2` floor `tr(P)/n` & exact LOO leverage identity `(y_i - y_hat_i) / (1 - H_ii)`;
    - Exact McShane–Whitney Lipschitz applicability-domain envelope `[f_-(z), f_+(z)]` (width `<= 2 L min_i d(z, x_i)`);
    - Sharp TV-overlap ranking ceilings (`AUC <= 1 - (1 - delta)^2 / 2`, PR-AUC, Top-chi enrichment).

### Wave 2 (Consumes Wave 1)
- **M4.4 — Honest Panel Statistics, Matched Controls, Benchmark Freezes & Multi-Factor Comparison (`src/arah/eval/panels.py`, `compare.py`, `controls.py`):**
  - Honest panel summaries: per-item deltas, sign counts, `mean_driven_by`, LOO sign stability, metric floor, automatic `"underpowered"`, generator solvability (`oracle@K >= threshold`) + conditional selector capture, calibration claim summaries (AUROC/Spearman + MAE/ECE + nuisance correlation across all panels).
  - Per-edit matched-region/size/magnitude random overlay controls + whole-model controls.
  - Content-addressed `BenchmarkFreeze`, measured-vs-cached labelling, matched information budgets, protected metric registry, pipeline role isolation (detecting self-judging), `compare(..., factors=[...])` refusing single-factor credit on multi-factor diffs (suggesting factorial/ablation arms).
- **M4.5 — Artifact-Bound Claims, Two-Layer Claims, e-BH Certification, Capability Registry & Report Guard (`src/arah/claim/`):**
  - `ArtifactClaim` citing `(artifact_digest, field_path)`, deriving status strictly from controls on file, refusing claims over `trace_reach` `never_read` weights.
  - Two-layer claims (`CLAIM.5`): `R` statement separated from float realization with exact `arah._exact` weight gap + discrete top-k/argmax margin certificate.
  - `e-BH` family certification (`CLAIM.4`).
  - Evidence-gated `CapabilityRegistry` (`CLAIM.1`) with automatic decay on config/evidence change.
  - `ReportGuard` (`CLAIM.2`): renders verified numbers strictly from artifact/ledger IDs, failing on undeclared/overstated/hand-typed claims.

### Wave 3
- **M4.6 — Public API (`arah.eval`, `arah.claim`, lazy exports), Off-POSIX Verification, End-to-End Tests, Roadmap Update & Final-Wave Hardening.**
