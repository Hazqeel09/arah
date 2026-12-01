"""Milestone 4 end-to-end integration tests: EVAL + CLAIM pipeline and off-POSIX lazy API.

Exercises every stage of Milestone 4 with zero mocks:
1. Cluster-aware four-tier split, LOFO/LOGO, multi-covariate shift, McShane-Whitney
   envelope, weighted conformal Kish-ESS barrier, surrogate paradox, Goodhart chi2,
   and linear-smoother null R^2.
2. Exact/numeric contracts + oracle independence & falsifiability gates -> verifier-sealed
   ``Status.checked`` claim with split ``evidence_kind``, plus ``Claim.from_json`` demotion.
3. Matched random overlay + WSP-12 inference-only & mechanical baselines -> anytime-valid
   GRAPA e-process + stability gate + online e-GAI/e-LOND controller & e-closure.
4. Honest panel summary, generator-selector solvability & capture decomposition,
   calibration summary, and multi-arm comparison (multi-factor refusal + ablations,
   self-judging refusal, protected metric registry).
5. Decision-only ``HoldoutGuard`` backed by ``Store``-persisted ``ExposureLedger`` +
   ``store.fsck(full=True).ok``.
6. Artifact-bound claims (``trace_reach`` ``never_read`` & config-digest refusal),
   ``TwoLayerClaim`` (exact dyadic ``WeightGapCertificate``, ``2*delta`` ``MarginCertificate``,
   ``check_sub_ulp_stagnation``), ``e-BH`` family certification, ``CapabilityRegistry``
   (promotion, ``AssumptionSpec`` ``plan_revalidation``, decay, JSON round-trip ``reverify``),
   and ``ReportGuard`` (verified template rendering, unlinked-number & overstatement refusal,
   WSP-12 audit).
7. Fresh subprocess off-POSIX (``sys.modules["fcntl"] = None``) lazy-import verification
   for ``arah``, ``arah.eval``, and ``arah.claim``.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

import arah
from arah import (
    Basis,
    CapabilityRegistry,
    Claim,
    Exactness,
    HoldoutGuard,
    ReportGuard,
    Status,
    Store,
    author,
    check_contract,
    compare_arms,
    trace_reach,
    verify_contract_claim,
    weight,
)
from arah._canonical import canonical_digest
from arah.claim import (
    WSP12_REQUIRED_ITEMS,
    AssumptionSpec,
    CapabilityState,
    FamilyCertItem,
    FloatLayer,
    LedgerRecord,
    PromotionRecord,
    TwoLayerClaim,
    bind_artifact_claim,
    certify_claim_family,
    certify_real_layer,
    certify_topk_margin,
    check_sub_ulp_stagnation,
    verify_artifact_claim,
    verify_weight_gap,
    wsp12_checklist,
)
from arah.errors import ClaimError, ComparisonError, HoldoutError, ShiftError
from arah.eval import (
    ArmRecord,
    BenchmarkFreeze,
    CertificationPower,
    EvidenceKind,
    HardwareEnv,
    IdentityContract,
    OnlineEController,
    PipelineRoles,
    ProtectedMetricRegistry,
    SeedRecord,
    ShapeDtypeContract,
    TierCertificationPower,
    TierItem,
    check_shift,
    e_closure,
    evaluate_edit_against_controls,
    goodhart_chi2_bound,
    grapa_eprocess,
    linear_smoother_null_r2,
    lofo_splits,
    logo_splits,
    matched_random_overlay,
    mcshane_whitney_envelope,
    run_oracle_gate,
    split_tiers,
    stability_gate,
    summarize_calibration,
    summarize_panel,
    summarize_solvability_and_capture,
    surrogate_paradox_check,
    weighted_conformal_quantile,
)
from arah.meter import DatasetRef, items_digest
from arah.recipe import eye, literal, zeros


class _TwoBranchLinear(arah.Module):
    """Authored model with one active linear branch and one dead (never-read) weight."""

    def __init__(self, *, scale: float = 2.0) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 2)
        author(
            self,
            {
                "proj.weight": weight(
                    literal([[scale, 0.0, 0.0, 0.0], [0.0, scale, 0.0, 0.0]]),
                    why="project first two coordinates with exact scaling",
                    author="e2e",
                    basis=Basis.derived,
                    derivation="y_0 = scale * x_0, y_1 = scale * x_1",
                ),
                "proj.bias": weight(
                    zeros(),
                    why="zero bias",
                    author="e2e",
                    shape=(2,),
                    basis=Basis.author_choice,
                ),
            },
        )
        self.unused_weight = weight(
            eye(2),
            why="intentionally unreached weight for reach-gating check",
            author="e2e",
            basis=Basis.author_choice,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def _hex64(tag: str) -> str:
    return canonical_digest({"tag": tag})


def test_eval_and_claim_public_api_surface() -> None:
    """Both arah.eval and arah.claim expose sorted PEP 562 lazy surfaces with no shadowing."""
    assert dir(arah.eval) == sorted(arah.eval.__all__)
    assert dir(arah.claim) == sorted(arah.claim.__all__)

    for name in arah.eval.__all__:
        assert hasattr(arah.eval, name), f"missing arah.eval.{name}"
    for name in arah.claim.__all__:
        assert hasattr(arah.claim, name), f"missing arah.claim.{name}"

    # Disambiguated CertificationPower classes are distinct and both exported.
    assert CertificationPower is not TierCertificationPower
    assert arah.eval.CertificationPower is arah.eval.sequential.CertificationPower
    assert arah.eval.TierCertificationPower is arah.eval.tiers.CertificationPower

    # Top-level lazy exports point to the exact same objects.
    assert arah.eval is sys.modules["arah.eval"]
    assert arah.claim is sys.modules["arah.claim"]
    assert arah.check_contract is check_contract
    assert arah.verify_contract_claim is verify_contract_claim
    assert arah.HoldoutGuard is HoldoutGuard
    assert arah.compare_arms is compare_arms
    assert arah.CapabilityRegistry is CapabilityRegistry
    assert arah.ReportGuard is ReportGuard

    with pytest.raises(AttributeError):
        _ = arah.eval.nonexistent_symbol  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        _ = arah.claim.nonexistent_symbol  # type: ignore[attr-defined]


def test_e2e_eval_and_claim_pipeline(tmp_path: Path) -> None:
    """Full 7-stage EVAL + CLAIM end-to-end pipeline with zero mocks."""
    # ------------------------------------------------------------------
    # Stage 1: Four-tier cluster split, LOFO/LOGO, shift & math barriers
    # ------------------------------------------------------------------
    items: list[TierItem] = []
    for fam_idx in range(10):
        cluster_id = f"fam-{fam_idx}"
        gen_id = f"gen-{fam_idx % 3}"
        # Keep families 8..9 post-cutoff so holdout gets post-cutoff clusters.
        ts = 2026.5 + 0.1 * fam_idx if fam_idx >= 8 else 2024.0 + 0.1 * fam_idx
        for member in range(4):
            item_id = f"{cluster_id}-m{member}"
            items.append(
                TierItem(
                    item_id=item_id,
                    digest=_hex64(item_id),
                    cluster_id=cluster_id,
                    generator_id=gen_id,
                    timestamp=ts,
                    covariates={
                        "length": float(20 + 5 * fam_idx + member),
                        "domain": "post" if fam_idx >= 8 else "pre",
                    },
                )
            )

    split = split_tiers(
        items,
        fractions=(0.5, 0.15, 0.15, 0.2),
        seed=7,
        cluster_by="cluster_id",
        cutoff_timestamp=2026.0,
    )
    assert len(split.practice) > 0
    assert len(split.gate) > 0
    assert len(split.calibration) > 0
    assert len(split.holdout) > 0
    # Zero cluster overlap across tiers and strictly post-cutoff holdout
    tier_clusters = [
        {it.cluster_id for it in split.tier(name)}
        for name in ("practice", "gate", "calibration", "holdout")
    ]
    for i in range(len(tier_clusters)):
        for j in range(i + 1, len(tier_clusters)):
            assert tier_clusters[i].isdisjoint(tier_clusters[j])
    assert all(float(it.timestamp or 0.0) >= 2026.0 for it in split.holdout)

    lofo = lofo_splits(items)
    logo = logo_splits(items)
    assert len(lofo) == 10
    assert len(logo) == 3

    shift_rep = check_shift(
        source_covariates={
            "length": [float(it.covariates["length"]) for it in split.practice],
            "domain": [str(it.covariates["domain"]) for it in split.practice],
        },
        target_covariates={
            "length": [float(it.covariates["length"]) for it in split.holdout],
            "domain": [str(it.covariates["domain"]) for it in split.holdout],
        },
        lipschitz_bounds={"length": 0.05},
    )
    assert shift_rep.tv_envelope_vacuous is True
    assert "domain" in shift_rep.disjoint_covariates
    assert shift_rep.covariates["length"].wasserstein1 is not None

    # McShane-Whitney applicability envelope
    x_train = np.array([[0.0], [1.0], [2.0]])
    y_train = np.array([0.0, 1.0, 2.0])
    mw_env = mcshane_whitney_envelope(x_train, y_train, np.array([[0.5], [10.0]]), lipschitz=1.0)
    assert mw_env.lower[0] <= 0.5 <= mw_env.upper[0]
    assert mw_env.half_width[1] > mw_env.half_width[0]

    # Weighted conformal quantile: Kish-ESS barrier refuses tiny ESS, passes healthy ESS
    with pytest.raises(ShiftError):
        weighted_conformal_quantile(
            scores=[0.1, 0.2, 0.3, 0.4],
            weights=[1000.0, 1.0, 1.0, 1.0],
            alpha=0.05,
        )
    wcp_ok = weighted_conformal_quantile(
        scores=np.linspace(0.05, 0.95, 50),
        weights=np.ones(50),
        alpha=0.1,
    )
    assert not wcp_ok.trivial_barrier_violated
    assert math.isfinite(wcp_ok.quantile)

    # Surrogate paradox cone, Goodhart chi^2 bound, and linear-smoother null R^2
    sp_ok = surrogate_paradox_check(rho_ts=0.85, rho_sy=0.85)
    sp_bad = surrogate_paradox_check(rho_ts=0.5, rho_sy=0.5)
    assert sp_ok.sign_guaranteed is True
    assert sp_bad.sign_guaranteed is False

    gh = goodhart_chi2_bound(
        q_weights=np.array([0.4, 0.3, 0.2, 0.1]),
        p0_weights=np.array([0.25, 0.25, 0.25, 0.25]),
        error_std=0.2,
    )
    assert gh.chi2 > 0.0
    assert gh.chi2_gap_bound > 0.0

    # Ridge smoother H = X (X^T X + lambda I)^{-1} X^T (non-idempotent -> tr(H^T H)/n < tr(H)/n)
    rng_np = np.random.default_rng(0)
    X_mat = rng_np.standard_normal((20, 4))
    H_ridge = X_mat @ np.linalg.solve(X_mat.T @ X_mat + 2.0 * np.eye(4), X_mat.T)
    null_r2 = linear_smoother_null_r2(H_ridge)
    assert 0.0 < null_r2 < float(np.trace(H_ridge) / 20.0)

    # ------------------------------------------------------------------
    # Stage 2: Contracts + Oracle gates -> verifier-sealed Status.checked
    # ------------------------------------------------------------------
    model = _TwoBranchLinear(scale=2.0)
    probe_inputs = [
        torch.tensor([[1.0, -0.5, 3.0, 4.0]]),
        torch.tensor([[-2.0, 1.5, 0.25, -1.0]]),
        torch.tensor([[0.5, 0.5, -0.5, 2.0]]),
    ]

    def _independent_ref(x: torch.Tensor) -> torch.Tensor:
        return 2.0 * x[:, :2]

    shape_verdict = check_contract(
        model,
        ShapeDtypeContract("proj_shape", expected_shape=(1, 2), expected_dtype=torch.float32),
        probe_inputs,
    )
    assert shape_verdict.passed

    id_verdict = check_contract(
        model,
        IdentityContract("proj_exact_identity", reference=_independent_ref, exact=True),
        probe_inputs,
    )
    assert id_verdict.passed
    assert id_verdict.evidence_kind is EvidenceKind.sampled

    def _oracle(x: torch.Tensor, y: torch.Tensor) -> bool:
        return bool(torch.allclose(y, _independent_ref(x), atol=1e-6))

    gate_receipt = run_oracle_gate(model, _oracle, probe_inputs[0], seed=0)
    assert gate_receipt.passed

    sealed_claim = verify_contract_claim(
        "proj computes exact 2x scaling on coordinates 0 and 1",
        Exactness.exact,
        id_verdict,
        oracle_gate=gate_receipt,
        require_oracle_gate=True,
    )
    assert sealed_claim.status is Status.checked
    assert sealed_claim.evidence[0]["evidence_kind"] == EvidenceKind.sampled.value

    # Loading serialized claim must demote Status.checked -> Status.heuristic
    reloaded_claim = Claim.from_json(sealed_claim.to_json())
    assert reloaded_claim.status is Status.heuristic

    # ------------------------------------------------------------------
    # Stage 3: Matched random overlays, WSP-12 controls, GRAPA & OnlineE
    # ------------------------------------------------------------------
    rand_w = matched_random_overlay(model.proj.weight.detach(), seed=42, preserve_norm=True)
    assert rand_w.shape == model.proj.weight.shape
    assert torch.allclose(
        torch.linalg.vector_norm(rand_w),
        torch.linalg.vector_norm(model.proj.weight.detach()),
        atol=1e-5,
    )

    n_ctrl = 48
    baseline_scores = [0.50 + 0.01 * ((i % 5) - 2) for i in range(n_ctrl)]
    edit_scores = [b + 0.25 for b in baseline_scores]
    matched_rand_scores = [b + 0.01 * ((-1) ** i) for i, b in enumerate(baseline_scores)]
    inference_only_scores = [b + 0.04 for b in baseline_scores]
    mechanical_scores = [b + 0.02 for b in baseline_scores]

    ctrl_res = evaluate_edit_against_controls(
        baseline_scores=baseline_scores,
        edit_scores=edit_scores,
        matched_control_scores={"matched_random": matched_rand_scores},
        inference_only_scores=inference_only_scores,
        mechanical_edit_scores=mechanical_scores,
        alpha=0.05,
        noise_sigma=0.02,
        method="grapa",
    )
    assert ctrl_res.beats_all_controls is True

    ep_res = grapa_eprocess([e - b for e, b in zip(edit_scores, baseline_scores, strict=True)])
    assert ep_res.rejected
    assert ep_res.e_value >= 20.0

    stab = stability_gate(margin=0.25, noise_sigma=0.02, min_snr=2.0, n_samples=n_ctrl)
    assert stab.verdict == "pass"

    ctrl_gai = OnlineEController(alpha=0.05, method="e-gai")
    ctrl_lond = OnlineEController(alpha=0.05, method="e-lond")
    e_stream = [400.0, 0.8, 300.0, 1.2, 200.0]
    steps_gai = ctrl_gai.update_many(e_stream)
    steps_lond = ctrl_lond.update_many(e_stream)
    assert any(s.rejected for s in steps_gai)
    assert any(s.rejected for s in steps_lond)
    assert len(ctrl_gai.closure_rejected_indices()) >= 1
    closure = e_closure(e_stream, alpha=0.05)
    assert len(closure.rejected_indices) >= 1

    # ------------------------------------------------------------------
    # Stage 4: Honest panels, generator-selector, calibration, compare_arms
    # ------------------------------------------------------------------
    panel_sum = summarize_panel(
        baseline_scores=baseline_scores,
        candidate_scores=edit_scores,
        item_ids=[f"item-{i}" for i in range(n_ctrl)],
        floor=0.3,
        min_power_n=30,
    )
    assert panel_sum.mean_delta > 0.2
    assert panel_sum.loo_sign_stable is True

    solv_cap = summarize_solvability_and_capture(
        oracle_scores=[0.95, 0.90, 0.85, 0.40, 0.92, 0.88],
        selected_scores=[0.90, 0.85, 0.80, 0.30, 0.88, 0.82],
        random_scores=[0.50, 0.55, 0.45, 0.25, 0.52, 0.48],
        threshold=0.75,
        scorer_eps=0.05,
    )
    assert solv_cap.n_solvable == 5
    assert solv_cap.conditional_capture_mean is not None
    assert 0.0 < solv_cap.conditional_capture_mean <= 1.0

    cal_sum = summarize_calibration(
        {
            "dev": {
                "confidences": [0.1, 0.3, 0.5, 0.7, 0.9, 0.85, 0.2, 0.6],
                "outcomes": [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0],
                "nuisances": {"length": [10.0, 12.0, 15.0, 18.0, 20.0, 19.0, 11.0, 16.0]},
            },
            "cal": {
                "confidences": [0.15, 0.25, 0.55, 0.75, 0.92, 0.80, 0.18, 0.65],
                "outcomes": [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0],
                "nuisances": {"length": [11.0, 13.0, 14.0, 17.0, 21.0, 18.0, 10.0, 15.0]},
            },
        },
        n_bins=4,
    )
    assert set(cal_sum.panels) == {"dev", "cal"}
    assert cal_sum.panels["cal"].auroc > 0.8

    metric_reg = ProtectedMetricRegistry()
    # Established metric names cannot be silently overwritten with custom code
    with pytest.raises(ComparisonError):
        metric_reg.register("accuracy", lambda y, t: 1.0, protected=True)
    acc_digest = metric_reg.digest_for("accuracy")
    case_digs = tuple(_hex64(f"case-{i}") for i in range(6))
    src_dig = _hex64("parsed-source")
    inp_dig = _hex64("input-set")
    freeze = BenchmarkFreeze(
        name="bench-v1",
        case_digests=case_digs,
        input_digests=(inp_dig,),
        allowed_budgets={"info": 100, "compute": 10},
        freeze_date="2026-11-30",
        n_eff=6.0,
        reuse_label="fresh-to-author",
    )
    arm_base = ArmRecord(
        arm_id="base",
        case_digests=case_digs,
        input_digest=inp_dig,
        source_digest=src_dig,
        info_budget=100,
        compute_budget=10,
        metric_name="accuracy",
        metric_impl_digest=acc_digest,
        provenance="measured",
        cache_key=None,
        scores=(0.50, 0.55, 0.52, 0.48, 0.51, 0.54),
        factors={"weights": "base", "reranker": "none"},
        pipeline_roles=PipelineRoles(generator="model-a", judge="external-oracle"),
        seed_record=SeedRecord("torch", {"eval": 0}, _hex64("env")),
    )
    arm_single = ArmRecord(
        arm_id="edited-weights",
        case_digests=case_digs,
        input_digest=inp_dig,
        source_digest=src_dig,
        info_budget=100,
        compute_budget=10,
        metric_name="accuracy",
        metric_impl_digest=acc_digest,
        provenance="measured",
        cache_key=None,
        scores=(0.75, 0.78, 0.76, 0.74, 0.77, 0.79),
        factors={"weights": "edited", "reranker": "none"},
        pipeline_roles=PipelineRoles(generator="model-a", judge="external-oracle"),
        seed_record=SeedRecord("torch", {"eval": 0}, _hex64("env")),
    )
    cmp_ok = compare_arms(
        [arm_base, arm_single],
        factors=["weights", "reranker"],
        credit_factor="weights",
        registry=metric_reg,
        freeze=freeze,
    )
    assert cmp_ok.credit_factor == "weights"
    assert cmp_ok.single_factor_attributable is True

    # Multi-factor change refuses single-factor attribution and suggests ablations
    arm_multi = ArmRecord(
        arm_id="edited-plus-reranker",
        case_digests=case_digs,
        input_digest=inp_dig,
        source_digest=src_dig,
        info_budget=100,
        compute_budget=10,
        metric_name="accuracy",
        metric_impl_digest=acc_digest,
        provenance="measured",
        cache_key=None,
        scores=(0.82, 0.84, 0.81, 0.80, 0.83, 0.85),
        factors={"weights": "edited", "reranker": "learned"},
        pipeline_roles=PipelineRoles(generator="model-a", judge="external-oracle"),
        seed_record=SeedRecord("torch", {"eval": 0}, _hex64("env")),
    )
    with pytest.raises(ComparisonError) as multi_exc:
        compare_arms(
            [arm_base, arm_multi],
            factors=["weights", "reranker"],
            credit_factor="weights",
            registry=metric_reg,
        )
    assert "ablation" in str(multi_exc.value).lower() or "varying" in str(multi_exc.value).lower()

    # Self-judging pipeline (generator == judge) must be refused
    arm_self_judge = ArmRecord(
        arm_id="self-judge",
        case_digests=case_digs,
        input_digest=inp_dig,
        source_digest=src_dig,
        info_budget=100,
        compute_budget=10,
        metric_name="accuracy",
        metric_impl_digest=acc_digest,
        provenance="measured",
        cache_key=None,
        scores=(0.80, 0.80, 0.80, 0.80, 0.80, 0.80),
        factors={"weights": "edited"},
        pipeline_roles=PipelineRoles(generator="model-a", judge="model-a"),
    )
    with pytest.raises(ComparisonError):
        compare_arms([arm_base, arm_self_judge], registry=metric_reg)

    # ------------------------------------------------------------------
    # Stage 5: Decision-only HoldoutGuard backed by Store + fsck(full=True)
    # ------------------------------------------------------------------
    config_v1 = _hex64("config-v1")
    config_v2 = _hex64("config-v2")
    holdout_digests = [it.digest for it in split.holdout]
    holdout_ref = DatasetRef(
        name="sealed-holdout-v1",
        role="holdout",
        items_digest=items_digest(holdout_digests),
        n=len(holdout_digests),
    )

    store_dir = tmp_path / "repo"
    store_dir.mkdir()
    with Store.init(store_dir) as store:
        guard = HoldoutGuard(
            holdout_ref=holdout_ref,
            item_ids=holdout_digests,
            threshold=0.70,
            ledger_target=store,
            max_queries=1,
        )
        decision = guard.evaluate(0.84, config_digest=config_v1)
        assert decision.passed is True
        assert decision.verdict == "pass"
        # Decision-only object never leaks raw score on its public fields
        assert not hasattr(decision, "score")
        # Second holdout query exceeds max_queries=1
        with pytest.raises(HoldoutError):
            guard.evaluate(0.85, config_digest=config_v1)
        assert store.fsck(full=True).ok

    # ------------------------------------------------------------------
    # Stage 6: Artifact-bound claims, TwoLayerClaim, e-BH, Registry, ReportGuard
    # ------------------------------------------------------------------
    reach_rep = trace_reach(model, lambda: model(probe_inputs[0]), max_ablations=16)
    assert "proj.weight" in reach_rep.reached
    assert "unused_weight" in reach_rep.never_read

    artifact_payload: dict[str, Any] = {
        "metrics": {"panel_delta": round(panel_sum.mean_delta, 4), "e_value": 42.5},
        "config_digest": config_v1,
    }
    art_digest = canonical_digest(artifact_payload)

    # Citing an unreached weight must be refused
    with pytest.raises(ClaimError):
        bind_artifact_claim(
            "claim-unreached",
            "unused weight drives accuracy",
            artifact_payload,
            "metrics.panel_delta",
            config_digest=config_v1,
            controls_present=("matched_random",),
            cited_weights=("unused_weight",),
            reach_report=reach_rep,
        )

    # Mismatched shipped config digest must be refused
    with pytest.raises(ClaimError):
        bind_artifact_claim(
            "claim-drift-cfg",
            "panel delta improves",
            artifact_payload,
            "metrics.panel_delta",
            config_digest=config_v1,
            shipped_config_digest=config_v2,
            controls_present=("matched_random",),
            cited_weights=("proj.weight",),
            reach_report=reach_rep,
        )

    bound = bind_artifact_claim(
        "claim-panel-delta",
        "authored projection improves panel score over matched random control",
        artifact_payload,
        "metrics.panel_delta",
        config_digest=config_v1,
        shipped_config_digest=config_v1,
        required_controls=("matched_random",),
        controls_present=("matched_random",),
        cited_weights=("proj.weight",),
        reach_report=reach_rep,
    )
    assert verify_artifact_claim(
        bound,
        artifact_payload,
        shipped_config_digest=config_v1,
        reach_report=reach_rep,
    )

    # TwoLayerClaim: exact dyadic weight gap + 2*delta margin + sub-ULP stagnation check
    real_layer = certify_real_layer(
        statement="Exact 2x scaling preserves argmax under bounded perturbations",
        theorem_ref="Formal.WeightPerturb.argmax_margin_2delta",
        theorem_artifact={
            "passed": True,
            "theorem_ref": "Formal.WeightPerturb.argmax_margin_2delta",
            "checker": "lean4-kernel",
            "axioms": ["propext", "Classical.choice"],
        },
    )
    ideal_w = torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float64)
    realized_w = ideal_w.to(torch.float16)
    wgap = verify_weight_gap(ideal_w, realized_w)
    assert wgap.max_abs == 0.0

    margin_cert = certify_topk_margin(torch.tensor([3.0, 1.0, 0.2]), delta_inf=0.4, k=1)
    assert margin_cert.stable is True
    assert margin_cert.required_margin == pytest.approx(0.8)

    sub_ulp = check_sub_ulp_stagnation(
        torch.tensor([1.0, 1.0], dtype=torch.float16),
        torch.tensor([1e-5, 0.25], dtype=torch.float32),
    )
    assert sub_ulp.stagnated_count == 1

    two_layer = TwoLayerClaim(
        claim_id="tl-proj-margin",
        real_layer=real_layer,
        float_layer=FloatLayer(
            bounded_quantity="top-1 argmax agreement",
            norm="linf",
            input_domain="[-2, 2]^4",
            method="exact_dyadic_weight_gap+2delta_margin",
            dtype="float16",
            hardware_env=HardwareEnv.capture(),
            weight_gap=wgap,
            margin_cert=margin_cert,
            error_bound=0.0,
        ),
    )
    assert TwoLayerClaim.from_json(two_layer.to_json()).claim_id == "tl-proj-margin"

    # Family e-BH certification
    fam_cert = certify_claim_family(
        [
            FamilyCertItem("c1", "delta beats matched random", e_value=45.0),
            FamilyCertItem("c2", "delta beats inference-only", e_value=32.0),
            FamilyCertItem("c3", "null control check", e_value=0.9),
        ],
        alpha=0.05,
    )
    assert set(fam_cert.certified_ids) == {"c1", "c2"}
    assert "c3" not in fam_cert.certified_ids

    # CapabilityRegistry: promotion, AssumptionSpec revalidation, decay, JSON round-trip reverify
    ctrl_dig = _hex64("matched-random-receipt")
    assumption_dig = _hex64("assumption-data-tier")
    registry = CapabilityRegistry(min_e_value=20.0)
    registry.register(
        "proj-scaling",
        config_digest=config_v1,
        initial_state=CapabilityState.implemented_unvalidated,
        assumptions=(
            AssumptionSpec(
                name="tier_isolation",
                kind="data_split",
                digest=assumption_dig,
                description="cluster-isolated practice/gate/cal/holdout split",
                evidence_digests=(art_digest,),
            ),
        ),
    )
    registry.promote(
        PromotionRecord(
            capability="proj-scaling",
            target_state=CapabilityState.dev_validated,
            config_digest=config_v1,
            artifact_digests=(art_digest,),
            control_receipt_digests=(ctrl_dig,),
        )
    )
    registry.promote(
        PromotionRecord(
            capability="proj-scaling",
            target_state=CapabilityState.independently_validated,
            config_digest=config_v1,
            artifact_digests=(art_digest,),
            control_receipt_digests=(ctrl_dig,),
            benchmark_freeze_digest=freeze.digest,
            benchmark_name=freeze.name,
        )
    )
    registry.promote(
        PromotionRecord(
            capability="proj-scaling",
            target_state=CapabilityState.competitive,
            config_digest=config_v1,
            artifact_digests=(art_digest,),
            control_receipt_digests=(ctrl_dig,),
            benchmark_freeze_digest=freeze.digest,
            benchmark_name=freeze.name,
            e_value=42.5,
        )
    )
    assert registry.get("proj-scaling").state is CapabilityState.competitive

    reval_plan = registry.plan_revalidation([assumption_dig])
    assert "proj-scaling" in reval_plan.capabilities_to_revalidate

    # JSON round-trip + reverify with full valid digests succeeds; missing digest raises ClaimError.
    roundtripped = CapabilityRegistry.from_json(registry.to_json())
    assert roundtripped.reverify(valid_digests={art_digest, ctrl_dig, freeze.digest}) is True
    assert roundtripped.get("proj-scaling").state is CapabilityState.competitive
    roundtripped_missing = CapabilityRegistry.from_json(registry.to_json())
    with pytest.raises(ClaimError):
        roundtripped_missing.reverify(valid_digests={art_digest})

    decayed_entry = registry.decay_on_change("proj-scaling", new_config_digest=config_v2)
    assert decayed_entry.state is CapabilityState.implemented_unvalidated
    assert decayed_entry.decayed_from is CapabilityState.competitive

    # ReportGuard: verified rendering, unlinked-number & overstatement refusal, WSP-12 audit
    ledger_rec = LedgerRecord.from_verified_claim(
        "panel_eval",
        sealed_claim,
        values={"delta": round(panel_sum.mean_delta, 4), "e_value": 42.5},
        exposure_label="fresh-to-author",
        artifact_digest=art_digest,
        capability="proj-scaling",
        registry=roundtripped,
        cited_weights=("proj.weight",),
    )
    art_ledger_rec = LedgerRecord.from_artifact_claim(
        "artifact_eval",
        bound,
        exposure_label="fresh-to-author",
        capability="proj-scaling",
        registry=roundtripped,
    )
    wsp12_meta = {k: f"recorded:{k}" for k in WSP12_REQUIRED_ITEMS}
    assert wsp12_checklist(wsp12_meta).passed

    report_guard = ReportGuard(
        [ledger_rec, art_ledger_rec],
        registry=roundtripped,
        reach_report=reach_rep,
    )
    rendered = report_guard.render(
        "Authored projection achieved delta {{record:panel_eval.delta}} "
        "(e-value {{record:panel_eval.e_value}}) on fresh-to-author items "
        "at competitive capability.",
        declared_claims=("panel_eval",),
        require_wsp12=True,
        wsp12_metadata=wsp12_meta,
    )
    assert str(round(panel_sum.mean_delta, 4)) in rendered.text
    assert rendered.wsp12 is not None
    assert rendered.wsp12.passed

    # Unlinked hand-typed number must be refused
    with pytest.raises(ClaimError):
        report_guard.render(
            "Authored projection achieved delta 0.2500 on fresh-to-author items.",
            declared_claims=("panel_eval",),
        )

    # Overstatement ("superior" when capability is only "competitive") must be refused
    with pytest.raises(ClaimError):
        report_guard.render(
            "Authored projection achieved delta {{record:panel_eval.delta}} and is superior.",
            declared_claims=("panel_eval",),
        )


def test_off_posix_lazy_import_arah_eval_claim() -> None:
    """Stage 7: fresh subprocess with fcntl=None imports arah, arah.eval, arah.claim lazily."""
    code = (
        "import sys\n"
        "sys.modules['fcntl'] = None\n"
        "import arah\n"
        "assert 'arah.eval' not in sys.modules\n"
        "assert 'arah.claim' not in sys.modules\n"
        "assert 'arah.store' not in sys.modules\n"
        "import arah.eval\n"
        "import arah.claim\n"
        "eval_subs = [m for m in sys.modules if m.startswith('arah.eval.')]\n"
        "claim_subs = [m for m in sys.modules if m.startswith('arah.claim.')]\n"
        "store_mods = [\n"
        "    m for m in sys.modules if m == 'arah.store' or m.startswith('arah.store.')\n"
        "]\n"
        "assert not eval_subs, f'eager eval submodules: {eval_subs}'\n"
        "assert not claim_subs, f'eager claim submodules: {claim_subs}'\n"
        "assert not store_mods, f'eager store modules: {store_mods}'\n"
        "for name in arah.eval.__all__:\n"
        "    assert getattr(arah.eval, name) is not None, name\n"
        "for name in arah.claim.__all__:\n"
        "    assert getattr(arah.claim, name) is not None, name\n"
        "store_after = [\n"
        "    m for m in sys.modules if m == 'arah.store' or m.startswith('arah.store.')\n"
        "]\n"
        "assert not store_after, f'store loaded after eval/claim access: {store_after}'\n"
        "print('ok')\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert res.stdout.strip() == "ok"
