"""End to end: author, audit, save, load, verify, drift, public surface."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

import arah
from arah import (
    Basis,
    audit,
    author,
    drift,
    load,
    records,
    save,
    verify,
    weight,
)
from arah.errors import ArahError
from arah.recipe import Overlay, Recipe, eye, full, imported, literal, zeros
from arah.region import Region


class Xor(arah.Module):
    """Two inputs, a hidden pair (a + b, relu(a + b - 1)), and one output."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(2, 2)
        self.out = nn.Linear(2, 1)
        author(
            self,
            {
                "hidden.weight": weight(
                    full(1.0, (2, 2)),
                    why="both hidden units read a + b",
                    author="alice",
                    basis=Basis.derived,
                    derivation="XOR(a, b) = (a + b) - 2 * relu(a + b - 1) on {0, 1}",
                ),
                "hidden.bias": weight(
                    literal([0.0, -1.0]),
                    why="unit 1 is the sum, unit 2 fires only when both inputs are 1",
                    author="alice",
                    basis=Basis.derived,
                    derivation="relu(a + b - 1) is 1 only for a = b = 1",
                ),
                "out.weight": weight(
                    literal([[1.0, -2.0]]),
                    why="sum minus twice the both-on detector",
                    author="alice",
                    basis=Basis.derived,
                    derivation="XOR(a, b) = (a + b) - 2 * relu(a + b - 1) on {0, 1}",
                ),
                "out.bias": weight(
                    zeros(),
                    why="no offset",
                    author="alice",
                    shape=(1,),
                    basis=Basis.author_choice,
                ),
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.hidden(x)))


INPUTS = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR = torch.tensor([[0.0], [1.0], [1.0], [0.0]])


def test_small_authored_mlp_end_to_end(tmp_path: Path) -> None:
    model = Xor()
    assert torch.equal(model(INPUTS), XOR)
    assert audit(model).ok
    assert drift(model) == []

    man = save(model, tmp_path / "xor")
    fresh = Xor()
    fresh.hidden.weight.data.zero_()  # prove load, not construction, supplies the values
    load(fresh, tmp_path / "xor")
    assert torch.equal(fresh(INPUTS), XOR)
    assert verify(fresh).ok
    assert set(records(fresh)) == set(man.records)

    # one SGD step moves the weights off their recipes
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = ((model(INPUTS) - torch.tensor([[1.0], [1.0], [1.0], [1.0]])) ** 2).sum()
    loss.backward()
    opt.step()
    assert sorted(drift(model)) == ["hidden.bias", "hidden.weight", "out.bias", "out.weight"]
    assert not verify(model).ok
    with pytest.raises(ArahError):
        save(model, tmp_path / "drifted")
    assert not (tmp_path / "drifted").exists()

    # reloading from the checkpoint restores a clean model
    load(model, tmp_path / "xor")
    assert drift(model) == []
    assert verify(model).ok
    assert torch.equal(model(INPUTS), XOR)


class Table(arah.Module):
    def __init__(self, t: torch.Tensor) -> None:
        super().__init__()
        r = Recipe.of(
            imported(t, "pretrained table"),
            why="start from the pretrained table",
            author="alice",
            dtype=torch.float32,
        )
        r = r.with_overlay(
            Overlay(
                Region.parse((slice(0, 2), slice(0, 2)), (3, 3)),
                full(0.0, (2, 2)),
                "silence the first block",
                "bob",
            )
        )
        self.w = weight(r, why=r.why, author=r.author)


def test_imported_tensor_with_overlay_blame_roundtrip(tmp_path: Path) -> None:
    t = torch.arange(9, dtype=torch.float32).reshape(3, 3) + 1
    model = Table(t)
    rec = records(model)["w"]
    assert rec.origin == "imported"
    assert rec.recipe.blame((1, 1))[1].why == "silence the first block"
    assert rec.recipe.blame((2, 2)) is None  # untouched: it is the imported base
    assert model.w[0, 0] == 0.0
    assert model.w[2, 2] == 9.0
    assert audit(model).ok

    save(model, tmp_path / "t")
    fresh = Table(torch.zeros(3, 3))
    load(fresh, tmp_path / "t")
    assert torch.equal(fresh.w, model.w)
    assert verify(fresh).ok
    assert drift(fresh) == []
    assert records(fresh)["w"].recipe.blame((1, 1))[1].author == "bob"


def test_public_api_surface() -> None:
    expected = sorted(
        [
            "FORMAT_SPECS",
            "AlarmPolicy",
            "AnchorActiveSelectionResult",
            "AnchorCeilingReport",
            "AnytimeLockstepReport",
            "ArahMCPServer",
            "ArchError",
            "ArchKernelReadinessReport",
            "ArchSpec",
            "ArgmaxMarginReport",
            "AuditReport",
            "AuthoringRun",
            "AxisSpec",
            "Basis",
            "BenchError",
            "BidirectionalEncoderModule",
            "BidirectionalMetamorphosisResult",
            "BufferDecl",
            "CRNVarianceAudit",
            "CachedPredictionEntry",
            "CandidateStreamSpec",
            "CapabilityRegistry",
            "CertifiedShortcutRouter",
            "ChainedKeyReport",
            "Claim",
            "CommitLimits",
            "ConcurrencyViolation",
            "ConditionalLogitResult",
            "ConfounderCenteringResult",
            "ContrastiveAlignmentReport",
            "CutGlueCertificate",
            "DarkMemoryUnlockReport",
            "DatasetRef",
            "DriftEntry",
            "EvalBudget",
            "Exactness",
            "ExperimentPlanReport",
            "ExperimentPreRegistration",
            "ExposureLedger",
            "FloatFormatSpec",
            "FootprintViolation",
            "GrabDropMorphism",
            "Harness",
            "HoldoutGuard",
            "IndexArithmeticCertificate",
            "IndexRange",
            "IndexViolation",
            "JamesSteinResult",
            "KernelGeometrySpec",
            "KernelNumericsCertificate",
            "LQRCircuit",
            "LadderGate",
            "LeanTheoremAdapter",
            "LedoitWolfResult",
            "LosslessSpeculativeDecoder",
            "LowRankUpdateOp",
            "LyapunovStabilityContract",
            "Manifest",
            "MarkovMixingReport",
            "MinimaxFloorReport",
            "ModalityComponent",
            "ModalityExcisionResult",
            "ModalityInventory",
            "Module",
            "NSPCertificate",
            "NoisyBisectBudgetReport",
            "NumericsViolation",
            "Overlay",
            "POCSConvergenceReport",
            "ParetoArchive",
            "PebbleScheduleReport",
            "PipelineDRFDLFCertificate",
            "PlatonicBridge",
            "PlatonicViewSearchResult",
            "PlatosKeyMap",
            "PreRegisteredScorecard",
            "PredictionCache",
            "PriorAnchoredMAPResult",
            "ProcedureLibrary",
            "Recipe",
            "Region",
            "RenyiDPAuditResult",
            "ReportGuard",
            "RunLimits",
            "SampleFloorReport",
            "ScaleUpcastAudit",
            "SourceError",
            "Status",
            "Store",
            "StreamOrthogonalityAudit",
            "SubspaceImprintReport",
            "TRMPBlock",
            "TapeSlot",
            "TapedArchGraph",
            "TargetError",
            "ThreeAxisMallowsReport",
            "TileAction",
            "TileFootprintCertificate",
            "TileMemorySpec",
            "TraceEvent",
            "TraceSession",
            "Transaction",
            "UCB1EditPrior",
            "VerifyReport",
            "ViewSearchScore",
            "WeightDecl",
            "WeightRecord",
            "XferError",
            "ZeroSumNashResult",
            "__version__",
            "aliases",
            "analyze_failures",
            "approximate",
            "arch",
            "arch_spec_to_taped_graph",
            "audit",
            "audit_anchor_alignment_ceiling",
            "audit_arch_kernel_readiness",
            "audit_compressed_sensing_nsp",
            "audit_contrastive_alignment_uniformity",
            "audit_crn_variance_reduction",
            "audit_loop_self_correction",
            "audit_subspace_imprint_interference",
            "audit_task_vector_merge",
            "author",
            "bench",
            "bisect_regression",
            "buffer",
            "build_composite_runtime",
            "build_concept_manifold",
            "cap",
            "carve_sublayers",
            "cast",
            "certify_index_arithmetic",
            "certify_kernel_numerics",
            "certify_standalone_subprocess",
            "certify_tile_memory_footprint",
            "certify_training_free",
            "chain_platos_keys",
            "check_artifact_claim",
            "check_contract",
            "checkout",
            "chernoff_stein_sample_floor",
            "claim",
            "compare_arms",
            "compare_donors",
            "compare_payoff_matrix",
            "compile_and_verify_protocol",
            "compile_lqr_circuit",
            "compose_patches",
            "compress",
            "compute_multiplier_report",
            "construct_whitened_patch_filters",
            "cut_and_glue_taped_graph",
            "decompile_mod_add_circuit",
            "dequantize_mxfp_block",
            "diagnose_architecture_bottlenecks",
            "diagnose_capacity",
            "diagnose_readout_vs_reasoning",
            "diagnose_stochastic_sampling",
            "diagnose_three_axis_bottleneck",
            "digest",
            "donor",
            "drift",
            "drift_report",
            "edit",
            "empirical",
            "errors",
            "eval",
            "exact",
            "exact_rational_ridge_fit",
            "excise_modality",
            "export_cyclonedx_ml_bom",
            "export_in_toto_statement",
            "export_plain_safetensors",
            "fano_lecam_minimax_floor",
            "fb",
            "fit_bezier_simplex",
            "fit_bradley_terry",
            "fit_causal_interface",
            "fit_platonic_bridge",
            "fit_platos_key",
            "fit_procrustes_map",
            "fit_shared_canonical_probe",
            "fit_temperature_oof",
            "fold_self_gated_amplification",
            "gptq_compensate_block",
            "ground_donors",
            "identify_modality_components",
            "imprint_trajectory_into_layers",
            "item_digest",
            "items_digest",
            "james_stein_shrink",
            "ledoit_wolf_covariance",
            "load",
            "locate_causal_regions",
            "lyapunov_stability_analysis",
            "markov_mixing_diagnostic",
            "matched_pair_conditional_logit_fit",
            "metamorphose_causal_to_bidirectional",
            "minimum_live_buffer_schedule",
            "moe_routing_capacity_audit",
            "multinomial_irls_fit",
            "noisy_bisect_budget",
            "null_space_confounder_center",
            "null_space_fit",
            "optimal_correlated_fusion",
            "pebble_memory_schedule",
            "plan_next_experiment",
            "plan_step_aware_precision",
            "platonic_view_search",
            "pocs_convergence_certificate",
            "preflight_budget",
            "preflight_cheating_screen",
            "preview_edit",
            "prior_anchored_map_fit",
            "probe_noise_scaling",
            "profile_model_on_target",
            "project_to_concept_manifold",
            "propose_architecture_mutations",
            "quantization_argmax_margin_certificate",
            "read_composite",
            "read_trace",
            "realtime_anytime_schedule",
            "recipe",
            "records",
            "renyi_dp_composition_audit",
            "resolve_float_format",
            "revert",
            "reweight_subset_mass",
            "ridge_fit",
            "rlda_fit",
            "rotate_residual_block",
            "run",
            "run_architecture_shootout",
            "run_authoring_loop",
            "run_benchmark_suite",
            "run_cegis",
            "save",
            "select_anchor_labeling_samples",
            "self_normalized_eprocess",
            "solve_residual_block",
            "solve_zero_sum_nash_equilibrium",
            "spectral_initialize_student",
            "speculative",
            "speculative_decoding_plan",
            "src_comp",
            "ssm_stability_diagnostic",
            "stream_layers",
            "stream_moe_block",
            "stream_ridge_fit",
            "stress_test_regimes",
            "switch",
            "tgt",
            "three_axis_mallows_audit",
            "trace",
            "trace_calls",
            "trace_reach",
            "track",
            "ulp_stability_spectrum",
            "unlock_dark_memories",
            "untrack",
            "verify",
            "verify_contract_claim",
            "verify_pipeline_drf_dlf",
            "water_filling_bit_allocation",
            "weight",
            "with_budget",
            "write_composite",
            "xfer",
        ]
    )
    assert arah.__version__ == "1.2.0"
    assert sorted(arah.__all__) == expected
    assert arah.__dir__() == list(arah.__all__)
    assert dir(arah) == sorted(arah.__all__)
    for name in arah.__all__:
        assert hasattr(arah, name), name
    assert callable(arah.edit)
    with pytest.raises(AttributeError):
        _ = arah.does_not_exist  # type: ignore[attr-defined]
    assert eye(2).__class__.__module__.startswith("arah.recipe")

    # Verify every subpackage exposes all new v1.1 public exports cleanly
    subpkg_v11: dict[str, tuple[str, ...]] = {
        "donor": (
            "BezierSimplexManifold",
            "CorrelatedFusionResult",
            "GatedSpecialistResult",
            "ManifoldEnsembleResult",
            "MoERoutingCapacityReport",
            "TaskVectorMergeAudit",
            "audit_task_vector_merge",
            "evaluate_manifold_ensemble",
            "fit_bezier_simplex",
            "moe_routing_capacity_audit",
            "optimal_correlated_fusion",
            "reweight_subset_mass",
            "sample_manifold_weights",
        ),
        "compress": (
            "COMPOSITE_COMPONENTS_DIR",
            "COMPOSITE_FORMAT",
            "COMPOSITE_MANIFEST_FILE",
            "ArtifactWeightsHandle",
            "CompositeCompiledArtifact",
            "CompositeComponentMeta",
            "DiagonalHessianQuantBound",
            "GPTQBlockResult",
            "OutlierInflationResult",
            "WaterFillingResult",
            "build_composite_runtime",
            "codebook_pigeonhole_floor",
            "diagonal_hessian_quant_ceiling",
            "export_plain_safetensors",
            "gptq_compensate_block",
            "outlier_mse_inflation_wall",
            "read_composite",
            "water_filling_bit_allocation",
            "write_composite",
        ),
        "fb": (
            "CheatingScreenReport",
            "FailureAnalysisReport",
            "FailureDetector",
            "FailureMode",
            "FailureSlice",
            "MultinomialIRLSResult",
            "PatchFilterBank",
            "RLDAFitResult",
            "ResidualBlockSolution",
            "SolvedResidualBlock",
            "analyze_failures",
            "construct_whitened_patch_filters",
            "multinomial_irls_fit",
            "preflight_cheating_screen",
            "rlda_fit",
            "rlda_from_sufficient_stats",
            "solve_residual_block",
            "stream_ridge_fit",
        ),
        "edit": ("LowRankUpdateOp", "Rank1CrossInterference"),
        "eval": (
            "BradleyTerryResult",
            "CVPublicBlendResult",
            "DatasetRef",
            "DecisionLinkageReport",
            "DecisionLinkageStatus",
            "ExposureLedger",
            "LadderDiagnostics",
            "LadderGate",
            "LadderStepResult",
            "LyapunovStabilityContract",
            "LyapunovStabilityReport",
            "PayoffMatrixComparison",
            "RegimeStressReport",
            "TemperatureCalibrationResult",
            "blend_cv_and_public",
            "check_decision_linkage",
            "compare_payoff_matrix",
            "fit_bradley_terry",
            "fit_temperature_oof",
            "item_digest",
            "items_digest",
            "lyapunov_stability_analysis",
            "oof_leakage_bias_floor",
            "self_normalized_eprocess",
            "stress_test_regimes",
        ),
        "claim": ("Claim", "Exactness", "Status", "check_artifact_claim"),
        "bench": ("HoldoutVerdict",),
        "tgt": (
            "PreflightBudgetReport",
            "SpeculativeDecodingPlan",
            "preflight_budget",
            "speculative_decoding_plan",
        ),
        "cap": (
            "ComputeMultiplierReport",
            "PowerLawLossFit",
            "SamplingVerdict",
            "StochasticSamplingDiagnosis",
            "compute_multiplier_report",
            "diagnose_stochastic_sampling",
        ),
        "run": ("ParetoCommitMode", "UCB1EditPrior", "UCB1RegretReport", "run_authoring_loop"),
        "arch": (
            "ArchitectureBottleneckReport",
            "ArchitectureProposal",
            "BottleneckFinding",
            "BottleneckFindingKind",
            "CarvingResult",
            "LoopSelfCorrectionReport",
            "LosslessSpeculativeDecoder",
            "ProposalMutationKind",
            "SSMDiscretization",
            "SSMStabilityReport",
            "SpeculativeDecodeResult",
            "SublayerImportance",
            "TRMPBlock",
            "TRMPTrace",
            "audit_loop_self_correction",
            "carve_sublayers",
            "diagnose_architecture_bottlenecks",
            "propose_architecture_mutations",
            "ssm_stability_diagnostic",
        ),
        "xfer": (
            "ConceptManifold",
            "ManifoldProjectionResult",
            "SharedCanonicalProbe",
            "SharedProbeTransferResult",
            "SpectralInitResult",
            "build_concept_manifold",
            "fit_shared_canonical_probe",
            "manifolds",
            "project_to_concept_manifold",
            "spectral_initialize_student",
        ),
        "src_comp": ("LQRCircuit", "LQRCompileResult", "compile_lqr_circuit"),
    }
    for pkg_name, syms in subpkg_v11.items():
        pkg = getattr(arah, pkg_name)
        for sym in syms:
            assert sym in pkg.__all__, (pkg_name, sym)
            assert getattr(pkg, sym) is not None, (pkg_name, sym)


def test_import_arah_does_not_import_store_or_fcntl() -> None:
    # 1. Fresh process: importing arah must never eagerly import store, edit, history,
    #    eval, claim, fb, cap, run, bench, tgt, arch, xfer, src_comp, POSIX donor/compress
    #    modules, meter, reach, or training_free.
    code_lazy = (
        "import sys, arah\n"
        "bad = [m for m in sys.modules if m == 'arah.store' or m.startswith('arah.store.') "
        "or m == 'arah.edit' or m.startswith('arah.edit.') "
        "or m == 'arah.history' or m.startswith('arah.history.') "
        "or m == 'arah.eval' or m.startswith('arah.eval.') "
        "or m == 'arah.claim' or m.startswith('arah.claim.') "
        "or m == 'arah.fb' or m.startswith('arah.fb.') "
        "or m == 'arah.cap' or m.startswith('arah.cap.') "
        "or m == 'arah.run' or m.startswith('arah.run.') "
        "or m == 'arah.bench' or m.startswith('arah.bench.') "
        "or m == 'arah.tgt' or m.startswith('arah.tgt.') "
        "or m == 'arah.arch' or m.startswith('arah.arch.') "
        "or m == 'arah.xfer' or m.startswith('arah.xfer.') "
        "or m == 'arah.src_comp' or m.startswith('arah.src_comp.') "
        "or m in ('arah.donor.handle', 'arah.donor.convert', 'arah.donor.inspect', "
        "'arah.donor.stream', 'arah.donor.dissect', 'arah.donor.select', "
        "'arah.donor.transplant', 'arah.donor.growth', 'arah.donor.merge', "
        "'arah.compress.artifact', 'arah.compress.certificate', 'arah.compress.plan', "
        "'arah.compress.runtime', 'arah.compress.pareto', "
        "'arah.meter', 'arah.reach', 'arah.trace', 'arah.training_free')]\n"
        "assert not bad, bad\n"
        "for name in ('Store', 'edit', 'donor', 'compress', 'eval', 'claim', 'fb', 'cap', 'run', "
        "'bench', 'tgt', 'arch', 'xfer', 'src_comp', 'BenchError', 'TargetError', 'ArchError', "
        "'XferError', 'SourceError', 'ArchSpec', 'run_architecture_shootout', "
        "'CertifiedShortcutRouter', 'ParetoArchive', 'fit_procrustes_map', "
        "'fit_causal_interface', 'imprint_trajectory_into_layers', 'rotate_residual_block', "
        "'diagnose_readout_vs_reasoning', 'fold_self_gated_amplification', 'probe_noise_scaling', "
        "'diagnose_three_axis_bottleneck', 'run_cegis', 'decompile_mod_add_circuit', "
        "'ProcedureLibrary', 'run_authoring_loop', 'ArahMCPServer', 'LeanTheoremAdapter', "
        "'compile_and_verify_protocol', 'export_cyclonedx_ml_bom', 'export_in_toto_statement', "
        "'stream_layers', 'stream_moe_block', "
        "'ground_donors', 'compare_donors', 'certify_standalone_subprocess', "
        "'profile_model_on_target', 'minimum_live_buffer_schedule', 'plan_step_aware_precision', "
        "'compose_patches', 'PreRegisteredScorecard', 'run_benchmark_suite', "
        "'check_contract', 'verify_contract_claim', 'HoldoutGuard', 'compare_arms', "
        "'CapabilityRegistry', 'ReportGuard', 'with_budget', 'trace_reach', "
        "'certify_training_free', 'ridge_fit', 'null_space_fit', 'exact_rational_ridge_fit', "
        "'locate_causal_regions', 'preview_edit', 'ulp_stability_spectrum', 'diagnose_capacity', "
        "'AuthoringRun', 'RunLimits', 'bisect_regression'):\n"
        "    assert name in dir(arah), name\n"
        "print('ok')\n"
    )
    res1 = subprocess.run(
        [sys.executable, "-c", code_lazy], capture_output=True, text=True, check=False
    )
    assert res1.returncode == 0, res1.stderr
    assert res1.stdout.strip() == "ok"

    # 2. Simulated off-POSIX (no fcntl): import arah and core/fb/cap/run/arch/xfer/src_comp/claim
    #    authoring still succeed, and only accessing the POSIX store raises
    #    UnsupportedPlatformError.
    code_no_fcntl = (
        "import sys\n"
        "sys.modules['fcntl'] = None\n"
        "import arah\n"
        "assert 'arah.store' not in sys.modules\n"
        "assert 'arah.edit' not in sys.modules\n"
        "assert 'arah.history' not in sys.modules\n"
        "assert 'arah.fb' not in sys.modules\n"
        "assert 'arah.cap' not in sys.modules\n"
        "assert 'arah.run' not in sys.modules\n"
        "assert 'arah.arch' not in sys.modules\n"
        "assert 'arah.xfer' not in sys.modules\n"
        "assert 'arah.src_comp' not in sys.modules\n"
        "m = arah.Module()\n"
        "m.w = arah.weight(arah.recipe.eye(2), why='identity', author='a')\n"
        "assert arah.audit(m).ok\n"
        "_ = arah.fb\n"
        "_ = arah.cap\n"
        "_ = arah.run\n"
        "_ = arah.arch\n"
        "_ = arah.xfer\n"
        "_ = arah.src_comp\n"
        "_ = arah.claim\n"
        "_ = arah.ridge_fit\n"
        "_ = arah.diagnose_capacity\n"
        "_ = arah.probe_noise_scaling\n"
        "_ = arah.ArchSpec\n"
        "_ = arah.fit_procrustes_map\n"
        "_ = arah.fold_self_gated_amplification\n"
        "_ = arah.ArahMCPServer\n"
        "_ = arah.compile_and_verify_protocol\n"
        "_ = arah.AuthoringRun\n"
        "_ = arah.eval\n"
        "_ = arah.bench\n"
        "_ = arah.tgt\n"
        "_ = arah.trace\n"
        "_ = arah.trace_calls\n"
        "_ = arah.read_trace\n"
        "_ = arah.TraceEvent\n"
        "_ = arah.TraceSession\n"
        "_ = arah.DatasetRef\n"
        "_ = arah.ExposureLedger\n"
        "_ = arah.item_digest\n"
        "_ = arah.items_digest\n"
        "_ = arah.stream_ridge_fit\n"
        "_ = arah.rlda_fit\n"
        "_ = arah.multinomial_irls_fit\n"
        "_ = arah.solve_residual_block\n"
        "_ = arah.construct_whitened_patch_filters\n"
        "_ = arah.analyze_failures\n"
        "_ = arah.preflight_cheating_screen\n"
        "_ = arah.diagnose_architecture_bottlenecks\n"
        "_ = arah.propose_architecture_mutations\n"
        "_ = arah.carve_sublayers\n"
        "_ = arah.TRMPBlock\n"
        "_ = arah.LosslessSpeculativeDecoder\n"
        "_ = arah.ssm_stability_diagnostic\n"
        "_ = arah.audit_loop_self_correction\n"
        "_ = arah.build_concept_manifold\n"
        "_ = arah.project_to_concept_manifold\n"
        "_ = arah.spectral_initialize_student\n"
        "_ = arah.fit_shared_canonical_probe\n"
        "_ = arah.compile_lqr_circuit\n"
        "_ = arah.LQRCircuit\n"
        "_ = arah.LyapunovStabilityContract\n"
        "_ = arah.lyapunov_stability_analysis\n"
        "_ = arah.fit_temperature_oof\n"
        "_ = arah.stress_test_regimes\n"
        "_ = arah.fit_bradley_terry\n"
        "_ = arah.compare_payoff_matrix\n"
        "_ = arah.LadderGate\n"
        "_ = arah.self_normalized_eprocess\n"
        "_ = arah.check_artifact_claim\n"
        "_ = arah.preflight_budget\n"
        "_ = arah.speculative_decoding_plan\n"
        "_ = arah.diagnose_stochastic_sampling\n"
        "_ = arah.compute_multiplier_report\n"
        "_ = arah.UCB1EditPrior\n"
        "_ = arah.gptq_compensate_block\n"
        "_ = arah.water_filling_bit_allocation\n"
        "_ = arah.reweight_subset_mass\n"
        "_ = arah.optimal_correlated_fusion\n"
        "_ = arah.fit_bezier_simplex\n"
        "_ = arah.moe_routing_capacity_audit\n"
        "_ = arah.LowRankUpdateOp\n"
        "assert 'arah.store' not in sys.modules\n"
        "try:\n"
        "    _ = arah.Store\n"
        "except arah.errors.UnsupportedPlatformError:\n"
        "    print('ok')\n"
        "else:\n"
        "    raise AssertionError('expected UnsupportedPlatformError')\n"
    )
    res2 = subprocess.run(
        [sys.executable, "-c", code_no_fcntl], capture_output=True, text=True, check=False
    )
    assert res2.returncode == 0, res2.stderr
    assert res2.stdout.strip() == "ok"

    # 3. Callable arah.edit module semantics in fresh processes across every import order.
    cases = [
        # Accessing arah.edit directly: callable, preserves signature, and is the subpackage.
        (
            "import inspect, sys, arah\n"
            "from arah.edit.transaction import edit as edit_fn\n"
            "assert callable(arah.edit)\n"
            "assert arah.edit is sys.modules['arah.edit']\n"
            "assert inspect.signature(arah.edit) == inspect.signature(edit_fn)\n"
            "print('ok')\n"
        ),
        # Accessing arah.track first still keeps arah.edit callable.
        ("import arah\n_ = arah.track\nassert callable(arah.edit)\nprint('ok')\n"),
        # Importing arah.edit as a package exposes tracking, Transaction, and is callable.
        (
            "import arah.edit as edit_pkg\n"
            "assert hasattr(edit_pkg, 'tracking')\n"
            "assert hasattr(edit_pkg, 'Transaction')\n"
            "assert callable(edit_pkg)\n"
            "print('ok')\n"
        ),
        # Importing arah.edit.tracking with alias and via attribute chain.
        ("import arah.edit.tracking as trk\nassert callable(trk.track)\nprint('ok')\n"),
        (
            "import arah.edit.tracking\n"
            "assert callable(arah.edit.tracking.track)\n"
            "assert callable(arah.edit)\n"
            "print('ok')\n"
        ),
        # from arah.edit import Transaction, edit
        (
            "from arah.edit import Transaction, edit\n"
            "assert callable(edit)\n"
            "assert Transaction.__name__ == 'Transaction'\n"
            "print('ok')\n"
        ),
        # Importing arah.edit.* after `import arah` keeps arah.edit callable & subpackage.
        (
            "import arah\n"
            "from arah.edit.tracking import track\n"
            "from arah.edit.transaction import edit as edit_fn\n"
            "assert arah.track is track\n"
            "assert callable(arah.edit) and arah.edit.__wrapped__ is edit_fn\n"
            "print('ok')\n"
        ),
        # pytest.MonkeyPatch().setattr on arah.edit.tracking.track works cleanly.
        (
            "import pytest, arah\n"
            "sentinel = object()\n"
            "mp = pytest.MonkeyPatch()\n"
            "orig = arah.edit.tracking.track\n"
            "mp.setattr('arah.edit.tracking.track', sentinel)\n"
            "assert arah.edit.tracking.track is sentinel\n"
            "mp.undo()\n"
            "assert arah.edit.tracking.track is orig\n"
            "print('ok')\n"
        ),
        # unittest.mock.patch('arah.edit') works cleanly and restores callable module.
        (
            "import unittest.mock, arah\n"
            "with unittest.mock.patch('arah.edit') as mocked:\n"
            "    assert arah.edit is mocked\n"
            "assert callable(arah.edit)\n"
            "assert hasattr(arah.edit, 'tracking')\n"
            "print('ok')\n"
        ),
    ]
    for code in cases:
        res = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert res.returncode == 0, (code, res.stdout, res.stderr)
        assert res.stdout.strip() == "ok"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork required")
def test_fork_safety_registries_crtrig_fpenv_and_tracker(tmp_path: Path) -> None:
    """Post-fork access to recipe registries, _crtrig caches, _fpenv guard and live Trackers
    never deadlocks even when another thread held locks during fork()."""
    (tmp_path / "fork_store").mkdir()
    code = f"""
import os, sys, tempfile, threading, time, warnings
import torch
torch.set_num_threads(1)  # avoid libgomp fork hazard in parent test process
warnings.simplefilter("ignore", DeprecationWarning)

import arah
from arah import Module, weight, track
from arah.recipe import full, from_json, registered_kinds, registered_functions
from arah.recipe import _crtrig, base as recipe_base, external as recipe_ext
from arah._fpenv import check_gradual_underflow, exact_fp, _ACTIVE
from arah.store.repo import Store

# Warm _crtrig caches in parent
c0, s0 = _crtrig.cr_cos_sin_turns(1, 8)
c1, s1 = _crtrig.cr_cos_sin(0.5)
assert _crtrig._cos_sin_reduced_turn.cache_info().currsize > 0
assert _crtrig._pi.cache_info().currsize > 0

class Net(Module):
    def __init__(self):
        super().__init__()
        self.w = weight(full(1.0, [2, 2]), why="w", author="a")

store = Store.init({str(tmp_path / "fork_store")!r})
m = Net()
t = track(m, store)

# Hold Tracker._lock and Tracker._sync_lock in a background thread across fork();
# also briefly hold recipe locks so before-fork handlers synchronize cleanly.
tracker_locked = threading.Event()
release_tracker = threading.Event()
def hold_tracker():
    with t._lock, t._sync_lock:
        tracker_locked.set()
        release_tracker.wait(5.0)

th_t = threading.Thread(target=hold_tracker)
th_t.start()
assert tracker_locked.wait(5.0)

recipe_locked = threading.Event()
def brief_recipe_locks():
    with recipe_base._REGISTRY_LOCK, recipe_ext._FUNCTIONS_LOCK:
        recipe_locked.set()
        time.sleep(0.05)

th_r = threading.Thread(target=brief_recipe_locks)
th_r.start()
assert recipe_locked.wait(5.0)

try:
    with exact_fp():
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                # 1. Recipe registries usable without deadlock
                assert "full" in registered_kinds()
                _ = registered_functions()
                full_json = {{"kind": "full", "params": {{"value": 1.0, "shape": [2]}}}}
                assert from_json(full_json) is not None
                # 2. _crtrig caches replaced with fresh unlocked wrappers
                assert _crtrig._cos_sin_reduced_turn.cache_info().currsize == 0
                assert _crtrig._pi.cache_info().currsize == 0
                assert _crtrig.cr_cos_sin_turns(1, 8) == (c0, s0)
                assert _crtrig.cr_cos_sin(0.5) == (c1, s1)
                # 3. _fpenv guard was reset in child and probes cleanly
                assert _ACTIVE.get() is None
                with exact_fp():
                    check_gradual_underflow()
                # 4. Tracker locks were reset in child (no deadlock even though held at fork)
                assert t.needs_sync is True
                _ = t.hook_events
                assert t.hooked == 1
                t.sync_hooks(m)
                code = 0
            except BaseException as e:
                print("CHILD_ERR:", repr(e), file=sys.stderr)
                code = 2
            finally:
                os._exit(code)
    deadline = time.monotonic() + 15.0
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > deadline:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
            raise AssertionError("forked child deadlocked")
        time.sleep(0.01)
    assert os.waitstatus_to_exitcode(status) == 0, status
finally:
    release_tracker.set()
    th_t.join(5.0)
    th_r.join(5.0)
    store.close()

# Parent locks remain usable after fork
assert "full" in registered_kinds()
_ = registered_functions()
print("ok")
"""
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert res.stdout.strip() == "ok"

    # Simulated off-POSIX (no fcntl and no os.register_at_fork): import arah & recipe still works.
    code_no_posix = (
        "import os, sys, torch\n"
        "sys.modules['fcntl'] = None\n"
        "if hasattr(os, 'register_at_fork'):\n"
        "    delattr(os, 'register_at_fork')\n"
        "import arah\n"
        "from arah.recipe import _crtrig, full, registered_kinds, registered_functions\n"
        "from arah._fpenv import check_gradual_underflow\n"
        "assert 'full' in registered_kinds()\n"
        "assert isinstance(registered_functions(), tuple)\n"
        "assert _crtrig.cr_cos_sin_turns(0, 4) == (1.0, 0.0)\n"
        "check_gradual_underflow(pool=False)\n"
        "print('ok')\n"
    )
    res2 = subprocess.run(
        [sys.executable, "-c", code_no_posix],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res2.returncode == 0, (res2.stdout, res2.stderr)
    assert res2.stdout.strip() == "ok"


def test_sdist_uses_default_deny_allowlist_and_cli_entrypoint() -> None:
    """Packaging hygiene: sdist must use an explicit allowlist so untracked local scratch
    directories can never leak into a built source distribution."""
    import tomllib

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    sdist_cfg = data["tool"]["hatch"]["build"]["targets"]["sdist"]
    only_include = sdist_cfg.get("only-include")
    assert isinstance(only_include, list)
    assert only_include
    assert set(only_include) == {"src/arah", "tests", "README.md", "LICENSE", "pyproject.toml"}
    assert "exclude" not in sdist_cfg
    assert data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/arah"]
    assert data["project"]["scripts"]["arah"] == "arah.cli:main"
