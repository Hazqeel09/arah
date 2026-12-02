"""Tests for arah.eval.compare: freezes, protected metrics, roles, and multi-factor guards."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest

from arah._canonical import canonical_dumps
from arah.errors import ComparisonError
from arah.eval.compare import (
    ArmRecord,
    BenchmarkFreeze,
    BradleyTerryResult,
    CalibrationPostProcessor,
    ComparisonResult,
    PayoffMatrixComparison,
    PipelineRoles,
    ProtectedMetricRegistry,
    SeedRecord,
    compare_arms,
    compare_payoff_matrix,
    fit_bradley_terry,
)
from arah.meter import item_digest


def _hex(label: str) -> str:
    return item_digest(label.encode())


def _make_arm(
    arm_id: str,
    scores: tuple[float, ...] = (0.6, 0.7, 0.8),
    *,
    case_digests: tuple[str, ...] | None = None,
    input_digest: str | None = None,
    source_digest: str | None = None,
    info_budget: dict[str, int] | None = None,
    compute_budget: dict[str, int] | None = None,
    metric_name: str = "accuracy",
    metric_impl_digest: str | None = None,
    provenance: str = "measured",
    cache_key: str | None = None,
    factors: dict[str, object] | None = None,
    pipeline_roles: PipelineRoles | None = None,
    seed_record: SeedRecord | None = None,
    calibration: CalibrationPostProcessor | None = None,
) -> ArmRecord:
    cases = (
        case_digests
        if case_digests is not None
        else tuple(_hex(f"case-{i}") for i in range(len(scores)))
    )
    return ArmRecord(
        arm_id=arm_id,
        case_digests=cases,
        input_digest=input_digest or _hex("inputs"),
        source_digest=source_digest or _hex("source"),
        info_budget=info_budget if info_budget is not None else {"context_tokens": 1024},
        compute_budget=compute_budget if compute_budget is not None else {"forwards": 10},
        metric_name=metric_name,
        metric_impl_digest=metric_impl_digest or _hex(f"impl-{metric_name}"),
        provenance=provenance,  # type: ignore[arg-type]
        cache_key=cache_key,
        scores=scores,
        factors=factors or {},
        pipeline_roles=pipeline_roles,
        seed_record=seed_record,
        calibration=calibration,
    )


class TestBenchmarkFreezeAndRecords:
    def test_benchmark_freeze_content_addressed_and_immutable(self) -> None:
        budgets = {"forwards": 100, "tokens": 2048}
        fr = BenchmarkFreeze(
            name="bench-v1",
            case_digests=(_hex("c1"), _hex("c2")),
            input_digests=(_hex("i1"), _hex("i2")),
            allowed_budgets=budgets,
            freeze_date="2026-12-01",
            n_eff=120.5,
            reuse_label="held-out",
        )
        budgets["forwards"] = 999999
        assert fr.allowed_budgets["forwards"] == 100
        assert len(fr.digest) == 64

        fr2 = BenchmarkFreeze(
            name="bench-v1",
            case_digests=(_hex("c1"), _hex("c2")),
            input_digests=(_hex("i1"), _hex("i2")),
            allowed_budgets={"tokens": 2048, "forwards": 100},
            freeze_date="2026-12-01",
            n_eff=120.5,
            reuse_label="held-out",
        )
        assert fr.digest == fr2.digest
        canonical_dumps(fr.to_json())

        # Tampered explicit digest refused
        with pytest.raises(ComparisonError):
            BenchmarkFreeze(
                name="bench-v1",
                case_digests=(_hex("c1"), _hex("c2")),
                input_digests=(_hex("i1"), _hex("i2")),
                allowed_budgets={"forwards": 100},
                freeze_date="2026-12-01",
                n_eff=120.5,
                reuse_label="held-out",
                digest=_hex("tampered"),
            )

        # Bad ISO date refused
        with pytest.raises(ComparisonError):
            BenchmarkFreeze(
                name="bench-v1",
                case_digests=(_hex("c1"),),
                input_digests=(_hex("i1"),),
                allowed_budgets={"forwards": 100},
                freeze_date="2026-02-30",
                n_eff=10.0,
                reuse_label="held-out",
            )

    def test_calibration_post_processor_and_seed_record(self) -> None:
        cal = CalibrationPostProcessor(
            name="temp-scale",
            method="temperature",
            dataset_digest=_hex("cal-data"),
            parameters_digest=_hex("cal-params"),
        )
        canonical_dumps(cal.to_json())

        sr = SeedRecord(
            seed_source="sha256:manifest",
            stage_seeds={"sample": 1, "eval": 2},
            env_digest=_hex("env"),
            ensemble_ess=4.5,
        )
        canonical_dumps(sr.to_json())

        with pytest.raises(ComparisonError):
            SeedRecord(
                seed_source="src",
                stage_seeds={"sample": True},  # type: ignore[dict-item]
                env_digest=_hex("env"),
            )

    def test_arm_record_cache_key_iff_cached(self) -> None:
        cached_ok = _make_arm("a1", provenance="cached", cache_key="cache:v1:abc")
        assert cached_ok.cache_key == "cache:v1:abc"
        canonical_dumps(cached_ok.to_json())

        with pytest.raises(ComparisonError) as exc1:
            _make_arm("a2", provenance="cached", cache_key=None)
        assert exc1.value.code == "eval.compare_cached"

        with pytest.raises(ComparisonError) as exc2:
            _make_arm("a3", provenance="measured", cache_key="should-not-exist")
        assert exc2.value.code == "eval.compare_cached"


class TestProtectedMetricRegistry:
    def test_preregistered_protected_metrics_cannot_be_overwritten(self) -> None:
        reg = ProtectedMetricRegistry()
        for name in (
            "accuracy",
            "auroc",
            "auprc",
            "ece",
            "brier",
            "f1",
            "mse",
            "mae",
            "r2",
            "perplexity",
            "exact_match",
        ):
            assert reg.is_protected(name)
            digest = reg.digest_for(name)
            assert reg.resolve_digest(name, digest) == digest

        with pytest.raises(ComparisonError) as exc:
            reg.register("auroc", lambda y, p: 0.5)
        assert exc.value.code == "eval.protected_metric"

        with pytest.raises(ComparisonError) as exc2:
            reg.resolve_digest("auroc", _hex("wrong-impl"))
        assert exc2.value.code == "eval.protected_metric"

    def test_custom_metric_registration(self) -> None:
        reg = ProtectedMetricRegistry()

        def custom_metric(a: float, b: float) -> float:
            return a - b

        d = reg.register("custom_margin", custom_metric, protected=True)
        assert reg.resolve_digest("custom_margin", d) == d
        with pytest.raises(ComparisonError) as exc:
            reg.register("custom_margin", lambda a, b: a + b)
        assert exc.value.code == "eval.protected_metric"

    def test_case_and_whitespace_variants_cannot_bypass_protected_metrics(self) -> None:
        reg = ProtectedMetricRegistry()
        acc_digest = reg.digest_for("accuracy")
        auroc_digest = reg.digest_for("auroc")

        for variant in ("ACCURACY", " Accuracy ", "\taccuracy\n", "  AuRoC  "):
            assert reg.is_registered(variant) is True
            assert reg.is_protected(variant) is True
        assert reg.is_registered("") is False
        assert reg.is_registered("   ") is False
        assert reg.is_protected("   ") is False
        assert reg.is_protected(123) is False  # type: ignore[arg-type]

        assert reg.digest_for("ACCURACY") == acc_digest
        assert reg.digest_for(" Accuracy ") == acc_digest
        assert reg.digest_for(" auroc ") == auroc_digest

        for spoof in ("ACCURACY", " Accuracy ", " auroc ", "\tAUROC\t"):
            with pytest.raises(ComparisonError) as exc_reg:
                reg.register(spoof, lambda y, p: 0.0)
            assert exc_reg.value.code == "eval.protected_metric"

            with pytest.raises(ComparisonError) as exc_res:
                reg.resolve_digest(spoof, _hex("spoof-impl"))
            assert exc_res.value.code == "eval.protected_metric"

        assert reg.resolve_digest(" Accuracy ", acc_digest) == acc_digest
        assert reg.resolve_digest(" auroc ", auroc_digest) == auroc_digest

        # Custom protected metric is also case/whitespace normalized
        custom_d = reg.register(" Custom_Score ", lambda a, b: a + b, protected=True)
        assert reg.is_protected("CUSTOM_SCORE") is True
        assert reg.digest_for("custom_score") == custom_d
        with pytest.raises(ComparisonError) as exc_custom:
            reg.register("CUSTOM_SCORE", lambda a, b: a - b)
        assert exc_custom.value.code == "eval.protected_metric"

        # compare_arms cannot bypass protected registry with casing/whitespace spoofing
        for spoof in ("ACCURACY", " Accuracy ", " auroc "):
            a = _make_arm("a", metric_name=spoof, metric_impl_digest=_hex("spoof-impl"))
            b = _make_arm("b", metric_name=spoof, metric_impl_digest=_hex("spoof-impl"))
            with pytest.raises(ComparisonError) as exc_cmp:
                compare_arms([a, b], registry=reg)
            assert exc_cmp.value.code == "eval.protected_metric"

        # Valid canonical digest works across case/whitespace variants and normalizes metric_name
        a_ok = _make_arm("a", metric_name="accuracy", metric_impl_digest=acc_digest)
        b_ok = _make_arm("b", metric_name=" Accuracy ", metric_impl_digest=acc_digest)
        res = compare_arms([a_ok, b_ok], registry=reg)
        assert res.metric_name == "accuracy"


class TestPipelineRoles:
    def test_self_judging_detection_and_isolation(self) -> None:
        clean = PipelineRoles(generator=_hex("gen"), reranker=_hex("rr"), judge=_hex("judge"))
        assert clean.self_judging is False
        clean.check_isolation()
        canonical_dumps(clean.to_json())

        self_judge = PipelineRoles(generator=_hex("gen"), judge=_hex("gen"))
        assert self_judge.self_judging is True
        with pytest.raises(ComparisonError) as exc:
            self_judge.check_isolation()
        assert exc.value.code == "eval.self_judging"
        self_judge.check_isolation(allow_self_judging=True)

        self_rerank = PipelineRoles(generator=_hex("gen"), reranker=_hex("gen"))
        assert self_rerank.self_judging is True
        with pytest.raises(ComparisonError) as exc2:
            self_rerank.check_isolation()
        assert exc2.value.code == "eval.self_judging"

    def test_whitespace_padded_self_judging_and_blank_strings_rejected(self) -> None:
        padded_judge = PipelineRoles(generator="gen-1", judge=" gen-1 ")
        assert padded_judge.self_judging is True
        with pytest.raises(ComparisonError) as exc:
            padded_judge.check_isolation()
        assert exc.value.code == "eval.self_judging"

        padded_reranker = PipelineRoles(generator=" gen-1 ", reranker="gen-1\t")
        assert padded_reranker.self_judging is True
        with pytest.raises(ComparisonError) as exc2:
            padded_reranker.check_isolation()
        assert exc2.value.code == "eval.self_judging"

        a = _make_arm("a")
        b = _make_arm("b", pipeline_roles=padded_judge)
        with pytest.raises(ComparisonError) as exc3:
            compare_arms([a, b])
        assert exc3.value.code == "eval.self_judging"

        # Whitespace-only strings rejected across all non-empty string validators
        with pytest.raises(ComparisonError):
            PipelineRoles(generator="   ")
        with pytest.raises(ComparisonError):
            _make_arm("   ")
        with pytest.raises(ComparisonError):
            _make_arm("a_cached", provenance="cached", cache_key="   \t")
        with pytest.raises(ComparisonError):
            _make_arm("a_metric", metric_name="  \n ")
        with pytest.raises(ComparisonError):
            ProtectedMetricRegistry().register("   ", lambda x: x)


class TestCompareArms:
    def test_valid_single_factor_comparison(self) -> None:
        reg = ProtectedMetricRegistry()
        acc_digest = reg.digest_for("accuracy")
        a = _make_arm(
            "base",
            (0.5, 0.6, 0.7),
            metric_name="accuracy",
            metric_impl_digest=acc_digest,
            factors={"prompt": "v1", "rank": 4},
        )
        b = _make_arm(
            "cand",
            (0.7, 0.8, 0.9),
            metric_name="accuracy",
            metric_impl_digest=acc_digest,
            factors={"prompt": "v1", "rank": 8},
        )
        res = compare_arms([a, b], credit_factor="rank", registry=reg)
        assert isinstance(res, ComparisonResult)
        assert res.varying_factors == ("rank",)
        assert res.constant_factors == ("prompt",)
        assert res.single_factor_attributable is True
        assert res.credit_factor == "rank"
        assert res.suggested_ablation_arms == ()
        assert res.arm_means["cand"] == pytest.approx(0.8)
        canonical_dumps(res.to_json())

    def test_multifactor_guard_and_suggested_ablations(self) -> None:
        a = _make_arm(
            "arm_a", (0.5, 0.5, 0.5), factors={"model": "m1", "prompt": "p1", "temp": 0.0}
        )
        b = _make_arm(
            "arm_b", (0.8, 0.8, 0.8), factors={"model": "m2", "prompt": "p2", "temp": 0.0}
        )

        # Without credit_factor: returns single_factor_attributable=False and concrete ablations
        res = compare_arms([a, b])
        assert res.single_factor_attributable is False
        assert res.varying_factors == ("model", "prompt")
        assert res.constant_factors == ("temp",)
        assert len(res.suggested_ablation_arms) >= 2
        factor_sets = [dict(s["factors"]) for s in res.suggested_ablation_arms]
        assert {"model": "m2", "prompt": "p1", "temp": 0.0} in factor_sets
        assert {"model": "m1", "prompt": "p2", "temp": 0.0} in factor_sets

        # With credit_factor: MUST refuse with eval.compare_multifactor
        with pytest.raises(ComparisonError) as exc:
            compare_arms([a, b], credit_factor="model")
        assert exc.value.code == "eval.compare_multifactor"
        assert "model" in str(exc.value)
        assert "prompt" in str(exc.value)

    def test_refusal_codes_for_all_dishonest_comparisons(self) -> None:
        a = _make_arm("a")
        # < 2 arms
        with pytest.raises(ComparisonError):
            compare_arms([a])
        # Duplicate arm_id
        with pytest.raises(ComparisonError):
            compare_arms([a, _make_arm("a")])
        # Mismatched cases
        with pytest.raises(ComparisonError) as exc_cases:
            compare_arms([a, _make_arm("b", case_digests=(_hex("x"), _hex("y"), _hex("z")))])
        assert exc_cases.value.code == "eval.compare_cases"
        # Mismatched metric name
        with pytest.raises(ComparisonError) as exc_metric:
            compare_arms([a, _make_arm("b", metric_name="f1")])
        assert exc_metric.value.code == "eval.compare_metric"
        # Mismatched metric impl digest
        with pytest.raises(ComparisonError) as exc_impl:
            compare_arms([a, _make_arm("b", metric_impl_digest=_hex("other-impl"))])
        assert exc_impl.value.code == "eval.compare_metric"
        # Protected metric mismatch against registry
        reg = ProtectedMetricRegistry()
        with pytest.raises(ComparisonError) as exc_prot:
            compare_arms([a, _make_arm("b")], registry=reg)
        assert exc_prot.value.code == "eval.protected_metric"
        # Mismatched info_budget / source_digest
        with pytest.raises(ComparisonError) as exc_bud:
            compare_arms([a, _make_arm("b", info_budget={"context_tokens": 4096})])
        assert exc_bud.value.code == "eval.compare_budget"
        with pytest.raises(ComparisonError) as exc_src:
            compare_arms([a, _make_arm("b", source_digest=_hex("other-source"))])
        assert exc_src.value.code == "eval.compare_budget"
        # Allowed when require_matched_info_budget=False
        ok_unmatched = compare_arms(
            [a, _make_arm("b", info_budget={"context_tokens": 4096})],
            require_matched_info_budget=False,
        )
        assert ok_unmatched.n_cases == 3
        # Mixed measured + cached
        cached = _make_arm("b", provenance="cached", cache_key="k1")
        with pytest.raises(ComparisonError) as exc_cache:
            compare_arms([a, cached])
        assert exc_cache.value.code == "eval.compare_cached"
        ok_mixed = compare_arms([a, cached], allow_mixed_cached=True)
        assert ok_mixed.provenances["b"] == "cached"
        # Self-judging pipeline
        sj = _make_arm("b", pipeline_roles=PipelineRoles(generator=_hex("g"), judge=_hex("g")))
        with pytest.raises(ComparisonError) as exc_sj:
            compare_arms([a, sj])
        assert exc_sj.value.code == "eval.self_judging"

    def test_strict_validation_nan_bool_overflow(self) -> None:
        with pytest.raises(ComparisonError):
            _make_arm("bad", scores=(math.nan, 0.5, 0.5))
        with pytest.raises(ComparisonError):
            _make_arm("bad", scores=(True, False, True))  # type: ignore[arg-type]
        with pytest.raises(ComparisonError):
            _make_arm("bad", scores=(10**400, 0.5, 0.5))  # type: ignore[arg-type]
        arm_neg0 = _make_arm("neg0", scores=(-0.0, 0.5, 0.5))
        assert math.copysign(1.0, arm_neg0.scores[0]) == 1.0

        # Cyclic factors dict refused cleanly (no RecursionError)
        cyc: dict[str, object] = {}
        cyc["self"] = cyc
        with pytest.raises(ComparisonError):
            _make_arm("cyc", factors=cyc)

        # BenchmarkFreeze binding check
        fr = BenchmarkFreeze(
            name="f1",
            case_digests=tuple(_hex(f"case-{i}") for i in range(3)),
            input_digests=(_hex("inputs"),),
            allowed_budgets={"forwards": 10},
            freeze_date="2026-12-01",
            n_eff=3.0,
            reuse_label="held-out",
        )
        a = _make_arm("a", factors={"k": 1})
        b = _make_arm("b", factors={"k": 2})
        res = compare_arms([a, b], freeze=fr, credit_factor="k")
        assert res.single_factor_attributable is True

        fr_other = BenchmarkFreeze(
            name="f2",
            case_digests=(_hex("other-0"), _hex("other-1"), _hex("other-2")),
            input_digests=(_hex("inputs"),),
            allowed_budgets={"forwards": 10},
            freeze_date="2026-12-01",
            n_eff=3.0,
            reuse_label="held-out",
        )
        with pytest.raises(ComparisonError) as exc_fr:
            compare_arms([a, b], freeze=fr_other)
        assert exc_fr.value.code == "eval.compare_cases"

        # credit_factor that does not vary is refused
        c = _make_arm("c", factors={"k": 1, "const": "same"})
        d = _make_arm("d", factors={"k": 2, "const": "same"})
        with pytest.raises(ComparisonError) as exc_const:
            compare_arms([c, d], credit_factor="const")
        assert exc_const.value.code == "eval.compare_multifactor"

    def test_mixed_type_mapping_keys_raise_comparison_error_not_type_error(self) -> None:
        with pytest.raises(ComparisonError):
            BenchmarkFreeze(
                name="bench-bad-keys",
                case_digests=(_hex("c1"),),
                input_digests=(_hex("i1"),),
                allowed_budgets={"a": 1, 2: 3},  # type: ignore[dict-item]
                freeze_date="2026-12-01",
                n_eff=10.0,
                reuse_label="held-out",
            )
        with pytest.raises(ComparisonError):
            BenchmarkFreeze(
                name="bench-nested-bad-keys",
                case_digests=(_hex("c1"),),
                input_digests=(_hex("i1"),),
                allowed_budgets={"nested": {"a": 1, 2: 3}},
                freeze_date="2026-12-01",
                n_eff=10.0,
                reuse_label="held-out",
            )
        with pytest.raises(ComparisonError):
            SeedRecord(
                seed_source="src",
                stage_seeds={"sample": 1, 2: 3},  # type: ignore[dict-item]
                env_digest=_hex("env"),
            )
        with pytest.raises(ComparisonError):
            _make_arm("bad_factors", factors={"a": 1, 2: 3})  # type: ignore[dict-item]

    def test_factors_subset_cannot_hide_recorded_confounders(self) -> None:
        a = _make_arm("a", (0.5, 0.5, 0.5), factors={"m": "m1", "prompt": "p1"})
        b = _make_arm("b", (0.8, 0.8, 0.8), factors={"m": "m2", "prompt": "p2"})

        res = compare_arms([a, b], factors=["m"])
        assert res.varying_factors == ("m", "prompt")
        assert res.single_factor_attributable is False
        assert len(res.suggested_ablation_arms) >= 2

        with pytest.raises(ComparisonError) as exc:
            compare_arms([a, b], factors=["m"], credit_factor="m")
        assert exc.value.code == "eval.compare_multifactor"
        assert "prompt" in str(exc.value)

        # Extra caller-supplied factor absent from all arms is recorded as constant
        res_extra = compare_arms([a, b], factors=["m", "extra"])
        assert res_extra.varying_factors == ("m", "prompt")
        assert res_extra.constant_factors == ("extra",)

    def test_exact_mean_extreme_cancellation_precision(self) -> None:
        a = _make_arm("a", (0.0, 0.0, 0.0))
        b = _make_arm("b", (1e100, -1e100, 3e-100))
        res = compare_arms([a, b])
        assert res.arm_means["b"] == pytest.approx(1e-100)
        assert res.deltas_vs_first["b"] == pytest.approx(1e-100)

        c = _make_arm("c", (1e308, -1e308, 3e-100))
        res2 = compare_arms([a, c])
        assert res2.arm_means["c"] == pytest.approx(1e-100)


def test_compare_off_posix_import() -> None:
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import arah.eval.compare as m; "
        "assert 'fcntl' not in sys.modules or sys.modules['fcntl'] is None; "
        "assert 'arah.store' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


class TestBradleyTerryAndPayoffMatrix:
    def test_fit_bradley_terry_transitive_ratings_power_and_elo_envelope(self) -> None:
        # Clear transitive hierarchy: A > B > C with plenty of games
        wins = {
            ("A", "B"): 75,
            ("B", "A"): 25,
            ("B", "C"): 75,
            ("C", "B"): 25,
            ("A", "C"): 90,
            ("C", "A"): 10,
        }
        res = fit_bradley_terry(wins, alpha=0.05, l2=1e-4)
        assert isinstance(res, BradleyTerryResult)
        assert res.converged is True
        assert res.ranking == ("A", "B", "C")
        assert res.ratings["A"] > res.ratings["B"] > res.ratings["C"]
        assert sum(res.ratings.values()) == pytest.approx(0.0, abs=1e-10)
        assert res.elo_ratings["A"] > 1500.0 > res.elo_ratings["C"]
        assert res.smoothness_constant == 0.25
        assert res.has_intransitivity is False
        assert res.intransitive_cycles == ()
        assert res.max_cycle_margin == 0.0
        assert res.max_elo_variance > 0.0
        for p in res.players:
            lo, hi = res.elo_ci[p]
            assert lo < res.elo_ratings[p] < hi

        # Exact matchup power floor N_min = 8 * ln(1 / (2 * alpha)) / Delta^2
        delta_top = res.ratings["A"] - res.ratings["B"]
        expected_n_min = 8.0 * math.log(1.0 / (2.0 * 0.05)) / (delta_top * delta_top)
        assert res.min_matchup_power_n == pytest.approx(expected_n_min)
        assert res.matchup_power_floor(delta_top) == pytest.approx(expected_n_min)
        assert res.top_pair_games == pytest.approx(100.0)
        assert res.top_pair_powered is True
        assert canonical_dumps(res.to_json())

    def test_fit_bradley_terry_detects_intransitive_3_cycle_rock_paper_scissors(self) -> None:
        rps = {
            "rock": {"scissors": 40, "paper": 10},
            "scissors": {"paper": 40, "rock": 10},
            "paper": {"rock": 40, "scissors": 10},
        }
        res = fit_bradley_terry(rps, alpha=0.05, l2=1e-4)
        assert res.has_intransitivity is True
        assert len(res.intransitive_cycles) == 1
        assert res.intransitive_cycles[0] == ("paper", "rock", "scissors")
        assert res.max_cycle_margin == pytest.approx(0.3)
        # Symmetric cycle produces tied ratings -> min_matchup_power_n is None (unpowered)
        assert res.top_gap_logit == pytest.approx(0.0, abs=1e-9)
        assert res.min_matchup_power_n is None
        assert res.top_pair_powered is False
        assert canonical_dumps(res.to_json())

        # Validation rejects bad inputs
        with pytest.raises(ComparisonError):
            fit_bradley_terry({})
        with pytest.raises(ComparisonError):
            fit_bradley_terry({("A", "B"): 10}, alpha=0.5)
        with pytest.raises(ComparisonError):
            fit_bradley_terry({("A", "A"): 5, ("A", "B"): 5})
        with pytest.raises(ComparisonError):
            fit_bradley_terry({("A", "B"): -1})

    def test_compare_payoff_matrix_minimax_regret_regressions_and_pareto_frontier(self) -> None:
        payoffs = {
            "baseline": [0.60, 0.60, 0.60],
            "specialist": [0.95, 0.90, 0.25],  # highest mean (0.70), regresses badly on opp_2!
            "robust": [0.75, 0.75, 0.70],  # maximin (0.70) & minimax-regret (0.20), 0 regressions!
            "dominated": [0.55, 0.55, 0.55],  # strictly dominated by baseline and robust
        }
        res = compare_payoff_matrix(
            payoffs,
            opponent_names=["greedy", "mcts", "adversarial"],
            baseline_candidate="baseline",
        )
        assert isinstance(res, PayoffMatrixComparison)
        assert res.best_mean_candidate == "robust"
        assert res.maximin_candidate == "robust"
        assert res.minimax_regret_candidate == "robust"
        assert res.minimax_regret_value == pytest.approx(0.20)
        assert res.candidate_worst_opponent["specialist"] == "adversarial"
        assert res.candidate_worst_case["specialist"] == pytest.approx(0.25)
        assert res.single_opponent_regressions["specialist"] == ("adversarial",)
        assert res.has_single_opponent_regression["specialist"] is True
        assert res.single_opponent_regressions["robust"] == ()
        assert res.has_single_opponent_regression["robust"] is False
        assert set(res.pareto_frontier) == {"specialist", "robust"}
        assert set(res.dominated_candidates) == {"baseline", "dominated"}
        assert "robust" in res.dominated_by["dominated"]
        assert res.nondominated_coverage == pytest.approx(0.5)
        assert res.best_mean_is_nondominated is True
        assert canonical_dumps(res.to_json())

        # Mean vs worst-case / minimax-regret separation: specialist wins mean, robust wins maximin
        sep = compare_payoff_matrix(
            {
                "baseline": [0.60, 0.60, 0.60],
                "specialist": [0.99, 0.96, 0.30],  # mean 0.75, worst 0.30, max regret 0.40
                "robust": [0.75, 0.75, 0.70],  # mean 0.733, worst 0.70, max regret 0.24
            },
            opponent_names=["greedy", "mcts", "adversarial"],
            baseline_candidate="baseline",
        )
        assert sep.best_mean_candidate == "specialist"
        assert sep.maximin_candidate == "robust"
        assert sep.minimax_regret_candidate == "robust"
        assert sep.single_opponent_regressions["specialist"] == ("adversarial",)

        # Validation
        with pytest.raises(ComparisonError):
            compare_payoff_matrix({"only_one": [1.0, 2.0]})
        with pytest.raises(ComparisonError):
            compare_payoff_matrix({"a": [1.0, 2.0], "b": [1.0]})
        with pytest.raises(ComparisonError):
            compare_payoff_matrix({"a": [1.0, 2.0], "b": [1.0, 2.0]}, opponent_names=["x"])

    def test_fit_bradley_terry_gauge_projection_tiny_l2_and_power_floor_guards(self) -> None:
        # H4: sum-zero subspace projection eliminates 1/(k*l2) gauge inflation
        big = fit_bradley_terry({("A", "B"): 600_000, ("B", "A"): 400_000}, l2=1e-4)
        assert big.converged is True
        assert big.elo_se["A"] == pytest.approx(0.1773, rel=1e-2)
        assert big.elo_se["B"] == pytest.approx(0.1773, rel=1e-2)
        json.dumps(big.to_json(), allow_nan=False)

        # Tiny l2=1e-20 succeeds cleanly without LinAlgError and matches exact Fisher SE
        tiny_l2 = fit_bradley_terry({("A", "B"): 600_000, ("B", "A"): 400_000}, l2=1e-20)
        assert tiny_l2.converged is True
        assert tiny_l2.elo_se["A"] == pytest.approx(0.1773, rel=1e-2)
        json.dumps(tiny_l2.to_json(), allow_nan=False)

        # Disconnected components with tiny l2=1e-20 preserve true 1/sqrt(l2) SE (finite JSON)
        disc = fit_bradley_terry(
            {("A", "B"): 60, ("B", "A"): 40, ("C", "D"): 70, ("D", "C"): 30},
            l2=1e-20,
        )
        assert all(math.isfinite(v) for v in disc.elo_se.values())
        json.dumps(disc.to_json(), allow_nan=False)

        # H4-R2: 5-model graph (M1..M5, l2=1e-4) converges in < 15 iterations with grad_norm <= 1e-8
        # (no Armijo ULP stall even on large match counts where |obj| >> 1)
        for scale in (1, 100):
            bt5 = fit_bradley_terry(
                {
                    ("M1", "M2"): 70 * scale,
                    ("M2", "M1"): 30 * scale,
                    ("M1", "M3"): 85 * scale,
                    ("M3", "M1"): 15 * scale,
                    ("M2", "M3"): 65 * scale,
                    ("M3", "M2"): 35 * scale,
                    ("M2", "M4"): 80 * scale,
                    ("M4", "M2"): 20 * scale,
                    ("M3", "M4"): 60 * scale,
                    ("M4", "M3"): 40 * scale,
                    ("M3", "M5"): 90 * scale,
                    ("M5", "M3"): 10 * scale,
                    ("M4", "M5"): 75 * scale,
                    ("M5", "M4"): 25 * scale,
                },
                l2=1e-4,
            )
            assert bt5.converged is True
            assert bt5.n_iterations < 15
            assert bt5.grad_norm <= 1e-8
            assert bt5.ranking == ("M1", "M2", "M3", "M4", "M5")
            json.dumps(bt5.to_json(), allow_nan=False)

        # M4-R2: Disconnected graph SPD eigh inversion preserves exact 1/sqrt(l2) scaling
        # across l2 <= 1e-15 (no 5,000,000x pinv cliff collapse) and raises cleanly on overflow
        expected_coeff = (400.0 / math.log(10.0)) * 0.5
        for l2_val in (1e-4, 1e-12, 1e-16, 1e-20):
            d_k = fit_bradley_terry(
                {("A", "B"): 60, ("B", "A"): 40, ("C", "D"): 70, ("D", "C"): 30},
                l2=l2_val,
            )
            assert math.sqrt(l2_val) * d_k.elo_se["A"] == pytest.approx(expected_coeff, rel=1e-3)
            json.dumps(d_k.to_json(), allow_nan=False)

        # 3-component disconnected graph preserves 1/l2 variance on both null modes
        d3 = fit_bradley_terry(
            {
                ("A", "B"): 60,
                ("B", "A"): 40,
                ("C", "D"): 70,
                ("D", "C"): 30,
                ("E", "F"): 55,
                ("F", "E"): 45,
            },
            l2=1e-18,
        )
        assert all(v > 1e10 and math.isfinite(v) for v in d3.elo_se.values())
        json.dumps(d3.to_json(), allow_nan=False)

        # Overflowing 1/l2 raises ComparisonError cleanly with zero warnings
        with pytest.raises(ComparisonError) as exc_bt_ovf:
            fit_bradley_terry(
                {("A", "B"): 60, ("B", "A"): 40, ("C", "D"): 70, ("D", "C"): 30},
                l2=1e-310,
            )
        assert exc_bt_ovf.value.code == "eval.compare_invalid"

        # L2: matchup_power_floor rejects underflowing d*d == 0 and overflowing N_min
        with pytest.raises(ComparisonError) as exc_uf:
            big.matchup_power_floor(1e-200)
        assert exc_uf.value.code == "eval.compare_invalid"
        with pytest.raises(ComparisonError) as exc_of:
            big.matchup_power_floor(1e-155)
        assert exc_of.value.code == "eval.compare_invalid"

    def test_compare_payoff_matrix_lower_is_better_and_nonfinite_regret_guard(self) -> None:
        # L2: lower-is-better loss matrix
        losses = {
            "baseline": [0.40, 0.40, 0.40],
            "specialist": [0.05, 0.10, 0.85],  # mean 0.333, worst 0.85, regresses on opp_2
            "robust": [0.25, 0.25, 0.30],  # mean 0.267, worst 0.30, max regret 0.20, 0 regressions
            "dominated": [0.50, 0.50, 0.50],
        }
        res = compare_payoff_matrix(
            losses,
            opponent_names=["g0", "g1", "hard"],
            baseline_candidate="baseline",
            higher_is_better=False,
        )
        assert res.higher_is_better is False
        assert res.best_mean_candidate == "robust"
        assert res.maximin_candidate == "robust"
        assert res.minimax_regret_candidate == "robust"
        assert res.minimax_regret_value == pytest.approx(0.20)
        assert res.candidate_worst_case["specialist"] == pytest.approx(0.85)
        assert res.candidate_worst_opponent["specialist"] == "hard"
        assert res.single_opponent_regressions["specialist"] == ("hard",)
        assert res.single_opponent_regressions["robust"] == ()
        assert set(res.pareto_frontier) == {"specialist", "robust"}
        assert "dominated" in res.dominated_candidates
        assert "robust" in res.dominated_by["dominated"]
        json.dumps(res.to_json(), allow_nan=False)

        # Non-finite regret (1e308 - (-1e308) -> inf) raises ComparisonError
        with pytest.raises(ComparisonError) as exc_reg:
            compare_payoff_matrix({"a": [1e308, 0.0], "b": [-1e308, 0.0]})
        assert exc_reg.value.code == "eval.compare_invalid"
        with pytest.raises(ComparisonError):
            compare_payoff_matrix({"a": [1.0], "b": [2.0]}, higher_is_better="no")  # type: ignore[arg-type]
