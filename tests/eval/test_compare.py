"""Tests for arah.eval.compare: freezes, protected metrics, roles, and multi-factor guards."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest

from arah._canonical import canonical_dumps
from arah.errors import ComparisonError
from arah.eval.compare import (
    ArmRecord,
    BenchmarkFreeze,
    CalibrationPostProcessor,
    ComparisonResult,
    PipelineRoles,
    ProtectedMetricRegistry,
    SeedRecord,
    compare_arms,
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


def test_compare_off_posix_import() -> None:
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import arah.eval.compare as m; "
        "assert 'fcntl' not in sys.modules or sys.modules['fcntl'] is None; "
        "assert 'arah.store' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
