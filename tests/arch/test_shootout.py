"""Tests for matched-capacity shootouts, Better BERT synthesis, and lifecycle Pareto archive."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from arah.arch.shootout import (
    ArchitectureShootoutResult,
    LifecycleCostBreakdown,
    ParetoArchive,
    ParetoCandidate,
    classify_equivalence_class,
    make_bert_encoder_spec,
    propose_better_bert_spec,
    run_architecture_shootout,
)
from arah.arch.spec import ArchSpec, BlockSpec, ModalitySpec, build_module
from arah.errors import ArchError
from arah.tgt.profile import get_target_preset


class TestBetterBertSpecs:
    def test_make_bert_and_propose_better_bert_matched_capacity(self) -> None:
        baseline = make_bert_encoder_spec(d_model=64, n_layers=2, n_heads=4, d_ff=128)
        modern = propose_better_bert_spec(baseline)

        assert modern.total_params() <= baseline.total_params()
        assert modern.total_params() >= int(0.95 * baseline.total_params())
        assert any(n.op_kind == "mla" for n in modern.nodes)
        assert any(n.op_kind == "glu" for n in modern.nodes)
        assert any(n.op_kind == "rmsnorm" for n in modern.nodes)
        assert not any(n.op_kind == "mha" for n in modern.nodes)
        assert not any(n.op_kind == "layernorm" for n in modern.nodes)

        # Both compile to real PyTorch modules with exact parameter counts
        m_base = build_module(baseline, seed=0)
        m_mod = build_module(modern, seed=0)
        assert sum(p.numel() for p in m_base.parameters()) == baseline.total_params()
        assert sum(p.numel() for p in m_mod.parameters()) == modern.total_params()

        x = torch.randn(2, 6, 64)
        assert m_base(x).shape == (2, 6, 64)
        assert m_mod(x).shape == (2, 6, 64)

        # Optional toggles respected
        mla_only = propose_better_bert_spec(baseline, use_glu=False, use_rmsnorm=False)
        assert any(n.op_kind == "mla" for n in mla_only.nodes)
        assert any(n.op_kind == "mlp" for n in mla_only.nodes)
        assert any(n.op_kind == "layernorm" for n in mla_only.nodes)


class TestMatchedCapacityShootout:
    def test_all_four_honest_verdicts_and_target_profiling(self) -> None:
        base = make_bert_encoder_spec(d_model=32, n_layers=1, n_heads=4, d_ff=64)
        cand = propose_better_bert_spec(base)
        n = 48

        # 1. candidate_wins (beats baseline AND beats matched random control)
        def eval_cand_wins(spec: ArchSpec) -> list[float]:
            if spec.digest == cand.digest:
                return [0.85] * n
            return [0.50] * n

        target = get_target_preset("rtx_5060_8gb_16gb_ram")
        res_win = run_architecture_shootout(
            base,
            cand,
            eval_cand_wins,
            target=target,
            seed=0,
        )
        assert isinstance(res_win, ArchitectureShootoutResult)
        assert res_win.verdict == "candidate_wins"
        assert res_win.eprocess_vs_baseline.rejected is True
        assert res_win.eprocess_vs_random_control.rejected is True
        assert res_win.comparison.single_factor_attributable is True
        assert res_win.baseline_profile is not None
        assert res_win.candidate_profile is not None
        assert res_win.random_control_profile is not None
        # JSON must pass allow_nan=False even if e-value grows huge
        json.dumps(res_win.to_json(), allow_nan=False)

        # 2. no_better_than_random_op (beats baseline, tied with matched random control)
        def eval_same_as_random(spec: ArchSpec) -> list[float]:
            if spec.digest == base.digest:
                return [0.50] * n
            return [0.85] * n

        res_rand = run_architecture_shootout(base, cand, eval_same_as_random, seed=1)
        assert res_rand.verdict == "no_better_than_random_op"

        # 3. baseline_wins
        def eval_base_wins(spec: ArchSpec) -> list[float]:
            if spec.digest == base.digest:
                return [0.85] * n
            return [0.45] * n

        res_base = run_architecture_shootout(base, cand, eval_base_wins, seed=2)
        assert res_base.verdict == "baseline_wins"

        # 4. not_significant
        rng = np.random.default_rng(7)
        shared_scores = rng.uniform(0.4, 0.6, size=30).tolist()
        res_tie = run_architecture_shootout(base, cand, lambda _s: shared_scores, seed=3)
        assert res_tie.verdict == "not_significant"

    def test_unmatched_capacity_rejected(self) -> None:
        small = make_bert_encoder_spec(d_model=32, n_layers=1, n_heads=4, d_ff=64)
        bloated = make_bert_encoder_spec(d_model=32, n_layers=2, n_heads=4, d_ff=128)
        with pytest.raises(ArchError) as exc:
            run_architecture_shootout(
                small,
                bloated,
                lambda _s: [0.5] * 20,
                max_param_ratio=1.10,
            )
        assert exc.value.code == "arch.unmatched_capacity"

    def test_huge_evalue_json_saturation_no_infinity(self) -> None:
        base = make_bert_encoder_spec(d_model=16, n_layers=1, n_heads=2, d_ff=32)
        cand = propose_better_bert_spec(base)
        # 2000 unanimous wins drives log_e_value >> 709 so raw e_value == inf
        res = run_architecture_shootout(
            base,
            cand,
            lambda s: [1.0] * 2000 if s.digest == cand.digest else [0.0] * 2000,
        )
        assert res.verdict == "candidate_wins"
        serialized = json.dumps(res.to_json(), allow_nan=False)
        parsed = json.loads(serialized)
        assert parsed["eprocess_vs_baseline"]["e_value_saturated"] is True


class TestLifecycleParetoArchive:
    def test_lifecycle_cost_breakdown_and_equivalence_classification(self) -> None:
        cost = LifecycleCostBreakdown(
            construction_cost=10.0,
            evaluation_cost=5.0,
            verification_cost=2.5,
            deployment_cost_per_use=0.01,
            n_uses=1000,
        )
        assert cost.total_lifecycle_cost == pytest.approx(27.5)
        rebuilt = LifecycleCostBreakdown.from_json(cost.to_json())
        assert rebuilt == cost

        assert (
            classify_equivalence_class(provenance_pathway="authored", exact_bit_verified=True)
            == "exact-bit"
        )
        assert (
            classify_equivalence_class(provenance_pathway="inherited", exact_value_verified=True)
            == "exact-value"
        )
        assert (
            classify_equivalence_class(
                provenance_pathway="authored",
                training_free_bound=1e-4,
            )
            == "approximate-training-free"
        )
        assert classify_equivalence_class(provenance_pathway="fitted") == "fitted"
        assert classify_equivalence_class(provenance_pathway="trained-short") == "trained-short"

        # Empirical pathways MUST NEVER claim exact-bit or exact-value equivalence!
        for empirical in ("fitted", "trained-short"):
            with pytest.raises(ArchError) as exc_bit:
                classify_equivalence_class(
                    provenance_pathway=empirical,  # type: ignore[arg-type]
                    exact_bit_verified=True,
                )
            assert exc_bit.value.code == "arch.equivalence_violation"
            with pytest.raises(ArchError) as exc_val:
                classify_equivalence_class(
                    provenance_pathway=empirical,  # type: ignore[arg-type]
                    exact_value_verified=True,
                )
            assert exc_val.value.code == "arch.equivalence_violation"

    def test_pareto_archive_strict_equivalence_partitioning(self) -> None:
        archive = ParetoArchive()

        exact_cand = ParetoCandidate(
            candidate_id="exact_author_v1",
            quality=0.90,
            latency_ms=10.0,
            peak_vram_bytes=1024 * 1024,
            lifecycle_cost=LifecycleCostBreakdown(5.0, 2.0, 1.0, 0.01, 100),
            provenance_pathway="authored",
            exact_bit_verified=True,
            metadata={"tags": ["exact"]},
        )
        # Empirically fitted candidate that looks better on EVERY scalar objective
        fitted_better_on_all = ParetoCandidate(
            candidate_id="fitted_fast_v1",
            quality=0.99,
            latency_ms=1.0,
            peak_vram_bytes=128 * 1024,
            lifecycle_cost=LifecycleCostBreakdown(1.0, 0.5, 0.0, 0.001, 100),
            provenance_pathway="fitted",
        )
        # Strictly dominated candidate in the SAME exact-bit partition
        exact_dominated = ParetoCandidate(
            candidate_id="exact_author_slow",
            quality=0.88,
            latency_ms=15.0,
            peak_vram_bytes=2048 * 1024,
            lifecycle_cost=LifecycleCostBreakdown(8.0, 2.0, 2.0, 0.02, 100),
            provenance_pathway="authored",
            exact_bit_verified=True,
        )
        # Non-dominated tradeoff in the SAME exact-bit partition (higher quality, higher latency)
        exact_tradeoff = ParetoCandidate(
            candidate_id="exact_author_high_q",
            quality=0.94,
            latency_ms=14.0,
            peak_vram_bytes=1024 * 1024,
            lifecycle_cost=LifecycleCostBreakdown(5.0, 2.0, 1.0, 0.01, 100),
            provenance_pathway="authored",
            exact_bit_verified=True,
        )

        assert archive.add(exact_cand) is True
        assert archive.add(fitted_better_on_all) is True
        # Fitted model MUST NOT dominate or evict the exact-bit candidate!
        assert not fitted_better_on_all.dominates(exact_cand)
        assert archive.add(exact_dominated) is False
        assert archive.add(exact_tradeoff) is True

        exact_front = archive.frontier("exact-bit")
        assert {c.candidate_id for c in exact_front} == {"exact_author_v1", "exact_author_high_q"}
        fitted_front = archive.frontier("fitted")
        assert [c.candidate_id for c in fitted_front] == ["fitted_fast_v1"]

        parts = archive.partitions()
        assert set(parts.keys()) == {"exact-bit", "fitted"}
        assert len(archive.all_candidates()) == 4
        json.dumps(archive.to_json(), allow_nan=False)

        # Duplicate candidate_id rejected
        with pytest.raises(ArchError) as exc_dup:
            archive.add(exact_cand)
        assert exc_dup.value.code == "arch.duplicate_candidate"

    def test_shootout_exact_decimal_capacity_boundaries(self) -> None:
        def _spec_with_params(name: str, target_p: int) -> ArchSpec:
            return ArchSpec(
                name=name,
                modalities=(ModalitySpec("x", 1),),
                nodes=(BlockSpec("lin", "linear", ("x",), 1, target_p, config={"bias": False}),),
                output_node="lin",
            )

        base_exact = _spec_with_params("base_20", 20)
        assert base_exact.total_params() == 20

        for max_ratio, exact_cand_p in ((1.15, 23), (1.20, 24), (1.30, 26), (1.40, 28)):
            cand = _spec_with_params(f"cand_{exact_cand_p}", exact_cand_p)
            ctrl = _spec_with_params(f"ctrl_{exact_cand_p}", exact_cand_p)
            assert cand.total_params() == exact_cand_p

            res = run_architecture_shootout(
                base_exact,
                cand,
                lambda _s: [0.5, 0.5, 0.5],
                random_control_spec=ctrl,
                max_param_ratio=max_ratio,
                seed=0,
            )
            assert res.candidate_params == exact_cand_p

            # Also verify auto random_control_spec path does not under-floor budget
            res_auto = run_architecture_shootout(
                base_exact,
                cand,
                lambda _s: [0.5, 0.5, 0.5],
                max_param_ratio=max_ratio,
                seed=0,
            )
            assert res_auto.candidate_params == exact_cand_p

            # One param over exact boundary MUST still be rejected
            over = _spec_with_params(f"over_{exact_cand_p + 1}", exact_cand_p + 1)
            with pytest.raises(ArchError) as exc_over:
                run_architecture_shootout(
                    base_exact,
                    over,
                    lambda _s: [0.5, 0.5, 0.5],
                    max_param_ratio=max_ratio,
                    seed=0,
                )
            assert exc_over.value.code == "arch.unmatched_capacity"

    def test_shootout_extreme_scores_scaled_mean_and_lifecycle_fsum_overflow(self) -> None:
        # LifecycleCostBreakdown fsum overflow raises ArchError(code="arch.overflow")
        with pytest.raises(ArchError) as exc_lc:
            LifecycleCostBreakdown(1e308, 1e308, 0.0, 0.0, 0)
        assert exc_lc.value.code == "arch.overflow"

        # run_architecture_shootout with [1e308, 1e308, 1e308] computes mean 1e308 cleanly
        base = ArchSpec(
            name="base_ext",
            modalities=(ModalitySpec("x", 4),),
            nodes=(BlockSpec("lin", "linear", ("x",), 4, 4),),
            output_node="lin",
        )
        res = run_architecture_shootout(
            base,
            base,
            lambda _s: [1e308, 1e308, 1e308],
            random_control_spec=base,
            seed=0,
        )
        assert res.baseline_mean == pytest.approx(1e308, rel=1e-12)
        assert res.candidate_mean == pytest.approx(1e308, rel=1e-12)
        assert res.random_control_mean == pytest.approx(1e308, rel=1e-12)
        assert res.mean_gain_vs_baseline == 0.0
        assert res.mean_gain_vs_random_control == 0.0

    def test_shootout_score_range_enforcement(self) -> None:
        base = ArchSpec(
            name="base_rng",
            modalities=(ModalitySpec("x", 4),),
            nodes=(BlockSpec("lin", "linear", ("x",), 4, 4),),
            output_node="lin",
        )
        cand = ArchSpec(
            name="cand_rng",
            modalities=(ModalitySpec("x", 4),),
            nodes=(BlockSpec("lin", "linear", ("x",), 4, 4),),
            output_node="lin",
        )
        ctrl = ArchSpec(
            name="ctrl_rng",
            modalities=(ModalitySpec("x", 4),),
            nodes=(BlockSpec("lin", "linear", ("x",), 4, 4),),
            output_node="lin",
        )

        # Out-of-range scores with small pairwise diff (0.5 <= 1.0) MUST be rejected
        with pytest.raises(ArchError) as exc_hi:
            run_architecture_shootout(
                base,
                cand,
                lambda s: [100.5, 100.5, 100.5] if s.name == "cand_rng" else [100.0, 100.0, 100.0],
                random_control_spec=ctrl,
                score_low=0.0,
                score_high=1.0,
            )
        assert exc_hi.value.code == "arch.invalid"

        # Below score_low on random_control also rejected
        with pytest.raises(ArchError) as exc_lo:
            run_architecture_shootout(
                base,
                cand,
                lambda s: [-0.5, 0.5, 0.5] if s.name == "ctrl_rng" else [0.5, 0.5, 0.5],
                random_control_spec=ctrl,
                score_low=0.0,
                score_high=1.0,
            )
        assert exc_lo.value.code == "arch.invalid"
