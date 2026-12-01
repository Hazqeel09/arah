"""Tests for ``arah.tgt.schedule`` (exact DAG live-buffer pebbling & step-aware precision)."""

from __future__ import annotations

import itertools

import pytest

from arah._canonical import canonical_digest
from arah.claim.two_layer import hybrid_precision_drift
from arah.errors import TargetError
from arah.tgt import (
    DTYPE_UNIT_ROUNDOFF,
    DAGNode,
    DAGScheduleResult,
    StepPrecisionSchedule,
    StepPrecisionSpec,
    get_target_preset,
    minimum_live_buffer_schedule,
    plan_step_aware_precision,
)


def _brute_force_register_possible(
    seeds: tuple[str, ...],
    rules: dict[str, tuple[str, str]],
    keep: tuple[str, ...],
    slots: int,
) -> bool:
    """Reference brute-force pebbling oracle from ``test_registers.py``."""
    if slots < len(seeds):
        return False
    states: set[tuple[tuple[str | None, ...], frozenset[str]]] = {
        (tuple(seeds) + (None,) * (slots - len(seeds)), frozenset())
    }
    for _ in rules:
        next_states: set[tuple[tuple[str | None, ...], frozenset[str]]] = set()
        for cells, done in states:
            for out, (a, b) in rules.items():
                if out in done or a not in cells or b not in cells:
                    continue
                for i in range(slots):
                    next_states.add(((*cells[:i], out, *cells[i + 1 :]), done | {out}))
        states = next_states
    return any(set(keep) <= set(cells) for cells, _ in states)


class TestExactDAGLiveBufferSchedule:
    def test_matches_minimum_registers_canonical_cases(self) -> None:
        # Case 1: seeds=(2,3), rules={5:(2,3), 6:(2,3)} -> 3
        r1 = minimum_live_buffer_schedule(
            [DAGNode("5", ("2", "3"), 1), DAGNode("6", ("2", "3"), 1)],
            seed_inputs={"2": 1, "3": 1},
        )
        assert r1.peak_live_bytes == 3
        assert r1.exact_optimal is True

        # Case 2: seeds=(2,), rules={4:(2,2), 16:(4,4)} -> 1 (in-place overwrite)
        r2 = minimum_live_buffer_schedule(
            [DAGNode("4", ("2", "2"), 1), DAGNode("16", ("4", "4"), 1)],
            seed_inputs={"2": 1},
        )
        assert r2.peak_live_bytes == 1
        assert r2.execution_order == ("4", "16")
        assert r2.exact_optimal is True

        # Case 3: keep=(2, 4, 16) -> 3
        r3 = minimum_live_buffer_schedule(
            [DAGNode("4", ("2", "2"), 1), DAGNode("16", ("4", "4"), 1)],
            seed_inputs={"2": 1},
            keep_outputs=("2", "4", "16"),
        )
        assert r3.peak_live_bytes == 3
        assert r3.exact_optimal is True

        # Case 4: empty DAG -> 0
        r4 = minimum_live_buffer_schedule([], seed_inputs={})
        assert r4.peak_live_bytes == 0
        assert r4.execution_order == ()
        assert r4.exact_optimal is True

    def test_exhaustive_all_three_node_dags_match_register_oracle(self) -> None:
        """Exhaustively verify exact optimality against the brute-force register pebbling oracle."""
        seeds = ("0", "1")
        for ab, cd, ef in itertools.product(
            *(list(itertools.combinations_with_replacement(range(n), 2)) for n in (2, 3, 4))
        ):
            rules = {
                "2": (str(ab[0]), str(ab[1])),
                "3": (str(cd[0]), str(cd[1])),
                "4": (str(ef[0]), str(ef[1])),
            }
            nodes = [DAGNode(nid, ops, 1) for nid, ops in rules.items()]
            for keep in ((), ("0",), ("2", "4")):
                res = minimum_live_buffer_schedule(
                    nodes,
                    seed_inputs={"0": 1, "1": 1},
                    keep_outputs=keep,
                )
                assert res.exact_optimal is True
                assert _brute_force_register_possible(seeds, rules, keep, res.peak_live_bytes)
                assert not _brute_force_register_possible(
                    seeds, rules, keep, res.peak_live_bytes - 1
                )

    def test_weighted_dag_beats_bad_baseline_order_and_saves_bytes(self) -> None:
        """Two parallel branches: interleaved execution peaks at 100B vs optimal 51B."""
        #   x (1B) -> a1 (50B) -> a2 (1B)
        #   x (1B) -> b1 (50B) -> b2 (1B)
        #   out (1B) consumes (a2, b2)
        # Interleaved order [a1, b1, a2, b2, out]: a1(50) + b1(50) = 100B peak.
        # Optimal order [a1, a2, b1, b2, out]: a1(50)+x(1)=51B, b1(50)+a2(1)=51B -> 51B peak.
        nodes_bad_order = [
            DAGNode("a1", ("x",), 50),
            DAGNode("b1", ("x",), 50),
            DAGNode("a2", ("a1",), 1),
            DAGNode("b2", ("b1",), 1),
            DAGNode("out", ("a2", "b2"), 1),
        ]
        res = minimum_live_buffer_schedule(
            nodes_bad_order,
            seed_inputs={"x": 1},
            keep_outputs=("out",),
            vram_budget_bytes=60,
        )
        assert res.exact_optimal is True
        assert res.baseline_order_peak_bytes == 100
        assert res.peak_live_bytes == 51
        assert res.bytes_saved == 49
        assert res.fits_vram is True
        assert res.lower_bound_bytes <= res.peak_live_bytes

        # Tighter VRAM budget marks fits_vram=False
        res_tight = minimum_live_buffer_schedule(
            nodes_bad_order,
            seed_inputs={"x": 1},
            keep_outputs=("out",),
            vram_budget_bytes=40,
        )
        assert res_tight.fits_vram is False

        # Round-trip JSON + canonical digest
        assert DAGScheduleResult.from_json(res.to_json()) == res
        assert canonical_digest(res.to_json()) == res.canonical_digest()

    def test_large_dag_uses_heuristic_with_certified_lower_bound(self) -> None:
        # 24 internal nodes (> 18 threshold): two parallel chains of 12 nodes joined at end
        nodes: list[DAGNode] = []
        # Interleave two chains in input order so baseline is suboptimal
        prev_a = "seed"
        prev_b = "seed"
        for i in range(11):
            na = f"a_{i}"
            nb = f"b_{i}"
            nodes.append(DAGNode(na, (prev_a,), 100))
            nodes.append(DAGNode(nb, (prev_b,), 100))
            prev_a = na
            prev_b = nb
        nodes.append(DAGNode("a_end", (prev_a,), 10))
        nodes.append(DAGNode("b_end", (prev_b,), 10))
        nodes.append(DAGNode("join", ("a_end", "b_end"), 10))
        assert len(nodes) == 25

        res = minimum_live_buffer_schedule(
            nodes,
            seed_inputs={"seed": 10},
            keep_outputs=("join",),
        )
        assert res.exact_optimal is False
        assert len(res.execution_order) == 25
        assert res.lower_bound_bytes <= res.peak_live_bytes
        assert res.peak_live_bytes <= res.baseline_order_peak_bytes
        assert res.bytes_saved >= 0
        # Interleaved baseline has both a_i (100B) and b_i (100B) live -> 200B;
        # finishing one chain first reduces peak to ~110B!
        assert res.baseline_order_peak_bytes >= 200
        assert res.peak_live_bytes < res.baseline_order_peak_bytes

    def test_cycle_and_missing_input_detection(self) -> None:
        # 2-node cycle -> tgt.cycle
        with pytest.raises(TargetError) as exc_cycle:
            minimum_live_buffer_schedule(
                [DAGNode("a", ("x", "b"), 4), DAGNode("b", ("x", "a"), 4)],
                seed_inputs={"x": 4},
            )
        assert exc_cycle.value.code == "tgt.cycle"

        # Self-loop -> tgt.cycle
        with pytest.raises(TargetError) as exc_self:
            minimum_live_buffer_schedule(
                [DAGNode("a", ("a",), 4)],
                seed_inputs={},
            )
        assert exc_self.value.code == "tgt.cycle"

        # Missing input -> tgt.missing_input
        with pytest.raises(TargetError) as exc_missing:
            minimum_live_buffer_schedule(
                [DAGNode("a", ("x", "ghost"), 4)],
                seed_inputs={"x": 4},
            )
        assert exc_missing.value.code == "tgt.missing_input"

        # Missing keep_output -> tgt.missing_input
        with pytest.raises(TargetError) as exc_keep:
            minimum_live_buffer_schedule(
                [DAGNode("a", ("x",), 4)],
                seed_inputs={"x": 4},
                keep_outputs=("does_not_exist",),
            )
        assert exc_keep.value.code == "tgt.missing_input"

    def test_dag_strict_validation_errors(self) -> None:
        with pytest.raises(TargetError):
            DAGNode("", ("x",), 4)
        with pytest.raises(TargetError):
            DAGNode("a", ("x",), -1)
        with pytest.raises(TargetError):
            DAGNode("a", ("x",), True)
        with pytest.raises(TargetError):
            DAGNode("a", ("",), 4)
        # Duplicate node_id
        with pytest.raises(TargetError):
            minimum_live_buffer_schedule(
                [DAGNode("a", ("x",), 4), DAGNode("a", ("x",), 4)],
                seed_inputs={"x": 4},
            )
        # Seed overlaps node_id
        with pytest.raises(TargetError):
            minimum_live_buffer_schedule(
                [DAGNode("x", (), 4)],
                seed_inputs={"x": 4},
            )
        # Invalid seed size
        with pytest.raises(TargetError):
            minimum_live_buffer_schedule([], seed_inputs={"x": True})
        with pytest.raises(TargetError):
            minimum_live_buffer_schedule([], seed_inputs={"x": -5})
        # Invalid vram_budget_bytes
        with pytest.raises(TargetError):
            minimum_live_buffer_schedule([], seed_inputs={}, vram_budget_bytes=-1)
        with pytest.raises(TargetError):
            minimum_live_buffer_schedule([], seed_inputs={}, vram_budget_bytes=True)


class TestStepAwareMixedPrecision:
    def test_finds_exact_tail_promotion_boundary(self) -> None:
        # 8 steps with L=1.0, M=1.0, eps_1=0.0, bf16 (u=2^-8) -> fp32 (u=2^-24).
        # With k fast steps and (8-k) precise steps:
        # drift(k) = k * 2^-8 + (8 - k) * 2^-24
        # Set max_allowed_drift = 5.5 * 2^-8 -> k_switch MUST be 5!
        n_steps = 8
        u_bf16 = DTYPE_UNIT_ROUNDOFF["bf16"]
        u_fp32 = DTYPE_UNIT_ROUNDOFF["fp32"]
        spec = StepPrecisionSpec(
            step_lipschitz=(1.0,) * n_steps,
            step_magnitudes=(1.0,) * n_steps,
            stage1_err=0.0,
            max_allowed_drift=5.5 * u_bf16,
            fast_dtype="bf16",
            precise_dtype="fp32",
        )
        target = get_target_preset("rtx_5060_8gb_16gb_ram")
        sched = plan_step_aware_precision(spec, target=target)

        assert isinstance(sched, StepPrecisionSchedule)
        assert sched.feasible is True
        assert sched.k_switch == 5
        assert sched.fast_steps == 5
        assert sched.precise_steps == 3
        assert sched.step_dtypes == ("bf16",) * 5 + ("fp32",) * 3
        assert sched.certified_drift <= spec.max_allowed_drift

        # Cross-check exact hybrid_precision_drift matches
        stage1 = hybrid_precision_drift(0.0, (1.0,) * 5, (1.0,) * 5, u_bf16)
        expected_drift = hybrid_precision_drift(stage1, (1.0,) * 3, (1.0,) * 3, u_fp32)
        assert sched.certified_drift == expected_drift

        # Check k_switch + 1 genuinely exceeds max_allowed_drift
        stage1_next = hybrid_precision_drift(0.0, (1.0,) * 6, (1.0,) * 6, u_bf16)
        next_drift = hybrid_precision_drift(stage1_next, (1.0,) * 2, (1.0,) * 2, u_fp32)
        assert next_drift > spec.max_allowed_drift

        # Speedup > 1 and VRAM ratio < 1
        assert sched.estimated_speedup > 1.0
        assert 0.0 < sched.estimated_vram_ratio < 1.0

        # Round-trip JSON + canonical digest
        assert StepPrecisionSpec.from_json(spec.to_json()) == spec
        assert StepPrecisionSchedule.from_json(sched.to_json()) == sched
        assert canonical_digest(sched.to_json()) == sched.canonical_digest()

    def test_all_fast_when_budget_allows_and_all_precise_when_tight(self) -> None:
        # Loose budget -> all fast (k_switch == n_steps)
        spec_loose = StepPrecisionSpec(
            step_lipschitz=(0.9, 0.9, 0.9, 0.9),
            step_magnitudes=(1.0, 1.0, 1.0, 1.0),
            stage1_err=1e-6,
            max_allowed_drift=1.0,
            fast_dtype="int8",
            precise_dtype="fp32",
        )
        sched_loose = plan_step_aware_precision(spec_loose)
        assert sched_loose.feasible is True
        assert sched_loose.k_switch == 4
        assert sched_loose.step_dtypes == ("int8",) * 4
        assert sched_loose.estimated_speedup > 1.0

        # Tight budget (only fp32 passes) -> k_switch == 0
        spec_tight = StepPrecisionSpec(
            step_lipschitz=(1.0, 1.0, 1.0),
            step_magnitudes=(1.0, 1.0, 1.0),
            stage1_err=0.0,
            max_allowed_drift=1e-5,
            fast_dtype="int4",
            precise_dtype="fp32",
        )
        sched_tight = plan_step_aware_precision(spec_tight)
        assert sched_tight.feasible is True
        assert sched_tight.k_switch == 0
        assert sched_tight.step_dtypes == ("fp32",) * 3
        assert sched_tight.estimated_speedup == 1.0

        # Impossible budget -> feasible=False, k_switch=0
        spec_impossible = StepPrecisionSpec(
            step_lipschitz=(1.0, 1.0),
            step_magnitudes=(1.0, 1.0),
            stage1_err=1e-3,
            max_allowed_drift=1e-6,
            fast_dtype="bf16",
            precise_dtype="fp32",
        )
        sched_imp = plan_step_aware_precision(spec_impossible)
        assert sched_imp.feasible is False
        assert sched_imp.k_switch == 0
        assert sched_imp.certified_drift > spec_impossible.max_allowed_drift

    def test_step_precision_strict_validation(self) -> None:
        # Empty steps
        with pytest.raises(TargetError):
            StepPrecisionSpec((), (), 0.0, 1.0)
        # Mismatched lengths
        with pytest.raises(TargetError):
            StepPrecisionSpec((1.0, 1.0), (1.0,), 0.0, 1.0)
        # Bad numeric values
        for bad in (True, -1.0, float("nan"), float("inf"), 1 + 2j, 10**400):
            with pytest.raises(TargetError):
                StepPrecisionSpec((bad,), (1.0,), 0.0, 1.0)  # type: ignore[arg-type]
            with pytest.raises(TargetError):
                StepPrecisionSpec((1.0,), (bad,), 0.0, 1.0)  # type: ignore[arg-type]
            with pytest.raises(TargetError):
                StepPrecisionSpec((1.0,), (1.0,), bad, 1.0)  # type: ignore[arg-type]
            with pytest.raises(TargetError):
                StepPrecisionSpec((1.0,), (1.0,), 0.0, bad)  # type: ignore[arg-type]
        # Unknown dtypes
        with pytest.raises(TargetError):
            StepPrecisionSpec((1.0,), (1.0,), 0.0, 1.0, fast_dtype="bad")
        with pytest.raises(TargetError):
            StepPrecisionSpec((1.0,), (1.0,), 0.0, 1.0, precise_dtype="bad")
        # fast_dtype more precise than precise_dtype
        with pytest.raises(TargetError):
            StepPrecisionSpec((1.0,), (1.0,), 0.0, 1.0, fast_dtype="fp32", precise_dtype="bf16")
        # Bad spec/target passed to planner
        with pytest.raises(TargetError):
            plan_step_aware_precision("not_a_spec")  # type: ignore[arg-type]
        valid = StepPrecisionSpec((1.0,), (1.0,), 0.0, 1.0)
        with pytest.raises(TargetError):
            plan_step_aware_precision(valid, target="not_a_target")  # type: ignore[arg-type]

    def test_large_step_horizon_binary_search_exactness(self) -> None:
        # 300 steps (> 256 triggers binary search branch)
        n_steps = 300
        u_bf16 = DTYPE_UNIT_ROUNDOFF["bf16"]
        spec = StepPrecisionSpec(
            step_lipschitz=(1.0,) * n_steps,
            step_magnitudes=(1.0,) * n_steps,
            stage1_err=0.0,
            max_allowed_drift=123.5 * u_bf16,
            fast_dtype="bf16",
            precise_dtype="fp32",
        )
        sched = plan_step_aware_precision(spec)
        assert sched.feasible is True
        assert sched.k_switch == 123
        assert sched.certified_drift <= spec.max_allowed_drift

    def test_dag_exact_18_node_boundary_and_target_budget(self) -> None:
        # 18-node chain -> exact_optimal=True; 19-node chain -> exact_optimal=False
        nodes_18 = [DAGNode("n0", ("seed",), 16)] + [
            DAGNode(f"n{i}", (f"n{i - 1}",), 16) for i in range(1, 18)
        ]
        target = get_target_preset("edge_cpu_4gb")
        res_18 = minimum_live_buffer_schedule(
            nodes_18, seed_inputs={"seed": 16}, keep_outputs=("n17",), target=target
        )
        assert res_18.exact_optimal is True
        assert res_18.peak_live_bytes == 16
        assert res_18.fits_vram is True
        assert res_18.vram_budget_bytes == target.vram_bytes

        nodes_19 = [*nodes_18, DAGNode("n18", ("n17",), 16)]
        res_19 = minimum_live_buffer_schedule(
            nodes_19, seed_inputs={"seed": 16}, keep_outputs=("n18",), target=target
        )
        assert res_19.exact_optimal is False
        assert res_19.peak_live_bytes == 16
        assert res_19.lower_bound_bytes == 16

        # Passing both target and vram_budget_bytes raises TargetError
        with pytest.raises(TargetError):
            minimum_live_buffer_schedule([], seed_inputs={}, vram_budget_bytes=100, target=target)
