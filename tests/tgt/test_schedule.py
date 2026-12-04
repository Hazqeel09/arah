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

    def test_step_precision_no_double_rounding_nonmonotonicity_reproducer(self) -> None:
        # Reproducer: n=300, lips=(1/3,)*300, mags=(1.0,)*10 + (0.0,)*289 + (1e-139,).
        # Weights w_10..w_298 are 0, so exact_drift(10)==...==exact_drift(299) < exact_drift(300).
        # Setting max_allowed_drift strictly between drift(299) and drift(300) (and also at exact
        # drift(299)) must return k_switch == 299 without double-rounding non-monotonicity.
        from fractions import Fraction

        from arah.tgt.roofline import _fraction_round_up

        n = 300
        lips = (1.0 / 3.0,) * n
        mags = (1.0,) * 10 + (0.0,) * 289 + (1e-139,)
        u_bf16 = DTYPE_UNIT_ROUNDOFF["bf16"]
        u_fp32 = DTYPE_UNIT_ROUNDOFF["fp32"]

        all_prec = hybrid_precision_drift(0.0, lips, mags, u_fp32)
        all_fast = hybrid_precision_drift(0.0, lips, mags, u_bf16)

        # Compute exact drift at k=299 in exact rational arithmetic
        suffix_prod = Fraction(1)
        w_sum_fast = Fraction(0)
        w_last = Fraction(0)
        for s in range(n - 1, -1, -1):
            w_s = Fraction(mags[s]) * suffix_prod
            if s < 299:
                w_sum_fast += w_s
            else:
                w_last += w_s
            suffix_prod *= Fraction(lips[s])
        exact_drift_299 = _fraction_round_up(
            Fraction(u_bf16) * w_sum_fast + Fraction(u_fp32) * w_last,
            "drift_299",
        )
        assert all_prec < exact_drift_299 < all_fast

        for max_drift in (exact_drift_299, 0.5 * (exact_drift_299 + all_fast)):
            spec = StepPrecisionSpec(
                step_lipschitz=lips,
                step_magnitudes=mags,
                stage1_err=0.0,
                max_allowed_drift=max_drift,
                fast_dtype="bf16",
                precise_dtype="fp32",
            )
            sched = plan_step_aware_precision(spec)
            assert sched.feasible is True
            assert sched.k_switch == 299
            assert sched.all_precise_drift == all_prec
            assert sched.all_fast_drift == all_fast
            assert sched.certified_drift == exact_drift_299
            assert sched.certified_drift <= spec.max_allowed_drift
            assert sched.all_precise_drift <= sched.certified_drift <= sched.all_fast_drift

    def test_step_precision_no_false_intermediate_overflow_reproducer(self) -> None:
        # Steps 0..1 expand by 1e400, steps 2..3 contract by 1e-400 back to O(1).
        # Exact single-pass rational suffix weights never suffer false intermediate overflow.
        spec = StepPrecisionSpec(
            step_lipschitz=(1e200, 1e200, 1e-200, 1e-200),
            step_magnitudes=(1.0, 1.0, 1e205, 1.0),
            stage1_err=1.0,
            max_allowed_drift=100.0,
            fast_dtype="bf16",
            precise_dtype="fp32",
        )
        sched = plan_step_aware_precision(spec)
        assert sched.feasible is True
        assert sched.k_switch == 2
        assert sched.certified_drift <= 100.0
        assert sched.all_precise_drift == hybrid_precision_drift(
            1.0, spec.step_lipschitz, spec.step_magnitudes, spec.resolved_precise_u()
        )
        assert sched.all_fast_drift == hybrid_precision_drift(
            1.0, spec.step_lipschitz, spec.step_magnitudes, spec.resolved_fast_u()
        )

    def test_step_precision_schedule_validates_step_dtypes_direct_and_from_json(self) -> None:
        base = {
            "n_steps": 3,
            "k_switch": 2,
            "fast_steps": 2,
            "precise_steps": 1,
            "fast_dtype": "bf16",
            "precise_dtype": "fp32",
            "step_dtypes": ["bf16", "bf16", "fp32"],
            "certified_drift": 0.01,
            "all_fast_drift": 0.02,
            "all_precise_drift": 0.001,
            "max_allowed_drift": 0.05,
            "feasible": True,
            "estimated_speedup": 1.5,
            "estimated_vram_ratio": 0.75,
        }
        assert StepPrecisionSchedule.from_json(base).step_dtypes == ("bf16", "bf16", "fp32")

        bad_step_dtypes_cases: list[list[object]] = [
            ["fp32", "bf16", "bf16"],  # wrong order
            ["bf16", "fp32", "fp32"],  # inconsistent with fast_steps=2
            ["int8", "bf16", "fp32"],  # unknown / mismatched dtype
            ["", "bf16", "fp32"],  # empty string
            ["\ud800", "bf16", "fp32"],  # lone surrogate
            [123, "bf16", "fp32"],  # non-str element
            [None, "bf16", "fp32"],  # None element
        ]
        for bad in bad_step_dtypes_cases:
            payload = dict(base, step_dtypes=bad)
            with pytest.raises(TargetError) as exc_json:
                StepPrecisionSchedule.from_json(payload)
            assert exc_json.value.code == "tgt.invalid"

            with pytest.raises(TargetError) as exc_direct:
                StepPrecisionSchedule(
                    n_steps=3,
                    k_switch=2,
                    fast_steps=2,
                    precise_steps=1,
                    fast_dtype="bf16",
                    precise_dtype="fp32",
                    step_dtypes=tuple(bad),  # type: ignore[arg-type]
                    certified_drift=0.01,
                    all_fast_drift=0.02,
                    all_precise_drift=0.001,
                    max_allowed_drift=0.05,
                    feasible=True,
                    estimated_speedup=1.5,
                    estimated_vram_ratio=0.75,
                )
            assert exc_direct.value.code == "tgt.invalid"

    def test_step_precision_extreme_target_accel_overflow_and_underflow_clamp(self) -> None:
        from arah.tgt import TargetProfile

        spec = StepPrecisionSpec((1.0, 1.0), (1.0, 1.0), 0.0, 1.0, "bf16", "fp32")
        overflow_target = TargetProfile(
            name="extreme_fast",
            peak_flops_fp32=1e-300,
            peak_flops_bf16=1e300,
            peak_flops_int8=1e300,
            memory_bandwidth_bytes_s=1e9,
            pcie_bandwidth_bytes_s=1e8,
            vram_bytes=1024,
            host_ram_bytes=2048,
            native_dtypes=("fp32", "bf16"),
        )
        with pytest.raises(TargetError) as exc:
            plan_step_aware_precision(spec, target=overflow_target)
        assert exc.value.code == "tgt.overflow"

        # Opposite extreme: raw_accel = 1e-600 < 1 -> cleanly clamped to 1.0 without underflow
        slow_fast_target = TargetProfile(
            name="inverted_peaks",
            peak_flops_fp32=1e300,
            peak_flops_bf16=1e-300,
            peak_flops_int8=1e-300,
            memory_bandwidth_bytes_s=1e9,
            pcie_bandwidth_bytes_s=1e8,
            vram_bytes=1024,
            host_ram_bytes=2048,
            native_dtypes=("fp32", "bf16"),
        )
        sched = plan_step_aware_precision(spec, target=slow_fast_target)
        assert sched.estimated_speedup == 1.0

    def test_lone_utf16_surrogates_rejected_in_dag_types(self) -> None:
        surrogate = "\ud800"
        with pytest.raises(TargetError) as exc1:
            DAGNode(surrogate, ("x",), 4)
        assert exc1.value.code == "tgt.invalid"

        with pytest.raises(TargetError) as exc2:
            DAGNode("a", (surrogate,), 4)
        assert exc2.value.code == "tgt.invalid"

        with pytest.raises(TargetError) as exc3:
            DAGScheduleResult(
                execution_order=(surrogate,),
                peak_live_bytes=4,
                peak_live_tensors=("a",),
                baseline_order_peak_bytes=4,
                bytes_saved=0,
                lower_bound_bytes=4,
                exact_optimal=True,
                fits_vram=True,
            )
        assert exc3.value.code == "tgt.invalid"

        with pytest.raises(TargetError) as exc4:
            DAGScheduleResult(
                execution_order=("a",),
                peak_live_bytes=4,
                peak_live_tensors=(surrogate,),
                baseline_order_peak_bytes=4,
                bytes_saved=0,
                lower_bound_bytes=4,
                exact_optimal=True,
                fits_vram=True,
            )
        assert exc4.value.code == "tgt.invalid"

        with pytest.raises(TargetError) as exc5:
            minimum_live_buffer_schedule([], seed_inputs={surrogate: 4})
        assert exc5.value.code == "tgt.invalid"

    def test_sethi_ullman_heuristic_pairs_sorted_costs_with_matching_sizes(self) -> None:
        from arah.tgt.schedule import _sethi_ullman_order

        # Build a DAG where X and Y become ready simultaneously with identical reclaim=0,
        # write_live, and height=0, so -su_cost is the sole tie-breaker:
        #   p_d0(160) -> d0(100)  [su=160, size=100]
        #   p_e0(210) -> e0(20)   [su=210, size=20]
        #   p_s(215)  -> shared(10) [su=215, size=10]
        #   X depends on (d0, shared), size=10:
        #     correct pairing [(215, 10), (160, 100)] -> su_cost(X) = max(10, 215, 170) = 215
        #     (unsorted-size bug would give max(10, 215, 160 + 100) = 260)
        #   Y depends on (e0, shared), size=10:
        #     correct pairing [(215, 10), (210, 20)]  -> su_cost(Y) = max(10, 215, 220) = 220
        # Therefore correct Sethi-Ullman order MUST schedule Y before X (220 > 215).
        # Indices: 0=p_d0, 1=d0, 2=p_e0, 3=e0, 4=p_s, 5=shared, 6=X, 7=Y (n_seeds=0)
        sizes = (160, 100, 210, 20, 215, 10, 10, 10)
        dep_nodes = ((), (0,), (), (2,), (), (4,), (1, 5), (3, 5))
        unique_inputs = dep_nodes
        node_children = ((1,), (6,), (3,), (7,), (5,), (6, 7), (), ())
        consumer_counts = (1, 1, 1, 1, 1, 2, 0, 0)
        # Pin d0, e0, shared so X and Y both have reclaimed=0 and identical write_live
        pinned_flags = (False, True, False, True, False, True, False, False)
        kahn_order = (0, 1, 2, 3, 4, 5, 6, 7)

        order = _sethi_ullman_order(
            n_nodes=8,
            n_seeds=0,
            sizes=sizes,
            unique_inputs=unique_inputs,
            dep_nodes=dep_nodes,
            node_children=node_children,
            consumer_counts=consumer_counts,
            pinned_flags=pinned_flags,
            kahn_order=kahn_order,
        )
        assert order.index(7) < order.index(6)


class TestRealtimeAnytimeSchedule:
    def test_lockstep_lag_sandwich_exact_fractional_zero_and_non_dyadic(self) -> None:
        import json
        import math

        from arah.tgt.schedule import AnytimeLockstepReport, realtime_anytime_schedule

        # Fractional pipeline (vision + bridge + lqr + pocs) under 10 ms tick
        rep = realtime_anytime_schedule(
            10.0,
            sensor_latency_ms=1.2,
            actuator_latency_ms=0.8,
            stage_compute_ms={"vision": 4.2, "bridge": 0.3, "lqr": 0.2, "pocs": 0.5},
            episode_budget_ms=20.0,
            score_lipschitz_L=0.5,
            score_clamp_min=-1.0,
            score_clamp_max=1.0,
        )
        assert isinstance(rep, AnytimeLockstepReport)
        assert rep.compute_latency_ms == pytest.approx(5.2, abs=1e-12)
        assert rep.raw_latency_ms == pytest.approx(7.2, abs=1e-12)
        assert rep.tick_periods_required == 1
        assert rep.lockstep_latency_ms == pytest.approx(10.0, abs=1e-12)
        assert rep.tick_quantization_lag_ms == pytest.approx(2.8, abs=1e-12)
        assert rep.lag_sandwich_holds is True
        assert (
            rep.raw_latency_ms <= rep.lockstep_latency_ms < rep.raw_latency_ms + rep.tick_period_ms
        )
        assert rep.deadline_met is True
        assert rep.slack_ms == pytest.approx(2.8, abs=1e-12)
        assert rep.overrun_ms == 0.0
        assert rep.available_deliberation_ms == pytest.approx(2.8, abs=1e-12)
        assert rep.allocation_conservation_error_ms is not None
        assert rep.allocation_conservation_error_ms <= 1e-14
        assert math.fsum(rep.stage_time_allocations.values()) == pytest.approx(20.0, abs=1e-12)
        assert rep.clamped_lipschitz_bound == 0.5
        assert rep.max_score_oscillation_bound == pytest.approx(2.0, abs=1e-12)
        assert rep.lipschitz_stability_holds is True
        assert json.dumps(rep.to_json(), allow_nan=False)
        assert rep.digest == rep.canonical_digest()

        # Non-dyadic exact multiple: 0.1 + 0.2 == 3 * 0.1 (must NOT overshoot to 4 ticks!)
        rep_nd = realtime_anytime_schedule(
            0.1,
            sensor_latency_ms=0.1,
            stage_compute_ms={"ctrl": 0.2},
        )
        assert rep_nd.tick_periods_required == 3
        assert rep_nd.tick_quantization_lag_ms == 0.0
        assert rep_nd.lag_sandwich_holds is True
        assert rep_nd.deadline_met is False
        assert rep_nd.overrun_ms == pytest.approx(0.2, abs=1e-15)
        assert rep_nd.available_deliberation_ms == 0.0

        # Zero latency -> 0 ticks, full tick available for deliberation
        rep_zero = realtime_anytime_schedule(5.0)
        assert rep_zero.raw_latency_ms == 0.0
        assert rep_zero.tick_periods_required == 0
        assert rep_zero.lockstep_latency_ms == 0.0
        assert rep_zero.lag_sandwich_holds is True
        assert rep_zero.available_deliberation_ms == 5.0

    def test_zilberstein_exponential_optimality_matches_dense_grid_search(self) -> None:
        import math

        from arah.tgt.schedule import realtime_anytime_schedule

        # Interior optimum: t* = (1 / 0.2) * ln(0.2 * 0.8 / 0.02) = 5 * ln(8) ≈ 10.3972 ms
        rep = realtime_anytime_schedule(
            20.0,
            sensor_latency_ms=2.0,
            quality_asymptote=1.0,
            quality_floor=0.2,
            quality_rate_per_ms=0.2,
            time_cost_per_ms=0.02,
        )
        expected_t = (1.0 / 0.2) * math.log((0.2 * 0.8) / 0.02)
        assert rep.anytime_profile_kind == "exponential"
        assert rep.unconstrained_optimal_stop_ms == pytest.approx(expected_t, rel=1e-12)
        assert rep.optimal_stop_ms == pytest.approx(expected_t, rel=1e-12)
        assert rep.zilberstein_optimality_holds is True

        # Dense 2,000-point grid verification over [0, available_deliberation_ms]
        t_max = rep.available_deliberation_ms
        for i in range(2001):
            t = t_max * (i / 2000.0)
            q_t = 1.0 - 0.8 * math.exp(-0.2 * t)
            u_t = q_t - 0.02 * t
            assert rep.optimal_utility >= u_t - 1e-12

        # Boundary clamp when unconstrained optimum exceeds available deliberation
        rep_clamped = realtime_anytime_schedule(
            6.0,
            sensor_latency_ms=1.0,
            quality_asymptote=1.0,
            quality_floor=0.2,
            quality_rate_per_ms=0.2,
            time_cost_per_ms=0.02,
        )
        assert rep_clamped.optimal_stop_ms == pytest.approx(5.0, rel=1e-12)
        assert rep_clamped.unconstrained_optimal_stop_ms is not None
        assert rep_clamped.unconstrained_optimal_stop_ms > 5.0

        # Zero time cost -> spends full available budget
        rep_free = realtime_anytime_schedule(
            8.0,
            sensor_latency_ms=2.0,
            time_cost_per_ms=0.0,
        )
        assert rep_free.unconstrained_optimal_stop_ms is None
        assert rep_free.optimal_stop_ms == pytest.approx(6.0, abs=1e-12)

        # High time cost (lam * dq <= c) -> stops immediately at t* = 0
        rep_costly = realtime_anytime_schedule(
            10.0,
            quality_asymptote=1.0,
            quality_floor=0.0,
            quality_rate_per_ms=0.1,
            time_cost_per_ms=0.5,
        )
        assert rep_costly.unconstrained_optimal_stop_ms == 0.0
        assert rep_costly.optimal_stop_ms == 0.0
        assert rep_costly.optimal_utility == 0.0

        # Zero quality span -> t* = 0
        rep_flat = realtime_anytime_schedule(
            10.0, quality_asymptote=0.5, quality_floor=0.5, time_cost_per_ms=0.01
        )
        assert rep_flat.optimal_stop_ms == 0.0
        assert rep_flat.optimal_quality == 0.5

    def test_zilberstein_piecewise_linear_curve_and_interpolated_boundary(self) -> None:
        from arah.tgt.schedule import realtime_anytime_schedule

        curve = [(0.0, 0.1), (2.0, 0.7), (5.0, 0.9), (10.0, 0.95)]
        # With c = 0.05: U(0)=0.1, U(2)=0.6, U(5)=0.65 (global max!), U(10)=0.45
        rep = realtime_anytime_schedule(
            10.0,
            anytime_quality_curve=curve,
            time_cost_per_ms=0.05,
        )
        assert rep.anytime_profile_kind == "piecewise_linear"
        assert rep.unconstrained_optimal_stop_ms == pytest.approx(5.0, abs=1e-12)
        assert rep.optimal_stop_ms == pytest.approx(5.0, abs=1e-12)
        assert rep.optimal_quality == pytest.approx(0.9, abs=1e-12)
        assert rep.optimal_utility == pytest.approx(0.65, abs=1e-12)
        assert rep.zilberstein_optimality_holds is True

        # Cut deadline so available deliberation is 3.5 ms (strictly between 2.0 and 5.0):
        # Slope on [2, 5] is 0.2/3 ≈ 0.0667 > c = 0.05 -> optimum attained at boundary 3.5!
        # q(3.5) = 0.7 + 0.5 * (0.9 - 0.7) = 0.8, U(3.5) = 0.8 - 0.05 * 3.5 = 0.625 > U(2)=0.6
        rep_cut = realtime_anytime_schedule(
            10.0,
            deadline_ms=3.5,
            anytime_quality_curve=curve,
            time_cost_per_ms=0.05,
        )
        assert rep_cut.optimal_stop_ms == pytest.approx(3.5, abs=1e-12)
        assert rep_cut.optimal_quality == pytest.approx(0.8, abs=1e-12)
        assert rep_cut.optimal_utility == pytest.approx(0.625, abs=1e-12)

    def test_proportional_allocation_lipschitz_extreme_scales_and_errors(self) -> None:
        import json

        from arah.tgt.schedule import realtime_anytime_schedule

        # Custom stage weights + constant clamping box (L_clamped == 0)
        rep_box = realtime_anytime_schedule(
            10.0,
            episode_budget_ms=100.0,
            stage_weights={"a": 0.1, "b": 0.2, "c": 0.3},
            score_lipschitz_L=2.5,
            score_clamp_min=1.0,
            score_clamp_max=1.0,
        )
        assert rep_box.stage_time_allocations["a"] == pytest.approx(100.0 / 6.0, rel=1e-14)
        assert rep_box.stage_time_allocations["b"] == pytest.approx(200.0 / 6.0, rel=1e-14)
        assert rep_box.stage_time_allocations["c"] == pytest.approx(300.0 / 6.0, rel=1e-14)
        assert rep_box.allocation_conservation_error_ms is not None
        assert rep_box.allocation_conservation_error_ms <= 1e-12
        assert rep_box.clamped_lipschitz_bound == 0.0
        assert rep_box.max_score_oscillation_bound == 0.0

        # Extreme scales 1e-200 and 1e200 with zero RuntimeWarnings
        for scale in (1e-200, 1e200):
            rep_s = realtime_anytime_schedule(
                scale,
                sensor_latency_ms=0.25 * scale,
                stage_compute_ms={"s1": 0.5 * scale},
                quality_rate_per_ms=1.0 / scale,
                time_cost_per_ms=0.1 / scale,
                episode_budget_ms=scale,
                score_lipschitz_L=1.0,
                score_clamp_min=-2.0,
                score_clamp_max=2.0,
            )
            assert rep_s.lag_sandwich_holds is True
            assert rep_s.zilberstein_optimality_holds is True
            assert rep_s.lipschitz_stability_holds is True
            assert json.dumps(rep_s.to_json(), allow_nan=False)

        # Clamped box absorbs huge L_raw * L_lockstep = 1e400 cleanly without overflow!
        rep_clamped_huge = realtime_anytime_schedule(
            1e200,
            sensor_latency_ms=0.5e200,
            score_lipschitz_L=1e200,
            score_clamp_min=-1.0,
            score_clamp_max=1.0,
        )
        assert rep_clamped_huge.max_score_oscillation_bound == 2.0

        # Unclamped huge L_raw * L_lockstep raises explicit tgt.overflow
        with pytest.raises(TargetError) as exc_ov:
            realtime_anytime_schedule(1e200, sensor_latency_ms=0.5e200, score_lipschitz_L=1e200)
        assert exc_ov.value.code == "tgt.overflow"

        # Invalid arguments rejected cleanly with tgt.invalid
        for kwargs in (
            {"tick_period_ms": 0.0},
            {"tick_period_ms": -1.0},
            {"tick_period_ms": float("nan")},
            {"tick_period_ms": 10.0, "sensor_latency_ms": -0.1},
            {"tick_period_ms": 10.0, "quality_asymptote": 0.2, "quality_floor": 0.5},
            {"tick_period_ms": 10.0, "quality_rate_per_ms": 0.0},
            {"tick_period_ms": 10.0, "anytime_quality_curve": [(2.0, 0.5), (1.0, 0.8)]},
            {"tick_period_ms": 10.0, "anytime_quality_curve": [(1.0, 0.8), (2.0, 0.5)]},
            {"tick_period_ms": 10.0, "score_clamp_min": 1.0},
            {"tick_period_ms": 10.0, "score_clamp_min": 2.0, "score_clamp_max": 1.0},
            {"tick_period_ms": 10.0, "episode_budget_ms": 5.0, "stage_weights": {"a": 0.0}},
        ):
            with pytest.raises(TargetError) as exc_inv:
                realtime_anytime_schedule(**kwargs)  # type: ignore[arg-type]
            assert exc_inv.value.code == "tgt.invalid"

    def test_underflow_probe_overflow_and_wide_clamp_boundary_cases(self) -> None:
        import json
        import math

        from arah.tgt.schedule import realtime_anytime_schedule

        # 1. Underflow-to-zero in proportional stage allocations and tiny subnormal budget
        rep_w = realtime_anytime_schedule(
            10.0,
            episode_budget_ms=10.0,
            stage_weights={"tiny": 1e-200, "huge": 1e200},
        )
        assert rep_w.stage_time_allocations["tiny"] == 0.0
        assert rep_w.stage_time_allocations["huge"] == 10.0
        assert json.dumps(rep_w.to_json(), allow_nan=False)

        rep_sub = realtime_anytime_schedule(
            10.0,
            episode_budget_ms=5e-324,
            stage_weights={"a": 1.0, "b": 1.0},
        )
        assert rep_sub.stage_time_allocations["a"] == 0.0
        assert rep_sub.stage_time_allocations["b"] == 0.0
        assert json.dumps(rep_sub.to_json(), allow_nan=False)

        # 2. Underflow-to-zero in PWL interpolated quality and near-cancellation utility
        rep_pwl_q = realtime_anytime_schedule(
            10.0,
            deadline_ms=1e-200,
            anytime_quality_curve=[(0.0, 0.0), (1e200, 1e-200)],
            time_cost_per_ms=0.0,
        )
        assert rep_pwl_q.optimal_quality == 0.0
        assert rep_pwl_q.optimal_utility == 0.0
        assert json.dumps(rep_pwl_q.to_json(), allow_nan=False)

        rep_pwl_u = realtime_anytime_schedule(
            10.0,
            deadline_ms=1e-160,
            anytime_quality_curve=[(0.0, 0.0), (1e-160, 1e-320)],
            time_cost_per_ms=1e-160 * (1.0 - 1e-10),
        )
        assert rep_pwl_u.optimal_utility == 0.0
        assert json.dumps(rep_pwl_u.to_json(), allow_nan=False)

        # 3. Tiny positive oscillation product strictly upper-bounded without underflow error
        rep_osc_tiny = realtime_anytime_schedule(
            1e-200,
            sensor_latency_ms=1e-200,
            score_lipschitz_L=1e-200,
        )
        assert rep_osc_tiny.max_score_oscillation_bound is not None
        assert math.isfinite(rep_osc_tiny.max_score_oscillation_bound)
        assert rep_osc_tiny.max_score_oscillation_bound > 0.0
        assert rep_osc_tiny.lipschitz_stability_holds is True
        assert json.dumps(rep_osc_tiny.to_json(), allow_nan=False)

        # 4. Exponential Zilberstein probe overflow does not fail when optimum is finite
        rep_probe_zero = realtime_anytime_schedule(
            1e200,
            deadline_ms=1e200,
            quality_rate_per_ms=1.0,
            time_cost_per_ms=1e200,
        )
        assert rep_probe_zero.optimal_stop_ms == 0.0
        assert rep_probe_zero.optimal_utility == 0.0
        assert rep_probe_zero.zilberstein_optimality_holds is True
        assert json.dumps(rep_probe_zero.to_json(), allow_nan=False)

        rep_probe_int = realtime_anytime_schedule(
            1e200,
            deadline_ms=1e200,
            quality_asymptote=1e201,
            quality_rate_per_ms=1.0,
            time_cost_per_ms=1e200,
        )
        assert rep_probe_int.optimal_stop_ms == pytest.approx(math.log(10.0), rel=1e-12)
        assert math.isfinite(rep_probe_int.optimal_utility)
        assert rep_probe_int.zilberstein_optimality_holds is True
        assert json.dumps(rep_probe_int.to_json(), allow_nan=False)

        # 5. Wide clamp interval [-1e308, 1e308] does not spuriously overflow when L * L_lockstep
        # is finite, while score_lipschitz_L=None still reports explicit tgt.overflow
        rep_wide = realtime_anytime_schedule(
            1.0,
            sensor_latency_ms=1.0,
            score_lipschitz_L=1.0,
            score_clamp_min=-1e308,
            score_clamp_max=1e308,
        )
        assert rep_wide.max_score_oscillation_bound == 1.0
        assert rep_wide.lipschitz_stability_holds is True
        assert json.dumps(rep_wide.to_json(), allow_nan=False)

        with pytest.raises(TargetError) as exc_span_ov:
            realtime_anytime_schedule(
                1.0,
                sensor_latency_ms=1.0,
                score_lipschitz_L=None,
                score_clamp_min=-1e308,
                score_clamp_max=1e308,
            )
        assert exc_span_ov.value.code == "tgt.overflow"
