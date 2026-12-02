"""Tests for anytime-valid sequential gating, online FDR, cascades, VoI, and stability gates."""

from __future__ import annotations

import ast
import inspect
import itertools
import json
import math
import subprocess
import sys

import numpy as np
import pytest

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import EvalError
from arah.eval.sequential import (
    BootstrapCIResult,
    CascadePlan,
    CascadeStage,
    CensoringDiagnostic,
    CertificationPower,
    EBHResult,
    EBonferroniResult,
    EClosureResult,
    EProcess,
    EProcessResult,
    EProcessState,
    MultiFidelityPlan,
    OnlineEController,
    OnlineStepResult,
    StabilityVerdict,
    VoIStoppingResult,
    YieldBounds,
    certification_sample_size,
    combine_evalues_mixture,
    combine_evalues_product,
    e_bh,
    e_bonferroni,
    e_closure,
    fixed_horizon_bootstrap_ci,
    grapa_eprocess,
    multifidelity_cv_gate,
    paired_eb_eprocess,
    right_censoring_diagnostic,
    self_normalized_eprocess,
    smith_cascade_order,
    stability_gate,
    voi_stopping_bound,
)


def _roundtrip_canonical(obj: object) -> dict[str, object]:
    payload = obj.to_json()  # type: ignore[attr-defined]
    text = canonical_dumps(payload)
    decoded = canonical_loads(text)
    assert decoded == payload
    return decoded  # type: ignore[no-any-return]


# --------------------------------------------------------------------------- Hygiene


def test_import_has_no_store_fcntl_or_torch_side_effects() -> None:
    import arah.eval.sequential as seq_mod

    # AST check: sequential.py itself never imports fcntl, arah.store, or torch
    tree = ast.parse(inspect.getsource(seq_mod))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for forbidden in ("fcntl", "arah.store", "torch"):
        assert not any(m == forbidden or m.startswith(f"{forbidden}.") for m in imported)

    # Subprocess check: importing arah.eval.sequential never eagerly loads arah.store
    code = (
        "import sys; import arah.eval.sequential; "
        "assert 'arah.store' not in sys.modules, 'arah.store was eagerly imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# --------------------------------------------------------------------------- EProcess / GRAPA / EB


class TestAnytimeEProcesses:
    def test_empty_input_returns_initial_wealth(self) -> None:
        for fn, expected_method in (
            (grapa_eprocess, "grapa"),
            (paired_eb_eprocess, "empirical_bernstein"),
        ):
            res = fn([], alpha=0.05)
            assert isinstance(res, EProcessResult)
            assert res.e_value == 1.0
            assert res.max_e_value == 1.0
            assert res.n_obs == 0
            assert res.alpha == 0.05
            assert res.rejected is False
            assert res.stopping_time is None
            assert res.method == expected_method
            assert res.horizon == "anytime-valid"
            assert res.history == ()
            _roundtrip_canonical(res)

    @pytest.mark.parametrize("method", ["grapa", "empirical_bernstein"])
    def test_incremental_matches_batch_exactly(self, method: str) -> None:
        rng = np.random.default_rng(42)
        deltas = [float(x) for x in np.clip(rng.normal(0.18, 0.25, size=80), -1.0, 1.0)]

        proc = EProcess(method=method, alpha=0.05, low=-1.0, high=1.0, mu0=0.0)
        states: list[EProcessState] = []
        for d in deltas:
            states.append(proc.update(d))
        inc_res = proc.result(record_history=True)

        batch_fn = grapa_eprocess if method == "grapa" else paired_eb_eprocess
        batch_res = batch_fn(deltas, alpha=0.05, low=-1.0, high=1.0, mu0=0.0, record_history=True)

        assert inc_res == batch_res
        assert states[-1] == proc.state
        assert len(inc_res.history) == len(deltas)
        assert inc_res.history[-1] == inc_res.e_value
        assert inc_res.max_e_value == max(1.0, max(inc_res.history))
        assert inc_res.rejected == (inc_res.max_e_value >= 1.0 / 0.05)
        _roundtrip_canonical(states[-1])
        _roundtrip_canonical(inc_res)

    @pytest.mark.parametrize("method", ["grapa", "empirical_bernstein"])
    def test_null_optional_stopping_type1_error_controlled(self, method: str) -> None:
        """Ville's inequality: optional stopping Type-I error <= alpha across 300 null paths."""
        rng = np.random.default_rng(2026 if method == "grapa" else 2027)
        alpha = 0.05
        n_trials = 300
        horizon = 120
        fn = grapa_eprocess if method == "grapa" else paired_eb_eprocess

        rejections = 0
        terminal_e: list[float] = []
        for _ in range(n_trials):
            # Zero-mean symmetric Rademacher-like / Beta-shifted null in [-1, 1]
            deltas = [float(x) for x in rng.uniform(-0.8, 0.8, size=horizon)]
            res = fn(deltas, alpha=alpha, record_history=False)
            assert res.history == ()
            if res.rejected:
                rejections += 1
            terminal_e.append(res.e_value)

        empirical_type1 = rejections / n_trials
        # Exact Ville guarantee is <= alpha; allow tiny Monte Carlo headroom (300 trials, SE=0.0126)
        assert empirical_type1 <= alpha + 0.03
        # Jensen's inequality for nonnegative supermartingale: E[log M_T] <= log E[M_T] <= 0
        mean_log_e = sum(math.log(e) for e in terminal_e) / n_trials
        assert mean_log_e <= 0.05

    @pytest.mark.parametrize("method", ["grapa", "empirical_bernstein"])
    def test_negative_mean_null_almost_never_rejects(self, method: str) -> None:
        rng = np.random.default_rng(1337)
        fn = grapa_eprocess if method == "grapa" else paired_eb_eprocess
        rejections = 0
        for _ in range(200):
            deltas = [float(x) for x in np.clip(rng.normal(-0.2, 0.25, size=100), -1.0, 1.0)]
            if fn(deltas, alpha=0.05, record_history=False).rejected:
                rejections += 1
        assert rejections / 200 <= 0.02

    @pytest.mark.parametrize("method", ["grapa", "empirical_bernstein"])
    def test_alternative_grows_exponentially_and_rejects(self, method: str) -> None:
        rng = np.random.default_rng(7)
        fn = grapa_eprocess if method == "grapa" else paired_eb_eprocess

        deltas_short = [float(x) for x in np.clip(rng.normal(0.25, 0.2, size=80), -1.0, 1.0)]
        deltas_long = [
            *deltas_short,
            *[float(x) for x in np.clip(rng.normal(0.25, 0.2, size=80), -1.0, 1.0)],
        ]

        r_short = fn(deltas_short, alpha=0.05)
        r_long = fn(deltas_long, alpha=0.05)

        assert r_short.rejected is True
        assert r_short.stopping_time is not None
        assert 1 <= r_short.stopping_time <= len(deltas_short)
        assert r_short.history[r_short.stopping_time - 1] >= 1.0 / 0.05
        if r_short.stopping_time > 1:
            assert max(r_short.history[: r_short.stopping_time - 1]) < 1.0 / 0.05

        # Exponential growth: log wealth increases substantially with doubled horizon
        assert math.log(r_long.e_value) > 1.5 * math.log(r_short.e_value)
        assert r_long.e_value > 1e4

    def test_custom_bounds_zero_one_and_mu0(self) -> None:
        deltas = [0.8, 0.9, 0.75, 0.85] * 15
        res_g = grapa_eprocess(deltas, alpha=0.01, mu0=0.5, low=0.0, high=1.0)
        res_eb = paired_eb_eprocess(deltas, alpha=0.01, mu0=0.5, low=0.0, high=1.0)
        assert res_g.rejected is True
        assert res_eb.rejected is True
        assert res_g.max_e_value >= 100.0
        assert res_eb.max_e_value >= 100.0

    def test_validation_rejects_bad_inputs(self) -> None:
        with pytest.raises(EvalError) as exc:
            EProcess(method="unknown")  # type: ignore[arg-type]
        assert exc.value.code == "eval.invalid"

        for bad_alpha in (0.0, 1.0, -0.1, 1.5, float("nan"), float("inf"), True):
            with pytest.raises(EvalError) as exc:
                grapa_eprocess([0.1], alpha=bad_alpha)  # type: ignore[arg-type]
            assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            grapa_eprocess([0.1], low=1.0, high=1.0)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            grapa_eprocess([0.1], low=0.0, high=1.0, mu0=0.0)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            grapa_eprocess([0.1], c=1.0)
        assert exc.value.code == "eval.invalid"

        for bad_val in (float("nan"), float("inf"), float("-inf"), True, 1.5, -1.5):
            with pytest.raises(EvalError) as exc:
                paired_eb_eprocess([bad_val])  # type: ignore[list-item]
            assert exc.value.code == "eval.invalid"

    def test_combine_evalues_mixture_and_product(self) -> None:
        assert combine_evalues_mixture([1.0, 3.0, 5.0]) == pytest.approx(3.0)
        assert combine_evalues_mixture([2.0, 10.0], weights=[0.25, 0.75]) == pytest.approx(8.0)
        assert combine_evalues_mixture([0.0, 0.0]) == 0.0

        assert combine_evalues_product([2.0, 3.0, 5.0]) == pytest.approx(30.0)
        assert combine_evalues_product([2.0, 0.0, 5.0]) == 0.0

        with pytest.raises(EvalError) as exc:
            combine_evalues_mixture([])
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            combine_evalues_mixture([1.0, 2.0], weights=[0.5, 0.6])
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            combine_evalues_mixture([1.0, -0.1])
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            combine_evalues_product([1.0, float("nan")])
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            combine_evalues_product([True])  # type: ignore[list-item]
        assert exc.value.code == "eval.invalid"

    def test_fixed_horizon_bootstrap_ci(self) -> None:
        rng = np.random.default_rng(123)
        deltas = [float(x) for x in rng.normal(0.5, 0.2, size=100)]
        ci1 = fixed_horizon_bootstrap_ci(deltas, alpha=0.05, n_resamples=1000, seed=99)
        ci2 = fixed_horizon_bootstrap_ci(deltas, alpha=0.05, n_resamples=1000, seed=99)

        assert isinstance(ci1, BootstrapCIResult)
        assert ci1 == ci2
        assert ci1.horizon == "fixed-horizon"
        assert ci1.anytime_valid is False
        assert ci1.lower < ci1.estimate < ci1.upper
        assert ci1.lower < 0.5 < ci1.upper
        _roundtrip_canonical(ci1)

        const_ci = fixed_horizon_bootstrap_ci([0.25, 0.25, 0.25], n_resamples=200, seed=0)
        assert const_ci.lower == pytest.approx(0.25)
        assert const_ci.upper == pytest.approx(0.25)

        with pytest.raises(EvalError) as exc:
            fixed_horizon_bootstrap_ci([])
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            fixed_horizon_bootstrap_ci([0.1], n_resamples=0)
        assert exc.value.code == "eval.invalid"


# --------------------------------------------------------------------------- Batch & Online FDR


class TestBatchAndOnlineFDR:
    def test_ebh_and_ebonferroni_exact_cases(self) -> None:
        # K = 1 exact boundary
        r1 = e_bh([20.0], alpha=0.05)
        assert isinstance(r1, EBHResult)
        assert r1.k_star == 1
        assert r1.rejected_indices == (0,)
        assert r1.threshold == pytest.approx(20.0)
        assert r1.fdr_bound == 0.05
        assert r1.dependence == "arbitrary"
        _roundtrip_canonical(r1)

        # All zeros -> zero rejections
        r0 = e_bh([0.0, 0.0, 0.0], alpha=0.05)
        assert r0.k_star == 0
        assert r0.rejected_indices == ()
        assert r0.threshold == pytest.approx(60.0)

        # Tied e-values: K=4, alpha=0.5 -> threshold at k=2 is 4/(0.5*2)=4, at k=3 is 8/3=2.667
        rtie = e_bh([3.0, 3.0, 3.0, 0.5], alpha=0.5)
        assert rtie.k_star == 3
        assert rtie.rejected_indices == (0, 1, 2)

        # e-BH strictly dominates e-Bonferroni (K=4, alpha=0.05 -> Bonf=80, e-BH at k=2 is 40)
        es = [50.0, 45.0, 0.2, 0.1]
        rbh = e_bh(es, alpha=0.05)
        rbonf = e_bonferroni(es, alpha=0.05)
        assert isinstance(rbonf, EBonferroniResult)
        assert rbonf.threshold == pytest.approx(80.0)
        assert rbonf.rejected_indices == ()
        assert rbh.rejected_indices == (0, 1)
        assert rbh.threshold == pytest.approx(40.0)
        assert set(rbonf.rejected_indices) <= set(rbh.rejected_indices)
        _roundtrip_canonical(rbonf)

    def test_ebh_fdr_control_under_arbitrary_dependence(self) -> None:
        """Dependent e-values (shared latent shock) still obey FDR <= alpha * |H0| / K."""
        rng = np.random.default_rng(9001)
        alpha = 0.10
        k_null = 8
        k_alt = 2
        n_trials = 400
        fdps: list[float] = []

        for _ in range(n_trials):
            # Strongly positively correlated null e-values via shared exponential shock
            shock = float(rng.exponential(1.0))
            nulls = [shock for _ in range(k_null)]  # E[shock] = 1, 100% correlated!
            alts = [float(rng.uniform(25.0, 60.0)) for _ in range(k_alt)]
            res = e_bh([*nulls, *alts], alpha=alpha)
            if res.k_star == 0:
                fdps.append(0.0)
            else:
                v = sum(1 for idx in res.rejected_indices if idx < k_null)
                fdps.append(v / res.k_star)

        empirical_fdr = sum(fdps) / len(fdps)
        assert empirical_fdr <= alpha * (k_null / (k_null + k_alt)) + 0.03

    def test_e_closure_matches_bruteforce_all_subsets(self) -> None:
        rng = np.random.default_rng(555)
        for k in (1, 2, 3, 5, 8, 10):
            es = [float(x) for x in rng.exponential(3.0, size=k)]
            alpha = 0.2
            res = e_closure(es, alpha=alpha)
            assert isinstance(res, EClosureResult)
            _roundtrip_canonical(res)

            # Brute-force min_{I ni i} mean(e_I) across all 2^(k-1) subsets
            for i in range(k):
                others = [j for j in range(k) if j != i]
                min_avg = es[i]
                for r in range(1, len(others) + 1):
                    for comb in itertools.combinations(others, r):
                        avg = (es[i] + sum(es[j] for j in comb)) / (r + 1)
                        if avg < min_avg:
                            min_avg = avg
                assert res.closed_e_values[i] == pytest.approx(min_avg, rel=1e-12, abs=1e-12)
                assert (i in res.rejected_indices) == (min_avg >= 1.0 / alpha - 1e-12)

            # e-Closure dominates e-Bonferroni
            bonf = e_bonferroni(es, alpha=alpha)
            assert set(bonf.rejected_indices) <= set(res.rejected_indices)

    def test_e_closure_strictly_dominates_ebonferroni_witness(self) -> None:
        es = [0.0, 1.0, 5.0]
        alpha = 0.5
        bonf = e_bonferroni(es, alpha=alpha)
        clos = e_closure(es, alpha=alpha)
        assert bonf.rejected_indices == ()
        assert clos.rejected_indices == (2,)
        assert clos.closed_e_values[2] == pytest.approx(2.0)

    def test_e_closure_scales_to_thousands(self) -> None:
        rng = np.random.default_rng(11)
        es = [float(x) for x in rng.exponential(1.0, size=2000)]
        es[0] = 50000.0
        res = e_closure(es, alpha=0.05)
        assert 0 in res.rejected_indices
        assert len(res.closed_e_values) == 2000

    @pytest.mark.parametrize("method", ["e-gai", "e-lond", "e-lord"])
    def test_online_e_controller_invariants_and_online_closure(self, method: str) -> None:
        rng = np.random.default_rng(2025)
        alpha = 0.10
        ctrl = OnlineEController(alpha=alpha, method=method)
        expected_dep = "independent_or_prds_mfdr" if method == "e-lord" else "arbitrary_sequential"
        assert ctrl.dependence == expected_dep
        observed: list[float] = []

        for t in range(1, 201):
            e_val = 2000.0 if t % 10 == 1 else float(rng.exponential(0.8))
            observed.append(e_val)
            step = ctrl.step(e_val)
            assert isinstance(step, OnlineStepResult)
            assert step.step == t
            assert step.wealth >= -1e-15
            assert ctrl.wealth >= 0.0
            assert ctrl.invariant_holds is True
            assert ctrl.total_alpha_spent <= alpha * (1 + ctrl.n_rejections) + 1e-12
            if method == "e-lord":
                assert (
                    ctrl.total_alpha_spent + ctrl.wealth
                    <= alpha * max(1, ctrl.n_rejections) + 1e-12
                )
            else:
                assert ctrl.harmonic_alpha_spent + ctrl.wealth <= ctrl.w0 + 1e-12
                assert ctrl.harmonic_alpha_spent <= alpha + 1e-12

            # Online amortized O(log t) e-closure matches exact batch e-closure at every step!
            if t <= 40 or t % 25 == 0:
                batch_clos = e_closure(observed, alpha=alpha)
                assert ctrl.closure_rejected_indices() == batch_clos.rejected_indices

        assert ctrl.n_steps == 200
        assert ctrl.n_rejections >= 5
        assert len(ctrl.closure_rejected_indices()) > 0
        _roundtrip_canonical(ctrl)

    @pytest.mark.parametrize("method", ["e-gai", "e-lond", "e-lord"])
    def test_online_e_controller_global_null_fdr(self, method: str) -> None:
        seed = {"e-gai": 27182, "e-lond": 16180, "e-lord": 31415}[method]
        rng = np.random.default_rng(seed)
        alpha = 0.05
        n_runs = 200
        any_rejections = 0
        for _ in range(n_runs):
            ctrl = OnlineEController(alpha=alpha, method=method)
            # Null e-values with E[E_t] = 1 (exponential(1))
            for e_val in rng.exponential(1.0, size=60):
                ctrl.step(float(e_val))
            if ctrl.n_rejections > 0:
                any_rejections += 1
        assert any_rejections / n_runs <= alpha + 0.03

    def test_online_controller_validation(self) -> None:
        with pytest.raises(EvalError) as exc:
            OnlineEController(alpha=0.05, w0=0.06)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            OnlineEController(alpha=0.05, method="bad")  # type: ignore[arg-type]
        assert exc.value.code == "eval.invalid"

        ctrl = OnlineEController(alpha=0.05, w0=0.025)
        with pytest.raises(EvalError) as exc:
            ctrl.step(-1.0)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            ctrl.step(1.0, alpha_t=0.03)  # exceeds current wealth 0.025
        assert exc.value.code == "eval.invalid"


# --------------------------------------------------------------------------- Multi-Fidelity & VoI


class TestMultiFidelityAndVoI:
    def test_smith_cascade_beats_all_120_permutations(self) -> None:
        stages = [
            CascadeStage("heavy_eval", cost=10.0, pass_rate=0.6),
            CascadeStage("fast_filter", cost=0.5, pass_rate=0.2),
            CascadeStage("mid_check", cost=2.0, pass_rate=0.5),
            CascadeStage("cheap_loose", cost=0.4, pass_rate=0.9),
            CascadeStage("strict_med", cost=3.0, pass_rate=0.25),
        ]
        plan = smith_cascade_order(stages)
        assert isinstance(plan, CascadePlan)
        assert isinstance(plan.yield_bounds, YieldBounds)
        _roundtrip_canonical(plan)

        # Verify sorted ratios
        ratios = [s.ratio for s in plan.stages]
        assert ratios == sorted(ratios)

        def eval_cost(order: tuple[CascadeStage, ...]) -> float:
            acc = 0.0
            for st in reversed(order):
                acc = st.cost + st.pass_rate * acc
            return acc

        all_costs = [eval_cost(perm) for perm in itertools.permutations(stages)]
        assert plan.expected_cost == pytest.approx(min(all_costs), rel=1e-12)
        assert plan.expected_cost <= min(all_costs) + 1e-12
        assert plan.expected_cost < plan.input_order_cost
        assert plan.cost_vs_input_order == pytest.approx(plan.expected_cost / plan.input_order_cost)
        assert plan.cost_vs_input_order < 1.0

        # Verify Lean yield bounds
        yb = plan.yield_bounds
        assert yb.bernoulli_lower <= yb.exact_yield <= yb.bottleneck_upper
        assert yb.exact_yield <= yb.exponential_upper
        assert plan.cumulative_pass[-1] == pytest.approx(yb.exact_yield)

    def test_smith_cascade_validation(self) -> None:
        with pytest.raises(EvalError) as exc:
            CascadeStage("", cost=1.0, pass_rate=0.5)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            CascadeStage("s", cost=0.0, pass_rate=0.5)
        assert exc.value.code == "eval.invalid"

        for bad_r in (0.0, 1.0, -0.1, 1.2, float("nan"), True):
            with pytest.raises(EvalError) as exc:
                CascadeStage("s", cost=1.0, pass_rate=bad_r)  # type: ignore[arg-type]
            assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            smith_cascade_order([])
        assert exc.value.code == "eval.invalid"

    def test_multifidelity_cv_phase_transition_exact(self) -> None:
        rho = 0.8
        s = math.sqrt(1.0 - rho * rho)
        r_crit = (1.0 - s) / (1.0 + s)  # (1 - 0.6)/(1 + 0.6) = 0.25

        below = multifidelity_cv_gate(100.0, 24.0, rho, budget=1000.0)
        at_bd = multifidelity_cv_gate(100.0, 100.0 * below.r_crit, rho, budget=1000.0)
        above = multifidelity_cv_gate(100.0, 26.0, rho, budget=1000.0)

        assert isinstance(below, MultiFidelityPlan)
        assert below.r_crit == pytest.approx(r_crit, rel=1e-12)
        assert below.beats_pure_high_fidelity is True
        assert below.variance_reduction_factor < 1.0
        assert below.n1_high is not None
        assert below.n2_low is not None
        assert below.n1_high * 100.0 + below.n2_low * 24.0 == pytest.approx(1000.0)
        assert below.n2_low / below.n1_high == pytest.approx(below.n2_over_n1)

        # Cauchy-Schwarz optimality over arbitrary alternative allocations
        opt_var = (1.0 - rho**2) / below.n1_high + (rho**2) / below.n2_low
        for frac in (0.1, 0.3, 0.5, 0.7, 0.9):
            n1_alt = (1000.0 * frac) / 100.0
            n2_alt = (1000.0 * (1.0 - frac)) / 24.0
            alt_var = (1.0 - rho**2) / n1_alt + (rho**2) / n2_alt
            assert opt_var <= alt_var + 1e-12

        assert at_bd.beats_pure_high_fidelity is False
        assert at_bd.variance_reduction_factor == pytest.approx(1.0, rel=1e-12)
        assert above.beats_pure_high_fidelity is False
        assert above.variance_reduction_factor > 1.0
        _roundtrip_canonical(below)

    def test_multifidelity_cv_boundary_correlations(self) -> None:
        # rho = 0 -> never beats pure HF
        p0 = multifidelity_cv_gate(100.0, 1.0, 0.0, budget=500.0)
        assert p0.r_crit == 0.0
        assert p0.beats_pure_high_fidelity is False
        assert p0.n2_over_n1 == 0.0
        assert p0.n1_high == pytest.approx(5.0)
        assert p0.n2_low == 0.0

        # Negative correlation works identically to positive
        p_neg = multifidelity_cv_gate(100.0, 10.0, -0.9)
        p_pos = multifidelity_cv_gate(100.0, 10.0, 0.9)
        assert p_neg.r_crit == pytest.approx(p_pos.r_crit)
        assert p_neg.n2_over_n1 == pytest.approx(p_pos.n2_over_n1)
        assert p_neg.variance_reduction_factor == pytest.approx(p_pos.variance_reduction_factor)

        # Tiny rho: no catastrophic cancellation
        p_tiny = multifidelity_cv_gate(100.0, 1.0, 1e-9)
        assert p_tiny.r_crit == pytest.approx(2.5e-19, rel=1e-9)

        # rho -> 1 and exact rho = 1
        p_near1 = multifidelity_cv_gate(100.0, 10.0, 0.9999)
        assert p_near1.beats_pure_high_fidelity is True
        assert p_near1.n2_over_n1 > 100.0

        p_one = multifidelity_cv_gate(100.0, 10.0, 1.0, budget=500.0)
        assert p_one.r_crit == pytest.approx(1.0)
        assert p_one.beats_pure_high_fidelity is True
        assert math.isinf(p_one.n2_over_n1)
        assert p_one.n1_high == 0.0
        assert p_one.n2_low == pytest.approx(50.0)
        _roundtrip_canonical(p_one)

    def test_right_censoring_diagnostic(self) -> None:
        vals = [1.0, 2.0, 3.0, 10.0, 20.0]
        cap = 5.0
        diag = right_censoring_diagnostic(vals, cap)
        assert isinstance(diag, CensoringDiagnostic)
        assert diag.bias == pytest.approx(diag.uncensored_mean - diag.censored_mean)
        assert diag.bias == pytest.approx((5.0 + 15.0) / 5.0)
        assert diag.censored_variance < diag.uncensored_variance
        assert diag.variance_contraction == pytest.approx(
            diag.uncensored_variance - diag.censored_variance
        )
        assert diag.censored_count == 2
        assert diag.censored_fraction == pytest.approx(0.4)
        _roundtrip_canonical(diag)

        # No points censored -> zero bias and exact variance equality
        diag_none = right_censoring_diagnostic([1.0, 2.0, 3.0], cap=10.0)
        assert diag_none.bias == 0.0
        assert diag_none.censored_variance == diag_none.uncensored_variance
        assert diag_none.censored_fraction == 0.0

        # All points censored -> zero censored variance
        diag_all = right_censoring_diagnostic([10.0, 20.0], cap=5.0)
        assert diag_all.censored_variance == 0.0
        assert diag_all.censored_fraction == 1.0

    def test_voi_stopping_bound_exact_and_empirical(self) -> None:
        res = voi_stopping_bound(prior_sigma=2.0, obs_noise_tau=1.0, gap_delta=0.5, eval_cost=0.5)
        assert isinstance(res, VoIStoppingResult)
        assert res.sigma_tilde_sq == pytest.approx(16.0 / 5.0)
        assert res.posterior_sigma_sq == pytest.approx(4.0 / 5.0)
        assert res.prior_sigma**2 - res.posterior_sigma_sq == pytest.approx(res.sigma_tilde_sq)
        expected_voi = (math.sqrt(0.25 + 3.2) - 0.5) / 2.0
        assert res.voi_upper == pytest.approx(expected_voi, rel=1e-12)
        assert res.voi_upper <= res.universal_ceiling + 1e-12
        assert res.should_stop is False  # expected_voi ~ 0.6787 > 0.5
        _roundtrip_canonical(res)

        res_stop = voi_stopping_bound(
            prior_sigma=2.0, obs_noise_tau=1.0, gap_delta=0.5, eval_cost=res.voi_upper
        )
        assert res_stop.should_stop is True

        res_continue = voi_stopping_bound(
            prior_sigma=2.0,
            obs_noise_tau=1.0,
            gap_delta=0.5,
            eval_cost=res.voi_upper * (1.0 - 1e-9),
        )
        assert res_continue.should_stop is False

        # Large gap: rationalized formula avoids cancellation to 0
        res_far = voi_stopping_bound(
            prior_sigma=1.0, obs_noise_tau=1.0, gap_delta=1e8, eval_cost=1.0
        )
        assert res_far.voi_upper > 0.0
        assert res_far.voi_upper == pytest.approx(0.5 / (4.0 * 1e8), rel=1e-6)
        assert res_far.should_stop is True

        # Monte Carlo check: E[max(Z - delta, 0)] <= voi_upper for Z ~ N(0, sigma_tilde^2)
        rng = np.random.default_rng(42)
        z = rng.normal(0.0, math.sqrt(res.sigma_tilde_sq), size=50_000)
        empirical_ei = float(np.mean(np.maximum(z - 0.5, 0.0)))
        assert empirical_ei <= res.voi_upper


# --------------------------------------------------------------------------- Certification & Gate


class TestCertificationAndStabilityGate:
    def test_certification_sample_size_exact_values_and_minimality(self) -> None:
        c5 = certification_sample_size(0.05, 0.05)
        assert isinstance(c5, CertificationPower)
        assert c5.n_min == 59
        assert c5.achieved_tail <= 0.05
        assert (1.0 - 0.05) ** 58 > 0.05
        assert c5.rate_separation_holds is True
        assert c5.doubled_rate_tail is not None
        assert c5.doubled_rate_tail < 0.05**2
        assert c5.halved_rate_tail is not None
        assert c5.halved_rate_tail < 0.05 ** (2.0 / 5.0)
        assert c5.bretagnolle_huber_kl_floor >= c5.pinsker_kl_floor
        _roundtrip_canonical(c5)

        c1 = certification_sample_size(0.01, 0.05)
        assert c1.n_min == 299
        assert c1.achieved_tail <= 0.05
        assert (1.0 - 0.01) ** 298 > 0.05

        # Exact integer log ratio: alpha=0.5, delta=0.25 -> n_min = 2
        c_exact = certification_sample_size(0.5, 0.25)
        assert c_exact.n_min == 2
        assert c_exact.achieved_tail == pytest.approx(0.25)
        assert (1.0 - 0.5) ** 1 > 0.25
        assert c_exact.doubled_rate_tail is None
        assert c_exact.rate_separation_holds is None

        # Grid minimality check
        for alpha in (0.005, 0.02, 0.1, 0.25, 0.4):
            for delta in (0.001, 0.01, 0.05, 0.1, 0.2):
                p = certification_sample_size(alpha, delta)
                assert (1.0 - alpha) ** p.n_min <= delta
                assert (1.0 - alpha) ** (p.n_min - 1) > delta

    def test_stability_gate_noise_units_and_power_requirement(self) -> None:
        # "pass by 0.008 SE" MUST be strictly inconclusive
        v_tiny = stability_gate(margin=0.0008, noise_sigma=0.1, threshold=0.0, min_snr=2.0)
        assert isinstance(v_tiny, StabilityVerdict)
        assert v_tiny.margin_in_noise_units == pytest.approx(0.008)
        assert v_tiny.verdict == "inconclusive"
        _roundtrip_canonical(v_tiny)

        # Clear pass at threshold=0
        v_pass = stability_gate(margin=0.3, noise_sigma=0.1, threshold=0.0, min_snr=2.0)
        assert v_pass.margin_in_noise_units == pytest.approx(3.0)
        assert v_pass.verdict == "pass"

        # Clear fail at threshold=0
        v_fail = stability_gate(margin=-0.25, noise_sigma=0.1, threshold=0.0, min_snr=2.0)
        assert v_fail.margin_in_noise_units == pytest.approx(-2.5)
        assert v_fail.verdict == "fail"

        # Non-zero threshold without power_statement -> refused with eval.power_required
        with pytest.raises(EvalError) as exc:
            stability_gate(margin=0.9, noise_sigma=0.05, threshold=0.5)
        assert exc.value.code == "eval.power_required"

        with pytest.raises(EvalError) as exc:
            stability_gate(margin=0.9, noise_sigma=0.05, threshold=0.5, power_statement="   ")
        assert exc.value.code == "eval.power_required"

        # Non-zero threshold with CertificationPower
        power = certification_sample_size(0.05, 0.05)
        v_powered = stability_gate(
            margin=0.9, noise_sigma=0.05, threshold=0.5, n_samples=60, power_statement=power
        )
        assert v_powered.verdict == "pass"
        assert v_powered.power_statement == power.statement

        # Underpowered relative to CertificationPower.n_min -> inconclusive (never pass!)
        v_under = stability_gate(
            margin=0.9, noise_sigma=0.05, threshold=0.5, n_samples=10, power_statement=power
        )
        assert v_under.verdict == "inconclusive"

        # Threshold finer than noise floor -> strictly inconclusive (never pass!)
        v_fine = stability_gate(
            margin=0.5,
            noise_sigma=0.1,
            threshold=0.02,
            power_statement="80% power at delta=0.02 with n=1000",
        )
        assert v_fine.threshold_below_noise_floor is True
        assert v_fine.verdict == "inconclusive"

        # Zero noise floor edge cases
        v_z_pass = stability_gate(margin=0.1, noise_sigma=0.0)
        assert v_z_pass.verdict == "pass"
        assert math.isinf(v_z_pass.margin_in_noise_units)
        assert v_z_pass.margin_in_noise_units > 0

        v_z_fail = stability_gate(margin=-0.1, noise_sigma=0.0)
        assert v_z_fail.verdict == "fail"
        assert math.isinf(v_z_fail.margin_in_noise_units)
        assert v_z_fail.margin_in_noise_units < 0

        v_z_eq = stability_gate(margin=0.0, noise_sigma=0.0)
        assert v_z_eq.verdict == "inconclusive"
        assert v_z_eq.margin_in_noise_units == 0.0
        _roundtrip_canonical(v_z_pass)


class TestAdditionalEdgeCasesAndValidation:
    @pytest.mark.parametrize("method", ["e-gai", "e-lond", "e-lord"])
    def test_online_controller_mixed_stream_fdr_control(self, method: str) -> None:
        seed = {"e-gai": 888, "e-lond": 999, "e-lord": 777}[method]
        rng = np.random.default_rng(seed)
        alpha = 0.10
        n_runs = 150
        fdps: list[float] = []
        for _ in range(n_runs):
            ctrl = OnlineEController(alpha=alpha, method=method)
            is_null: list[bool] = []
            for t in range(1, 51):
                if t % 5 == 1:
                    is_null.append(False)
                    ctrl.step(500.0)
                else:
                    is_null.append(True)
                    ctrl.step(float(rng.exponential(1.0)))
            assert ctrl.invariant_holds is True
            if ctrl.n_rejections == 0:
                fdps.append(0.0)
            else:
                false_pos = sum(1 for i in ctrl.rejected_indices if is_null[i])
                fdps.append(false_pos / ctrl.n_rejections)
        assert sum(fdps) / len(fdps) <= alpha + 0.03

    def test_online_controller_update_many_and_custom_discount(self) -> None:
        ctrl = OnlineEController(
            alpha=0.1,
            w0=0.05,
            method="e-lord",
            discount=lambda j: 0.5**j,
        )
        steps = ctrl.update_many([100.0, 0.5, 0.2, 200.0])
        assert len(steps) == 4
        assert steps[0].rejected is True
        assert ctrl.n_rejections >= 1
        assert ctrl.history == steps

        bad_ctrl = OnlineEController(alpha=0.1, discount=lambda _j: 1.5)
        with pytest.raises(EvalError) as exc:
            bad_ctrl.step(1.0)
        assert exc.value.code == "eval.invalid"

    def test_batch_fdr_validation(self) -> None:
        for fn in (e_bh, e_bonferroni, e_closure):
            with pytest.raises(EvalError) as exc:
                fn([])
            assert exc.value.code == "eval.invalid"

            with pytest.raises(EvalError) as exc:
                fn([-0.1, 1.0])
            assert exc.value.code == "eval.invalid"

            with pytest.raises(EvalError) as exc:
                fn([1.0, float("inf")])
            assert exc.value.code == "eval.invalid"

            with pytest.raises(EvalError) as exc:
                fn([1.0], alpha=0.0)
            assert exc.value.code == "eval.invalid"

    def test_multifidelity_censoring_voi_cert_stability_validation(self) -> None:
        with pytest.raises(EvalError) as exc:
            multifidelity_cv_gate(0.0, 1.0, 0.5)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            multifidelity_cv_gate(10.0, 1.0, 1.01)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            multifidelity_cv_gate(10.0, 1.0, 0.5, budget=-5.0)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            right_censoring_diagnostic([], cap=1.0)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            right_censoring_diagnostic([1.0, float("nan")], cap=1.0)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            voi_stopping_bound(0.0, 1.0, 0.5, 0.1)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            voi_stopping_bound(1.0, 1.0, -0.1, 0.1)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            voi_stopping_bound(1.0, 1.0, 0.1, -0.1)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            certification_sample_size(0.0, 0.05)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            certification_sample_size(0.05, 1.0)
        assert exc.value.code == "eval.invalid"

        # delta >= 0.5 and alpha > 0.5 valid boundary branches
        p_large_delta = certification_sample_size(0.2, 0.6)
        assert p_large_delta.pinsker_kl_floor == 0.0
        assert p_large_delta.bretagnolle_huber_kl_floor == 0.0
        assert p_large_delta.pinsker_doubled_detect_n is None
        assert p_large_delta.bh_doubled_detect_n is None

        p_large_alpha = certification_sample_size(0.6, 0.1)
        assert p_large_alpha.doubled_rate_tail is None
        assert p_large_alpha.halved_rate_tail is None

        with pytest.raises(EvalError) as exc:
            stability_gate(0.5, -0.1)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            stability_gate(0.5, 0.1, min_snr=0.0)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            stability_gate(0.5, 0.1, n_samples=0)
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            stability_gate(0.5, 0.1, power_statement="   ")
        assert exc.value.code == "eval.invalid"

        with pytest.raises(EvalError) as exc:
            stability_gate(0.5, 0.1, power_statement=123)  # type: ignore[arg-type]
        assert exc.value.code == "eval.invalid"


# ----------------------------------------------------------------- Adversarial Regression Suite


class TestAdversarialRegressions:
    def test_certification_sample_size_extreme_log_space_exactness(self) -> None:
        # alpha=1e-17, delta=0.05: no infinite loop above 2^52, log-space minimality & rate sep
        c_tiny_a = certification_sample_size(1e-17, 0.05)
        assert c_tiny_a.n_min >= (1 << 52)
        assert c_tiny_a.n_min * math.log1p(-1e-17) <= math.log(0.05)
        assert c_tiny_a.rate_separation_holds is True
        assert math.isfinite(c_tiny_a.bretagnolle_huber_kl_floor)
        _roundtrip_canonical(c_tiny_a)

        # alpha=1e-12, delta=0.05: exact 60-digit ceil(ln(0.05)/ln(1-1e-12)) == 2995732273553
        # (since (1-1e-12)^2995732273552 = 0.0500000000000246... > 0.05 >= (1-1e-12)^2995732273553)
        c_e12 = certification_sample_size(1e-12, 0.05)
        assert c_e12.n_min == 2_995_732_273_553
        assert c_e12.n_min * math.log1p(-1e-12) <= math.log(0.05)
        assert (c_e12.n_min - 1) * math.log1p(-1e-12) > math.log(0.05)
        assert c_e12.rate_separation_holds is True
        _roundtrip_canonical(c_e12)

        # alpha=0.05, delta=1e-300: log-space rate_separation_holds is True despite d^2 underflow
        c_d300 = certification_sample_size(0.05, 1e-300)
        assert c_d300.n_min * math.log1p(-0.05) <= math.log(1e-300)
        assert (c_d300.n_min - 1) * math.log1p(-0.05) > math.log(1e-300)
        assert c_d300.rate_separation_holds is True
        assert math.isfinite(c_d300.bretagnolle_huber_kl_floor)
        _roundtrip_canonical(c_d300)

        # alpha=0.05, delta=1e-320: log-space Bretagnolle-Huber KL avoids 1/(4*d*(1-d)) overflow
        c_d320 = certification_sample_size(0.05, 1e-320)
        assert c_d320.rate_separation_holds is True
        assert math.isfinite(c_d320.bretagnolle_huber_kl_floor)
        assert c_d320.bretagnolle_huber_kl_floor > 700.0
        _roundtrip_canonical(c_d320)

        # Overflowing raw = log(d) / log1p(-a) raises EvalError("eval.invalid")
        with pytest.raises(EvalError) as exc:
            certification_sample_size(1e-320, 0.05)
        assert exc.value.code == "eval.invalid"

    def test_online_controller_default_is_arbitrary_dependence_egai(self) -> None:
        ctrl = OnlineEController(alpha=0.05)
        assert ctrl.method == "e-gai"
        assert ctrl.dependence == "arbitrary_sequential"
        assert ctrl.w0 == 0.05
        _roundtrip_canonical(ctrl)

    @pytest.mark.parametrize("method", ["e-gai", "e-lond"])
    def test_online_controller_adversarial_adaptive_dependence_sharp_null_fdr(
        self, method: str
    ) -> None:
        """Exact adversarial adaptive-dependence repro (4,000 trials x 100 cycles):
        sharp null E_t = (1/alpha_t) * 1{U_t < alpha_t} paired with adaptive non-null
        E_t = 1e9 if no prior null rejected else 0. Provably controls FDR <= alpha."""
        rng = np.random.default_rng(202601 if method == "e-gai" else 202602)
        alpha = 0.05
        n_trials = 4000
        fdp_sum = 0.0

        for _ in range(n_trials):
            ctrl = OnlineEController(alpha=alpha, method=method)
            assert ctrl.dependence == "arbitrary_sequential"
            false_discoveries = 0
            for _cycle in range(100):
                a_t = ctrl.next_alpha()
                e_null = (1.0 / a_t) if (a_t > 0.0 and rng.random() < a_t) else 0.0
                res_null = ctrl.step(e_null)
                assert res_null.alpha_t == a_t
                if res_null.rejected:
                    false_discoveries += 1
                # Adaptive non-null conditioned on whether any null was rejected so far
                e_alt = 1e9 if false_discoveries == 0 else 0.0
                ctrl.step(e_alt)
            assert ctrl.invariant_holds is True
            assert ctrl.harmonic_alpha_spent <= alpha + 1e-12
            if ctrl.n_rejections > 0:
                fdp_sum += false_discoveries / ctrl.n_rejections

        empirical_fdr = fdp_sum / n_trials
        assert empirical_fdr <= alpha

    @pytest.mark.parametrize("alpha", [0.7, 0.8, 0.9])
    def test_online_controller_elord_strict_independence_sharp_null_fdr(self, alpha: float) -> None:
        """Strict-independence sharp-null repro for e-LORD with w0=alpha: verifies
        sum alpha_i + W_t <= alpha * max(1, R_t) (zero first-rejection over-payout)
        and FDR <= alpha."""
        rng = np.random.default_rng(int(alpha * 10_000))
        n_trials = 2000
        fdp_sum = 0.0

        for _ in range(n_trials):
            ctrl = OnlineEController(alpha=alpha, w0=alpha, method="e-lord")
            assert ctrl.dependence == "independent_or_prds_mfdr"
            false_discoveries = 0
            for t in range(1, 26):
                a_t = ctrl.next_alpha()
                if t in (1, 5, 10):
                    is_null = False
                    e_val = 1e9
                else:
                    is_null = True
                    e_val = (1.0 / a_t) if (a_t > 0.0 and rng.random() < a_t) else 0.0
                res = ctrl.step(e_val)
                assert res.alpha_t == a_t
                assert (
                    ctrl.total_alpha_spent + ctrl.wealth
                    <= alpha * max(1, ctrl.n_rejections) + 1e-12
                )
                if res.rejected and is_null:
                    false_discoveries += 1
            assert ctrl.invariant_holds is True
            if ctrl.n_rejections > 0:
                fdp_sum += false_discoveries / ctrl.n_rejections

        empirical_fdr = fdp_sum / n_trials
        assert empirical_fdr <= alpha

    def test_e_closure_and_online_closure_overflow_protection(self) -> None:
        res = e_closure([1e308, 1e308, 1e308], alpha=0.05)
        assert res.rejected_indices == (0, 1, 2)
        assert all(math.isfinite(v) for v in res.closed_e_values)
        assert math.isfinite(res.threshold)
        _roundtrip_canonical(res)

        res_zero = e_closure([0.0, 0.0], alpha=0.05)
        assert res_zero.rejected_indices == ()
        assert res_zero.closed_e_values == (0.0, 0.0)
        _roundtrip_canonical(res_zero)

        # Online controller incremental e-closure at 1e308 and tiny alpha=1e-308
        ctrl_big = OnlineEController(alpha=0.05)
        ctrl_big.update_many([1e308, 1e308, 1e308])
        assert ctrl_big.closure_rejected_indices() == (0, 1, 2)
        _roundtrip_canonical(ctrl_big)

        es_tiny_a = [0.5e308, 0.5e308, 0.5e308, 1e308]
        ctrl_tiny_a = OnlineEController(alpha=1e-308)
        ctrl_tiny_a.update_many(es_tiny_a)
        assert (
            ctrl_tiny_a.closure_rejected_indices()
            == e_closure(es_tiny_a, alpha=1e-308).rejected_indices
        )

    def test_online_controller_min_heap_closure_matches_batch_and_scales(self) -> None:
        rng = np.random.default_rng(4242)
        for alpha in (0.02, 0.05, 0.25):
            ctrl = OnlineEController(alpha=alpha)
            obs: list[float] = []
            for _ in range(60):
                e_val = float(
                    rng.choice(
                        [
                            0.0,
                            0.5 / alpha,
                            1.0 / alpha,
                            3.0 / alpha,
                            float(rng.exponential(2.0 / alpha)),
                        ]
                    )
                )
                obs.append(e_val)
                ctrl.step(e_val)
                assert (
                    ctrl.closure_rejected_indices() == e_closure(obs, alpha=alpha).rejected_indices
                )

        # Large-stream amortized O(log t) check: pruned items are dropped from the min-heap
        ctrl_large = OnlineEController(alpha=0.05)
        for t in range(1, 5001):
            ctrl_large.step(25.0 if t <= 100 else 0.0)
        assert ctrl_large.closure_rejected_indices() == ()
        assert len(ctrl_large._above) == 0

    def test_eprocess_boundary_ieee754_safety_and_log_wealth(self) -> None:
        # 1. Span overflow: low=-1e308, high=1e308
        with pytest.raises(EvalError) as exc:
            EProcess(low=-1e308, high=1e308, mu0=0.0)
        assert exc.value.code == "eval.invalid"

        # 2. Underflowed m0 == 0.0: low=0, high=1e308, mu0=1e-50
        with pytest.raises(EvalError) as exc:
            EProcess(low=0.0, high=1e308, mu0=1e-50)
        assert exc.value.code == "eval.invalid"

        # 3. Rounded m0 == 1.0: low=-1e16, high=1, mu0=0.999999999
        with pytest.raises(EvalError) as exc:
            EProcess(low=-1e16, high=1.0, mu0=0.999999999)
        assert exc.value.code == "eval.invalid"

        # 4. c = nextafter(1, 0), mu0 = 0.7: lam_cap * m0 < 1 strictly in IEEE-754
        res = grapa_eprocess(
            [1.0, 1.0, -1.0, 1.0],
            c=math.nextafter(1.0, 0.0),
            mu0=0.7,
            low=-1.0,
            high=1.0,
        )
        assert math.isfinite(res.log_e_value)
        assert math.isfinite(res.max_log_e_value)
        assert res.e_value > 0.0
        _roundtrip_canonical(res)

        # Finite log_e_value and max_log_e_value preserved even when e_value overflows to inf
        for fn in (grapa_eprocess, paired_eb_eprocess):
            big = fn([1.0] * 3000, alpha=0.05, record_history=False)
            assert math.isinf(big.e_value)
            assert math.isfinite(big.log_e_value)
            assert math.isfinite(big.max_log_e_value)
            assert big.log_e_value > 709.0
            assert big.max_log_e_value >= big.log_e_value
            assert big.rejected is True
            _roundtrip_canonical(big)

    def test_voi_stopping_bound_extreme_scaling(self) -> None:
        r_big = voi_stopping_bound(1e200, 1e200, 1.0, 1.0)
        assert math.isfinite(r_big.voi_upper)
        assert r_big.voi_upper == pytest.approx(1e200 / (2.0 * math.sqrt(2.0)), rel=1e-12)
        assert r_big.should_stop is False
        _roundtrip_canonical(r_big)

        r_small = voi_stopping_bound(1e-200, 1e-200, 1.0, 1.0)
        assert r_small.voi_upper == 0.0
        assert r_small.universal_ceiling > 0.0
        assert r_small.should_stop is True
        _roundtrip_canonical(r_small)

        r_zero_cost = voi_stopping_bound(1.0, 1e200, 0.0, 0.0)
        assert math.isfinite(r_zero_cost.voi_upper)
        assert r_zero_cost.voi_upper == pytest.approx(5e-201, rel=1e-12)
        assert r_zero_cost.voi_upper <= r_zero_cost.universal_ceiling
        _roundtrip_canonical(r_zero_cost)

        r_underflow_tilde = voi_stopping_bound(1e-200, 1e200, 0.0, 0.0)
        assert r_underflow_tilde.voi_upper == 0.0
        assert r_underflow_tilde.should_stop is True
        _roundtrip_canonical(r_underflow_tilde)

    def test_low_precision_overflow_and_ndarray_guards(self) -> None:
        from arah.eval.sequential import _psi_e

        # LOW #1: _psi_e Taylor accuracy for tiny lam without cancellation to 0
        assert _psi_e(1e-10) == pytest.approx(5e-21, rel=1e-12)
        assert _psi_e(1e-4 - 1e-12) == pytest.approx(_psi_e(1e-4), rel=1e-7)

        # LOW #2: combine_evalues_mixture & right_censoring_diagnostic overflow safety
        assert combine_evalues_mixture([1e308, 1e308, 1e308]) == pytest.approx(1e308, rel=1e-12)
        assert combine_evalues_mixture([1e308, 1e308], weights=[0.25, 0.75]) == pytest.approx(
            1e308, rel=1e-12
        )

        diag_huge = right_censoring_diagnostic([1e200, 2e200, 3e200], cap=2.5e200)
        assert math.isfinite(diag_huge.uncensored_mean)
        assert math.isfinite(diag_huge.censored_mean)
        assert math.isfinite(diag_huge.bias)
        assert not math.isnan(diag_huge.variance_contraction)
        _roundtrip_canonical(diag_huge)

        diag_var_finite = right_censoring_diagnostic([0.0, 2e154] * 10, cap=2e154)
        assert math.isfinite(diag_var_finite.uncensored_variance)
        assert diag_var_finite.uncensored_variance == pytest.approx(1e308, rel=1e-12)
        assert diag_var_finite.variance_contraction == 0.0
        _roundtrip_canonical(diag_var_finite)

        # LOW #3: Reject 0-d and 2-d ndarrays cleanly with EvalError("eval.invalid")
        for bad_arr in (np.array(1.0), np.ones((2, 2))):
            for call in (
                lambda a: grapa_eprocess(a),  # type: ignore[arg-type]
                lambda a: e_bh(a),  # type: ignore[arg-type]
                lambda a: e_closure(a),  # type: ignore[arg-type]
                lambda a: combine_evalues_mixture(a),  # type: ignore[arg-type]
                lambda a: right_censoring_diagnostic(a, cap=1.0),  # type: ignore[arg-type]
                lambda a: fixed_horizon_bootstrap_ci(a),  # type: ignore[arg-type]
            ):
                with pytest.raises(EvalError) as exc:
                    call(bad_arr)
                assert exc.value.code == "eval.invalid"

    def test_e_closure_round2_subnormal_overflow_and_zero_threshold_consistency(self) -> None:
        # MEDIUM #1: No subnormal precision loss when max_e is huge and alpha is near 1
        a_near1 = math.nextafter(1.0, 0.0)
        res_pair = e_closure([1e308, 0.9999999999999999], alpha=a_near1)
        assert res_pair.rejected_indices == (0,)
        assert math.isfinite(res_pair.threshold)
        _roundtrip_canonical(res_pair)

        es_triple = [1e308, 1.0, 2.0]
        res_triple = e_closure(es_triple, alpha=a_near1)
        ctrl_triple = OnlineEController(alpha=a_near1)
        ctrl_triple.update_many(es_triple)
        assert res_triple.rejected_indices == (0, 2)
        assert res_triple.rejected_indices == ctrl_triple.closure_rejected_indices()
        _roundtrip_canonical(res_triple)

        # MEDIUM #2: Tiny max_e must not downscale scale < 1 and overflow threshold to inf
        # Threshold formula is (u_count + 1) / alpha - u_sum (2/alpha when u_count == 1).
        res_tiny1 = e_closure([1e-308], alpha=0.05)
        assert res_tiny1.rejected_indices == ()
        assert math.isfinite(res_tiny1.threshold)
        assert res_tiny1.threshold == pytest.approx(40.0, rel=1e-12)
        assert res_tiny1.threshold == e_closure([0.0], alpha=0.05).threshold
        _roundtrip_canonical(res_tiny1)

        res_tiny2 = e_closure([1e-300], alpha=1e-10)
        assert res_tiny2.rejected_indices == ()
        assert math.isfinite(res_tiny2.threshold)
        assert res_tiny2.threshold == pytest.approx(2e10, rel=1e-12)
        assert res_tiny2.threshold == e_closure([0.0], alpha=1e-10).threshold
        _roundtrip_canonical(res_tiny2)

        # Single-hypothesis above-threshold exactness (u_count == 0 -> threshold == 1 / alpha)
        assert e_closure([20.0], alpha=0.05).threshold == pytest.approx(20.0, rel=1e-12)
        assert e_closure([1e10], alpha=1e-10).threshold == pytest.approx(1e10, rel=1e-12)

        # LOW #6a: All-zeros fast-path threshold matches general path (k_total + 1) / alpha
        res_zeros = e_closure([0.0, 0.0], alpha=0.05)
        res_near_zeros = e_closure([0.0, 1e-15], alpha=0.05)
        assert res_zeros.threshold == pytest.approx(60.0, rel=1e-12)
        assert res_zeros.threshold == pytest.approx(res_near_zeros.threshold, rel=1e-12)
        _roundtrip_canonical(res_zeros)

    def test_certification_sample_size_ultra_small_alpha_rate_separation(self) -> None:
        # LOW #3: alpha <= 1e-162 where (a/(1-a))^2 underflows to 0 before scaling by n_min
        for tiny_alpha in (1e-200, 1e-300):
            cert = certification_sample_size(tiny_alpha, 0.05)
            assert cert.rate_separation_holds is True
            assert cert.n_min * math.log1p(-tiny_alpha) <= math.log(0.05)
            assert math.isfinite(cert.bretagnolle_huber_kl_floor)
            _roundtrip_canonical(cert)

    @pytest.mark.parametrize("method", ["e-gai", "e-lond", "e-lord"])
    def test_online_controller_rejects_alpha_t_above_one(self, method: str) -> None:
        # LOW #4: Reject custom alpha_t > 1.0 even when wealth or harmonic capacity > 1.0
        ctrl_fresh = OnlineEController(alpha=0.8, w0=0.4, method=method)
        with pytest.raises(EvalError) as exc:
            ctrl_fresh.step(1.0, alpha_t=1.01)
        assert exc.value.code == "eval.invalid"

        ctrl = OnlineEController(alpha=0.8, w0=0.4, method=method)
        # Trigger rejections so wealth > 1.0 (e-lord) or (R+1)*wealth > 1.0 (e-gai/e-lond)
        for _ in range(4):
            res = ctrl.step(100.0, alpha_t=0.05)
            assert res.rejected is True
        if method == "e-lord":
            assert ctrl.wealth > 1.0
        else:
            assert (ctrl.n_rejections + 1) * ctrl.wealth > 1.0

        with pytest.raises(EvalError) as exc:
            ctrl.step(10.0, alpha_t=1.05)
        assert exc.value.code == "eval.invalid"

    @pytest.mark.parametrize("method", ["e-gai", "e-lond"])
    def test_online_controller_wealth_no_ulp_absorption_stall(self, method: str) -> None:
        # LOW #5: Repeated sub-half-ULP alpha_t steps must still deplete _wealth via Neumaier sum
        ctrl = OnlineEController(alpha=0.05, method=method)
        n_steps = 10_000
        tiny_alpha = 3e-18
        for _ in range(n_steps):
            ctrl.step(0.0, alpha_t=tiny_alpha)
        expected_spent = n_steps * tiny_alpha
        assert ctrl.harmonic_alpha_spent == pytest.approx(expected_spent, rel=1e-12)
        assert ctrl.wealth < ctrl.w0
        assert ctrl.wealth == pytest.approx(ctrl.w0 - expected_spent, rel=0.0, abs=1e-17)
        assert ctrl.invariant_holds is True

    def test_combine_evalues_mixture_ignores_zero_weight_extreme_evalues(self) -> None:
        # LOW #6b: Zero-weight 1e308 must not distort scaling or cause 0*inf NaN for 1e-308
        assert combine_evalues_mixture([1e308, 1e-308], weights=[0.0, 1.0]) == 1e-308
        assert combine_evalues_mixture([1e-308, 1e308], weights=[1.0, 0.0]) == 1e-308
        assert combine_evalues_mixture([1e308, 0.0], weights=[0.0, 1.0]) == 0.0


class TestBoundTouchWarningAndSelfNormalizedEProcess:
    @pytest.mark.parametrize("fn", [grapa_eprocess, paired_eb_eprocess])
    def test_bound_touch_warning_detects_data_dependent_bounds(self, fn: object) -> None:
        assert callable(fn)
        # Interior samples: no warning
        r_clean = fn([-0.2, 0.1, 0.3, 0.25, -0.1], low=-1.0, high=1.0)
        assert isinstance(r_clean, EProcessResult)
        assert r_clean.bound_touch_warning is False

        # Sample min/max matching low or high within 1e-12 on n >= 4 non-constant -> warning!
        deltas = [-0.15, 0.05, 0.22, 0.41, 0.12]
        r_leaked = fn(deltas, low=min(deltas), high=max(deltas))
        assert r_leaked.bound_touch_warning is True
        _roundtrip_canonical(r_leaked)

        # Single-sided touch within 1e-12 also triggers warning
        r_hi = fn([0.0, 0.2, 0.5, 1.0 - 5e-13], low=-1.0, high=1.0)
        assert r_hi.bound_touch_warning is True

        # Fewer than 4 samples -> False even if touching bounds
        r_small = fn([-1.0, 0.0, 1.0], low=-1.0, high=1.0)
        assert r_small.bound_touch_warning is False

        # Constant samples touching a bound -> False (not non-constant)
        r_const = fn([1.0, 1.0, 1.0, 1.0, 1.0], low=-1.0, high=1.0)
        assert r_const.bound_touch_warning is False

        # L1: scaled bound_touch_warning tolerance = 1e-12 * span
        # Tiny span [0, 1e-12] with interior points at 2e-13..8e-13 must NOT false-trigger!
        r_tiny_span = fn([2e-13, 4e-13, 6e-13, 8e-13], low=0.0, high=1e-12, mu0=5e-13)
        assert r_tiny_span.bound_touch_warning is False
        # Huge span [0, 1e6] touching within 1e-12 * 1e6 = 1e-6 DOES trigger warning
        r_huge_span = fn([1e5, 3e5, 6e5, 1e6 - 5e-7], low=0.0, high=1e6, mu0=5e5)
        assert r_huge_span.bound_touch_warning is True

    def test_self_normalized_eprocess_unbounded_heavy_tailed_and_counts(self) -> None:
        # Empty sequence returns initial wealth (symmetric branch)
        r_empty = self_normalized_eprocess([], alpha=0.05, scale_prior=2.0)
        assert r_empty.e_value == 1.0
        assert r_empty.n_obs == 0
        assert r_empty.rejected is False
        assert r_empty.method == "self_normalized_symmetric"
        assert r_empty.null_assumption == "conditional_symmetry"
        assert r_empty.variance_bound is None
        assert r_empty.horizon == "anytime-valid"
        assert r_empty.bound_touch_warning is False
        json.dumps(r_empty.to_json(), allow_nan=False)
        _roundtrip_canonical(r_empty)

        # Ville Type-I error control under symmetric heavy-tailed Cauchy & Student-t(2) nulls
        rng = np.random.default_rng(777)
        for dist_name, sampler in (
            ("t2", lambda: rng.standard_t(2, size=120)),
            ("cauchy", lambda: rng.standard_cauchy(size=120)),
            (
                "paired_poisson",
                lambda: (rng.poisson(5, size=120) - rng.poisson(5, size=120)).astype(float),
            ),
        ):
            rejs = 0
            n_trials = 200
            for _ in range(n_trials):
                res = self_normalized_eprocess(sampler().tolist(), alpha=0.05, record_history=False)
                assert res.method == "self_normalized_symmetric"
                if res.rejected:
                    rejs += 1
            assert rejs / n_trials <= 0.08, (
                f"Type-I error exceeded for {dist_name}: {rejs / n_trials}"
            )

        # Strong positive signal on unbounded large-scale + outlier-contaminated stream rejects!
        alt_stream = [1e6, *[float(x) for x in rng.normal(25.0, 10.0, size=80)]]
        r_alt = self_normalized_eprocess(alt_stream, alpha=0.05, scale_prior=1.0)
        assert r_alt.rejected is True
        assert r_alt.stopping_time is not None
        assert r_alt.max_e_value >= 20.0
        assert len(r_alt.history) == len(alt_stream)
        json.dumps(r_alt.to_json(), allow_nan=False)
        _roundtrip_canonical(r_alt)

        # Validation rejects invalid scale_prior, variance_bound, alpha, NaN/Inf
        with pytest.raises(EvalError):
            self_normalized_eprocess([1.0], scale_prior=0.0)
        with pytest.raises(EvalError):
            self_normalized_eprocess([1.0], scale_prior=-1.0)
        with pytest.raises(EvalError):
            self_normalized_eprocess([1.0], variance_bound=0.0)
        with pytest.raises(EvalError):
            self_normalized_eprocess([1.0], variance_bound=-2.0)
        with pytest.raises(EvalError):
            self_normalized_eprocess([1.0], variance_bound=math.inf)
        with pytest.raises(EvalError):
            self_normalized_eprocess([1.0], variance_bound=math.nan)
        with pytest.raises(EvalError):
            self_normalized_eprocess([math.nan])
        with pytest.raises(EvalError):
            self_normalized_eprocess([1.0], alpha=1.0)

    def test_catoni_variance_bounded_asymmetric_nulls_and_power(self) -> None:
        """H1: Wang-Ramdas (2023) Catoni heavy-tailed mean e-process controls Type-I error <= alpha
        on strongly asymmetric distributions (where symmetric tests fail by Bahadur-Savage) while
        achieving strong power under H_1."""
        rng = np.random.default_rng(202612)
        alpha = 0.05
        n_trials = 400
        sigma_ln = 0.8
        ln_mean = math.exp(0.5 * sigma_ln * sigma_ln)
        ln_var = (math.exp(sigma_ln * sigma_ln) - 1.0) * math.exp(sigma_ln * sigma_ln)

        # Empty input metadata check
        r0 = self_normalized_eprocess([], alpha=alpha, variance_bound=4.0)
        assert r0.method == "catoni_variance_bounded"
        assert r0.null_assumption == "mean_le_mu0_variance_bounded"
        assert r0.variance_bound == 4.0
        assert r0.e_value == 1.0
        assert r0.rejected is False
        json.dumps(r0.to_json(), allow_nan=False)
        _roundtrip_canonical(r0)

        asymmetric_nulls = (
            (
                "bernoulli_skew_90_10",
                9.0,
                lambda: np.where(rng.random(150) < 0.9, 1.0, -9.0),
            ),
            (
                "one_minus_exp1",
                1.0,
                lambda: 1.0 - rng.exponential(1.0, size=150),
            ),
            (
                "two_minus_pois2",
                2.0,
                lambda: 2.0 - rng.poisson(2.0, size=150).astype(float),
            ),
            (
                "shifted_lognormal",
                ln_var,
                lambda: ln_mean - rng.lognormal(0.0, sigma_ln, size=150),
            ),
        )
        for dist_name, v_bound, sampler in asymmetric_nulls:
            rejs = 0
            for _ in range(n_trials):
                res = self_normalized_eprocess(
                    sampler().tolist(),
                    alpha=alpha,
                    variance_bound=v_bound,
                    record_history=False,
                )
                assert res.method == "catoni_variance_bounded"
                assert res.variance_bound == v_bound
                if res.rejected:
                    rejs += 1
            emp_rate = rejs / n_trials
            assert emp_rate <= alpha + 0.025, (
                f"Catoni variance-bounded Type-I error violated for {dist_name}: {emp_rate:.4f}"
            )

        # Strong power under H_1 (positive mean asymmetric & outlier-contaminated streams)
        alt_asym = (1.6 - rng.exponential(1.0, size=180)).tolist()  # true mean = +0.6, E[X^2]=1.36
        r_pow = self_normalized_eprocess(alt_asym, alpha=0.05, variance_bound=2.0)
        assert r_pow.method == "catoni_variance_bounded"
        assert r_pow.rejected is True
        assert r_pow.stopping_time is not None
        assert r_pow.max_e_value >= 20.0
        json.dumps(r_pow.to_json(), allow_nan=False)
        _roundtrip_canonical(r_pow)

        # Extreme variance bounds stay finite without overflow/NaN
        for vb, stream in (
            (1e-300, [1e-150, 2e-150, -1e-150, 1e-150]),
            (1e300, [1e150, 2e150, 1e150, 1e150]),
            (1e-200, [1e200, -1e200, 1e200]),
        ):
            r_ext = self_normalized_eprocess(stream, alpha=0.05, variance_bound=vb)
            assert math.isfinite(r_ext.log_e_value)
            assert math.isfinite(r_ext.max_log_e_value)
            json.dumps(r_ext.to_json(), allow_nan=False)

    def test_round2_catoni_sign_welford_overflow_and_to_json_sanitization(self) -> None:
        from arah.eval.sequential import _psi_catoni, _psi_catoni_scaled

        # H1-R2: _psi_catoni_scaled must NOT invert sign when x/sqrt_v overflows with |lam*x| << 1
        r_pos = self_normalized_eprocess([2e-322, 1e300], variance_bound=1e-20, alpha=0.05)
        assert r_pos.e_value == pytest.approx(1.010, abs=0.005)
        assert r_pos.rejected is False
        json.dumps(r_pos.to_json(), allow_nan=False)

        r_neg = self_normalized_eprocess([2e-322, -1e300], variance_bound=1e-20, alpha=0.05)
        assert 0.985 < r_neg.e_value < 1.0
        assert r_neg.rejected is False
        json.dumps(r_neg.to_json(), allow_nan=False)

        # All three log_abs_y regimes of _psi_catoni_scaled (underflow, moderate, large)
        assert _psi_catoni_scaled(1e-320, 1e-200, 1e200) == 0.0
        assert _psi_catoni_scaled(1e-312, 1e300, 1e-10) == pytest.approx(
            _psi_catoni(0.01), rel=1e-9
        )
        assert _psi_catoni_scaled(1e-312, -1e300, 1e-10) == pytest.approx(
            _psi_catoni(-0.01), rel=1e-9
        )
        big_pos = _psi_catoni_scaled(0.5, 1e300, 1e-100)
        big_neg = _psi_catoni_scaled(0.5, -1e300, 1e-100)
        assert big_pos > 1000.0
        assert big_neg == pytest.approx(-big_pos, rel=1e-12)

        # H2-R2: Convex running mean update never overflows (x - mean_x) to ±inf / NaN
        r_swing = self_normalized_eprocess([1e308, -1e308, 1e308, 1.0], variance_bound=1.0)
        assert math.isfinite(r_swing.log_e_value)
        assert math.isfinite(r_swing.max_log_e_value)
        json.dumps(r_swing.to_json(), allow_nan=False)

        r_max = self_normalized_eprocess([sys.float_info.max] * 50, variance_bound=1.0)
        assert math.isfinite(r_max.log_e_value)
        assert math.isfinite(r_max.max_log_e_value)
        json.dumps(r_max.to_json(), allow_nan=False)

        # M1-R2: EProcessResult.to_json() & EProcessState.to_json() sanitize inf -> None
        # while preserving exact finite log_e_value / max_log_e_value and finite e_values
        r_cat_inf = self_normalized_eprocess([1e200] * 3, variance_bound=1.0)
        assert math.isinf(r_cat_inf.e_value)
        assert math.isfinite(r_cat_inf.log_e_value)
        cat_j = r_cat_inf.to_json()
        assert cat_j["e_value"] is None
        assert cat_j["max_e_value"] is None
        assert cat_j["log_e_value"] == r_cat_inf.log_e_value
        assert cat_j["max_log_e_value"] == r_cat_inf.max_log_e_value
        json.dumps(cat_j, allow_nan=False)

        r_grapa_inf = grapa_eprocess([1.0] * 1500)
        assert math.isinf(r_grapa_inf.e_value)
        assert math.isfinite(r_grapa_inf.log_e_value)
        grapa_j = r_grapa_inf.to_json()
        assert grapa_j["e_value"] is None
        assert grapa_j["max_e_value"] is None
        assert any(v is None for v in grapa_j["history"])
        assert grapa_j["log_e_value"] == r_grapa_inf.log_e_value
        json.dumps(grapa_j, allow_nan=False)

        proc = EProcess(method="grapa", record_history=False)
        proc.update_many([1.0] * 1500)
        st = proc.state
        assert math.isinf(st.e_value)
        st_j = st.to_json()
        assert st_j["e_value"] is None
        assert st_j["max_e_value"] is None
        assert st_j["log_e_value"] == st.log_e_value
        json.dumps(st_j, allow_nan=False)

        # Finite values remain exact floats in to_json()
        r_fin = grapa_eprocess([0.2, 0.3, 0.4])
        fin_j = r_fin.to_json()
        assert fin_j["e_value"] == r_fin.e_value
        assert fin_j["max_e_value"] == r_fin.max_e_value
        assert fin_j["history"] == list(r_fin.history)
