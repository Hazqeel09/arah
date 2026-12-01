"""Tests for arah.run.loop (RunLimits, EditFamilyPrior, submodular_greedy_bound, AuthoringRun)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import BudgetError, HoldoutError, RunnerError
from arah.eval.tiers import GateFeedback, HoldoutGuard, TierItem, split_tiers
from arah.meter import DoFLedger
from arah.run.loop import (
    DEFAULT_EDIT_FAMILIES,
    ActionRecommendation,
    AuthoringRun,
    EditFamilyPrior,
    EpochRecord,
    RunLimits,
    RunSummary,
    submodular_greedy_bound,
)
from arah.store.objects import CheckResults, Commit, GradientInfo, Harness, TreeObject
from arah.store.repo import Store


def _strong_gate_scores(n: int = 80) -> tuple[list[float], list[float], dict[str, list[float]]]:
    base = [0.2] * n
    edit = [0.85] * n
    controls = {
        "random_overlay": [0.22] * n,
        "shuffled": [0.18] * n,
    }
    return base, edit, controls


def _weak_gate_scores(n: int = 40) -> tuple[list[float], list[float], dict[str, list[float]]]:
    base = [0.5] * n
    edit = [0.45] * n
    controls = {"random_overlay": [0.5] * n}
    return base, edit, controls


def _make_holdout_guard(n_items: int = 80, threshold: float = 0.7) -> HoldoutGuard:
    items = [TierItem.from_bytes(f"item-{i}", f"payload-{i}".encode()) for i in range(n_items)]
    split = split_tiers(items, fractions=(0.25, 0.25, 0.25, 0.25), seed=7)
    return HoldoutGuard.from_split(split, threshold=threshold, higher_is_better=True)


def _make_commit(store: Store, parents: tuple[str, ...], why: str) -> str:
    tree_oid = store.put_json(TreeObject({}))
    c = Commit(
        parents=parents,
        tree=tree_oid,
        model_class="builtins:object",
        why=why,
        message=None,
        author="tester",
        time_ns=1_700_000_000_000_000_000,
        environment={
            "arah": "0.1.0",
            "byteorder": "little",
            "numpy": "2.1.0",
            "platform": "linux",
            "python": "3.13",
            "safetensors": "0.8.0",
            "torch": torch.__version__,
        },
        store_genesis=store.genesis,
        gradient=GradientInfo("unknown", 0, (), 0, None, False),
        harness=Harness(),
        checks=CheckResults(True, "full", (), (), "record"),
        changes=(),
        unchecked_allowed=(),
        extensions={},
    )
    return store.put_json(c)


# --------------------------------------------------------------------------- Off-POSIX & lazy init


def test_run_package_lazy_and_off_posix_safe() -> None:
    code = """
import sys
sys.modules["fcntl"] = None
import arah.run as run_pkg

assert "arah.store" not in sys.modules
assert "arah.store.repo" not in sys.modules
assert "arah.run.loop" not in sys.modules
assert "arah.run.brief" not in sys.modules
assert "arah.run.bisect" not in sys.modules
assert run_pkg.__dir__() == list(run_pkg.__all__)
assert dir(run_pkg) == sorted(run_pkg.__all__)

try:
    _ = run_pkg.does_not_exist
except AttributeError:
    pass
else:
    raise AssertionError("expected AttributeError")

# Access all lazy exports without importing arah.store or fcntl
for name in run_pkg.__all__:
    obj = getattr(run_pkg, name)
    assert obj is not None

assert "arah.store" not in sys.modules
assert "arah.store.repo" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# --------------------------------------------------------------------------- RunLimits


def test_run_limits_valid_and_canonical_json() -> None:
    limits = RunLimits(
        max_epochs=10,
        max_forward_passes=500,
        max_wall_seconds=120.5,
        max_edits=8,
        alpha=0.05,
        min_snr=2.0,
        target_metric=-0.0,
        higher_is_better=True,
        pathway="no-training-observed",
    )
    assert limits.target_metric == 0.0
    assert math.copysign(1.0, limits.target_metric) == 1.0
    encoded = canonical_dumps(limits.to_json())
    decoded = canonical_loads(encoded)
    assert decoded["max_epochs"] == 10
    assert decoded["target_metric"] == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_epochs": 0, "max_forward_passes": 10},
        {"max_epochs": True, "max_forward_passes": 10},
        {"max_epochs": 5, "max_forward_passes": 0},
        {"max_epochs": 5, "max_forward_passes": False},
        {"max_epochs": 5, "max_forward_passes": 10, "max_wall_seconds": 0.0},
        {"max_epochs": 5, "max_forward_passes": 10, "max_wall_seconds": math.nan},
        {"max_epochs": 5, "max_forward_passes": 10, "max_wall_seconds": math.inf},
        {"max_epochs": 5, "max_forward_passes": 10, "max_wall_seconds": 10**400},
        {"max_epochs": 5, "max_forward_passes": 10, "max_edits": 0},
        {"max_epochs": 5, "max_forward_passes": 10, "max_edits": True},
        {"max_epochs": 5, "max_forward_passes": 10, "alpha": 0.0},
        {"max_epochs": 5, "max_forward_passes": 10, "alpha": 1.0},
        {"max_epochs": 5, "max_forward_passes": 10, "alpha": math.nan},
        {"max_epochs": 5, "max_forward_passes": 10, "min_snr": 0.0},
        {"max_epochs": 5, "max_forward_passes": 10, "min_snr": 1 + 2j},
        {"max_epochs": 5, "max_forward_passes": 10, "target_metric": math.inf},
        {"max_epochs": 5, "max_forward_passes": 10, "higher_is_better": 1},
        {"max_epochs": 5, "max_forward_passes": 10, "pathway": "gradient-free"},
    ],
)
def test_run_limits_rejects_invalid_inputs(kwargs: dict[str, object]) -> None:
    with pytest.raises(RunnerError):
        RunLimits(**kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- Submodular greedy


def test_submodular_greedy_bound_exact_conforti_cornuejols() -> None:
    # Modular limit c = 0 -> exact OPT
    assert submodular_greedy_bound(5, 0.0, 10.0) == 10.0
    assert submodular_greedy_bound(5, 0.0, 10.0, asymptotic=True) == 10.0
    # k = 1 -> (1 - (1 - c)) / c = 1.0 for every c in [0, 1]
    assert submodular_greedy_bound(1, 1.0, 7.5) == 7.5
    assert submodular_greedy_bound(1, 0.4, 7.5) == 7.5
    # Classical Nemhauser-Wolsey-Fisher case c = 1
    exact_c1 = submodular_greedy_bound(4, 1.0, 1.0)
    asymp_c1 = submodular_greedy_bound(4, 1.0, 1.0, asymptotic=True)
    assert math.isclose(exact_c1, 1.0 - (0.75**4), rel_tol=1e-12)
    assert math.isclose(asymp_c1, 1.0 - math.exp(-1.0), rel_tol=1e-12)
    assert exact_c1 > asymp_c1

    # General curvature c in (0, 1]: finite-k bound always dominates (1 - exp(-c)) / c
    for k in (1, 2, 5, 25, 1000):
        for c in (1e-10, 0.1, 0.5, 0.9, 1.0):
            finite_b = submodular_greedy_bound(k, c, 3.0)
            asymp_b = submodular_greedy_bound(k, c, 3.0, asymptotic=True)
            assert finite_b >= asymp_b - 1e-15
            assert finite_b <= 3.0 + 1e-15

    # -0.0 canonicalization
    z = submodular_greedy_bound(3, 0.5, -0.0)
    assert z == 0.0
    assert math.copysign(1.0, z) == 1.0


@pytest.mark.parametrize(
    ("k", "c", "opt"),
    [
        (0, 0.5, 1.0),
        (True, 0.5, 1.0),
        (3, -0.01, 1.0),
        (3, 1.01, 1.0),
        (3, math.nan, 1.0),
        (3, math.inf, 1.0),
        (3, 0.5, -1.0),
        (3, 0.5, 10**400),
        (3, 0.5, 1 + 0j),
    ],
)
def test_submodular_greedy_bound_rejects_invalid(k: object, c: object, opt: object) -> None:
    with pytest.raises(RunnerError):
        submodular_greedy_bound(k, c, opt)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- EditFamilyPrior


def test_edit_family_prior_kl_mirror_descent_and_hedge_regret() -> None:
    prior = EditFamilyPrior(DEFAULT_EDIT_FAMILIES, eta=0.5)
    assert prior.origin == "fitted"
    assert len(prior.weights) == len(DEFAULT_EDIT_FAMILIES)
    assert math.isclose(sum(prior.weights.values()), 1.0, abs_tol=1e-12)

    # Verify Theorem 4 exact KL mirror-descent Gibbs identity:
    # <g, p> + (1/eta) D_KL(p || q) == -(1/eta) ln Z + (1/eta) D_KL(p || p*)
    q = dict(prior.weights)
    losses = {
        "ridge_fit": 0.1,
        "null_space_fit": 0.4,
        "scale_region": 0.7,
        "exact_branch": 0.2,
        "polish": 0.9,
    }
    p_star = dict(prior.update(losses))
    z = math.fsum(q[f] * math.exp(-prior.eta * losses[f]) for f in DEFAULT_EDIT_FAMILIES)
    for f in DEFAULT_EDIT_FAMILIES:
        expected = q[f] * math.exp(-prior.eta * losses[f]) / z
        assert math.isclose(p_star[f], expected, rel_tol=1e-12, abs_tol=1e-12)

    # Check arbitrary candidate distribution p on the simplex
    cand = {
        "ridge_fit": 0.5,
        "null_space_fit": 0.2,
        "scale_region": 0.1,
        "exact_branch": 0.15,
        "polish": 0.05,
    }
    lhs = math.fsum(cand[f] * losses[f] for f in DEFAULT_EDIT_FAMILIES) + (
        1.0 / prior.eta
    ) * math.fsum(cand[f] * math.log(cand[f] / q[f]) for f in DEFAULT_EDIT_FAMILIES)
    kl_p_pstar = math.fsum(cand[f] * math.log(cand[f] / p_star[f]) for f in DEFAULT_EDIT_FAMILIES)
    rhs = -(1.0 / prior.eta) * math.log(z) + (1.0 / prior.eta) * kl_p_pstar
    assert kl_p_pstar >= 0.0
    assert math.isclose(lhs, rhs, rel_tol=1e-12, abs_tol=1e-12)

    # Verify Theorem 3 Hedge regret ceiling across 40 rounds
    for t in range(39):
        round_losses = {
            "ridge_fit": 0.1 if t % 2 == 0 else 0.2,
            "null_space_fit": 0.8,
            "scale_region": 0.9 if t % 3 else 0.1,
            "exact_branch": 0.3,
            "polish": 1.0,
        }
        prior.update(round_losses)

    expected_ceiling = math.log(len(DEFAULT_EDIT_FAMILIES)) / prior.eta + prior.eta * 40 / 8.0
    assert math.isclose(prior.regret_ceiling(), expected_ceiling, rel_tol=1e-12)
    assert prior.empirical_regret() <= prior.regret_ceiling() + 1e-12
    assert prior.ranked()[0][0] == "ridge_fit"

    doc = prior.to_json()
    assert doc["origin"] == "fitted"
    assert canonical_loads(canonical_dumps(doc))["rounds"] == 40


def test_edit_family_prior_update_family_and_validation() -> None:
    prior = EditFamilyPrior(("a", "b", "c"), horizon=10)
    prior.update_family("a", 0.0)
    assert prior.weights["a"] > prior.weights["b"]
    prior.update_family("b", 1.0)
    assert prior.weights["a"] > prior.weights["c"] > prior.weights["b"]

    with pytest.raises(RunnerError):
        EditFamilyPrior(())
    with pytest.raises(RunnerError):
        EditFamilyPrior(("a", "a"))
    with pytest.raises(RunnerError):
        EditFamilyPrior(("a", "b"), eta=0.0)
    with pytest.raises(RunnerError):
        EditFamilyPrior(("a", "b"), eta=True)  # type: ignore[arg-type]
    with pytest.raises(RunnerError):
        prior.update({"a": 0.5})  # missing keys
    with pytest.raises(RunnerError):
        prior.update([0.5, 1.5, 0.2])  # > 1.0
    with pytest.raises(RunnerError):
        prior.update_family("unknown", 0.5)
    with pytest.raises(RunnerError):
        prior.update_family("a", math.nan)


# --------------------------------------------------------------------------- AuthoringRun


def test_authoring_run_epoch_gating_and_no_raw_gate_leakage() -> None:
    limits = RunLimits(max_epochs=10, max_forward_passes=200, alpha=0.05)
    guard = _make_holdout_guard(n_items=80, threshold=0.7)
    run = AuthoringRun(limits, holdout_guard=guard)

    base, edit, controls = _strong_gate_scores(80)
    rec1 = run.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.82,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        forward_passes=10,
        dof_delta=1.5,
        notes="first strong edit",
    )
    assert isinstance(rec1, EpochRecord)
    assert rec1.committed is True
    assert rec1.control_verdict == "beat_controls"
    assert rec1.online_rejected is True
    assert isinstance(rec1.gate_decision, GateFeedback)
    assert rec1.gate_decision.decision == "pass"
    assert rec1.dof_count == 1.5
    # Verify no raw gate score fields exist on EpochRecord JSON
    rec_json = rec1.to_json()
    assert "raw_gate_score" not in rec_json
    assert "mean_gain_over_baseline" not in rec_json
    assert canonical_loads(canonical_dumps(rec_json))["committed"] is True

    # Raw gate diagnostics and holdout MUST stay locked while search is open
    with pytest.raises(RunnerError) as exc_sealed:
        run.sealed_gate_diagnostics()
    assert exc_sealed.value.code == "run.sealed"

    with pytest.raises(RunnerError) as exc_holdout:
        run.evaluate_holdout(0.9, config_digest="cfg-1")
    assert exc_holdout.value.code == "run.holdout_locked"

    # Reject when inference-only baseline already elicits the gain
    rec2 = run.record_epoch(
        edit_family="polish",
        practice_metric=0.83,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        inference_only_scores=edit,  # identical to edit -> elicited by inference-only!
        mechanical_edit_scores=[0.3] * 80,
        forward_passes=10,
    )
    assert rec2.committed is False
    assert rec2.control_verdict == "no_fix_found"

    # Close search -> unlock sealed diagnostics & single-use holdout
    summary = run.close_search(reason="done")
    assert isinstance(summary, RunSummary)
    assert summary.search_closed is True
    assert summary.n_committed == 1
    assert summary.n_rejected == 1
    assert summary.total_forward_passes == 20
    assert canonical_loads(canonical_dumps(summary.to_json()))["n_committed"] == 1

    sealed = run.sealed_gate_diagnostics()
    assert len(sealed) == 2
    assert math.isclose(sealed[0]["raw_gate_mean"], 0.85, rel_tol=1e-9)

    # Single-use holdout works once, refuses second call via HoldoutGuard
    dec = run.evaluate_holdout(0.88, config_digest="cfg-final")
    assert dec.passed is True
    with pytest.raises(HoldoutError):
        run.evaluate_holdout(0.88, config_digest="cfg-final-2")

    # Further edits refused after close_search
    with pytest.raises(RunnerError) as exc_closed:
        run.record_epoch(
            edit_family="ridge_fit",
            practice_metric=0.9,
            baseline_gate_scores=base,
            edit_gate_scores=edit,
            matched_control_scores=controls,
        )
    assert exc_closed.value.code == "run.closed"


def test_exploratory_branch_allows_dip_and_promotes_joint_transaction() -> None:
    limits = RunLimits(max_epochs=10, max_forward_passes=200, alpha=0.05)
    dof = DoFLedger()
    run = AuthoringRun(limits, dof_ledger=dof)

    b_rec = run.begin_exploratory_branch("exp/joint-fix", notes="two-step interacting edit")
    assert b_rec.action == "explore_branch"
    assert run.active_branch == "exp/joint-fix"

    # Step 1 dips practice metric temporarily — NOT killed!
    s1 = run.record_exploratory_step(
        edit_family="null_space_fit",
        practice_metric=0.30,
        forward_passes=5,
        dof_delta=1.0,
        notes="temporary dip on fault 1",
    )
    assert s1.action == "explore_branch"
    assert s1.gate_decision is None
    assert dof.dof == 0  # still staged, not committed yet

    # Step 2 completes fix and recovers
    s2 = run.record_exploratory_step(
        edit_family="scale_region",
        practice_metric=0.91,
        forward_passes=5,
        dof_delta=0.5,
        notes="joint recovery on fault 2",
    )
    assert s2.dof_count == 1.5

    # Promote joint branch transaction with full control + e-GAI gate
    base, edit, controls = _strong_gate_scores(80)
    prom = run.promote_exploratory_branch(
        practice_metric=0.91,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        forward_passes=10,
    )
    assert prom.action == "promote_branch"
    assert prom.committed is True
    assert run.active_branch is None
    assert dof.dof == 1.5
    assert run.summary().n_exploratory_promoted == 1


def test_exploratory_branch_failed_promotion_and_abort_discard_staged_dof() -> None:
    limits = RunLimits(max_epochs=10, max_forward_passes=200, alpha=0.05)
    dof = DoFLedger()
    run = AuthoringRun(limits, dof_ledger=dof)

    # Case 1: failed promotion rolls back
    run.begin_exploratory_branch("exp/bad")
    run.record_exploratory_step(edit_family="ridge_fit", practice_metric=0.4, dof_delta=2.0)
    base, edit, controls = _weak_gate_scores(40)
    rb = run.promote_exploratory_branch(
        practice_metric=0.45,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
    )
    assert rb.action == "rollback_branch"
    assert rb.committed is False
    assert run.active_branch is None
    assert dof.dof == 0

    # Case 2: explicit abort rolls back
    run.begin_exploratory_branch("exp/aborted")
    run.record_exploratory_step(edit_family="polish", practice_metric=0.2, dof_delta=3.0)
    ab = run.abort_exploratory_branch(notes="dead end")
    assert ab.action == "rollback_branch"
    assert run.active_branch is None
    assert dof.dof == 0


def test_exploratory_branch_store_hook(tmp_path: Path) -> None:
    with Store.init(tmp_path) as store:
        c0 = _make_commit(store, (), "root")
        store.update_ref("main", c0, expected=None, author="tester", message="init")

        limits = RunLimits(max_epochs=10, max_forward_passes=100, alpha=0.05)
        run = AuthoringRun(limits, store=store, store_author="runner")

        # Branch -> commit -> promote advances main
        run.begin_exploratory_branch("exp/promote-me")
        assert "exp/promote-me" in store.branches()
        c1 = _make_commit(store, (c0,), "step1")
        store.update_ref("exp/promote-me", c1, expected=c0, author="tester", message="step1")
        run.record_exploratory_step(edit_family="ridge_fit", practice_metric=0.9)
        base, edit, controls = _strong_gate_scores(80)
        prom = run.promote_exploratory_branch(
            practice_metric=0.9,
            baseline_gate_scores=base,
            edit_gate_scores=edit,
            matched_control_scores=controls,
        )
        assert prom.committed is True
        assert store.resolve("main") == c1

        # Branch -> abort deletes exploratory branch without touching main
        run.begin_exploratory_branch("exp/abort-me")
        assert "exp/abort-me" in store.branches()
        run.abort_exploratory_branch()
        assert "exp/abort-me" not in store.branches()
        assert store.resolve("main") == c1


def test_voi_stopping_and_acquire_recommendation() -> None:
    now = [100.0]
    limits = RunLimits(
        max_epochs=5,
        max_forward_passes=50,
        max_wall_seconds=60.0,
        max_edits=3,
        target_metric=0.95,
    )
    run = AuthoringRun(limits, clock=lambda: now[0])

    # Positive net VoI -> continue
    rec_cont = run.recommend_next_action(
        prior_sigma=0.2, obs_noise_tau=0.05, gap_delta=0.0, step_cost=0.01
    )
    assert isinstance(rec_cont, ActionRecommendation)
    assert rec_cont.action == "continue"
    assert rec_cont.voi is not None
    assert not rec_cont.voi.should_stop

    # Underpowered panel -> acquire
    rec_acq = run.recommend_next_action(
        prior_sigma=0.2,
        obs_noise_tau=0.05,
        gap_delta=0.0,
        step_cost=0.01,
        panel_underpowered=True,
    )
    assert rec_acq.action == "acquire"

    # VoI below step cost -> stop
    rec_voi_stop = run.recommend_next_action(
        prior_sigma=0.01, obs_noise_tau=0.5, gap_delta=0.2, step_cost=0.05
    )
    assert rec_voi_stop.action == "stop"
    assert rec_voi_stop.reason == "voi_below_step_cost"

    # Acquire action resets inconclusive streak
    acq_rec = run.record_acquire(forward_passes=5, notes="expand gate panel")
    assert acq_rec.action == "acquire"

    # Wall clock expiry -> stop
    now[0] = 200.0
    rec_wall = run.recommend_next_action()
    assert rec_wall.action == "stop"
    assert rec_wall.reason == "max_wall_seconds_reached"


def test_meter_forward_and_training_free_certification() -> None:
    model = nn.Linear(4, 2)
    x = torch.randn(2, 4)

    limits = RunLimits(max_epochs=5, max_forward_passes=3, pathway="no-training-observed")
    run = AuthoringRun(limits)

    with run.meter_forward(model) as meter:
        _ = model(x)
        _ = model(x)
    assert meter.count == 2
    assert run.remaining_forward_passes == 1

    with run.meter_forward(model):
        _ = model(x)
        with pytest.raises(BudgetError):
            _ = model(x)  # exceeds remaining 1

    # Training-free certification passes on inference
    v_clean = run.certify_step_training_free(lambda: model(x), model=model)
    assert v_clean.verdict == "no-training-observed"

    # Gradient training under no-training-observed raises pathway violation
    def _train_step() -> None:
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        out = model(x).sum()
        out.backward()
        opt.step()

    with pytest.raises(RunnerError) as exc_path:
        run.certify_step_training_free(_train_step, model=model)
    assert exc_path.value.code == "run.pathway_violation"

    # Allowed under write-then-polish pathway
    run_polish = AuthoringRun(
        RunLimits(max_epochs=5, max_forward_passes=10, pathway="write-then-polish")
    )
    v_trained = run_polish.certify_step_training_free(_train_step, model=model)
    assert v_trained.verdict == "trained"


def test_lower_is_better_metric_handling() -> None:
    limits = RunLimits(max_epochs=5, max_forward_passes=100, higher_is_better=False)
    run = AuthoringRun(limits)
    n = 80
    # Lower loss is better: edit (0.1) improves over baseline (0.8) and controls (0.78)
    rec = run.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.12,
        baseline_gate_scores=[0.8] * n,
        edit_gate_scores=[0.1] * n,
        matched_control_scores={"random": [0.78] * n},
    )
    assert rec.committed is True
    assert rec.gate_decision is not None
    assert rec.gate_decision.decision == "pass"


def test_edit_family_prior_long_horizon_and_nonuniform_initial_weights() -> None:
    prior = EditFamilyPrior(
        ("f0", "f1", "f2"),
        eta=0.25,
        initial_weights={"f0": 0.1, "f1": 0.3, "f2": 0.6},
    )
    assert math.isclose(sum(prior.weights.values()), 1.0, abs_tol=1e-12)
    for t in range(1000):
        # f0 is best even though it started with smallest prior weight
        losses = [0.05 if t % 5 else 0.1, 0.7, 0.9]
        prior.update(losses)
    assert all(math.isfinite(w) and w >= 0.0 for w in prior.weights.values())
    assert math.isclose(sum(prior.weights.values()), 1.0, abs_tol=1e-12)
    assert prior.ranked()[0][0] == "f0"
    assert prior.empirical_regret() <= prior.regret_ceiling() + 1e-12


def test_authoring_run_budgets_target_inconclusive_and_branch_guards() -> None:
    limits = RunLimits(
        max_epochs=6,
        max_forward_passes=30,
        max_edits=2,
        target_metric=0.95,
    )
    run = AuthoringRun(
        limits,
        gate_threshold=0.5,
        gate_inconclusive_band=0.1,
        gate_bucket_edges=(0.25, 0.5, 0.75),
    )

    # Opening branch and trying to promote with 0 steps or close_search must raise run.branch
    run.begin_exploratory_branch("exp/empty")
    with pytest.raises(RunnerError) as exc_empty:
        run.promote_exploratory_branch(
            practice_metric=0.5,
            baseline_gate_scores=[0.2] * 40,
            edit_gate_scores=[0.8] * 40,
            matched_control_scores={"c": [0.2] * 40},
        )
    assert exc_empty.value.code == "run.branch"

    with pytest.raises(RunnerError) as exc_close:
        run.close_search()
    assert exc_close.value.code == "run.branch"
    run.abort_exploratory_branch()

    # Repeated inconclusive verdicts trigger acquire recommendation
    n = 40
    run.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.55,
        baseline_gate_scores=[0.48] * n,
        edit_gate_scores=[0.52] * n,  # within inconclusive_band=0.1 of threshold 0.5
        matched_control_scores={"c": [0.49] * n},
        forward_passes=5,
    )
    rec_acq = run.recommend_next_action(inconclusive_patience=1)
    assert rec_acq.action == "acquire"
    assert rec_acq.reason == "repeated_inconclusive_verdicts"

    # Second edit hits target_metric and exhausts max_edits=2
    run.record_epoch(
        edit_family="polish",
        practice_metric=0.96,
        baseline_gate_scores=[0.2] * n,
        edit_gate_scores=[0.85] * n,
        matched_control_scores={"c": [0.2] * n},
        forward_passes=5,
    )
    rec_stop = run.recommend_next_action()
    assert rec_stop.action == "stop"
    assert rec_stop.reason == "max_edits_reached"

    # Third edit rejected by max_edits budget
    with pytest.raises(RunnerError) as exc_bud:
        run.record_epoch(
            edit_family="polish",
            practice_metric=0.97,
            baseline_gate_scores=[0.2] * n,
            edit_gate_scores=[0.85] * n,
            matched_control_scores={"c": [0.2] * n},
            forward_passes=5,
        )
    assert exc_bud.value.code == "run.budget"
