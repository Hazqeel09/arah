"""Tests for arah.run.loop (RunLimits, EditFamilyPrior, submodular_greedy_bound, AuthoringRun)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import BudgetError, HoldoutError, RunnerError
from arah.eval.sequential import grapa_eprocess, paired_eb_eprocess
from arah.eval.tiers import GateFeedback, HoldoutGuard, TierItem, split_tiers
from arah.meter import DoFLedger
from arah.run.brief import build_epoch_brief
from arah.run.loop import (
    DEFAULT_EDIT_FAMILIES,
    ActionRecommendation,
    AuthoringRun,
    EditFamilyPrior,
    EpochRecord,
    RunLimits,
    RunSummary,
    UCB1EditPrior,
    UCB1RegretReport,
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


# --------------------------------------------------------------------------- Regression tests


def test_submodular_greedy_bound_huge_k_and_underflow() -> None:
    # Huge k = 10**400 must not overflow float conversion
    res_huge_c1 = submodular_greedy_bound(10**400, 1.0, 1.0)
    assert math.isclose(res_huge_c1, 1.0 - math.exp(-1.0), rel_tol=1e-15)
    res_huge_c05 = submodular_greedy_bound(10**400, 0.5, 2.0)
    assert math.isclose(res_huge_c05, (-math.expm1(-0.5) / 0.5) * 2.0, rel_tol=1e-15)

    # Underflow case: c / k == 0.0 or k >= 2**54
    assert submodular_greedy_bound(10**308, 1e-100, 1.0) == 1.0
    assert submodular_greedy_bound(2, 5e-324, 1.0) == 1.0

    # Strict finite-k >= asymptotic guarantee across boundary k values and tiny curvature
    for k in (1, 2, 10, (1 << 53) - 1, 1 << 53, 1 << 54, 10**308, 10**400):
        for c in (1e-100, 1e-12, 1e-6, 0.1, 0.5, 1.0):
            finite_b = submodular_greedy_bound(k, c, 1.0)
            asymp_b = submodular_greedy_bound(k, c, 1.0, asymptotic=True)
            assert math.isfinite(finite_b)
            assert finite_b >= asymp_b
            assert finite_b <= 1.0


def test_edit_family_prior_provenance_overflow_and_centered_loss_reversal() -> None:
    prior = EditFamilyPrior(("a", "b"), eta=0.5)
    assert prior.origin == "fitted"
    with pytest.raises(AttributeError):
        prior.origin = "exact"  # type: ignore[misc]

    # Normalized initial_weights underflow -> RunnerError (not raw ValueError)
    with pytest.raises(RunnerError):
        EditFamilyPrior(("a", "b"), initial_weights=[1e-300, 1e100])

    # Huge horizon -> RunnerError (not raw OverflowError)
    with pytest.raises(RunnerError):
        EditFamilyPrior(("a", "b"), horizon=10**400)

    # Huge rounds in regret_ceiling -> RunnerError (not raw OverflowError)
    with pytest.raises(RunnerError):
        prior.regret_ceiling(rounds=10**400)

    # Huge eta regret_ceiling computes (eta / 8.0) * rounds without spurious overflow
    huge_eta_prior = EditFamilyPrior(("a", "b"), eta=1e308)
    ceil_2 = huge_eta_prior.regret_ceiling(rounds=2)
    assert math.isfinite(ceil_2)
    assert math.isclose(ceil_2, 2.5e307, rel_tol=1e-12)

    # Huge eta=1e308 must NOT permanently poison log-weights to -inf when losses reverse
    huge_eta_prior.update({"a": 1.0, "b": 0.0})
    huge_eta_prior.update({"a": 1.0, "b": 0.0})
    assert huge_eta_prior.weights["a"] == 0.0
    assert huge_eta_prior.weights["b"] == 1.0

    # Reverse losses so "a" becomes strictly better in cumulative loss
    huge_eta_prior.update({"a": 0.0, "b": 1.0})
    huge_eta_prior.update({"a": 0.0, "b": 1.0})
    assert math.isclose(huge_eta_prior.weights["a"], 0.5, abs_tol=1e-12)
    assert math.isclose(huge_eta_prior.weights["b"], 0.5, abs_tol=1e-12)

    huge_eta_prior.update({"a": 0.0, "b": 1.0})
    assert huge_eta_prior.weights["a"] == 1.0
    assert huge_eta_prior.weights["b"] == 0.0
    assert all(math.isfinite(w) for w in huge_eta_prior.weights.values())


def test_exploratory_branch_detached_head_cleanup_and_promotion(tmp_path: Path) -> None:
    with Store.init(tmp_path) as store:
        c0 = _make_commit(store, (), "root")
        store.update_ref("main", c0, expected=None, author="tester", message="init")
        store.set_head(c0)  # Detached HEAD
        assert store.head().branch is None
        assert store.head().commit == c0

        limits = RunLimits(max_epochs=10, max_forward_passes=100, alpha=0.05)
        run = AuthoringRun(limits, store=store, store_author="runner")

        # Abort while HEAD was switched onto the exploratory branch -> restores detached HEAD to c0
        run.begin_exploratory_branch("exp/detached-abort")
        store.set_head("exp/detached-abort")
        c_ab = _make_commit(store, (c0,), "aborted-step")
        store.update_ref("exp/detached-abort", c_ab, expected=c0, author="tester", message="step")
        run.abort_exploratory_branch()
        assert "exp/detached-abort" not in store.branches()
        assert store.head().branch is None
        assert store.head().commit == c0

        # Failed promotion while HEAD switched onto branch -> deletes branch & restores c0
        run.begin_exploratory_branch("exp/detached-fail")
        store.set_head("exp/detached-fail")
        run.record_exploratory_step(edit_family="ridge_fit", practice_metric=0.4)
        base_w, edit_w, ctrl_w = _weak_gate_scores(40)
        rb = run.promote_exploratory_branch(
            practice_metric=0.4,
            baseline_gate_scores=base_w,
            edit_gate_scores=edit_w,
            matched_control_scores=ctrl_w,
        )
        assert rb.committed is False
        assert "exp/detached-fail" not in store.branches()
        assert store.head().branch is None
        assert store.head().commit == c0

        # Successful promotion while HEAD switched onto branch -> restores detached HEAD to tip c1
        run.begin_exploratory_branch("exp/detached-promote")
        store.set_head("exp/detached-promote")
        c1 = _make_commit(store, (c0,), "promoted-step")
        store.update_ref(
            "exp/detached-promote", c1, expected=c0, author="tester", message="promoted"
        )
        run.record_exploratory_step(edit_family="ridge_fit", practice_metric=0.9)
        base_s, edit_s, ctrl_s = _strong_gate_scores(80)
        prom = run.promote_exploratory_branch(
            practice_metric=0.9,
            baseline_gate_scores=base_s,
            edit_gate_scores=edit_s,
            matched_control_scores=ctrl_s,
        )
        assert prom.committed is True
        assert store.head().branch is None
        assert store.head().commit == c1


def test_dof_name_prevalidation_atomicity() -> None:
    limits = RunLimits(max_epochs=10, max_forward_passes=100, max_edits=10, alpha=0.05)
    dof = DoFLedger()
    dof.fitted("taken_param", 1.0)
    run = AuthoringRun(limits, dof_ledger=dof)

    wealth_before = run.remaining_alpha_wealth
    base, edit, controls = _strong_gate_scores(80)

    # Duplicate dof_name on record_epoch fails atomically before gate/controller/counter mutation
    with pytest.raises(RunnerError) as exc_rec:
        run.record_epoch(
            edit_family="ridge_fit",
            practice_metric=0.85,
            baseline_gate_scores=base,
            edit_gate_scores=edit,
            matched_control_scores=controls,
            forward_passes=7,
            dof_delta=1.0,
            dof_name="taken_param",
        )
    assert exc_rec.value.code == "run.dof"
    assert run.remaining_alpha_wealth == wealth_before
    assert len(run.epochs) == 0
    assert run.remaining_edits == 10
    assert run.remaining_forward_passes == 100
    assert run.prior.rounds == 0
    assert dof.dof == 1

    # Duplicate dof_name on record_exploratory_step (both against ledger & staged branch) is atomic
    run.begin_exploratory_branch("exp/dof-atomic")
    epochs_after_begin = len(run.epochs)
    with pytest.raises(RunnerError) as exc_step_ledger:
        run.record_exploratory_step(
            edit_family="ridge_fit",
            practice_metric=0.5,
            forward_passes=5,
            dof_delta=1.0,
            dof_name="taken_param",
        )
    assert exc_step_ledger.value.code == "run.dof"
    assert len(run.epochs) == epochs_after_begin
    assert run.remaining_edits == 10
    assert run.remaining_forward_passes == 100

    run.record_exploratory_step(
        edit_family="ridge_fit",
        practice_metric=0.6,
        forward_passes=4,
        dof_delta=1.0,
        dof_name="staged_param",
    )
    epochs_after_step1 = len(run.epochs)
    with pytest.raises(RunnerError) as exc_step_dup:
        run.record_exploratory_step(
            edit_family="polish",
            practice_metric=0.7,
            forward_passes=3,
            dof_delta=0.5,
            dof_name="staged_param",
        )
    assert exc_step_dup.value.code == "run.dof"
    assert len(run.epochs) == epochs_after_step1
    assert run.remaining_edits == 9
    assert run.remaining_forward_passes == 96

    # External conflict introduced before promote_exploratory_branch fails atomically before gate
    dof.fitted("staged_param", 2.0)
    wealth_before_prom = run.remaining_alpha_wealth
    with pytest.raises(RunnerError) as exc_prom:
        run.promote_exploratory_branch(
            practice_metric=0.9,
            baseline_gate_scores=base,
            edit_gate_scores=edit,
            matched_control_scores=controls,
            forward_passes=8,
        )
    assert exc_prom.value.code == "run.dof"
    assert run.remaining_alpha_wealth == wealth_before_prom
    assert len(run.epochs) == epochs_after_step1
    assert run.remaining_forward_passes == 96
    assert run.active_branch == "exp/dof-atomic"
    assert dof.dof == 3


@pytest.mark.parametrize("bad_ctrl", [{"ctrl": 123}, {"ctrl": "abc"}, {"ctrl": None}, {"ctrl": []}])
def test_lower_is_better_negate_scores_rejects_non_sequence_mapping_values(
    bad_ctrl: dict[str, object],
) -> None:
    run = AuthoringRun(RunLimits(max_epochs=5, max_forward_passes=50, higher_is_better=False))
    with pytest.raises(RunnerError):
        run.record_epoch(
            edit_family="ridge_fit",
            practice_metric=0.1,
            baseline_gate_scores=[0.8] * 40,
            edit_gate_scores=[0.1] * 40,
            matched_control_scores=bad_ctrl,  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------- Multi-objective gating


def test_multi_objective_constrained_epoch_gating_pareto_routes() -> None:
    limits = RunLimits(max_epochs=12, max_forward_passes=200, alpha=0.05)
    run = AuthoringRun(limits)

    base, edit, controls = _strong_gate_scores(80)
    c_base_ok = [0.80] * 80
    c_edit_same = [0.80] * 80
    c_edit_worse = [0.35] * 80
    c_base_bad = [0.20] * 80
    c_edit_fixed = [0.85] * 80

    # Route (a): Strong primary improvement + constraints unchanged -> COMMITS ("primary")
    r_a = run.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.85,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        constraint_baseline_scores=c_base_ok,
        constraint_edit_scores=c_edit_same,
    )
    assert r_a.committed is True
    assert r_a.pareto_commit_mode == "primary"
    assert r_a.constraint_e_value is not None
    assert "raw_gate_mean" not in r_a.to_json()

    # Route (a) blocked: Strong primary improvement BUT constraints degrade -> REJECTED!
    r_bad_c = run.record_epoch(
        edit_family="scale_region",
        practice_metric=0.90,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        constraint_baseline_scores=c_base_ok,
        constraint_edit_scores=c_edit_worse,
    )
    assert r_bad_c.committed is False
    assert r_bad_c.pareto_commit_mode is None
    assert r_bad_c.online_rejected is False

    # Route (b): Primary maintained within primary_non_inferiority_tol (0.05) while constraints
    # significantly improve -> COMMITS ("constraint_pareto") when formally NI-certified!
    n_ni = 450
    p_base = [0.80] * n_ni
    p_edit_within_tol = [0.77] * n_ni  # -0.03 drop, well inside tol=0.05
    p_ctrl = {"random_overlay": [0.80] * n_ni}
    c_base_bad_ni = [0.20] * n_ni
    c_edit_fixed_ni = [0.85] * n_ni
    r_b = run.record_epoch(
        edit_family="null_space_fit",
        practice_metric=0.77,
        baseline_gate_scores=p_base,
        edit_gate_scores=p_edit_within_tol,
        matched_control_scores=p_ctrl,
        constraint_baseline_scores=c_base_bad_ni,
        constraint_edit_scores=c_edit_fixed_ni,
        primary_non_inferiority_tol=0.05,
    )
    assert r_b.committed is True
    assert r_b.pareto_commit_mode == "constraint_pareto"
    assert r_b.constraint_e_value is not None
    assert r_b.constraint_e_value > 100.0

    # Route (b) blocked: Primary drops BEYOND primary_non_inferiority_tol -> REJECTED!
    p_edit_too_low = [0.60] * n_ni  # -0.20 drop > tol=0.05
    r_b_fail = run.record_epoch(
        edit_family="polish",
        practice_metric=0.60,
        baseline_gate_scores=p_base,
        edit_gate_scores=p_edit_too_low,
        matched_control_scores=p_ctrl,
        constraint_baseline_scores=c_base_bad_ni,
        constraint_edit_scores=c_edit_fixed_ni,
        primary_non_inferiority_tol=0.05,
    )
    assert r_b_fail.committed is False
    assert r_b_fail.pareto_commit_mode is None

    # Simultaneous primary + constraint improvement -> COMMITS ("both")
    r_both = run.record_epoch(
        edit_family="exact_branch",
        practice_metric=0.92,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        constraint_baseline_scores=c_base_bad,
        constraint_edit_scores=c_edit_fixed,
    )
    assert r_both.committed is True
    assert r_both.pareto_commit_mode == "both"

    # Single-metric call without constraints keeps exact v1 JSON schema (no pareto keys)
    r_single = run.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.93,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
    )
    assert r_single.committed is True
    assert r_single.pareto_commit_mode is None
    assert r_single.constraint_e_value is None
    single_json = r_single.to_json()
    assert "pareto_commit_mode" not in single_json
    assert "constraint_e_value" not in single_json

    # Close search and verify sealed constraint diagnostics include both tolerances & certification
    summary = run.close_search(reason="done")
    assert summary.n_committed == 4
    assert summary.n_rejected == 2
    sealed = run.sealed_gate_diagnostics()
    assert "constraint_gate" in sealed[0]
    assert sealed[0]["constraint_gate"]["constraint_non_inferiority_tol"] == 0.0
    assert sealed[0]["constraint_gate"]["primary_non_inferiority_tol"] == 0.0
    assert sealed[0]["constraint_gate"]["pareto_ni_certified"] is False
    assert sealed[2]["constraint_gate"]["pareto_commit_mode"] == "constraint_pareto"
    assert sealed[2]["constraint_gate"]["primary_non_inferiority_tol"] == 0.05
    assert sealed[2]["constraint_gate"]["constraint_non_inferiority_tol"] == 0.0
    assert "constraint_gate" not in sealed[5]
    json.dumps(summary.to_json(), allow_nan=False)
    json.dumps(list(sealed), allow_nan=False)


def test_multi_objective_lower_is_better_and_atomic_validation() -> None:
    limits = RunLimits(max_epochs=6, max_forward_passes=100, alpha=0.05, higher_is_better=False)
    run = AuthoringRun(limits)

    # Lower-is-better primary (loss 0.50 -> 0.52, within tol 0.05) + lower-is-better constraint
    # (violation rate drops 0.80 -> 0.15) -> Pareto constraint fix commits!
    n_ni = 350
    rec = run.record_epoch(
        edit_family="null_space_fit",
        practice_metric=0.52,
        baseline_gate_scores=[0.50] * n_ni,
        edit_gate_scores=[0.52] * n_ni,
        matched_control_scores={"ctrl": [0.50] * n_ni},
        constraint_baseline_scores=[0.80] * n_ni,
        constraint_edit_scores=[0.15] * n_ni,
        primary_non_inferiority_tol=0.05,
        constraint_higher_is_better=False,
    )
    assert rec.committed is True
    assert rec.pareto_commit_mode == "constraint_pareto"

    # Atomicity: invalid constraint args do NOT mutate epochs, edits, or online wealth
    wealth_before = run.remaining_alpha_wealth
    epochs_before = len(run.epochs)
    with pytest.raises(RunnerError):
        run.record_epoch(
            edit_family="ridge_fit",
            practice_metric=0.4,
            baseline_gate_scores=[0.5] * 40,
            edit_gate_scores=[0.2] * 40,
            matched_control_scores={"ctrl": [0.5] * 40},
            constraint_baseline_scores=[0.5] * 40,
            constraint_edit_scores=None,
        )
    with pytest.raises(RunnerError):
        run.record_epoch(
            edit_family="ridge_fit",
            practice_metric=0.4,
            baseline_gate_scores=[0.5] * 40,
            edit_gate_scores=[0.2] * 40,
            matched_control_scores={"ctrl": [0.5] * 40},
            constraint_baseline_scores=[0.5] * 40,
            constraint_edit_scores=[0.5] * 39,
        )
    with pytest.raises(RunnerError):
        run.record_epoch(
            edit_family="ridge_fit",
            practice_metric=0.4,
            baseline_gate_scores=[0.5] * 40,
            edit_gate_scores=[0.2] * 40,
            matched_control_scores={"ctrl": [0.5] * 40},
            constraint_baseline_scores=[0.5] * 40,
            constraint_edit_scores=[0.5] * 40,
            primary_non_inferiority_tol=-0.01,
        )
    assert run.remaining_alpha_wealth == wealth_before
    assert len(run.epochs) == epochs_before


# --------------------------------------------------------------------------- UCB1EditPrior


def test_ucb1_edit_prior_exact_index_pseudo_regret_and_pull_ceiling() -> None:
    c_val = math.sqrt(2.0)
    ucb = UCB1EditPrior(("a", "b", "c"), c=c_val)
    assert ucb.origin == "fitted"
    assert ucb.rounds == 0

    # Unpulled arms have +inf UCB score and are explored in family order
    init_scores = ucb.ucb_scores()
    assert all(math.isinf(init_scores[f]) for f in ("a", "b", "c"))
    assert ucb.select() == "a"
    assert ucb.ranked()[0][0] == "a"
    assert all(math.isfinite(w) for _, w in ucb.ranked())

    ucb.update("a", 0.9)
    assert ucb.select() == "b"
    ucb.update("b", 0.3)
    assert ucb.select() == "c"
    ucb.update("c", 0.5)
    assert ucb.rounds == 3

    # Exact UCB1 formula: mu_hat_i + c * sqrt(ln(t) / n_i)
    scores = ucb.ucb_scores()
    expected_bonus = c_val * math.sqrt(math.log(3.0) / 1.0)
    assert scores["a"] == pytest.approx(0.9 + expected_bonus, rel=1e-12)
    assert scores["b"] == pytest.approx(0.3 + expected_bonus, rel=1e-12)
    assert scores["c"] == pytest.approx(0.5 + expected_bonus, rel=1e-12)
    assert ucb.select() == "a"
    assert ucb.ranked()[0][0] == "a"

    # Run deterministic stochastic bandit simulation over 300 rounds
    true_means = {"a": 0.85, "b": 0.30, "c": 0.55}
    for step in range(297):
        arm = ucb.select()
        # Deterministic zero-mean bounded perturbation around true mean
        jitter = 0.05 if step % 2 == 0 else -0.05
        ucb.update(arm, max(0.0, min(1.0, true_means[arm] + jitter)))

    assert ucb.rounds == 300
    assert ucb.counts["a"] > ucb.counts["c"] > ucb.counts["b"]

    # Exact Theorem 1 pseudo-regret identity: sum_i n_i*(mu* - mu_i) == T*mu* - sum_i n_i*mu_i
    decomp = ucb.regret_decomposition(true_means)
    assert isinstance(decomp, UCB1RegretReport)
    mu_star = 0.85
    direct_regret = 300 * mu_star - sum(ucb.counts[f] * true_means[f] for f in ("a", "b", "c"))
    assert decomp.total_pseudo_regret == pytest.approx(direct_regret, rel=1e-12)
    assert ucb.pseudo_regret(true_means) == pytest.approx(direct_regret, rel=1e-12)
    assert decomp.optimal_families == ("a",)
    assert decomp.gaps["a"] == 0.0
    assert decomp.gaps["b"] == pytest.approx(0.55, rel=1e-12)
    assert decomp.gaps["c"] == pytest.approx(0.30, rel=1e-12)

    # Exact Theorem 2 suboptimal-arm pull ceiling: 4 * c^2 * ln(t) / Delta^2
    for arm in ("b", "c"):
        delta = mu_star - true_means[arm]
        expected_ceil = 4.0 * (c_val**2) * math.log(300.0) / (delta**2)
        assert ucb.suboptimal_pull_ceiling(delta) == pytest.approx(expected_ceil, rel=1e-12)
        assert decomp.suboptimal_pull_ceilings[arm] == pytest.approx(expected_ceil, rel=1e-12)
        assert ucb.counts[arm] <= expected_ceil + 5.0

    # Canonical JSON serialization
    doc = ucb.to_json()
    assert doc["origin"] == "fitted"
    assert canonical_loads(canonical_dumps(doc))["rounds"] == 300
    assert canonical_loads(canonical_dumps(decomp.to_json()))["rounds"] == 300


def test_ucb1_edit_prior_integrates_with_authoring_run_and_brief() -> None:
    limits = RunLimits(max_epochs=6, max_forward_passes=100, alpha=0.05)
    ucb = UCB1EditPrior(DEFAULT_EDIT_FAMILIES)
    run = AuthoringRun(limits, prior=ucb)

    # Even before all arms are pulled, build_epoch_brief succeeds with finite rankings
    brief0 = build_epoch_brief(run)
    assert brief0.edit_family_rankings[0][0] == ucb.select()

    base, edit, controls = _strong_gate_scores(80)
    run.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.85,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
    )
    assert ucb.counts["ridge_fit"] == 1
    assert ucb.mean_rewards["ridge_fit"] == 1.0
    brief1 = build_epoch_brief(run)
    assert all(math.isfinite(w) for _, w in brief1.edit_family_rankings)

    # Validation checks
    with pytest.raises(RunnerError):
        UCB1EditPrior(())
    with pytest.raises(RunnerError):
        UCB1EditPrior(("a", "a"))
    with pytest.raises(RunnerError):
        UCB1EditPrior(("a", "b"), c=0.0)
    with pytest.raises(RunnerError):
        UCB1EditPrior(("a", "b"), c=True)  # type: ignore[arg-type]
    with pytest.raises(RunnerError):
        ucb.update("nonexistent", 0.5)
    with pytest.raises(RunnerError):
        ucb.update("ridge_fit", 1.5)
    with pytest.raises(RunnerError):
        ucb.update("ridge_fit", math.nan)
    with pytest.raises(RunnerError):
        ucb.suboptimal_pull_ceiling(0.0)
    with pytest.raises(RunnerError):
        ucb.pseudo_regret({"only": 0.5})


def test_ucb1_strict_json_rounds_zero_and_small_c_regret_bound() -> None:
    # Strict RFC-8259 JSON (allow_nan=False) at t=0, t=1, and t=K
    ucb0 = UCB1EditPrior(("a", "b", "c"), c=math.sqrt(2.0))
    assert all(math.isinf(v) for v in ucb0.ucb_scores().values())
    doc0 = ucb0.to_json()
    assert doc0["ucb_scores"] == {"a": None, "b": None, "c": None}
    json.dumps(doc0, allow_nan=False)

    # rounds == 0 consistency between suboptimal_pull_ceiling and regret_decomposition
    true_means = {"a": 0.9, "b": 0.4, "c": 0.1}
    assert ucb0.suboptimal_pull_ceiling(0.5) == 0.0
    assert ucb0.suboptimal_pull_ceiling(0.5, rounds=0) == 0.0
    decomp0 = ucb0.regret_decomposition(true_means)
    assert decomp0.rounds == 0
    assert decomp0.regret_upper_bound == 0.0
    assert dict(decomp0.suboptimal_pull_ceilings) == {"b": 0.0, "c": 0.0}
    assert decomp0.asymptotic_bound_valid is True
    json.dumps(decomp0.to_json(), allow_nan=False)

    ucb0.update("a", 0.8)
    doc1 = ucb0.to_json()
    assert doc1["ucb_scores"]["a"] is not None
    assert math.isfinite(doc1["ucb_scores"]["a"])
    assert doc1["ucb_scores"]["b"] is None
    assert doc1["ucb_scores"]["c"] is None
    json.dumps(doc1, allow_nan=False)

    # Small c < sqrt(2): adversarial early unlucky pull of optimal arm causes linear regret;
    # certified finite-horizon Hoeffding bound MUST bound empirical pseudo-regret!
    ucb_small = UCB1EditPrior(("opt", "bad"), c=0.05)
    ucb_small.update("opt", 0.0)  # unlucky first draw of optimal arm (mu=0.9)
    ucb_small.update("bad", 0.3)  # lucky first draw of suboptimal arm (mu=0.1)
    for _ in range(498):
        arm = ucb_small.select()
        ucb_small.update(arm, 0.9 if arm == "opt" else 0.3)
    decomp_small = ucb_small.regret_decomposition({"opt": 0.9, "bad": 0.1})
    assert decomp_small.rounds == 500
    assert decomp_small.asymptotic_bound_valid is False
    assert decomp_small.total_pseudo_regret > 300.0
    assert decomp_small.regret_upper_bound >= decomp_small.total_pseudo_regret
    json.dumps(decomp_small.to_json(), allow_nan=False)

    # Large horizon for 0 < c < sqrt(2) uses fast analytical tail without hanging
    decomp_huge = ucb_small.regret_decomposition({"opt": 0.9, "bad": 0.1}, rounds=1_000_000)
    assert math.isfinite(decomp_huge.regret_upper_bound)
    assert decomp_huge.asymptotic_bound_valid is False
    json.dumps(decomp_huge.to_json(), allow_nan=False)


def test_constrained_gating_ctol_regression_matched_controls_method_and_branch() -> None:
    # HIGH 6: c_tol > 0 allows small constraint dip strictly inside c_tol (mu0=c_tol, NOT 0.0)
    n = 200
    base, edit, controls = _strong_gate_scores(n)
    run = AuthoringRun(RunLimits(max_epochs=10, max_forward_passes=100, alpha=0.05))
    r_within_c = run.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.9,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        constraint_baseline_scores=[0.80] * n,
        constraint_edit_scores=[0.78] * n,  # -0.02 dip, well inside c_tol=0.12
        constraint_non_inferiority_tol=0.12,
        primary_non_inferiority_tol=0.12,
    )
    assert r_within_c.committed is True
    assert r_within_c.pareto_commit_mode == "primary"

    # c_tol >= -c_lo_val (boundary) does not crash regression or NI e-process
    r_wide_c = run.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.9,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        constraint_baseline_scores=[0.80] * n,
        constraint_edit_scores=[0.50] * n,
        constraint_non_inferiority_tol=1.5,
        primary_non_inferiority_tol=0.12,
    )
    assert r_wide_c.committed is True

    # HIGH 7: Route B NEVER bypasses matched controls or inference-only controls
    c_base_bad = [0.20] * n
    c_edit_fixed = [0.85] * n
    r_bypass_ctrl = run.record_epoch(
        edit_family="null_space_fit",
        practice_metric=0.5,
        baseline_gate_scores=[0.50] * n,
        edit_gate_scores=[0.50] * n,  # equals baseline
        matched_control_scores={"strong_ctrl": [0.75] * n},  # edit is -0.25 worse than control!
        constraint_baseline_scores=c_base_bad,
        constraint_edit_scores=c_edit_fixed,
        primary_non_inferiority_tol=0.10,
    )
    assert r_bypass_ctrl.committed is False

    r_bypass_inf = run.record_epoch(
        edit_family="null_space_fit",
        practice_metric=0.5,
        baseline_gate_scores=[0.50] * n,
        edit_gate_scores=[0.50] * n,
        matched_control_scores={"ctrl": [0.50] * n},
        inference_only_scores=[0.75] * n,  # edit is -0.25 worse than inference-only!
        constraint_baseline_scores=c_base_bad,
        constraint_edit_scores=c_edit_fixed,
        primary_non_inferiority_tol=0.10,
    )
    assert r_bypass_inf.committed is False

    # MEDIUM 6: method="empirical_bernstein" dispatches constraint e-processes to paired_eb_eprocess
    c_deltas_eb = [0.35 if i % 2 == 0 else 0.15 for i in range(n)]
    c_base_eb = [0.40] * n
    c_edit_eb = [0.40 + d for d in c_deltas_eb]
    expected_eb = paired_eb_eprocess(c_deltas_eb, alpha=0.05, mu0=0.0, low=-1.0, high=1.0)
    expected_grapa = grapa_eprocess(c_deltas_eb, alpha=0.05, mu0=0.0, low=-1.0, high=1.0)
    assert expected_eb.max_e_value != pytest.approx(expected_grapa.max_e_value, rel=1e-3)

    r_eb = run.record_epoch(
        edit_family="exact_branch",
        practice_metric=0.9,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        constraint_baseline_scores=c_base_eb,
        constraint_edit_scores=c_edit_eb,
        method="empirical_bernstein",
        constraint_non_inferiority_tol=0.12,
        primary_non_inferiority_tol=0.12,
    )
    assert r_eb.constraint_e_value == pytest.approx(expected_eb.max_e_value, rel=1e-12)

    # promote_exploratory_branch also enforces full Pareto gating
    run.begin_exploratory_branch("exp/pareto")
    run.record_exploratory_step(edit_family="null_space_fit", practice_metric=0.5)
    r_prom = run.promote_exploratory_branch(
        practice_metric=0.5,
        baseline_gate_scores=[0.50] * n,
        edit_gate_scores=[0.50] * n,
        matched_control_scores={"ctrl": [0.50] * n},
        constraint_baseline_scores=c_base_bad,
        constraint_edit_scores=c_edit_fixed,
        primary_non_inferiority_tol=0.12,
        constraint_non_inferiority_tol=0.12,
    )
    assert r_prom.committed is True
    assert r_prom.pareto_commit_mode == "constraint_pareto"

    summary = run.close_search(reason="complete")
    sealed = run.sealed_gate_diagnostics()
    assert sealed[0]["constraint_gate"]["pareto_ni_certified"] is True
    assert sealed[0]["constraint_gate"]["constraint_non_inferiority_tol"] == 0.12
    assert sealed[0]["constraint_gate"]["primary_non_inferiority_tol"] == 0.12
    assert sealed[4]["constraint_gate"]["method"] == "empirical_bernstein"
    json.dumps(summary.to_json(), allow_nan=False)
    json.dumps(list(sealed), allow_nan=False)


def test_pareto_tradeoff_null_monte_carlo_type_i_calibration() -> None:
    rng = np.random.default_rng(20261202)
    alpha = 0.05
    trials = 250
    n = 100
    tol = 0.10

    es_a: list[float] = []
    commits_a = 0
    es_b: list[float] = []
    commits_b = 0

    for _ in range(trials):
        # Tradeoff Null A: Huge primary gain, constraint mean exactly on boundary -c_tol
        run_a = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=10, alpha=alpha))
        c_noise = rng.uniform(-0.35, 0.35, size=n)
        rec_a = run_a.record_epoch(
            edit_family="ridge_fit",
            practice_metric=0.7,
            baseline_gate_scores=[0.2] * n,
            edit_gate_scores=[0.7] * n,
            matched_control_scores={"ctrl": [0.2] * n},
            constraint_baseline_scores=[0.5] * n,
            constraint_edit_scores=(0.5 - tol + c_noise).tolist(),
            constraint_non_inferiority_tol=tol,
            primary_non_inferiority_tol=tol,
        )
        assert rec_a.e_value is not None
        es_a.append(rec_a.e_value)
        commits_a += int(rec_a.committed)

        # Tradeoff Null B: Huge constraint gain, primary mean exactly on boundary -p_tol
        run_b = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=10, alpha=alpha))
        p_noise = rng.uniform(-0.35, 0.35, size=n)
        rec_b = run_b.record_epoch(
            edit_family="null_space_fit",
            practice_metric=0.4,
            baseline_gate_scores=[0.5] * n,
            edit_gate_scores=(0.5 - tol + p_noise).tolist(),
            matched_control_scores={"ctrl": [0.5] * n},
            constraint_baseline_scores=[0.2] * n,
            constraint_edit_scores=[0.7] * n,
            constraint_non_inferiority_tol=tol,
            primary_non_inferiority_tol=tol,
        )
        assert rec_b.e_value is not None
        es_b.append(rec_b.e_value)
        commits_b += int(rec_b.committed)

    assert (commits_a / trials) <= alpha
    assert (commits_b / trials) <= alpha
    assert float(np.mean(es_a)) <= 1.0
    assert float(np.mean(es_b)) <= 1.0


def test_ucb1_hoeffding_tail_overflow_guard_and_cancellation_free_integral() -> None:
    # MEDIUM 1: q >= 0 huge horizon (c=0.5, rounds=10**125) never raises OverflowError
    ucb_q_pos = UCB1EditPrior(("opt", "bad"), c=0.5)
    t_huge = 10**125
    tail_huge = ucb_q_pos._hoeffding_tail(t_huge, float(t_huge))
    assert tail_huge == float(t_huge)
    decomp_huge = ucb_q_pos.regret_decomposition({"opt": 0.9, "bad": 0.1}, rounds=t_huge)
    assert math.isfinite(decomp_huge.regret_upper_bound)
    assert decomp_huge.asymptotic_bound_valid is False
    json.dumps(decomp_huge.to_json(), allow_nan=False)

    # Also guard extreme horizons near float64 max for q == 0 and q < 0
    for c_val, horizon in (
        (1.0, 10**308),
        (math.nextafter(1.0, 2.0), int(1.7e308)),
        (math.sqrt(1.5), 10**308),
    ):
        ucb_ext = UCB1EditPrior(("opt", "bad"), c=c_val)
        tail_ext = ucb_ext._hoeffding_tail(horizon, float(horizon))
        assert math.isfinite(tail_ext)
        assert 0.0 <= tail_ext <= float(horizon)

    # MEDIUM 2: cancellation-free q < 0 integral near p = q + 1 = 0 strictly upper-bounds exact sum
    for c_near in (
        math.sqrt((3.0 - 1.1e-9) / 2.0),
        math.sqrt((3.0 + 1.1e-9) / 2.0),
        math.sqrt(3.0 / 2.0),
    ):
        ucb_near = UCB1EditPrior(("opt", "bad"), c=c_near)
        exp_neg = 2.0 * c_near * c_near
        for horizon in (10_001, 10_002):
            exact = 1.0 + math.fsum(
                2.0 * float((t - 1) * (t - 1)) * (float(t) ** (-exp_neg))
                for t in range(2, horizon + 1)
            )
            tail = ucb_near._hoeffding_tail(horizon, float(horizon))
            assert math.isfinite(tail)
            assert tail >= exact, f"c={c_near!r}, T={horizon}: tail={tail!r} < exact={exact!r}"


def test_pareto_ni_ep_underflow_does_not_falsely_reject_and_point_mass_exact() -> None:
    # LOW 1: tol < -lo strictly, but m0 = (-tol - lo) / (hi - lo) underflows float64 to 0.0
    n = 60
    base, edit, controls = _strong_gate_scores(n)
    lo_u = -1e-200
    hi_u = 1e120
    tol_u = 1e-200 - 1e-210
    assert tol_u < -lo_u
    assert (-tol_u - lo_u) / (hi_u - lo_u) == 0.0

    run_eb = AuthoringRun(RunLimits(max_epochs=4, max_forward_passes=40, alpha=0.05))
    rec_eb = run_eb.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.9,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        constraint_baseline_scores=[tol_u] * n,
        constraint_edit_scores=[0.0] * n,  # deltas == -tol_u > lo_u, right on null boundary!
        constraint_low=lo_u,
        constraint_high=hi_u,
        constraint_non_inferiority_tol=tol_u,
        primary_non_inferiority_tol=0.1,
        method="empirical_bernstein",
    )
    assert rec_eb.committed is False
    run_eb.close_search(reason="done")
    cg_eb = run_eb.sealed_gate_diagnostics()[0]["constraint_gate"]
    assert cg_eb["constraint_ni_e_value"] == 1.0
    assert cg_eb["constraint_ni_rejected"] is False

    # Subnormal m0 where grapa's c / m0 overflows also returns conservative (1.0, False)
    hi_sub = 1e100
    run_grapa = AuthoringRun(RunLimits(max_epochs=4, max_forward_passes=40, alpha=0.05))
    rec_grapa = run_grapa.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.9,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        constraint_baseline_scores=[tol_u] * n,
        constraint_edit_scores=[0.0] * n,
        constraint_low=lo_u,
        constraint_high=hi_sub,
        constraint_non_inferiority_tol=tol_u,
        primary_non_inferiority_tol=0.1,
        method="grapa",
    )
    assert rec_grapa.committed is False
    run_grapa.close_search(reason="done")
    cg_grapa = run_grapa.sealed_gate_diagnostics()[0]["constraint_gate"]
    assert cg_grapa["constraint_ni_e_value"] == 1.0
    assert cg_grapa["constraint_ni_rejected"] is False

    # Exact point-mass null tol == -lo: rejects iff any delta > lo strictly
    run_pm = AuthoringRun(RunLimits(max_epochs=4, max_forward_passes=40, alpha=0.05))
    rec_at_lo = run_pm.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.9,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        constraint_baseline_scores=[1.0] * n,
        constraint_edit_scores=[0.0] * n,  # all deltas == -1.0 == lo
        constraint_low=-1.0,
        constraint_high=1.0,
        constraint_non_inferiority_tol=1.0,
        primary_non_inferiority_tol=0.1,
    )
    assert rec_at_lo.committed is False

    rec_above_lo = run_pm.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.9,
        baseline_gate_scores=base,
        edit_gate_scores=edit,
        matched_control_scores=controls,
        constraint_baseline_scores=[1.0] * n,
        constraint_edit_scores=[0.0] * (n - 1) + [0.01],  # one delta == -0.99 > -1.0 == lo
        constraint_low=-1.0,
        constraint_high=1.0,
        constraint_non_inferiority_tol=1.0,
        primary_non_inferiority_tol=0.1,
    )
    assert rec_above_lo.committed is True
    run_pm.close_search(reason="done")
    sealed_pm = run_pm.sealed_gate_diagnostics()
    assert sealed_pm[0]["constraint_gate"]["constraint_ni_rejected"] is False
    assert sealed_pm[1]["constraint_gate"]["constraint_ni_rejected"] is True
