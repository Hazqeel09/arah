"""Tests for arah.run.bisect (bisect_regression, bisect_store_commits)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import RunnerError
from arah.run.bisect import (
    BisectResult,
    BisectStep,
    NoisyBisectBudgetReport,
    bisect_regression,
    bisect_store_commits,
    noisy_bisect_budget,
)
from arah.store.objects import CheckResults, Commit, GradientInfo, Harness, TreeObject
from arah.store.repo import Store


def _make_store_commit(store: Store, parents: tuple[str, ...], why: str) -> str:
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


@pytest.mark.parametrize("chain_len", [2, 3, 8, 16, 64])
@pytest.mark.parametrize("method", ["grapa", "empirical_bernstein"])
def test_bisect_regression_pinpoints_exact_culprit_in_olog_n(
    chain_len: int,
    method: str,
) -> None:
    chain = [f"c{i:03d}" for i in range(chain_len)]
    culprit_idx = max(1, (chain_len * 3) // 5)
    n_obs = 120
    calls: list[str] = []

    def eval_fn(cid: str) -> list[float]:
        calls.append(cid)
        idx = int(cid[1:])
        if idx < culprit_idx:
            return [0.9] * n_obs
        return [0.25] * n_obs

    res = bisect_regression(
        chain,
        eval_fn,
        alpha=0.05,
        low=-1.0,
        high=1.0,
        min_degradation=0.0,
        method=method,  # type: ignore[arg-type]
    )
    assert isinstance(res, BisectResult)
    assert res.good_commit == chain[0]
    assert res.bad_commit == chain[-1]
    assert res.culprit_commit == chain[culprit_idx]
    assert res.parent_of_culprit == chain[culprit_idx - 1]
    assert res.n_commits_in_range == chain_len
    assert res.alpha == 0.05

    # O(log N) evaluations: 1 for bad_commit + <= ceil(log2(N - 1)) interior probes
    max_bisect_steps = 1 + (math.ceil(math.log2(chain_len - 1)) if chain_len > 2 else 0)
    assert len(res.steps) <= max_bisect_steps
    assert all(isinstance(s, BisectStep) for s in res.steps)

    # Verify replayable regression_contract_spec and Bonferroni threshold
    spec = res.regression_contract_spec
    expected_step_alpha = 0.05 / max(1, math.ceil(math.log2(chain_len)))
    assert spec["culprit_commit"] == chain[culprit_idx]
    assert spec["parent_of_culprit"] == chain[culprit_idx - 1]
    assert math.isclose(spec["threshold"], 1.0 / expected_step_alpha, rel_tol=1e-12)
    assert spec["e_value"] >= spec["threshold"]
    assert math.isclose(spec["mean_delta"], 0.65, rel_tol=1e-9)
    assert spec["alpha"] == 0.05

    # Canonical JSON round-trip
    encoded = canonical_dumps(res.to_json())
    decoded = canonical_loads(encoded)
    assert decoded["culprit_commit"] == chain[culprit_idx]


def test_bisect_regression_lower_is_better() -> None:
    chain = [f"v{i}" for i in range(10)]
    culprit_idx = 4
    n_obs = 100

    def eval_loss(cid: str) -> list[float]:
        idx = int(cid[1:])
        return [0.1] * n_obs if idx < culprit_idx else [0.75] * n_obs

    res = bisect_regression(
        chain,
        eval_loss,
        alpha=0.05,
        low=-1.0,
        high=1.0,
        higher_is_better=False,
    )
    assert res.culprit_commit == "v4"
    assert res.parent_of_culprit == "v3"
    assert math.isclose(res.regression_contract_spec["mean_delta"], 0.65, rel_tol=1e-9)


def test_bisect_regression_refuses_when_bad_commit_not_degraded() -> None:
    chain = ["c0", "c1", "c2", "c3"]
    with pytest.raises(RunnerError) as exc:
        bisect_regression(chain, lambda _cid: [0.8] * 80, alpha=0.05)
    assert exc.value.code == "run.bisect_no_regression"


def test_bisect_store_commits_real_store(tmp_path: Path) -> None:
    with Store.init(tmp_path) as store:
        oids: list[str] = []
        parent: tuple[str, ...] = ()
        for i in range(7):
            oid = _make_store_commit(store, parent, f"commit-{i}")
            oids.append(oid)
            parent = (oid,)
        store.update_ref("main", oids[-1], expected=None, author="tester", message="chain")

        culprit = oids[4]
        bad_set = set(oids[4:])

        def eval_oid(oid: str) -> list[float]:
            return [0.2] * 100 if oid in bad_set else [0.9] * 100

        res = bisect_store_commits(store, oids[0], "HEAD", eval_oid, alpha=0.05)
        assert res.good_commit == oids[0]
        assert res.bad_commit == oids[-1]
        assert res.culprit_commit == culprit
        assert res.parent_of_culprit == oids[3]
        assert res.n_commits_in_range == 7

        # Error: same commit
        with pytest.raises(RunnerError) as exc_same:
            bisect_store_commits(store, "HEAD", "HEAD", eval_oid)
        assert exc_same.value.code == "run.bisect_invalid"

        # Error: good is not ancestor of bad (reversed order)
        with pytest.raises(RunnerError) as exc_anc:
            bisect_store_commits(store, oids[-1], oids[0], eval_oid)
        assert exc_anc.value.code == "run.bisect_not_ancestor"


def test_bisect_store_commits_rejects_invalid_store_and_cycles() -> None:
    with pytest.raises(RunnerError) as exc_store:
        bisect_store_commits("not-a-store", "a", "b", lambda _: [0.5])  # type: ignore[arg-type]
    assert exc_store.value.code == "run.store"

    class _CyclicStore:
        def resolve(self, rev: str) -> str:
            return rev

        def commit(self, oid: str) -> object:
            class _C:
                parents = ("b" if oid == "a" else "a",)

            return _C()

    with pytest.raises(RunnerError) as exc_cyc:
        bisect_store_commits(_CyclicStore(), "root", "b", lambda _: [0.5])  # type: ignore[arg-type]
    assert exc_cyc.value.code == "run.bisect_store"


@pytest.mark.parametrize(
    ("chain", "kwargs"),
    [
        ([], {}),
        (["only_one"], {}),
        (["c0", "c0"], {}),
        (["c0", ""], {}),
        ("c0c1", {}),
        (["c0", "c1"], {"alpha": 0.0}),
        (["c0", "c1"], {"alpha": 1.0}),
        (["c0", "c1"], {"alpha": True}),
        (["c0", "c1"], {"low": 1.0, "high": 1.0}),
        (["c0", "c1"], {"low": -1.0, "high": 1.0, "min_degradation": 1.0}),
        (["c0", "c1"], {"low": -1.0, "high": 10**400}),
        (["c0", "c1"], {"method": "bootstrap"}),
        (["c0", "c1"], {"higher_is_better": 1}),
    ],
)
def test_bisect_regression_strict_validation(chain: object, kwargs: dict[str, object]) -> None:
    with pytest.raises(RunnerError):
        bisect_regression(chain, lambda _c: [0.5] * 20, **kwargs)  # type: ignore[arg-type]


def test_bisect_regression_rejects_bad_eval_outputs() -> None:
    chain = ["c0", "c1"]
    with pytest.raises(RunnerError):
        bisect_regression(chain, "not-callable")  # type: ignore[arg-type]
    with pytest.raises(RunnerError):
        bisect_regression(chain, lambda _c: [])
    with pytest.raises(RunnerError):
        bisect_regression(chain, lambda c: [0.5, 0.5] if c == "c0" else [0.5])
    with pytest.raises(RunnerError):
        bisect_regression(chain, lambda c: [0.5] if c == "c0" else [float("nan")])
    with pytest.raises(RunnerError):
        bisect_regression(chain, lambda c: [0.5] if c == "c0" else [True])  # type: ignore[list-item]
    with pytest.raises(RunnerError):
        bisect_regression(chain, lambda c: [0.5] if c == "c0" else [-5.0], low=-1.0, high=1.0)


def test_bisect_regression_rejects_nonfinite_bonferroni_threshold() -> None:
    called = False

    def _eval(_cid: str) -> list[float]:
        nonlocal called
        called = True
        return [0.5] * 20

    with pytest.raises(RunnerError):
        bisect_regression(["c0", "c1", "c2", "c3"], _eval, alpha=1e-315)
    assert called is False


# --------------------------------------------------------------------------- Noisy bisect budget


@pytest.mark.parametrize(
    ("n_cand", "expected_depth"),
    [
        (2, 1),
        (3, 2),
        (4, 2),
        (5, 3),
        (16, 4),
        (17, 5),
        (1024, 10),
        (1025, 11),
        ((1 << 60) + 1, 61),
    ],
)
def test_noisy_bisect_budget_exact_depth_quadratic_log_and_speedup(
    n_cand: int,
    expected_depth: int,
) -> None:
    import json

    rep = noisy_bisect_budget(n_cand, effect_size=0.4, noise_std=1.0, alpha=0.05)
    assert isinstance(rep, NoisyBisectBudgetReport)
    assert rep.bisect_depth == expected_depth
    assert rep.per_step_alpha == pytest.approx(0.05 / expected_depth, rel=1e-12)
    assert rep.total_samples_budget == rep.bisect_depth * rep.samples_per_step

    # Exact quadratic log lower bound ln(1 + u) >= u - u^2 for u in (0, 0.5]
    assert 0.0 < rep.quadratic_log_u <= 0.5
    assert rep.quadratic_log_lower_bound == pytest.approx(
        rep.quadratic_log_u - rep.quadratic_log_u**2, abs=1e-15
    )
    assert rep.quadratic_log_lower_bound <= math.log1p(rep.quadratic_log_u) + 1e-15

    # Speedup over union-bounded linear scan is >= 1 and grows rapidly with N
    assert rep.speedup_vs_linear_scan >= 1.0
    if n_cand >= 1024:
        assert rep.speedup_vs_linear_scan > 100.0

    # Strict finite JSON round-trip
    json.dumps(rep.to_json(), allow_nan=False)
    decoded = canonical_loads(canonical_dumps(rep.to_json()))
    assert decoded["bisect_depth"] == expected_depth


def test_noisy_bisect_budget_one_sided_anytime_and_validation() -> None:
    fixed_two = noisy_bisect_budget(
        64, 0.3, 1.0, alpha=0.05, two_sided=True, eprocess_anytime=False
    )
    fixed_one = noisy_bisect_budget(
        64, 0.3, 1.0, alpha=0.05, two_sided=False, eprocess_anytime=False
    )
    anytime_two = noisy_bisect_budget(
        64, 0.3, 1.0, alpha=0.05, two_sided=True, eprocess_anytime=True
    )

    assert fixed_one.samples_per_step <= fixed_two.samples_per_step
    assert anytime_two.samples_per_step > fixed_two.samples_per_step

    # Extreme scales (both tiny and huge, matching SNR) yield identical sample budgets
    r_small = noisy_bisect_budget(32, 0.3e-100, 1.0e-100, alpha=0.05)
    r_large = noisy_bisect_budget(32, 0.3e100, 1.0e100, alpha=0.05)
    assert r_small.samples_per_step == r_large.samples_per_step

    for bad_args in (
        (1, 0.5, 1.0, {}),
        (4, 0.0, 1.0, {}),
        (4, 0.5, 0.0, {}),
        (4, 0.5, 1.0, {"alpha": 0.0}),
        (4, 0.5, 1.0, {"alpha": 1.0}),
        (4, 0.5, 1.0, {"two_sided": 1}),
        (4, 0.5, 1.0, {"eprocess_anytime": "yes"}),
    ):
        with pytest.raises(RunnerError):
            noisy_bisect_budget(bad_args[0], bad_args[1], bad_args[2], **bad_args[3])  # type: ignore[arg-type]


def test_noisy_bisect_budget_huge_candidate_count_no_overflow() -> None:
    import json
    import sys

    n_huge = 10**400
    rep = noisy_bisect_budget(n_huge, 0.5, 1.0, alpha=0.05)
    assert rep.bisect_depth == (n_huge - 1).bit_length()
    assert rep.total_samples_budget == rep.bisect_depth * rep.samples_per_step
    assert rep.naive_linear_scan_samples > n_huge
    assert rep.speedup_vs_linear_scan == sys.float_info.max
    json.dumps(rep.to_json(), allow_nan=False)

    with pytest.raises(RunnerError):
        noisy_bisect_budget(10**5000, 0.5, 1.0)
