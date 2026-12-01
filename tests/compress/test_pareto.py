"""Tests for Pareto format search, Chebyshev scalarization, hypervolume, and outcome capture.

Covers all 13 required Task 14 tests (with binding Amendments E, F, and I), plus 3-D latency
Pareto frontiers, exact 2-D / 3-D hypervolume monotonicity, tight resident-memory hygiene,
strict canonical JSON round-trips, and ArahError-only error hygiene.
"""

from __future__ import annotations

import itertools
import math
import random
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

import arah.compress as compress_mod
from arah._canonical import canonical_dumps, canonical_loads
from arah._exact import Dyadic
from arah.compress.formats import (
    AliasOf,
    Cast,
    Drop,
    Int4Group,
    Int8Channel,
    Int8Group,
    Keep,
    LowRank,
    TensorFormat,
    pack,
    unpack,
)
from arah.compress.pareto import (
    Allocation,
    ArmOutcome,
    CandidateRow,
    CandidateTable,
    FormatSelection,
    candidate_table,
    frontier,
    hypervolume,
    measure,
    module_sensitivity,
    random_allocation,
    select,
)
from arah.compress.plan import CompressionPlan
from arah.donor import open as open_donor
from arah.errors import (
    ArahError,
    BudgetError,
    CanonicalFormError,
    CompressionError,
    ForwardBudgetError,
    ResidentBudgetError,
    RoleError,
)
from arah.meter import (
    DatasetRef,
    DoFLedger,
    ExposureLedger,
    ForwardMeter,
    item_digest,
)
from arah.reach import ReachReport
from arah.tensor_id import TensorSpec

_DUMMY_DIGEST = "a" * 64


# --------------------------------------------------------------------------------------
# Test helpers


def _make_ref(name: str, role: Any, payloads: list[bytes]) -> tuple[DatasetRef, frozenset[str]]:
    ids = [item_digest(p) for p in payloads]
    return DatasetRef.of(name, role, ids), frozenset(ids)


def _save_safetensors_donor(
    tmp_path: Path,
    tensors: dict[str, torch.Tensor],
    *,
    filename: str = "donor.safetensors",
    budget_bytes: int = 64 * 1024 * 1024,
) -> Any:
    path = tmp_path / filename
    save_file(tensors, str(path))
    return open_donor(path, digest=None, budget_bytes=budget_bytes)


def _make_arm(
    name: str,
    *,
    alloc_seed: int,
    nbytes: int,
    fid_sel: float,
    fid_eval: dict[str, float],
    latency_ms: float | None = None,
    forwards_used: int = 2,
) -> ArmOutcome:
    dig = f"{alloc_seed:064x}"
    return ArmOutcome(
        name=name,
        alloc_digest=dig,
        bytes=nbytes,
        latency_ms=latency_ms,
        fidelity_sel=fid_sel,
        fidelity_eval_by_cluster=fid_eval,
        forwards_used=forwards_used,
    )


def _bruteforce_min_error_by_budget(table: CandidateTable) -> dict[int, Dyadic]:
    """Exact minimum total_weighted_error (weight=1) achievable at <= B for every combo."""
    names = table.tensor_names()
    options = [table.rows_for(n) for n in names]
    all_combos: list[tuple[int, Dyadic]] = []
    for combo in itertools.product(*options):
        b = sum(r.bytes for r in combo)
        e = Dyadic(0, 0)
        for r in combo:
            e = e + r.rel_fro_sq
        all_combos.append((b, e))
    all_combos.sort(key=lambda p: (p[0], p[1]))
    best_at_or_below: dict[int, Dyadic] = {}
    running_min: Dyadic | None = None
    for b, e in all_combos:
        if running_min is None or e < running_min:
            running_min = e
        best_at_or_below[b] = running_min
    return best_at_or_below


# --------------------------------------------------------------------------------------
# 1. Exact hull optimality vs brute force


def test_hull_greedy_optimal_vs_bruteforce() -> None:
    """Every 2-D frontier vertex on <=6 tensors x 4 formats matches brute-force optimum."""
    rng = random.Random(12345)
    fmts: list[TensorFormat] = [
        Int4Group(group=32, sym=True),
        Int8Channel(),
        Cast("float16"),
        Keep(),
    ]
    rows: list[CandidateRow] = []
    for ti in range(5):
        base_bytes = 64 * (ti + 1)
        # Strictly increasing bytes, strictly decreasing error across formats.
        e_vals = sorted((rng.randint(1, 500) for _ in range(3)), reverse=True)
        errs = [
            Dyadic(e_vals[0], -10),
            Dyadic(e_vals[1], -10),
            Dyadic(e_vals[2], -10),
            Dyadic(0, 0),
        ]
        b_mults = [1, 2, 4, 8]
        for fmt, bm, err in zip(fmts, b_mults, errs, strict=True):
            rows.append(CandidateRow(f"layer{ti}.weight", fmt, base_bytes * bm, err))

    table = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=tuple(rows))
    allocs = frontier(table, points=64, include_replica=False)
    assert len(allocs) >= 2

    bf_best = _bruteforce_min_error_by_budget(table)
    for alloc in allocs:
        assert alloc.total_bytes in bf_best
        assert alloc.total_weighted_error == bf_best[alloc.total_bytes]
        assert alloc.calibrated is False
        assert alloc.calibration_ref is None

    # Verify strict Pareto monotonicity across returned 2-D allocations.
    for a, b in itertools.pairwise(allocs):
        assert a.total_bytes < b.total_bytes
        assert a.total_weighted_error > b.total_weighted_error


# --------------------------------------------------------------------------------------
# 2. Chebyshev finds non-convex Pareto point missed by linear weighted sums


def test_chebyshev_finds_nonconvex_pareto_point() -> None:
    """Chebyshev scalarization discovers a strictly Pareto-optimal non-convex point that
    every linear weighted sum w_b * bytes + w_e * error provably misses (Amendment E)."""
    # Single tensor with 3 strictly Pareto-optimal formats where the middle point lies
    # strictly ABOVE the chord connecting the endpoints (non-convex indentation):
    #   F0 = (100, 1.0)
    #   F1 = (200, 0.8)  <- chord at 200 is 0.5 < 0.8! No linear sum can ever minimize at F1!
    #   F2 = (300, 0.0)
    rows = (
        CandidateRow("w", Int4Group(32), 100, Dyadic(1, 0)),
        CandidateRow("w", Int8Channel(), 200, Dyadic.from_float(0.8)),
        CandidateRow("w", Keep(), 300, Dyadic(0, 0)),
    )
    table = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=rows)

    # Confirm mathematically that NO positive linear weighted sum picks (200, 0.8):
    for step in range(1, 1000):
        wb = step / 1000.0
        we = 1.0 - wb
        scores = [wb * r.bytes + we * r.rel_fro_sq.round_nearest() for r in rows]
        best = min(range(3), key=lambda i: scores[i])
        assert best != 1, "linear weighted sum should never pick non-convex F1"

    # Our Chebyshev-backed frontier MUST find F1 = Int8Channel() at 200 bytes!
    allocs = frontier(table, points=8, include_replica=False)
    bytes_found = {a.total_bytes for a in allocs}
    assert bytes_found == {100, 200, 300}
    mid = next(a for a in allocs if a.total_bytes == 200)
    assert mid.assignments["w"] == Int8Channel()


# --------------------------------------------------------------------------------------
# 3. Replica always present


def test_replica_always_present(tmp_path: Path) -> None:
    """Baseline replica is explicitly included when include_replica=True, even if dominated."""
    # Case A: Real donor with CompressionPlan.baseline_replica passed explicitly.
    g = torch.Generator().manual_seed(7)
    tensors = {
        "big.weight": torch.randn((128, 128), generator=g, dtype=torch.float32),
        "small.bias": torch.randn((64,), generator=g, dtype=torch.float32),
    }
    donor = _save_safetensors_donor(tmp_path, tensors)
    try:
        rep_plan = CompressionPlan.baseline_replica(donor)
        fmts: list[TensorFormat] = [Keep(), Cast("float16"), Int8Channel(), Int4Group(64)]
        table = candidate_table(rep_plan, fmts)
        allocs = frontier(table, points=2, include_replica=True, replica_plan=rep_plan)
        assert any(dict(a.assignments) == dict(rep_plan.assignments) for a in allocs)
    finally:
        donor.close()

    # Case B: Synthetic table where replica (Cast fp16) is STRICTLY DOMINATED by Int8Group.
    rows = (
        CandidateRow("t", Int8Group(64), 100, Dyadic(1, -6)),
        CandidateRow("t", Cast("float16"), 200, Dyadic(1, -4)),  # strictly worse on BOTH axes!
        CandidateRow("t", Keep(), 400, Dyadic(0, 0)),
    )
    dom_table = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=rows)
    allocs_no_rep = frontier(dom_table, points=8, include_replica=False)
    assert all(a.assignments["t"] != Cast("float16") for a in allocs_no_rep)

    allocs_with_rep = frontier(dom_table, points=8, include_replica=True)
    assert any(a.assignments["t"] == Cast("float16") for a in allocs_with_rep)


# --------------------------------------------------------------------------------------
# 4. Drop requires ReachReport.never_read


def test_drop_requires_never_read(tmp_path: Path) -> None:
    """Drop is refused without ReachReport and allowed ONLY for reach.never_read tensors."""
    g = torch.Generator().manual_seed(11)
    tensors = {
        "used.weight": torch.randn((16, 16), generator=g, dtype=torch.float32),
        "diag.weight": torch.randn((16, 16), generator=g, dtype=torch.float32),
        "dead.weight": torch.randn((16, 16), generator=g, dtype=torch.float32),
    }
    donor = _save_safetensors_donor(tmp_path, tensors)
    try:
        plan = CompressionPlan(donor)

        # 1. Drop without ReachReport raises CompressionError.
        with pytest.raises(CompressionError, match="ReachReport"):
            candidate_table(plan, [Keep(), Drop()])

        # 2. With ReachReport: ONLY never_read gets Drop; reached and read_without_effect do NOT.
        reach = ReachReport(
            reached=("used.weight",),
            read_without_effect=("diag.weight",),
            never_read=("dead.weight",),
            inputs_digest="b" * 64,
        )
        table = candidate_table(plan, [Keep(), Drop()], reach=reach)
        assert {r.fmt for r in table.rows_for("used.weight")} == {Keep()}
        assert {r.fmt for r in table.rows_for("diag.weight")} == {Keep()}
        assert {r.fmt for r in table.rows_for("dead.weight")} == {Keep(), Drop()}
        drop_row = next(r for r in table.rows_for("dead.weight") if isinstance(r.fmt, Drop))
        assert drop_row.bytes == 0
        assert drop_row.rel_fro_sq == Dyadic(1, 0)

        # 3. Drop-only on reached tensors raises CompressionError.
        with pytest.raises(CompressionError, match="never_read"):
            candidate_table(plan, [Drop()], reach=reach)
    finally:
        donor.close()


# --------------------------------------------------------------------------------------
# 5. Random arm matches bytes per layer (±1 tensor) and is deterministic given seed


def test_random_arm_matches_bytes_per_layer() -> None:
    """random_allocation matches bytes per layer within ±1 tensor and is deterministic."""
    fmts: list[TensorFormat] = [Int4Group(32), Int8Channel(), Cast("float16"), Keep()]
    b_map = [64, 128, 256, 512]
    e_map = [Dyadic(8, -8), Dyadic(4, -8), Dyadic(1, -8), Dyadic(0, 0)]

    rows: list[CandidateRow] = []
    for layer in ("layer0", "layer1"):
        for k in range(4):
            name = f"{layer}.w{k}"
            for fmt, b, e in zip(fmts, b_map, e_map, strict=True):
                rows.append(CandidateRow(name, fmt, b, e))

    table = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=tuple(rows))
    like_asgn = {
        "layer0.w0": Int4Group(32),
        "layer0.w1": Int8Channel(),
        "layer0.w2": Cast("float16"),
        "layer0.w3": Keep(),
        "layer1.w0": Int8Channel(),
        "layer1.w1": Int8Channel(),
        "layer1.w2": Cast("float16"),
        "layer1.w3": Int4Group(32),
    }
    row_lookup = {(r.name, r.fmt): r for r in rows}
    like = Allocation(
        assignments=like_asgn,
        total_bytes=sum(row_lookup[(n, f)].bytes for n, f in like_asgn.items()),
        total_weighted_error=sum(
            (row_lookup[(n, f)].rel_fro_sq for n, f in like_asgn.items()),
            Dyadic(0, 0),
        ),
    )

    # Check global RNG is NOT disturbed.
    random.seed(999)
    expected_next_global = random.random()
    random.seed(999)

    r1 = random_allocation(table, like=like, seed=42)
    r2 = random_allocation(table, like=like, seed=42)
    assert random.random() == expected_next_global
    assert r1 == r2
    assert r1.config_digest == r2.config_digest

    # Different seeds produce at least some distinct allocations.
    seen_digests = {random_allocation(table, like=like, seed=s).config_digest for s in range(20)}
    assert len(seen_digests) >= 3

    # Verify per-layer bytes match within ±1 tensor max span (512 - 64 = 448).
    for s in range(10):
        ra = random_allocation(table, like=like, seed=s)
        for layer in ("layer0", "layer1"):
            names_l = [f"{layer}.w{k}" for k in range(4)]
            like_b = sum(row_lookup[(n, like.assignments[n])].bytes for n in names_l)
            rand_b = sum(row_lookup[(n, ra.assignments[n])].bytes for n in names_l)
            max_tensor_span = max(b_map) - min(b_map)
            assert abs(rand_b - like_b) <= max_tensor_span


# --------------------------------------------------------------------------------------
# 6. Selection uses ONLY selection probes


def test_selection_uses_only_selection_probes() -> None:
    """Mutating fidelity_eval_by_cluster on ANY arm NEVER changes picked or fell_back_to_replica."""
    arms_a = [
        _make_arm(
            "replica", alloc_seed=1, nbytes=1000, fid_sel=0.90, fid_eval={"c1": 0.90, "c2": 0.92}
        ),
        _make_arm(
            "f_small", alloc_seed=2, nbytes=500, fid_sel=0.94, fid_eval={"c1": 0.93, "c2": 0.95}
        ),
        _make_arm(
            "f_mid", alloc_seed=3, nbytes=700, fid_sel=0.96, fid_eval={"c1": 0.97, "c2": 0.99}
        ),
        _make_arm(
            "random", alloc_seed=4, nbytes=500, fid_sel=0.60, fid_eval={"c1": 0.60, "c2": 0.62}
        ),
    ]
    # Wildly sabotage f_small on eval and boost replica / f_mid, keeping fidelity_sel identical.
    arms_b = [
        _make_arm(
            "replica", alloc_seed=1, nbytes=1000, fid_sel=0.90, fid_eval={"c1": 0.99, "c2": 0.99}
        ),
        _make_arm(
            "f_small", alloc_seed=2, nbytes=500, fid_sel=0.94, fid_eval={"c1": 0.10, "c2": 0.15}
        ),
        _make_arm(
            "f_mid", alloc_seed=3, nbytes=700, fid_sel=0.96, fid_eval={"c1": 0.98, "c2": 0.98}
        ),
        _make_arm(
            "random", alloc_seed=4, nbytes=500, fid_sel=0.60, fid_eval={"c1": 0.05, "c2": 0.05}
        ),
    ]
    sel_a = select(arms_a, noise_units=0.01, seed=7, n_boot=200)
    sel_b = select(arms_b, noise_units=0.01, seed=7, n_boot=200)

    assert sel_a.picked.name == "f_small"
    assert sel_b.picked.name == "f_small"
    assert sel_a.picked.alloc_digest == sel_b.picked.alloc_digest
    assert sel_a.fell_back_to_replica is False
    assert sel_b.fell_back_to_replica is False
    assert sel_a.capture_fraction != sel_b.capture_fraction


# --------------------------------------------------------------------------------------
# 7. Capture fraction formula, cluster bootstrap CI, and winner's-curse deflation


def test_capture_fraction_formula_cluster_ci_and_winners_curse_deflation() -> None:
    """Verify exact capture_fraction, deterministic cluster CI, and both Gaussian & dist-free
    winner's-curse deflations (Amendments E & F)."""
    # 4 candidates (replica, f1, f2, f3) + random control => K = 4.
    arms = [
        _make_arm(
            "replica",
            alloc_seed=1,
            nbytes=1000,
            fid_sel=0.80,
            fid_eval={"c0": 0.80, "c1": 0.82, "c2": 0.78, "c3": 0.80},
        ),
        _make_arm(
            "f1",
            alloc_seed=2,
            nbytes=500,
            fid_sel=0.85,
            fid_eval={"c0": 0.85, "c1": 0.87, "c2": 0.83, "c3": 0.85},  # mean = 0.85
        ),
        _make_arm(
            "f2",
            alloc_seed=3,
            nbytes=700,
            fid_sel=0.88,
            fid_eval={"c0": 0.90, "c1": 0.92, "c2": 0.88, "c3": 0.90},  # mean = 0.90 (oracle)
        ),
        _make_arm(
            "f3",
            alloc_seed=4,
            nbytes=800,
            fid_sel=0.81,
            fid_eval={"c0": 0.81, "c1": 0.81, "c2": 0.81, "c3": 0.81},
        ),
        _make_arm(
            "random",
            alloc_seed=5,
            nbytes=500,
            fid_sel=0.50,
            fid_eval={"c0": 0.50, "c1": 0.52, "c2": 0.48, "c3": 0.50},  # mean = 0.50
        ),
    ]
    sigma = 0.02
    dof = DoFLedger()
    dof.author_choice("points", 8, "frontier size")
    dof.fitted("ridge_weights", 1.5)  # Amendment F fractional df!

    sel1 = select(arms, noise_units=sigma, seed=2026, n_boot=500, dof=dof)
    sel2 = select(arms, noise_units=sigma, seed=2026, n_boot=500, dof=dof)
    assert sel1 == sel2

    # f1 is picked (min bytes=500 with fid_sel=0.85 > 0.80 + 0.02).
    assert sel1.picked.name == "f1"
    assert sel1.oracle_arm.name == "f2"
    assert sel1.random_arm.name == "random"
    assert sel1.selection_k == 4

    # Exact capture_fraction = (0.85 - 0.50) / (0.90 - 0.50) = 0.35 / 0.40 = 0.875.
    assert sel1.capture_fraction is not None
    assert math.isclose(sel1.capture_fraction, 0.875, rel_tol=1e-12, abs_tol=1e-12)

    # Exact winner's-curse penalties for K = 4, sigma = 0.02:
    pen_g = sigma * math.sqrt(2.0 * math.log(4))
    pen_df = sigma * math.sqrt(4 - 1)
    assert pen_df > pen_g > 0.0  # For K >= 4, distribution-free penalty > Gaussian penalty.

    assert sel1.deflated_capture_gaussian is not None
    assert sel1.deflated_capture_dist_free is not None
    assert math.isclose(
        sel1.deflated_capture_gaussian, (0.85 - pen_g - 0.50) / (0.90 - 0.50), rel_tol=1e-12
    )
    assert math.isclose(
        sel1.deflated_capture_dist_free, (0.85 - pen_df - 0.50) / (0.90 - 0.50), rel_tol=1e-12
    )
    assert sel1.deflated_capture_dist_free < sel1.deflated_capture_gaussian < sel1.capture_fraction

    # Oracle and selection score deflations (Amendment E).
    assert math.isclose(sel1.oracle_deflated_gaussian, 0.90 - pen_g, rel_tol=1e-12)
    assert math.isclose(sel1.oracle_deflated_dist_free, 0.90 - pen_df, rel_tol=1e-12)
    assert math.isclose(sel1.selection_score_deflated_gaussian, 0.85 - pen_g, rel_tol=1e-12)
    assert math.isclose(sel1.selection_score_deflated_dist_free, 0.85 - pen_df, rel_tol=1e-12)

    # Cluster bootstrap 95% CI brackets capture_fraction.
    assert sel1.capture_ci_95 is not None
    lo, hi = sel1.capture_ci_95
    assert lo <= sel1.capture_fraction <= hi

    # DoF ledger snapshot preserves fractional df and is isolated from later caller mutations.
    assert sel1.dof_ledger is not None
    assert sel1.dof_ledger.dof == 2.5
    dof.fitted("extra_after_select", 3.0)
    assert sel1.dof_ledger.dof == 2.5

    # Explicit selection_k override from ExposureLedger (Amendment F) increases deflation.
    sel_k10 = select(arms, noise_units=sigma, seed=2026, n_boot=100, selection_k=10)
    assert sel_k10.selection_k == 10
    assert sel_k10.deflated_capture_gaussian is not None
    assert sel_k10.deflated_capture_gaussian < sel1.deflated_capture_gaussian
    assert sel_k10.deflated_capture_dist_free is not None
    assert sel_k10.deflated_capture_dist_free < sel1.deflated_capture_dist_free


# --------------------------------------------------------------------------------------
# 8. Generator solvability rate and conditional capture (Amendment I.3)


def test_generator_solvability_and_conditional_capture() -> None:
    """When solvable_threshold is set, report both generator_solvable_rate and
    conditional_capture_fraction restricted to solvable clusters (Amendment I)."""
    # 4 clusters: c0, c1 are solvable (oracle@K >= 0.80); c2, c3 are unsolvable (oracle@K < 0.80).
    arms = [
        _make_arm(
            "replica",
            alloc_seed=1,
            nbytes=1000,
            fid_sel=0.70,
            fid_eval={"c0": 0.75, "c1": 0.75, "c2": 0.20, "c3": 0.20},
        ),
        _make_arm(
            "f_good",
            alloc_seed=2,
            nbytes=600,
            fid_sel=0.80,
            fid_eval={"c0": 0.90, "c1": 0.80, "c2": 0.10, "c3": 0.10},
        ),
        _make_arm(
            "f_oracle",
            alloc_seed=3,
            nbytes=800,
            fid_sel=0.82,
            fid_eval={"c0": 0.95, "c1": 0.85, "c2": 0.30, "c3": 0.30},
        ),
        _make_arm(
            "random",
            alloc_seed=4,
            nbytes=600,
            fid_sel=0.30,
            fid_eval={"c0": 0.50, "c1": 0.50, "c2": 0.10, "c3": 0.10},
        ),
    ]
    sel = select(arms, noise_units=0.01, seed=9, n_boot=200, solvable_threshold=0.80)
    assert sel.picked.name == "f_good"
    assert sel.generator_solvable_rate == 0.5  # 2 of 4 clusters solvable (c0, c1)

    # On solvable clusters (c0, c1):
    #   picked_solv = (0.90 + 0.80) / 2 = 0.85
    #   random_solv = (0.50 + 0.50) / 2 = 0.50
    #   oracle_solv = (0.95 + 0.85) / 2 = 0.90
    #   conditional_capture_fraction = (0.85 - 0.50) / (0.90 - 0.50) = 0.35 / 0.40 = 0.875
    assert sel.conditional_capture_fraction is not None
    assert math.isclose(sel.conditional_capture_fraction, 0.875, rel_tol=1e-12)

    # Overall capture_fraction is strictly lower because unsolvable clusters drag picked down:
    #   picked_all = 0.475, random_all = 0.30, oracle_all = 0.60 => 0.175 / 0.30 = 0.58333...
    assert sel.capture_fraction is not None
    assert math.isclose(sel.capture_fraction, 0.175 / 0.30, rel_tol=1e-12)
    assert sel.conditional_capture_fraction > sel.capture_fraction

    # If threshold is impossibly high (no solvable clusters), rate == 0.0 and cond_capture is None.
    sel_unsolv = select(arms, noise_units=0.01, seed=9, n_boot=50, solvable_threshold=0.99)
    assert sel_unsolv.generator_solvable_rate == 0.0
    assert sel_unsolv.conditional_capture_fraction is None

    # If threshold is None, both fields are None.
    sel_none = select(arms, noise_units=0.01, seed=9, n_boot=50, solvable_threshold=None)
    assert sel_none.generator_solvable_rate is None
    assert sel_none.conditional_capture_fraction is None


# --------------------------------------------------------------------------------------
# 9. Fallback to replica when inconclusive


def test_fallback_to_replica_when_inconclusive() -> None:
    """When no frontier arm beats replica beyond noise_units, pick replica and flag fallback."""
    arms = [
        _make_arm("replica", alloc_seed=1, nbytes=1000, fid_sel=0.90, fid_eval={"c1": 0.90}),
        _make_arm("f_close", alloc_seed=2, nbytes=600, fid_sel=0.915, fid_eval={"c1": 0.95}),
        _make_arm("f_worse", alloc_seed=3, nbytes=500, fid_sel=0.85, fid_eval={"c1": 0.85}),
        _make_arm("f_bigger", alloc_seed=4, nbytes=1200, fid_sel=0.99, fid_eval={"c1": 0.99}),
        _make_arm("random", alloc_seed=5, nbytes=600, fid_sel=0.40, fid_eval={"c1": 0.40}),
    ]
    # f_close margin is 0.015 <= noise_units=0.02; f_bigger exceeds replica.bytes.
    sel = select(arms, noise_units=0.02, seed=1, n_boot=100)
    assert sel.picked.name == "replica"
    assert sel.fell_back_to_replica is True
    assert sel.config_digest == sel.picked.alloc_digest


# --------------------------------------------------------------------------------------
# 10. Calibrated weights require calibration role


def test_calibrated_weights_require_calibration_role() -> None:
    """Non-None weights in frontier() require DatasetRef(role='calibration'); else RoleError."""
    rows = (
        CandidateRow("layer0.weight", Int8Channel(), 100, Dyadic(1, -4)),
        CandidateRow("layer0.weight", Keep(), 400, Dyadic(0, 0)),
        CandidateRow("layer1.weight", Int8Channel(), 100, Dyadic(1, -4)),
        CandidateRow("layer1.weight", Keep(), 400, Dyadic(0, 0)),
    )
    table = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=rows)
    weights = {"layer0": 10.0, "layer1": 1.0}

    # Missing calibration_ref -> RoleError.
    with pytest.raises(RoleError):
        frontier(table, weights=weights)

    # Wrong roles (selection, evaluation, holdout) -> RoleError.
    for bad_role in ("selection", "evaluation", "holdout"):
        bad_ref, _ = _make_ref(f"ds_{bad_role}", bad_role, [b"item-1"])
        with pytest.raises(RoleError):
            frontier(table, weights=weights, calibration_ref=bad_ref)

    # calibration_ref with weights=None -> RoleError.
    cal_ref, _ = _make_ref("cal", "calibration", [b"cal-1", b"cal-2"])
    with pytest.raises(RoleError):
        frontier(table, weights=None, calibration_ref=cal_ref)

    # Valid calibration_ref with module-prefix weights -> succeeds and marks calibrated=True!
    allocs = frontier(table, weights=weights, calibration_ref=cal_ref, include_replica=False)
    assert all(a.calibrated is True and a.calibration_ref == cal_ref for a in allocs)
    # At the 500-byte point, layer0 (10x weight) must be Keep() while layer1 stays Int8Channel()!
    mid = next(a for a in allocs if a.total_bytes == 500)
    assert mid.assignments["layer0.weight"] == Keep()
    assert mid.assignments["layer1.weight"] == Int8Channel()


# --------------------------------------------------------------------------------------
# 11. config_digest bound to picked allocation


def test_config_digest_bound() -> None:
    """FormatSelection.config_digest equals picked.alloc_digest; tampering raises error."""
    alloc_a = Allocation(
        assignments={"w": Int8Channel()},
        total_bytes=128,
        total_weighted_error=Dyadic(1, -6),
    )
    alloc_b = Allocation(
        assignments={"w": Keep()},
        total_bytes=512,
        total_weighted_error=Dyadic(0, 0),
    )
    arms = [
        ArmOutcome("replica", alloc_b.config_digest, 512, None, 0.90, {"c0": 0.90}, 2),
        ArmOutcome("cand", alloc_a.config_digest, 128, None, 0.95, {"c0": 0.95}, 2),
        ArmOutcome("random", "f" * 64, 128, None, 0.50, {"c0": 0.50}, 2),
    ]
    sel = select(arms, noise_units=0.01, seed=3, n_boot=50)
    assert sel.picked.name == "cand"
    assert sel.config_digest == alloc_a.config_digest
    assert sel.config_digest == sel.picked.alloc_digest
    assert len(sel.rule_hash) == 64

    # Constructing FormatSelection with a mismatched config_digest must raise CompressionError.
    with pytest.raises(CompressionError, match="config_digest"):
        FormatSelection(
            picked=sel.picked,
            arms=sel.arms,
            oracle_arm=sel.oracle_arm,
            random_arm=sel.random_arm,
            capture_fraction=sel.capture_fraction,
            capture_ci_95=sel.capture_ci_95,
            deflated_capture_gaussian=sel.deflated_capture_gaussian,
            deflated_capture_dist_free=sel.deflated_capture_dist_free,
            oracle_deflated_gaussian=sel.oracle_deflated_gaussian,
            oracle_deflated_dist_free=sel.oracle_deflated_dist_free,
            selection_score_deflated_gaussian=sel.selection_score_deflated_gaussian,
            selection_score_deflated_dist_free=sel.selection_score_deflated_dist_free,
            selection_k=sel.selection_k,
            generator_solvable_rate=sel.generator_solvable_rate,
            conditional_capture_fraction=sel.conditional_capture_fraction,
            hypervolume=sel.hypervolume,
            fell_back_to_replica=sel.fell_back_to_replica,
            dof_ledger=sel.dof_ledger,
            exposure_label=sel.exposure_label,
            config_digest=alloc_b.config_digest,  # mismatched!
            rule_hash=sel.rule_hash,
        )


# --------------------------------------------------------------------------------------
# 12. Leave-one-module-restored causal sensitivity (Amendment I.1)


class _TwoStageTrunk(nn.Module):
    """Simple 2-module sequential trunk where layer0 error compounds through large layer1 gain."""

    def __init__(self, w0: torch.Tensor, w1: torch.Tensor) -> None:
        super().__init__()
        self.layer0 = nn.Linear(w0.shape[1], w0.shape[0], bias=False)
        self.layer1 = nn.Linear(w1.shape[1], w1.shape[0], bias=False)
        with torch.no_grad():
            self.layer0.weight.copy_(w0)
            self.layer1.weight.copy_(w1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer1(self.layer0(x))


def test_module_sensitivity_identifies_compounding_module(tmp_path: Path) -> None:
    """module_sensitivity detects the module whose compression causes the largest end-to-end
    compounding drift, meters forwards, records ledger queries, and refuses eval/holdout probes."""
    g = torch.Generator().manual_seed(2026)
    # layer0 has a huge dynamic range outlier -> heavy INT4 quantization error,
    # and layer1 amplifies layer0's output by 20x -> restoring layer0 recovers way more fidelity
    # than restoring layer1 (which is well-conditioned)!
    w0 = torch.randn((16, 16), generator=g, dtype=torch.float32) * 0.1
    w0[0, 0] = 25.0  # outlier causes large INT4 error in group 0
    w1 = torch.eye(16, dtype=torch.float32) * 20.0  # exact under INT4 / small error, amplifies w0!

    donor = _save_safetensors_donor(tmp_path, {"layer0.weight": w0, "layer1.weight": w1})
    try:
        plan = CompressionPlan(donor)
        plan.assign("layer0.weight", Int4Group(32), why="compressed baseline")
        plan.assign("layer1.weight", Int4Group(32), why="compressed baseline")

        x_probe = torch.randn((8, 16), generator=torch.Generator().manual_seed(5))
        ref_model = _TwoStageTrunk(w0, w1)
        with torch.no_grad():
            y_ref = ref_model(x_probe)

        def build(p: CompressionPlan) -> nn.Module:
            ws: dict[str, torch.Tensor] = {}
            for name in ("layer0.weight", "layer1.weight"):
                w_orig = donor.view(name)
                fmt = p.assignments[name]
                packed = pack(fmt, w_orig)
                spec = TensorSpec(tuple(w_orig.shape), w_orig.dtype)
                ws[name] = unpack(fmt, packed, spec).to(torch.float32)
                del w_orig
            return _TwoStageTrunk(ws["layer0.weight"], ws["layer1.weight"])

        def metric(model: nn.Module, _ref: DatasetRef) -> float:
            with torch.no_grad():
                y = model(x_probe)
                mse = float(torch.mean((y - y_ref) ** 2).item())
                return -mse

        sel_ref, sel_ids = _make_ref("sel_probes", "selection", [b"p0", b"p1"])
        eval_ref, _ = _make_ref("eval_probes", "evaluation", [b"e0"])
        holdout_ref, _ = _make_ref("holdout_probes", "holdout", [b"h0"])

        # Refuses evaluation and holdout roles!
        with pytest.raises(RoleError):
            module_sensitivity(
                plan, build=build, probe_sel=eval_ref, metric=metric, meter=ForwardMeter(10)
            )
        with pytest.raises(RoleError):
            module_sensitivity(
                plan, build=build, probe_sel=holdout_ref, metric=metric, meter=ForwardMeter(10)
            )

        ledger = ExposureLedger()
        ledger.register(sel_ref, sel_ids)
        meter = ForwardMeter(limit=10)

        sens = module_sensitivity(
            plan, build=build, probe_sel=sel_ref, metric=metric, meter=meter, ledger=ledger
        )
        assert set(sens) == {"layer0", "layer1"}
        assert sens["layer0"] > sens["layer1"]
        assert sens["layer0"] > 0.0
        # 1 baseline + 2 leave-one-module-restored = 3 root forwards.
        assert meter.count == 3
        exp = ledger.exposure(sel_ref)
        assert exp.queries == 1
        assert exp.selection_k == 3
        assert donor.resident_bytes() == 0
    finally:
        donor.close()


# --------------------------------------------------------------------------------------
# 13. Single SVD for multiple LowRank candidates + Eckart-Young floor (Amendment E)


def test_single_svd_for_multiple_lowrank_candidates_with_eckart_young_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multiple LowRank ranks on the same tensor execute torch.linalg.svd EXACTLY ONCE and
    record approximate Eckart-Young floors matching the singular-value tail."""
    g = torch.Generator().manual_seed(99)
    # Build a matrix with known fast-decaying singular values so Eckart-Young floors are distinct.
    u, _ = torch.linalg.qr(torch.randn((24, 24), generator=g, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn((16, 16), generator=g, dtype=torch.float64))
    s_true = torch.tensor([2.0 ** (-k) for k in range(16)], dtype=torch.float64)
    w = (u[:, :16] @ torch.diag(s_true) @ v.T).to(torch.float32)

    donor = _save_safetensors_donor(tmp_path, {"proj.weight": w})
    orig_svd = torch.linalg.svd
    svd_calls = 0

    def spy_svd(*args: Any, **kwargs: Any) -> Any:
        nonlocal svd_calls
        svd_calls += 1
        return orig_svd(*args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", spy_svd)
    try:
        plan = CompressionPlan(donor)
        fmts: list[TensorFormat] = [
            Keep(),
            LowRank(rank=2, factor_dtype="float16"),
            LowRank(rank=4, factor_dtype="float16"),
            LowRank(rank=8, factor_dtype="float16"),
            LowRank(rank=4, factor_dtype="bfloat16"),
        ]
        table = candidate_table(plan, fmts)
        # FOUR LowRank candidates on one tensor -> MUST invoke SVD exactly ONCE!
        assert svd_calls == 1
        assert donor.resident_bytes() == 0

        lr_rows = [r for r in table.rows if isinstance(r.fmt, LowRank)]
        assert len(lr_rows) == 4

        # Reference singular values of float32 w cast to float64.
        _, s_ref, _ = orig_svd(w.to(torch.float64), full_matrices=False)
        s_sq = (s_ref**2).tolist()
        total_sq = math.fsum(s_sq)

        for r in lr_rows:
            assert isinstance(r.fmt, LowRank)
            assert r.method_class == "fitted"
            assert r.eckart_young_label == "approximate"
            assert r.eckart_young_floor is not None
            expected_ey = math.sqrt(math.fsum(s_sq[r.fmt.rank :]) / total_sq)
            assert math.isclose(r.eckart_young_floor, expected_ey, rel_tol=1e-12, abs_tol=1e-12)
            # Actual quantized-factor relative Fro error >= Eckart-Young floor (up to float eps).
            assert math.sqrt(r.rel_fro_sq.round_nearest()) + 1e-7 >= r.eckart_young_floor

        # Non-LowRank row has eckart_young_floor=None and eckart_young_label=None.
        keep_row = next(r for r in table.rows if isinstance(r.fmt, Keep))
        assert keep_row.eckart_young_floor is None
        assert keep_row.eckart_young_label is None
        assert keep_row.method_class == "closed_form"
    finally:
        donor.close()


# --------------------------------------------------------------------------------------
# 14. 3-D latency Pareto frontier + exact 2-D and 3-D hypervolume monotonicity (Amendment I)


def test_3d_latency_pareto_frontier_and_hypervolume_monotonicity(tmp_path: Path) -> None:
    """Optional latency_fn enables 3-objective (bytes, error, latency_ms) Pareto search where
    native BF16 is retained alongside slower Int8/Int4 formats, with exact monotone hypervolume."""
    g = torch.Generator().manual_seed(321)
    tensors = {
        "m0.weight": torch.randn((32, 32), generator=g, dtype=torch.float32),
        "m1.weight": torch.randn((32, 32), generator=g, dtype=torch.float32),
    }
    donor = _save_safetensors_donor(tmp_path, tensors)
    try:
        plan = CompressionPlan(donor)

        # Native BF16 is FAST (0.2 ms), Int8Group is MEDIUM (0.8 ms), Int4Group is SLOW (1.5 ms).
        def latency_fn(_name: str, fmt: TensorFormat, _info: Any) -> float:
            if isinstance(fmt, Cast) and fmt.dtype == "bfloat16":
                return 0.2
            if isinstance(fmt, Int8Group):
                return 0.8
            if isinstance(fmt, Int4Group):
                return 1.5
            return 0.5

        table = candidate_table(
            plan,
            [Cast("bfloat16"), Int8Group(32), Int4Group(32)],
            latency_fn=latency_fn,
        )
        assert table.has_latency is True
        allocs = frontier(table, points=16, include_replica=False)
        assert all(a.total_latency_ms is not None for a in allocs)

        # All-BF16 (fastest), all-Int4 (smallest), and mixed points should all be Pareto-optimal.
        assert any(all(f == Cast("bfloat16") for f in a.assignments.values()) for a in allocs)
        assert any(all(f == Int4Group(32) for f in a.assignments.values()) for a in allocs)

        # 3-D hypervolume with fixed reference is positive and strictly monotone.
        ref3 = (10000.0, 1.0, 10.0)
        hv_one = hypervolume([allocs[0]], reference=ref3)
        hv_all = hypervolume(allocs, reference=ref3)
        assert hv_all > hv_one > 0.0
    finally:
        donor.close()

    # Exact algebraic check for 2-D and 3-D hypervolume + monotonicity.
    assert math.isclose(hypervolume([(1.0, 2.0)], reference=(4.0, 5.0)), 9.0, rel_tol=1e-12)
    # Union of [1,4]x[3,5] (area 6) and [2,4]x[1,5] (area 8), overlap [2,4]x[3,5] (area 4) => 10.
    hv2_a = hypervolume([(1.0, 3.0)], reference=(4.0, 5.0))
    hv2_b = hypervolume([(1.0, 3.0), (2.0, 1.0)], reference=(4.0, 5.0))
    assert math.isclose(hv2_a, 6.0, rel_tol=1e-12)
    assert math.isclose(hv2_b, 10.0, rel_tol=1e-12)
    # Adding a dominated point leaves hypervolume unchanged.
    assert math.isclose(
        hypervolume([(1.0, 3.0), (2.0, 1.0), (3.0, 4.0)], reference=(4.0, 5.0)),
        10.0,
        rel_tol=1e-12,
    )

    # 3-D exact inclusion-exclusion check:
    # P1 = (1, 1, 2) -> box [1,4]x[1,4]x[2,5] = 3*3*3 = 27
    # P2 = (2, 2, 1) -> box [2,4]x[2,4]x[1,5] = 2*2*4 = 16
    # Intersection = [2,4]x[2,4]x[2,5] = 2*2*3 = 12 => Union = 27 + 16 - 12 = 31.
    hv3_1 = hypervolume([(1.0, 1.0, 2.0)], reference=(4.0, 4.0, 5.0))
    hv3_2 = hypervolume([(1.0, 1.0, 2.0), (2.0, 2.0, 1.0)], reference=(4.0, 4.0, 5.0))
    assert math.isclose(hv3_1, 27.0, rel_tol=1e-12)
    assert math.isclose(hv3_2, 31.0, rel_tol=1e-12)
    # Adding a strictly non-dominated 3rd point strictly increases 3-D HV.
    hv3_3 = hypervolume(
        [(1.0, 1.0, 2.0), (2.0, 2.0, 1.0), (0.5, 3.0, 0.5)], reference=(4.0, 4.0, 5.0)
    )
    assert hv3_3 > hv3_2


# --------------------------------------------------------------------------------------
# 15. Tight resident budget and resident_bytes() == 0 on success and failure


def test_tight_resident_budget_and_zero_leak_on_error(tmp_path: Path) -> None:
    """candidate_table streams one tensor at a time under a tight budget and leaves
    donor.resident_bytes() == 0 both on success and when an error is raised mid-stream."""
    g = torch.Generator().manual_seed(55)
    # Each tensor is 32*32*4 = 4096 bytes. Budget 5000 allows ONLY ONE tensor resident at a time!
    tensors = {
        "a.weight": torch.randn((32, 32), generator=g, dtype=torch.float32),
        "b.weight": torch.randn((32, 32), generator=g, dtype=torch.float32),
        "c.weight": torch.randn((32, 32), generator=g, dtype=torch.float32),
    }
    donor = _save_safetensors_donor(tmp_path, tensors, budget_bytes=5000)
    try:
        plan = CompressionPlan(donor)
        table = candidate_table(plan, [Keep(), Int8Channel(), LowRank(4)], budget_bytes=5000)
        assert len(table.rows) == 9
        assert donor.resident_bytes() == 0

        # Tighter budget_bytes than a single tensor raises ResidentBudgetError cleanly.
        with pytest.raises(ResidentBudgetError):
            candidate_table(plan, [Keep()], budget_bytes=1024)
        assert donor.resident_bytes() == 0

        # Error raised mid-stream (e.g. from latency_fn) must release view and clear exc frames!
        def boom(name: str, _fmt: TensorFormat, _info: Any) -> float:
            if name == "b.weight":
                raise RuntimeError("boom on b")
            return 1.0

        with pytest.raises(CompressionError, match="boom on b"):
            candidate_table(plan, [Keep()], latency_fn=boom)
        assert donor.resident_bytes() == 0
    finally:
        donor.close()


# --------------------------------------------------------------------------------------
# 16. measure() role enforcement, ExposureLedger, ForwardMeter, and fidelity label


def test_measure_roles_meter_ledger_and_label() -> None:
    """measure() enforces check_roles, meters root forwards, logs selection queries only,
    and labels outcomes 'fidelity-to-donor'."""
    sel_ref, sel_ids = _make_ref("sel", "selection", [b"s1", b"s2"])
    eval_ref, eval_ids = _make_ref("eval", "evaluation", [b"e1", b"e2"])
    overlap_eval_ref, overlap_eval_ids = _make_ref("eval_ov", "evaluation", [b"s1", b"e2"])

    alloc = Allocation(
        assignments={"w": Int8Channel()},
        total_bytes=128,
        total_weighted_error=Dyadic(1, -6),
    )

    class _Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    def build(_a: Allocation) -> nn.Module:
        return _Tiny()

    def metric(m: nn.Module, ref: DatasetRef) -> float | dict[str, float]:
        x = torch.ones((2, 4))
        _ = m(x)
        if ref.role == "selection":
            return 0.91
        return {"cluster_a": 0.88, "cluster_b": 0.92}

    ledger = ExposureLedger()
    ledger.register(sel_ref, sel_ids)
    ledger.register(eval_ref, eval_ids)
    meter = ForwardMeter(limit=4)

    out = measure(
        alloc,
        name="arm0",
        build=build,
        probe_sel=sel_ref,
        probe_eval=eval_ref,
        metric=metric,
        meter=meter,
        ledger=ledger,
        candidates=3,
    )
    assert out.label == "fidelity-to-donor"
    assert out.forwards_used == 2
    assert meter.count == 2
    assert out.fidelity_sel == 0.91
    assert dict(out.fidelity_eval_by_cluster) == {"cluster_a": 0.88, "cluster_b": 0.92}
    # Selection panel was queried; evaluation panel remains completely unexposed!
    assert ledger.exposure(sel_ref).queries == 1
    assert ledger.exposure(sel_ref).selection_k == 3
    assert ledger.exposure(eval_ref).exposed_items == 0

    # Overlapping items between selection and evaluation -> RoleError via check_roles!
    with pytest.raises(RoleError):
        measure(
            alloc,
            name="arm_ov",
            build=build,
            probe_sel=sel_ref,
            probe_eval=overlap_eval_ref,
            metric=metric,
            meter=ForwardMeter(limit=10),
            item_ids={sel_ref.name: sel_ids, overlap_eval_ref.name: overlap_eval_ids},
        )

    # Swapped roles -> RoleError!
    with pytest.raises(RoleError):
        measure(
            alloc,
            name="arm_swapped",
            build=build,
            probe_sel=eval_ref,
            probe_eval=sel_ref,
            metric=metric,
            meter=ForwardMeter(limit=10),
        )

    # Exceeding ForwardMeter limit raises ForwardBudgetError!
    tight_meter = ForwardMeter(limit=1)
    with pytest.raises(ForwardBudgetError):
        measure(
            alloc,
            name="arm_budget",
            build=build,
            probe_sel=sel_ref,
            probe_eval=eval_ref,
            metric=metric,
            meter=tight_meter,
        )


# --------------------------------------------------------------------------------------
# 17. Strict canonical JSON round-trips and error hygiene


def test_strict_canonical_json_roundtrips() -> None:
    """Every Pareto dataclass round-trips through canonical JSON and rejects malformed input."""
    cal_ref, _ = _make_ref("cal", "calibration", [b"c1"])
    row = CandidateRow(
        name="layer0.weight",
        fmt=LowRank(rank=4),
        bytes=256,
        rel_fro_sq=Dyadic(3, -8),
        eckart_young_floor=0.125,
        eckart_young_label="approximate",
        latency_ms=0.5,
        method_class="fitted",
    )
    assert CandidateRow.from_json(canonical_loads(canonical_dumps(row.to_json()))) == row

    table = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=(row,))
    assert CandidateTable.from_json(canonical_loads(canonical_dumps(table.to_json()))) == table

    alloc = Allocation(
        assignments={"layer0.weight": LowRank(rank=4)},
        total_bytes=256,
        total_weighted_error=Dyadic(3, -8),
        total_latency_ms=0.5,
        calibrated=True,
        calibration_ref=cal_ref,
    )
    assert Allocation.from_json(canonical_loads(canonical_dumps(alloc.to_json()))) == alloc

    arm_rep = _make_arm(
        "replica", alloc_seed=1, nbytes=512, fid_sel=0.80, fid_eval={"c0": 0.80}, latency_ms=0.3
    )
    arm_p = _make_arm(
        "cand", alloc_seed=2, nbytes=256, fid_sel=0.90, fid_eval={"c0": 0.90}, latency_ms=0.5
    )
    arm_r = _make_arm(
        "random", alloc_seed=3, nbytes=256, fid_sel=0.40, fid_eval={"c0": 0.40}, latency_ms=0.4
    )
    assert ArmOutcome.from_json(canonical_loads(canonical_dumps(arm_p.to_json()))) == arm_p

    dof = DoFLedger()
    dof.author_choice("k", 2, "two arms")
    dof.fitted("ridge", 0.75)
    sel = select(
        [arm_rep, arm_p, arm_r],
        noise_units=0.01,
        seed=7,
        n_boot=100,
        solvable_threshold=0.85,
        dof=dof,
    )
    rt = FormatSelection.from_json(canonical_loads(canonical_dumps(sel.to_json())))
    assert rt == sel
    assert rt.dof_ledger is not None
    assert rt.dof_ledger.dof == 1.75

    # Strict deserialization rejects extra keys, bool-for-int, wrong label, tampered digests.
    bad_row = {**row.to_json(), "extra": 1}
    with pytest.raises(CanonicalFormError):
        CandidateRow.from_json(bad_row)

    bad_row_bool = {**row.to_json(), "bytes": True}
    with pytest.raises(CanonicalFormError):
        CandidateRow.from_json(bad_row_bool)

    bad_row_label = {**row.to_json(), "eckart_young_label": "exact"}
    with pytest.raises(CanonicalFormError):
        CandidateRow.from_json(bad_row_label)

    bad_table_digest = {**table.to_json(), "digest": "b" * 64}
    with pytest.raises(CanonicalFormError):
        CandidateTable.from_json(bad_table_digest)

    bad_alloc_digest = {**alloc.to_json(), "config_digest": "c" * 64}
    with pytest.raises(CanonicalFormError):
        Allocation.from_json(bad_alloc_digest)

    bad_arm_label = {**arm_p.to_json(), "label": "accuracy"}
    with pytest.raises(CanonicalFormError):
        ArmOutcome.from_json(bad_arm_label)

    bad_sel_digest = {**sel.to_json(), "config_digest": "d" * 64}
    with pytest.raises(CanonicalFormError):
        FormatSelection.from_json(bad_sel_digest)


# --------------------------------------------------------------------------------------
# 18. Error hygiene, scalable Chebyshev path, dedup aliases, and lazy exports


def test_error_hygiene_and_scalable_chebyshev_and_exports(tmp_path: Path) -> None:
    """Invalid inputs raise ArahError subclasses; large models use scalable Chebyshev path;
    dedup_exact aliases stay AliasOf; lazy exports work cleanly."""
    # Invalid inputs raise ArahError (never raw ValueError/TypeError/KeyError).
    with pytest.raises(ArahError):
        CandidateRow("bad\x00name", Keep(), 0, Dyadic(0, 0))
    with pytest.raises(ArahError):
        CandidateRow("\ud800", Keep(), 0, Dyadic(0, 0))
    with pytest.raises(CompressionError):
        CandidateRow("w", Keep(), True, Dyadic(0, 0))  # type: ignore[arg-type]
    with pytest.raises(CompressionError):
        ArmOutcome("a", "0" * 64, 10, None, 0.5, {"c": 0.5}, 1, label="accuracy")  # type: ignore[arg-type]
    with pytest.raises(CompressionError):
        hypervolume([(1.0, 2.0, 3.0, 4.0)])
    with pytest.raises(BudgetError):
        measure(
            Allocation({"w": Keep()}, 10, Dyadic(0, 0)),
            name="a",
            build=lambda _a: nn.Linear(2, 2),
            probe_sel=_make_ref("s", "selection", [b"1"])[0],
            probe_eval=_make_ref("e", "evaluation", [b"2"])[0],
            metric=lambda _m, _r: 1.0,
            meter="not_a_meter",  # type: ignore[arg-type]
        )

    # Dedup aliases stay AliasOf in candidate_table.
    t = torch.randn((8, 8), generator=torch.Generator().manual_seed(1), dtype=torch.float32)
    donor = _save_safetensors_donor(tmp_path, {"a.weight": t, "b.weight": t.clone()})
    try:
        plan = CompressionPlan(donor).dedup_exact()
        tbl = candidate_table(plan, [Keep(), Int8Channel()])
        assert [r.fmt for r in tbl.rows_for("b.weight")] == [AliasOf("a.weight")]
        assert tbl.rows_for("b.weight")[0].bytes == 0
        assert donor.resident_bytes() == 0
    finally:
        donor.close()

    # Large model (14 tensors x 4 options -> 4^14 combinations) exercises scalable Chebyshev path.
    rng = random.Random(77)
    big_rows: list[CandidateRow] = []
    fmts: list[TensorFormat] = [Int4Group(32), Int8Channel(), Cast("float16"), Keep()]
    for ti in range(14):
        es = sorted((rng.randint(10, 5000) for _ in range(3)), reverse=True)
        for fmt, b, e in zip(
            fmts,
            [64 + ti * 7, 128 + ti * 13, 256 + ti * 19, 512 + ti * 29],
            [Dyadic(es[0], -12), Dyadic(es[1], -12), Dyadic(es[2], -12), Dyadic(0, 0)],
            strict=True,
        ):
            big_rows.append(CandidateRow(f"b{ti}.weight", fmt, b, e))
    big_table = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=tuple(big_rows))
    big_front = frontier(big_table, points=8, include_replica=False)
    assert len(big_front) == 8
    for a, b in itertools.pairwise(big_front):
        assert a.total_bytes < b.total_bytes
        assert a.total_weighted_error > b.total_weighted_error

    # Verify PEP 562 lazy exports on arah.compress.
    for sym in (
        "CandidateRow",
        "CandidateTable",
        "Allocation",
        "ArmOutcome",
        "FormatSelection",
        "candidate_table",
        "frontier",
        "hypervolume",
        "random_allocation",
        "measure",
        "select",
        "module_sensitivity",
    ):
        assert hasattr(compress_mod, sym)
        assert sym in compress_mod.__all__


# --------------------------------------------------------------------------------------
# 19. Fix Round 1 regression tests (H1-H4, M5-M8, L9-L10)


def test_h1_select_nonpositive_oracle_random_gap_returns_none() -> None:
    """[H1] When oracle_eval <= random_eval, capture metrics & CI must be None (no sign-flip)."""
    # Case A: random strictly beats every candidate on all clusters (denom < 0).
    arms_neg = [
        _make_arm(
            "replica", alloc_seed=1, nbytes=1000, fid_sel=0.80, fid_eval={"c0": 0.50, "c1": 0.50}
        ),
        _make_arm(
            "cand", alloc_seed=2, nbytes=600, fid_sel=0.90, fid_eval={"c0": 0.60, "c1": 0.60}
        ),
        _make_arm(
            "random", alloc_seed=3, nbytes=600, fid_sel=0.40, fid_eval={"c0": 0.80, "c1": 0.80}
        ),
    ]
    sel_neg = select(arms_neg, noise_units=0.05, seed=7, n_boot=200, solvable_threshold=0.55)
    assert sel_neg.picked.name == "cand"
    assert sel_neg.capture_fraction is None
    assert sel_neg.deflated_capture_gaussian is None
    assert sel_neg.deflated_capture_dist_free is None
    assert sel_neg.capture_ci_95 is None
    assert sel_neg.generator_solvable_rate == 1.0
    assert sel_neg.conditional_capture_fraction is None

    # Case B: oracle_eval == random_eval (denom == 0).
    arms_eq = [
        _make_arm(
            "replica", alloc_seed=1, nbytes=1000, fid_sel=0.80, fid_eval={"c0": 0.70, "c1": 0.70}
        ),
        _make_arm(
            "cand", alloc_seed=2, nbytes=600, fid_sel=0.90, fid_eval={"c0": 0.70, "c1": 0.70}
        ),
        _make_arm(
            "random", alloc_seed=3, nbytes=600, fid_sel=0.40, fid_eval={"c0": 0.70, "c1": 0.70}
        ),
    ]
    sel_eq = select(arms_eq, noise_units=0.05, seed=7, n_boot=200, solvable_threshold=0.50)
    assert sel_eq.capture_fraction is None
    assert sel_eq.deflated_capture_gaussian is None
    assert sel_eq.deflated_capture_dist_free is None
    assert sel_eq.capture_ci_95 is None
    assert sel_eq.conditional_capture_fraction is None

    # Case C: mixed clusters where overall denom < 0, even though cluster c1 has oracle > random.
    arms_mixed = [
        _make_arm(
            "replica", alloc_seed=1, nbytes=1000, fid_sel=0.80, fid_eval={"c0": 0.30, "c1": 0.85}
        ),
        _make_arm(
            "cand", alloc_seed=2, nbytes=600, fid_sel=0.90, fid_eval={"c0": 0.40, "c1": 0.90}
        ),
        _make_arm(
            "random", alloc_seed=3, nbytes=600, fid_sel=0.40, fid_eval={"c0": 0.95, "c1": 0.70}
        ),
    ]
    sel_mixed = select(arms_mixed, noise_units=0.02, seed=11, n_boot=200, solvable_threshold=0.80)
    # Overall oracle = 0.65 < random = 0.825 -> overall capture & CI are None.
    assert sel_mixed.capture_fraction is None
    assert sel_mixed.deflated_capture_gaussian is None
    assert sel_mixed.deflated_capture_dist_free is None
    assert sel_mixed.capture_ci_95 is None
    # On solvable cluster c1 alone, oracle = 0.90 > random = 0.70 -> conditional capture is 1.0!
    assert sel_mixed.generator_solvable_rate == 0.5
    assert sel_mixed.conditional_capture_fraction is not None
    assert math.isclose(sel_mixed.conditional_capture_fraction, 1.0, rel_tol=1e-12)


def test_h2_bare_tensor_name_and_top_level_empty_prefix(tmp_path: Path) -> None:
    """[H2] Bare '' donor tensor name and top-level '' module prefix work end-to-end."""
    # 1. CandidateRow, CandidateTable, Allocation, and JSON round-trips accept "" tensor name.
    row_empty = CandidateRow("", Keep(), 64, Dyadic(0, 0), shape=(4, 4))
    row_empty_q = CandidateRow("", Int8Channel(), 24, Dyadic(1, -6), shape=(4, 4))
    assert (
        CandidateRow.from_json(canonical_loads(canonical_dumps(row_empty.to_json()))) == row_empty
    )
    tbl_empty = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=(row_empty, row_empty_q))
    assert (
        CandidateTable.from_json(canonical_loads(canonical_dumps(tbl_empty.to_json()))) == tbl_empty
    )
    alloc_empty = Allocation({"": Int8Channel()}, 24, Dyadic(1, -6))
    assert (
        Allocation.from_json(canonical_loads(canonical_dumps(alloc_empty.to_json()))) == alloc_empty
    )

    cal_ref, _ = _make_ref("cal_top", "calibration", [b"cal0"])
    front_empty = frontier(
        tbl_empty, weights={"": 2.0}, calibration_ref=cal_ref, include_replica=False
    )
    assert len(front_empty) == 2
    assert all("" in a.assignments and a.calibrated for a in front_empty)
    rand_empty = random_allocation(tbl_empty, like=front_empty[0], seed=5)
    assert "" in rand_empty.assignments

    # 2. Top-level donor tensors {"weight", "bias"} flow from module_sensitivity -> frontier.
    g = torch.Generator().manual_seed(17)
    w = torch.randn((16, 16), generator=g, dtype=torch.float32)
    w[0, 0] = 20.0
    b = torch.randn((16,), generator=g, dtype=torch.float32)
    donor = _save_safetensors_donor(
        tmp_path, {"weight": w, "bias": b}, filename="toplevel.safetensors"
    )
    try:
        plan = CompressionPlan(donor)
        plan.assign("weight", Int4Group(32), why="compressed")
        plan.assign("bias", Int4Group(32), why="compressed")

        class _SingleLinear(nn.Module):
            def __init__(self, weight: torch.Tensor, bias: torch.Tensor) -> None:
                super().__init__()
                self.lin = nn.Linear(weight.shape[1], weight.shape[0], bias=True)
                with torch.no_grad():
                    self.lin.weight.copy_(weight)
                    self.lin.bias.copy_(bias)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.lin(x)

        x_probe = torch.randn((4, 16), generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            y_ref = _SingleLinear(w, b)(x_probe)

        def build(p: CompressionPlan) -> nn.Module:
            loaded: dict[str, torch.Tensor] = {}
            for name in ("weight", "bias"):
                v = donor.view(name)
                fmt = p.assignments[name]
                packed = pack(fmt, v)
                loaded[name] = unpack(fmt, packed, TensorSpec(tuple(v.shape), v.dtype)).to(
                    torch.float32
                )
                del v
            return _SingleLinear(loaded["weight"], loaded["bias"])

        def metric(m: nn.Module, _ref: DatasetRef) -> float:
            with torch.no_grad():
                return -float(torch.mean((m(x_probe) - y_ref) ** 2).item())

        sens = module_sensitivity(
            plan, build=build, probe_sel=cal_ref, metric=metric, meter=ForwardMeter(10)
        )
        assert set(sens) == {""}
        assert sens[""] > 0.0

        tbl = candidate_table(CompressionPlan(donor), [Keep(), Int8Channel(), Int4Group(32)])
        allocs = frontier(tbl, weights=sens, calibration_ref=cal_ref, include_replica=False)
        assert len(allocs) >= 2
        assert all(a.calibrated and a.calibration_ref == cal_ref for a in allocs)
    finally:
        donor.close()

    # 3. Mixed top-level + dotted tensors use "" fallback for top-level and dotted prefix.
    mix_rows = (
        CandidateRow("bias", Int8Channel(), 32, Dyadic(1, -4)),
        CandidateRow("bias", Keep(), 64, Dyadic(0, 0)),
        CandidateRow("layer0.weight", Int8Channel(), 128, Dyadic(1, -4)),
        CandidateRow("layer0.weight", Keep(), 256, Dyadic(0, 0)),
    )
    mix_tbl = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=mix_rows)
    mix_allocs = frontier(
        mix_tbl, weights={"": 1.0, "layer0": 10.0}, calibration_ref=cal_ref, include_replica=False
    )
    assert len(mix_allocs) >= 2
    assert all(a.calibrated for a in mix_allocs)


def test_h3_eckart_young_floor_scale_invariance(tmp_path: Path) -> None:
    """[H3] _eckart_young_floor is scale-invariant at 1e-200 and 1e200 without under/overflow."""
    from arah.compress.pareto import _eckart_young_floor

    # Reviewer PoC: diag(1e-200, 1e-200) in float64 with LowRank(1) -> sqrt(0.5), NOT 0.0!
    w_tiny = torch.diag(torch.tensor([1e-200, 1e-200], dtype=torch.float64))
    donor = _save_safetensors_donor(tmp_path, {"tiny.weight": w_tiny}, filename="tiny.safetensors")
    try:
        plan = CompressionPlan(donor)
        tbl = candidate_table(plan, [Keep(), LowRank(rank=1, factor_dtype="float16")])
        lr_row = next(r for r in tbl.rows if isinstance(r.fmt, LowRank))
        assert lr_row.eckart_young_floor is not None
        assert math.isclose(lr_row.eckart_young_floor, math.sqrt(0.5), rel_tol=1e-12, abs_tol=1e-12)
        assert donor.resident_bytes() == 0
    finally:
        donor.close()

    # Overflow regime above 1e154: s = [1e200, 1e200] -> sqrt(0.5).
    s_huge = [1e200, 1e200]
    assert math.isclose(_eckart_young_floor(s_huge, 1e200, 2.0, 1), math.sqrt(0.5), rel_tol=1e-12)

    # Wide dynamic range tail: s = [1.0, 1e-200, 1e-200], rank=1 -> sqrt(2) * 1e-200.
    s_wide = [1.0, 1e-200, 1e-200]
    assert math.isclose(
        _eckart_young_floor(s_wide, 1.0, 1.0, 1), math.sqrt(2.0) * 1e-200, rel_tol=1e-12
    )


def test_h4_overflow_guards_in_frontier_and_hypervolume() -> None:
    """[H4] Overflow in frontier() and hypervolume() raises CompressionError(compress.overflow)."""
    huge = Dyadic.from_float(1e308)
    rows_err_overflow = (
        CandidateRow("a", Int8Channel(), 100, huge),
        CandidateRow("a", Keep(), 200, Dyadic(0, 0)),
        CandidateRow("b", Int8Channel(), 100, huge),
        CandidateRow("b", Keep(), 200, Dyadic(0, 0)),
    )
    tbl_err = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=rows_err_overflow)
    with pytest.raises(CompressionError) as exc_info:
        frontier(tbl_err, include_replica=False)
    assert exc_info.value.code == "compress.overflow"

    # Latency sum overflow in frontier().
    rows_lat_overflow = (
        CandidateRow("a", Int8Channel(), 100, Dyadic(1, -4), latency_ms=1e308),
        CandidateRow("a", Keep(), 200, Dyadic(0, 0), latency_ms=1.0),
        CandidateRow("b", Int8Channel(), 100, Dyadic(1, -4), latency_ms=1e308),
        CandidateRow("b", Keep(), 200, Dyadic(0, 0), latency_ms=1.0),
    )
    tbl_lat = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=rows_lat_overflow)
    with pytest.raises(CompressionError) as exc_info:
        frontier(tbl_lat, include_replica=False)
    assert exc_info.value.code == "compress.overflow"

    # hypervolume auto-reference hi + margin overflow.
    with pytest.raises(CompressionError) as exc_info:
        hypervolume([(0.0, 0.0), (1.7e308, 1.7e308)])
    assert exc_info.value.code == "compress.overflow"

    # hypervolume auto-reference hi - lo overflow.
    with pytest.raises(CompressionError) as exc_info:
        hypervolume([(-1e308, 0.0), (1e308, 1.0)])
    assert exc_info.value.code == "compress.overflow"

    # hypervolume 2-D w * h overflow.
    with pytest.raises(CompressionError) as exc_info:
        hypervolume([(0.0, 0.0)], reference=(1e200, 1e200))
    assert exc_info.value.code == "compress.overflow"

    # hypervolume 3-D area * dz overflow.
    with pytest.raises(CompressionError) as exc_info:
        hypervolume([(0.0, 0.0, 0.0)], reference=(1e150, 1e150, 1e150))
    assert exc_info.value.code == "compress.overflow"

    # hypervolume 2-D math.fsum(areas) OverflowError caught cleanly:
    # Two rectangles each of area ~1.2e308 -> sum ~2.4e308 > float64 max!
    with pytest.raises(CompressionError) as exc_info:
        hypervolume([(0.0, 1e154), (1e154, 0.0)], reference=(2.2e154, 2.2e154))
    assert exc_info.value.code == "compress.overflow"


def test_m5_measure_upfront_validation_and_lock_safe_ledger_checks() -> None:
    """[M5] measure() validates candidates, decision, item_ids, & ledger before build()/metric()."""
    sel_ref, sel_ids = _make_ref("sel", "selection", [b"s1", b"s2"])
    eval_ref, eval_ids = _make_ref("eval", "evaluation", [b"e1", b"e2"])
    sealed_ov_ref, sealed_ov_ids = _make_ref("sealed_ov", "holdout", [b"s1", b"h2"])
    alloc = Allocation({"w": Keep()}, 64, Dyadic(0, 0))

    build_calls = 0
    metric_calls = 0

    def spy_build(_a: Allocation) -> nn.Module:
        nonlocal build_calls
        build_calls += 1
        return nn.Linear(2, 2, bias=False)

    def spy_metric(m: nn.Module, ref: DatasetRef) -> float | dict[str, float]:
        nonlocal metric_calls
        metric_calls += 1
        _ = m(torch.ones((1, 2)))
        return 0.9 if ref.role == "selection" else {"c0": 0.9}

    ledger_ok = ExposureLedger()
    ledger_ok.register(sel_ref, sel_ids)
    ledger_ok.register(eval_ref, eval_ids)

    # 1. Invalid candidates burn 0 forwards and 0 build/metric calls.
    for bad_cand in (0, -2, True, "3"):
        meter = ForwardMeter(limit=10)
        with pytest.raises(RoleError):
            measure(
                alloc,
                name="arm",
                build=spy_build,
                probe_sel=sel_ref,
                probe_eval=eval_ref,
                metric=spy_metric,
                meter=meter,
                ledger=ledger_ok,
                candidates=bad_cand,  # type: ignore[arg-type]
            )
        assert meter.count == 0
    assert build_calls == 0
    assert metric_calls == 0

    # 2. Invalid decision burns 0 forwards and 0 build/metric calls.
    for bad_dec in ("", "bad\x00dec", 42):
        meter = ForwardMeter(limit=10)
        with pytest.raises(RoleError):
            measure(
                alloc,
                name="arm",
                build=spy_build,
                probe_sel=sel_ref,
                probe_eval=eval_ref,
                metric=spy_metric,
                meter=meter,
                ledger=ledger_ok,
                decision=bad_dec,  # type: ignore[arg-type]
            )
        assert meter.count == 0
    assert build_calls == 0
    assert metric_calls == 0

    # 3. Unregistered panel in ledger burns 0 forwards EVEN WHEN valid item_ids is also passed!
    empty_ledger = ExposureLedger()
    meter = ForwardMeter(limit=10)
    with pytest.raises(RoleError):
        measure(
            alloc,
            name="arm",
            build=spy_build,
            probe_sel=sel_ref,
            probe_eval=eval_ref,
            metric=spy_metric,
            meter=meter,
            ledger=empty_ledger,
            item_ids={sel_ref.name: sel_ids, eval_ref.name: eval_ids},
        )
    assert meter.count == 0
    assert build_calls == 0
    assert metric_calls == 0

    # 4. Sealed panel overlap in ledger is caught BEFORE build()/metric() even with item_ids!
    ov_ledger = ExposureLedger()
    ov_ledger.register(sel_ref, sel_ids)
    ov_ledger.register(eval_ref, eval_ids)
    ov_ledger.register(sealed_ov_ref, sealed_ov_ids)
    meter = ForwardMeter(limit=10)
    with pytest.raises(RoleError):
        measure(
            alloc,
            name="arm",
            build=spy_build,
            probe_sel=sel_ref,
            probe_eval=eval_ref,
            metric=spy_metric,
            meter=meter,
            ledger=ov_ledger,
            item_ids={sel_ref.name: sel_ids, eval_ref.name: eval_ids},
        )
    assert meter.count == 0
    assert build_calls == 0
    assert metric_calls == 0


def test_m6_select_conservative_noise_vs_noiseless_semantics() -> None:
    """[M6] Verify conservative noise_units > 0 certification vs noiseless Pareto dominance."""
    arms = [
        _make_arm("replica", alloc_seed=1, nbytes=1000, fid_sel=0.90, fid_eval={"c0": 0.90}),
        _make_arm("smaller_equal", alloc_seed=2, nbytes=500, fid_sel=0.90, fid_eval={"c0": 0.90}),
        _make_arm("random", alloc_seed=3, nbytes=500, fid_sel=0.40, fid_eval={"c0": 0.40}),
    ]
    # With noise_units > 0: equal fidelity is within noise band -> conservative fallback to replica.
    sel_noisy = select(arms, noise_units=0.01, seed=1, n_boot=50)
    assert sel_noisy.picked.name == "replica"
    assert sel_noisy.fell_back_to_replica is True

    # With noise_units == 0.0: strict Pareto dominance (smaller bytes at equal fidelity) picks it!
    sel_noiseless = select(arms, noise_units=0.0, seed=1, n_boot=50)
    assert sel_noiseless.picked.name == "smaller_equal"
    assert sel_noiseless.fell_back_to_replica is False


def test_m7_negative_zero_normalization_and_strict_json_rejection() -> None:
    """[M7] Normalize -0.0 in ArmOutcome.__post_init__ and reject -0.0 in strict from_json."""
    arm = ArmOutcome(
        name="a",
        alloc_digest="1" * 64,
        bytes=128,
        latency_ms=-0.0,
        fidelity_sel=-0.0,
        fidelity_eval_by_cluster={"c0": -0.0, "c1": 0.5},
        forwards_used=1,
    )
    assert math.copysign(1.0, arm.fidelity_sel) > 0.0
    assert math.copysign(1.0, arm.fidelity_eval_by_cluster["c0"]) > 0.0
    assert arm.latency_ms is not None
    assert math.copysign(1.0, arm.latency_ms) > 0.0

    # Strict JSON rejects -0.0 on BOTH signed and nonneg float fields!
    base_arm = arm.to_json()
    with pytest.raises(CanonicalFormError):
        ArmOutcome.from_json({**base_arm, "fidelity_sel": -0.0})
    with pytest.raises(CanonicalFormError):
        ArmOutcome.from_json({**base_arm, "fidelity_eval_by_cluster": {"c0": -0.0, "c1": 0.5}})
    with pytest.raises(CanonicalFormError):
        ArmOutcome.from_json({**base_arm, "latency_ms": -0.0})

    # FormatSelection strict JSON rejects -0.0 in signed float fields too.
    arm_rep = _make_arm("replica", alloc_seed=1, nbytes=512, fid_sel=0.80, fid_eval={"c0": 0.80})
    arm_p = _make_arm("cand", alloc_seed=2, nbytes=256, fid_sel=0.90, fid_eval={"c0": 0.90})
    arm_r = _make_arm("random", alloc_seed=3, nbytes=256, fid_sel=0.40, fid_eval={"c0": 0.40})
    sel = select([arm_rep, arm_p, arm_r], noise_units=0.01, seed=3, n_boot=50)
    sel_json = sel.to_json()
    for field in (
        "capture_fraction",
        "deflated_capture_gaussian",
        "deflated_capture_dist_free",
        "oracle_deflated_gaussian",
        "oracle_deflated_dist_free",
        "selection_score_deflated_gaussian",
        "selection_score_deflated_dist_free",
        "hypervolume",
    ):
        with pytest.raises(CanonicalFormError):
            FormatSelection.from_json({**sel_json, field: -0.0})
    with pytest.raises(CanonicalFormError):
        FormatSelection.from_json({**sel_json, "capture_ci_95": [-0.0, 1.0]})

    # CandidateRow strict JSON rejects -0.0.
    row = CandidateRow("w", LowRank(2), 64, Dyadic(1, -4), eckart_young_floor=0.0, latency_ms=0.0)
    with pytest.raises(CanonicalFormError):
        CandidateRow.from_json({**row.to_json(), "eckart_young_floor": -0.0})
    with pytest.raises(CanonicalFormError):
        CandidateRow.from_json({**row.to_json(), "latency_ms": -0.0})


def test_m8_baseline_replica_exact_parity_without_replica_plan(tmp_path: Path) -> None:
    """[M8] _replica_allocation(replica_plan=None) matches CompressionPlan.baseline_replica
    exactly on 1-D (20000,), 2-D (163, 100), 2-D (128, 128), 3-D (32, 32, 32), and int64."""
    g = torch.Generator().manual_seed(42)
    tensors = {
        "vec1d": torch.randn((20000,), generator=g, dtype=torch.float32),
        "small2d": torch.randn((163, 100), generator=g, dtype=torch.float32),  # 16300 < 16384!
        "big2d": torch.randn((128, 128), generator=g, dtype=torch.float32),  # 16384 >= 16384!
        "cube3d": torch.randn((32, 32, 32), generator=g, dtype=torch.float32),  # ndim=3 != 2!
        "idx_buf": torch.arange(128 * 128, dtype=torch.int64).reshape(128, 128),
    }
    donor = _save_safetensors_donor(tmp_path, tensors, filename="replica_parity.safetensors")
    try:
        rep_plan = CompressionPlan.baseline_replica(donor)
        assert rep_plan.assignments["vec1d"] == Cast("float16")
        assert rep_plan.assignments["small2d"] == Cast("float16")
        assert rep_plan.assignments["big2d"] == Int8Channel()
        assert rep_plan.assignments["cube3d"] == Cast("float16")
        assert rep_plan.assignments["idx_buf"] == Keep()

        tbl = candidate_table(
            CompressionPlan(donor),
            [Keep(), Cast("float16"), Int8Channel(), Int4Group(64)],
        )
        # Verify shape metadata is recorded and survives strict canonical JSON round-trip.
        assert tbl.rows_for("vec1d")[0].shape == (20000,)
        assert tbl.rows_for("small2d")[0].shape == (163, 100)
        assert tbl.rows_for("big2d")[0].shape == (128, 128)
        assert tbl.rows_for("cube3d")[0].shape == (32, 32, 32)
        assert CandidateTable.from_json(canonical_loads(canonical_dumps(tbl.to_json()))) == tbl

        # frontier(..., replica_plan=None) MUST match frontier(..., replica_plan=rep_plan)!
        allocs_auto = frontier(tbl, points=2, include_replica=True, replica_plan=None)
        allocs_explicit = frontier(tbl, points=2, include_replica=True, replica_plan=rep_plan)
        assert allocs_auto == allocs_explicit
        assert any(dict(a.assignments) == dict(rep_plan.assignments) for a in allocs_auto)
    finally:
        donor.close()

    # Shape validation in CandidateRow & CandidateTable.
    with pytest.raises(CompressionError):
        CandidateRow("w", Keep(), 16, Dyadic(0, 0), shape=(-1, 4))
    with pytest.raises(CompressionError):
        CandidateRow("w", Keep(), 16, Dyadic(0, 0), shape=(True, 4))  # type: ignore[arg-type]
    with pytest.raises(CanonicalFormError):
        CandidateRow.from_json(
            {**CandidateRow("w", Keep(), 16, Dyadic(0, 0)).to_json(), "shape": [True]}
        )
    with pytest.raises(CompressionError):
        CandidateTable(
            donor_digest=_DUMMY_DIGEST,
            rows=(
                CandidateRow("w", Keep(), 16, Dyadic(0, 0), shape=(4, 4)),
                CandidateRow("w", Int8Channel(), 8, Dyadic(1, -6), shape=(2, 8)),
            ),
        )


def test_l9_format_selection_rejects_duplicate_arm_names() -> None:
    """[L9] FormatSelection rejects duplicate arm names in __post_init__ and from_json."""
    arm_rep = _make_arm("replica", alloc_seed=1, nbytes=512, fid_sel=0.80, fid_eval={"c0": 0.80})
    arm_p = _make_arm("cand", alloc_seed=2, nbytes=256, fid_sel=0.90, fid_eval={"c0": 0.90})
    arm_p_dup = _make_arm("cand", alloc_seed=9, nbytes=300, fid_sel=0.85, fid_eval={"c0": 0.85})
    arm_r = _make_arm("random", alloc_seed=3, nbytes=256, fid_sel=0.40, fid_eval={"c0": 0.40})
    sel = select([arm_rep, arm_p, arm_r], noise_units=0.01, seed=3, n_boot=50)

    with pytest.raises(CompressionError, match="duplicate arm name"):
        FormatSelection(
            picked=sel.picked,
            arms=(arm_rep, arm_p, arm_p_dup, arm_r),
            oracle_arm=sel.oracle_arm,
            random_arm=sel.random_arm,
            capture_fraction=sel.capture_fraction,
            capture_ci_95=sel.capture_ci_95,
            deflated_capture_gaussian=sel.deflated_capture_gaussian,
            deflated_capture_dist_free=sel.deflated_capture_dist_free,
            oracle_deflated_gaussian=sel.oracle_deflated_gaussian,
            oracle_deflated_dist_free=sel.oracle_deflated_dist_free,
            selection_score_deflated_gaussian=sel.selection_score_deflated_gaussian,
            selection_score_deflated_dist_free=sel.selection_score_deflated_dist_free,
            selection_k=sel.selection_k,
            generator_solvable_rate=sel.generator_solvable_rate,
            conditional_capture_fraction=sel.conditional_capture_fraction,
            hypervolume=sel.hypervolume,
            fell_back_to_replica=sel.fell_back_to_replica,
            dof_ledger=sel.dof_ledger,
            exposure_label=sel.exposure_label,
            config_digest=sel.config_digest,
            rule_hash=sel.rule_hash,
        )

    dup_json = {
        **sel.to_json(),
        "arms": [arm_rep.to_json(), arm_p.to_json(), arm_p_dup.to_json(), arm_r.to_json()],
    }
    with pytest.raises(CanonicalFormError):
        FormatSelection.from_json(dup_json)


def test_l10_3d_dedup_identical_objectives_and_chebyshev_fsum_no_drift() -> None:
    """[L10] 3-D _strict_pareto_allocations deduplicates identical objective vectors (matching 2-D)
    and scalable Chebyshev Path 2 recomputes cur_e via math.fsum without subtraction drift."""
    from arah.compress.pareto import _strict_pareto_allocations

    # Two distinct 3-D allocations with the EXACT SAME (bytes, error, latency_ms).
    a1 = Allocation({"t0": Keep(), "t1": Int8Channel()}, 300, Dyadic(1, -4), total_latency_ms=1.5)
    a2 = Allocation({"t0": Int8Channel(), "t1": Keep()}, 300, Dyadic(1, -4), total_latency_ms=1.5)
    assert a1.config_digest != a2.config_digest
    deduped = _strict_pareto_allocations([a1, a2], has_latency=True)
    assert len(deduped) == 1
    assert deduped[0].config_digest == min(a1.config_digest, a2.config_digest)

    # Scalable Chebyshev Path 2 (>2048 DP states) with extreme dynamic range (1e16 vs 1.0):
    # subtraction drift in cur_e - old_o.w_err_f must never corrupt coordinate descent!
    rows: list[CandidateRow] = []
    fmts: list[TensorFormat] = [Int4Group(32), Int8Channel(), Cast("float16"), Keep()]
    # Tensor 0 has a huge error scale (1e16), while tensors 1..13 have tiny O(1) errors.
    t0_errs = [
        Dyadic.from_float(1e16),
        Dyadic.from_float(1e8),
        Dyadic.from_float(1.0),
        Dyadic(0, 0),
    ]
    for fmt, b, e in zip(fmts, [100, 200, 300, 400], t0_errs, strict=True):
        rows.append(CandidateRow("t00", fmt, b, e))
    rng = random.Random(101)
    for ti in range(1, 14):
        es = sorted((rng.randint(10, 500) for _ in range(3)), reverse=True)
        for fmt, b, e in zip(
            fmts,
            [64 + ti * 5, 128 + ti * 11, 256 + ti * 17, 512 + ti * 23],
            [Dyadic(es[0], -10), Dyadic(es[1], -10), Dyadic(es[2], -10), Dyadic(0, 0)],
            strict=True,
        ):
            rows.append(CandidateRow(f"t{ti:02d}", fmt, b, e))
    tbl = CandidateTable(donor_digest=_DUMMY_DIGEST, rows=tuple(rows))
    front = frontier(tbl, points=8, include_replica=False)
    assert len(front) == 8
    for a, b in itertools.pairwise(front):
        assert a.total_bytes < b.total_bytes
        assert a.total_weighted_error > b.total_weighted_error


@pytest.mark.parametrize("noise_units", [0.0, 0.05])
def test_select_huge_selection_k_raises_compression_overflow(noise_units: float) -> None:
    """Huge selection_k (e.g. 10**400) raises CompressionError('compress.overflow')
    instead of raw OverflowError inside math.sqrt."""
    alloc = Allocation({"t0": Keep()}, 16, Dyadic(0, 0))
    rep = ArmOutcome(
        name="replica",
        alloc_digest=alloc.config_digest,
        bytes=16,
        latency_ms=None,
        fidelity_sel=0.9,
        fidelity_eval_by_cluster={"c0": 0.9, "c1": 0.85},
        forwards_used=2,
    )
    rnd = ArmOutcome(
        name="random",
        alloc_digest=alloc.config_digest,
        bytes=16,
        latency_ms=None,
        fidelity_sel=0.5,
        fidelity_eval_by_cluster={"c0": 0.5, "c1": 0.45},
        forwards_used=2,
    )
    with pytest.raises(CompressionError) as exc_info:
        select(
            [rep, rnd],
            noise_units=noise_units,
            seed=0,
            n_boot=20,
            selection_k=10**400,
        )
    assert exc_info.value.code == "compress.overflow"
