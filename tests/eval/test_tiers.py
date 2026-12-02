"""Tests for four isolated tiers, LOFO/LOGO folds, coarse gate feedback, and HoldoutGuard."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import pickle
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import pytest

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import HoldoutError, RoleError
from arah.eval.tiers import (
    TIERS,
    CertificationPower,
    FoldSplit,
    GateFeedback,
    HoldoutDecision,
    HoldoutGuard,
    HoldoutReceipt,
    LadderDiagnostics,
    LadderGate,
    LadderStepResult,
    TierItem,
    TierSplit,
    certification_power,
    check_single_split_panel,
    claimable_scope_for_items,
    clustered_leave_one_out,
    gate_feedback,
    lofo_splits,
    logo_splits,
    split_tiers,
)
from arah.meter import (
    DECISION_KINDS,
    DatasetRef,
    DecisionKind,
    ExposureLedger,
    check_roles,
    item_digest,
    items_digest,
)
from arah.store import Store


@dataclass(frozen=True)
class _DonorExposure:
    """Matches arah.meter.DonorExposureLike."""

    exposed: str = "unknown"
    training_cutoff: str | None = None
    evidence: str | None = None


def _make_items(
    n: int,
    *,
    n_clusters: int | None = None,
    n_generators: int | None = None,
    timestamps: list[float | str] | None = None,
    prefix: str = "item",
) -> list[TierItem]:
    out: list[TierItem] = []
    for i in range(n):
        cid = f"c{i % n_clusters}" if n_clusters is not None else None
        gid = f"g{i % n_generators}" if n_generators is not None else None
        ts = timestamps[i] if timestamps is not None else None
        out.append(
            TierItem.from_bytes(
                f"{prefix}_{i}",
                f"{prefix}-payload-{i}".encode(),
                cluster_id=cid,
                generator_id=gid,
                timestamp=ts,
                covariates={"length": float(10 + i), "bucket": f"b{i % 3}"},
            )
        )
    return out


# --- Off-POSIX import safety -------------------------------------------------------------


def test_tiers_import_is_off_posix_safe() -> None:
    code = (
        "import sys\n"
        "sys.modules['fcntl'] = None\n"
        "import arah.eval.tiers as t\n"
        "assert 'arah.store' not in sys.modules\n"
        "assert 'arah.store.repo' not in sys.modules\n"
        "items = [t.TierItem.from_bytes(f'i{i}', f'b{i}'.encode()) for i in range(10)]\n"
        "sp = t.split_tiers(items, seed=0)\n"
        "g = t.HoldoutGuard.from_split(sp, threshold=0.5)\n"
        "d = g.evaluate(0.8, config_digest='off-posix')\n"
        "assert d.passed is True\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


# --- TierItem & TierSplit invariants -----------------------------------------------------


def test_tier_item_validation_and_immutability() -> None:
    raw = {"length": 42.0, "family": "alpha"}
    it = TierItem.from_bytes("x0", b"hello", cluster_id="c0", generator_id="g0", covariates=raw)
    raw["length"] = 999.0  # mutating caller dict must not mutate TierItem
    assert isinstance(it.covariates, MappingProxyType)
    assert it.covariates["length"] == 42.0
    assert it.digest == item_digest(b"hello")

    with pytest.raises(HoldoutError):
        TierItem(item_id="", digest=it.digest)
    with pytest.raises(HoldoutError):
        TierItem(item_id="x1", digest="not-a-sha256")
    with pytest.raises(HoldoutError):
        TierItem(item_id="x1", digest=it.digest, timestamp=float("nan"))
    with pytest.raises(HoldoutError):
        TierItem(item_id="x1", digest=it.digest, timestamp=True)  # type: ignore[arg-type]
    with pytest.raises(HoldoutError):
        TierItem(item_id="x1", digest=it.digest, covariates={"k": float("inf")})
    with pytest.raises(HoldoutError):
        TierItem(item_id="x1", digest=it.digest, covariates={"k": True})  # type: ignore[dict-item]


def test_split_tiers_deterministic_disjoint_and_role_mapping() -> None:
    items = _make_items(100, n_clusters=25, n_generators=5)
    s1 = split_tiers(items, fractions=(0.5, 0.15, 0.15, 0.2), seed=7, cluster_by="cluster_id")
    s2 = split_tiers(items, fractions=(0.5, 0.15, 0.15, 0.2), seed=7, cluster_by="cluster_id")
    s3 = split_tiers(items, fractions=(0.5, 0.15, 0.15, 0.2), seed=99, cluster_by="cluster_id")

    assert s1 == s2
    assert s1.digest == s2.digest
    assert s1.digest != s3.digest
    assert len(s1.practice) + len(s1.gate) + len(s1.calibration) + len(s1.holdout) == 100
    assert all(len(s1.tier(t)) > 0 for t in TIERS)

    # Zero digest overlap and zero cluster overlap across all 4 tiers.
    seen_digests: set[str] = set()
    seen_clusters: set[str] = set()
    for t in TIERS:
        tier_items = s1.tier(t)
        d_set = {it.digest for it in tier_items}
        c_set = {it.cluster_id for it in tier_items if it.cluster_id is not None}
        assert seen_digests.isdisjoint(d_set)
        assert seen_clusters.isdisjoint(c_set)
        seen_digests |= d_set
        seen_clusters |= c_set

    # Clean mapping to arah.meter.DatasetRef roles and check_roles verification.
    refs = s1.to_dataset_refs(prefix="exp1")
    assert refs["practice"].role == "selection"
    assert refs["gate"].role == "evaluation"
    assert refs["calibration"].role == "calibration"
    assert refs["holdout"].role == "holdout"
    assert refs["holdout"].items_digest == items_digest(it.digest for it in s1.holdout)
    item_map = {refs[t].name: frozenset(it.digest for it in s1.tier(t)) for t in TIERS}
    check_roles(*refs.values(), item_ids=item_map)


def test_tier_split_direct_construction_refuses_digest_and_cluster_leak() -> None:
    items = _make_items(4, n_clusters=2)
    # Direct digest overlap across tiers
    with pytest.raises(HoldoutError) as ei:
        TierSplit(
            practice=(items[0],),
            gate=(items[0],),
            calibration=(items[2],),
            holdout=(items[3],),
        )
    assert ei.value.code == "eval.holdout_overlap"

    # Direct cluster_id overlap across tiers (items[0] and items[2] share cluster c0)
    with pytest.raises(HoldoutError) as ei2:
        TierSplit(
            practice=(items[0],),
            gate=(items[1],),
            calibration=(items[2],),
            holdout=(items[3],),
        )
    assert ei2.value.code == "eval.cluster_leak"


def test_split_tiers_temporal_cutoff_enforced() -> None:
    # 80 pre-cutoff items (dates 2025-01-..), 20 post-cutoff items (dates 2026-06-..)
    timestamps = [f"2025-01-{(i % 28) + 1:02d}" for i in range(80)] + [
        f"2026-06-{(i % 20) + 1:02d}" for i in range(20)
    ]
    # Keep pre-cutoff and post-cutoff in separate clusters
    items = [
        TierItem.from_bytes(
            f"it_{i}",
            f"payload-{i}".encode(),
            cluster_id=f"pre_{i // 4}" if i < 80 else f"post_{(i - 80) // 4}",
            timestamp=timestamps[i],
        )
        for i in range(100)
    ]
    split = split_tiers(
        items,
        fractions=(0.5, 0.15, 0.15, 0.2),
        seed=1,
        cluster_by="cluster_id",
        cutoff_timestamp="2025-12-31",
    )
    assert len(split.holdout) == 20
    assert all(
        isinstance(it.timestamp, str) and it.timestamp > "2025-12-31" for it in split.holdout
    )

    # Insufficient post-cutoff items must raise HoldoutError("eval.holdout_cutoff")
    with pytest.raises(HoldoutError) as ei:
        split_tiers(
            items,
            fractions=(0.4, 0.1, 0.1, 0.4),  # needs 40 holdout, only 20 post-cutoff exist
            seed=1,
            cluster_by="cluster_id",
            cutoff_timestamp="2025-12-31",
        )
    assert ei.value.code == "eval.holdout_cutoff"

    # Cutoff after all items -> zero eligible items
    with pytest.raises(HoldoutError) as ei2:
        split_tiers(
            items,
            fractions=(0.5, 0.15, 0.15, 0.2),
            seed=1,
            cutoff_timestamp="2027-01-01",
        )
    assert ei2.value.code == "eval.holdout_cutoff"

    # Mixed timestamp types (numeric cutoff vs string timestamps)
    with pytest.raises(HoldoutError) as ei3:
        split_tiers(items, cutoff_timestamp=100.0)
    assert ei3.value.code == "eval.holdout_cutoff"


def test_split_tiers_similarity_audit_enforced() -> None:
    items = _make_items(20)
    # Near-duplicate detector: identical lengths -> sim = 1.0, else 0.0
    # Here every item has distinct length 10..29, so cross similarity is 0.0 -> passes.
    s_ok = split_tiers(
        items,
        seed=3,
        similarity_fn=lambda a, b: 1.0 if a.covariates["length"] == b.covariates["length"] else 0.0,
        max_cross_similarity=0.5,
    )
    assert len(s_ok.holdout) > 0

    # Constant similarity 0.95 > 0.8 -> must raise HoldoutError("eval.holdout_similarity")
    with pytest.raises(HoldoutError) as ei:
        split_tiers(
            items,
            seed=3,
            similarity_fn=lambda a, b: 0.95,
            max_cross_similarity=0.8,
        )
    assert ei.value.code == "eval.holdout_similarity"

    # Passing similarity_fn without max_cross_similarity (or vice versa) fails cleanly
    with pytest.raises(HoldoutError):
        split_tiers(items, similarity_fn=lambda a, b: 0.0)
    with pytest.raises(HoldoutError):
        split_tiers(items, max_cross_similarity=0.5)


def test_split_tiers_invalid_inputs() -> None:
    items = _make_items(10)
    with pytest.raises(HoldoutError):
        split_tiers([])
    with pytest.raises(HoldoutError):
        split_tiers([items[0], items[0]])
    with pytest.raises(HoldoutError):
        split_tiers(items, fractions=(0.5, 0.5, 0.5, 0.5))
    with pytest.raises(HoldoutError):
        split_tiers(items, fractions=(0.5, 0.2, -0.1, 0.4))
    with pytest.raises(HoldoutError):
        split_tiers(items, seed=True)  # type: ignore[arg-type]


# --- LOFO / LOGO & check_single_split_panel ----------------------------------------------


def test_lofo_and_logo_splits_and_claimable_scope() -> None:
    # Single generator across 3 families -> each LOFO fold is scoped to generator:g0
    single_gen_items = [
        TierItem.from_bytes(
            f"s_{i}", f"single-{i}".encode(), cluster_id=f"fam_{i % 3}", generator_id="g0"
        )
        for i in range(9)
    ]
    lofo = lofo_splits(single_gen_items)
    assert len(lofo) == 3
    for fold in lofo:
        assert isinstance(fold, FoldSplit)
        assert fold.group_by == "cluster_id"
        assert len(fold.test) == 3
        assert len(fold.train) == 6
        assert {it.cluster_id for it in fold.test} == {fold.held_out_group}
        assert fold.held_out_group not in {it.cluster_id for it in fold.train}
        assert fold.claimable_scope == ("generator:g0",)

    # Multi-generator items -> LOGO holds out one generator per fold
    multi_gen_items = _make_items(12, n_clusters=4, n_generators=3)
    logo = logo_splits(multi_gen_items)
    assert len(logo) == 3
    for fold in logo:
        assert fold.group_by == "generator_id"
        assert fold.claimable_scope == (f"generator:{fold.held_out_group}",)
        assert {it.generator_id for it in fold.test} == {fold.held_out_group}
        assert fold.held_out_group not in {it.generator_id for it in fold.train}

    # Aggregated validation across multiple generators upgrades claimable_scope
    assert claimable_scope_for_items(single_gen_items) == ("generator:g0",)
    multi_scope = claimable_scope_for_items(multi_gen_items)
    assert multi_scope[0] == "cross-generator"
    assert set(multi_scope[1:]) == {"generator:g0", "generator:g1", "generator:g2"}

    # Missing group or only 1 group must raise HoldoutError
    with pytest.raises(HoldoutError):
        clustered_leave_one_out(_make_items(4), group_by="cluster_id")
    with pytest.raises(HoldoutError):
        logo_splits(single_gen_items)


def test_check_single_split_panel() -> None:
    items = _make_items(20)
    split = split_tiers(items, seed=5)
    assert check_single_split_panel(split.practice, split) == "practice"
    assert check_single_split_panel([it.digest for it in split.holdout], split) == "holdout"

    # Mixed tiers must raise HoldoutError("eval.mixed_tiers")
    with pytest.raises(HoldoutError) as ei:
        check_single_split_panel([split.practice[0], split.holdout[0]], split)
    assert ei.value.code == "eval.mixed_tiers"

    # Unknown item or empty panel
    outsider = TierItem.from_bytes("ext", b"outside")
    with pytest.raises(HoldoutError):
        check_single_split_panel([outsider], split)
    with pytest.raises(HoldoutError):
        check_single_split_panel([], split)


# --- Coarse Gate Feedback ----------------------------------------------------------------


def test_gate_feedback_is_strictly_coarse() -> None:
    fb_pass = gate_feedback(0.83, 0.75)
    assert isinstance(fb_pass, GateFeedback)
    assert fb_pass.decision == "pass"
    assert fb_pass.threshold == 0.75
    assert fb_pass.bucket == "above_threshold"
    # No raw score field exposed anywhere on GateFeedback
    assert not hasattr(fb_pass, "score")
    assert "0.83" not in repr(fb_pass)

    fb_fail = gate_feedback(0.71, 0.75)
    assert fb_fail.decision == "fail"
    assert fb_fail.bucket == "below_threshold"

    fb_inc = gate_feedback(0.76, 0.75, inconclusive_band=0.02)
    assert fb_inc.decision == "inconclusive"
    assert fb_inc.bucket == "near_threshold"

    fb_bucket = gate_feedback(0.83, 0.75, bucket_edges=(0.5, 0.75, 0.9))
    assert fb_bucket.decision == "pass"
    assert fb_bucket.bucket == "[0.75, 0.9)"
    assert "0.83" not in fb_bucket.bucket

    # Lower-is-better metric (e.g. error rate): bucket wording matches actual score vs threshold
    fb_low_pass = gate_feedback(0.03, 0.05, higher_is_better=False)
    assert fb_low_pass.decision == "pass"
    assert fb_low_pass.bucket == "below_threshold"
    fb_low_fail = gate_feedback(0.08, 0.05, higher_is_better=False)
    assert fb_low_fail.decision == "fail"
    assert fb_low_fail.bucket == "above_threshold"
    fb_low_inc = gate_feedback(0.05, 0.05, higher_is_better=False, inconclusive_band=0.01)
    assert fb_low_inc.decision == "inconclusive"
    assert fb_low_inc.bucket == "near_threshold"

    with pytest.raises(HoldoutError):
        gate_feedback(float("nan"), 0.5)
    with pytest.raises(HoldoutError):
        gate_feedback(0.5, 0.5, bucket_edges=(0.8, 0.5))


# --- CertificationPower ------------------------------------------------------------------


def test_certification_power_exact_lean_bounds() -> None:
    p1 = certification_power(59, alpha=0.05, delta=0.05)
    assert isinstance(p1, CertificationPower)
    assert p1.n_min == 59
    assert p1.powered is True
    assert p1.achieved_tail <= 0.05
    assert (1.0 - 0.05) ** 58 > 0.05

    p2 = certification_power(298, alpha=0.01, delta=0.05)
    assert p2.n_min == 299
    assert p2.powered is False

    p3 = certification_power(299, alpha=0.01, delta=0.05)
    assert p3.n_min == 299
    assert p3.powered is True
    assert p3.achieved_tail <= 0.05


# --- Decision-Only HoldoutGuard ----------------------------------------------------------


def test_holdout_guard_single_use_and_score_sealing() -> None:
    items = _make_items(60)
    split = split_tiers(items, fractions=(0.4, 0.1, 0.1, 0.4), seed=0)
    refs = split.to_dataset_refs(prefix="g1")
    holdout_ids = [it.digest for it in split.holdout]

    ledger = ExposureLedger()
    guard = HoldoutGuard(
        refs["holdout"],
        holdout_ids,
        threshold=0.80,
        ledger=ledger,
        max_queries=1,
    )
    # Threshold is immutable
    with pytest.raises(AttributeError):
        guard.threshold = 0.1  # type: ignore[misc]

    dec = guard.evaluate(0.87342, config_digest="cfg-001")
    assert isinstance(dec, HoldoutDecision)
    assert dec.passed is True
    assert dec.verdict == "pass"
    assert dec.threshold == 0.80
    assert dec.n_items == len(split.holdout)
    assert dec.holdout_digest == refs["holdout"].items_digest
    assert dec.config_digest == "cfg-001"
    # In-memory session ledger never yields "held-out"
    assert dec.exposure_label == "session-unverified"
    # Raw continuous score is sealed, never exposed on decision or receipt repr
    assert not hasattr(dec, "score")
    assert "0.87342" not in repr(dec)
    assert len(guard.history) == 1
    assert isinstance(guard.history[0], HoldoutReceipt)
    assert "0.87342" not in repr(guard.history[0])

    # Second query refused when max_queries=1
    with pytest.raises(HoldoutError) as ei:
        guard.evaluate(0.91, config_digest="cfg-002")
    assert ei.value.code == "eval.holdout_exposed"

    # Audit mode records and marks reused-tainted instead of raising
    audit_dec = guard.evaluate(0.70, config_digest="cfg-003", audit=True)
    assert audit_dec.exposure_label == "reused-tainted"
    assert audit_dec.passed is False
    assert audit_dec.verdict == "fail"
    assert len(guard.history) == 2


def test_holdout_guard_blocks_prior_decision_exposure() -> None:
    items = _make_items(30)
    ids = [it.digest for it in items]
    holdout_ref = DatasetRef.of("holdout_panel", "holdout", ids[:15])
    # Re-bundled selection panel overlapping one holdout item!
    selection_ref = DatasetRef.of("selection_panel", "selection", [ids[0], *ids[15:]])

    ledger = ExposureLedger()
    ledger.register(selection_ref, [ids[0], *ids[15:]])
    # Decision reads selection_panel (exposing ids[0]) BEFORE holdout_panel is registered
    ledger.query(selection_ref, decision="hp-search-1", n_items=selection_ref.n, kind="tuning")

    guard = HoldoutGuard(holdout_ref, ids[:15], threshold=0.5, ledger=ledger)
    with pytest.raises(HoldoutError) as ei:
        guard.evaluate(0.9, config_digest="cfg-leak")
    assert ei.value.code == "eval.holdout_exposed"

    # In audit mode it reports reused-tainted rather than sealed holdout
    audit_dec = guard.evaluate(0.9, config_digest="cfg-leak", audit=True)
    assert audit_dec.exposure_label == "reused-tainted"


def test_holdout_guard_failed_gates_immutable_and_donor_exposure_rules(tmp_path: Path) -> None:
    items = _make_items(60)
    ids = [it.digest for it in items]
    holdout_ref = DatasetRef.of("final_holdout", "holdout", ids)
    ledger_path = tmp_path / "exposure.jsonl"

    # Register & save anchor before any decisions
    init_ledger = ExposureLedger()
    init_ledger.register(holdout_ref, ids)
    anchor = init_ledger.save(ledger_path)

    # 1) Loaded & anchored, but donor_exposure omitted (defaults to "unknown"):
    #    MUST yield "fresh-to-author", NEVER "held-out"!
    loaded_unknown = ExposureLedger.load(ledger_path, digest=anchor)
    guard_unknown = HoldoutGuard(
        holdout_ref,
        ids,
        threshold=0.80,
        ledger=loaded_unknown,
    )
    dec_unknown = guard_unknown.evaluate(0.65, config_digest="cfg-fail")
    assert dec_unknown.passed is False
    assert dec_unknown.verdict == "fail"
    assert dec_unknown.exposure_label == "fresh-to-author"
    # Failed gate stays recorded verbatim in immutable history
    assert isinstance(guard_unknown.history, tuple)
    assert guard_unknown.history[0].decision.verdict == "fail"

    # 2) Loaded & anchored with donor_exposure="claimed-none", evidence, and post-cutoff date:
    #    yields "held-out"!
    loaded_sealed = ExposureLedger.load(ledger_path, digest=anchor)
    guard_sealed = HoldoutGuard(
        holdout_ref,
        ids,
        threshold=0.80,
        ledger=loaded_sealed,
        ledger_target=ledger_path,
        donor_exposure=_DonorExposure(
            exposed="claimed-none",
            training_cutoff="2025-12-31",
            evidence="post-cutoff benchmark release",
        ),
        earliest_item_date="2026-03-01",
    )
    dec_sealed = guard_sealed.evaluate(0.85, config_digest="cfg-pass")
    assert dec_sealed.passed is True
    assert dec_sealed.verdict == "pass"
    assert dec_sealed.exposure_label == "held-out"

    # Reloading from the file after persistence refuses a second holdout query!
    reloaded = ExposureLedger.load(ledger_path, digest=anchor)
    guard_again = HoldoutGuard(
        holdout_ref,
        ids,
        threshold=0.80,
        ledger=reloaded,
        donor_exposure=_DonorExposure(
            exposed="claimed-none",
            training_cutoff="2025-12-31",
            evidence="post-cutoff benchmark release",
        ),
        earliest_item_date="2026-03-01",
    )
    with pytest.raises(HoldoutError) as ei:
        guard_again.evaluate(0.90, config_digest="cfg-second")
    assert ei.value.code == "eval.holdout_exposed"


def test_holdout_guard_works_with_store_backed_ledger(tmp_path: Path) -> None:
    store = Store.init(tmp_path)
    items = _make_items(60)
    ids = [it.digest for it in items]
    holdout_ref = DatasetRef.of("store_holdout", "holdout", ids)

    led = ExposureLedger()
    led.register(holdout_ref, ids)
    anchor = led.save(store, author="tester", message="register holdout")

    loaded = ExposureLedger.load(store, digest=anchor)
    guard = HoldoutGuard(
        holdout_ref,
        ids,
        threshold=0.75,
        ledger=loaded,
        ledger_target=store,
        donor_exposure=_DonorExposure(
            exposed="claimed-none",
            training_cutoff="2025-06-01",
            evidence="post-cutoff holdout",
        ),
        earliest_item_date="2026-01-15",
    )
    dec = guard.evaluate(0.82, config_digest="cfg-store-1")
    assert dec.passed is True
    assert dec.exposure_label == "held-out"
    assert dec.power.powered is True

    # Reload from Store: second evaluation is blocked by persisted label history
    reloaded = ExposureLedger.load(store, digest=anchor)
    guard2 = HoldoutGuard(holdout_ref, ids, threshold=0.75, ledger=reloaded)
    with pytest.raises(HoldoutError) as ei:
        guard2.evaluate(0.90, config_digest="cfg-store-2")
    assert ei.value.code == "eval.holdout_exposed"


def test_holdout_guard_require_power_and_role_validation() -> None:
    items = _make_items(10)
    ids = [it.digest for it in items]
    sel_ref = DatasetRef.of("sel", "selection", ids)
    with pytest.raises(HoldoutError):
        HoldoutGuard(sel_ref, ids, threshold=0.5)

    holdout_ref = DatasetRef.of("small_holdout", "holdout", ids)
    guard = HoldoutGuard(
        holdout_ref,
        ids,
        threshold=0.5,
        alpha=0.05,
        delta=0.05,
        require_power=True,
    )
    # n=10 < n_min=59 -> inconclusive when require_power=True
    dec = guard.evaluate(0.99, config_digest="cfg-underpowered")
    assert dec.power.powered is False
    assert dec.verdict == "inconclusive"
    assert dec.passed is None

    # Mismatched item_ids vs holdout_ref rejected cleanly
    with pytest.raises((HoldoutError, RoleError)):
        HoldoutGuard(holdout_ref, ids[:-1], threshold=0.5)


def test_split_tiers_callable_and_covariate_clustering_and_numeric_cutoff() -> None:
    items = [
        TierItem.from_bytes(
            f"num_{i}",
            f"num-payload-{i}".encode(),
            cluster_id=f"c_{i // 2}",
            timestamp=float(i),
            covariates={"family": f"fam_{i // 4}"},
        )
        for i in range(40)
    ]
    # Cluster by covariate "family" (and cluster_id simultaneously via connected components)
    sp_cov = split_tiers(items, seed=4, cluster_by="family", cutoff_timestamp=29.5)
    assert len(sp_cov.holdout) >= 8
    assert all(isinstance(it.timestamp, float) and it.timestamp > 29.5 for it in sp_cov.holdout)
    # No family leaks across tiers
    fams_by_tier = [{it.covariates["family"] for it in sp_cov.tier(t)} for t in TIERS]
    for i in range(len(fams_by_tier)):
        for j in range(i + 1, len(fams_by_tier)):
            assert fams_by_tier[i].isdisjoint(fams_by_tier[j])

    # Cluster by callable
    sp_fn = split_tiers(items, seed=5, cluster_by=lambda it: str(it.covariates["family"]))
    assert sp_fn.cluster_key == "<lambda>"

    # Mixed-timestamp cluster (one pre-cutoff, one post-cutoff in same cluster) cannot enter holdout
    mixed = [
        TierItem.from_bytes("m0", b"m0", cluster_id="mixed", timestamp=1.0),
        TierItem.from_bytes("m1", b"m1", cluster_id="mixed", timestamp=100.0),
        TierItem.from_bytes("p0", b"p0", cluster_id="pure_pre", timestamp=2.0),
        TierItem.from_bytes("p1", b"p1", cluster_id="pure_pre", timestamp=3.0),
    ]
    with pytest.raises(HoldoutError) as ei:
        split_tiers(mixed, fractions=(0.5, 0.0, 0.0, 0.5), cutoff_timestamp=50.0)
    assert ei.value.code == "eval.holdout_cutoff"


@pytest.mark.parametrize("kind", DECISION_KINDS)
def test_holdout_guard_blocks_all_decision_kinds(kind: DecisionKind) -> None:
    items = _make_items(20)
    ids = [it.digest for it in items]
    holdout_ref = DatasetRef.of("h_panel", "holdout", ids[:10])
    sel_ref = DatasetRef.of("s_panel", "selection", [ids[0], *ids[10:]])

    ledger = ExposureLedger()
    ledger.register(sel_ref, [ids[0], *ids[10:]])
    ledger.query(sel_ref, decision=f"dec-{kind}", n_items=sel_ref.n, kind=kind)

    guard = HoldoutGuard(holdout_ref, ids[:10], threshold=0.5, ledger=ledger)
    with pytest.raises(HoldoutError) as ei:
        guard.evaluate(0.9, config_digest=f"cfg-{kind}")
    assert ei.value.code == "eval.holdout_exposed"


def test_holdout_guard_claimed_overlap_never_sealed_and_canonical_receipts(tmp_path: Path) -> None:
    items = _make_items(60)
    ids = [it.digest for it in items]
    holdout_ref = DatasetRef.of("overlap_holdout", "holdout", ids)
    path = tmp_path / "overlap.jsonl"

    led = ExposureLedger()
    led.register(holdout_ref, ids)
    anchor = led.save(path)

    loaded = ExposureLedger.load(path, digest=anchor)
    guard = HoldoutGuard(
        holdout_ref,
        ids,
        threshold=0.7,
        ledger=loaded,
        max_queries=2,
        donor_exposure=_DonorExposure(
            exposed="claimed-overlap",
            training_cutoff="2025-01-01",
            evidence="donor saw benchmark",
        ),
        earliest_item_date="2026-01-01",
    )
    d1 = guard.evaluate(0.8, config_digest="cfg-1")
    assert d1.exposure_label == "fresh-to-author"
    assert d1.exposure_label != "held-out"

    # Second query within max_queries=2 is marked reused-tainted (never held-out)
    d2 = guard.evaluate(0.6, config_digest="cfg-2")
    assert d2.exposure_label == "reused-tainted"
    assert d2.verdict == "fail"
    assert guard.remaining_queries == 0

    # Third query exceeds max_queries=2 -> refused
    with pytest.raises(HoldoutError) as ei:
        guard.evaluate(0.9, config_digest="cfg-3")
    assert ei.value.code == "eval.holdout_exposed"

    # Canonical JSON round-trip of decision and receipt
    raw_dec = canonical_dumps(d1.to_json())
    assert canonical_loads(raw_dec) == d1.to_json()
    raw_rec = canonical_dumps(guard.history[0].to_json())
    assert canonical_loads(raw_rec) == guard.history[0].to_json()


# --- Regression tests for Fix Round 1 ----------------------------------------------------


def test_holdout_guard_item_level_exposure_blocks_subsets_supersets_and_later_reuse() -> None:
    items = _make_items(25)
    ids = [it.digest for it in items]
    holdout_ids = ids[:15]
    extra_ids = ids[15:]
    holdout_ref = DatasetRef.of("orig_holdout", "holdout", holdout_ids)

    ledger = ExposureLedger()
    guard = HoldoutGuard(holdout_ref, holdout_ids, threshold=0.5, ledger=ledger, max_queries=3)
    d1 = guard.evaluate(0.8, config_digest="cfg-1")
    assert d1.passed is True

    # Item-level query is recorded in the ledger after query 1
    exp = ledger.exposure(holdout_ref)
    assert exp.exposed_items == len(holdout_ids)
    assert exp.queries == 1
    assert any(
        q.decision == f"holdout-guard:{holdout_ref.items_digest}:0:cfg-1"
        and q.unseal == "holdout-guard-eval:cfg-1"
        for q in ledger.queries
    )

    # Direct ExposureLedger.label on a renamed panel of those items is refused
    renamed_ref = DatasetRef.of("renamed_holdout", "holdout", holdout_ids)
    ledger.register(renamed_ref, holdout_ids)
    with pytest.raises(RoleError) as re_exc:
        ledger.label(renamed_ref)
    assert re_exc.value.code == "role.exposed"

    # Re-bundled SUBSET panel MUST be rejected as external exposure even with max_queries=5
    subset_ids = holdout_ids[:5]
    subset_ref = DatasetRef.of("subset_holdout", "holdout", subset_ids)
    sub_guard = HoldoutGuard(subset_ref, subset_ids, threshold=0.5, ledger=ledger, max_queries=5)
    with pytest.raises(HoldoutError) as ei_sub:
        sub_guard.evaluate(0.9, config_digest="cfg-sub")
    assert ei_sub.value.code == "eval.holdout_exposed"
    # Audit mode still works and marks reused-tainted
    sub_audit = sub_guard.evaluate(0.9, config_digest="cfg-sub-audit", audit=True)
    assert sub_audit.exposure_label == "reused-tainted"

    # Re-bundled SUPERSET panel MUST be rejected as external exposure even with max_queries=5
    superset_ids = [*holdout_ids, *extra_ids]
    superset_ref = DatasetRef.of("superset_holdout", "holdout", superset_ids)
    sup_guard = HoldoutGuard(
        superset_ref, superset_ids, threshold=0.5, ledger=ledger, max_queries=5
    )
    with pytest.raises(HoldoutError) as ei_sup:
        sup_guard.evaluate(0.9, config_digest="cfg-sup")
    assert ei_sup.value.code == "eval.holdout_exposed"

    # Later external decision touching an item blocks remaining queries on a max_queries=3 guard
    ledger2 = ExposureLedger()
    h2_ref = DatasetRef.of("h2", "holdout", holdout_ids)
    g2 = HoldoutGuard(h2_ref, holdout_ids, threshold=0.5, ledger=ledger2, max_queries=3)
    g2.evaluate(0.8, config_digest="q1")
    sel_ref = DatasetRef.of("later_sel", "selection", [holdout_ids[0], *extra_ids])
    ledger2.register(sel_ref, [holdout_ids[0], *extra_ids])
    ledger2.query(
        sel_ref, decision="later-tuning", n_items=sel_ref.n, kind="tuning", unseal="leak-test"
    )
    with pytest.raises(HoldoutError) as ei_later:
        g2.evaluate(0.9, config_digest="q2")
    assert ei_later.value.code == "eval.holdout_exposed"


def test_holdout_guard_max_queries_persists_across_file_and_store_reloads_and_renames(
    tmp_path: Path,
) -> None:
    items = _make_items(60)
    ids = [it.digest for it in items]
    ref_v1 = DatasetRef.of("panel_v1", "holdout", ids)
    ref_v2 = DatasetRef.of("panel_v2_renamed", "holdout", ids)
    ref_v3 = DatasetRef.of("panel_v3_renamed", "holdout", ids)
    donor = _DonorExposure(
        exposed="claimed-none",
        training_cutoff="2025-12-31",
        evidence="post-cutoff benchmark",
    )

    # 1) File-backed ledger with max_queries=2 across reloads AND panel renames
    ledger_path = tmp_path / "max_q2.jsonl"
    init = ExposureLedger()
    init.register(ref_v1, ids)
    anchor = init.save(ledger_path)

    l1 = ExposureLedger.load(ledger_path, digest=anchor)
    g1 = HoldoutGuard(
        ref_v1,
        ids,
        threshold=0.7,
        ledger=l1,
        ledger_target=ledger_path,
        max_queries=2,
        donor_exposure=donor,
        earliest_item_date="2026-02-01",
    )
    d1 = g1.evaluate(0.8, config_digest="run-1")
    assert d1.exposure_label == "held-out"
    assert g1.queries_used == 1
    assert g1.remaining_queries == 1

    # Reload and rename panel: query 2 is allowed (reused-tainted) and persisted!
    l2 = ExposureLedger.load(ledger_path, digest=anchor)
    g2 = HoldoutGuard(
        ref_v2,
        ids,
        threshold=0.7,
        ledger=l2,
        ledger_target=ledger_path,
        max_queries=2,
        donor_exposure=donor,
        earliest_item_date="2026-02-01",
    )
    assert g2.queries_used == 1
    assert g2.remaining_queries == 1
    d2 = g2.evaluate(0.6, config_digest="run-2")
    assert d2.exposure_label == "reused-tainted"
    assert d2.verdict == "fail"
    assert g2.queries_used == 2
    assert g2.remaining_queries == 0

    # Reload again under original OR renamed panel: 3rd evaluation MUST be refused!
    l3 = ExposureLedger.load(ledger_path, digest=anchor)
    g3 = HoldoutGuard(
        ref_v3,
        ids,
        threshold=0.7,
        ledger=l3,
        ledger_target=ledger_path,
        max_queries=2,
    )
    assert g3.queries_used == 2
    assert g3.remaining_queries == 0
    with pytest.raises(HoldoutError) as ei_file:
        g3.evaluate(0.9, config_digest="run-3")
    assert ei_file.value.code == "eval.holdout_exposed"

    # Audit query also persists across reloads
    d3_audit = g3.evaluate(0.9, config_digest="run-3-audit", audit=True)
    assert d3_audit.exposure_label == "reused-tainted"
    l4 = ExposureLedger.load(ledger_path, digest=anchor)
    g4 = HoldoutGuard(ref_v1, ids, threshold=0.7, ledger=l4, max_queries=2)
    assert g4.queries_used == 3

    # 2) Store-backed ledger with max_queries=2 across reloads
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    store = Store.init(store_dir)
    s_init = ExposureLedger()
    s_init.register(ref_v1, ids)
    s_anchor = s_init.save(store, author="tester", message="init")

    sl1 = ExposureLedger.load(store, digest=s_anchor)
    sg1 = HoldoutGuard(
        ref_v1,
        ids,
        threshold=0.7,
        ledger=sl1,
        ledger_target=store,
        max_queries=2,
        donor_exposure=donor,
        earliest_item_date="2026-02-01",
    )
    sd1 = sg1.evaluate(0.85, config_digest="store-1")
    assert sd1.exposure_label == "held-out"

    sl2 = ExposureLedger.load(store, digest=s_anchor)
    sg2 = HoldoutGuard(
        ref_v2,
        ids,
        threshold=0.7,
        ledger=sl2,
        ledger_target=store,
        max_queries=2,
    )
    assert sg2.queries_used == 1
    sd2 = sg2.evaluate(0.65, config_digest="store-2")
    assert sd2.exposure_label == "reused-tainted"

    sl3 = ExposureLedger.load(store, digest=s_anchor)
    sg3 = HoldoutGuard(ref_v1, ids, threshold=0.7, ledger=sl3, ledger_target=store, max_queries=2)
    assert sg3.queries_used == 2
    with pytest.raises(HoldoutError) as ei_store:
        sg3.evaluate(0.95, config_digest="store-3")
    assert ei_store.value.code == "eval.holdout_exposed"


def test_certification_power_extreme_alpha_and_huge_n_no_hang_or_overflow() -> None:
    # Extreme tiny alpha where ratio overflows float64 -> HoldoutError("eval.holdout_invalid")
    with pytest.raises(HoldoutError) as ei:
        certification_power(10, alpha=1e-309, delta=0.05)
    assert ei.value.code == "eval.holdout_invalid"

    # alpha=1e-30 must return instantaneously (no infinite loop when n_min >= 2^52)
    t0 = time.perf_counter()
    cp = certification_power(10, alpha=1e-30, delta=0.05)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert cp.n_min > (1 << 52)
    assert cp.powered is False

    # Huge n_items must not raise raw OverflowError in math.exp(n * log_1ma)
    cp_huge = certification_power(10**400, alpha=0.05, delta=0.05)
    assert cp_huge.achieved_tail == 0.0
    assert cp_huge.powered is True


def test_tiers_negative_zero_canonical_and_strict_input_validation() -> None:
    # -0.0 normalizes to +0.0 everywhere so canonical JSON matches +0.0 identically
    it_neg = TierItem.from_bytes("z", b"zero", timestamp=-0.0, covariates={"v": -0.0})
    it_pos = TierItem.from_bytes("z", b"zero", timestamp=0.0, covariates={"v": 0.0})
    assert math.copysign(1.0, float(it_neg.timestamp)) > 0.0  # type: ignore[arg-type]
    assert math.copysign(1.0, float(it_neg.covariates["v"])) > 0.0
    assert canonical_dumps(it_neg.to_json()) == canonical_dumps(it_pos.to_json())

    ref = DatasetRef.of("zero_holdout", "holdout", [it_neg.digest])
    guard = HoldoutGuard(ref, [it_neg.digest], threshold=-0.0, inconclusive_band=-0.0)
    dec = guard.evaluate(-0.0, config_digest="neg-zero")
    assert math.copysign(1.0, dec.threshold) > 0.0
    assert canonical_loads(canonical_dumps(dec.to_json())) == dec.to_json()

    # Huge int overflow raises HoldoutError (not raw OverflowError)
    with pytest.raises(HoldoutError) as ei_ov:
        gate_feedback(10**400, 0.5)  # type: ignore[arg-type]
    assert ei_ov.value.code == "eval.holdout_invalid"

    # Bad earliest_item_date and donor_exposure raise HoldoutError("eval.holdout_invalid")
    with pytest.raises(HoldoutError) as ei_date:
        HoldoutGuard(ref, [it_neg.digest], threshold=0.5, earliest_item_date="not-a-date")
    assert ei_date.value.code == "eval.holdout_invalid"
    with pytest.raises(HoldoutError) as ei_date2:
        HoldoutGuard(ref, [it_neg.digest], threshold=0.5, earliest_item_date="2025-02-30")
    assert ei_date2.value.code == "eval.holdout_invalid"
    with pytest.raises(HoldoutError) as ei_donor:
        HoldoutGuard(
            ref,
            [it_neg.digest],
            threshold=0.5,
            donor_exposure=_DonorExposure(exposed="bogus"),
        )
    assert ei_donor.value.code == "eval.holdout_invalid"
    with pytest.raises(HoldoutError) as ei_cutoff:
        HoldoutGuard(
            ref,
            [it_neg.digest],
            threshold=0.5,
            donor_exposure=_DonorExposure(exposed="claimed-none", training_cutoff="bad-date"),
        )
    assert ei_cutoff.value.code == "eval.holdout_invalid"

    # Non-iterable and bad-element inputs raise HoldoutError (never raw TypeError/AttributeError)
    items = _make_items(8)
    split = split_tiers(items, seed=0)
    with pytest.raises(HoldoutError):
        split_tiers(123)  # type: ignore[arg-type]
    with pytest.raises(HoldoutError):
        split_tiers(items, cluster_by="")
    with pytest.raises(HoldoutError):
        claimable_scope_for_items(123)  # type: ignore[arg-type]
    with pytest.raises(HoldoutError):
        claimable_scope_for_items("abc")  # type: ignore[arg-type]
    with pytest.raises(HoldoutError):
        claimable_scope_for_items(["not-an-item"])  # type: ignore[list-item]
    with pytest.raises(HoldoutError):
        FoldSplit(
            fold_id="f0",
            group_by="cluster_id",
            held_out_group="c0",
            train=("bad",),  # type: ignore[arg-type]
            test=(items[0],),
            claimable_scope=("generator:g0",),
        )
    with pytest.raises(HoldoutError):
        FoldSplit(
            fold_id="f0",
            group_by="cluster_id",
            held_out_group="c0",
            train=(items[0],),
            test=[items[1]],  # type: ignore[arg-type]
            claimable_scope=("generator:g0",),
        )
    with pytest.raises(HoldoutError):
        FoldSplit(
            fold_id="f0",
            group_by="cluster_id",
            held_out_group="c0",
            train=(items[0],),
            test=(items[1],),
            claimable_scope=(),
        )
    with pytest.raises(HoldoutError):
        clustered_leave_one_out(123)  # type: ignore[arg-type]
    with pytest.raises(HoldoutError):
        clustered_leave_one_out("abc")  # type: ignore[arg-type]
    with pytest.raises(HoldoutError):
        check_single_split_panel(123, split)  # type: ignore[arg-type]
    with pytest.raises(HoldoutError):
        gate_feedback(0.5, 0.5, bucket_edges=123)  # type: ignore[arg-type]
    with pytest.raises(HoldoutError):
        gate_feedback(0.5, 0.5, bucket_edges="12")  # type: ignore[arg-type]
    with pytest.raises(HoldoutError):
        HoldoutGuard(ref, 123, threshold=0.5)  # type: ignore[arg-type]
    with pytest.raises(HoldoutError):
        HoldoutGuard(ref, "abc", threshold=0.5)


# --- Regression tests for Fix Round 2 ----------------------------------------------------


def test_holdout_guard_rejects_forged_decision_string_spoofing(tmp_path: Path) -> None:
    items = _make_items(20)
    ids = [it.digest for it in items]
    holdout_ids = ids[:10]
    other_ids = ids[10:]

    # 1) Spoofing via selection / tuning / calibration panels with exact forged decision+unseal
    for role, kind in [
        ("selection", "selection"),
        ("selection", "tuning"),
        ("calibration", "calibration"),
    ]:
        ledger = ExposureLedger()
        forged_ref = DatasetRef.of(f"forged_{role}_{kind}", role, holdout_ids)  # type: ignore[arg-type]
        holdout_ref = DatasetRef.of("real_holdout", "holdout", holdout_ids)
        ledger.register(forged_ref, holdout_ids)
        ledger.query(
            forged_ref,
            decision=f"holdout-guard:{holdout_ref.items_digest}:0:spoof",
            n_items=forged_ref.n,
            kind=kind,  # type: ignore[arg-type]
            unseal="holdout-guard-eval:spoof",
        )
        guard = HoldoutGuard(holdout_ref, holdout_ids, threshold=0.5, ledger=ledger, max_queries=5)
        with pytest.raises(HoldoutError) as ei:
            guard.evaluate(0.9, config_digest="real-cfg")
        assert ei.value.code == "eval.holdout_exposed"

    # 2) Spoofing via evaluation panel EVEN AFTER ExposureLedger.label(eval_ref)
    ledger_eval = ExposureLedger()
    eval_ref = DatasetRef.of("eval_panel", "evaluation", holdout_ids)
    holdout_ref = DatasetRef.of("real_holdout", "holdout", holdout_ids)
    ledger_eval.register(eval_ref, holdout_ids)
    ledger_eval.label(eval_ref)
    ledger_eval.query(
        eval_ref,
        decision=f"holdout-guard:{holdout_ref.items_digest}:0:spoof",
        n_items=eval_ref.n,
        kind="selection",
        unseal="holdout-guard-eval:spoof",
    )
    guard_eval = HoldoutGuard(
        holdout_ref, holdout_ids, threshold=0.5, ledger=ledger_eval, max_queries=5
    )
    with pytest.raises(HoldoutError) as ei_eval:
        guard_eval.evaluate(0.9, config_digest="real-cfg")
    assert ei_eval.value.code == "eval.holdout_exposed"

    # 3) Forged query directly on holdout_ref without preceding RoleLabel at q_idx
    ledger_unlabelled = ExposureLedger()
    ledger_unlabelled.register(holdout_ref, holdout_ids)
    ledger_unlabelled.query(
        holdout_ref,
        decision=f"holdout-guard:{holdout_ref.items_digest}:0:spoof",
        n_items=holdout_ref.n,
        kind="selection",
        unseal="holdout-guard-eval:spoof",
    )
    guard_unlab = HoldoutGuard(
        holdout_ref, holdout_ids, threshold=0.5, ledger=ledger_unlabelled, max_queries=5
    )
    with pytest.raises(HoldoutError) as ei_unlab:
        guard_unlab.evaluate(0.9, config_digest="real-cfg")
    assert ei_unlab.value.code == "eval.holdout_exposed"

    # 4) Forged second query after legitimate query #0 (wrong kind, candidates, cfg, empty cfg, seq)
    for bad_kwargs in [
        {
            "decision": f"holdout-guard:{holdout_ref.items_digest}:1:cfg2",
            "kind": "tuning",
            "unseal": "holdout-guard-eval:cfg2",
            "candidates": None,
        },
        {
            "decision": f"holdout-guard:{holdout_ref.items_digest}:1:cfg2",
            "kind": "selection",
            "unseal": "holdout-guard-eval:cfg2",
            "candidates": 4,
        },
        {
            "decision": f"holdout-guard:{holdout_ref.items_digest}:1:cfg2",
            "kind": "selection",
            "unseal": "holdout-guard-eval:different-cfg",
            "candidates": None,
        },
        {
            "decision": f"holdout-guard:{holdout_ref.items_digest}:1:",
            "kind": "selection",
            "unseal": "holdout-guard-eval:",
            "candidates": None,
        },
        {
            "decision": f"holdout-guard:{holdout_ref.items_digest}:99:cfg2",
            "kind": "selection",
            "unseal": "holdout-guard-eval:cfg2",
            "candidates": None,
        },
    ]:
        led_post = ExposureLedger()
        g_post = HoldoutGuard(
            holdout_ref, holdout_ids, threshold=0.5, ledger=led_post, max_queries=5
        )
        d0 = g_post.evaluate(0.8, config_digest="cfg0")
        assert d0.passed is True
        led_post.query(
            holdout_ref,
            decision=str(bad_kwargs["decision"]),
            n_items=holdout_ref.n,
            kind=bad_kwargs["kind"],  # type: ignore[arg-type]
            unseal=str(bad_kwargs["unseal"]),
            candidates=bad_kwargs["candidates"],  # type: ignore[arg-type]
        )
        with pytest.raises(HoldoutError) as ei_post:
            g_post.evaluate(0.9, config_digest="cfg-after")
        assert ei_post.value.code == "eval.holdout_exposed"

    # 5) Store rebase updates RoleLabel.queries_total accurately so own query stays valid
    store_dir = tmp_path / "rebase_store"
    store_dir.mkdir()
    store = Store.init(store_dir)
    prac_ref = DatasetRef.of("practice_panel", "selection", other_ids)
    init_led = ExposureLedger()
    init_led.register(prac_ref, other_ids)
    init_led.register(holdout_ref, holdout_ids)
    anchor = init_led.save(store, author="tester", message="init")

    writer_a = ExposureLedger.load(store, digest=anchor)
    writer_b = ExposureLedger.load(store, digest=anchor)

    # Writer A commits an unrelated practice query first
    writer_a.query(prac_ref, decision="hp-search", n_items=prac_ref.n, kind="tuning")
    writer_a.save(store, author="tester", message="practice query")

    # Writer B evaluates holdout and saves, rebasing its RoleLabel + holdout query after practice
    g_b = HoldoutGuard(
        holdout_ref,
        holdout_ids,
        threshold=0.5,
        ledger=writer_b,
        ledger_target=store,
        max_queries=2,
    )
    dec_b1 = g_b.evaluate(0.8, config_digest="rebased-1")
    assert dec_b1.passed is True

    reloaded = ExposureLedger.load(store, digest=anchor)
    g_reloaded = HoldoutGuard(
        holdout_ref,
        holdout_ids,
        threshold=0.5,
        ledger=reloaded,
        ledger_target=store,
        max_queries=2,
    )
    assert g_reloaded.queries_used == 1
    assert g_reloaded.remaining_queries == 1
    dec_b2 = g_reloaded.evaluate(0.7, config_digest="rebased-2")
    assert dec_b2.exposure_label == "reused-tainted"
    assert g_reloaded.queries_used == 2


def test_holdout_guard_validates_ledger_target_up_front(tmp_path: Path) -> None:
    items = _make_items(5)
    ids = [it.digest for it in items]
    ref = DatasetRef.of("target_val_holdout", "holdout", ids)

    class _BytesPath:
        def __fspath__(self) -> bytes:
            return b"/tmp/bytes-path"

    class _IntPath:
        def __fspath__(self) -> int:
            return 123

    class _NonePath:
        def __fspath__(self) -> None:
            return None

    for bad_target in (123, b"/tmp/raw.jsonl", "", object(), _BytesPath(), _IntPath(), _NonePath()):
        ledger = ExposureLedger()
        with pytest.raises(HoldoutError) as ei:
            HoldoutGuard(
                ref,
                ids,
                threshold=0.5,
                ledger=ledger,
                ledger_target=bad_target,  # type: ignore[arg-type]
            )
        assert ei.value.code == "eval.holdout_invalid"
        # Failed __init__ must not mutate the passed-in ledger
        assert ledger.to_json()["events"] == []

    # Valid targets: None, str, Path, and Store
    HoldoutGuard(ref, ids, threshold=0.5, ledger_target=None)
    HoldoutGuard(ref, ids, threshold=0.5, ledger_target=str(tmp_path / "str.jsonl"))
    HoldoutGuard(ref, ids, threshold=0.5, ledger_target=tmp_path / "path.jsonl")
    store_dir = tmp_path / "valid_store"
    store_dir.mkdir()
    store = Store.init(store_dir)
    HoldoutGuard(ref, ids, threshold=0.5, ledger_target=store)

    # Off-POSIX safety: ledger_target validation works without importing arah.store or fcntl
    code = (
        "import sys\n"
        "sys.modules['fcntl'] = None\n"
        "from arah.errors import HoldoutError\n"
        "from arah.eval.tiers import HoldoutGuard, TierItem\n"
        "from arah.meter import DatasetRef\n"
        "it = TierItem.from_bytes('a', b'a')\n"
        "ref = DatasetRef.of('h', 'holdout', [it.digest])\n"
        "HoldoutGuard(ref, [it.digest], threshold=0.5, ledger_target='ok.jsonl')\n"
        "try:\n"
        "    HoldoutGuard(ref, [it.digest], threshold=0.5, ledger_target=123)\n"
        "except HoldoutError as e:\n"
        "    assert e.code == 'eval.holdout_invalid'\n"
        "else:\n"
        "    raise AssertionError('expected HoldoutError')\n"
        "assert 'arah.store' not in sys.modules\n"
        "assert 'arah.store.repo' not in sys.modules\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


# --- Regression tests for Fix Round 3 ----------------------------------------------------


def test_holdout_guard_rejects_post_query0_forged_non_holdout_panels_and_allows_renames() -> None:
    items = _make_items(20)
    ids = [it.digest for it in items]
    holdout_ids = ids[:10]
    holdout_ref = DatasetRef.of("orig_holdout", "holdout", holdout_ids)

    # Post-query-0 forged queries on selection, calibration, and evaluation panels MUST ALWAYS
    # be classified as external exposure even when matching the exact holdout-guard schema!
    for role in ("selection", "calibration", "evaluation"):
        ledger = ExposureLedger()
        guard = HoldoutGuard(holdout_ref, holdout_ids, threshold=0.5, ledger=ledger, max_queries=5)
        d0 = guard.evaluate(0.8, config_digest="cfg0")
        assert d0.passed is True
        assert guard.queries_used == 1

        forged_ref = DatasetRef.of(f"forged_post_{role}", role, holdout_ids)  # type: ignore[arg-type]
        ledger.register(forged_ref, holdout_ids)
        ledger.query(
            forged_ref,
            decision=f"holdout-guard:{holdout_ref.items_digest}:1:spoof",
            n_items=forged_ref.n,
            kind="selection",
            unseal="holdout-guard-eval:spoof",
        )

        with pytest.raises(HoldoutError) as ei:
            guard.evaluate(0.9, config_digest="cfg-after-spoof")
        assert ei.value.code == "eval.holdout_exposed"

        # Audit mode still succeeds and marks reused-tainted
        audit_dec = guard.evaluate(0.9, config_digest="cfg-audit", audit=True)
        assert audit_dec.exposure_label == "reused-tainted"

    # Renamed holdout panels (role == "holdout") continue to work cleanly post-query-0
    ledger_ok = ExposureLedger()
    g1 = HoldoutGuard(holdout_ref, holdout_ids, threshold=0.5, ledger=ledger_ok, max_queries=3)
    d1 = g1.evaluate(0.8, config_digest="legit-0")
    assert d1.passed is True
    assert g1.queries_used == 1

    renamed_ref = DatasetRef.of("renamed_holdout_panel", "holdout", holdout_ids)
    g2 = HoldoutGuard(renamed_ref, holdout_ids, threshold=0.5, ledger=ledger_ok, max_queries=3)
    assert g2.queries_used == 1
    assert g2.remaining_queries == 2
    d2 = g2.evaluate(0.6, config_digest="legit-1")
    assert d2.passed is True
    assert d2.exposure_label == "reused-tainted"
    assert g2.queries_used == 2
    assert g2.remaining_queries == 1

    renamed_ref_2 = DatasetRef.of("renamed_holdout_panel_2", "holdout", holdout_ids)
    g3 = HoldoutGuard(renamed_ref_2, holdout_ids, threshold=0.5, ledger=ledger_ok, max_queries=3)
    d3 = g3.evaluate(0.4, config_digest="legit-2")
    assert d3.passed is False
    assert d3.exposure_label == "reused-tainted"
    assert g3.queries_used == 3
    assert g3.remaining_queries == 0

    with pytest.raises(HoldoutError) as ei_budget:
        g3.evaluate(0.9, config_digest="legit-3")
    assert ei_budget.value.code == "eval.holdout_exposed"


# --- v11-3: Directory check, Two-Phase HoldoutGuard & LadderGate -------------------------


def test_holdout_guard_rejects_existing_directory_ledger_target_upfront(tmp_path: Path) -> None:
    items = _make_items(8)
    ids = [it.digest for it in items]
    ref = DatasetRef.of("dir_holdout", "holdout", ids)
    existing_dir = tmp_path / "already_a_dir"
    existing_dir.mkdir()

    ledger = ExposureLedger()
    with pytest.raises(HoldoutError) as ei:
        HoldoutGuard(ref, ids, threshold=0.5, ledger=ledger, ledger_target=existing_dir)
    assert ei.value.code == "eval.holdout_invalid_ledger"
    # Upfront rejection must not mutate passed-in ledger
    assert ledger.to_json()["events"] == []

    with pytest.raises(HoldoutError) as ei2:
        HoldoutGuard.from_file(existing_dir, ref, ids, threshold=0.5)
    assert ei2.value.code == "eval.holdout_invalid_ledger"


def test_holdout_guard_two_phase_cross_process_reserve_abort_commit(tmp_path: Path) -> None:
    items = _make_items(60)
    ids = [it.digest for it in items]
    ref = DatasetRef.of("two_phase_holdout", "holdout", ids)
    ledger_path = tmp_path / "two_phase.jsonl"

    # Anchor before any decisions so committed label can reach "held-out"
    init = ExposureLedger()
    init.register(ref, ids)
    anchor = init.save(ledger_path)

    donor = _DonorExposure(
        exposed="claimed-none",
        training_cutoff="2025-12-31",
        evidence="post-cutoff benchmark",
    )

    g_a = HoldoutGuard.from_file(
        ledger_path,
        ref,
        ids,
        threshold=0.80,
        digest=anchor,
        max_queries=1,
        donor_exposure=donor,
        earliest_item_date="2026-03-01",
    )
    g_b = HoldoutGuard.from_file(
        ledger_path,
        ref,
        ids,
        threshold=0.80,
        digest=anchor,
        max_queries=1,
        donor_exposure=donor,
        earliest_item_date="2026-03-01",
    )

    # 1. Worker A reserves the sole query slot
    res_a = g_a.reserve("cfg-worker-a")
    assert g_a.pending_reservations == 1
    assert g_a.remaining_queries == 0
    assert g_b.pending_reservations == 1
    assert g_b.remaining_queries == 0

    # 2. Worker B (and direct evaluate) cannot reserve/spend while Worker A holds the slot
    with pytest.raises(HoldoutError) as ei_b:
        g_b.reserve("cfg-worker-b")
    assert ei_b.value.code == "eval.holdout_exposed"
    with pytest.raises(HoldoutError) as ei_eval:
        g_b.evaluate(0.9, config_digest="cfg-sneak")
    assert ei_eval.value.code == "eval.holdout_exposed"

    # 3. Worker A crashes pre-scoring -> abort_uninspected releases slot WITHOUT burning budget!
    g_a.abort_uninspected(res_a, reason="worker_oom_pre_scoring")
    assert g_a.pending_reservations == 0
    assert g_a.queries_used == 0
    assert g_a.remaining_queries == 1
    assert g_b.remaining_queries == 1
    assert g_a.reservations[res_a]["status"] == "aborted"
    assert g_a.reservations[res_a]["reason"] == "worker_oom_pre_scoring"

    # Aborting again or committing an aborted reservation is refused
    with pytest.raises(HoldoutError) as ei_reabort:
        g_a.abort_uninspected(res_a, reason="duplicate")
    assert ei_reabort.value.code == "eval.holdout_reservation_state"
    with pytest.raises(HoldoutError) as ei_commit_aborted:
        g_a.commit_reservation(res_a, 0.9)
    assert ei_commit_aborted.value.code == "eval.holdout_reservation_state"

    # 4. Worker B now reserves cleanly; invalid score does NOT corrupt reservation
    res_b = g_b.reserve("cfg-worker-b")
    with pytest.raises(HoldoutError):
        g_b.commit_reservation(res_b, float("nan"))
    assert g_b.pending_reservations == 1

    # 5. Worker B commits atomically via file-locked ledger persistence with artifact_digest
    art_dig = "a" * 64
    dec = g_b.commit_reservation(res_b, 0.87, artifact_digest=art_dig)
    assert dec.passed is True
    assert dec.verdict == "pass"
    assert dec.exposure_label == "held-out"
    assert dec.config_digest == "cfg-worker-b"
    assert dec.artifact_digest == art_dig
    assert g_b.pending_reservations == 0
    assert g_b.queries_used == 1
    assert g_b.remaining_queries == 0
    assert canonical_loads(canonical_dumps(dec.to_json())) == dec.to_json()

    # 6. Subprocess opening same file sees spent budget and refuses new reserve!
    sub_code = (
        "from arah.errors import HoldoutError\n"
        "from arah.eval.tiers import HoldoutGuard\n"
        "from arah.meter import DatasetRef\n"
        f"ids = {ids!r}\n"
        "ref = DatasetRef.of('two_phase_holdout', 'holdout', ids)\n"
        f"g = HoldoutGuard.from_file({str(ledger_path)!r}, ref, ids, "
        f"threshold=0.8, digest={anchor!r})\n"
        "assert g.queries_used == 1\n"
        "assert g.remaining_queries == 0\n"
        "try:\n"
        "    g.reserve('cfg-proc2')\n"
        "except HoldoutError as e:\n"
        "    assert e.code == 'eval.holdout_exposed'\n"
        "else:\n"
        "    raise AssertionError('expected HoldoutError')\n"
    )
    proc = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # 7. from_file creates missing file cleanly when create_if_missing=True, refuses when False
    missing_path = tmp_path / "fresh_auto.jsonl"
    with pytest.raises(HoldoutError) as ei_miss:
        HoldoutGuard.from_file(missing_path, ref, ids, threshold=0.5, create_if_missing=False)
    assert ei_miss.value.code == "eval.holdout_invalid_ledger"

    g_new = HoldoutGuard.from_file(missing_path, ref, ids, threshold=0.5, create_if_missing=True)
    assert missing_path.exists()
    r_new = g_new.reserve("cfg-new")
    d_new = g_new.commit_reservation(r_new, 0.75)
    assert d_new.passed is True


def test_ladder_gate_budget_adaptive_ceiling_and_shakeup_floor() -> None:
    gate = LadderGate(
        baseline_score=0.50,
        score_range=0.30,
        step_size=0.10,
        n_public=200,
        n_private=600,
        sigma=0.25,
        epsilon=0.05,
    )
    assert gate.max_updates == 3
    assert gate.updates_used == 0
    assert gate.remaining_updates == 3
    assert gate.log_max_candidates == pytest.approx(200 * 0.05**2 / (2.0 * 0.25**2))
    assert gate.max_candidates == pytest.approx(math.exp(gate.log_max_candidates))
    assert gate.shakeup_variance_floor == pytest.approx(0.25**2 * (1.0 / 200.0 + 1.0 / 600.0))
    assert gate.shakeup_harmonic_floor == pytest.approx(4.0 * 0.25**2 / 800.0)
    assert gate.shakeup_variance_floor >= gate.shakeup_harmonic_floor

    # Sub-threshold gain (< eta=0.10) does NOT update reported best or burn update budget
    r1 = gate.submit(0.58, config_digest="sub-1")
    assert isinstance(r1, LadderStepResult)
    assert r1.improved is False
    assert r1.public_reported_best == pytest.approx(0.50)
    assert r1.updates_used == 0

    # Three genuine step improvements consume full budget k = floor(0.30 / 0.10) = 3
    r2 = gate.submit(0.60, config_digest="sub-2")
    assert r2.improved is True
    assert r2.public_reported_best == pytest.approx(0.60)
    assert r2.updates_used == 1

    r3 = gate.submit(0.72, config_digest="sub-3")
    assert r3.improved is True
    assert r3.updates_used == 2

    r4 = gate.submit(0.85, config_digest="sub-4")
    assert r4.improved is True
    assert r4.updates_used == 3
    assert r4.budget_exhausted is True
    assert r4.remaining_updates == 0

    # Fourth improvement exceeds floor(B / eta) -> HoldoutError("eval.ladder_budget_exhausted")
    with pytest.raises(HoldoutError) as ei:
        gate.submit(0.99, config_digest="sub-5")
    assert ei.value.code == "eval.ladder_budget_exhausted"

    diag = gate.diagnostics()
    assert isinstance(diag, LadderDiagnostics)
    assert diag.updates_used == 3
    assert diag.max_updates == 3
    assert diag.n_submissions == 4
    assert diag.adaptive_budget_exceeded is False
    assert canonical_loads(canonical_dumps(diag.to_json())) == diag.to_json()
    assert canonical_loads(canonical_dumps(r4.to_json())) == r4.to_json()

    # Lower-is-better & adaptive_budget_exceeded detection
    low_gate = LadderGate(
        baseline_score=1.0,
        score_range=0.5,
        step_size=0.25,
        n_public=50,
        sigma=0.5,
        epsilon=0.05,
        higher_is_better=False,
        enforce_budget=False,
    )
    # log_max_candidates = 50 * 0.0025 / 0.5 = 0.25 -> max_candidates ~ 1.284
    s1 = low_gate.submit(0.70, config_digest="loss-1")
    assert s1.improved is True
    s2 = low_gate.submit(0.40, config_digest="loss-2")
    assert s2.improved is True
    # 3rd improvement suppressed (enforce_budget=False) and M_max exceeded
    s3 = low_gate.submit(0.10, config_digest="loss-3")
    assert s3.improved is False
    assert low_gate.diagnostics().adaptive_budget_exceeded is True
    json.dumps(low_gate.diagnostics().to_json(), allow_nan=False)


def test_holdout_guard_file_and_store_evaluate_cross_process_sync_and_sealing(
    tmp_path: Path,
) -> None:
    from arah.eval.tiers import _is_sealed_holdout_decision, _is_sealed_holdout_receipt

    items = _make_items(20)
    ids = [it.digest for it in items]
    ref = DatasetRef.of("sync_holdout", "holdout", ids)
    ledger_path = tmp_path / "sync_eval.jsonl"

    init = ExposureLedger()
    init.register(ref, ids)
    anchor = init.save(ledger_path)

    # H6a: Two from_file HoldoutGuards on the same path always agree on queries_used /
    # remaining_queries and second evaluate() raises HoldoutError(eval.holdout_exposed),
    # NEVER RoleError(role.conflict), without mutating g2.history!
    g1 = HoldoutGuard.from_file(ledger_path, ref, ids, threshold=0.5, digest=anchor, max_queries=1)
    g2 = HoldoutGuard.from_file(ledger_path, ref, ids, threshold=0.5, digest=anchor, max_queries=1)

    d1 = g1.evaluate(0.85, config_digest="cfg-1", artifact_digest="a" * 64)
    assert d1.passed is True
    assert g1.queries_used == 1
    assert g1.remaining_queries == 0
    assert g2.queries_used == 1
    assert g2.remaining_queries == 0

    with pytest.raises(HoldoutError) as ei_g2:
        g2.evaluate(0.95, config_digest="cfg-2")
    assert ei_g2.value.code == "eval.holdout_exposed"
    assert len(g2.history) == 0

    # H6b: Subprocess calling evaluate() on a second file is immediately observed by parent
    ledger_path2 = tmp_path / "sub_eval.jsonl"
    init2 = ExposureLedger()
    init2.register(ref, ids)
    anchor2 = init2.save(ledger_path2)
    g_parent = HoldoutGuard.from_file(
        ledger_path2, ref, ids, threshold=0.5, digest=anchor2, max_queries=1
    )
    sub_code = (
        "from arah.eval.tiers import HoldoutGuard\n"
        "from arah.meter import DatasetRef\n"
        f"ids = {ids!r}\n"
        "ref = DatasetRef.of('sync_holdout', 'holdout', ids)\n"
        f"g = HoldoutGuard.from_file({str(ledger_path2)!r}, ref, ids, "
        f"threshold=0.5, digest={anchor2!r}, max_queries=1)\n"
        "dec = g.evaluate(0.9, config_digest='child-cfg')\n"
        "assert dec.passed is True\n"
    )
    proc = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert g_parent.queries_used == 1
    assert g_parent.remaining_queries == 0
    with pytest.raises(HoldoutError) as ei_par:
        g_parent.evaluate(0.9, config_digest="parent-cfg")
    assert ei_par.value.code == "eval.holdout_exposed"
    assert len(g_parent.history) == 0

    # H6c: Two Store-backed guards sharing a Store serialize atomically via ExposureLedger.locked
    store_dir = tmp_path / "sync_store"
    store_dir.mkdir()
    store = Store.init(store_dir)
    s_init = ExposureLedger()
    s_init.register(ref, ids)
    s_anchor = s_init.save(store, author="tester", message="init")
    sg1 = HoldoutGuard(
        ref,
        ids,
        threshold=0.5,
        ledger=ExposureLedger.load(store, digest=s_anchor),
        ledger_target=store,
        max_queries=1,
    )
    sg2 = HoldoutGuard(
        ref,
        ids,
        threshold=0.5,
        ledger=ExposureLedger.load(store, digest=s_anchor),
        ledger_target=store,
        max_queries=1,
    )
    sg1.evaluate(0.8, config_digest="store-c1")
    assert sg2.queries_used == 1
    assert sg2.remaining_queries == 0
    with pytest.raises(HoldoutError) as ei_s2:
        sg2.evaluate(0.9, config_digest="store-c2")
    assert ei_s2.value.code == "eval.holdout_exposed"
    assert len(sg2.history) == 0

    # H3: HoldoutDecision & HoldoutReceipt verifier sealing stripped on forgery/copy/pickle/replace
    rcpt = g1.history[0]
    assert _is_sealed_holdout_decision(d1) is True
    assert _is_sealed_holdout_receipt(rcpt) is True
    assert _is_sealed_holdout_decision(dataclasses.replace(d1, exposure_label="held-out")) is False
    assert _is_sealed_holdout_decision(copy.copy(d1)) is False
    assert _is_sealed_holdout_decision(copy.deepcopy(d1)) is False
    assert _is_sealed_holdout_decision(pickle.loads(pickle.dumps(d1))) is False
    assert _is_sealed_holdout_receipt(dataclasses.replace(rcpt, audit_mode=False)) is False
    assert _is_sealed_holdout_receipt(copy.copy(rcpt)) is False
    assert _is_sealed_holdout_receipt(copy.deepcopy(rcpt)) is False
    assert _is_sealed_holdout_receipt(pickle.loads(pickle.dumps(rcpt))) is False

    # Inconsistent verdict/passed rejected by HoldoutDecision.__post_init__
    with pytest.raises(HoldoutError) as ei_incons:
        HoldoutDecision(
            passed=True,
            verdict="fail",
            threshold=0.5,
            n_items=20,
            power=d1.power,
            exposure_label="held-out",
            holdout_digest=d1.holdout_digest,
            config_digest="cfg-bad",
            receipt_digest="b" * 64,
        )
    assert ei_incons.value.code == "eval.holdout_invalid"


def test_ladder_gate_adversarial_numerical_and_step_hardening() -> None:
    # M3a: Huge n_public / n_private overflows float64 -> HoldoutError (never raw OverflowError)
    with pytest.raises(HoldoutError) as ei_npub:
        LadderGate(n_public=10**400, sigma=0.1)
    assert ei_npub.value.code == "eval.holdout_invalid"
    with pytest.raises(HoldoutError) as ei_npriv:
        LadderGate(n_public=100, n_private=10**400, sigma=0.1)
    assert ei_npriv.value.code == "eval.holdout_invalid"

    # M3b: Tiny sigma=1e-200, epsilon=1e-200 -> ratio_es = 1.0 (no 0/0 ZeroDivisionError/NaN!)
    g_tiny = LadderGate(n_public=100, sigma=1e-200, epsilon=1e-200)
    assert g_tiny.log_max_candidates == pytest.approx(50.0)
    assert math.isfinite(g_tiny.max_candidates)
    json.dumps(g_tiny.diagnostics().to_json(), allow_nan=False)

    # M3c: Shakeup variance overflow raises HoldoutError (never leaks inf into to_json)
    with pytest.raises(HoldoutError) as ei_sh:
        LadderGate(n_public=10, n_private=10, sigma=1e200, epsilon=1.0)
    assert ei_sh.value.code == "eval.holdout_invalid"

    # High-but-finite shakeup (sigma=1e154, n=100) stays finite without premature sigma^2 overflow
    g_big_ok = LadderGate(n_public=100, n_private=100, sigma=1e154, epsilon=1.0)
    assert math.isfinite(g_big_ok.shakeup_variance_floor)
    assert g_big_ok.shakeup_harmonic_floor is not None
    assert math.isfinite(g_big_ok.shakeup_harmonic_floor)
    json.dumps(g_big_ok.diagnostics().to_json(), allow_nan=False)

    # M3d: Tiny step_size=1e-16 NEVER accepts a regressing or equal score!
    g_step = LadderGate(
        baseline_score=0.5,
        score_range=1e-14,
        step_size=1e-16,
        n_public=100,
        sigma=0.1,
    )
    reg = g_step.submit(0.5 - 1e-17, config_digest="regress")
    assert reg.improved is False
    eq = g_step.submit(0.5, config_digest="equal")
    assert eq.improved is False
    json.dumps(reg.to_json(), allow_nan=False)

    # M3e: Exact rational max_updates avoids +1e-12 over-rounding
    g_below = LadderGate(
        score_range=0.9999999999999,
        step_size=1.0,
        n_public=100,
        sigma=0.1,
    )
    assert g_below.max_updates == 0
    g_exact = LadderGate(score_range=1.0, step_size=0.05, n_public=100, sigma=0.1)
    assert g_exact.max_updates == 20


def test_holdout_guard_round2_panel_name_and_atomic_new_path_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    items = _make_items(10)
    ids = [it.digest for it in items]
    ref = DatasetRef.of("atomic_holdout", "holdout", ids)
    new_path = tmp_path / "new_atomic_ledger.jsonl"
    assert not new_path.exists()

    led = ExposureLedger()
    guard = HoldoutGuard(
        ref,
        ids,
        threshold=0.5,
        ledger=led,
        ledger_target=new_path,
        max_queries=1,
    )
    events_before = led.to_json()["events"]

    # LOW 3: Simulate save(p) failing on non-from_file new-path evaluate() -> zero state mutation!
    def _boom_save(self: ExposureLedger, *args: object, **kwargs: object) -> str:
        raise RoleError("simulated disk full during save", code="role.io")

    monkeypatch.setattr(ExposureLedger, "save", _boom_save)
    with pytest.raises(HoldoutError) as exc_save:
        guard.evaluate(0.9, config_digest="cfg-boom")
    assert exc_save.value.code == "eval.holdout_invalid_ledger"

    assert not new_path.exists()
    assert guard.queries_used == 0
    assert guard.remaining_queries == 1
    assert guard.history == ()
    assert guard._ledger.queries == ()
    assert guard._ledger.labels(ref) == ()
    assert led.to_json()["events"] == events_before

    # After save recovers, retry succeeds cleanly and carries _panel_name (LOW 1)
    monkeypatch.undo()
    dec = guard.evaluate(0.9, config_digest="cfg-ok")
    assert dec.passed is True
    assert dec._panel_name == "atomic_holdout"
    assert new_path.exists()
    assert guard.queries_used == 1
    assert guard.remaining_queries == 0
    assert len(guard.history) == 1
    assert pickle.loads(pickle.dumps(dec))._panel_name is None
