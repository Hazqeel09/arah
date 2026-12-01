"""Tests for four isolated tiers, LOFO/LOGO folds, coarse gate feedback, and HoldoutGuard."""

from __future__ import annotations

import subprocess
import sys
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

    # Lower-is-better metric (e.g. error rate)
    assert gate_feedback(0.03, 0.05, higher_is_better=False).decision == "pass"
    assert gate_feedback(0.08, 0.05, higher_is_better=False).decision == "fail"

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
