"""Four isolated data tiers, LOFO/LOGO splits, coarse gate feedback, and decision-only HoldoutGuard.

Builds directly on :mod:`arah.meter` (:class:`~arah.meter.DatasetRef`,
:class:`~arah.meter.ExposureLedger`, :func:`~arah.meter.item_digest`,
:func:`~arah.meter.items_digest`, :func:`~arah.meter.check_roles`) with zero duplication and
no eager ``arah.store`` or ``fcntl`` imports (off-POSIX safe).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import secrets
import sys
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, get_args

from arah._canonical import canonical_digest
from arah.errors import HoldoutError, RoleError
from arah.meter import (
    DatasetRef,
    DonorExposureLike,
    ExposureLabel,
    ExposureLedger,
    Role,
    check_roles,
    item_digest,
    items_digest,
)

if TYPE_CHECKING:
    from arah.store.repo import Store

__all__ = [
    "TIERS",
    "TIER_TO_ROLE",
    "CertificationPower",
    "FoldSplit",
    "GateDecision",
    "GateFeedback",
    "HoldoutDecision",
    "HoldoutExposureLabel",
    "HoldoutGuard",
    "HoldoutReceipt",
    "TierItem",
    "TierName",
    "TierSplit",
    "certification_power",
    "check_single_split_panel",
    "claimable_scope_for_items",
    "clustered_leave_one_out",
    "gate_feedback",
    "lofo_splits",
    "logo_splits",
    "split_tiers",
]

TierName = Literal["practice", "gate", "calibration", "holdout"]
TIERS: tuple[TierName, ...] = get_args(TierName)

TIER_TO_ROLE: Mapping[TierName, Role] = MappingProxyType(
    {
        "practice": "selection",
        "gate": "evaluation",
        "calibration": "calibration",
        "holdout": "holdout",
    }
)

GateDecision = Literal["pass", "fail", "inconclusive"]
HoldoutExposureLabel = Literal[
    "held-out",
    "fresh-to-author",
    "session-unverified",
    "reused-tainted",
]

_HEX64 = re.compile(r"[0-9a-f]{64}")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DONOR_EXPOSED = ("unknown", "claimed-none", "claimed-overlap")
_SPLIT_VERSION = "arah-tier-split-v1"
_FOLD_VERSION = "arah-fold-split-v1"
_GROUPS_VERSION = "arah-tier-groups-v1"
_SCORE_SEAL_VERSION = "arah-holdout-score-seal-v1"
_RECEIPT_VERSION = "arah-holdout-receipt-v1"


# --- validation helpers ------------------------------------------------------------------


def _check_nonempty_str(value: object, what: str, *, code: str = "eval.holdout_invalid") -> str:
    if not isinstance(value, str) or not value:
        raise HoldoutError(f"{what} must be a non-empty str, got {value!r}", code=code)
    return value


def _check_hex64(value: object, what: str, *, code: str = "eval.holdout_invalid") -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise HoldoutError(
            f"{what} must be a 64-character lowercase sha256 hex digest, got {value!r}",
            code=code,
        )
    return value


def _check_finite_float(value: object, what: str, *, code: str = "eval.holdout_invalid") -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise HoldoutError(f"{what} must be a finite real number, got {value!r}", code=code)
    try:
        out = float(value)
    except OverflowError as exc:
        raise HoldoutError(f"{what} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise HoldoutError(f"{what} must be finite, got {value!r}", code=code)
    return 0.0 if out == 0.0 else out


def _check_iso_date(value: object, what: str, *, code: str = "eval.holdout_invalid") -> str:
    if isinstance(value, str) and _ISO_DATE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return value
    raise HoldoutError(
        f"{what} must be a valid ISO date string YYYY-MM-DD, got {value!r}",
        code=code,
    )


def _check_donor_exposure(
    donor_exposure: DonorExposureLike | None,
    *,
    code: str = "eval.holdout_invalid",
) -> None:
    if donor_exposure is None:
        return
    exposed = getattr(donor_exposure, "exposed", None)
    raw_cutoff = getattr(donor_exposure, "training_cutoff", None)
    evidence = getattr(donor_exposure, "evidence", None)
    if exposed not in _DONOR_EXPOSED:
        raise HoldoutError(
            f"donor_exposure.exposed must be one of {', '.join(_DONOR_EXPOSED)}, got {exposed!r}",
            code=code,
        )
    if raw_cutoff is not None:
        _check_iso_date(raw_cutoff, "donor_exposure.training_cutoff", code=code)
    if evidence is not None and not isinstance(evidence, str):
        raise HoldoutError(
            f"donor_exposure.evidence must be a str or None, got {evidence!r}",
            code=code,
        )


def _check_int(value: object, what: str, *, code: str = "eval.holdout_invalid") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HoldoutError(f"{what} must be an int, got {value!r}", code=code)
    return value


def _is_store(target: object) -> bool:
    """Lazily detect :class:`arah.store.repo.Store` without importing ``arah.store`` or
    ``fcntl``."""
    mod = sys.modules.get("arah.store.repo")
    if mod is None:
        return False
    store_cls = getattr(mod, "Store", None)
    return isinstance(store_cls, type) and isinstance(target, store_cls)


def _check_ledger_target(target: object) -> None:
    if target is None or _is_store(target):
        return
    if not isinstance(target, str | os.PathLike):
        raise HoldoutError(
            f"ledger_target must be a file path, Store, or None, got {type(target).__name__}",
            code="eval.holdout_invalid",
        )
    try:
        raw = os.fspath(target)
    except TypeError as exc:
        raise HoldoutError(
            f"ledger_target path must return a non-empty str from __fspath__, got {target!r}",
            code="eval.holdout_invalid",
        ) from exc
    if not isinstance(raw, str) or not raw:
        raise HoldoutError(
            f"ledger_target path must be a non-empty str path, got {target!r}",
            code="eval.holdout_invalid",
        )


def _check_timestamp(
    value: object, what: str, *, code: str = "eval.holdout_invalid"
) -> float | str:
    if isinstance(value, str):
        if not value:
            raise HoldoutError(f"{what} must be a non-empty str or finite number", code=code)
        return value
    return _check_finite_float(value, what, code=code)


def _compare_after_cutoff(ts: float | str, cutoff: float | str) -> bool:
    if isinstance(ts, str) and isinstance(cutoff, str):
        return ts > cutoff
    if isinstance(ts, int | float) and isinstance(cutoff, int | float):
        return float(ts) > float(cutoff)
    raise HoldoutError(
        f"incompatible timestamp type {type(ts).__name__} for cutoff {type(cutoff).__name__}",
        code="eval.holdout_cutoff",
    )


def _freeze_covariates(raw: object) -> Mapping[str, float | str]:
    if not isinstance(raw, Mapping):
        raise HoldoutError(
            f"covariates must be a mapping, got {type(raw).__name__}",
            code="eval.holdout_invalid",
        )
    cleaned: dict[str, float | str] = {}
    for k, v in raw.items():
        key = _check_nonempty_str(k, "covariate key")
        if isinstance(v, str):
            cleaned[key] = v
        else:
            cleaned[key] = _check_finite_float(v, f"covariate {key!r}")
    return MappingProxyType(cleaned)


# --- Four isolated data tiers ------------------------------------------------------------


@dataclass(frozen=True)
class TierItem:
    """One dataset item tracked across isolated tiers by content digest."""

    item_id: str
    digest: str
    cluster_id: str | None = None
    generator_id: str | None = None
    timestamp: float | str | None = None
    covariates: Mapping[str, float | str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _check_nonempty_str(self.item_id, "TierItem.item_id")
        _check_hex64(self.digest, "TierItem.digest")
        if self.cluster_id is not None:
            _check_nonempty_str(self.cluster_id, "TierItem.cluster_id")
        if self.generator_id is not None:
            _check_nonempty_str(self.generator_id, "TierItem.generator_id")
        if self.timestamp is not None:
            checked_ts = _check_timestamp(self.timestamp, "TierItem.timestamp")
            object.__setattr__(self, "timestamp", checked_ts)
        object.__setattr__(self, "covariates", _freeze_covariates(self.covariates))

    @classmethod
    def from_bytes(
        cls,
        item_id: str,
        content: bytes,
        *,
        cluster_id: str | None = None,
        generator_id: str | None = None,
        timestamp: float | str | None = None,
        covariates: Mapping[str, float | str] | None = None,
    ) -> TierItem:
        """Build a :class:`TierItem` computing ``digest`` via :func:`arah.meter.item_digest`."""
        try:
            digest = item_digest(content)
        except RoleError as exc:
            raise HoldoutError(str(exc), code="eval.holdout_invalid") from exc
        return cls(
            item_id=item_id,
            digest=digest,
            cluster_id=cluster_id,
            generator_id=generator_id,
            timestamp=timestamp,
            covariates=MappingProxyType({}) if covariates is None else covariates,
        )

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready representation."""
        return {
            "item_id": self.item_id,
            "digest": self.digest,
            "cluster_id": self.cluster_id,
            "generator_id": self.generator_id,
            "timestamp": self.timestamp,
            "covariates": dict(self.covariates),
        }


def _groups_digest(items: Sequence[TierItem]) -> str | None:
    if not any(it.cluster_id is not None or it.generator_id is not None for it in items):
        return None
    pairs = sorted((it.digest, it.cluster_id, it.generator_id) for it in items)
    return canonical_digest([_GROUPS_VERSION, pairs])


@dataclass(frozen=True)
class TierSplit:
    """Four isolated tiers (``practice``, ``gate``, ``calibration``, ``holdout``) with
    content-addressed digest and strict zero-overlap verification across digests and clusters."""

    practice: tuple[TierItem, ...]
    gate: tuple[TierItem, ...]
    calibration: tuple[TierItem, ...]
    holdout: tuple[TierItem, ...]
    cluster_key: str | None = None
    seed: int = 0
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        if self.cluster_key is not None:
            _check_nonempty_str(self.cluster_key, "TierSplit.cluster_key")
        _check_int(self.seed, "TierSplit.seed")

        seen_digests: dict[str, TierName] = {}
        seen_clusters: dict[str, TierName] = {}
        tier_digests: dict[str, list[str]] = {}

        for name in TIERS:
            bucket = getattr(self, name)
            if not isinstance(bucket, tuple):
                raise HoldoutError(
                    f"TierSplit.{name} must be a tuple[TierItem, ...], got {type(bucket).__name__}",
                    code="eval.holdout_invalid",
                )
            digests_here: list[str] = []
            clusters_here: set[str] = set()
            for item in bucket:
                if not isinstance(item, TierItem):
                    raise HoldoutError(
                        f"TierSplit.{name} expects TierItem elements, got {type(item).__name__}",
                        code="eval.holdout_invalid",
                    )
                prev_tier = seen_digests.get(item.digest)
                if prev_tier is not None:
                    raise HoldoutError(
                        f"item digest {item.digest[:12]}... appears in both {prev_tier!r} "
                        f"and {name!r}; all four tiers must be disjoint",
                        code="eval.holdout_overlap",
                    )
                seen_digests[item.digest] = name
                digests_here.append(item.digest)
                if item.cluster_id is not None:
                    clusters_here.add(item.cluster_id)

            for cid in clusters_here:
                prev_c_tier = seen_clusters.get(cid)
                if prev_c_tier is not None:
                    raise HoldoutError(
                        f"cluster_id {cid!r} leaks across tiers {prev_c_tier!r} and {name!r}",
                        code="eval.cluster_leak",
                    )
                seen_clusters[cid] = name

            tier_digests[name] = sorted(digests_here)

        split_digest = canonical_digest([_SPLIT_VERSION, tier_digests, self.cluster_key, self.seed])
        object.__setattr__(self, "digest", split_digest)

    def tier(self, name: TierName) -> tuple[TierItem, ...]:
        """Return the tuple of items in tier ``name``."""
        if name not in TIERS:
            raise HoldoutError(
                f"unknown tier {name!r}; expected one of {', '.join(TIERS)}",
                code="eval.holdout_invalid",
            )
        return getattr(self, name)  # type: ignore[no-any-return]

    def all_items(self) -> tuple[TierItem, ...]:
        """All items across the four tiers."""
        return (*self.practice, *self.gate, *self.calibration, *self.holdout)

    def to_dataset_refs(self, *, prefix: str = "tier") -> dict[TierName, DatasetRef]:
        """Map the four tiers to :class:`arah.meter.DatasetRef` roles and verify via
        :func:`arah.meter.check_roles`."""
        _check_nonempty_str(prefix, "prefix")
        refs: dict[TierName, DatasetRef] = {}
        item_map: dict[str, frozenset[str]] = {}
        for name in TIERS:
            bucket = self.tier(name)
            digests = [it.digest for it in bucket]
            ref = DatasetRef.of(
                f"{prefix}:{name}",
                TIER_TO_ROLE[name],
                digests,
                groups_digest=_groups_digest(bucket),
            )
            refs[name] = ref
            item_map[ref.name] = frozenset(digests)
        check_roles(*refs.values(), item_ids=item_map)
        return refs


def _extract_group_value(
    item: TierItem,
    group_by: str | Callable[[TierItem], str],
    *,
    allow_missing_as_singleton: bool,
) -> str:
    if callable(group_by):
        val = group_by(item)
        return _check_nonempty_str(val, "cluster_by(item)")
    if group_by == "cluster_id":
        if item.cluster_id is not None:
            return item.cluster_id
        if allow_missing_as_singleton:
            return f"__singleton__:{item.digest}"
        raise HoldoutError(f"item {item.item_id!r} has no cluster_id", code="eval.missing_group")
    if group_by == "generator_id":
        if item.generator_id is not None:
            return item.generator_id
        if allow_missing_as_singleton:
            return f"__singleton__:{item.digest}"
        raise HoldoutError(f"item {item.item_id!r} has no generator_id", code="eval.missing_group")
    if group_by in item.covariates:
        return str(item.covariates[group_by])
    raise HoldoutError(
        f"item {item.item_id!r} is missing covariate {group_by!r}",
        code="eval.missing_group",
    )


def _group_components(
    items: Sequence[TierItem],
    cluster_by: str | Callable[[TierItem], str] | None,
) -> tuple[list[tuple[TierItem, ...]], str | None]:
    """Partition ``items`` into connected components so neither ``cluster_by`` nor ``cluster_id``
    can split across tiers."""
    n = len(items)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_cid: dict[str, int] = {}
    by_custom: dict[str, int] = {}
    has_cluster_id = False

    for idx, item in enumerate(items):
        if item.cluster_id is not None:
            has_cluster_id = True
            prev = by_cid.setdefault(item.cluster_id, idx)
            union(prev, idx)
        if cluster_by is not None:
            key = _extract_group_value(item, cluster_by, allow_missing_as_singleton=True)
            prev_k = by_custom.setdefault(key, idx)
            union(prev_k, idx)

    groups: dict[int, list[TierItem]] = {}
    for idx, item in enumerate(items):
        groups.setdefault(find(idx), []).append(item)

    clusters = [tuple(sorted(g, key=lambda it: it.digest)) for g in groups.values()]
    cluster_key: str | None
    if isinstance(cluster_by, str):
        cluster_key = cluster_by
    elif callable(cluster_by):
        cluster_key = getattr(cluster_by, "__name__", None) or "callable"
    elif has_cluster_id:
        cluster_key = "cluster_id"
    else:
        cluster_key = None
    return clusters, cluster_key


def _cluster_sort_key(cluster: tuple[TierItem, ...], seed: int) -> str:
    cdigest = items_digest(it.digest for it in cluster)
    return hashlib.sha256(f"{seed}:{cdigest}".encode()).hexdigest()


def _assign_clusters_to_tiers(
    clusters: Sequence[tuple[TierItem, ...]],
    tier_names: Sequence[TierName],
    targets: Mapping[TierName, float],
    initial_counts: dict[TierName, int],
) -> dict[TierName, list[TierItem]]:
    assigned: dict[TierName, list[TierItem]] = {t: [] for t in tier_names}
    counts = dict(initial_counts)
    active = [t for t in tier_names if targets[t] > 0.0]
    if not active:
        return assigned
    for cluster in clusters:
        best_tier = max(
            active,
            key=lambda t: (
                (targets[t] - counts[t]) / targets[t],
                targets[t],
                -tier_names.index(t),
            ),
        )
        assigned[best_tier].extend(cluster)
        counts[best_tier] += len(cluster)
    return assigned


def split_tiers(
    items: Iterable[TierItem],
    *,
    fractions: tuple[float, float, float, float] = (0.5, 0.15, 0.15, 0.2),
    seed: int = 0,
    cluster_by: str | Callable[[TierItem], str] | None = None,
    cutoff_timestamp: float | str | None = None,
    similarity_fn: Callable[[TierItem, TierItem], float] | None = None,
    max_cross_similarity: float | None = None,
) -> TierSplit:
    """Deterministically split ``items`` into four isolated tiers with cluster, temporal-cutoff,
    and near-duplicate similarity enforcement."""
    if isinstance(items, str | bytes):
        raise HoldoutError("items must be an iterable of TierItem", code="eval.holdout_invalid")
    try:
        item_list = list(items)
    except TypeError as exc:
        raise HoldoutError(
            f"items must be an iterable of TierItem, got {type(items).__name__}",
            code="eval.holdout_invalid",
        ) from exc
    if not item_list:
        raise HoldoutError("split_tiers requires at least one item", code="eval.holdout_invalid")
    if cluster_by is not None and not callable(cluster_by):
        _check_nonempty_str(cluster_by, "cluster_by")
    seen_digests: set[str] = set()
    for it in item_list:
        if not isinstance(it, TierItem):
            raise HoldoutError(
                f"split_tiers expects TierItem elements, got {type(it).__name__}",
                code="eval.holdout_invalid",
            )
        if it.digest in seen_digests:
            raise HoldoutError(
                f"duplicate item digest {it.digest[:12]}... in split_tiers input",
                code="eval.duplicate_item",
            )
        seen_digests.add(it.digest)

    _check_int(seed, "seed")
    if not isinstance(fractions, tuple | list) or len(fractions) != 4:
        raise HoldoutError(
            "fractions must be a 4-tuple (practice, gate, calibration, holdout)",
            code="eval.invalid_fractions",
        )
    fracs = tuple(
        _check_finite_float(f, "fraction", code="eval.invalid_fractions") for f in fractions
    )
    if any(f < 0.0 for f in fracs) or not math.isclose(
        math.fsum(fracs), 1.0, rel_tol=0.0, abs_tol=1e-9
    ):
        raise HoldoutError(
            f"fractions must be nonnegative and sum to 1.0, got {fracs!r}",
            code="eval.invalid_fractions",
        )

    if (similarity_fn is None) != (max_cross_similarity is None):
        raise HoldoutError(
            "similarity_fn and max_cross_similarity must either both be provided or both be None",
            code="eval.invalid_similarity",
        )
    checked_max_sim: float | None = None
    if similarity_fn is not None:
        if not callable(similarity_fn):
            raise HoldoutError("similarity_fn must be callable", code="eval.invalid_similarity")
        checked_max_sim = _check_finite_float(
            max_cross_similarity, "max_cross_similarity", code="eval.invalid_similarity"
        )

    checked_cutoff: float | str | None = None
    if cutoff_timestamp is not None:
        checked_cutoff = _check_timestamp(
            cutoff_timestamp, "cutoff_timestamp", code="eval.holdout_cutoff"
        )
        for it in item_list:
            if it.timestamp is not None:
                _compare_after_cutoff(it.timestamp, checked_cutoff)

    clusters, cluster_key = _group_components(item_list, cluster_by)
    ordered_clusters = sorted(clusters, key=lambda c: _cluster_sort_key(c, seed))

    n_total = len(item_list)
    targets: dict[TierName, float] = {t: n_total * fracs[i] for i, t in enumerate(TIERS)}
    buckets: dict[TierName, list[TierItem]] = {t: [] for t in TIERS}

    if checked_cutoff is not None and fracs[3] > 0.0:
        eligible_holdout: list[tuple[TierItem, ...]] = []
        ineligible: list[tuple[TierItem, ...]] = []
        for cluster in ordered_clusters:
            if all(
                it.timestamp is not None and _compare_after_cutoff(it.timestamp, checked_cutoff)
                for it in cluster
            ):
                eligible_holdout.append(cluster)
            else:
                ineligible.append(cluster)

        min_holdout = max(1, round(n_total * fracs[3]))
        total_eligible = sum(len(c) for c in eligible_holdout)
        if total_eligible < min_holdout:
            raise HoldoutError(
                f"insufficient post-cutoff items for holdout: need at least {min_holdout} item(s) "
                f"with timestamp > {checked_cutoff!r}, found {total_eligible} in pure post-cutoff "
                "clusters",
                code="eval.holdout_cutoff",
            )

        remaining_clusters: list[tuple[TierItem, ...]] = list(ineligible)
        holdout_count = 0
        for cluster in eligible_holdout:
            if holdout_count < min_holdout:
                buckets["holdout"].extend(cluster)
                holdout_count += len(cluster)
            else:
                remaining_clusters.append(cluster)

        remaining_clusters.sort(key=lambda c: _cluster_sort_key(c, seed))
        non_holdout_tiers: tuple[TierName, ...] = ("practice", "gate", "calibration")
        non_holdout_sum = fracs[0] + fracs[1] + fracs[2]
        n_rem = sum(len(c) for c in remaining_clusters)
        if n_rem > 0:
            if non_holdout_sum <= 0.0:
                buckets["holdout"].extend(it for c in remaining_clusters for it in c)
            else:
                rem_targets = {
                    t: n_rem * (fracs[i] / non_holdout_sum) for i, t in enumerate(non_holdout_tiers)
                }
                assigned = _assign_clusters_to_tiers(
                    remaining_clusters,
                    non_holdout_tiers,
                    rem_targets,
                    dict.fromkeys(non_holdout_tiers, 0),
                )
                for t in non_holdout_tiers:
                    buckets[t].extend(assigned[t])
    else:
        assigned = _assign_clusters_to_tiers(
            ordered_clusters,
            TIERS,
            targets,
            dict.fromkeys(TIERS, 0),
        )
        for t in TIERS:
            buckets[t].extend(assigned[t])

    if checked_cutoff is not None:
        for it in buckets["holdout"]:
            if it.timestamp is None or not _compare_after_cutoff(it.timestamp, checked_cutoff):
                raise HoldoutError(
                    f"holdout item {it.item_id!r} violates temporal cutoff {checked_cutoff!r}",
                    code="eval.holdout_cutoff",
                )

    if similarity_fn is not None and checked_max_sim is not None:
        non_holdout = (*buckets["practice"], *buckets["gate"], *buckets["calibration"])
        for h_item in buckets["holdout"]:
            for other in non_holdout:
                sim = _check_finite_float(
                    similarity_fn(h_item, other),
                    "similarity_fn result",
                    code="eval.holdout_similarity",
                )
                if sim > checked_max_sim:
                    raise HoldoutError(
                        f"cross-split near-duplicate detected between holdout item "
                        f"{h_item.item_id!r} and non-holdout item {other.item_id!r}: "
                        f"similarity={sim:.6g} > max_cross_similarity={checked_max_sim:.6g}",
                        code="eval.holdout_similarity",
                    )

    return TierSplit(
        practice=tuple(buckets["practice"]),
        gate=tuple(buckets["gate"]),
        calibration=tuple(buckets["calibration"]),
        holdout=tuple(buckets["holdout"]),
        cluster_key=cluster_key,
        seed=seed,
    )


# --- First-class LOFO / LOGO & single-split panel enforcement ----------------------------


def claimable_scope_for_items(items: Iterable[TierItem]) -> tuple[str, ...]:
    """Return claimable generator scope metadata for ``items``.

    An item set validated on a single generator receives ``("generator:<id>",)`` until validated
    across multiple generators (which upgrades to ``("cross-generator", "generator:<id1>", ...)``).
    """
    if isinstance(items, str | bytes):
        raise HoldoutError("items must be an iterable of TierItem", code="eval.holdout_invalid")
    try:
        item_list = list(items)
    except TypeError as exc:
        raise HoldoutError(
            f"items must be an iterable of TierItem, got {type(items).__name__}",
            code="eval.holdout_invalid",
        ) from exc
    gens_set: set[str] = set()
    for it in item_list:
        if not isinstance(it, TierItem):
            raise HoldoutError(
                f"claimable_scope_for_items expects TierItem elements, got {type(it).__name__}",
                code="eval.holdout_invalid",
            )
        if it.generator_id is not None:
            gens_set.add(it.generator_id)
    gens = sorted(gens_set)
    if not gens:
        return ("unspecified-generator",)
    if len(gens) == 1:
        return (f"generator:{gens[0]}",)
    return ("cross-generator", *(f"generator:{g}" for g in gens))


@dataclass(frozen=True)
class FoldSplit:
    """One leave-one-group-out fold (LOFO or LOGO) with claimable scope metadata."""

    fold_id: str
    group_by: str
    held_out_group: str
    train: tuple[TierItem, ...]
    test: tuple[TierItem, ...]
    claimable_scope: tuple[str, ...]
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        _check_nonempty_str(self.fold_id, "FoldSplit.fold_id")
        _check_nonempty_str(self.group_by, "FoldSplit.group_by")
        _check_nonempty_str(self.held_out_group, "FoldSplit.held_out_group")
        if not isinstance(self.train, tuple):
            raise HoldoutError(
                f"FoldSplit.train must be a tuple[TierItem, ...], got {type(self.train).__name__}",
                code="eval.holdout_invalid",
            )
        if not isinstance(self.test, tuple):
            raise HoldoutError(
                f"FoldSplit.test must be a tuple[TierItem, ...], got {type(self.test).__name__}",
                code="eval.holdout_invalid",
            )
        if not isinstance(self.claimable_scope, tuple) or not self.claimable_scope:
            raise HoldoutError(
                "FoldSplit.claimable_scope must be a non-empty tuple[str, ...]",
                code="eval.holdout_invalid",
            )
        for sc in self.claimable_scope:
            _check_nonempty_str(sc, "FoldSplit.claimable_scope entry")
        train_digests: set[str] = set()
        for it in self.train:
            if not isinstance(it, TierItem):
                raise HoldoutError(
                    f"FoldSplit.train expects TierItem elements, got {type(it).__name__}",
                    code="eval.holdout_invalid",
                )
            train_digests.add(it.digest)
        test_digests: set[str] = set()
        for it in self.test:
            if not isinstance(it, TierItem):
                raise HoldoutError(
                    f"FoldSplit.test expects TierItem elements, got {type(it).__name__}",
                    code="eval.holdout_invalid",
                )
            test_digests.add(it.digest)
        if not train_digests.isdisjoint(test_digests):
            raise HoldoutError(
                f"fold {self.fold_id!r} has overlapping items between train and test",
                code="eval.holdout_overlap",
            )
        digest = canonical_digest(
            [
                _FOLD_VERSION,
                self.fold_id,
                self.group_by,
                self.held_out_group,
                sorted(train_digests),
                sorted(test_digests),
                list(self.claimable_scope),
            ]
        )
        object.__setattr__(self, "digest", digest)


def clustered_leave_one_out(
    items: Sequence[TierItem],
    *,
    group_by: str = "cluster_id",
) -> tuple[FoldSplit, ...]:
    """Generate deterministic leave-one-group-out folds (LOFO/LOGO) with ``claimable_scope``."""
    _check_nonempty_str(group_by, "group_by")
    if isinstance(items, str | bytes):
        raise HoldoutError("items must be a sequence of TierItem", code="eval.holdout_invalid")
    try:
        item_list = list(items)
    except TypeError as exc:
        raise HoldoutError(
            f"items must be an iterable of TierItem, got {type(items).__name__}",
            code="eval.holdout_invalid",
        ) from exc
    if not item_list:
        raise HoldoutError(
            "clustered_leave_one_out requires non-empty items", code="eval.holdout_invalid"
        )

    seen: set[str] = set()
    grouped: dict[str, list[TierItem]] = {}
    for it in item_list:
        if not isinstance(it, TierItem):
            raise HoldoutError(
                f"expected TierItem, got {type(it).__name__}", code="eval.holdout_invalid"
            )
        if it.digest in seen:
            raise HoldoutError(
                f"duplicate item digest {it.digest[:12]}... in clustered_leave_one_out",
                code="eval.duplicate_item",
            )
        seen.add(it.digest)
        gval = _extract_group_value(it, group_by, allow_missing_as_singleton=False)
        grouped.setdefault(gval, []).append(it)

    if len(grouped) < 2:
        raise HoldoutError(
            f"clustered_leave_one_out(group_by={group_by!r}) needs at least 2 distinct groups, "
            f"got {len(grouped)}",
            code="eval.insufficient_groups",
        )

    folds: list[FoldSplit] = []
    sorted_groups = sorted(grouped)
    for idx, gval in enumerate(sorted_groups):
        test_items = tuple(sorted(grouped[gval], key=lambda it: it.digest))
        train_items = tuple(
            sorted(
                (it for other_g in sorted_groups if other_g != gval for it in grouped[other_g]),
                key=lambda it: it.digest,
            )
        )
        folds.append(
            FoldSplit(
                fold_id=f"{group_by}:{idx}:{gval}",
                group_by=group_by,
                held_out_group=gval,
                train=train_items,
                test=test_items,
                claimable_scope=claimable_scope_for_items(test_items),
            )
        )
    return tuple(folds)


def lofo_splits(items: Sequence[TierItem]) -> tuple[FoldSplit, ...]:
    """Leave-one-family-out (LOFO) splits grouped by ``cluster_id``."""
    return clustered_leave_one_out(items, group_by="cluster_id")


def logo_splits(items: Sequence[TierItem]) -> tuple[FoldSplit, ...]:
    """Leave-one-generator-out (LOGO) splits grouped by ``generator_id``."""
    return clustered_leave_one_out(items, group_by="generator_id")


def check_single_split_panel(
    panel_items: Iterable[TierItem | str],
    split: TierSplit,
) -> TierName:
    """Verify that every item in ``panel_items`` belongs to a single tier of ``split``.

    Raises :class:`~arah.errors.HoldoutError` (code ``eval.mixed_tiers``) if items span
    multiple tiers.
    """
    if isinstance(panel_items, str | bytes):
        raise HoldoutError(
            "panel_items must be an iterable of TierItem or sha256 digests, not a single str",
            code="eval.holdout_invalid",
        )
    if not isinstance(split, TierSplit):
        raise HoldoutError(
            f"split must be a TierSplit, got {type(split).__name__}",
            code="eval.holdout_invalid",
        )
    try:
        entries = list(panel_items)
    except TypeError as exc:
        raise HoldoutError(
            f"panel_items must be an iterable of TierItem or sha256 digests, "
            f"got {type(panel_items).__name__}",
            code="eval.holdout_invalid",
        ) from exc
    digest_to_tier: dict[str, TierName] = {
        it.digest: name for name in TIERS for it in split.tier(name)
    }

    tiers_found: set[TierName] = set()
    count = 0
    for entry in entries:
        count += 1
        d = entry.digest if isinstance(entry, TierItem) else _check_hex64(entry, "panel item")
        tier_name = digest_to_tier.get(d)
        if tier_name is None:
            raise HoldoutError(
                f"item digest {d[:12]}... is not present in the provided TierSplit",
                code="eval.unknown_item",
            )
        tiers_found.add(tier_name)

    if count == 0:
        raise HoldoutError("panel_items must be non-empty", code="eval.empty_panel")
    if len(tiers_found) > 1:
        names = ", ".join(sorted(tiers_found))
        raise HoldoutError(
            f"panel mixes items from multiple isolated tiers ({names}); "
            "evaluate one tier at a time",
            code="eval.mixed_tiers",
        )
    return next(iter(tiers_found))


# --- Coarse Gate Feedback (one-bit / coarse bucket) --------------------------------------


@dataclass(frozen=True)
class GateFeedback:
    """Coarse gate-tier feedback: exposes only the decision, coarse bucket, and threshold.

    Never exposes raw continuous scores or per-item breakdowns.
    """

    decision: GateDecision
    bucket: str
    threshold: float


def gate_feedback(
    score: float,
    threshold: float,
    *,
    higher_is_better: bool = True,
    inconclusive_band: float = 0.0,
    bucket_edges: Sequence[float] | None = None,
) -> GateFeedback:
    """Return strictly coarse feedback (decision + bucket) on the ``gate`` tier."""
    s = _check_finite_float(score, "score")
    th = _check_finite_float(threshold, "threshold")
    band = _check_finite_float(inconclusive_band, "inconclusive_band")
    if band < 0.0:
        raise HoldoutError(
            f"inconclusive_band must be >= 0, got {band!r}", code="eval.holdout_invalid"
        )
    if not isinstance(higher_is_better, bool):
        raise HoldoutError("higher_is_better must be a bool", code="eval.holdout_invalid")

    diff = (s - th) if higher_is_better else (th - s)
    decision: GateDecision
    if band > 0.0:
        if diff >= band:
            decision = "pass"
        elif diff <= -band:
            decision = "fail"
        else:
            decision = "inconclusive"
    else:
        decision = "pass" if diff >= 0.0 else "fail"

    if bucket_edges is None:
        if decision == "inconclusive":
            bucket = "near_threshold"
        elif higher_is_better:
            bucket = "above_threshold" if decision == "pass" else "below_threshold"
        else:
            bucket = "below_threshold" if decision == "pass" else "above_threshold"
    else:
        if isinstance(bucket_edges, str | bytes):
            raise HoldoutError(
                "bucket_edges must be a non-empty sequence of strictly increasing finite floats",
                code="eval.holdout_invalid",
            )
        try:
            raw_edges = list(bucket_edges)
        except TypeError as exc:
            raise HoldoutError(
                "bucket_edges must be a non-empty sequence of strictly increasing finite floats",
                code="eval.holdout_invalid",
            ) from exc
        edges = [_check_finite_float(e, "bucket edge") for e in raw_edges]
        if not edges or any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
            raise HoldoutError(
                "bucket_edges must be a non-empty sequence of strictly increasing finite floats",
                code="eval.holdout_invalid",
            )
        if s < edges[0]:
            bucket = f"(-inf, {edges[0]:g})"
        elif s >= edges[-1]:
            bucket = f"[{edges[-1]:g}, +inf)"
        else:
            bucket = f"[{edges[-1]:g}, +inf)"
            for i in range(len(edges) - 1):
                if edges[i] <= s < edges[i + 1]:
                    bucket = f"[{edges[i]:g}, {edges[i + 1]:g})"
                    break

    return GateFeedback(decision=decision, bucket=bucket, threshold=th)


# --- Exact Certification Power ------------------------------------------------------------


@dataclass(frozen=True)
class CertificationPower:
    """Exact zero-violation certification sample size ``ceil(ln(delta) / ln(1 - alpha))``."""

    alpha: float
    delta: float
    n_items: int
    n_min: int
    achieved_tail: float
    powered: bool

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready representation."""
        return {
            "alpha": self.alpha,
            "delta": self.delta,
            "n_items": self.n_items,
            "n_min": self.n_min,
            "achieved_tail": self.achieved_tail,
            "powered": self.powered,
        }


def certification_power(
    n_items: int,
    *,
    alpha: float = 0.05,
    delta: float = 0.05,
) -> CertificationPower:
    """Compute exact zero-violation certification power ``ceil(ln(delta) / ln(1 - alpha))``."""
    n = _check_int(n_items, "n_items")
    if n < 0:
        raise HoldoutError(f"n_items must be >= 0, got {n!r}", code="eval.holdout_invalid")
    a = _check_finite_float(alpha, "alpha")
    d = _check_finite_float(delta, "delta")
    if not (0.0 < a < 1.0):
        raise HoldoutError(f"alpha must lie in (0, 1), got {a!r}", code="eval.holdout_invalid")
    if not (0.0 < d < 1.0):
        raise HoldoutError(f"delta must lie in (0, 1), got {d!r}", code="eval.holdout_invalid")

    log_1ma = math.log1p(-a)
    if log_1ma == 0.0 or not math.isfinite(log_1ma):
        raise HoldoutError(
            f"alpha={a!r} is too extreme to compute certification power",
            code="eval.holdout_invalid",
        )
    ratio = math.log(d) / log_1ma
    if not math.isfinite(ratio):
        raise HoldoutError(
            f"certification sample size overflows float64 for alpha={a!r}, delta={d!r}",
            code="eval.holdout_invalid",
        )
    n_min = max(1, math.ceil(ratio))
    if n_min < (1 << 52):
        for _ in range(8):
            if math.exp(n_min * log_1ma) > d:
                n_min += 1
            else:
                break
        for _ in range(8):
            if n_min > 1 and math.exp((n_min - 1) * log_1ma) <= d:
                n_min -= 1
            else:
                break
    try:
        achieved_tail = math.exp(n * log_1ma)
    except OverflowError:
        achieved_tail = 0.0
    return CertificationPower(
        alpha=a,
        delta=d,
        n_items=n,
        n_min=n_min,
        achieved_tail=achieved_tail,
        powered=n >= n_min,
    )


# --- Decision-Only HoldoutGuard ----------------------------------------------------------


@dataclass(frozen=True)
class HoldoutDecision:
    """Public decision-only holdout verdict. Never exposes the raw continuous score."""

    passed: bool | None
    verdict: GateDecision
    threshold: float
    n_items: int
    power: CertificationPower
    exposure_label: HoldoutExposureLabel
    holdout_digest: str
    config_digest: str
    receipt_digest: str

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready representation."""
        return {
            "passed": self.passed,
            "verdict": self.verdict,
            "threshold": self.threshold,
            "n_items": self.n_items,
            "power": self.power.to_json(),
            "exposure_label": self.exposure_label,
            "holdout_digest": self.holdout_digest,
            "config_digest": self.config_digest,
            "receipt_digest": self.receipt_digest,
        }


@dataclass(frozen=True)
class HoldoutReceipt:
    """Immutable audit receipt recorded in :attr:`HoldoutGuard.history`.

    Seals the raw score inside an opaque salted commitment ``score_digest`` so neither the
    decision nor the receipt leaks continuous holdout scores.
    """

    query_index: int
    decision: HoldoutDecision
    score_digest: str
    ledger_head: str
    role_label: ExposureLabel | None
    panel_name: str
    audit_mode: bool

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready representation."""
        return {
            "query_index": self.query_index,
            "decision": self.decision.to_json(),
            "score_digest": self.score_digest,
            "ledger_head": self.ledger_head,
            "role_label": self.role_label,
            "panel_name": self.panel_name,
            "audit_mode": self.audit_mode,
        }


class HoldoutGuard:
    """Decision-only single-use holdout guard backed by :class:`arah.meter.ExposureLedger`.

    Works identically with in-memory, file-backed, and :class:`~arah.Store`-backed ledgers.
    """

    def __init__(
        self,
        holdout_ref: DatasetRef,
        item_ids: Iterable[str],
        *,
        threshold: float,
        ledger: ExposureLedger | None = None,
        ledger_target: str | os.PathLike[str] | Store | None = None,
        max_queries: int = 1,
        higher_is_better: bool = True,
        inconclusive_band: float = 0.0,
        alpha: float = 0.05,
        delta: float = 0.05,
        donor_exposure: DonorExposureLike | None = None,
        earliest_item_date: str | None = None,
        require_power: bool = False,
    ) -> None:
        if not isinstance(holdout_ref, DatasetRef):
            raise HoldoutError(
                f"holdout_ref must be a DatasetRef, got {type(holdout_ref).__name__}",
                code="eval.holdout_invalid",
            )
        if holdout_ref.role != "holdout":
            raise HoldoutError(
                f"HoldoutGuard requires a DatasetRef with role='holdout', got {holdout_ref.role!r}",
                code="eval.holdout_role",
            )
        if holdout_ref.n < 1:
            raise HoldoutError(
                "HoldoutGuard requires at least one holdout item", code="eval.holdout_empty"
            )

        self._threshold = _check_finite_float(threshold, "threshold")
        self._max_queries = _check_int(max_queries, "max_queries")
        if self._max_queries < 1:
            raise HoldoutError(
                f"max_queries must be >= 1, got {self._max_queries!r}",
                code="eval.holdout_invalid",
            )
        if not isinstance(higher_is_better, bool):
            raise HoldoutError("higher_is_better must be a bool", code="eval.holdout_invalid")
        if not isinstance(require_power, bool):
            raise HoldoutError("require_power must be a bool", code="eval.holdout_invalid")
        self._higher_is_better = higher_is_better
        self._require_power = require_power
        self._inconclusive_band = _check_finite_float(inconclusive_band, "inconclusive_band")
        if self._inconclusive_band < 0.0:
            raise HoldoutError(
                f"inconclusive_band must be >= 0, got {self._inconclusive_band!r}",
                code="eval.holdout_invalid",
            )

        _check_donor_exposure(donor_exposure)
        if earliest_item_date is not None:
            _check_iso_date(earliest_item_date, "earliest_item_date")
        _check_ledger_target(ledger_target)

        self._power = certification_power(holdout_ref.n, alpha=alpha, delta=delta)
        self._alpha = self._power.alpha
        self._delta = self._power.delta
        self._holdout_ref = holdout_ref
        self._holdout_digest = holdout_ref.items_digest
        self._donor_exposure = donor_exposure
        self._earliest_item_date = earliest_item_date
        self._ledger_target = ledger_target

        if ledger is None:
            ledger = ExposureLedger()
        elif not isinstance(ledger, ExposureLedger):
            raise HoldoutError(
                f"ledger must be an ExposureLedger, got {type(ledger).__name__}",
                code="eval.holdout_invalid",
            )
        self._ledger = ledger

        if isinstance(item_ids, str | bytes):
            raise HoldoutError(
                "item_ids must be an iterable of sha256 digests, not a single str/bytes",
                code="eval.holdout_invalid",
            )
        try:
            item_list = list(item_ids)
        except TypeError as exc:
            raise HoldoutError(
                f"item_ids must be an iterable of sha256 digests, got {type(item_ids).__name__}",
                code="eval.holdout_invalid",
            ) from exc
        try:
            self._ledger.register(holdout_ref, item_list)
        except RoleError as exc:
            raise HoldoutError(str(exc), code="eval.holdout_mismatch") from exc
        self._item_ids = frozenset(item_list)
        self._history: list[HoldoutReceipt] = []
        self._queries_used = 0
        self._lock = threading.RLock()

    @classmethod
    def from_split(
        cls,
        split: TierSplit,
        *,
        threshold: float,
        prefix: str = "tier",
        ledger: ExposureLedger | None = None,
        ledger_target: str | os.PathLike[str] | Store | None = None,
        max_queries: int = 1,
        higher_is_better: bool = True,
        inconclusive_band: float = 0.0,
        alpha: float = 0.05,
        delta: float = 0.05,
        donor_exposure: DonorExposureLike | None = None,
        earliest_item_date: str | None = None,
        require_power: bool = False,
    ) -> HoldoutGuard:
        """Build a :class:`HoldoutGuard` from the ``holdout`` tier of a :class:`TierSplit`."""
        if not isinstance(split, TierSplit):
            raise HoldoutError(
                f"split must be a TierSplit, got {type(split).__name__}",
                code="eval.holdout_invalid",
            )
        refs = split.to_dataset_refs(prefix=prefix)
        return cls(
            refs["holdout"],
            [it.digest for it in split.holdout],
            threshold=threshold,
            ledger=ledger,
            ledger_target=ledger_target,
            max_queries=max_queries,
            higher_is_better=higher_is_better,
            inconclusive_band=inconclusive_band,
            alpha=alpha,
            delta=delta,
            donor_exposure=donor_exposure,
            earliest_item_date=earliest_item_date,
            require_power=require_power,
        )

    @property
    def threshold(self) -> float:
        """Pre-registered immutable decision threshold."""
        return self._threshold

    @property
    def holdout_digest(self) -> str:
        """Content digest (``items_digest``) of the guarded holdout dataset."""
        return self._holdout_digest

    @property
    def max_queries(self) -> int:
        """Maximum allowed holdout queries (default 1)."""
        return self._max_queries

    def _ledger_query_counts(self) -> tuple[int, int, tuple[str, ...]]:
        """Inspect ``self._ledger.queries`` touching ``self._item_ids``.

        Returns ``(own_queries, external_exposed_items, external_decisions)``:
        - *own holdout queries* must target a panel registered with ``role == "holdout"``, have
          ``kind == "selection"``, ``candidates is None``, exact ``q.items == self._item_ids``,
          non-empty ``cfg`` extracted from ``q.unseal == f"holdout-guard-eval:{cfg}"``, and exact
          ``q.decision == f"holdout-guard:{self._holdout_digest}:{own_queries}:{cfg}"``.
          Furthermore, the first own query (``own_queries == 0``) must match an issued holdout
          :class:`~arah.meter.RoleLabel` at the exact query index
          (``lab.role == "holdout" and lab.panel == q.panel and lab.queries_total == q_idx``),
          preventing forged decision strings on ``selection``/``tuning``/``calibration``/
          ``evaluation`` panels (both before and after query #0) from masquerading as own holdout
          queries.
        - *external exposure* is any other query touching any item of ``self._item_ids`` (including
          prior decisions, forged queries, later external queries, or holdout-guard queries on a
          subset/superset).
        """
        unseal_prefix = "holdout-guard-eval:"
        holdout_panels: set[str] = {
            ev["ref"]["name"]
            for ev in self._ledger.to_json()["events"]
            if ev["op"] == "register" and ev["ref"]["role"] == "holdout"
        }
        holdout_label_anchors = {
            (lab.panel, lab.queries_total) for lab in self._ledger.labels() if lab.role == "holdout"
        }
        own_queries = 0
        ext_items: set[str] = set()
        ext_decisions: set[str] = set()
        for q_idx, q in enumerate(self._ledger.queries):
            overlap = q.items & self._item_ids
            if not overlap:
                continue
            cfg = (
                q.unseal[len(unseal_prefix) :]
                if q.unseal is not None and q.unseal.startswith(unseal_prefix)
                else ""
            )
            is_own = (
                q.panel in holdout_panels
                and q.kind == "selection"
                and q.candidates is None
                and q.items == self._item_ids
                and bool(cfg)
                and q.decision == f"holdout-guard:{self._holdout_digest}:{own_queries}:{cfg}"
                and (own_queries > 0 or (q.panel, q_idx) in holdout_label_anchors)
            )
            if is_own:
                own_queries += 1
            else:
                ext_items.update(overlap)
                ext_decisions.add(q.decision)
        return own_queries, len(ext_items), tuple(sorted(ext_decisions))

    @property
    def queries_used(self) -> int:
        """Total queries observed (locally or persisted in the ledger)."""
        with self._lock:
            own_queries, _, _ = self._ledger_query_counts()
            return max(self._queries_used, own_queries, len(self._ledger.labels(self._holdout_ref)))

    @property
    def remaining_queries(self) -> int:
        """Remaining query budget before refusal."""
        return max(0, self._max_queries - self.queries_used)

    @property
    def power(self) -> CertificationPower:
        """Exact certification power for the holdout panel size."""
        return self._power

    @property
    def history(self) -> tuple[HoldoutReceipt, ...]:
        """Immutable verbatim history of all holdout receipts (including failed gates)."""
        with self._lock:
            return tuple(self._history)

    @property
    def decisions(self) -> tuple[HoldoutDecision, ...]:
        """Immutable sequence of public holdout decisions."""
        with self._lock:
            return tuple(r.decision for r in self._history)

    def evaluate(
        self,
        score: float,
        *,
        config_digest: str,
        audit: bool = False,
    ) -> HoldoutDecision:
        """Evaluate ``score`` against the pre-registered threshold and return a decision-only
        :class:`HoldoutDecision`.

        Checks :class:`arah.meter.ExposureLedger` BEFORE issuing any verdict:
        - Refuses (``HoldoutError("eval.holdout_exposed")``) if any holdout item was previously
          exposed to a decision (``selection``, ``tuning``, ``design``, ``calibration``) or if
          the holdout query budget is exhausted (unless ``audit=True``, which marks
          ``exposure_label="reused-tainted"``).
        - Respects donor exposure via :meth:`ExposureLedger.label`: defaults to ``unknown``
          (yielding ``fresh-to-author`` or ``session-unverified``, never ``held-out``).
        """
        s = _check_finite_float(score, "score")
        cfg = _check_nonempty_str(config_digest, "config_digest")
        if not isinstance(audit, bool):
            raise HoldoutError("audit must be a bool", code="eval.holdout_invalid")

        with self._lock:
            own_queries, ext_exposed_items, ext_decisions = self._ledger_query_counts()
            prior_labels = self._ledger.labels(self._holdout_ref)
            prior_queries = max(self._queries_used, own_queries, len(prior_labels))

            exposed_before = ext_exposed_items > 0
            budget_spent = prior_queries >= self._max_queries

            if exposed_before and not audit:
                raise HoldoutError(
                    f"holdout panel {self._holdout_ref.name!r} is tainted: "
                    f"{ext_exposed_items} of {self._holdout_ref.n} item(s) were previously "
                    f"exposed to decisions {ext_decisions!r}",
                    code="eval.holdout_exposed",
                    hint="evaluate on genuinely unexposed holdout items or pass audit=True to "
                    "record a reused-tainted audit decision",
                )
            if budget_spent and not audit:
                raise HoldoutError(
                    f"holdout query budget ({self._max_queries}) for {self._holdout_ref.name!r} "
                    f"is already exhausted ({prior_queries} prior query/queries recorded)",
                    code="eval.holdout_exposed",
                    hint="a sealed holdout may only be evaluated once; pass audit=True for a "
                    "tainted audit record",
                )

            role_label_val: ExposureLabel | None = None
            exposure_label: HoldoutExposureLabel
            if exposed_before or prior_queries > 0:
                exposure_label = "reused-tainted"
            else:
                try:
                    issued = self._ledger.label(
                        self._holdout_ref,
                        self._donor_exposure,
                        earliest_item_date=self._earliest_item_date,
                    )
                except RoleError as exc:
                    err_code = (
                        "eval.holdout_exposed"
                        if exc.code == "role.exposed"
                        else "eval.holdout_invalid"
                    )
                    raise HoldoutError(str(exc), code=err_code) from exc
                role_label_val = issued.label
                exposure_label = issued.label

            # Record item-level exposure in the ledger on EVERY query (first, subsequent, audit)
            # so renamed panels, re-bundled subsets/supersets, and reloads all see the query.
            seq = prior_queries
            self._ledger.query(
                self._holdout_ref,
                decision=f"holdout-guard:{self._holdout_digest}:{seq}:{cfg}",
                n_items=self._holdout_ref.n,
                kind="selection",
                unseal=f"holdout-guard-eval:{cfg}",
            )
            if self._ledger_target is not None:
                self._ledger.save(self._ledger_target)

            verdict: GateDecision
            passed: bool | None
            if self._require_power and not self._power.powered:
                verdict = "inconclusive"
                passed = None
            else:
                fb = gate_feedback(
                    s,
                    self._threshold,
                    higher_is_better=self._higher_is_better,
                    inconclusive_band=self._inconclusive_band,
                )
                verdict = fb.decision
                passed = True if verdict == "pass" else (False if verdict == "fail" else None)

            query_index = len(self._history)
            nonce = secrets.token_hex(16)
            score_digest = canonical_digest(
                [_SCORE_SEAL_VERSION, nonce, s, cfg, self._holdout_digest]
            )
            ledger_head = self._ledger.head
            receipt_digest = canonical_digest(
                [
                    _RECEIPT_VERSION,
                    query_index,
                    verdict,
                    passed,
                    self._threshold,
                    self._holdout_ref.n,
                    exposure_label,
                    self._holdout_digest,
                    cfg,
                    score_digest,
                    ledger_head,
                ]
            )

            decision = HoldoutDecision(
                passed=passed,
                verdict=verdict,
                threshold=self._threshold,
                n_items=self._holdout_ref.n,
                power=self._power,
                exposure_label=exposure_label,
                holdout_digest=self._holdout_digest,
                config_digest=cfg,
                receipt_digest=receipt_digest,
            )
            receipt = HoldoutReceipt(
                query_index=query_index,
                decision=decision,
                score_digest=score_digest,
                ledger_head=ledger_head,
                role_label=role_label_val,
                panel_name=self._holdout_ref.name,
                audit_mode=audit,
            )
            self._history.append(receipt)
            self._queries_used = prior_queries + 1
            return decision
