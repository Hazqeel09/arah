"""Four isolated data tiers, LOFO/LOGO splits, coarse gate feedback, and decision-only HoldoutGuard.

Builds directly on :mod:`arah.meter` (:class:`~arah.meter.DatasetRef`,
:class:`~arah.meter.ExposureLedger`, :func:`~arah.meter.item_digest`,
:func:`~arah.meter.items_digest`, :func:`~arah.meter.check_roles`) with zero duplication and
no eager ``arah.store`` or ``fcntl`` imports (off-POSIX safe).
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import math
import os
import re
import secrets
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, get_args

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import HoldoutError, RoleError, UnsupportedPlatformError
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
    "LadderDiagnostics",
    "LadderGate",
    "LadderStepResult",
    "RenyiDPAuditResult",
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
    "renyi_dp_composition_audit",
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


def _int_to_finite_float(value: int, what: str, *, code: str = "eval.holdout_invalid") -> float:
    try:
        out = float(value)
    except OverflowError as exc:
        raise HoldoutError(f"{what} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise HoldoutError(f"{what} overflows float64, got {value!r}", code=code)
    return out


def _is_store(target: object) -> TypeGuard[Store]:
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
    if os.path.isdir(raw):
        raise HoldoutError(
            f"ledger_target {raw!r} is an existing directory, not a ledger file path",
            code="eval.holdout_invalid_ledger",
            hint="pass a file path (e.g. 'exposure.jsonl') or an arah.Store instead of a directory",
        )


@contextmanager
def _holdout_flock(path: Path) -> Iterator[None]:
    """Lazily acquire an exclusive POSIX ``fcntl.flock`` on ``<realpath>.reservations.lock``.

    Never imported at module level so :mod:`arah.eval.tiers` stays off-POSIX safe.
    """
    try:
        import fcntl
    except ImportError as exc:
        raise UnsupportedPlatformError(
            "file-backed cross-process HoldoutGuard locking needs POSIX fcntl.flock"
        ) from exc
    lock_path = path.with_name(path.name + ".reservations.lock")
    try:
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    except OSError as exc:
        raise HoldoutError(
            f"cannot open holdout lock file {str(lock_path)!r}: {exc.strerror or exc}",
            code="eval.holdout_invalid_ledger",
        ) from exc
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _reservations_path(ledger_path: Path) -> Path:
    return ledger_path.with_name(ledger_path.name + ".reservations.json")


def _load_reservations_file(res_path: Path) -> dict[str, dict[str, Any]]:
    if not res_path.exists():
        return {}
    try:
        raw = json.loads(res_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HoldoutError(
            f"cannot read holdout reservations file {str(res_path)!r}: {exc}",
            code="eval.holdout_invalid_ledger",
        ) from exc
    if not isinstance(raw, dict) or raw.get("version") != "arah-holdout-reservations-v1":
        raise HoldoutError(
            f"invalid holdout reservations state in {str(res_path)!r}",
            code="eval.holdout_invalid_ledger",
        )
    entries = raw.get("reservations")
    if not isinstance(entries, dict):
        raise HoldoutError(
            f"corrupt holdout reservations mapping in {str(res_path)!r}",
            code="eval.holdout_invalid_ledger",
        )
    return {str(k): dict(v) for k, v in entries.items() if isinstance(v, dict)}


def _save_reservations_file(res_path: Path, entries: Mapping[str, Mapping[str, Any]]) -> None:
    from arah._io import fsync_dir, write_bytes

    payload = {
        "version": "arah-holdout-reservations-v1",
        "reservations": {k: dict(v) for k, v in sorted(entries.items())},
    }
    data = (canonical_dumps(payload) + "\n").encode("utf-8")
    tmp = res_path.with_name(f".{res_path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    try:
        write_bytes(tmp, data)
        os.replace(tmp, res_path)
        fsync_dir(res_path.parent)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise HoldoutError(
            f"cannot persist holdout reservations file {str(res_path)!r}: {exc.strerror or exc}",
            code="eval.holdout_invalid_ledger",
        ) from exc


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


_HOLDOUT_SEAL_TOKEN = object()
_ALLOW_HOLDOUT_SEAL: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_tiers_allow_holdout_seal", default=None
)


def _is_sealed_holdout_decision(obj: object) -> bool:
    return isinstance(obj, HoldoutDecision) and obj._verified_token is _HOLDOUT_SEAL_TOKEN


def _is_sealed_holdout_receipt(obj: object) -> bool:
    return (
        isinstance(obj, HoldoutReceipt)
        and obj._verified_token is _HOLDOUT_SEAL_TOKEN
        and obj.decision._verified_token is _HOLDOUT_SEAL_TOKEN
    )


def _clone_exposure_ledger(ledger: ExposureLedger) -> ExposureLedger:
    """Return an isolated clone of ``ledger`` preserving provenance, anchors, and sync bases."""
    with ledger._lock:
        cloned = ExposureLedger.from_json(ledger.to_json(), canonicalize=ledger.canonicalizer)
        cloned._provenance = ledger._provenance
        cloned._anchor = ledger._anchor
        cloned._anchor_events = ledger._anchor_events
        cloned._latest = ledger._latest
        cloned._latest_events = ledger._latest_events
        cloned._bases = dict(ledger._bases)
        cloned._store_bases = dict(ledger._store_bases)
        return cloned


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
    artifact_digest: str | None = None
    _verified_token: object | None = field(default=None, init=False, repr=False, compare=False)
    _panel_name: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            (self.verdict == "pass" and self.passed is not True)
            or (self.verdict == "fail" and self.passed is not False)
            or (self.verdict == "inconclusive" and self.passed is not None)
            or self.verdict not in ("pass", "fail", "inconclusive")
        ):
            raise HoldoutError(
                f"inconsistent HoldoutDecision verdict={self.verdict!r} and passed={self.passed!r}",
                code="eval.holdout_invalid",
            )
        if _ALLOW_HOLDOUT_SEAL.get() is _HOLDOUT_SEAL_TOKEN:
            object.__setattr__(self, "_verified_token", _HOLDOUT_SEAL_TOKEN)
        else:
            object.__setattr__(self, "_verified_token", None)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_verified_token"] = None
        return state

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            type(self),
            (
                self.passed,
                self.verdict,
                self.threshold,
                self.n_items,
                self.power,
                self.exposure_label,
                self.holdout_digest,
                self.config_digest,
                self.receipt_digest,
                self.artifact_digest,
            ),
        )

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
            "artifact_digest": self.artifact_digest,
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
    _verified_token: object | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            _ALLOW_HOLDOUT_SEAL.get() is _HOLDOUT_SEAL_TOKEN
            and isinstance(self.decision, HoldoutDecision)
            and self.decision._verified_token is _HOLDOUT_SEAL_TOKEN
        ):
            object.__setattr__(self, "_verified_token", _HOLDOUT_SEAL_TOKEN)
        else:
            object.__setattr__(self, "_verified_token", None)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_verified_token"] = None
        return state

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            type(self),
            (
                self.query_index,
                self.decision,
                self.score_digest,
                self.ledger_head,
                self.role_label,
                self.panel_name,
                self.audit_mode,
            ),
        )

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
        self._reservations: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    @classmethod
    def from_file(
        cls,
        path: str | os.PathLike[str],
        holdout_ref: DatasetRef,
        item_ids: Iterable[str],
        *,
        threshold: float,
        digest: str | None = None,
        latest: str | None = None,
        max_queries: int = 1,
        higher_is_better: bool = True,
        inconclusive_band: float = 0.0,
        alpha: float = 0.05,
        delta: float = 0.05,
        donor_exposure: DonorExposureLike | None = None,
        earliest_item_date: str | None = None,
        require_power: bool = False,
        create_if_missing: bool = True,
    ) -> HoldoutGuard:
        """Open or initialize a file-backed :class:`HoldoutGuard` persisted at ``path``.

        Validates ``path`` upfront (raising ``HoldoutError(code="eval.holdout_invalid_ledger")``
        if ``path`` is an existing directory or missing when ``create_if_missing=False``),
        loads any existing durable :class:`~arah.meter.ExposureLedger` (preserving optional
        ``digest`` / ``latest`` chain anchors), and wires ``ledger_target=path`` for atomic
        cross-process transitions.
        """
        _check_ledger_target(path)
        if path is None or _is_store(path):
            raise HoldoutError(
                f"HoldoutGuard.from_file requires a file path, got {type(path).__name__}",
                code="eval.holdout_invalid_ledger",
            )
        if not isinstance(create_if_missing, bool):
            raise HoldoutError("create_if_missing must be a bool", code="eval.holdout_invalid")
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

        real_p = Path(os.path.realpath(path))
        with _holdout_flock(real_p):
            if real_p.exists():
                try:
                    ledger = ExposureLedger.load(real_p, digest=digest, latest=latest)
                except RoleError as exc:
                    raise HoldoutError(str(exc), code="eval.holdout_invalid_ledger") from exc
                # Persist holdout registration if this panel wasn't registered yet
                if holdout_ref.name not in ledger._panels:
                    try:
                        with ExposureLedger.locked(real_p, digest=digest, latest=latest) as locked:
                            locked.register(holdout_ref, item_list)
                            ledger = locked
                    except RoleError as exc:
                        raise HoldoutError(str(exc), code="eval.holdout_mismatch") from exc
            else:
                if not create_if_missing or digest is not None or latest is not None:
                    raise HoldoutError(
                        f"holdout ledger file {str(real_p)!r} does not exist",
                        code="eval.holdout_invalid_ledger",
                        hint="create the ledger file first or pass create_if_missing=True without "
                        "an anchor digest",
                    )
                ledger = ExposureLedger()
                try:
                    ledger.register(holdout_ref, item_list)
                    ledger.save(real_p)
                except RoleError as exc:
                    raise HoldoutError(str(exc), code="eval.holdout_mismatch") from exc

        return cls(
            holdout_ref,
            item_list,
            threshold=threshold,
            ledger=ledger,
            ledger_target=real_p,
            max_queries=max_queries,
            higher_is_better=higher_is_better,
            inconclusive_band=inconclusive_band,
            alpha=alpha,
            delta=delta,
            donor_exposure=donor_exposure,
            earliest_item_date=earliest_item_date,
            require_power=require_power,
        )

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
        """Inspect ``self._ledger.queries`` touching ``self._item_ids``."""
        return self._ledger_query_counts_for(self._ledger)

    def _file_target_path(self) -> Path | None:
        target = self._ledger_target
        if target is None or _is_store(target) or not isinstance(target, str | os.PathLike):
            return None
        return Path(os.path.realpath(target))

    def _pending_count_from(self, entries: Mapping[str, Mapping[str, Any]]) -> int:
        return sum(
            1
            for rec in entries.values()
            if rec.get("holdout_digest") == self._holdout_digest and rec.get("status") == "reserved"
        )

    @property
    def pending_reservations(self) -> int:
        """Number of active uninspected reservations currently holding query slots."""
        with self._lock:
            p = self._file_target_path()
            if p is not None:
                res_path = _reservations_path(p)
                if res_path.exists():
                    with _holdout_flock(p):
                        return self._pending_count_from(_load_reservations_file(res_path))
                return 0
            return self._pending_count_from(self._reservations)

    @property
    def reservations(self) -> Mapping[str, Mapping[str, Any]]:
        """Read-only snapshot of reservations for this holdout panel."""
        with self._lock:
            p = self._file_target_path()
            if p is not None:
                res_path = _reservations_path(p)
                if res_path.exists():
                    with _holdout_flock(p):
                        all_entries = _load_reservations_file(res_path)
                else:
                    all_entries = {}
            else:
                all_entries = self._reservations
            filtered = {
                rid: MappingProxyType(dict(rec))
                for rid, rec in all_entries.items()
                if rec.get("holdout_digest") == self._holdout_digest
            }
            return MappingProxyType(filtered)

    @property
    def queries_used(self) -> int:
        """Total queries observed (locally or persisted in the ledger, synced atomically for
        file-backed guards)."""
        with self._lock:
            p = self._file_target_path()
            if p is not None and (p.exists() or _reservations_path(p).exists()):
                with _holdout_flock(p):
                    self._sync_ledger_readonly()
                    own_queries, _, _ = self._ledger_query_counts_for(self._ledger)
                    return max(
                        self._queries_used,
                        own_queries,
                        len(self._ledger.labels(self._holdout_ref)),
                    )
            target = self._ledger_target
            if target is not None and _is_store(target) and target.exposure_head() is not None:
                self._sync_ledger_readonly()
            own_queries, _, _ = self._ledger_query_counts_for(self._ledger)
            return max(self._queries_used, own_queries, len(self._ledger.labels(self._holdout_ref)))

    @property
    def remaining_queries(self) -> int:
        """Remaining query budget before refusal (atomically syncing ledger and pending
        reservations for file-backed guards)."""
        with self._lock:
            p = self._file_target_path()
            if p is not None and (p.exists() or _reservations_path(p).exists()):
                res_path = _reservations_path(p)
                with _holdout_flock(p):
                    self._sync_ledger_readonly()
                    own_queries, _, _ = self._ledger_query_counts_for(self._ledger)
                    used = max(
                        self._queries_used,
                        own_queries,
                        len(self._ledger.labels(self._holdout_ref)),
                    )
                    pending = (
                        self._pending_count_from(_load_reservations_file(res_path))
                        if res_path.exists()
                        else 0
                    )
                    return max(0, self._max_queries - used - pending)
            target = self._ledger_target
            if target is not None and _is_store(target) and target.exposure_head() is not None:
                self._sync_ledger_readonly()
            own_queries, _, _ = self._ledger_query_counts_for(self._ledger)
            used = max(
                self._queries_used,
                own_queries,
                len(self._ledger.labels(self._holdout_ref)),
            )
            pending = self._pending_count_from(self._reservations)
            return max(0, self._max_queries - used - pending)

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

    def _sync_ledger_readonly(self) -> None:
        """Refresh ``self._ledger`` from durable storage when backed by a file or Store."""
        target = self._ledger_target
        if target is None:
            return
        anchor = self._ledger._anchor
        latest = self._ledger._latest
        if _is_store(target):
            try:
                live = ExposureLedger.load(target, digest=anchor, latest=latest)
                live.register(self._holdout_ref, self._item_ids)
                self._ledger = live
            except RoleError as exc:
                raise HoldoutError(str(exc), code="eval.holdout_invalid_ledger") from exc
            return
        if not isinstance(target, str | os.PathLike):
            return
        p = Path(os.path.realpath(target))
        if p.exists():
            try:
                live = ExposureLedger.load(p, digest=anchor, latest=latest)
                if self._holdout_ref.name not in live._panels:
                    live.register(self._holdout_ref, self._item_ids)
                self._ledger = live
            except RoleError as exc:
                raise HoldoutError(str(exc), code="eval.holdout_invalid_ledger") from exc

    def _prepare_decision_on_ledger(
        self,
        *,
        ledger: ExposureLedger,
        score: float,
        cfg: str,
        audit: bool,
        artifact_digest: str | None,
        reservation_id: str | None,
        pending_reservations: int = 0,
    ) -> tuple[HoldoutDecision, HoldoutReceipt, int]:
        """Validate exposure/budget/reservations, issue label + query on ``ledger``, and return
        ``(sealed_decision, sealed_receipt, next_queries_used)`` WITHOUT mutating in-memory
        ``_history`` or ``_queries_used`` until the caller commits persistence."""
        own_queries, ext_exposed_items, ext_decisions = self._ledger_query_counts_for(ledger)
        prior_labels = ledger.labels(self._holdout_ref)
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
        if (
            pending_reservations > 0
            and not audit
            and prior_queries + pending_reservations >= self._max_queries
        ):
            raise HoldoutError(
                f"holdout query budget ({self._max_queries}) for "
                f"{self._holdout_ref.name!r} is held by {pending_reservations} pending "
                "reservation(s)",
                code="eval.holdout_exposed",
                hint="commit or abort_uninspected the pending reservation first",
            )

        role_label_val: ExposureLabel | None = None
        exposure_label: HoldoutExposureLabel
        if exposed_before or prior_queries > 0:
            exposure_label = "reused-tainted"
        else:
            try:
                issued = ledger.label(
                    self._holdout_ref,
                    self._donor_exposure,
                    earliest_item_date=self._earliest_item_date,
                )
            except RoleError as exc:
                err_code = (
                    "eval.holdout_exposed" if exc.code == "role.exposed" else "eval.holdout_invalid"
                )
                raise HoldoutError(str(exc), code=err_code) from exc
            role_label_val = issued.label
            exposure_label = issued.label

        seq = prior_queries
        ledger.query(
            self._holdout_ref,
            decision=f"holdout-guard:{self._holdout_digest}:{seq}:{cfg}",
            n_items=self._holdout_ref.n,
            kind="selection",
            unseal=f"holdout-guard-eval:{cfg}",
        )

        verdict: GateDecision
        passed: bool | None
        if self._require_power and not self._power.powered:
            verdict = "inconclusive"
            passed = None
        else:
            fb = gate_feedback(
                score,
                self._threshold,
                higher_is_better=self._higher_is_better,
                inconclusive_band=self._inconclusive_band,
            )
            verdict = fb.decision
            passed = True if verdict == "pass" else (False if verdict == "fail" else None)

        query_index = len(self._history)
        nonce = secrets.token_hex(16)
        score_digest = canonical_digest(
            [_SCORE_SEAL_VERSION, nonce, score, cfg, self._holdout_digest]
        )
        ledger_head = ledger.head
        receipt_parts: list[Any] = [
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
        if artifact_digest is not None or reservation_id is not None:
            receipt_parts.append(artifact_digest)
            receipt_parts.append(reservation_id)
        receipt_digest = canonical_digest(receipt_parts)

        reset = _ALLOW_HOLDOUT_SEAL.set(_HOLDOUT_SEAL_TOKEN)
        try:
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
                artifact_digest=artifact_digest,
            )
            object.__setattr__(decision, "_panel_name", self._holdout_ref.name)
            receipt = HoldoutReceipt(
                query_index=query_index,
                decision=decision,
                score_digest=score_digest,
                ledger_head=ledger_head,
                role_label=role_label_val,
                panel_name=self._holdout_ref.name,
                audit_mode=audit,
            )
        finally:
            _ALLOW_HOLDOUT_SEAL.reset(reset)
        return decision, receipt, prior_queries + 1

    def _ledger_query_counts_for(self, ledger: ExposureLedger) -> tuple[int, int, tuple[str, ...]]:
        unseal_prefix = "holdout-guard-eval:"
        holdout_panels: set[str] = {
            ev["ref"]["name"]
            for ev in ledger.to_json()["events"]
            if ev["op"] == "register" and ev["ref"]["role"] == "holdout"
        }
        holdout_label_anchors = {
            (lab.panel, lab.queries_total) for lab in ledger.labels() if lab.role == "holdout"
        }
        own_queries = 0
        ext_items: set[str] = set()
        ext_decisions: set[str] = set()
        for q_idx, q in enumerate(ledger.queries):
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

    def reserve(self, config_digest: str) -> str:
        """Phase 1 of two-phase holdout evaluation: reserve one query slot for ``config_digest``
        without exposing holdout items or burning the durable query budget.

        Cross-process safe when ``ledger_target`` is a file path: acquires an exclusive file
        lock, refreshes live ledger state, refuses if any item is exposed or if
        ``queries_used + pending_reservations >= max_queries``, and returns ``reservation_id``.
        """
        cfg = _check_nonempty_str(config_digest, "config_digest")
        with self._lock:
            p = self._file_target_path()
            if p is not None:
                res_path = _reservations_path(p)
                with _holdout_flock(p):
                    self._sync_ledger_readonly()
                    own_q, ext_items, ext_decs = self._ledger_query_counts_for(self._ledger)
                    prior_queries = max(
                        self._queries_used, own_q, len(self._ledger.labels(self._holdout_ref))
                    )
                    if ext_items > 0:
                        raise HoldoutError(
                            f"holdout panel {self._holdout_ref.name!r} is tainted: "
                            f"{ext_items} of {self._holdout_ref.n} item(s) were previously "
                            f"exposed to decisions {ext_decs!r}",
                            code="eval.holdout_exposed",
                        )
                    entries = _load_reservations_file(res_path)
                    pending = self._pending_count_from(entries)
                    if prior_queries + pending >= self._max_queries:
                        raise HoldoutError(
                            f"holdout query budget ({self._max_queries}) for "
                            f"{self._holdout_ref.name!r} has no free slots "
                            f"({prior_queries} used, {pending} reserved)",
                            code="eval.holdout_exposed",
                            hint="commit or abort_uninspected an existing reservation before "
                            "reserving another slot",
                        )
                    res_id = f"res-{secrets.token_hex(12)}"
                    entries[res_id] = {
                        "reservation_id": res_id,
                        "holdout_digest": self._holdout_digest,
                        "panel_name": self._holdout_ref.name,
                        "config_digest": cfg,
                        "status": "reserved",
                        "reason": None,
                        "artifact_digest": None,
                        "receipt_digest": None,
                    }
                    _save_reservations_file(res_path, entries)
                    self._reservations[res_id] = dict(entries[res_id])
                    return res_id

            self._sync_ledger_readonly()
            own_q, ext_items, ext_decs = self._ledger_query_counts_for(self._ledger)
            prior_queries = max(
                self._queries_used, own_q, len(self._ledger.labels(self._holdout_ref))
            )
            if ext_items > 0:
                raise HoldoutError(
                    f"holdout panel {self._holdout_ref.name!r} is tainted: "
                    f"{ext_items} of {self._holdout_ref.n} item(s) were previously "
                    f"exposed to decisions {ext_decs!r}",
                    code="eval.holdout_exposed",
                )
            pending = self._pending_count_from(self._reservations)
            if prior_queries + pending >= self._max_queries:
                raise HoldoutError(
                    f"holdout query budget ({self._max_queries}) for "
                    f"{self._holdout_ref.name!r} has no free slots "
                    f"({prior_queries} used, {pending} reserved)",
                    code="eval.holdout_exposed",
                )
            res_id = f"res-{secrets.token_hex(12)}"
            self._reservations[res_id] = {
                "reservation_id": res_id,
                "holdout_digest": self._holdout_digest,
                "panel_name": self._holdout_ref.name,
                "config_digest": cfg,
                "status": "reserved",
                "reason": None,
                "artifact_digest": None,
                "receipt_digest": None,
            }
            return res_id

    def abort_uninspected(self, reservation_id: str, reason: str) -> None:
        """Abort an active uninspected reservation (e.g. pre-scoring OOM or worker crash)
        without burning the holdout query budget or exposing any holdout items."""
        rid = _check_nonempty_str(reservation_id, "reservation_id")
        why = _check_nonempty_str(reason, "reason")
        with self._lock:
            p = self._file_target_path()
            if p is not None:
                res_path = _reservations_path(p)
                with _holdout_flock(p):
                    entries = _load_reservations_file(res_path)
                    rec = entries.get(rid)
                    if rec is None or rec.get("holdout_digest") != self._holdout_digest:
                        raise HoldoutError(
                            f"unknown holdout reservation {rid!r}",
                            code="eval.holdout_reservation_unknown",
                        )
                    if rec.get("status") != "reserved":
                        raise HoldoutError(
                            f"holdout reservation {rid!r} is already {rec.get('status')!r} and "
                            "cannot be aborted",
                            code="eval.holdout_reservation_state",
                        )
                    rec["status"] = "aborted"
                    rec["reason"] = why
                    entries[rid] = rec
                    _save_reservations_file(res_path, entries)
                    self._reservations[rid] = dict(rec)
                    return

            rec = self._reservations.get(rid)
            if rec is None or rec.get("holdout_digest") != self._holdout_digest:
                raise HoldoutError(
                    f"unknown holdout reservation {rid!r}",
                    code="eval.holdout_reservation_unknown",
                )
            if rec.get("status") != "reserved":
                raise HoldoutError(
                    f"holdout reservation {rid!r} is already {rec.get('status')!r} and "
                    "cannot be aborted",
                    code="eval.holdout_reservation_state",
                )
            rec["status"] = "aborted"
            rec["reason"] = why

    def commit_reservation(
        self,
        reservation_id: str,
        score: float,
        *,
        artifact_digest: str | None = None,
        audit: bool = False,
    ) -> HoldoutDecision:
        """Phase 2 of two-phase holdout evaluation: atomically consume the reserved query slot
        via file/store-locked ledger persistence and return a decision-only
        :class:`HoldoutDecision`."""
        rid = _check_nonempty_str(reservation_id, "reservation_id")
        s = _check_finite_float(score, "score")
        checked_art = (
            None
            if artifact_digest is None
            else _check_nonempty_str(artifact_digest, "artifact_digest")
        )
        if not isinstance(audit, bool):
            raise HoldoutError("audit must be a bool", code="eval.holdout_invalid")

        with self._lock:
            p = self._file_target_path()
            if p is not None:
                res_path = _reservations_path(p)
                with _holdout_flock(p):
                    entries = _load_reservations_file(res_path)
                    rec = entries.get(rid)
                    if rec is None or rec.get("holdout_digest") != self._holdout_digest:
                        raise HoldoutError(
                            f"unknown holdout reservation {rid!r}",
                            code="eval.holdout_reservation_unknown",
                        )
                    if rec.get("status") != "reserved":
                        raise HoldoutError(
                            f"holdout reservation {rid!r} is already {rec.get('status')!r} and "
                            "cannot be committed",
                            code="eval.holdout_reservation_state",
                        )
                    cfg = str(rec["config_digest"])
                    if not p.exists():
                        try:
                            self._ledger.save(p)
                        except RoleError as exc:
                            raise HoldoutError(
                                str(exc), code="eval.holdout_invalid_ledger"
                            ) from exc
                    anchor = self._ledger._anchor
                    latest = self._ledger._latest
                    try:
                        with ExposureLedger.locked(p, digest=anchor, latest=latest) as live_ledger:
                            if self._holdout_ref.name not in live_ledger._panels:
                                try:
                                    live_ledger.register(self._holdout_ref, self._item_ids)
                                except RoleError as exc:
                                    raise HoldoutError(
                                        str(exc), code="eval.holdout_mismatch"
                                    ) from exc
                            decision, receipt, next_q = self._prepare_decision_on_ledger(
                                ledger=live_ledger,
                                score=s,
                                cfg=cfg,
                                audit=audit,
                                artifact_digest=checked_art,
                                reservation_id=rid,
                            )
                            committed_ledger = live_ledger
                    except RoleError as exc:
                        raise HoldoutError(str(exc), code="eval.holdout_invalid_ledger") from exc
                    rec["status"] = "committed"
                    rec["artifact_digest"] = checked_art
                    rec["receipt_digest"] = decision.receipt_digest
                    entries[rid] = rec
                    _save_reservations_file(res_path, entries)
                    self._ledger = committed_ledger
                    self._history.append(receipt)
                    self._queries_used = next_q
                    self._reservations[rid] = dict(rec)
                    return decision

            rec = self._reservations.get(rid)
            if rec is None or rec.get("holdout_digest") != self._holdout_digest:
                raise HoldoutError(
                    f"unknown holdout reservation {rid!r}",
                    code="eval.holdout_reservation_unknown",
                )
            if rec.get("status") != "reserved":
                raise HoldoutError(
                    f"holdout reservation {rid!r} is already {rec.get('status')!r} and "
                    "cannot be committed",
                    code="eval.holdout_reservation_state",
                )
            cfg = str(rec["config_digest"])
            if self._ledger_target is not None and _is_store(self._ledger_target):
                anchor = self._ledger._anchor
                latest = self._ledger._latest
                try:
                    with ExposureLedger.locked(
                        self._ledger_target, digest=anchor, latest=latest
                    ) as live_ledger:
                        if self._holdout_ref.name not in live_ledger._panels:
                            try:
                                live_ledger.register(self._holdout_ref, self._item_ids)
                            except RoleError as exc:
                                raise HoldoutError(str(exc), code="eval.holdout_mismatch") from exc
                        decision, receipt, next_q = self._prepare_decision_on_ledger(
                            ledger=live_ledger,
                            score=s,
                            cfg=cfg,
                            audit=audit,
                            artifact_digest=checked_art,
                            reservation_id=rid,
                        )
                        committed_ledger = live_ledger
                except RoleError as exc:
                    raise HoldoutError(str(exc), code="eval.holdout_invalid_ledger") from exc
                self._ledger = committed_ledger
                self._history.append(receipt)
                self._queries_used = next_q
            else:
                decision, receipt, next_q = self._prepare_decision_on_ledger(
                    ledger=self._ledger,
                    score=s,
                    cfg=cfg,
                    audit=audit,
                    artifact_digest=checked_art,
                    reservation_id=rid,
                )
                self._history.append(receipt)
                self._queries_used = next_q
            rec["status"] = "committed"
            rec["artifact_digest"] = checked_art
            rec["receipt_digest"] = decision.receipt_digest
            return decision

    def evaluate(
        self,
        score: float,
        *,
        config_digest: str,
        artifact_digest: str | None = None,
        audit: bool = False,
    ) -> HoldoutDecision:
        """Evaluate ``score`` against the pre-registered threshold and return a decision-only
        :class:`HoldoutDecision`.

        Checks :class:`arah.meter.ExposureLedger` BEFORE issuing any verdict:
        - Refuses (``HoldoutError("eval.holdout_exposed")``) if any holdout item was previously
          exposed to a decision (``selection``, ``tuning``, ``design``, ``calibration``) or if
          the holdout query budget is exhausted (unless ``audit=True``, which marks
          ``exposure_label="reused-tainted"``).
        - For file-backed and ``Store``-backed guards, acquires exclusive cross-process locks
          and validates live ledger + pending reservations atomically before persisting and
          updating in-memory state.
        - Respects donor exposure via :meth:`ExposureLedger.label`: defaults to ``unknown``
          (yielding ``fresh-to-author`` or ``session-unverified``, never ``held-out``).
        """
        s = _check_finite_float(score, "score")
        cfg = _check_nonempty_str(config_digest, "config_digest")
        checked_art = (
            None
            if artifact_digest is None
            else _check_nonempty_str(artifact_digest, "artifact_digest")
        )
        if not isinstance(audit, bool):
            raise HoldoutError("audit must be a bool", code="eval.holdout_invalid")

        with self._lock:
            p = self._file_target_path()
            if p is not None:
                res_path = _reservations_path(p)
                with _holdout_flock(p):
                    entries = _load_reservations_file(res_path) if res_path.exists() else {}
                    pending = self._pending_count_from(entries)
                    if p.exists():
                        anchor = self._ledger._anchor
                        latest = self._ledger._latest
                        try:
                            with ExposureLedger.locked(
                                p, digest=anchor, latest=latest
                            ) as live_ledger:
                                if self._holdout_ref.name not in live_ledger._panels:
                                    try:
                                        live_ledger.register(self._holdout_ref, self._item_ids)
                                    except RoleError as exc:
                                        raise HoldoutError(
                                            str(exc), code="eval.holdout_mismatch"
                                        ) from exc
                                decision, receipt, next_q = self._prepare_decision_on_ledger(
                                    ledger=live_ledger,
                                    score=s,
                                    cfg=cfg,
                                    audit=audit,
                                    artifact_digest=checked_art,
                                    reservation_id=None,
                                    pending_reservations=pending,
                                )
                                committed_ledger = live_ledger
                        except RoleError as exc:
                            raise HoldoutError(
                                str(exc), code="eval.holdout_invalid_ledger"
                            ) from exc
                        self._ledger = committed_ledger
                        self._history.append(receipt)
                        self._queries_used = next_q
                        return decision

                    # New file target that does not exist on disk yet: preserve provenance and
                    # prepare on a cloned ledger so a failed save(p) leaves self._ledger,
                    # _history, and _queries_used completely untouched.
                    pending_total = max(pending, self._pending_count_from(self._reservations))
                    working_ledger = _clone_exposure_ledger(self._ledger)
                    decision, receipt, next_q = self._prepare_decision_on_ledger(
                        ledger=working_ledger,
                        score=s,
                        cfg=cfg,
                        audit=audit,
                        artifact_digest=checked_art,
                        reservation_id=None,
                        pending_reservations=pending_total,
                    )
                    try:
                        working_ledger.save(p)
                    except RoleError as exc:
                        raise HoldoutError(str(exc), code="eval.holdout_invalid_ledger") from exc
                    self._ledger = working_ledger
                    self._history.append(receipt)
                    self._queries_used = next_q
                    return decision

            if self._ledger_target is not None and _is_store(self._ledger_target):
                anchor = self._ledger._anchor
                latest = self._ledger._latest
                pending = self._pending_count_from(self._reservations)
                try:
                    with ExposureLedger.locked(
                        self._ledger_target, digest=anchor, latest=latest
                    ) as live_ledger:
                        if self._holdout_ref.name not in live_ledger._panels:
                            try:
                                live_ledger.register(self._holdout_ref, self._item_ids)
                            except RoleError as exc:
                                raise HoldoutError(str(exc), code="eval.holdout_mismatch") from exc
                        decision, receipt, next_q = self._prepare_decision_on_ledger(
                            ledger=live_ledger,
                            score=s,
                            cfg=cfg,
                            audit=audit,
                            artifact_digest=checked_art,
                            reservation_id=None,
                            pending_reservations=pending,
                        )
                        committed_ledger = live_ledger
                except RoleError as exc:
                    raise HoldoutError(str(exc), code="eval.holdout_invalid_ledger") from exc
                self._ledger = committed_ledger
                self._history.append(receipt)
                self._queries_used = next_q
                return decision

            pending = self._pending_count_from(self._reservations)
            decision, receipt, next_q = self._prepare_decision_on_ledger(
                ledger=self._ledger,
                score=s,
                cfg=cfg,
                audit=audit,
                artifact_digest=checked_art,
                reservation_id=None,
                pending_reservations=pending,
            )
            self._history.append(receipt)
            self._queries_used = next_q
            return decision


# --- LadderGate (Adaptive Leaderboard Overfitting Barriers) ------------------------------


@dataclass(frozen=True)
class LadderStepResult:
    """Result of one submission to :class:`LadderGate`."""

    submission_index: int
    improved: bool
    public_reported_best: float
    updates_used: int
    max_updates: int
    remaining_updates: int
    budget_exhausted: bool
    config_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "budget_exhausted": self.budget_exhausted,
            "config_digest": self.config_digest,
            "improved": self.improved,
            "max_updates": self.max_updates,
            "public_reported_best": self.public_reported_best,
            "remaining_updates": self.remaining_updates,
            "submission_index": self.submission_index,
            "updates_used": self.updates_used,
        }


@dataclass(frozen=True)
class LadderDiagnostics:
    """Exact adaptive leaderboard barrier diagnostics for :class:`LadderGate`.

    Tracks:
    - Step-threshold budget ``k <= floor(B / eta)``,
    - Adaptive probing candidate ceiling ``M_max = exp(n_pub * eps^2 / (2 * sigma^2))``,
    - Irreducible public-private shake-up variance floor
      ``sigma^2 * (1 / n_pub + 1 / n_priv) >= 4 * sigma^2 / (n_pub + n_priv)``.
    """

    score_range: float
    step_size: float
    max_updates: int
    updates_used: int
    n_submissions: int
    n_public: int
    n_private: int | None
    sigma: float
    epsilon: float
    log_max_candidates: float
    max_candidates: float
    shakeup_variance_floor: float
    shakeup_harmonic_floor: float | None
    shakeup_std_floor: float
    adaptive_budget_exceeded: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "adaptive_budget_exceeded": self.adaptive_budget_exceeded,
            "epsilon": self.epsilon,
            "log_max_candidates": (
                self.log_max_candidates if math.isfinite(self.log_max_candidates) else None
            ),
            "max_candidates": self.max_candidates if math.isfinite(self.max_candidates) else None,
            "max_updates": self.max_updates,
            "n_private": self.n_private,
            "n_public": self.n_public,
            "n_submissions": self.n_submissions,
            "score_range": self.score_range,
            "shakeup_harmonic_floor": self.shakeup_harmonic_floor,
            "shakeup_std_floor": self.shakeup_std_floor,
            "shakeup_variance_floor": self.shakeup_variance_floor,
            "sigma": self.sigma,
            "step_size": self.step_size,
            "updates_used": self.updates_used,
        }


class LadderGate:
    """Blum-Hardt step-threshold Ladder gate with exact adaptive leaderboard barrier tracking.

    Only updates the reported best score when a submission beats the current best by at least
    ``step_size`` (``eta``), bounding total adaptive information leakage to ``k <= floor(B/eta)``
    updates while tracking the adaptive candidate ceiling
    ``M_max = exp(n_public * epsilon^2 / (2 * sigma^2))`` and the irreducible public-private
    shake-up variance floor ``sigma^2 * (1 / n_public + 1 / n_private) >= 4 * sigma^2 /
    (n_public + n_private)``.
    """

    def __init__(
        self,
        *,
        baseline_score: float = 0.0,
        score_range: float = 1.0,
        step_size: float = 0.05,
        n_public: int,
        sigma: float,
        epsilon: float = 0.05,
        n_private: int | None = None,
        higher_is_better: bool = True,
        enforce_budget: bool = True,
    ) -> None:
        self._current_best = _check_finite_float(baseline_score, "baseline_score")
        self._score_range = _check_finite_float(score_range, "score_range")
        if self._score_range <= 0.0:
            raise HoldoutError(
                f"score_range must be > 0, got {self._score_range!r}",
                code="eval.holdout_invalid",
            )
        self._step_size = _check_finite_float(step_size, "step_size")
        if self._step_size <= 0.0:
            raise HoldoutError(
                f"step_size must be > 0, got {self._step_size!r}",
                code="eval.holdout_invalid",
            )
        self._n_public = _check_int(n_public, "n_public")
        if self._n_public < 1:
            raise HoldoutError(
                f"n_public must be >= 1, got {self._n_public!r}",
                code="eval.holdout_invalid",
            )
        n_pub_f = _int_to_finite_float(self._n_public, "n_public")
        n_priv_f: float | None = None
        if n_private is not None:
            checked_priv = _check_int(n_private, "n_private")
            if checked_priv < 1:
                raise HoldoutError(
                    f"n_private must be >= 1, got {checked_priv!r}",
                    code="eval.holdout_invalid",
                )
            n_priv_f = _int_to_finite_float(checked_priv, "n_private")
            self._n_private: int | None = checked_priv
        else:
            self._n_private = None
        self._sigma = _check_finite_float(sigma, "sigma")
        if self._sigma < 0.0:
            raise HoldoutError(
                f"sigma must be >= 0, got {self._sigma!r}",
                code="eval.holdout_invalid",
            )
        self._epsilon = _check_finite_float(epsilon, "epsilon")
        if self._epsilon <= 0.0:
            raise HoldoutError(
                f"epsilon must be > 0, got {self._epsilon!r}",
                code="eval.holdout_invalid",
            )
        if not isinstance(higher_is_better, bool):
            raise HoldoutError("higher_is_better must be a bool", code="eval.holdout_invalid")
        if not isinstance(enforce_budget, bool):
            raise HoldoutError("enforce_budget must be a bool", code="eval.holdout_invalid")
        self._higher_is_better = higher_is_better
        self._enforce_budget = enforce_budget

        # Exact rational floor(score_range / step_size) without +1e-12 over-rounding
        self._max_updates = int(Fraction(str(self._score_range)) // Fraction(str(self._step_size)))

        if self._sigma == 0.0:
            self._log_max_candidates = math.inf
            self._max_candidates = math.inf
            self._shakeup_var = 0.0
            self._shakeup_harm: float | None = 0.0 if n_priv_f is not None else None
            self._shakeup_std = 0.0
        else:
            # Compute epsilon / sigma before squaring to prevent 0/0 underflow or premature overflow
            ratio_es = self._epsilon / self._sigma
            if not math.isfinite(ratio_es):
                self._log_max_candidates = math.inf
                self._max_candidates = math.inf
            else:
                scaled_es = math.sqrt(0.5 * n_pub_f) * ratio_es
                log_m = scaled_es * scaled_es
                self._log_max_candidates = log_m if math.isfinite(log_m) else math.inf
                self._max_candidates = (
                    math.inf
                    if (
                        not math.isfinite(self._log_max_candidates)
                        or self._log_max_candidates > 709.0
                    )
                    else math.exp(self._log_max_candidates)
                )

            if n_priv_f is not None:
                denom_pp = n_pub_f + n_priv_f
                if not math.isfinite(denom_pp):
                    raise HoldoutError(
                        "n_public + n_private overflows float64",
                        code="eval.holdout_invalid",
                    )
                s_pub = self._sigma / math.sqrt(n_pub_f)
                s_priv = self._sigma / math.sqrt(n_priv_f)
                shake_std = math.hypot(s_pub, s_priv)
                shake_var = shake_std * shake_std
                harm_root = 2.0 * (self._sigma / math.sqrt(denom_pp))
                shake_harm = harm_root * harm_root
                if not all(math.isfinite(v) for v in (shake_std, shake_var, shake_harm)):
                    raise HoldoutError(
                        "LadderGate shakeup variance overflows float64",
                        code="eval.holdout_invalid",
                    )
                self._shakeup_std = 0.0 if shake_std == 0.0 else shake_std
                self._shakeup_var = 0.0 if shake_var == 0.0 else shake_var
                self._shakeup_harm = 0.0 if shake_harm == 0.0 else shake_harm
            else:
                shake_std = self._sigma / math.sqrt(n_pub_f)
                shake_var = shake_std * shake_std
                if not (math.isfinite(shake_std) and math.isfinite(shake_var)):
                    raise HoldoutError(
                        "LadderGate shakeup variance overflows float64",
                        code="eval.holdout_invalid",
                    )
                self._shakeup_std = 0.0 if shake_std == 0.0 else shake_std
                self._shakeup_var = 0.0 if shake_var == 0.0 else shake_var
                self._shakeup_harm = None

        self._updates_used = 0
        self._n_submissions = 0
        self._history: list[LadderStepResult] = []
        self._lock = threading.RLock()

    @property
    def max_updates(self) -> int:
        """Step-threshold update ceiling ``floor(B / eta)``."""
        return self._max_updates

    @property
    def updates_used(self) -> int:
        """Number of step-threshold updates accepted so far (``k <= floor(B / eta)``)."""
        with self._lock:
            return self._updates_used

    @property
    def remaining_updates(self) -> int:
        """Remaining step-threshold update budget."""
        with self._lock:
            return max(0, self._max_updates - self._updates_used)

    @property
    def current_best(self) -> float:
        """Current ladder-reported public best score."""
        with self._lock:
            return self._current_best

    @property
    def n_submissions(self) -> int:
        """Total submissions evaluated by this gate."""
        with self._lock:
            return self._n_submissions

    @property
    def max_candidates(self) -> float:
        """Adaptive probing candidate ceiling ``M_max = exp(n_pub * eps^2 / (2 * sigma^2))``."""
        return self._max_candidates

    @property
    def log_max_candidates(self) -> float:
        """Log adaptive candidate ceiling ``n_pub * eps^2 / (2 * sigma^2)``."""
        return self._log_max_candidates

    @property
    def shakeup_variance_floor(self) -> float:
        """Irreducible public-private shake-up variance floor."""
        return self._shakeup_var

    @property
    def shakeup_harmonic_floor(self) -> float | None:
        """Universal lower bound ``4 * sigma^2 / (n_pub + n_priv)`` when ``n_private`` is set."""
        return self._shakeup_harm

    @property
    def shakeup_std_floor(self) -> float:
        """Irreducible public-private shake-up standard deviation floor."""
        return self._shakeup_std

    @property
    def history(self) -> tuple[LadderStepResult, ...]:
        """Immutable submission history."""
        with self._lock:
            return tuple(self._history)

    def submit(self, score: float, *, config_digest: str = "submission") -> LadderStepResult:
        """Submit ``score`` to the Ladder mechanism.

        Updates ``current_best`` ONLY if ``score`` beats ``current_best`` by at least
        ``step_size`` (``eta``). Raises ``HoldoutError(code="eval.ladder_budget_exhausted")``
        when ``enforce_budget=True`` and an update would exceed ``floor(B / eta)``.
        """
        s = _check_finite_float(score, "score")
        cfg = _check_nonempty_str(config_digest, "config_digest")
        with self._lock:
            margin = (
                (s - self._current_best) if self._higher_is_better else (self._current_best - s)
            )
            qualifies = margin > 0.0 and margin >= self._step_size * (1.0 - 1e-12)
            if qualifies and self._updates_used >= self._max_updates:
                if self._enforce_budget:
                    raise HoldoutError(
                        f"LadderGate step-threshold budget exhausted "
                        f"({self._updates_used}/{self._max_updates} updates used for "
                        f"B={self._score_range:g}, eta={self._step_size:g})",
                        code="eval.ladder_budget_exhausted",
                        hint="stop adaptive leaderboard probing and run a fresh sealed holdout",
                    )
                qualifies = False

            self._n_submissions += 1
            if qualifies:
                self._current_best = s
                self._updates_used += 1

            res = LadderStepResult(
                submission_index=self._n_submissions,
                improved=qualifies,
                public_reported_best=self._current_best,
                updates_used=self._updates_used,
                max_updates=self._max_updates,
                remaining_updates=max(0, self._max_updates - self._updates_used),
                budget_exhausted=self._updates_used >= self._max_updates,
                config_digest=cfg,
            )
            self._history.append(res)
            return res

    def diagnostics(self) -> LadderDiagnostics:
        """Return exact barrier diagnostics for current submission & update state."""
        with self._lock:
            exceeded = (
                math.isfinite(self._log_max_candidates)
                and self._n_submissions > 0
                and math.log(float(self._n_submissions)) > self._log_max_candidates
            )
            return LadderDiagnostics(
                score_range=self._score_range,
                step_size=self._step_size,
                max_updates=self._max_updates,
                updates_used=self._updates_used,
                n_submissions=self._n_submissions,
                n_public=self._n_public,
                n_private=self._n_private,
                sigma=self._sigma,
                epsilon=self._epsilon,
                log_max_candidates=self._log_max_candidates,
                max_candidates=self._max_candidates,
                shakeup_variance_floor=self._shakeup_var,
                shakeup_harmonic_floor=self._shakeup_harm,
                shakeup_std_floor=self._shakeup_std,
                adaptive_budget_exceeded=exceeded,
            )


# --- Renyi Differential Privacy Composition Audit ----------------------------------------


_RDP_VERSION = "arah-renyi-dp-audit-v1"
_LOG_MAX_F64 = math.log(sys.float_info.max)
_MIN_RENYI_ALPHA = math.nextafter(1.0, math.inf)
_RDP_SUBSAMPLED_ALPHAS: tuple[int, ...] = (
    *range(2, 65),
    *range(66, 129, 2),
    *range(132, 257, 4),
    *range(272, 513, 16),
    *range(544, 1025, 32),
)


def _log1p_exp(t: float) -> float:
    """Compute ``ln(1 + exp(t))`` overflow- and underflow-safely."""
    if t > 35.0:
        return t
    if t < -745.0:
        return 0.0
    return math.log1p(math.exp(t))


def _rdp_gaussian_full_bbg(b_coeff: float, log_inv_delta: float) -> tuple[float, float]:
    """Return exact ``(optimal_alpha_bbg, epsilon_bbg)`` for full-batch Gaussian RDP ``B * alpha``.

    Uses exact first-order optimality ``g'(alpha) = B - (L - ln(alpha)) / (alpha - 1)^2 = 0``
    solved via strictly monotone bisection in ``t = ln(alpha - 1)``.
    """
    log_b = math.log(b_coeff)
    log_l = math.log(log_inv_delta)
    t_mironov = 0.5 * (log_l - log_b)
    # Upper bound where L - ln(1 + exp(t)) == 0 is t_cap = ln(exp(L) - 1)
    t_cap = log_inv_delta if log_inv_delta > 40.0 else math.log(math.expm1(log_inv_delta))
    t_hi = min(t_mironov, t_cap)

    def _deriv(t: float) -> float:
        numer = log_inv_delta - _log1p_exp(t)
        if numer <= 0.0:
            return b_coeff
        log_frac = math.log(numer) - 2.0 * t
        if log_frac > 709.0:
            return -math.inf
        return b_coeff - math.exp(log_frac)

    t_lo = t_hi - 1.0
    step = 1.0
    while _deriv(t_lo) > 0.0 and t_lo > -700.0:
        step *= 2.0
        t_lo = max(-700.0, t_lo - step)

    lo, hi = t_lo, t_hi
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if _deriv(mid) <= 0.0:
            lo = mid
        else:
            hi = mid

    t_opt = 0.5 * (lo + hi)
    # alpha = 1 + exp(t_opt)
    exp_t = math.exp(t_opt) if t_opt < 709.0 else math.inf
    alpha_bbg = 1.0 + exp_t if math.isfinite(exp_t) else math.inf
    log_alpha = _log1p_exp(t_opt)
    # g(alpha) = B * alpha + (L - ln(alpha)) / (alpha - 1) + (t_opt - ln(alpha))
    if math.isfinite(exp_t) and exp_t > 0.0:
        term_b = b_coeff * alpha_bbg
        term_l = (log_inv_delta - log_alpha) * math.exp(-t_opt)
        term_log = t_opt - log_alpha
        eps_bbg = term_b + term_l + term_log
    else:
        eps_bbg = b_coeff + 2.0 * math.sqrt(b_coeff * log_inv_delta)

    if not math.isfinite(alpha_bbg):
        alpha_bbg = 1.0 + math.sqrt(log_inv_delta / b_coeff)
    alpha_bbg = max(_MIN_RENYI_ALPHA, alpha_bbg)
    return alpha_bbg, max(0.0, eps_bbg)


def _poisson_subsampled_gaussian_log_rdp_step(alpha_int: int, q: float, sigma_eff: float) -> float:
    """Exact log single-step Poisson-subsampled Gaussian RDP at integer order ``alpha_int >= 2``.

    Uses the all-positive binomial-excess identity:
    ``M(a) = 1 + sum_{k=2}^{a} C(a, k) (1 - q)^{a - k} q^k expm1(k(k-1)/(2*sigma^2))``
    to eliminate catastrophic cancellation and float64 underflow across extreme ``q`` and ``sigma``.
    """
    if sigma_eff <= 0.0 or not math.isfinite(sigma_eff):
        return math.inf
    log_sigma_eff = math.log(sigma_eff)
    log_2 = math.log(2.0)
    log_full_step = math.log(float(alpha_int)) - log_2 - 2.0 * log_sigma_eff
    if q >= 1.0:
        return log_full_step

    log_q = math.log(q)
    log_1mq = math.log1p(-q)
    lg_a = math.lgamma(float(alpha_int + 1))

    log_terms: list[float] = []
    for k in range(2, alpha_int + 1):
        log_binom = lg_a - math.lgamma(float(k + 1)) - math.lgamma(float(alpha_int - k + 1))
        log_prob = (
            log_binom
            + float(k) * log_q
            + (0.0 if k == alpha_int else float(alpha_int - k) * log_1mq)
        )
        log_quad = math.log(float(k * (k - 1))) - log_2 - 2.0 * log_sigma_eff
        if log_quad > _LOG_MAX_F64:
            return math.inf
        if log_quad > 3.6:
            try:
                q_val = math.exp(log_quad)
            except OverflowError:
                return math.inf
            if not math.isfinite(q_val):
                return math.inf
            log_expm1_q = q_val
        elif log_quad < -36.0:
            log_expm1_q = log_quad
        else:
            log_expm1_q = math.log(math.expm1(math.exp(log_quad)))
        log_terms.append(log_prob + log_expm1_q)

    m_log = max(log_terms)
    if not math.isfinite(m_log):
        return math.inf
    sum_exp = math.fsum(math.exp(t - m_log) for t in log_terms if (t - m_log) > -745.0)
    log_excess = m_log + math.log(sum_exp)
    if not math.isfinite(log_excess):
        return math.inf

    log_am1 = math.log(float(alpha_int - 1))
    if log_excess > 36.0:
        log_rdp_1 = math.log(log_excess) - log_am1
    elif log_excess < -36.0:
        log_rdp_1 = log_excess - log_am1
    else:
        log_mgf = math.log1p(math.exp(log_excess))
        log_rdp_1 = math.log(log_mgf) - log_am1

    return min(log_rdp_1, log_full_step)


def _poisson_subsampled_gaussian_rdp_step(alpha_int: int, q: float, sigma_eff: float) -> float:
    """Exact single-step Poisson-subsampled Gaussian RDP at integer order ``alpha_int >= 2``."""
    log_rdp_1 = _poisson_subsampled_gaussian_log_rdp_step(alpha_int, q, sigma_eff)
    if not math.isfinite(log_rdp_1):
        return math.inf if log_rdp_1 > 0.0 else 0.0
    if log_rdp_1 > _LOG_MAX_F64:
        return math.inf
    if log_rdp_1 < -745.0:
        return 0.0
    try:
        return math.exp(log_rdp_1)
    except OverflowError:
        return math.inf


def _eval_subsampled_dp(
    sigma_eff: float,
    num_steps: int,
    q: float,
    log_inv_delta: float,
) -> tuple[float, float, float, float]:
    """Return ``(opt_alpha_mironov, eps_mironov, opt_alpha_bbg, eps_bbg)`` for ``q < 1``."""
    if sigma_eff <= 0.0 or not math.isfinite(sigma_eff):
        return 1.5, math.inf, 1.5, math.inf

    log_t = math.log(num_steps)
    # Start from exact continuous full-batch ceiling (covers alpha in (1, 2) cleanly)
    log_b_full = log_t - math.log(2.0) - 2.0 * math.log(sigma_eff)
    if log_b_full > 709.0:
        best_a_mir = 1.5
        best_eps_mir = math.inf
        best_a_bbg = 1.5
        best_eps_bbg = math.inf
    elif log_b_full < -745.0:
        half_log_bl = 0.5 * (log_b_full + math.log(log_inv_delta))
        if half_log_bl < -745.0:
            best_a_mir = 2.0
            best_eps_mir = 0.0
            best_a_bbg = 2.0
            best_eps_bbg = 0.0
        else:
            half_log_ratio = 0.5 * (math.log(log_inv_delta) - log_b_full)
            best_a_mir = (
                sys.float_info.max
                if half_log_ratio > 709.0
                else max(_MIN_RENYI_ALPHA, 1.0 + math.exp(half_log_ratio))
            )
            best_eps_mir = 2.0 * math.exp(half_log_bl)
            best_a_bbg = best_a_mir
            best_eps_bbg = best_eps_mir
    else:
        b_full = math.exp(log_b_full)
        if b_full <= 0.0:
            best_a_mir = 2.0
            best_eps_mir = 0.0
            best_a_bbg = 2.0
            best_eps_bbg = 0.0
        else:
            log_ratio_f = math.log(log_inv_delta) - log_b_full
            if log_ratio_f > 2.0 * 709.0:
                best_a_mir = sys.float_info.max
            else:
                best_a_mir = max(_MIN_RENYI_ALPHA, 1.0 + math.exp(0.5 * log_ratio_f))
            sqrt_bl = math.exp(0.5 * (log_b_full + math.log(log_inv_delta)))
            best_eps_mir = b_full + 2.0 * sqrt_bl
            best_a_bbg, best_eps_bbg = _rdp_gaussian_full_bbg(b_full, log_inv_delta)

    for a_int in _RDP_SUBSAMPLED_ALPHAS:
        log_rdp_1 = _poisson_subsampled_gaussian_log_rdp_step(a_int, q, sigma_eff)
        if not math.isfinite(log_rdp_1):
            if log_rdp_1 < 0.0:
                rdp_t = 0.0
            else:
                continue
        else:
            log_rdp_t = log_t + log_rdp_1
            if log_rdp_t > _LOG_MAX_F64:
                continue
            if log_rdp_t < -745.0:
                rdp_t = 0.0
            else:
                try:
                    rdp_t = math.exp(log_rdp_t)
                except OverflowError:
                    continue
        am1 = float(a_int - 1)
        a_f = float(a_int)
        eps_m = rdp_t + log_inv_delta / am1
        if eps_m < best_eps_mir:
            best_eps_mir = eps_m
            best_a_mir = a_f
        eps_b = max(
            0.0,
            rdp_t + (log_inv_delta - math.log(a_f)) / am1 + math.log1p(-1.0 / a_f),
        )
        if eps_b < best_eps_bbg:
            best_eps_bbg = eps_b
            best_a_bbg = a_f

    best_eps_bbg = max(0.0, min(best_eps_mir, best_eps_bbg))
    best_a_mir = max(_MIN_RENYI_ALPHA, best_a_mir)
    best_a_bbg = max(_MIN_RENYI_ALPHA, best_a_bbg)
    return best_a_mir, best_eps_mir, best_a_bbg, best_eps_bbg


@dataclass(frozen=True)
class RenyiDPAuditResult:
    """Exact Gaussian-mechanism Renyi Differential Privacy (RDP) T-fold composition audit."""

    noise_multiplier: float
    num_steps: int
    target_delta: float
    target_epsilon: float | None
    sampling_rate: float
    sensitivity: float
    rdp_coefficient_b: float
    optimal_alpha: float
    optimal_alpha_bbg: float
    epsilon_mironov: float
    epsilon_tight_bbg: float
    privacy_budget_satisfied: bool | None
    min_variance_floor: float
    min_noise_multiplier_floor: float
    digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "epsilon_mironov": self.epsilon_mironov,
            "epsilon_tight_bbg": self.epsilon_tight_bbg,
            "min_noise_multiplier_floor": self.min_noise_multiplier_floor,
            "min_variance_floor": self.min_variance_floor,
            "noise_multiplier": self.noise_multiplier,
            "num_steps": self.num_steps,
            "optimal_alpha": self.optimal_alpha,
            "optimal_alpha_bbg": self.optimal_alpha_bbg,
            "privacy_budget_satisfied": self.privacy_budget_satisfied,
            "rdp_coefficient_b": self.rdp_coefficient_b,
            "sampling_rate": self.sampling_rate,
            "sensitivity": self.sensitivity,
            "target_delta": self.target_delta,
            "target_epsilon": self.target_epsilon,
        }


def renyi_dp_composition_audit(
    noise_multiplier: float,
    num_steps: int,
    target_delta: float,
    *,
    target_epsilon: float | None = None,
    sampling_rate: float = 1.0,
    sensitivity: float = 1.0,
) -> RenyiDPAuditResult:
    """Audit T-fold adaptive composition of the Gaussian mechanism via Renyi Differential Privacy.

    Computes:
    * Full-batch RDP coefficient ``B = T * sensitivity^2 / (2 * noise_multiplier^2)``,
      analytical optimal Renyi order ``alpha* = 1 + sqrt(ln(1 / delta) / B)``, exact Mironov
      (2017) conversion ``eps_Mironov = B + 2 * sqrt(B * ln(1 / delta))``, and strictly tighter
      Balle-Barthe-Gaboardi (2020) conversion ``eps_BBG <= eps_Mironov``.
    * When ``sampling_rate < 1.0``, evaluates exact log-MGF Poisson-subsampled Gaussian RDP
      across integer Renyi orders and reports effective subsampled scale ``q^2 * B``.
    * Exact privacy-utility noise variance floor ``sigma_min^2`` required to satisfy
      ``target_epsilon`` (or the achieved ``eps_Mironov`` when ``target_epsilon`` is omitted).
    """
    sigma = _check_finite_float(noise_multiplier, "noise_multiplier")
    if sigma <= 0.0:
        raise HoldoutError(
            f"noise_multiplier must be > 0, got {sigma!r}", code="eval.holdout_invalid"
        )
    steps = _check_int(num_steps, "num_steps")
    if steps < 1:
        raise HoldoutError(f"num_steps must be >= 1, got {steps!r}", code="eval.holdout_invalid")
    steps_f = _int_to_finite_float(steps, "num_steps")

    delta = _check_finite_float(target_delta, "target_delta")
    if not (0.0 < delta < 1.0):
        raise HoldoutError(
            f"target_delta must lie strictly in (0, 1), got {delta!r}",
            code="eval.holdout_invalid",
        )

    eps_target: float | None = None
    if target_epsilon is not None:
        eps_target = _check_finite_float(target_epsilon, "target_epsilon")
        if eps_target <= 0.0:
            raise HoldoutError(
                f"target_epsilon must be > 0 when provided, got {eps_target!r}",
                code="eval.holdout_invalid",
            )

    q = _check_finite_float(sampling_rate, "sampling_rate")
    if not (0.0 < q <= 1.0):
        raise HoldoutError(
            f"sampling_rate must lie in (0, 1], got {q!r}", code="eval.holdout_invalid"
        )

    sens = _check_finite_float(sensitivity, "sensitivity")
    if sens <= 0.0:
        raise HoldoutError(f"sensitivity must be > 0, got {sens!r}", code="eval.holdout_invalid")

    log_inv_delta = -math.log1p(delta - 1.0) if delta > 0.5 else -math.log(delta)
    log_sigma_eff = math.log(sigma) - math.log(sens)
    if log_sigma_eff > 709.0 or log_sigma_eff < -709.0:
        raise HoldoutError(
            "noise_multiplier / sensitivity exceeds float64 dynamic range",
            code="eval.holdout_invalid",
        )
    sigma_eff = math.exp(log_sigma_eff)

    log_b_raw = math.log(steps_f) + 2.0 * (math.log(q) - log_sigma_eff) - math.log(2.0)
    if log_b_raw > 709.0:
        raise HoldoutError("RDP coefficient B overflows float64", code="eval.holdout_invalid")
    b_coeff = 0.0 if log_b_raw < -745.0 else math.exp(log_b_raw)

    if q == 1.0:
        if b_coeff <= 0.0:
            raise HoldoutError(
                "RDP coefficient B underflowed to 0 in float64", code="eval.holdout_invalid"
            )
        log_ratio = math.log(log_inv_delta) - log_b_raw
        sqrt_l_over_b = math.exp(0.5 * log_ratio)
        opt_alpha = max(_MIN_RENYI_ALPHA, 1.0 + sqrt_l_over_b)
        sqrt_b_l = math.exp(0.5 * (log_b_raw + math.log(log_inv_delta)))
        eps_mironov = b_coeff + 2.0 * sqrt_b_l
        opt_alpha_bbg, eps_bbg = _rdp_gaussian_full_bbg(b_coeff, log_inv_delta)
        opt_alpha_bbg = max(_MIN_RENYI_ALPHA, opt_alpha_bbg)
        eps_bbg = max(0.0, min(eps_mironov, eps_bbg))

        # Exact closed-form privacy-utility floor inversion:
        # B + 2*sqrt(B*L) = eps_ref -> sqrt(B_max) = eps_ref / (sqrt(eps_ref + L) + sqrt(L))
        eps_ref = eps_mironov if eps_target is None else eps_target
        if eps_ref > 1e150:
            sqrt_b_max = math.sqrt(eps_ref)
        else:
            sqrt_b_max = eps_ref / (math.sqrt(eps_ref + log_inv_delta) + math.sqrt(log_inv_delta))
        if not (math.isfinite(sqrt_b_max) and sqrt_b_max > 0.0):
            raise HoldoutError(
                "privacy-utility noise floor overflowed float64", code="eval.holdout_invalid"
            )
        log_sigma_min = (
            math.log(sens) + 0.5 * (math.log(steps_f) - math.log(2.0)) - math.log(sqrt_b_max)
        )
        if log_sigma_min > 354.0:
            raise HoldoutError("min_variance_floor overflows float64", code="eval.holdout_invalid")
        sigma_min = math.exp(log_sigma_min)
        var_min = sigma_min * sigma_min
    else:
        opt_alpha, eps_mironov, opt_alpha_bbg, eps_bbg = _eval_subsampled_dp(
            sigma_eff, steps, q, log_inv_delta
        )
        if not (math.isfinite(eps_mironov) and math.isfinite(eps_bbg)):
            raise HoldoutError(
                "subsampled RDP bound overflowed float64", code="eval.holdout_invalid"
            )
        eps_ref = eps_mironov if eps_target is None else eps_target
        if eps_target is None:
            sigma_min = sigma
        else:
            # Monotone bisection in log(sigma_eff) for exact subsampled Mironov floor
            lo_ls = log_sigma_eff
            hi_ls = log_sigma_eff
            if eps_mironov > eps_ref:
                step_ls = 1.0
                while _eval_subsampled_dp(math.exp(hi_ls), steps, q, log_inv_delta)[1] > eps_ref:
                    if hi_ls >= 700.0:
                        raise HoldoutError(
                            "subsampled min_variance_floor overflows float64",
                            code="eval.holdout_invalid",
                        )
                    lo_ls = hi_ls
                    hi_ls = min(700.0, hi_ls + step_ls)
                    step_ls *= 2.0
            else:
                step_ls = 1.0
                while _eval_subsampled_dp(math.exp(lo_ls), steps, q, log_inv_delta)[1] < eps_ref:
                    hi_ls = lo_ls
                    lo_ls = max(-360.0, lo_ls - step_ls)
                    step_ls *= 2.0
                    if lo_ls <= -360.0:
                        break
            for _ in range(70):
                mid_ls = 0.5 * (lo_ls + hi_ls)
                if mid_ls in (lo_ls, hi_ls):
                    break
                mid_eps = _eval_subsampled_dp(math.exp(mid_ls), steps, q, log_inv_delta)[1]
                if mid_eps > eps_ref:
                    lo_ls = mid_ls
                else:
                    hi_ls = mid_ls
            log_sigma_min = math.log(sens) + 0.5 * (lo_ls + hi_ls)
            if log_sigma_min > 354.0:
                raise HoldoutError(
                    "subsampled min_variance_floor overflows float64",
                    code="eval.holdout_invalid",
                )
            sigma_min = 0.0 if log_sigma_min < -745.0 else math.exp(log_sigma_min)
        var_min = sigma_min * sigma_min

    opt_alpha = max(_MIN_RENYI_ALPHA, opt_alpha)
    opt_alpha_bbg = max(_MIN_RENYI_ALPHA, opt_alpha_bbg)

    if not all(
        math.isfinite(x)
        for x in (b_coeff, opt_alpha, opt_alpha_bbg, eps_mironov, eps_bbg, sigma_min, var_min)
    ):
        raise HoldoutError("Renyi DP audit results overflowed float64", code="eval.holdout_invalid")

    satisfied: bool | None = (
        None if eps_target is None else (eps_mironov <= eps_target + 1e-12 * max(1.0, eps_target))
    )

    clean_b = 0.0 if b_coeff == 0.0 else b_coeff
    clean_oa = 0.0 if opt_alpha == 0.0 else opt_alpha
    clean_ob = 0.0 if opt_alpha_bbg == 0.0 else opt_alpha_bbg
    clean_em = 0.0 if eps_mironov == 0.0 else eps_mironov
    clean_eb = 0.0 if eps_bbg == 0.0 else eps_bbg
    clean_sm = 0.0 if sigma_min == 0.0 else sigma_min
    clean_vm = 0.0 if var_min == 0.0 else var_min

    payload: dict[str, Any] = {
        "epsilon_mironov": clean_em,
        "epsilon_tight_bbg": clean_eb,
        "min_noise_multiplier_floor": clean_sm,
        "min_variance_floor": clean_vm,
        "noise_multiplier": sigma,
        "num_steps": steps,
        "optimal_alpha": clean_oa,
        "optimal_alpha_bbg": clean_ob,
        "privacy_budget_satisfied": satisfied,
        "rdp_coefficient_b": clean_b,
        "sampling_rate": q,
        "sensitivity": sens,
        "target_delta": delta,
        "target_epsilon": eps_target,
        "version": _RDP_VERSION,
    }
    digest = canonical_digest(payload)

    return RenyiDPAuditResult(
        noise_multiplier=sigma,
        num_steps=steps,
        target_delta=delta,
        target_epsilon=eps_target,
        sampling_rate=q,
        sensitivity=sens,
        rdp_coefficient_b=clean_b,
        optimal_alpha=clean_oa,
        optimal_alpha_bbg=clean_ob,
        epsilon_mironov=clean_em,
        epsilon_tight_bbg=clean_eb,
        privacy_budget_satisfied=satisfied,
        min_variance_floor=clean_vm,
        min_noise_multiplier_floor=clean_sm,
        digest=digest,
    )
