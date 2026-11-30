"""Per-tensor and per-overlay diff between two commits in an arah store.

* Identical subtrees and identical tree entries (record id, kind, shape, dtype, aliases,
  requires_grad) are skipped without parsing their records.
* Adjacent commits (``b``'s first parent is ``a``) read the stored ``Changes`` parts
  together with the tree diff (for schema and metadata-only ``TreeEntry`` changes)
  without materializing any tensor or parsing any recipe (recomputing ``alarm.fires(stats)``
  from the stored :class:`~arah.edit.stats.DeltaStats` when a custom
  :class:`~arah.edit.stats.AlarmPolicy` is given).
* Distant commits (with ``values=True``) validate every unpinned recipe's evaluation budget
  and the aggregate operation cap before evaluating anything, then materialize one tensor
  pair at a time under a single :func:`arah._fpenv.exact_fp` guard, verifying every tensor's
  shape, dtype and ``value_digest`` (pinned values come from :meth:`Store.get_tensor` with
  ``verify=True`` without rebuilding).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch

from arah import checkpoint, tensor_id
from arah._canonical import canonical_dumps
from arah._fpenv import exact_fp
from arah.edit.stats import AlarmPolicy, DeltaStats, delta_stats
from arah.errors import ArahError, BudgetError, CheckpointBudgetError, StoreCorruptError
from arah.history.log import (
    _check_pos_int,
    _check_store,
    _fit_max_chars,
    _fmt_float,
    _invalid,
    _load_changes_parts,
    _sanitize_line,
)
from arah.recipe import EvalBudget, Recipe
from arah.store.objects import Commit, RecordObject, TensorChange, TreeEntry
from arah.store.repo import Store

__all__ = ["Diff", "TensorDiff", "diff"]

DiffStatus = Literal["added", "removed", "modified", "record_only", "unchanged"]
_STATUSES: tuple[str, ...] = ("added", "removed", "modified", "record_only", "unchanged")


# --------------------------------------------------------------------------- data types


@dataclass(frozen=True)
class TensorDiff:
    """Difference of one tensor between two commits.

    * ``name``: full dotted tensor name;
    * ``status``: ``added``, ``removed``, ``modified``, ``record_only`` or ``unchanged``;
    * ``kind_shape_dtype_changed``: True if kind, shape, or dtype changed;
    * ``overlays``: ``(kept, added, removed)`` overlay counts by canonical-identity prefix
      on the same base and spec (matching :func:`arah.edit.transaction._overlay_counts`);
    * ``stats``: :class:`~arah.edit.stats.DeltaStats` when ``values=True``, ``status`` is
      ``modified`` and shape/dtype match; else ``None``;
    * ``alarm``: whether the diff alarm fired.
    """

    name: str
    status: DiffStatus
    kind_shape_dtype_changed: bool
    overlays: tuple[int, int, int]
    stats: DeltaStats | None
    alarm: bool

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            raise _invalid(
                f"TensorDiff.name must be a non-empty str, got {self.name!r:.80}", "name"
            )
        if type(self.status) is not str or self.status not in _STATUSES:
            raise _invalid(
                f"TensorDiff.status must be one of {list(_STATUSES)}, got {self.status!r:.40}",
                "status",
            )
        if type(self.kind_shape_dtype_changed) is not bool:
            raise _invalid(
                f"TensorDiff.kind_shape_dtype_changed must be a bool, got "
                f"{type(self.kind_shape_dtype_changed).__name__}",
                "kind_shape_dtype_changed",
            )
        if (
            type(self.overlays) is not tuple
            or len(self.overlays) != 3
            or any(type(v) is not int or v < 0 for v in self.overlays)
        ):
            raise _invalid(
                f"TensorDiff.overlays must be a 3-tuple of ints >= 0, got {self.overlays!r:.80}",
                "overlays",
            )
        if self.stats is not None and not isinstance(self.stats, DeltaStats):
            raise _invalid(
                f"TensorDiff.stats must be a DeltaStats or None, got {type(self.stats).__name__}",
                "stats",
            )
        if type(self.alarm) is not bool:
            raise _invalid(
                f"TensorDiff.alarm must be a bool, got {type(self.alarm).__name__}", "alarm"
            )
        if self.alarm and (self.status != "modified" or self.stats is None):
            raise _invalid(
                "TensorDiff.alarm can be True only for a 'modified' tensor with DeltaStats",
                "alarm",
            )


@dataclass(frozen=True)
class Diff:
    """Difference between resolved commits ``a`` and ``b``."""

    a: str
    b: str
    tensors: tuple[TensorDiff, ...]

    def __post_init__(self) -> None:
        if type(self.a) is not str or not self.a:
            raise _invalid(f"Diff.a must be a non-empty str, got {self.a!r:.80}", "a")
        if type(self.b) is not str or not self.b:
            raise _invalid(f"Diff.b must be a non-empty str, got {self.b!r:.80}", "b")
        if type(self.tensors) is not tuple or any(
            not isinstance(td, TensorDiff) for td in self.tensors
        ):
            raise _invalid("Diff.tensors must be a tuple of TensorDiff", "tensors")

    def summary(self, max_chars: int = 4000) -> str:
        """Return a bounded, deterministic text summary of this diff (<= ``max_chars``)."""
        cap = _check_pos_int(max_chars, "max_chars")
        a_id = _sanitize_line(self.a)[:12]
        b_id = _sanitize_line(self.b)[:12]
        if not self.tensors:
            return _fit_max_chars(f"diff {a_id}..{b_id} (no changes)", cap)

        counts = {s: 0 for s in _STATUSES}
        alarms = 0
        for td in self.tensors:
            counts[td.status] += 1
            if td.alarm:
                alarms += 1
        header = (
            f"diff {a_id}..{b_id} ({len(self.tensors)} tensors: "
            f"added={counts['added']} removed={counts['removed']} "
            f"modified={counts['modified']} record_only={counts['record_only']} "
            f"alarms={alarms})"
        )
        if len(header) >= cap:
            return _fit_max_chars(header, cap)

        out_lines = [header]
        used = len(header)
        total = len(self.tensors)
        shown = 0
        for idx, td in enumerate(self.tensors):
            line = _format_tensor_diff(td)
            remaining_after = total - (idx + 1)
            tail = f"  ...(+{remaining_after})" if remaining_after > 0 else ""
            reserve = (1 + len(tail)) if tail else 0
            if used + 1 + len(line) + reserve > cap:
                break
            out_lines.append(line)
            used += 1 + len(line)
            shown += 1

        omitted = total - shown
        if omitted > 0:
            tail = f"  ...(+{omitted})"
            if used + 1 + len(tail) <= cap:
                out_lines.append(tail)
            else:
                return _fit_max_chars("\n".join(out_lines) + "\n" + tail, cap)
        return "\n".join(out_lines)


def _format_tensor_diff(td: TensorDiff) -> str:
    parts = [f"  {_sanitize_line(td.name)}: {td.status}"]
    if td.kind_shape_dtype_changed:
        parts.append("[schema changed]")
    if td.stats is not None:
        st = td.stats
        parts.append(
            f"changed={st.changed}/{st.numel} "
            f"max|Δ|={_fmt_float(st.max_abs_delta)} old_rms={_fmt_float(st.old_rms)}"
        )
        if st.nonfinite_old or st.nonfinite_new or st.nonfinite_introduced:
            parts.append(
                f"nonfinite=(old={st.nonfinite_old}, new={st.nonfinite_new}, "
                f"intro={st.nonfinite_introduced})"
            )
    kept, added, removed = td.overlays
    if kept or added or removed:
        parts.append(f"overlays=(+{added}/-{removed}/={kept})")
    if td.alarm:
        parts.append("[ALARM]")
    return " ".join(parts)


# --------------------------------------------------------------------------- recipe JSON helpers


def _recipe_parts(ro: RecordObject) -> tuple[dict[str, Any], dict[str, Any], list[Any]]:
    """Extract ``(spec, base, overlays)`` from a stored :class:`RecordObject`'s recipe JSON."""
    rec = ro.record
    recipe = rec.get("recipe")
    if type(recipe) is not dict:
        raise StoreCorruptError(
            f"record {ro.oid}: recipe must be a JSON object",
            path=ro.oid,
            hint="the store object is damaged; run fsck",
        )
    spec = recipe.get("spec")
    base = recipe.get("base")
    overlays = recipe.get("overlays")
    if type(spec) is not dict or type(base) is not dict or type(overlays) is not list:
        raise StoreCorruptError(
            f"record {ro.oid}: recipe must hold spec, base objects and an overlays list",
            path=ro.oid,
            hint="the store object is damaged; run fsck",
        )
    return spec, base, overlays


def _overlay_counts_json(
    old_ro: RecordObject | None, new_ro: RecordObject | None
) -> tuple[int, int, int]:
    """``(kept, added, removed)`` overlay counts by canonical-identity prefix, matching
    :func:`arah.edit.transaction._overlay_counts` without loading imported blobs."""
    if new_ro is None:
        return (0, 0, 0)
    new_spec, new_base, new_ov = _recipe_parts(new_ro)
    if old_ro is None:
        return (0, len(new_ov), 0)
    old_spec, old_base, old_ov = _recipe_parts(old_ro)
    try:
        same_root = canonical_dumps(old_base) == canonical_dumps(new_base) and canonical_dumps(
            old_spec
        ) == canonical_dumps(new_spec)
    except ArahError as e:
        raise StoreCorruptError(
            f"cannot compare recipes {old_ro.oid} and {new_ro.oid}: {e}",
            path=new_ro.oid,
            hint="the store object is damaged; run fsck",
        ) from None
    if not same_root:
        return (0, len(new_ov), len(old_ov))
    kept = 0
    for a, b in zip(old_ov, new_ov, strict=False):
        try:
            equal = canonical_dumps(a) == canonical_dumps(b)
        except ArahError as e:
            raise StoreCorruptError(
                f"cannot compare overlays of {old_ro.oid} and {new_ro.oid}: {e}",
                path=new_ro.oid,
                hint="the store object is damaged; run fsck",
            ) from None
        if not equal:
            break
        kept += 1
    return (kept, len(new_ov) - kept, len(old_ov) - kept)


# --------------------------------------------------------------------------- tree diffing


def _collect_subtree(
    store: Store, prefix: str, tree_oid: str, *, side: Literal["a", "b"]
) -> list[tuple[str, TreeEntry | None, TreeEntry | None]]:
    out: list[tuple[str, TreeEntry | None, TreeEntry | None]] = []
    stack: list[tuple[str, str]] = [(prefix, tree_oid)]
    while stack:
        pfx, oid = stack.pop()
        for seg, v in store.tree(oid).entries.items():
            name = f"{pfx}{seg}"
            if isinstance(v, str):
                stack.append((f"{name}.", v))
            elif side == "a":
                out.append((name, v, None))
            else:
                out.append((name, None, v))
    return out


def _diff_trees(
    store: Store, tree_a: str, tree_b: str
) -> list[tuple[str, TreeEntry | None, TreeEntry | None]]:
    """Changed ``(name, entry_a, entry_b)`` pairs sorted by name. Identical subtrees and
    identical :class:`TreeEntry` objects are skipped without reading child trees or records."""
    if tree_a == tree_b:
        return []
    out: list[tuple[str, TreeEntry | None, TreeEntry | None]] = []
    stack: list[tuple[str, str, str]] = [("", tree_a, tree_b)]
    while stack:
        pfx, oid_a, oid_b = stack.pop()
        if oid_a == oid_b:
            continue
        ent_a = store.tree(oid_a).entries
        ent_b = store.tree(oid_b).entries
        for seg in sorted(set(ent_a) | set(ent_b)):
            va = ent_a.get(seg)
            vb = ent_b.get(seg)
            name = f"{pfx}{seg}"
            if va is None:
                assert vb is not None
                if isinstance(vb, str):
                    out.extend(_collect_subtree(store, f"{name}.", vb, side="b"))
                else:
                    out.append((name, None, vb))
            elif vb is None:
                if isinstance(va, str):
                    out.extend(_collect_subtree(store, f"{name}.", va, side="a"))
                else:
                    out.append((name, va, None))
            elif isinstance(va, str) and isinstance(vb, str):
                if va != vb:
                    stack.append((f"{name}.", va, vb))
            elif isinstance(va, TreeEntry) and isinstance(vb, TreeEntry):
                if va != vb:
                    out.append((name, va, vb))
            else:
                # A tensor replaced by a subtree or vice versa.
                if isinstance(va, str):
                    out.extend(_collect_subtree(store, f"{name}.", va, side="a"))
                else:
                    out.append((name, va, None))
                if isinstance(vb, str):
                    out.extend(_collect_subtree(store, f"{name}.", vb, side="b"))
                else:
                    out.append((name, None, vb))
    out.sort(key=lambda item: item[0])
    return out


# --------------------------------------------------------------------------- adjacent fast path


def _stats_from_change(tc: TensorChange) -> DeltaStats | None:
    if tc.changed is None:
        return None
    assert tc.max_abs_delta is not None
    assert tc.old_rms is not None
    assert tc.nonfinite_old is not None
    assert tc.nonfinite_new is not None
    assert tc.nonfinite_introduced is not None
    assert tc.changed_finite is not None
    return DeltaStats(
        numel=tc.numel,
        changed=tc.changed,
        max_abs_delta=tc.max_abs_delta,
        old_rms=tc.old_rms,
        nonfinite_old=tc.nonfinite_old,
        nonfinite_new=tc.nonfinite_new,
        nonfinite_introduced=tc.nonfinite_introduced,
        changed_finite=tc.changed_finite,
    )


def _diff_adjacent(
    store: Store,
    a_oid: str,
    b_oid: str,
    a_commit: Commit,
    b_commit: Commit,
    *,
    values: bool,
    alarm: AlarmPolicy | None,
) -> Diff:
    """Use ``b_commit``'s stored ``Changes`` parts and tree diff without materializing."""
    parts = _load_changes_parts(store, b_commit)
    tree_pairs = _diff_trees(store, a_commit.tree, b_commit.tree)
    tree_by_name = {name: (ea, eb) for name, ea, eb in tree_pairs}
    changes_by_name: dict[str, TensorChange] = {}
    for part in parts:
        changes_by_name.update(part.tensors)

    tensors: list[TensorDiff] = []
    for name, tc in changes_by_name.items():
        status: DiffStatus = "removed" if tc.change == "deleted" else tc.change
        overlays = (tc.overlays["kept"], tc.overlays["added"], tc.overlays["removed"])
        pair = tree_by_name.get(name)
        if pair is not None:
            ea, eb = pair
            if tc.change == "added" and (ea is not None or eb is None):
                raise StoreCorruptError(
                    f"commit {b_oid}: changes mark {name!r} as 'added' but tree diff disagrees",
                    path=b_oid,
                    hint="the store commit is inconsistent; run fsck",
                )
            if tc.change == "deleted" and (ea is None or eb is not None):
                raise StoreCorruptError(
                    f"commit {b_oid}: changes mark {name!r} as 'deleted' but tree diff disagrees",
                    path=b_oid,
                    hint="the store commit is inconsistent; run fsck",
                )
            if tc.change in ("modified", "record_only") and (ea is None or eb is None):
                raise StoreCorruptError(
                    f"commit {b_oid}: changes mark {name!r} as {tc.change!r} "
                    f"but tree diff disagrees",
                    path=b_oid,
                    hint="the store commit is inconsistent; run fsck",
                )
            if ea is not None and eb is not None:
                ksd_changed = ea.kind != eb.kind or ea.shape != eb.shape or ea.dtype != eb.dtype
                shape_dtype_same = ea.shape == eb.shape and ea.dtype == eb.dtype
                if not shape_dtype_same and (tc.change != "modified" or tc.changed is not None):
                    raise StoreCorruptError(
                        f"commit {b_oid}: changes for {name!r} disagree with tree "
                        f"shape/dtype change",
                        path=b_oid,
                        hint="the store commit is inconsistent; run fsck",
                    )
            else:
                ksd_changed = False
        else:
            ksd_changed = tc.change == "modified" and tc.changed is None

        if not values:
            tensors.append(TensorDiff(name, status, ksd_changed, overlays, None, False))
            continue
        stats = _stats_from_change(tc)
        if stats is None:
            fired = False
        elif alarm is None:
            fired = tc.alarm
        else:
            fired = alarm.fires(stats)
        tensors.append(TensorDiff(name, status, ksd_changed, overlays, stats, fired))

    for name, ea, eb in tree_pairs:
        if name in changes_by_name:
            continue
        if ea is not None and eb is not None and ea.record == eb.record:
            if ea.shape != eb.shape or ea.dtype != eb.dtype:
                raise StoreCorruptError(
                    f"commit {b_oid}: {name!r} shares record {ea.record} across different "
                    f"tree shape/dtype ({ea.shape} {ea.dtype} vs {eb.shape} {eb.dtype})",
                    path=b_oid,
                    hint="the store commit is inconsistent; run fsck",
                )
            ksd_changed = ea.kind != eb.kind or ea.shape != eb.shape or ea.dtype != eb.dtype
            ro = store.record(ea.record)
            _, _, ov_list = _recipe_parts(ro)
            tensors.append(
                TensorDiff(name, "record_only", ksd_changed, (len(ov_list), 0, 0), None, False)
            )
        else:
            raise StoreCorruptError(
                f"commit {b_oid}: changes omit tree modification for {name!r}",
                path=b_oid,
                hint="the store commit is inconsistent; run fsck",
            )

    tensors.sort(key=lambda td: td.name)
    return Diff(a_oid, b_oid, tuple(tensors))


# --------------------------------------------------------------------------- distant path


@dataclass
class _CompareWork:
    """One tensor pair scheduled for value comparison in a distant diff."""

    name: str
    entry_a: TreeEntry
    entry_b: TreeEntry
    ro_a: RecordObject
    ro_b: RecordObject
    ksd_changed: bool
    overlays: tuple[int, int, int]
    rec_a: Recipe | None
    rec_b: Recipe | None


def _check_diff_budgets(items: list[tuple[str, Recipe]], budget: EvalBudget | None) -> None:
    """Reuse :func:`arah.checkpoint._check_budgets` for per-recipe and aggregate caps,
    surfacing :class:`~arah.errors.BudgetError` (not ``CheckpointBudgetError``)."""
    if not items:
        return
    try:
        checkpoint._check_budgets(items, budget)
    except CheckpointBudgetError as e:
        hint = e.hint.replace("checkpoint", "diff") if e.hint else None
        raise BudgetError(e.args[0], code=e.code, path=e.path, hint=hint) from None


def _load_or_materialize(
    store: Store,
    entry: TreeEntry,
    ro: RecordObject,
    recipe: Recipe | None,
    budget: EvalBudget | None,
) -> torch.Tensor:
    expected_digest = ro.record["value_digest"]
    if ro.pin is not None:
        if ro.pin != expected_digest:
            raise StoreCorruptError(
                f"record {ro.oid}: pin {ro.pin} does not match recorded value_digest "
                f"{expected_digest}",
                path=ro.oid,
                hint="the store is damaged; run fsck",
            )
        t = store.get_tensor(ro.pin, verify=True)
    else:
        assert recipe is not None
        t = recipe.materialize(budget=budget)
    if tuple(t.shape) != entry.shape or tensor_id.dtype_name(t.dtype) != entry.dtype:
        raise StoreCorruptError(
            f"record {ro.oid}: tensor has {tuple(t.shape)} {tensor_id.dtype_name(t.dtype)} "
            f"but tree entry declares {entry.shape} {entry.dtype}",
            path=ro.oid,
            hint="the store is damaged; run fsck",
        )
    if ro.pin is None:
        actual_digest = tensor_id.digest(t)
        if actual_digest != expected_digest:
            raise StoreCorruptError(
                f"record {ro.oid}: materialized tensor digest {actual_digest} does not match "
                f"recorded value_digest {expected_digest}",
                path=ro.oid,
                hint="the store record is damaged or drifted; run fsck",
            )
    return t


def _diff_distant(
    store: Store,
    a_oid: str,
    b_oid: str,
    a_commit: Commit,
    b_commit: Commit,
    *,
    values: bool,
    budget: EvalBudget | None,
    alarm: AlarmPolicy | None,
) -> Diff:
    pairs = _diff_trees(store, a_commit.tree, b_commit.tree)
    if not pairs:
        return Diff(a_oid, b_oid, ())

    results: dict[str, TensorDiff] = {}
    work: list[_CompareWork] = []
    budget_items: list[tuple[str, Recipe]] = []
    cache = store.import_cache()

    for name, ea, eb in pairs:
        if ea is None:
            assert eb is not None
            ro_b = store.record(eb.record)
            ov = _overlay_counts_json(None, ro_b)
            results[name] = TensorDiff(name, "added", False, ov, None, False)
            continue
        if eb is None:
            results[name] = TensorDiff(name, "removed", False, (0, 0, 0), None, False)
            continue

        ksd_changed = ea.kind != eb.kind or ea.shape != eb.shape or ea.dtype != eb.dtype
        shape_dtype_same = ea.shape == eb.shape and ea.dtype == eb.dtype

        if ea.record == eb.record:
            # Same record oid, only tree entry metadata (e.g. requires_grad/aliases) changed.
            if not shape_dtype_same:
                raise StoreCorruptError(
                    f"record {ea.record}: shared across different tree shape/dtype for {name!r} "
                    f"({ea.shape} {ea.dtype} vs {eb.shape} {eb.dtype})",
                    path=ea.record,
                    hint="the store is damaged; run fsck",
                )
            ro = store.record(ea.record)
            _, _, ov_list = _recipe_parts(ro)
            results[name] = TensorDiff(
                name, "record_only", ksd_changed, (len(ov_list), 0, 0), None, False
            )
            continue

        ro_a = store.record(ea.record)
        ro_b = store.record(eb.record)
        ov = _overlay_counts_json(ro_a, ro_b)

        if not shape_dtype_same:
            results[name] = TensorDiff(name, "modified", True, ov, None, False)
            continue

        if not values:
            same_val = ro_a.record["value_digest"] == ro_b.record["value_digest"]
            status: DiffStatus = "record_only" if same_val else "modified"
            results[name] = TensorDiff(name, status, ksd_changed, ov, None, False)
            continue

        if ro_a.pin is not None and ro_a.pin == ro_b.pin:
            # Identical pinned blob: bit-identical value without reading or rebuilding.
            results[name] = TensorDiff(name, "record_only", ksd_changed, ov, None, False)
            continue

        rec_a: Recipe | None = None
        rec_b: Recipe | None = None
        if ro_a.pin is None:
            loaded_a = store.load_record(ea.record, cache)
            rec_a = loaded_a.recipe
            if rec_a.spec.shape != ea.shape or tensor_id.dtype_name(rec_a.spec.dtype) != ea.dtype:
                raise StoreCorruptError(
                    f"record {ea.record}: recipe spec is {rec_a.spec.shape} "
                    f"{tensor_id.dtype_name(rec_a.spec.dtype)} but tree entry declares "
                    f"{ea.shape} {ea.dtype}",
                    path=ea.record,
                    hint="the store is damaged; run fsck",
                )
            budget_items.append((f"diff[{name!r}].old", rec_a))
        if ro_b.pin is None:
            loaded_b = store.load_record(eb.record, cache)
            rec_b = loaded_b.recipe
            if rec_b.spec.shape != eb.shape or tensor_id.dtype_name(rec_b.spec.dtype) != eb.dtype:
                raise StoreCorruptError(
                    f"record {eb.record}: recipe spec is {rec_b.spec.shape} "
                    f"{tensor_id.dtype_name(rec_b.spec.dtype)} but tree entry declares "
                    f"{eb.shape} {eb.dtype}",
                    path=eb.record,
                    hint="the store is damaged; run fsck",
                )
            budget_items.append((f"diff[{name!r}].new", rec_b))
        work.append(_CompareWork(name, ea, eb, ro_a, ro_b, ksd_changed, ov, rec_a, rec_b))

    if work:
        _check_diff_budgets(budget_items, budget)
        policy = AlarmPolicy() if alarm is None else alarm
        has_user_code = any("user_code" in r.flags for _, r in budget_items)
        with exact_fp(user_code=has_user_code):
            for item in work:
                old_val = _load_or_materialize(store, item.entry_a, item.ro_a, item.rec_a, budget)
                new_val = _load_or_materialize(store, item.entry_b, item.ro_b, item.rec_b, budget)
                st = delta_stats(old_val, new_val)
                del old_val, new_val
                if st.changed == 0:
                    results[item.name] = TensorDiff(
                        item.name, "record_only", item.ksd_changed, item.overlays, None, False
                    )
                else:
                    fired = policy.fires(st)
                    results[item.name] = TensorDiff(
                        item.name, "modified", item.ksd_changed, item.overlays, st, fired
                    )

    ordered = tuple(results[name] for name, _, _ in pairs)
    return Diff(a_oid, b_oid, ordered)


# --------------------------------------------------------------------------- public entry


def diff(
    store: Store,
    a: str,
    b: str,
    *,
    values: bool = True,
    budget: EvalBudget | None = None,
    alarm: AlarmPolicy | None = None,
) -> Diff:
    """Compare commit ``a`` and commit ``b`` (resolved via :meth:`Store.resolve`).

    * ``values=True`` (the default) reports :class:`~arah.edit.stats.DeltaStats` and alarm
      flags for modified tensors of matching shape and dtype; ``values=False`` compares
      trees, records and overlays only without materializing or reading tensor blobs.
    * ``budget`` bounds recipe evaluation during a distant diff (all budgets and the
      aggregate cap are checked before any recipe is evaluated).
    * ``alarm`` overrides the :class:`~arah.edit.stats.AlarmPolicy` (on an adjacent commit,
      ``alarm.fires(stats)`` is recomputed from stored statistics without materializing).
    """
    s = _check_store(store)
    if type(values) is not bool:
        raise _invalid(f"values must be a bool, got {values!r:.40}", "values")
    if budget is not None and not isinstance(budget, EvalBudget):
        raise _invalid(
            f"budget must be an arah.recipe.EvalBudget or None, got {type(budget).__name__}",
            "budget",
        )
    if alarm is not None and not isinstance(alarm, AlarmPolicy):
        raise _invalid(
            f"alarm must be an arah.edit.stats.AlarmPolicy or None, got {type(alarm).__name__}",
            "alarm",
        )
    a_oid = s.resolve(a)
    b_oid = s.resolve(b)
    if a_oid == b_oid:
        return Diff(a_oid, b_oid, ())

    a_commit = s.commit(a_oid)
    b_commit = s.commit(b_oid)

    if b_commit.parents and b_commit.parents[0] == a_oid:
        return _diff_adjacent(s, a_oid, b_oid, a_commit, b_commit, values=values, alarm=alarm)

    if a_commit.tree == b_commit.tree:
        return Diff(a_oid, b_oid, ())

    return _diff_distant(
        s, a_oid, b_oid, a_commit, b_commit, values=values, budget=budget, alarm=alarm
    )
