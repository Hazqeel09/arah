"""Blame across commit history directly from stored record JSON.

:func:`blame` answers which overlay (or base construction) produced element ``index`` of a
tensor at revision ``rev``, the full ``blame_chain`` of overlays that contribute to its value
(matching :meth:`arah.recipe.Recipe.blame` and :meth:`arah.recipe.Recipe.blame_chain`), and
which commit introduced each one along the first-parent history.

It parses only ``spec``, overlay ``region`` and overlay ``op`` from stored
:class:`~arah.store.RecordObject` JSON: it never calls :meth:`~arah.recipe.Recipe.from_json`,
never reads tensor blobs, and never touches the ``@weight_function`` registry. Navigating
parent commits walks only the dotted path of ``name`` (O(depth) tree loads per commit) and
short-circuits whenever consecutive commits share a tree or record id.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from arah._canonical import canonical_dumps
from arah.errors import ArahError, StoreCorruptError, StoreError
from arah.recipe.recipe import FORMAT as RECIPE_FORMAT
from arah.recipe.recipe import OVERLAY_OPS
from arah.region import Region
from arah.store.objects import UNSUPPORTED_FORMAT, RecordObject, TreeEntry
from arah.store.repo import Store
from arah.tensor_id import TensorSpec, dtype_name

__all__ = ["HistoryBlame", "blame"]

_RECIPE_KEYS = frozenset({"format", "spec", "base", "why", "author", "overlays"})
_RECIPE_FORMAT_RE = re.compile(r"arah-recipe-v([1-9][0-9]{0,8})")
_OVERLAY_KEYS = frozenset(
    {
        "region",
        "construction",
        "why",
        "author",
        "op",
        "claims",
        "basis",
        "citation",
        "derivation",
    }
)


@dataclass(frozen=True)
class HistoryBlame:
    """Blame result for one element of one tensor across commit history.

    * ``name``: canonical tensor name in the commit tree (if :func:`blame` was called with
      a tied alias, this is the canonical name that owns the record);
    * ``index``: normalized non-negative coordinates, one per axis;
    * ``overlay_position``: 0-based position into ``recipe.overlays`` of the last overlay
      (of any op) that touched ``index``, or ``None`` if only the base wrote it;
    * ``overlay_json``: a fresh copy of that winning overlay's JSON dict, or ``None`` when
      ``overlay_position`` is ``None``;
    * ``introduced_by``: commit id (64-hex) that introduced the winning overlay, or the base
      when ``overlay_position`` is ``None``;
    * ``chain``: ``((pos, commit_oid), ...)`` for every overlay in
      :meth:`~arah.recipe.Recipe.blame_chain` order (the last ``set`` touching ``index``, if
      any, followed by every subsequent ``add``/``mul`` touching ``index``), each paired with
      the commit id that introduced it; empty when ``overlay_position`` is ``None``.
    """

    name: str
    index: tuple[int, ...]
    overlay_position: int | None
    overlay_json: dict[str, Any] | None
    introduced_by: str
    chain: tuple[tuple[int, str], ...]


def _invalid(message: str, path: str | None = None) -> StoreError:
    return StoreError(message, code="store.invalid", path=path)


def _corrupt(message: str, path: str | None = None) -> StoreCorruptError:
    return StoreCorruptError(
        message,
        path=path,
        hint="the store object is damaged or was not written by arah; run fsck",
    )


def _check_name(name: object) -> str:
    if (
        type(name) is not str
        or not name
        or not name.strip()
        or any(not seg for seg in name.split("."))
    ):
        raise _invalid(f"tensor name must be a non-empty dotted string, got {name!r:.80}", "name")
    return name


def _parse_raw_index(index: object) -> tuple[int, ...]:
    if isinstance(index, str | bytes | bytearray | memoryview) or not isinstance(index, Sequence):
        raise _invalid(f"index must be a sequence of ints, got {type(index).__name__}", "index")
    coords: list[int] = []
    for axis, v in enumerate(index):
        if isinstance(v, bool | np.bool_) or not isinstance(v, int | np.integer):
            raise _invalid(
                f"index axis {axis}: must be an int, got {type(v).__name__}",
                f"index[{axis}]",
            )
        coords.append(int(v))
    return tuple(coords)


def _normalize_index(raw: tuple[int, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    if len(raw) != len(shape):
        raise _invalid(
            f"index {raw!r} has {len(raw)} coordinates but the tensor has rank {len(shape)}",
            "index",
        )
    out: list[int] = []
    for axis, (i, d) in enumerate(zip(raw, shape, strict=True)):
        if not -d <= i < d:
            raise _invalid(
                f"index axis {axis}: {i} is out of range for dimension of size {d}",
                f"index[{axis}]",
            )
        out.append(i % d)
    return tuple(out)


def _lookup_entry(store: Store, tree_oid: str, name: str) -> TreeEntry | None:
    """Look up ``name`` in ``tree_oid`` in O(depth) tree loads."""
    parts = name.split(".")
    oid = tree_oid
    last = len(parts) - 1
    for i, seg in enumerate(parts):
        entry = store.tree(oid).entries.get(seg)
        if entry is None:
            return None
        if i == last:
            return entry if isinstance(entry, TreeEntry) else None
        if not isinstance(entry, str):
            return None
        oid = entry
    return None


def _find_alias_entry(store: Store, tree_oid: str, alias: str) -> tuple[str, TreeEntry] | None:
    """Iteratively search ``tree_oid`` for a tensor whose ``aliases`` contains ``alias``."""
    stack: list[tuple[str, str]] = [("", tree_oid)]
    while stack:
        prefix, oid = stack.pop()
        for seg, v in store.tree(oid).entries.items():
            full = f"{prefix}{seg}"
            if isinstance(v, str):
                stack.append((f"{full}.", v))
            elif alias in v.aliases:
                return full, v
    return None


def _lookup_parent_entry(
    store: Store,
    tree_oid: str,
    cur_name: str,
    cur_aliases: tuple[str, ...],
) -> tuple[str, TreeEntry] | None:
    """O(depth * (1 + |aliases|)) lookup in a parent commit: tries ``cur_name`` first, then
    each tied alias of the current entry in canonical order (independent of which alias the
    caller originally passed)."""
    entry = _lookup_entry(store, tree_oid, cur_name)
    if entry is not None:
        return cur_name, entry
    for alias in cur_aliases:
        entry = _lookup_entry(store, tree_oid, alias)
        if entry is not None:
            return alias, entry
    return None


def _extract_recipe_json(record_obj: RecordObject, record_oid: str) -> dict[str, Any]:
    """Return a fresh recipe JSON dict from ``record_obj`` without calling ``Recipe.from_json``."""
    rec = record_obj.record
    recipe = rec.get("recipe")
    if type(recipe) is not dict:
        raise _corrupt(
            f"record {record_oid}: recipe must be a JSON object, got {type(recipe).__name__}",
            record_oid,
        )
    fmt = recipe.get("format")
    if fmt != RECIPE_FORMAT:
        if type(fmt) is str and _RECIPE_FORMAT_RE.fullmatch(fmt):
            raise StoreError(
                f"record {record_oid}: recipe format {fmt!r} is newer than {RECIPE_FORMAT!r}",
                code=UNSUPPORTED_FORMAT,
                path=record_oid,
                hint="upgrade arah: the object was written by a newer version",
            )
        raise _corrupt(
            f"record {record_oid}: recipe.format must be {RECIPE_FORMAT!r}, got {fmt!r:.80}",
            record_oid,
        )
    if set(recipe) != _RECIPE_KEYS:
        raise _corrupt(
            f"record {record_oid}: recipe needs keys {sorted(_RECIPE_KEYS)}, "
            f"got {sorted(map(str, recipe))}",
            record_oid,
        )
    if type(recipe["overlays"]) is not list:
        raise _corrupt(
            f"record {record_oid}: recipe.overlays must be a list, "
            f"got {type(recipe['overlays']).__name__}",
            record_oid,
        )
    return recipe


def _parse_spec(
    recipe: dict[str, Any],
    expected_shape: tuple[int, ...],
    expected_dtype: str,
    record_oid: str,
) -> TensorSpec:
    try:
        spec = TensorSpec.from_json(recipe["spec"])
    except ArahError as e:
        raise _corrupt(f"record {record_oid}: invalid recipe spec: {e}", record_oid) from None
    if spec.shape != expected_shape:
        raise _corrupt(
            f"record {record_oid}: recipe spec shape {spec.shape} disagrees with tree entry "
            f"shape {expected_shape}",
            record_oid,
        )
    if dtype_name(spec.dtype) != expected_dtype:
        raise _corrupt(
            f"record {record_oid}: recipe spec dtype {dtype_name(spec.dtype)!r} disagrees with "
            f"tree entry dtype {expected_dtype!r}",
            record_oid,
        )
    return spec


def _parse_overlay_region_and_op(
    ov: object, pos: int, shape: tuple[int, ...], record_oid: str
) -> tuple[Region, str]:
    if type(ov) is not dict or set(ov) != _OVERLAY_KEYS:
        raise _corrupt(f"record {record_oid}: overlays[{pos}] is malformed", record_oid)
    op = ov["op"]
    if type(op) is not str or op not in OVERLAY_OPS:
        raise _corrupt(
            f"record {record_oid}: overlays[{pos}].op must be one of {list(OVERLAY_OPS)}, "
            f"got {op!r:.80}",
            record_oid,
        )
    try:
        region = Region.from_json(ov["region"])
        region.shape(shape)
    except ArahError as e:
        raise _corrupt(
            f"record {record_oid}: overlays[{pos}].region is invalid: {e}", record_oid
        ) from None
    return region, op


def blame(
    store: Store,
    name: str,
    index: Sequence[int],
    *,
    rev: str = "HEAD",
) -> HistoryBlame:
    """Blame element ``index`` of tensor ``name`` at revision ``rev`` across history.

    Resolves ``rev`` via :meth:`~arah.store.Store.resolve`, looks up ``name`` (or a tied
    alias of a tensor in the tree at ``rev``), determines the winning overlay and full
    ``blame_chain`` using the exact semantics of :meth:`~arah.recipe.Recipe.blame` and
    :meth:`~arah.recipe.Recipe.blame_chain`, and walks first parents iteratively to find the
    commit that introduced each overlay (or the base construction when no overlay touched
    ``index``).

    Never calls :meth:`~arah.recipe.Recipe.from_json`, never reads tensor blobs, and never
    consults the ``@weight_function`` registry.
    """
    if not isinstance(store, Store):
        raise _invalid(f"store must be a Store, got {type(store).__name__}", "store")
    name = _check_name(name)
    raw_index = _parse_raw_index(index)

    rev_oid = store.resolve(rev)
    head_commit = store.commit(rev_oid)

    canonical_name = name
    head_entry = _lookup_entry(store, head_commit.tree, name)
    if head_entry is None:
        alias_match = _find_alias_entry(store, head_commit.tree, name)
        if alias_match is None:
            raise StoreError(
                f"tensor {name!r} does not exist at revision {rev!r} ({rev_oid[:12]})",
                code="store.no_such_tensor",
                path=name,
            )
        canonical_name, head_entry = alias_match

    head_record_oid = head_entry.record
    target_recipe = _extract_recipe_json(store.record(head_record_oid), head_record_oid)
    spec = _parse_spec(target_recipe, head_entry.shape, head_entry.dtype, head_record_oid)
    norm_index = _normalize_index(raw_index, spec.shape)

    target_overlays: list[Any] = target_recipe["overlays"]
    chain_positions: list[int] = []
    for pos in range(len(target_overlays) - 1, -1, -1):
        region, op = _parse_overlay_region_and_op(
            target_overlays[pos], pos, spec.shape, head_record_oid
        )
        if region.contains(norm_index):
            chain_positions.append(pos)
            if op == "set":
                break
    chain_positions.reverse()

    cur_oid = rev_oid
    cur_commit = head_commit
    cur_name = canonical_name
    cur_aliases = head_entry.aliases
    cur_record_oid = head_record_oid
    seen: set[str] = {rev_oid}

    if not chain_positions:
        target_spec = canonical_dumps(target_recipe["spec"])
        target_base = canonical_dumps(target_recipe["base"])
        while cur_commit.parents:
            parent_oid = cur_commit.parents[0]
            if parent_oid in seen:
                raise _corrupt(f"commit history has a cycle at {parent_oid}", parent_oid)
            seen.add(parent_oid)
            parent_commit = store.commit(parent_oid)
            if parent_commit.tree == cur_commit.tree:
                cur_oid = parent_oid
                cur_commit = parent_commit
                continue
            found = _lookup_parent_entry(store, parent_commit.tree, cur_name, cur_aliases)
            if found is None:
                break
            parent_name, parent_entry = found
            if parent_entry.record == cur_record_oid:
                cur_oid = parent_oid
                cur_commit = parent_commit
                cur_name = parent_name
                cur_aliases = parent_entry.aliases
                continue
            parent_recipe = _extract_recipe_json(
                store.record(parent_entry.record), parent_entry.record
            )
            if (
                canonical_dumps(parent_recipe["spec"]) != target_spec
                or canonical_dumps(parent_recipe["base"]) != target_base
            ):
                break
            cur_oid = parent_oid
            cur_commit = parent_commit
            cur_name = parent_name
            cur_aliases = parent_entry.aliases
            cur_record_oid = parent_entry.record

        return HistoryBlame(
            name=canonical_name,
            index=norm_index,
            overlay_position=None,
            overlay_json=None,
            introduced_by=cur_oid,
            chain=(),
        )

    max_pos = chain_positions[-1]
    target_ov_canon = [canonical_dumps(ov) for ov in target_overlays[: max_pos + 1]]
    overlay_json: dict[str, Any] = copy.deepcopy(target_overlays[max_pos])

    introduced: dict[int, str] = {}
    remaining = len(chain_positions)

    while remaining > 0 and cur_commit.parents:
        parent_oid = cur_commit.parents[0]
        if parent_oid in seen:
            raise _corrupt(f"commit history has a cycle at {parent_oid}", parent_oid)
        seen.add(parent_oid)
        parent_commit = store.commit(parent_oid)
        if parent_commit.tree == cur_commit.tree:
            cur_oid = parent_oid
            cur_commit = parent_commit
            continue
        found = _lookup_parent_entry(store, parent_commit.tree, cur_name, cur_aliases)
        if found is None:
            break
        parent_name, parent_entry = found
        if parent_entry.record == cur_record_oid:
            cur_oid = parent_oid
            cur_commit = parent_commit
            cur_name = parent_name
            cur_aliases = parent_entry.aliases
            continue
        parent_recipe = _extract_recipe_json(store.record(parent_entry.record), parent_entry.record)
        parent_overlays = parent_recipe["overlays"]
        need = chain_positions[remaining - 1] + 1
        limit = min(len(parent_overlays), need)
        lcp = 0
        while lcp < limit and canonical_dumps(parent_overlays[lcp]) == target_ov_canon[lcp]:
            lcp += 1
        while remaining > 0 and chain_positions[remaining - 1] >= lcp:
            introduced[chain_positions[remaining - 1]] = cur_oid
            remaining -= 1
        if remaining == 0:
            break
        cur_oid = parent_oid
        cur_commit = parent_commit
        cur_name = parent_name
        cur_aliases = parent_entry.aliases
        cur_record_oid = parent_entry.record

    for k in range(remaining):
        introduced[chain_positions[k]] = cur_oid

    chain = tuple((pos, introduced[pos]) for pos in chain_positions)
    return HistoryBlame(
        name=canonical_name,
        index=norm_index,
        overlay_position=max_pos,
        overlay_json=overlay_json,
        introduced_by=introduced[max_pos],
        chain=chain,
    )
