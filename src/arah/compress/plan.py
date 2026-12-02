"""Declarative weight-compression plans over pinned :class:`~arah.donor.Donor` handles.

A :class:`CompressionPlan` assigns a :data:`~arah.compress.formats.TensorFormat` to each
active physical tensor of a donor, records explicit exclusions with required rationales,
supports targeted recipe overlays (for example keeping outlier rows exact via
:func:`~arah.donor.imported_lazy`), and embeds authored :class:`~arah.Module` submodules
that pass :func:`~arah.audit` and :func:`~arah.drift_report`.

Every rule is recorded declaratively (never storing Python code or callables) so
:attr:`CompressionPlan.config_digest` is deterministic and independent of object identity.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import torch

from arah import _io
from arah._canonical import canonical_digest, canonical_dumps
from arah.basis import Basis, check_text
from arah.checkpoint import _class_name
from arah.claims import Claim
from arah.compress.formats import (
    _COMPUTE_DTYPES,
    AliasOf,
    Cast,
    ComputeDtype,
    Drop,
    Int8Channel,
    Keep,
    TensorFormat,
    _check_format,
    _normalize_dtype_choice,
)
from arah.drift import drift_report
from arah.errors import ArahError, CanonicalFormError, CanonicalTypeError, CompressionError
from arah.module import (
    UNSPECIFIED_AUTHOR,
    Module,
    _groups,
    _unwrap,
    audit,
)
from arah.recipe import Construction, Overlay
from arah.recipe.recipe import OverlayOp
from arah.region import Region

if TYPE_CHECKING:
    from arah.donor._safetensors import TensorInfo
    from arah.donor.handle import AliasReport, Donor

__all__ = [
    "PLAN_FORMAT",
    "CompressionPlan",
    "PlanRule",
]

PLAN_FORMAT = "arah-compression-plan-v1"
"""Canonical format tag hashed into :attr:`CompressionPlan.config_digest`."""


def _plan_err(
    message: str,
    *,
    code: str = "compress.plan",
    path: str | None = None,
    hint: str | None = None,
) -> CompressionError:
    return CompressionError(message, code=code, path=path, hint=hint)


def _donor_types() -> tuple[type[Donor], type[AliasReport]]:
    """Import donor handle types lazily to avoid eager POSIX probes on module import."""
    from arah.donor.handle import AliasReport as _AliasReport
    from arah.donor.handle import Donor as _Donor

    return _Donor, _AliasReport


def _check_nonempty_text(value: object, what: str, *, path: str | None = None) -> str:
    if type(value) is not str:
        raise _plan_err(f"{what} must be a non-empty string, got {type(value).__name__}", path=path)
    if "\x00" in value:
        raise _plan_err(f"{what} must not contain NUL bytes", path=path)
    try:
        return check_text(value, what)
    except ArahError as exc:
        raise _plan_err(str(exc), path=path) from None


def _check_prefix_name(value: object, what: str) -> str:
    if type(value) is not str or "\x00" in value:
        raise _plan_err(
            f"{what} must be a string without NUL bytes, got {value!r}",
            path=what,
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise _plan_err(
            f"{what} contains a lone surrogate; must be valid UTF-8",
            path=what,
        ) from None
    return value


def _matches_prefix(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def _prefixes_collide(a: str, b: str) -> bool:
    return _matches_prefix(a, b) or _matches_prefix(b, a)


@dataclass(frozen=True, slots=True)
class PlanRule:
    """One recorded, code-free rule in a :class:`CompressionPlan`."""

    kind: Literal["dedup_exact", "name", "predicate"]
    target: str
    format: TensorFormat | None
    why: str
    matched: int

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "format": None if self.format is None else self.format.to_json(),
            "why": self.why,
            "matched": self.matched,
        }


@dataclass(frozen=True, slots=True)
class _AssignmentRecord:
    format: TensorFormat
    why: str
    rule_text: str | None = None


@dataclass(frozen=True, slots=True)
class _EmbeddedEntry:
    prefix: str
    module: Module
    model_class: str
    parameter_schema: dict[str, dict[str, Any]]
    records: dict[str, dict[str, Any]]


def _snapshot_embedded(module: Module, prefix: str) -> _EmbeddedEntry:
    """Validate and snapshot an embedded :class:`~arah.Module`."""
    unwrapped = _unwrap(module)
    if not isinstance(unwrapped, Module):
        raise _plan_err(
            f"embed() requires an arah.Module, got {type(module).__name__}",
            code="compress.embed",
            path=prefix,
            hint="subclass arah.Module and author every parameter and persistent buffer",
        )
    report = audit(unwrapped)
    if not report.ok:
        raise _plan_err(
            f"embedded module at {prefix!r} failed audit: "
            f"unauthored={list(report.unauthored)}, "
            f"unchecked_state={list(report.unchecked_state)}",
            code="compress.embed",
            path=prefix,
            hint="author every parameter and buffer before calling plan.embed()",
        )
    drifted = drift_report(unwrapped, full=True)
    if drifted:
        names = [f"{e.name} ({e.reason})" for e in drifted]
        raise _plan_err(
            f"embedded module at {prefix!r} has drifted tensors: {names}",
            code="compress.embed",
            path=prefix,
            hint="re-author or restore drifted tensors so drift_report(module, full=True) == []",
        )
    schema, groups = _io.model_schema(
        _groups(unwrapped),
        fail=lambda w, msg: _plan_err(f"{w}: {msg}", code="compress.embed", path=prefix),
    )
    recs: dict[str, dict[str, Any]] = {}
    for name, g in groups.items():
        if g.record is None:
            raise _plan_err(
                f"embedded module at {prefix!r}: tensor {name!r} has no WeightRecord",
                code="compress.embed",
                path=f"{prefix}.{name}",
            )
        recs[name] = g.record.to_json()
    return _EmbeddedEntry(
        prefix=prefix,
        module=unwrapped,
        model_class=_class_name(unwrapped),
        parameter_schema=schema,
        records=recs,
    )


def _embedded_snapshot_digest(entry: _EmbeddedEntry) -> str:
    """Canonical SHA-256 digest of an embedded module snapshot."""
    return canonical_digest(
        {
            "model_class": entry.model_class,
            "parameter_schema": entry.parameter_schema,
            "records": entry.records,
        }
    )


def _check_embedded_unchanged(entry: _EmbeddedEntry) -> _EmbeddedEntry:
    """Re-verify an embedded module and refuse any post-``plan.embed()`` re-authoring or drift."""
    fresh = _snapshot_embedded(entry.module, entry.prefix)
    if _embedded_snapshot_digest(fresh) != _embedded_snapshot_digest(entry):
        raise _plan_err(
            f"embedded module at {entry.prefix!r} changed after plan.embed(); "
            "create a new CompressionPlan and re-embed the updated module",
            code="compress.embed",
            path=entry.prefix,
            hint="do not re-author or mutate an embedded module after calling plan.embed()",
        )
    return fresh


class CompressionPlan:
    """Declarative compression plan mapping every active donor tensor to a format.

    Parameters
    ----------
    donor:
        An open :class:`~arah.donor.Donor` handle.
    root:
        Optional top-level root subtree to compress. When ``donor`` was already opened with
        ``root=...``, ``root`` must be ``None`` or match ``donor.root``. Any other donor root
        not listed in ``exclude`` remains unaccounted and causes :func:`certify` to fail.
    exclude:
        Mapping ``{root_prefix: reason}`` naming subtrees excluded from compression. Every
        ``reason`` must be a non-empty string.
    """

    def __init__(
        self,
        donor: Donor,
        root: str | None = None,
        *,
        exclude: Mapping[str, str] | None = None,
    ) -> None:
        donor_cls, _ = _donor_types()
        if not isinstance(donor, donor_cls):
            raise _plan_err(
                f"CompressionPlan requires an open Donor handle, got {type(donor).__name__}"
            )
        try:
            donor._check_open()
        except ArahError as exc:
            raise _plan_err(str(exc)) from exc

        if root is not None:
            _check_prefix_name(root, "root")
        if exclude is None:
            exclude = {}
        if not isinstance(exclude, Mapping):
            raise _plan_err(
                f"exclude must be a mapping of prefix -> reason, got {type(exclude).__name__}",
                path="exclude",
            )
        clean_exclude: dict[str, str] = {}
        for k, v in exclude.items():
            prefix = _check_prefix_name(k, "exclude key")
            reason = _check_nonempty_text(
                v, f"exclude[{prefix!r}] reason", path=f"exclude[{prefix!r}]"
            )
            clean_exclude[prefix] = reason

        all_roots = donor.roots()
        donor_root = donor.root
        if donor_root is not None:
            if root is not None and root != donor_root:
                raise _plan_err(
                    f"donor handle is already scoped to root {donor_root!r}; "
                    f"cannot plan root {root!r}",
                    path="root",
                    hint=f"pass root=None or root={donor_root!r}, or re-open donor without root=",
                )
            effective_root: str | None = donor_root
        elif root is not None:
            has_match = root in all_roots or any(
                _matches_prefix(n, root) for n in donor._physical_names
            )
            if not has_match:
                avail = sorted(all_roots)
                raise _plan_err(
                    f"root {root!r} not found in donor; available roots: {avail}",
                    path="root",
                    hint=f"choose one of {avail} or omit root=",
                )
            effective_root = root
        else:
            effective_root = None

        if effective_root is not None:
            for ex_prefix in clean_exclude:
                if _matches_prefix(effective_root, ex_prefix):
                    raise _plan_err(
                        f"cannot exclude {ex_prefix!r} because it covers the selected root "
                        f"{effective_root!r}",
                        path="exclude",
                    )

        # Partition donor's exposed physical tensors into excluded, active, and out-of-root.
        excluded_physical: set[str] = set()
        active_physical: list[str] = []
        out_of_root_unaccounted: list[str] = []

        for name in donor._physical_names:
            in_root = True
            if donor_root is None and effective_root is not None:
                in_root = _matches_prefix(name, effective_root)
            is_excluded = any(_matches_prefix(name, p) for p in clean_exclude)
            if is_excluded:
                excluded_physical.add(name)
            elif in_root:
                active_physical.append(name)
            else:
                out_of_root_unaccounted.append(name)

        # When donor was opened scoped to `donor_root`, sibling roots exist in donor.roots()
        # outside donor._physical_names: each sibling root must be explicitly excluded or else
        # it is recorded as unaccounted (never silently ignored).
        excluded_sibling_roots: list[str] = []
        unaccounted_sibling_roots: list[str] = []
        if donor_root is not None:
            for r_name in sorted(all_roots):
                if r_name == donor_root:
                    continue
                if any(_matches_prefix(r_name, p) for p in clean_exclude):
                    excluded_sibling_roots.append(r_name)
                else:
                    unaccounted_sibling_roots.append(r_name)

        # An exclusion that matches nothing is a typo, and would record a reason for weights
        # that do not exist: refuse it.
        for ex_prefix in clean_exclude:
            if not any(_matches_prefix(n, ex_prefix) for n in excluded_physical) and not any(
                _matches_prefix(r, ex_prefix) for r in excluded_sibling_roots
            ):
                raise _plan_err(
                    f"exclude prefix {ex_prefix!r} matches no donor tensor or root",
                    path="exclude",
                    hint=f"donor roots are {sorted(all_roots)}; check the prefix spelling",
                )

        self._donor = donor
        self._root = effective_root
        self._exclude: dict[str, str] = dict(sorted(clean_exclude.items()))
        self._active_names: tuple[str, ...] = tuple(active_physical)
        self._active_set: frozenset[str] = frozenset(active_physical)
        self._excluded_names: frozenset[str] = frozenset(excluded_physical)
        self._out_of_root_unaccounted: tuple[str, ...] = tuple(out_of_root_unaccounted)
        self._excluded_sibling_roots: tuple[str, ...] = tuple(excluded_sibling_roots)
        self._unaccounted_sibling_roots: tuple[str, ...] = tuple(unaccounted_sibling_roots)
        self._assignments: dict[str, _AssignmentRecord] = {}
        self._rules: list[PlanRule] = []
        self._overlays: dict[str, list[Overlay]] = {}
        self._embedded: dict[str, _EmbeddedEntry] = {}

    # ------------------------------------------------------------------ properties

    @property
    def donor(self) -> Donor:
        """The open :class:`~arah.donor.Donor` handle this plan targets."""
        return self._donor

    @property
    def root(self) -> str | None:
        """Effective subtree root prefix, or ``None`` if unscoped."""
        return self._root

    @property
    def exclude(self) -> Mapping[str, str]:
        """Read-only mapping of excluded root prefixes to their required reasons."""
        return MappingProxyType(self._exclude)

    @property
    def active_names(self) -> tuple[str, ...]:
        """Sorted active (non-excluded, in-root) physical donor tensor names."""
        return self._active_names

    @property
    def excluded_names(self) -> tuple[str, ...]:
        """Sorted excluded physical donor tensor names within the handle's namespace."""
        return tuple(sorted(self._excluded_names))

    @property
    def assignments(self) -> Mapping[str, TensorFormat]:
        """Read-only mapping of assigned tensor name -> :data:`TensorFormat`."""
        return MappingProxyType({k: v.format for k, v in sorted(self._assignments.items())})

    @property
    def assignment_reasons(self) -> Mapping[str, str]:
        """Read-only mapping of assigned tensor name -> rationale string."""
        return MappingProxyType({k: v.why for k, v in sorted(self._assignments.items())})

    @property
    def rules(self) -> tuple[PlanRule, ...]:
        """Recorded rules in application order (never holding Python callables)."""
        return tuple(self._rules)

    @property
    def embedded_prefixes(self) -> tuple[str, ...]:
        """Sorted prefixes of embedded :class:`~arah.Module` submodules."""
        return tuple(sorted(self._embedded))

    def overlays_for(self, name: str) -> tuple[Overlay, ...]:
        """Ordered :class:`~arah.recipe.Overlay` edits registered for ``name``."""
        return tuple(self._overlays.get(name, ()))

    def all_overlays(self) -> Mapping[str, tuple[Overlay, ...]]:
        """Read-only mapping ``{name: (Overlay, ...)}`` for every tensor with overlays."""
        return MappingProxyType({k: tuple(v) for k, v in sorted(self._overlays.items()) if v})

    def _embedded_entries(self) -> Mapping[str, _EmbeddedEntry]:
        return MappingProxyType(self._embedded)

    # ------------------------------------------------------------------ alias checks

    def _check_alias_assignment(self, src: str, fmt: AliasOf) -> None:
        target = fmt.name
        if target == src:
            raise _plan_err(
                f"tensor {src!r} cannot alias itself",
                code="compress.alias",
                path=src,
            )
        if target in self._excluded_names:
            raise _plan_err(
                f"AliasOf({target!r}) for {src!r} points to an excluded tensor",
                code="compress.alias",
                path=src,
            )
        if target not in self._active_set:
            raise _plan_err(
                f"AliasOf({target!r}) for {src!r} points to a tensor not in the active plan",
                code="compress.alias",
                path=src,
            )
        if self._overlays.get(src):
            raise _plan_err(
                f"cannot assign AliasOf({target!r}) to {src!r} because it already has overlays",
                code="compress.alias",
                path=src,
                hint="apply overlays to the canonical target or assign a non-alias format",
            )
        # Check for alias cycles starting from `target`.
        visited: set[str] = {src}
        cur: str | None = target
        while cur is not None:
            if cur in visited:
                raise _plan_err(
                    f"AliasOf({target!r}) for {src!r} creates a circular alias chain",
                    code="compress.alias",
                    path=src,
                )
            visited.add(cur)
            rec = self._assignments.get(cur)
            cur = rec.format.name if (rec is not None and isinstance(rec.format, AliasOf)) else None

    # ------------------------------------------------------------------ mutators

    def dedup_exact(self, aliases: AliasReport | None = None) -> CompressionPlan:
        """Assign :class:`AliasOf` to every non-canonical duplicate found by storage or hash.

        Defaults to ``self.donor.aliases()``, which detects shared-storage groups from
        metadata and equal-content groups by streaming content hash + byte comparison —
        never by tensor-name patterns.
        """
        self._donor._check_open()
        _, alias_report_cls = _donor_types()
        if aliases is None:
            report = self._donor.aliases()
        elif isinstance(aliases, alias_report_cls):
            report = aliases
        else:
            raise _plan_err(
                f"dedup_exact(aliases=...) expects an AliasReport or None, "
                f"got {type(aliases).__name__}",
                path="aliases",
            )

        # Merge transitive alias groups via union-find so shared_storage + equal_content
        # groups stay unified even when a group's original canonical member is excluded.
        parent: dict[str, str] = {}
        kinds: dict[str, set[str]] = {}

        def _find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for group in report.groups:
            if len(group.members) < 2:
                continue
            first = group.members[0]
            parent.setdefault(first, first)
            r0 = _find(first)
            kinds.setdefault(r0, set()).add(group.kind)
            for m in group.members[1:]:
                parent.setdefault(m, m)
                rm = _find(m)
                if rm != r0:
                    parent[rm] = r0
                    kinds[r0].update(kinds.pop(rm, ()))

        components: dict[str, list[str]] = {}
        for m in sorted(parent):
            if m in self._active_set:
                components.setdefault(_find(m), []).append(m)

        pending: list[tuple[str, AliasOf, str]] = []
        for root_key in sorted(components):
            active_members = components[root_key]
            if len(active_members) < 2:
                continue
            # Prefer the lexicographically smallest non-empty name as canonical because
            # AliasOf.name must be non-empty (at most one active member can be "").
            canonical = next(m for m in active_members if m)
            kind_label = "+".join(sorted(kinds.get(root_key, {"equal_content"})))
            for member in active_members:
                if member == canonical:
                    continue
                fmt = AliasOf(canonical)
                self._check_alias_assignment(member, fmt)
                why = f"exact deduplication ({kind_label}) with {canonical}"
                pending.append((member, fmt, why))

        for member, fmt, why in pending:
            self._assignments[member] = _AssignmentRecord(
                format=fmt, why=why, rule_text="dedup_exact"
            )
        matched = len(pending)

        self._rules.append(
            PlanRule(
                kind="dedup_exact",
                target="content_hash_and_shared_storage",
                format=None,
                why="exact deduplication by shared storage and content hash",
                matched=matched,
            )
        )
        return self

    def assign(
        self,
        target: str | Callable[[str, TensorInfo], bool],
        fmt: TensorFormat,
        *,
        why: str,
        rule_text: str | None = None,
        overwrite: bool | None = None,
    ) -> CompressionPlan:
        """Assign ``fmt`` to a named tensor or to every active tensor matching ``target``.

        * ``why`` is required and must be a non-empty string.
        * When ``target`` is a callable predicate ``(name, TensorInfo) -> bool``, a non-empty
          ``rule_text`` is required (recorded in the plan and manifest; the callable itself is
          never stored or serialized). By default predicates apply only to unassigned tensors
          (``overwrite=False``), while explicit tensor names override earlier assignments
          (``overwrite=True``).
        """
        self._donor._check_open()
        fmt = _check_format(fmt)
        why_clean = _check_nonempty_text(why, "why", path="why")
        if overwrite is not None and type(overwrite) is not bool:
            raise _plan_err(
                f"overwrite must be a bool or None, got {overwrite!r}", path="overwrite"
            )

        if isinstance(target, str):
            _check_prefix_name(target, "target")
            if target in self._excluded_names:
                raise _plan_err(
                    f"cannot assign format to excluded tensor {target!r}",
                    path=target,
                    hint="remove its prefix from exclude= if you want to include it in the plan",
                )
            if target not in self._active_set:
                raise _plan_err(
                    f"tensor {target!r} is not an active physical tensor in this plan",
                    path=target,
                    hint="check plan.active_names for valid tensor names",
                )
            if rule_text is not None:
                rule_text = _check_nonempty_text(rule_text, "rule_text", path="rule_text")
            do_overwrite = True if overwrite is None else overwrite
            if isinstance(fmt, AliasOf):
                self._check_alias_assignment(target, fmt)
            elif isinstance(fmt, Drop) and self._overlays.get(target):
                raise _plan_err(
                    f"cannot assign Drop to {target!r} because it already has overlays",
                    path=target,
                )
            matched = 0
            if do_overwrite or target not in self._assignments:
                self._assignments[target] = _AssignmentRecord(
                    format=fmt, why=why_clean, rule_text=rule_text
                )
                matched = 1
            self._rules.append(
                PlanRule(
                    kind="name",
                    target=target,
                    format=fmt,
                    why=why_clean,
                    matched=matched,
                )
            )
            return self

        if callable(target):
            if rule_text is None:
                raise _plan_err(
                    "assign() with a callable predicate requires a non-empty rule_text= "
                    "(callables are never stored or serialized)",
                    path="rule_text",
                    hint="pass rule_text='ndim == 2 and numel >= 16384' describing the predicate",
                )
            clean_rule = _check_nonempty_text(rule_text, "rule_text", path="rule_text")
            do_overwrite = False if overwrite is None else overwrite
            matched_names: list[str] = []
            for name in self._active_names:
                if not do_overwrite and name in self._assignments:
                    continue
                info = self._donor.info(name)
                try:
                    hit = bool(target(name, info))
                except ArahError:
                    raise
                except Exception as exc:
                    raise _plan_err(
                        f"predicate {clean_rule!r} raised {type(exc).__name__} on {name!r}: {exc}",
                        path=name,
                    ) from exc
                if hit:
                    matched_names.append(name)

            # Validate before mutating so a rejected assignment leaves the plan unchanged.
            for name in matched_names:
                if isinstance(fmt, AliasOf):
                    self._check_alias_assignment(name, fmt)
                elif isinstance(fmt, Drop) and self._overlays.get(name):
                    raise _plan_err(
                        f"cannot assign Drop to {name!r} because it already has overlays",
                        path=name,
                    )
            for name in matched_names:
                self._assignments[name] = _AssignmentRecord(
                    format=fmt, why=why_clean, rule_text=clean_rule
                )
            self._rules.append(
                PlanRule(
                    kind="predicate",
                    target=clean_rule,
                    format=fmt,
                    why=why_clean,
                    matched=len(matched_names),
                )
            )
            return self

        raise _plan_err(
            f"assign() target must be a tensor name (str) or callable predicate, "
            f"got {type(target).__name__}",
            path="target",
        )

    def overlay(
        self,
        name: str,
        key: object,
        construction: Construction | None = None,
        *,
        why: str | None = None,
        author: str = UNSPECIFIED_AUTHOR,
        op: OverlayOp = "set",
        claims: Sequence[Claim] = (),
        basis: Basis = Basis.author_choice,
        citation: str | None = None,
        derivation: str | None = None,
    ) -> CompressionPlan:
        """Record a targeted :class:`~arah.recipe.Overlay` edit on compressed tensor ``name``.

        Accepts either ``plan.overlay(name, key, construction, why=..., op=...)`` or a
        pre-built ``plan.overlay(name, existing_overlay)``.
        """
        self._donor._check_open()
        _check_prefix_name(name, "overlay tensor name")
        if name in self._excluded_names:
            raise _plan_err(f"cannot add overlay to excluded tensor {name!r}", path=name)
        if name not in self._active_set:
            raise _plan_err(
                f"tensor {name!r} is not an active physical tensor in this plan",
                path=name,
            )
        assigned = self._assignments.get(name)
        if assigned is not None and isinstance(assigned.format, (Drop, AliasOf)):
            raise _plan_err(
                f"cannot add overlay to {name!r} assigned format {assigned.format.kind!r}",
                path=name,
                hint=(
                    "assign a materialized format (e.g. Int8Channel, Cast, Keep) before overlaying"
                ),
            )

        info = self._donor.info(name)
        if not info.dtype.is_floating_point:
            raise _plan_err(
                f"cannot overlay {name!r}: it is {info.dtype}, and overlays apply to "
                "floating-point tensors only (they are evaluated in float64)",
                path=name,
            )
        if isinstance(key, Overlay):
            extra: list[str] = []
            if construction is not None:
                extra.append("construction")
            if why is not None:
                extra.append("why")
            if author != UNSPECIFIED_AUTHOR:
                extra.append("author")
            if op != "set":
                extra.append("op")
            if claims != ():
                extra.append("claims")
            if basis != Basis.author_choice:
                extra.append("basis")
            if citation is not None:
                extra.append("citation")
            if derivation is not None:
                extra.append("derivation")
            if extra:
                raise _plan_err(
                    f"overlay() received a pre-built Overlay along with extra arguments "
                    f"{extra}; pass either an Overlay alone or (key, construction, why=...)",
                    path=name,
                )
            ov = key
            try:
                block = ov.region.shape(info.shape)
                ov.construction.shape(block)
            except ArahError as exc:
                raise _plan_err(
                    f"overlay on {name!r} does not fit shape {info.shape}: {exc}",
                    path=name,
                ) from None
        else:
            if not isinstance(construction, Construction):
                raise _plan_err(
                    f"overlay() needs a Construction, got {type(construction).__name__}",
                    path=name,
                )
            why_clean = _check_nonempty_text(why, "overlay why", path=name)
            author_clean = _check_nonempty_text(author, "overlay author", path=name)
            if isinstance(claims, (str, bytes, bytearray)) or not isinstance(claims, Sequence):
                raise _plan_err(
                    f"overlay claims must be a sequence of Claim, got {type(claims).__name__}",
                    path=name,
                )
            clean_claims: list[Claim] = []
            for idx, c in enumerate(claims):
                if not isinstance(c, Claim):
                    raise _plan_err(
                        f"overlay claims[{idx}] must be a Claim, got {type(c).__name__}",
                        path=name,
                    )
                clean_claims.append(c)
            try:
                region = key if isinstance(key, Region) else Region.parse(key, info.shape)
                block = region.shape(info.shape)
                construction.shape(block)
                ov = Overlay(
                    region=region,
                    construction=construction,
                    why=why_clean,
                    author=author_clean,
                    op=op,
                    claims=tuple(clean_claims),
                    basis=basis,
                    citation=citation,
                    derivation=derivation,
                )
            except ArahError as exc:
                raise _plan_err(f"invalid overlay on {name!r}: {exc}", path=name) from None

        self._overlays.setdefault(name, []).append(ov)
        return self

    def embed(self, module: Module, prefix: str) -> CompressionPlan:
        """Embed an authored :class:`~arah.Module` under ``prefix`` in the compiled artifact.

        Requires ``audit(module).ok`` and ``drift_report(module, full=True) == []`` and a
        non-colliding dotted ASCII ``prefix``.
        """
        self._donor._check_open()
        _io.check_name(
            prefix,
            "prefix",
            fail=lambda w, msg: _plan_err(f"{w}: {msg}", code="compress.embed", path=str(prefix)),
        )
        for existing in self._embedded:
            if _prefixes_collide(prefix, existing):
                raise _plan_err(
                    f"embedded module prefix {prefix!r} collides with existing prefix {existing!r}",
                    code="compress.embed",
                    path=prefix,
                )
        for donor_name in self._donor._physical_names:
            if _prefixes_collide(prefix, donor_name):
                raise _plan_err(
                    f"embedded module prefix {prefix!r} collides with donor tensor {donor_name!r}",
                    code="compress.embed",
                    path=prefix,
                )
        for sibling_root in (*self._excluded_sibling_roots, *self._unaccounted_sibling_roots):
            if _prefixes_collide(prefix, sibling_root):
                raise _plan_err(
                    f"embedded module prefix {prefix!r} collides with donor root {sibling_root!r}",
                    code="compress.embed",
                    path=prefix,
                )

        entry = _snapshot_embedded(module, prefix)
        self._embedded[prefix] = entry
        return self

    # ------------------------------------------------------------------ presets

    @classmethod
    def baseline_replica(
        cls,
        donor: Donor,
        root: str | None = None,
        *,
        exclude: Mapping[str, str] = {},
        compute_dtype: torch.dtype | str | None = None,
    ) -> CompressionPlan:
        """Build the baseline replica plan:

        1. Exact deduplication by shared storage and content hash (``dedup_exact``).
        2. :class:`Int8Channel` for 2-D floating-point tensors with ``numel >= 16384``.
        3. :class:`Cast` (``"float16"``) for remaining floating-point tensors.
        4. :class:`Keep` for non-floating-point buffers (e.g. ``int64`` position indices).
        """
        cd: ComputeDtype | None = _normalize_dtype_choice(
            compute_dtype,
            _COMPUTE_DTYPES,
            "baseline_replica.compute_dtype",
            allow_none=True,
        )
        plan = cls(donor, root=root, exclude=exclude)
        plan.dedup_exact()
        plan.assign(
            lambda _name, info: (
                info.dtype.is_floating_point
                and len(info.shape) == 2
                and math.prod(info.shape) >= 16384
            ),
            Int8Channel(compute_dtype=cd),
            why="baseline replica: 2D float weight with numel >= 16384",
            rule_text="dtype.is_floating_point and ndim == 2 and numel >= 16384",
        )
        plan.assign(
            lambda _name, info: info.dtype.is_floating_point,
            Cast("float16", compute_dtype=cd),
            why="baseline replica: remaining float tensors cast to float16",
            rule_text="dtype.is_floating_point",
        )
        plan.assign(
            lambda _name, info: not info.dtype.is_floating_point,
            Keep(compute_dtype=None),
            why="baseline replica: keep non-float buffers verbatim",
            rule_text="not dtype.is_floating_point",
        )
        return plan

    # ------------------------------------------------------------------ canonical config

    def config_to_json(self) -> dict[str, Any]:
        """Deterministic canonical-JSON representation of the plan (no Python object ids)."""
        embedded_json: dict[str, Any] = {}
        for prefix in sorted(self._embedded):
            entry = self._embedded[prefix]
            embedded_json[prefix] = {
                "model_class": entry.model_class,
                "parameter_schema": copy.deepcopy(entry.parameter_schema),
                "records": copy.deepcopy(entry.records),
            }
        data: dict[str, Any] = {
            "format": PLAN_FORMAT,
            "donor_digest": self._donor.digest,
            "root": self._root,
            "exclude": dict(sorted(self._exclude.items())),
            "rules": [r.to_json() for r in self._rules],
            "assignments": {
                name: {
                    "format": rec.format.to_json(),
                    "why": rec.why,
                    "rule_text": rec.rule_text,
                }
                for name, rec in sorted(self._assignments.items())
            },
            "overlays": {
                name: [ov.to_json() for ov in ovs]
                for name, ovs in sorted(self._overlays.items())
                if ovs
            },
            "embedded": embedded_json,
        }
        try:
            canonical_dumps(data)
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise _plan_err(
                f"compression plan config cannot be canonically encoded: {exc}"
            ) from None
        return data

    @property
    def config_digest(self) -> str:
        """Deterministic SHA-256 digest of the canonical plan configuration."""
        return canonical_digest(self.config_to_json())
