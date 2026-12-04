"""Grab-Drop-Glue heterogeneous taped category compiler and DAG pebble-memory engine.

Compiles arbitrary :class:`~arah.arch.spec.ArchSpec` multimodal DAGs into explicit
heterogeneous taped morphisms (:class:`AxisSpec`, :class:`TapeSlot`, :class:`GrabDropMorphism`,
:class:`TapedArchGraph`) where multi-consumer skip wires and parameter tensors are lifted onto
explicit ``grab``/``drop`` retention tapes, supporting:

* :func:`arch_spec_to_taped_graph`: canonical compilation from :class:`ArchSpec` to
  :class:`TapedArchGraph` with lossless round-trip via :meth:`TapedArchGraph.to_arch_spec`.
* :func:`cut_and_glue_taped_graph`: formal categorical Cut + Drop + Glue surgery certifying
  congruence (zero dangling slots, exact dimension matching), copy-discard slot conservation,
  and associative cut/glue invariance, emitting a runnable :class:`ArchSpec`.
* :func:`pebble_memory_schedule`: exact Sethi-Ullman Strahler register bound (``S(h) = h + 1``
  on binary expression trees), exact minimax topological pebbling schedule (exact DP for
  ``n <= 18``, greedy/Sethi-Ullman heuristic for larger DAGs), certified cut live memory floor
  ``|S| * w_min <= M_peak``, copy-discard slot reclamation accounting, and exact Griewank
  ``sqrt(T)`` checkpointing tradeoff ``M + T / M >= 2 * sqrt(T)``.

Pure Python standard library + NumPy (zero eager ``torch``, ``arah.store``, or ``fcntl``
imports; off-POSIX safe).
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from arah._canonical import canonical_digest, canonical_dumps
from arah.arch.spec import (
    _OP_KIND_SET,
    ArchSpec,
    BlockSpec,
    ModalitySpec,
    _canonical_zero,
    _freeze_json_value,
    _req_bool,
    _req_int,
    _req_nonempty_str,
    _thaw_json_value,
)
from arah.errors import ArchError

__all__ = [
    "AxisKind",
    "AxisSpec",
    "CutGlueCertificate",
    "GrabDropMorphism",
    "PebbleScheduleReport",
    "SlotRole",
    "TapeSlot",
    "TapedArchGraph",
    "arch_spec_to_taped_graph",
    "cut_and_glue_taped_graph",
    "pebble_memory_schedule",
]

AxisKind = Literal["dense", "sparse", "guarded"]
SlotRole = Literal["stream", "grab", "drop", "param"]

_AXIS_KIND_SET = frozenset({"dense", "sparse", "guarded"})
_SLOT_ROLE_SET = frozenset({"stream", "grab", "drop", "param"})
_EXACT_PEBBLE_THRESHOLD = 18
_MAX_SLOT_BYTES_BITS = 14000


def _checked_mul_bytes(acc: int, factor: int) -> int:
    """Multiply positive byte counts, raising ``arch.overflow`` before exceeding safe int digits."""
    if factor.bit_length() > _MAX_SLOT_BYTES_BITS or (
        acc.bit_length() + factor.bit_length() - 1 > _MAX_SLOT_BYTES_BITS
    ):
        raise ArchError(
            "TapeSlot.slot_bytes exceeds maximum safe integer bit width",
            code="arch.overflow",
        )
    prod = acc * factor
    if prod.bit_length() > _MAX_SLOT_BYTES_BITS:
        raise ArchError(
            "TapeSlot.slot_bytes exceeds maximum safe integer bit width",
            code="arch.overflow",
        )
    return prod


# --------------------------------------------------------------------------- Data Structures


@dataclass(frozen=True)
class AxisSpec:
    """Structured axis descriptor for heterogeneous taped slots."""

    name: str
    extent: int
    kind: AxisKind = "dense"
    active_k: int | None = None

    def __post_init__(self) -> None:
        aname = _req_nonempty_str(self.name, "AxisSpec.name")
        ext = _req_int(self.extent, "AxisSpec.extent", min_value=1)
        if type(self.kind) is not str or self.kind not in _AXIS_KIND_SET:
            raise ArchError(
                f"AxisSpec.kind must be one of {sorted(_AXIS_KIND_SET)}, got {self.kind!r}",
                code="arch.invalid",
            )
        ak: int | None
        if self.kind == "sparse":
            if self.active_k is None:
                raise ArchError(
                    "AxisSpec.active_k is required when kind == 'sparse' (1 <= active_k <= extent)",
                    code="arch.invalid",
                )
            ak = _req_int(
                self.active_k,
                "AxisSpec.active_k",
                min_value=1,
                max_value=ext,
            )
        else:
            if self.active_k is not None:
                raise ArchError(
                    f"AxisSpec.active_k must be None when kind == {self.kind!r}",
                    code="arch.invalid",
                )
            ak = None

        object.__setattr__(self, "name", aname)
        object.__setattr__(self, "extent", ext)
        object.__setattr__(self, "active_k", ak)

    @property
    def effective_extent(self) -> int:
        """Active coordinate count along this axis (``active_k`` for sparse, else ``extent``)."""
        if self.kind == "sparse" and self.active_k is not None:
            return self.active_k
        return self.extent

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "extent": self.extent,
            "kind": self.kind,
            "active_k": self.active_k,
        }


@dataclass(frozen=True)
class TapeSlot:
    """Typed memory slot on the stream, grab tape, drop tape, or parameter store."""

    slot_id: str
    dim: int
    role: SlotRole
    axes: tuple[AxisSpec, ...] = ()
    bytes_per_element: int = 4
    producer: str | None = None

    def __post_init__(self) -> None:
        sid = _req_nonempty_str(self.slot_id, "TapeSlot.slot_id")
        dim_i = _req_int(self.dim, f"TapeSlot({sid!r}).dim", min_value=1)
        if type(self.role) is not str or self.role not in _SLOT_ROLE_SET:
            raise ArchError(
                f"TapeSlot({sid!r}).role must be one of {sorted(_SLOT_ROLE_SET)}, "
                f"got {self.role!r}",
                code="arch.invalid",
            )
        if isinstance(self.axes, str | bytes) or not isinstance(self.axes, Sequence):
            raise ArchError(
                f"TapeSlot({sid!r}).axes must be a sequence of AxisSpec",
                code="arch.invalid",
            )
        ax_tuple = tuple(self.axes)
        seen_ax: set[str] = set()
        for idx, ax in enumerate(ax_tuple):
            if not isinstance(ax, AxisSpec):
                raise ArchError(
                    f"TapeSlot({sid!r}).axes[{idx}] must be AxisSpec, got {type(ax).__name__}",
                    code="arch.invalid",
                )
            if ax.name in seen_ax:
                raise ArchError(
                    f"TapeSlot({sid!r}).axes contains duplicate axis name {ax.name!r}",
                    code="arch.invalid",
                )
            seen_ax.add(ax.name)
        bpe = _req_int(
            self.bytes_per_element,
            f"TapeSlot({sid!r}).bytes_per_element",
            min_value=1,
        )
        prod = (
            None
            if self.producer is None
            else _req_nonempty_str(self.producer, f"TapeSlot({sid!r}).producer")
        )

        object.__setattr__(self, "slot_id", sid)
        object.__setattr__(self, "dim", dim_i)
        object.__setattr__(self, "axes", ax_tuple)
        object.__setattr__(self, "bytes_per_element", bpe)
        object.__setattr__(self, "producer", prod)

    def slot_bytes(self, seq_len: int = 1, *, batch_size: int = 1) -> int:
        """Exact byte footprint of this slot for ``seq_len`` and ``batch_size``.

        Parameter slots (``role == 'param'``) are shared across batch and sequence dimensions.
        Sparse axes contribute their ``active_k`` extent rather than dense ``extent``.
        """
        sl = _req_int(seq_len, "seq_len", min_value=1)
        bs = _req_int(batch_size, "batch_size", min_value=1)
        total = _checked_mul_bytes(self.dim, self.bytes_per_element)
        for ax in self.axes:
            total = _checked_mul_bytes(total, ax.effective_extent)
        if self.role == "param":
            return total
        total = _checked_mul_bytes(total, sl)
        return _checked_mul_bytes(total, bs)

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "dim": self.dim,
            "role": self.role,
            "axes": [ax.to_json() for ax in self.axes],
            "bytes_per_element": self.bytes_per_element,
            "producer": self.producer,
        }


@dataclass(frozen=True)
class GrabDropMorphism:
    """Single categorical morphism with explicit input stream, grab tape, and drop tape."""

    node_id: str
    op_kind: str
    input_slots: tuple[str, ...]
    output_slot: str
    grab_tape: tuple[TapeSlot, ...]
    drop_tape: tuple[TapeSlot, ...]
    in_dim: int
    out_dim: int
    config: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        nid = _req_nonempty_str(self.node_id, "GrabDropMorphism.node_id")
        op = _req_nonempty_str(self.op_kind, f"GrabDropMorphism({nid!r}).op_kind")
        if isinstance(self.input_slots, str | bytes) or not isinstance(self.input_slots, Sequence):
            raise ArchError(
                f"GrabDropMorphism({nid!r}).input_slots must be a non-empty sequence of str",
                code="arch.invalid",
            )
        inps = tuple(
            _req_nonempty_str(s, f"GrabDropMorphism({nid!r}).input_slots[{i}]")
            for i, s in enumerate(self.input_slots)
        )
        if not inps:
            raise ArchError(
                f"GrabDropMorphism({nid!r}).input_slots must not be empty",
                code="arch.invalid",
            )
        out_s = _req_nonempty_str(self.output_slot, f"GrabDropMorphism({nid!r}).output_slot")
        if isinstance(self.grab_tape, str | bytes) or not isinstance(self.grab_tape, Sequence):
            raise ArchError(
                f"GrabDropMorphism({nid!r}).grab_tape must be a sequence of TapeSlot",
                code="arch.invalid",
            )
        grabs = tuple(self.grab_tape)
        for idx, slot in enumerate(grabs):
            if not isinstance(slot, TapeSlot):
                raise ArchError(
                    f"GrabDropMorphism({nid!r}).grab_tape[{idx}] must be TapeSlot, "
                    f"got {type(slot).__name__}",
                    code="arch.invalid",
                )
            if slot.role not in ("grab", "param"):
                raise ArchError(
                    f"GrabDropMorphism({nid!r}).grab_tape[{idx}] role must be 'grab' or 'param', "
                    f"got {slot.role!r}",
                    code="arch.invalid",
                )
        if isinstance(self.drop_tape, str | bytes) or not isinstance(self.drop_tape, Sequence):
            raise ArchError(
                f"GrabDropMorphism({nid!r}).drop_tape must be a sequence of TapeSlot",
                code="arch.invalid",
            )
        drops = tuple(self.drop_tape)
        for idx, slot in enumerate(drops):
            if not isinstance(slot, TapeSlot):
                raise ArchError(
                    f"GrabDropMorphism({nid!r}).drop_tape[{idx}] must be TapeSlot, "
                    f"got {type(slot).__name__}",
                    code="arch.invalid",
                )
            if slot.role != "drop":
                raise ArchError(
                    f"GrabDropMorphism({nid!r}).drop_tape[{idx}] role must be 'drop', "
                    f"got {slot.role!r}",
                    code="arch.invalid",
                )
        d_in = _req_int(self.in_dim, f"GrabDropMorphism({nid!r}).in_dim", min_value=1)
        d_out = _req_int(self.out_dim, f"GrabDropMorphism({nid!r}).out_dim", min_value=1)
        if not isinstance(self.config, Mapping):
            raise ArchError(
                f"GrabDropMorphism({nid!r}).config must be a mapping",
                code="arch.invalid",
            )
        frozen_cfg: Mapping[str, Any] = _freeze_json_value(
            self.config, f"GrabDropMorphism({nid!r}).config"
        )

        object.__setattr__(self, "node_id", nid)
        object.__setattr__(self, "op_kind", op)
        object.__setattr__(self, "input_slots", inps)
        object.__setattr__(self, "output_slot", out_s)
        object.__setattr__(self, "grab_tape", grabs)
        object.__setattr__(self, "drop_tape", drops)
        object.__setattr__(self, "in_dim", d_in)
        object.__setattr__(self, "out_dim", d_out)
        object.__setattr__(self, "config", frozen_cfg)

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "op_kind": self.op_kind,
            "input_slots": list(self.input_slots),
            "output_slot": self.output_slot,
            "grab_tape": [s.to_json() for s in self.grab_tape],
            "drop_tape": [s.to_json() for s in self.drop_tape],
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "config": _thaw_json_value(self.config),
        }


@dataclass(frozen=True)
class TapedArchGraph:
    """Validated, content-addressed heterogeneous Grab-Drop-Glue taped DAG."""

    name: str
    modalities: tuple[ModalitySpec, ...]
    morphisms: tuple[GrabDropMorphism, ...]
    slots: Mapping[str, TapeSlot]
    output_slot: str
    digest: str = field(init=False)
    topological_order: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        gname = _req_nonempty_str(self.name, "TapedArchGraph.name")
        if isinstance(self.modalities, str | bytes) or not isinstance(self.modalities, Sequence):
            raise ArchError(
                "TapedArchGraph.modalities must be a non-empty sequence of ModalitySpec",
                code="arch.invalid",
            )
        mods = tuple(self.modalities)
        if not mods:
            raise ArchError("TapedArchGraph.modalities must not be empty", code="arch.invalid")
        mod_names: set[str] = set()
        for i, m in enumerate(mods):
            if not isinstance(m, ModalitySpec):
                raise ArchError(
                    f"TapedArchGraph.modalities[{i}] must be ModalitySpec, got {type(m).__name__}",
                    code="arch.invalid",
                )
            if m.name in mod_names:
                raise ArchError(
                    f"duplicate modality name {m.name!r}",
                    code="arch.duplicate_node",
                )
            mod_names.add(m.name)

        if isinstance(self.morphisms, str | bytes) or not isinstance(self.morphisms, Sequence):
            raise ArchError(
                "TapedArchGraph.morphisms must be a non-empty sequence of GrabDropMorphism",
                code="arch.invalid",
            )
        morphs = tuple(self.morphisms)
        if not morphs:
            raise ArchError("TapedArchGraph.morphisms must not be empty", code="arch.invalid")

        node_ids: set[str] = set()
        out_slot_to_idx: dict[str, int] = {}
        for idx, morph in enumerate(morphs):
            if not isinstance(morph, GrabDropMorphism):
                raise ArchError(
                    f"TapedArchGraph.morphisms[{idx}] must be GrabDropMorphism, "
                    f"got {type(morph).__name__}",
                    code="arch.invalid",
                )
            if morph.node_id in mod_names:
                raise ArchError(
                    f"morphism node_id {morph.node_id!r} collides with modality name",
                    code="arch.duplicate_node",
                )
            if morph.node_id in node_ids:
                raise ArchError(
                    f"duplicate morphism node_id {morph.node_id!r}",
                    code="arch.duplicate_node",
                )
            if morph.output_slot in mod_names or morph.output_slot in out_slot_to_idx:
                raise ArchError(
                    f"duplicate or colliding output_slot {morph.output_slot!r}",
                    code="arch.duplicate_node",
                )
            node_ids.add(morph.node_id)
            out_slot_to_idx[morph.output_slot] = idx

        if not isinstance(self.slots, Mapping):
            raise ArchError("TapedArchGraph.slots must be a mapping", code="arch.invalid")
        slot_dict: dict[str, TapeSlot] = {}
        for k, v in self.slots.items():
            sk = _req_nonempty_str(k, "TapedArchGraph.slots key")
            if not isinstance(v, TapeSlot):
                raise ArchError(
                    f"TapedArchGraph.slots[{sk!r}] must be TapeSlot, got {type(v).__name__}",
                    code="arch.invalid",
                )
            if v.slot_id != sk:
                raise ArchError(
                    f"TapedArchGraph.slots key {sk!r} does not match TapeSlot.slot_id "
                    f"{v.slot_id!r}",
                    code="arch.invalid",
                )
            slot_dict[sk] = v

        # Verify every modality, output_slot, input_slot, grab_tape, and drop_tape exists in slots
        for m in mods:
            if m.name not in slot_dict:
                raise ArchError(
                    f"modality {m.name!r} missing from TapedArchGraph.slots",
                    code="arch.missing_input",
                )
            if slot_dict[m.name].dim != m.input_dim:
                raise ArchError(
                    f"modality slot {m.name!r} dim {slot_dict[m.name].dim} != {m.input_dim}",
                    code="arch.dim_mismatch",
                )

        out_slot = _req_nonempty_str(self.output_slot, "TapedArchGraph.output_slot")
        if out_slot not in out_slot_to_idx:
            raise ArchError(
                f"output_slot {out_slot!r} does not match any morphism output_slot",
                code="arch.missing_output",
            )

        n_m = len(morphs)
        in_deg = [0] * n_m
        children: list[list[int]] = [[] for _ in range(n_m)]
        for idx, morph in enumerate(morphs):
            if morph.output_slot not in slot_dict:
                raise ArchError(
                    f"morphism {morph.node_id!r} output_slot {morph.output_slot!r} "
                    f"missing from slots",
                    code="arch.missing_output",
                )
            if slot_dict[morph.output_slot].dim != morph.out_dim:
                raise ArchError(
                    f"morphism {morph.node_id!r} output slot dim "
                    f"{slot_dict[morph.output_slot].dim} != out_dim {morph.out_dim}",
                    code="arch.dim_mismatch",
                )
            for s in (*morph.grab_tape, *morph.drop_tape):
                if s.slot_id not in slot_dict:
                    raise ArchError(
                        f"morphism {morph.node_id!r} tape slot {s.slot_id!r} missing from slots",
                        code="arch.missing_input",
                    )
            seen_deps: set[int] = set()
            for inp in morph.input_slots:
                if inp not in slot_dict:
                    raise ArchError(
                        f"morphism {morph.node_id!r} references missing input slot {inp!r}",
                        code="arch.missing_input",
                    )
                if inp not in mod_names and inp not in out_slot_to_idx:
                    raise ArchError(
                        f"morphism {morph.node_id!r} input slot {inp!r} does not resolve to a "
                        f"modality or morphism output",
                        code="arch.missing_input",
                    )
                if inp in out_slot_to_idx:
                    dep_idx = out_slot_to_idx[inp]
                    if dep_idx == idx:
                        raise ArchError(
                            f"self-loop cycle detected on morphism {morph.node_id!r}",
                            code="arch.cycle",
                        )
                    if dep_idx not in seen_deps:
                        seen_deps.add(dep_idx)
                        children[dep_idx].append(idx)
                        in_deg[idx] += 1

        # Kahn's topological sort
        queue: deque[int] = deque(i for i in range(n_m) if in_deg[i] == 0)
        topo: list[str] = []
        while queue:
            u = queue.popleft()
            topo.append(morphs[u].node_id)
            for ch in children[u]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    queue.append(ch)
        if len(topo) != n_m:
            raise ArchError(
                f"TapedArchGraph {gname!r} contains a directed cycle",
                code="arch.cycle",
            )

        ordered_slots = MappingProxyType({k: slot_dict[k] for k in sorted(slot_dict)})
        object.__setattr__(self, "name", gname)
        object.__setattr__(self, "modalities", mods)
        object.__setattr__(self, "morphisms", morphs)
        object.__setattr__(self, "slots", ordered_slots)
        object.__setattr__(self, "output_slot", out_slot)
        object.__setattr__(self, "topological_order", tuple(topo))
        object.__setattr__(self, "digest", canonical_digest(self._canonical_payload()))

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "modalities": [m.to_json() for m in self.modalities],
            "morphisms": [m.to_json() for m in self.morphisms],
            "slots": {k: self.slots[k].to_json() for k in sorted(self.slots)},
            "output_slot": self.output_slot,
        }

    def morphism_map(self) -> Mapping[str, GrabDropMorphism]:
        """Read-only mapping from ``node_id`` to :class:`GrabDropMorphism`."""
        return MappingProxyType({m.node_id: m for m in self.morphisms})

    def to_arch_spec(self) -> ArchSpec:
        """Convert this taped graph back to a validated :class:`ArchSpec`."""
        slot_to_arch_id: dict[str, str] = {m.name: m.name for m in self.modalities}
        for morph in self.morphisms:
            slot_to_arch_id[morph.output_slot] = morph.node_id

        blocks: list[BlockSpec] = []
        for morph in self.morphisms:
            if morph.op_kind not in _OP_KIND_SET:
                raise ArchError(
                    f"morphism {morph.node_id!r} op_kind {morph.op_kind!r} is not a valid "
                    f"ArchSpec OpKind",
                    code="arch.invalid",
                )
            mapped_inputs: list[str] = []
            for inp in morph.input_slots:
                if inp not in slot_to_arch_id:
                    raise ArchError(
                        f"morphism {morph.node_id!r} input slot {inp!r} does not resolve to a "
                        f"modality or morphism output",
                        code="arch.missing_input",
                    )
                mapped_inputs.append(slot_to_arch_id[inp])
            blocks.append(
                BlockSpec(
                    node_id=morph.node_id,
                    op_kind=morph.op_kind,
                    inputs=tuple(mapped_inputs),
                    in_dim=morph.in_dim,
                    out_dim=morph.out_dim,
                    config=_thaw_json_value(morph.config),
                )
            )
        out_node = slot_to_arch_id[self.output_slot]
        return ArchSpec(
            name=self.name,
            modalities=self.modalities,
            nodes=tuple(blocks),
            output_node=out_node,
        )

    def to_json(self) -> dict[str, Any]:
        payload = self._canonical_payload()
        payload["digest"] = self.digest
        return payload

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())


@dataclass(frozen=True)
class CutGlueCertificate:
    """Formal categorical Cut-Drop-Glue surgery certificate."""

    source_digest: str
    result_digest: str
    cut_nodes: tuple[str, ...]
    glue_rewires: Mapping[str, str]
    congruence_valid: bool
    slots_before: int
    slots_kept: int
    slots_dropped: int
    slot_conservation_exact: bool
    associative_order_digest: str
    dangling_slots: tuple[str, ...]
    dim_mismatches: tuple[str, ...]
    taped_graph: TapedArchGraph | None
    arch_spec: ArchSpec | None
    slots_added: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "glue_rewires",
            MappingProxyType({k: self.glue_rewires[k] for k in sorted(self.glue_rewires)}),
        )

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "source_digest": self.source_digest,
            "result_digest": self.result_digest,
            "cut_nodes": list(self.cut_nodes),
            "glue_rewires": dict(self.glue_rewires),
            "congruence_valid": self.congruence_valid,
            "slots_before": self.slots_before,
            "slots_kept": self.slots_kept,
            "slots_dropped": self.slots_dropped,
            "slots_added": self.slots_added,
            "slot_conservation_exact": self.slot_conservation_exact,
            "associative_order_digest": self.associative_order_digest,
            "dangling_slots": list(self.dangling_slots),
            "dim_mismatches": list(self.dim_mismatches),
            "taped_graph": None if self.taped_graph is None else self.taped_graph.to_json(),
            "arch_spec": None if self.arch_spec is None else self.arch_spec.to_json(),
        }


@dataclass(frozen=True)
class PebbleScheduleReport:
    """Formal DAG pebbling memory bounds, optimal schedule, and Griewank checkpointing plan."""

    graph_digest: str
    execution_order: tuple[str, ...]
    strahler_register_bound: int
    min_cut_live_slots: int
    min_cut_live_bytes: int
    peak_live_slots: int
    peak_live_bytes: int
    peak_memory_floor_holds: bool
    n_steps: int
    griewank_optimal_checkpoints: int
    griewank_min_cost_bound: float
    recomputation_factor: float
    fits_memory_budget: bool | None
    checkpoint_nodes: tuple[str, ...]
    copy_discard_reclaimable_bytes: int

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "graph_digest": self.graph_digest,
            "execution_order": list(self.execution_order),
            "strahler_register_bound": self.strahler_register_bound,
            "min_cut_live_slots": self.min_cut_live_slots,
            "min_cut_live_bytes": self.min_cut_live_bytes,
            "peak_live_slots": self.peak_live_slots,
            "peak_live_bytes": self.peak_live_bytes,
            "peak_memory_floor_holds": self.peak_memory_floor_holds,
            "n_steps": self.n_steps,
            "griewank_optimal_checkpoints": self.griewank_optimal_checkpoints,
            "griewank_min_cost_bound": self.griewank_min_cost_bound,
            "recomputation_factor": self.recomputation_factor,
            "fits_memory_budget": self.fits_memory_budget,
            "checkpoint_nodes": list(self.checkpoint_nodes),
            "copy_discard_reclaimable_bytes": self.copy_discard_reclaimable_bytes,
        }


# --------------------------------------------------------------------------- Compiler


def _unique_slot_id(base: str, reserved: set[str]) -> str:
    """Return ``base`` if unused in ``reserved``, else deterministically disambiguate."""
    if base not in reserved:
        reserved.add(base)
        return base
    suffix = 1
    while f"{base}#{suffix}" in reserved:
        suffix += 1
    chosen = f"{base}#{suffix}"
    reserved.add(chosen)
    return chosen


def arch_spec_to_taped_graph(
    spec: ArchSpec,
    *,
    bytes_per_element: int = 4,
) -> TapedArchGraph:
    """Compile an :class:`ArchSpec` into a heterogeneous Grab-Drop-Glue :class:`TapedArchGraph`.

    Identifies multi-consumer skip wires as explicit ``drop``/``grab`` tape slots (LIFO/skip
    retention), attaches analytical parameter grab slots (``BlockSpec.param_count()``), verifies
    slot dimension compatibility, and guarantees lossless round-trip via
    :meth:`TapedArchGraph.to_arch_spec`.
    """
    if not isinstance(spec, ArchSpec):
        raise ArchError(
            f"spec must be an ArchSpec, got {type(spec).__name__}",
            code="arch.invalid",
        )
    bpe = _req_int(bytes_per_element, "bytes_per_element", min_value=1)
    return _compile_arch_spec_to_taped(spec, bytes_per_element=bpe)


def _compile_arch_spec_to_taped(
    spec: ArchSpec,
    *,
    bytes_per_element: int,
    preserved_slot_meta: Mapping[str, tuple[tuple[AxisSpec, ...], int]] | None = None,
) -> TapedArchGraph:
    """Internal compiler supporting preservation of per-slot heterogeneous axes & dtypes."""
    node_map = spec.node_map()
    mod_names = {m.name for m in spec.modalities}
    reserved: set[str] = set(mod_names) | set(node_map.keys())
    slots: dict[str, TapeSlot] = {}

    def _meta_for(slot_id: str) -> tuple[tuple[AxisSpec, ...], int]:
        if preserved_slot_meta is not None and slot_id in preserved_slot_meta:
            return preserved_slot_meta[slot_id]
        return (), bytes_per_element

    # 1. Primary modality stream slots
    for m in spec.modalities:
        axes, slot_bpe = _meta_for(m.name)
        slots[m.name] = TapeSlot(
            slot_id=m.name,
            dim=m.input_dim,
            role="stream",
            axes=axes,
            bytes_per_element=slot_bpe,
            producer=None,
        )

    # 2. Primary node output stream slots
    for block in spec.nodes:
        axes, slot_bpe = _meta_for(block.node_id)
        slots[block.node_id] = TapeSlot(
            slot_id=block.node_id,
            dim=block.out_dim,
            role="stream",
            axes=axes,
            bytes_per_element=slot_bpe,
            producer=block.node_id,
        )

    # 3. Analyze consumer usage in canonical lexicographic topological order so grab/drop tape
    #    assignment is invariant to declaration order of independent DAG branches.
    in_deg: dict[str, int] = {nid: 0 for nid in node_map}
    children: dict[str, list[str]] = {nid: [] for nid in node_map}
    for nid, block in node_map.items():
        seen_parents: set[str] = set()
        for inp in block.inputs:
            if inp in node_map and inp not in seen_parents:
                seen_parents.add(inp)
                children[inp].append(nid)
                in_deg[nid] += 1
    ready_heap: list[str] = [nid for nid, deg in in_deg.items() if deg == 0]
    heapq.heapify(ready_heap)
    canonical_topo: list[str] = []
    while ready_heap:
        u = heapq.heappop(ready_heap)
        canonical_topo.append(u)
        for ch in children[u]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                heapq.heappush(ready_heap, ch)

    use_occurrences: dict[str, list[str]] = {sid: [] for sid in slots}
    for nid in canonical_topo:
        block = node_map[nid]
        for inp in block.inputs:
            use_occurrences[inp].append(nid)

    multi_use_sources: set[str] = {
        sid for sid, consumers in use_occurrences.items() if len(consumers) >= 2
    }

    # Drop tape slots emitted by multi-consumer producer morphisms
    drop_by_node: dict[str, list[TapeSlot]] = {n.node_id: [] for n in spec.nodes}
    for nid in canonical_topo:
        if nid in multi_use_sources:
            src_slot = slots[nid]
            drop_id = _unique_slot_id(f"drop:{nid}", reserved)
            drop_slot = TapeSlot(
                slot_id=drop_id,
                dim=src_slot.dim,
                role="drop",
                axes=src_slot.axes,
                bytes_per_element=src_slot.bytes_per_element,
                producer=nid,
            )
            slots[drop_id] = drop_slot
            drop_by_node[nid].append(drop_slot)

    # Grab tape slots: non-first (skip/retained) uses of multi-consumer sources + parameter slots
    grab_by_node: dict[str, list[TapeSlot]] = {n.node_id: [] for n in spec.nodes}
    first_use_seen: set[str] = set()
    grab_pairs_added: set[tuple[str, str]] = set()
    for nid in canonical_topo:
        block = node_map[nid]
        # Attach skip grabs first (for retained inputs already consumed earlier)
        for inp in block.inputs:
            if inp in multi_use_sources:
                if inp not in first_use_seen:
                    first_use_seen.add(inp)
                elif (nid, inp) not in grab_pairs_added:
                    grab_pairs_added.add((nid, inp))
                    src_slot = slots[inp]
                    grab_id = _unique_slot_id(f"grab:{nid}:{inp}", reserved)
                    grab_slot = TapeSlot(
                        slot_id=grab_id,
                        dim=src_slot.dim,
                        role="grab",
                        axes=src_slot.axes,
                        bytes_per_element=src_slot.bytes_per_element,
                        producer=src_slot.producer,
                    )
                    slots[grab_id] = grab_slot
                    grab_by_node[nid].append(grab_slot)

        # Attach parameter grab slot if this block has analytical parameters
        p_count = block.param_count()
        if p_count > 0:
            param_id = _unique_slot_id(f"param:{nid}", reserved)
            p_axes, p_bpe = _meta_for(param_id)
            param_slot = TapeSlot(
                slot_id=param_id,
                dim=p_count,
                role="param",
                axes=p_axes,
                bytes_per_element=p_bpe,
                producer=None,
            )
            slots[param_id] = param_slot
            grab_by_node[nid].append(param_slot)

    # 4. Assemble GrabDropMorphisms preserving exact spec.nodes ordering for lossless round-trip
    morphisms = tuple(
        GrabDropMorphism(
            node_id=block.node_id,
            op_kind=block.op_kind,
            input_slots=block.inputs,
            output_slot=block.node_id,
            grab_tape=tuple(grab_by_node[block.node_id]),
            drop_tape=tuple(drop_by_node[block.node_id]),
            in_dim=block.in_dim,
            out_dim=block.out_dim,
            config=_thaw_json_value(block.config),
        )
        for block in spec.nodes
    )

    return TapedArchGraph(
        name=spec.name,
        modalities=spec.modalities,
        morphisms=morphisms,
        slots=slots,
        output_slot=spec.output_node,
    )


# --------------------------------------------------------------------------- Cut-Drop-Glue Surgery


def _order_invariant_graph_digest(graph: TapedArchGraph) -> str:
    """Canonical digest invariant to morphism declaration order and cut ordering."""
    sorted_morphs = sorted(graph.morphisms, key=lambda m: m.node_id)
    sorted_mods = sorted(graph.modalities, key=lambda m: m.name)
    payload = {
        "name": graph.name,
        "modalities": [m.to_json() for m in sorted_mods],
        "morphisms": [m.to_json() for m in sorted_morphs],
        "slots": {k: graph.slots[k].to_json() for k in sorted(graph.slots)},
        "output_slot": graph.output_slot,
    }
    return canonical_digest(payload)


def _check_morphism_dims(
    morph: GrabDropMorphism,
    new_inputs: tuple[str, ...],
    dim_of: Mapping[str, int],
) -> list[str]:
    """Validate dimension congruence for ``morph`` given rewired ``new_inputs``."""
    errs: list[str] = []
    if any(inp not in dim_of for inp in new_inputs):
        return errs
    src_dims = [dim_of[inp] for inp in new_inputs]
    op = morph.op_kind
    if op == "concat":
        total = sum(src_dims)
        if total != morph.in_dim:
            errs.append(
                f"{morph.node_id} (concat): expected sum(in_dims)={morph.in_dim}, got {total}"
            )
    elif op == "add":
        for inp, d in zip(new_inputs, src_dims, strict=True):
            if d != morph.in_dim:
                errs.append(f"{morph.node_id} (add): input {inp!r} dim {d} != {morph.in_dim}")
    elif op in ("mha", "mla"):
        if src_dims[0] != morph.in_dim:
            errs.append(
                f"{morph.node_id} ({op}): query input {new_inputs[0]!r} dim "
                f"{src_dims[0]} != {morph.in_dim}"
            )
        expected_kv = int(morph.config.get("kv_dim", morph.in_dim))
        actual_kv = src_dims[1] if len(src_dims) == 2 else src_dims[0]
        if actual_kv != expected_kv:
            errs.append(f"{morph.node_id} ({op}): kv_dim {actual_kv} != expected {expected_kv}")
    elif op == "retrieval_memory":
        if src_dims[0] != morph.in_dim:
            errs.append(
                f"{morph.node_id} (retrieval_memory): query input {new_inputs[0]!r} dim "
                f"{src_dims[0]} != {morph.in_dim}"
            )
        if len(src_dims) == 2:
            expected_mem = int(morph.config.get("memory_dim", morph.in_dim))
            if src_dims[1] != expected_mem:
                errs.append(
                    f"{morph.node_id} (retrieval_memory): memory_dim {src_dims[1]} != "
                    f"expected {expected_mem}"
                )
    else:
        if src_dims[0] != morph.in_dim:
            errs.append(
                f"{morph.node_id} ({op}): input {new_inputs[0]!r} dim {src_dims[0]} != "
                f"{morph.in_dim}"
            )
    return errs


def cut_and_glue_taped_graph(
    graph: TapedArchGraph,
    cut_nodes: Sequence[str],
    *,
    glue_rewire: Mapping[str, str] | None = None,
    allow_output_cut: bool = False,
) -> CutGlueCertificate:
    """Perform formal categorical Cut + Drop + Glue surgery on a :class:`TapedArchGraph`.

    Excises ``cut_nodes``, infers unambiguous bypass wires (linear chain ``prev -> cut -> next``
    and residual skip collapse ``add(prev, cut) -> prev``) or applies explicit ``glue_rewire``,
    proves categorical congruence (zero dangling slots, exact dimension matching, exact
    copy-discard slot conservation, associative cut/glue invariance), and emits a runnable
    :class:`ArchSpec` whenever ``congruence_valid`` is ``True``.
    """
    if not isinstance(graph, TapedArchGraph):
        raise ArchError(
            f"graph must be a TapedArchGraph, got {type(graph).__name__}",
            code="arch.invalid",
        )
    if isinstance(cut_nodes, str | bytes) or not isinstance(cut_nodes, Sequence):
        raise ArchError("cut_nodes must be a sequence of node_id strings", code="arch.invalid")
    allow_out = _req_bool(allow_output_cut, "allow_output_cut")

    morph_map = graph.morphism_map()
    mod_names = {m.name for m in graph.modalities}
    slot_to_node = {m.output_slot: m.node_id for m in graph.morphisms}

    parsed_cuts: list[str] = []
    seen_cuts: set[str] = set()
    for idx, raw_nid in enumerate(cut_nodes):
        nid = _req_nonempty_str(raw_nid, f"cut_nodes[{idx}]")
        if nid not in morph_map:
            raise ArchError(
                f"cut_nodes[{idx}]={nid!r} is not a morphism node in graph {graph.name!r}",
                code="arch.invalid",
            )
        if nid not in seen_cuts:
            seen_cuts.add(nid)
            parsed_cuts.append(nid)
    cut_tuple = tuple(parsed_cuts)
    cut_set = frozenset(cut_tuple)

    explicit_rewire: dict[str, str] = {}
    if glue_rewire is not None:
        if not isinstance(glue_rewire, Mapping):
            raise ArchError("glue_rewire must be a mapping of str -> str", code="arch.invalid")
        for k, v in glue_rewire.items():
            rk = _req_nonempty_str(k, "glue_rewire key")
            rv = _req_nonempty_str(v, f"glue_rewire[{rk!r}]")
            if rk not in graph.slots and rk not in morph_map:
                raise ArchError(
                    f"glue_rewire key {rk!r} does not reference any slot in graph {graph.name!r}",
                    code="arch.invalid",
                )
            # Normalize node_id key to its output_slot if needed
            norm_k = morph_map[rk].output_slot if rk in morph_map else rk
            explicit_rewire[norm_k] = rv

    slots_before = len(graph.slots)

    # Identity cut (no nodes excised and no explicit rewires)
    if not cut_tuple and not explicit_rewire:
        arch_spec = graph.to_arch_spec()
        return CutGlueCertificate(
            source_digest=graph.digest,
            result_digest=graph.digest,
            cut_nodes=(),
            glue_rewires={},
            congruence_valid=True,
            slots_before=slots_before,
            slots_kept=slots_before,
            slots_dropped=0,
            slot_conservation_exact=True,
            associative_order_digest=_order_invariant_graph_digest(graph),
            dangling_slots=(),
            dim_mismatches=(),
            taped_graph=graph,
            arch_spec=arch_spec,
        )

    # Cut output slots set (using output_slot ids)
    valid_stream_slots = mod_names | set(slot_to_node)
    cut_slots = {morph_map[nid].output_slot for nid in cut_set}
    collapsed_slots: set[str] = set()
    collapsed_nodes: set[str] = set()
    bypass: dict[str, str] = {}
    dangling: list[str] = []
    dim_mismatches: list[str] = []
    new_inputs_for: dict[str, tuple[str, ...]] = {}

    def _resolve_target(raw_target: str) -> str | None:
        cur = morph_map[raw_target].output_slot if raw_target in morph_map else raw_target
        visited: set[str] = set()
        while cur in bypass:
            if cur in visited:
                return None
            visited.add(cur)
            cur = bypass[cur]
        if (
            cur not in graph.slots
            or cur not in valid_stream_slots
            or cur in cut_slots
            or cur in collapsed_slots
        ):
            return None
        return cur

    def _eval_add_branches(
        morph: GrabDropMorphism,
    ) -> tuple[list[tuple[str, bool]], list[str]]:
        resolved_branches: list[tuple[str, bool]] = []
        add_dangling: list[str] = []
        for inp in morph.input_slots:
            if inp in explicit_rewire:
                target = _resolve_target(explicit_rewire[inp])
                if target is None:
                    add_dangling.append(explicit_rewire[inp])
                else:
                    resolved_branches.append((target, False))
            elif inp in cut_slots or inp in collapsed_slots:
                target = _resolve_target(inp)
                if target is not None:
                    resolved_branches.append((target, True))
                else:
                    add_dangling.append(inp)
            else:
                resolved_branches.append((inp, False))
        return resolved_branches, add_dangling

    def _apply_add_quota(resolved_branches: list[tuple[str, bool]]) -> list[str]:
        # Universal k-input associative quota: emit the first quota[s] occurrences of each
        # slot s in resolved_branches order, where quota[s] = n_surv(s) if no branch to s
        # was bypassed, else max(1, n_surv(s)).
        n_surv_map: dict[str, int] = {}
        n_byp_map: dict[str, int] = {}
        for slot, is_byp in resolved_branches:
            if is_byp:
                n_byp_map[slot] = n_byp_map.get(slot, 0) + 1
            else:
                n_surv_map[slot] = n_surv_map.get(slot, 0) + 1
        quota: dict[str, int] = {}
        for slot in dict.fromkeys(s for s, _ in resolved_branches):
            ns = n_surv_map.get(slot, 0)
            nb = n_byp_map.get(slot, 0)
            quota[slot] = ns if nb == 0 else max(1, ns)
        emitted: dict[str, int] = {}
        kept: list[str] = []
        for slot, _ in resolved_branches:
            cnt = emitted.get(slot, 0)
            if cnt < quota[slot]:
                emitted[slot] = cnt + 1
                kept.append(slot)
        return kept

    # Phase 1: Fixed-point resolution of bypasses and collapsed add nodes, ensuring invariance
    # to declaration order of independent DAG branches even under forward glue_rewires.
    max_fp_iters = len(graph.morphisms) + 1
    for _ in range(max_fp_iters):
        changed = False
        for nid in graph.topological_order:
            morph = morph_map[nid]
            out_s = morph.output_slot

            if nid in cut_set:
                target: str | None = None
                if out_s in explicit_rewire:
                    target = _resolve_target(explicit_rewire[out_s])
                elif len(morph.input_slots) == 1:
                    inp0 = morph.input_slots[0]
                    target = _resolve_target(explicit_rewire.get(inp0, inp0))
                elif morph.op_kind == "add":
                    # Unambiguously bypass a cut add only if every input resolves and all
                    # converge to one unique surviving slot.
                    origins: list[str] = []
                    all_resolved = True
                    for inp in morph.input_slots:
                        res = _resolve_target(explicit_rewire.get(inp, inp))
                        if res is None:
                            all_resolved = False
                            break
                        if res not in origins:
                            origins.append(res)
                    if all_resolved and len(origins) == 1:
                        target = origins[0]
                if target is not None and target != out_s and bypass.get(out_s) != target:
                    bypass[out_s] = target
                    changed = True
                continue

            if nid in collapsed_nodes:
                cur_byp = bypass.get(out_s)
                if cur_byp is not None:
                    refreshed = _resolve_target(cur_byp)
                    if refreshed is not None and refreshed != out_s and refreshed != cur_byp:
                        bypass[out_s] = refreshed
                        changed = True
                continue

            if morph.op_kind == "add":
                resolved_branches, add_dangling = _eval_add_branches(morph)
                if not add_dangling:
                    kept_branches = _apply_add_quota(resolved_branches)
                    if len(kept_branches) == 1:
                        collapse_target = _resolve_target(kept_branches[0])
                        if collapse_target is not None and collapse_target != out_s:
                            collapsed_slots.add(out_s)
                            collapsed_nodes.add(nid)
                            bypass[out_s] = collapse_target
                            changed = True

        if not changed:
            break

    # Phase 2: Resolve final surviving inputs and dangling slots from converged state
    for nid in graph.topological_order:
        morph = morph_map[nid]
        out_s = morph.output_slot

        if nid in cut_set:
            if out_s in explicit_rewire and _resolve_target(explicit_rewire[out_s]) is None:
                dangling.append(explicit_rewire[out_s])
            continue

        if nid in collapsed_nodes:
            continue

        if morph.op_kind == "add":
            resolved_branches, add_dangling = _eval_add_branches(morph)
            if add_dangling:
                dangling.extend(add_dangling)
                kept_partial = [slot for slot, _ in resolved_branches]
                new_inputs_for[nid] = tuple(kept_partial) if kept_partial else morph.input_slots
            else:
                new_inputs_for[nid] = tuple(_apply_add_quota(resolved_branches))
        else:
            rewired_inps: list[str] = []
            for inp in morph.input_slots:
                if inp in explicit_rewire:
                    target = _resolve_target(explicit_rewire[inp])
                    if target is None:
                        dangling.append(explicit_rewire[inp])
                        rewired_inps.append(inp)
                    else:
                        rewired_inps.append(target)
                elif inp in cut_slots or inp in collapsed_slots:
                    target = _resolve_target(inp)
                    if target is not None:
                        rewired_inps.append(target)
                    else:
                        dangling.append(inp)
                        rewired_inps.append(inp)
                else:
                    rewired_inps.append(inp)
            new_inputs_for[nid] = tuple(rewired_inps)

    excised_nodes = cut_set | collapsed_nodes
    surviving_morphs = tuple(m for m in graph.morphisms if m.node_id not in excised_nodes)
    surviving_out_slots = {m.output_slot for m in surviving_morphs}
    surviving_available_slots = mod_names | surviving_out_slots

    # Check output_slot resolution
    new_output_slot: str | None = graph.output_slot
    if graph.output_slot in cut_slots and not allow_out:
        dangling.append(graph.output_slot)
        new_output_slot = None
    elif graph.output_slot in cut_slots or graph.output_slot in collapsed_slots:
        resolved_out = _resolve_target(graph.output_slot)
        if resolved_out is None or resolved_out not in surviving_out_slots:
            dangling.append(graph.output_slot)
            new_output_slot = None
        else:
            new_output_slot = resolved_out

    if not surviving_morphs:
        if graph.output_slot not in dangling:
            dangling.append(graph.output_slot)
        new_output_slot = None

    # Validate every explicit glue_rewire target even when src_slot has no surviving consumer
    for dst_slot in explicit_rewire.values():
        resolved_dst = _resolve_target(dst_slot)
        if resolved_dst is None or resolved_dst not in surviving_available_slots:
            dangling.append(dst_slot)

    # Validate surviving inputs exist and match dimensions
    dim_of: dict[str, int] = {m.name: m.input_dim for m in graph.modalities}
    for m in surviving_morphs:
        dim_of[m.output_slot] = m.out_dim

    for m in surviving_morphs:
        inps = new_inputs_for[m.node_id]
        for inp in inps:
            if inp not in surviving_available_slots and inp not in dangling:
                dangling.append(inp)
        dim_mismatches.extend(_check_morphism_dims(m, inps, dim_of))

    # Canonical order-invariant deduplication of diagnostics
    dangling_tuple = tuple(sorted(set(dangling)))
    dim_mismatch_tuple = tuple(sorted(set(dim_mismatches)))

    # Active glue rewires mapping (only slots actually excised/rewired -> surviving targets)
    final_rewires: dict[str, str] = {}
    for k in bypass:
        res = _resolve_target(k)
        if res is not None and res in surviving_available_slots:
            final_rewires[k] = res
    for k, v in explicit_rewire.items():
        if k not in final_rewires:
            res = _resolve_target(v)
            if res is not None and res in surviving_available_slots:
                final_rewires[k] = res

    # Kahn cycle detection on the rewired surviving graph BEFORE constructing ArchSpec
    surviving_idx_by_slot: dict[str, int] = {
        m.output_slot: idx for idx, m in enumerate(surviving_morphs)
    }
    n_surv = len(surviving_morphs)
    cyc_in_deg = [0] * n_surv
    cyc_children: list[list[int]] = [[] for _ in range(n_surv)]
    has_cycle = False
    for idx, m in enumerate(surviving_morphs):
        seen_deps: set[int] = set()
        for inp in new_inputs_for[m.node_id]:
            dep_idx = surviving_idx_by_slot.get(inp)
            if dep_idx is None:
                continue
            if dep_idx == idx:
                has_cycle = True
                continue
            if dep_idx not in seen_deps:
                seen_deps.add(dep_idx)
                cyc_children[dep_idx].append(idx)
                cyc_in_deg[idx] += 1

    kahn_q: deque[int] = deque(i for i in range(n_surv) if cyc_in_deg[i] == 0)
    visited_cnt = 0
    while kahn_q:
        u = kahn_q.popleft()
        visited_cnt += 1
        for ch in cyc_children[u]:
            cyc_in_deg[ch] -= 1
            if cyc_in_deg[ch] == 0:
                kahn_q.append(ch)
    if visited_cnt != n_surv:
        has_cycle = True

    if dangling_tuple or dim_mismatch_tuple or new_output_slot is None or has_cycle:
        # Compute exact accounting of dropped vs remaining slots on the source graph
        excised_slot_ids: set[str] = set()
        for m in graph.morphisms:
            if m.node_id in excised_nodes:
                excised_slot_ids.add(m.output_slot)
                for s in (*m.grab_tape, *m.drop_tape):
                    excised_slot_ids.add(s.slot_id)
        dropped_cnt = len(excised_slot_ids & set(graph.slots))
        kept_cnt = slots_before - dropped_cnt
        return CutGlueCertificate(
            source_digest=graph.digest,
            result_digest="",
            cut_nodes=cut_tuple,
            glue_rewires=final_rewires,
            congruence_valid=False,
            slots_before=slots_before,
            slots_kept=kept_cnt,
            slots_dropped=dropped_cnt,
            slot_conservation_exact=(slots_before == kept_cnt + dropped_cnt),
            associative_order_digest=canonical_digest(
                {
                    "source_digest": _order_invariant_graph_digest(graph),
                    "cut_nodes": sorted(cut_set),
                    "glue_rewires": {k: explicit_rewire[k] for k in sorted(explicit_rewire)},
                    "congruence_valid": False,
                }
            ),
            dangling_slots=dangling_tuple,
            dim_mismatches=dim_mismatch_tuple,
            taped_graph=None,
            arch_spec=None,
            slots_added=0,
        )

    # Build the resulting ArchSpec and recompile into canonical TapedArchGraph preserving slot meta
    slot_to_arch_id: dict[str, str] = {m.name: m.name for m in graph.modalities}
    for m in surviving_morphs:
        slot_to_arch_id[m.output_slot] = m.node_id

    new_blocks: list[BlockSpec] = []
    for m in surviving_morphs:
        if m.op_kind not in _OP_KIND_SET:
            raise ArchError(
                f"surviving morphism {m.node_id!r} op_kind {m.op_kind!r} is not a valid OpKind",
                code="arch.invalid",
            )
        mapped_inps = tuple(slot_to_arch_id[inp] for inp in new_inputs_for[m.node_id])
        new_blocks.append(
            BlockSpec(
                node_id=m.node_id,
                op_kind=m.op_kind,
                inputs=mapped_inps,
                in_dim=m.in_dim,
                out_dim=m.out_dim,
                config=_thaw_json_value(m.config),
            )
        )

    new_output_node = slot_to_node[new_output_slot]
    new_spec = ArchSpec(
        name=graph.name,
        modalities=graph.modalities,
        nodes=tuple(new_blocks),
        output_node=new_output_node,
    )

    # Preserve heterogeneous axes / bytes_per_element metadata from surviving slots
    default_bpe = next(iter(graph.slots.values())).bytes_per_element
    preserved_meta: dict[str, tuple[tuple[AxisSpec, ...], int]] = {}
    for mod in graph.modalities:
        s = graph.slots[mod.name]
        preserved_meta[mod.name] = (s.axes, s.bytes_per_element)
    for morph in surviving_morphs:
        s = graph.slots[morph.output_slot]
        preserved_meta[morph.node_id] = (s.axes, s.bytes_per_element)
        for gslot in morph.grab_tape:
            if gslot.role == "param":
                preserved_meta[f"param:{morph.node_id}"] = (gslot.axes, gslot.bytes_per_element)

    new_taped = _compile_arch_spec_to_taped(
        new_spec,
        bytes_per_element=default_bpe,
        preserved_slot_meta=preserved_meta,
    )

    before_ids = set(graph.slots)
    after_ids = set(new_taped.slots)
    slots_kept = len(before_ids & after_ids)
    slots_dropped = len(before_ids - after_ids)
    slots_added = len(after_ids - before_ids)
    conservation_exact = (
        slots_before == slots_kept + slots_dropped
        and len(new_taped.slots) == slots_kept + slots_added
    )

    return CutGlueCertificate(
        source_digest=graph.digest,
        result_digest=new_taped.digest,
        cut_nodes=cut_tuple,
        glue_rewires=final_rewires,
        congruence_valid=True,
        slots_before=slots_before,
        slots_kept=slots_kept,
        slots_dropped=slots_dropped,
        slot_conservation_exact=conservation_exact,
        associative_order_digest=_order_invariant_graph_digest(new_taped),
        dangling_slots=(),
        dim_mismatches=(),
        taped_graph=new_taped,
        arch_spec=new_spec,
        slots_added=slots_added,
    )


# --------------------------------------------------------------------------- Pebble-Memory Engine


def _simulate_pebble_order(
    order: Sequence[int],
    *,
    n_seeds: int,
    sizes: tuple[int, ...],
    unique_inputs: tuple[tuple[int, ...], ...],
    consumer_counts: tuple[int, ...],
    pinned_flags: tuple[bool, ...],
) -> tuple[int, int]:
    """Return ``(peak_live_bytes, peak_live_slots)`` for a topological order."""
    rem = list(consumer_counts)
    live: set[int] = {i for i in range(n_seeds) if pinned_flags[i] or rem[i] > 0}
    cur_bytes = sum(sizes[i] for i in live)
    cur_slots = len(live)

    peak_bytes = cur_bytes
    peak_slots = cur_slots

    for node_idx in order:
        out_tid = n_seeds + node_idx
        if cur_bytes > peak_bytes:
            peak_bytes = cur_bytes
        if cur_slots > peak_slots:
            peak_slots = cur_slots

        # Reclaim dead inputs (copy-discard slot reclamation) on final consumption
        for inp_tid in unique_inputs[node_idx]:
            rem[inp_tid] -= 1
            if rem[inp_tid] == 0 and not pinned_flags[inp_tid]:
                live.discard(inp_tid)
                cur_bytes -= sizes[inp_tid]
                cur_slots -= 1

        # Output occupies a live slot during write
        write_bytes = cur_bytes + sizes[out_tid]
        write_slots = cur_slots + 1
        if write_bytes > peak_bytes:
            peak_bytes = write_bytes
        if write_slots > peak_slots:
            peak_slots = write_slots

        if pinned_flags[out_tid] or rem[out_tid] > 0:
            live.add(out_tid)
            cur_bytes += sizes[out_tid]
            cur_slots += 1

    final_pinned = {i for i, flag in enumerate(pinned_flags) if flag}
    final_bytes = sum(sizes[i] for i in final_pinned)
    final_slots = len(final_pinned)
    if final_bytes > peak_bytes:
        peak_bytes = final_bytes
    if final_slots > peak_slots:
        peak_slots = final_slots

    return peak_bytes, peak_slots


def _exact_minimax_pebble_dp(
    *,
    n_nodes: int,
    n_seeds: int,
    weights: tuple[int, ...],
    unique_inputs: tuple[tuple[int, ...], ...],
    dep_node_masks: tuple[int, ...],
    consumer_masks: tuple[int, ...],
    pinned_flags: tuple[bool, ...],
) -> tuple[int, tuple[int, ...]]:
    """Exact minimax Dijkstra/DP minimizing peak live weight over all topological orders."""
    full_mask = (1 << n_nodes) - 1
    init_live = sum(
        weights[i]
        for i in range(n_seeds)
        if pinned_flags[i] or (consumer_masks[i] & full_mask) != 0
    )
    final_pinned = sum(weights[i] for i, flag in enumerate(pinned_flags) if flag)
    start_peak = init_live if init_live >= final_pinned else final_pinned

    best_peak: dict[int, int] = {0: start_peak}
    live_at: dict[int, int] = {0: init_live}
    parent: dict[int, tuple[int, int]] = {}
    heap: list[tuple[int, int, int]] = [(start_peak, 0, 0)]

    while heap:
        cur_peak, neg_cnt, done = heapq.heappop(heap)
        if cur_peak > best_peak.get(done, cur_peak + 1):
            continue
        if done == full_mask:
            rev: list[int] = []
            cur = full_mask
            while cur != 0:
                prev, chosen = parent[cur]
                rev.append(chosen)
                cur = prev
            rev.reverse()
            return cur_peak, tuple(rev)

        cur_live = live_at[done]
        remaining = full_mask ^ done
        next_neg = neg_cnt - 1

        for i in range(n_nodes):
            bit = 1 << i
            if done & bit:
                continue
            if (dep_node_masks[i] & done) != dep_node_masks[i]:
                continue

            rem_after = remaining ^ bit
            reclaimed = 0
            for u in unique_inputs[i]:
                if not pinned_flags[u] and (consumer_masks[u] & rem_after) == 0:
                    reclaimed += weights[u]

            out_tid = n_seeds + i
            out_w = weights[out_tid]
            later_w = cur_live - reclaimed
            write_w = later_w + out_w
            step_peak = cur_live if cur_live >= write_w else write_w
            new_peak = cur_peak if cur_peak >= step_peak else step_peak

            nxt = done | bit
            prev_best = best_peak.get(nxt)
            if prev_best is None or new_peak < prev_best:
                best_peak[nxt] = new_peak
                parent[nxt] = (done, i)
                if nxt not in live_at:
                    keep_out = pinned_flags[out_tid] or (consumer_masks[out_tid] & rem_after) != 0
                    live_at[nxt] = later_w + (out_w if keep_out else 0)
                heapq.heappush(heap, (new_peak, next_neg, nxt))

    raise ArchError("cyclic computation graph detected during pebbling", code="arch.cycle")


def _sethi_ullman_dfs_order(
    *,
    n_nodes: int,
    n_seeds: int,
    out_node_idx: int,
    strahler_nodes: tuple[int, ...],
    sizes: tuple[int, ...],
    dep_nodes: tuple[tuple[int, ...], ...],
    node_ids: tuple[str, ...],
) -> tuple[int, ...]:
    """Iterative Sethi-Ullman post-order visiting higher-Strahler dependencies first."""
    visited = [False] * n_nodes
    order: list[int] = []

    def _dfs_from(root: int) -> None:
        if visited[root]:
            return
        stack: list[tuple[int, bool]] = [(root, False)]
        while stack:
            u, expanded = stack.pop()
            if expanded:
                if not visited[u]:
                    visited[u] = True
                    order.append(u)
                continue
            if visited[u]:
                continue
            stack.append((u, True))
            # Push ascending by (Strahler, output bytes, reverse node_id) so the highest-Strahler
            # dependency is popped and evaluated first.
            deps_sorted = sorted(
                (d for d in dep_nodes[u] if not visited[d]),
                key=lambda d: (strahler_nodes[d], sizes[n_seeds + d], node_ids[d]),
            )
            for d in deps_sorted:
                stack.append((d, False))

    _dfs_from(out_node_idx)
    remaining = sorted(
        (i for i in range(n_nodes) if not visited[i]),
        key=lambda i: (-strahler_nodes[i], -sizes[n_seeds + i], node_ids[i]),
    )
    for root in remaining:
        _dfs_from(root)
    return tuple(order)


def _greedy_min_live_order(
    *,
    n_nodes: int,
    n_seeds: int,
    sizes: tuple[int, ...],
    unique_inputs: tuple[tuple[int, ...], ...],
    dep_nodes: tuple[tuple[int, ...], ...],
    node_children: tuple[tuple[int, ...], ...],
    consumer_counts: tuple[int, ...],
    pinned_flags: tuple[bool, ...],
    strahler_rank: tuple[int, ...],
) -> tuple[int, ...]:
    """Greedy minimum-peak / Sethi-Ullman Strahler tie-broken order for large DAGs (``n > 18``)."""
    in_deg = [len(deps) for deps in dep_nodes]
    rem = list(consumer_counts)
    ready: set[int] = {i for i in range(n_nodes) if in_deg[i] == 0}
    cur_live = sum(sizes[i] for i in range(n_seeds) if pinned_flags[i] or rem[i] > 0)
    order: list[int] = []

    while ready:
        best_i = -1
        best_key: tuple[int, int, int, int, int] | None = None
        for i in ready:
            reclaimed = sum(
                sizes[u] for u in unique_inputs[i] if not pinned_flags[u] and rem[u] == 1
            )
            out_tid = n_seeds + i
            out_b = sizes[out_tid]
            write_live = cur_live - reclaimed + out_b
            keep_out = pinned_flags[out_tid] or rem[out_tid] > 0
            net_delta = (out_b if keep_out else 0) - reclaimed
            key = (write_live, net_delta, -reclaimed, strahler_rank[i], i)
            if best_key is None or key < best_key:
                best_key = key
                best_i = i

        ready.remove(best_i)
        order.append(best_i)
        for u in unique_inputs[best_i]:
            rem[u] -= 1
            if rem[u] == 0 and not pinned_flags[u]:
                cur_live -= sizes[u]
        out_tid = n_seeds + best_i
        if pinned_flags[out_tid] or rem[out_tid] > 0:
            cur_live += sizes[out_tid]
        for child in node_children[best_i]:
            in_deg[child] -= 1
            if in_deg[child] == 0:
                ready.add(child)

    return tuple(order)


def _compute_strahler_numbers(
    *,
    n_nodes: int,
    n_seeds: int,
    kahn_order: tuple[int, ...],
    unique_inputs: tuple[tuple[int, ...], ...],
) -> tuple[int, tuple[int, ...]]:
    """Exact Sethi-Ullman / Strahler register numbers (``S(h) = h + 1`` on binary trees)."""
    # Seeds (input leaves) have Strahler number 1
    strahler: list[int] = [1] * (n_seeds + n_nodes)
    for node_idx in kahn_order:
        inps = unique_inputs[node_idx]
        if not inps:
            strahler[n_seeds + node_idx] = 1
            continue
        child_vals = sorted((strahler[u] for u in inps), reverse=True)
        val = 1
        for rank, s_j in enumerate(child_vals):
            cand = s_j + rank
            if cand > val:
                val = cand
        strahler[n_seeds + node_idx] = val
    node_strahler = tuple(strahler[n_seeds:])
    return max(node_strahler), node_strahler


def _certified_skip_cut_lower_bound(
    *,
    n_nodes: int,
    n_seeds: int,
    kahn_order: tuple[int, ...],
    unique_inputs: tuple[tuple[int, ...], ...],
    dep_nodes: tuple[tuple[int, ...], ...],
    node_children: tuple[tuple[int, ...], ...],
    consumer_nodes: tuple[frozenset[int], ...],
    pinned_flags: tuple[bool, ...],
) -> int:
    """Certified universal lower bound on simultaneous live slots across all topological orders."""
    active_seeds = sum(1 for i in range(n_seeds) if pinned_flags[i] or len(consumer_nodes[i]) > 0)
    pinned_cnt = sum(1 for flag in pinned_flags if flag)
    lb = max(1, active_seeds, pinned_cnt)

    # Strict ancestors (tensor ids) of each node
    ancestors: list[set[int]] = [set() for _ in range(n_nodes)]
    for u in kahn_order:
        anc: set[int] = set(unique_inputs[u])
        for d in dep_nodes[u]:
            anc.update(ancestors[d])
        ancestors[u] = anc

    # Strict descendants (node indices) of each node
    descendants: list[set[int]] = [set() for _ in range(n_nodes)]
    for u in reversed(kahn_order):
        desc: set[int] = set(node_children[u])
        for ch in node_children[u]:
            desc.update(descendants[ch])
        descendants[u] = desc

    for u in range(n_nodes):
        desc_u = descendants[u]
        crossing: set[int] = set()
        for anc_tid in ancestors[u]:
            if pinned_flags[anc_tid] or (consumer_nodes[anc_tid] & desc_u):
                crossing.add(anc_tid)
        # Before u executes, all unique_inputs[u] and crossing ancestors are live simultaneously
        pre_cut = len(crossing | set(unique_inputs[u]))
        # Immediately after u writes, u (if needed) and crossing ancestors are live simultaneously
        out_tid = n_seeds + u
        post_cut = len(crossing) + (1 if (pinned_flags[out_tid] or consumer_nodes[out_tid]) else 0)
        if pre_cut > lb:
            lb = pre_cut
        if post_cut > lb:
            lb = post_cut

    return lb


def pebble_memory_schedule(
    spec_or_graph: ArchSpec | TapedArchGraph,
    *,
    memory_budget_bytes: int | None = None,
    bytes_per_element: int = 4,
    seq_len: int = 1,
    batch_size: int = 1,
) -> PebbleScheduleReport:
    """Compute formal DAG pebbling memory bounds, optimal schedule, and Griewank checkpoints.

    Computes:

    1. Exact Sethi-Ullman Strahler register bound (``S(h) = h + 1`` on binary expression trees);
    2. Exact min-peak topological schedule via minimax Dijkstra/DP for ``n <= 18`` (and greedy
       min-live-bytes topological scheduling for larger DAGs) with copy-discard slot reclamation;
    3. Exact cut live memory floor ``|S| * w_min <= M_peak`` (``peak_memory_floor_holds``);
    4. Exact Griewank ``sqrt(T)`` checkpointing tradeoff ``M + T / M >= 2 * sqrt(T)`` with
       optimal checkpoint count ``M* = max(1, round(sqrt(T)))`` (constrained by
       ``memory_budget_bytes`` when supplied).
    """
    bpe = _req_int(bytes_per_element, "bytes_per_element", min_value=1)
    sl = _req_int(seq_len, "seq_len", min_value=1)
    bs = _req_int(batch_size, "batch_size", min_value=1)
    budget: int | None = None
    if memory_budget_bytes is not None:
        budget = _req_int(memory_budget_bytes, "memory_budget_bytes", min_value=0)

    if isinstance(spec_or_graph, ArchSpec):
        graph = arch_spec_to_taped_graph(spec_or_graph, bytes_per_element=bpe)
    elif isinstance(spec_or_graph, TapedArchGraph):
        graph = spec_or_graph
    else:
        raise ArchError(
            f"spec_or_graph must be an ArchSpec or TapedArchGraph, "
            f"got {type(spec_or_graph).__name__}",
            code="arch.invalid",
        )

    seed_slots = tuple(m.name for m in graph.modalities)
    morphs = graph.morphisms
    n_seeds = len(seed_slots)
    n_nodes = len(morphs)

    slot_to_tid: dict[str, int] = {s: i for i, s in enumerate(seed_slots)}
    node_id_to_idx: dict[str, int] = {}
    for idx, morph in enumerate(morphs):
        slot_to_tid[morph.output_slot] = n_seeds + idx
        node_id_to_idx[morph.node_id] = idx

    sizes = tuple(graph.slots[s].slot_bytes(seq_len=sl, batch_size=bs) for s in seed_slots) + tuple(
        graph.slots[m.output_slot].slot_bytes(seq_len=sl, batch_size=bs) for m in morphs
    )

    unique_inputs_list: list[tuple[int, ...]] = []
    dep_nodes_list: list[tuple[int, ...]] = []
    children_sets: list[list[int]] = [[] for _ in range(n_nodes)]
    consumer_sets: list[set[int]] = [set() for _ in range(n_seeds + n_nodes)]

    for idx, morph in enumerate(morphs):
        u_inps = tuple(dict.fromkeys(slot_to_tid[inp] for inp in morph.input_slots))
        unique_inputs_list.append(u_inps)
        deps: list[int] = []
        for tid in u_inps:
            consumer_sets[tid].add(idx)
            if tid >= n_seeds:
                d_idx = tid - n_seeds
                deps.append(d_idx)
                children_sets[d_idx].append(idx)
        dep_nodes_list.append(tuple(deps))

    unique_inputs = tuple(unique_inputs_list)
    dep_nodes = tuple(dep_nodes_list)
    node_children = tuple(tuple(ch) for ch in children_sets)
    consumer_nodes = tuple(frozenset(cs) for cs in consumer_sets)
    consumer_counts = tuple(len(cs) for cs in consumer_sets)

    out_tid = slot_to_tid[graph.output_slot]
    pinned_flags = tuple(tid == out_tid for tid in range(n_seeds + n_nodes))
    kahn_order = tuple(node_id_to_idx[nid] for nid in graph.topological_order)

    # 1. Exact Sethi-Ullman Strahler numbers
    strahler_bound, strahler_nodes = _compute_strahler_numbers(
        n_nodes=n_nodes,
        n_seeds=n_seeds,
        kahn_order=kahn_order,
        unique_inputs=unique_inputs,
    )

    # 2. Certified universal skip-cut lower bound on live slots
    lb_slots = _certified_skip_cut_lower_bound(
        n_nodes=n_nodes,
        n_seeds=n_seeds,
        kahn_order=kahn_order,
        unique_inputs=unique_inputs,
        dep_nodes=dep_nodes,
        node_children=node_children,
        consumer_nodes=consumer_nodes,
        pinned_flags=pinned_flags,
    )

    # 3. Min-peak topological schedule (exact DP for n <= 18, greedy + baseline for n > 18)
    if n_nodes <= _EXACT_PEBBLE_THRESHOLD:
        dep_masks = tuple(sum(1 << d for d in deps) for deps in dep_nodes)
        cons_masks = tuple(sum(1 << c for c in cs) for cs in consumer_nodes)
        _, best_order_idx = _exact_minimax_pebble_dp(
            n_nodes=n_nodes,
            n_seeds=n_seeds,
            weights=sizes,
            unique_inputs=unique_inputs,
            dep_node_masks=dep_masks,
            consumer_masks=cons_masks,
            pinned_flags=pinned_flags,
        )
        peak_bytes, peak_slots = _simulate_pebble_order(
            best_order_idx,
            n_seeds=n_seeds,
            sizes=sizes,
            unique_inputs=unique_inputs,
            consumer_counts=consumer_counts,
            pinned_flags=pinned_flags,
        )

        # Exact min-cut live slots over all topological orders
        uniform_widths = len(set(sizes)) == 1
        if uniform_widths or peak_slots == lb_slots:
            min_cut_slots = peak_slots
        else:
            unit_weights = tuple(1 for _ in range(n_seeds + n_nodes))
            exact_min_slots, _ = _exact_minimax_pebble_dp(
                n_nodes=n_nodes,
                n_seeds=n_seeds,
                weights=unit_weights,
                unique_inputs=unique_inputs,
                dep_node_masks=dep_masks,
                consumer_masks=cons_masks,
                pinned_flags=pinned_flags,
            )
            min_cut_slots = max(lb_slots, exact_min_slots)
    else:
        node_ids = tuple(m.node_id for m in morphs)
        su_order_idx = _sethi_ullman_dfs_order(
            n_nodes=n_nodes,
            n_seeds=n_seeds,
            out_node_idx=out_tid - n_seeds,
            strahler_nodes=strahler_nodes,
            sizes=sizes,
            dep_nodes=dep_nodes,
            node_ids=node_ids,
        )
        su_rank_list = [0] * n_nodes
        for pos, n_idx in enumerate(su_order_idx):
            su_rank_list[n_idx] = pos
        greedy_idx = _greedy_min_live_order(
            n_nodes=n_nodes,
            n_seeds=n_seeds,
            sizes=sizes,
            unique_inputs=unique_inputs,
            dep_nodes=dep_nodes,
            node_children=node_children,
            consumer_counts=consumer_counts,
            pinned_flags=pinned_flags,
            strahler_rank=tuple(su_rank_list),
        )
        candidates = (greedy_idx, su_order_idx, kahn_order)
        best_order_idx = greedy_idx
        peak_bytes, peak_slots = _simulate_pebble_order(
            greedy_idx,
            n_seeds=n_seeds,
            sizes=sizes,
            unique_inputs=unique_inputs,
            consumer_counts=consumer_counts,
            pinned_flags=pinned_flags,
        )
        for cand_order in candidates[1:]:
            c_bytes, c_slots = _simulate_pebble_order(
                cand_order,
                n_seeds=n_seeds,
                sizes=sizes,
                unique_inputs=unique_inputs,
                consumer_counts=consumer_counts,
                pinned_flags=pinned_flags,
            )
            if (c_bytes, c_slots) < (peak_bytes, peak_slots):
                best_order_idx = cand_order
                peak_bytes, peak_slots = c_bytes, c_slots
        min_cut_slots = min(lb_slots, peak_slots)

    execution_order = tuple(morphs[i].node_id for i in best_order_idx)

    # 4. Exact cut live memory floor: |S| * w_min <= M_peak
    active_slot_sizes = [
        sizes[tid]
        for tid in range(n_seeds + n_nodes)
        if tid >= n_seeds or pinned_flags[tid] or consumer_counts[tid] > 0
    ]
    w_min = min(active_slot_sizes) if active_slot_sizes else min(sizes)
    min_cut_bytes = min_cut_slots * w_min
    floor_holds = min_cut_bytes <= peak_bytes

    # 5. Copy-discard slot reclamation savings (active trace bytes - peak live bytes)
    total_stream_bytes = sum(active_slot_sizes)
    reclaimable_bytes = max(0, total_stream_bytes - peak_bytes)

    # 6. Exact Griewank sqrt(T) checkpointing tradeoff: M + T / M >= 2 * sqrt(T)
    t_steps = n_nodes
    m_unconstrained = max(1, min(t_steps, round(math.sqrt(t_steps))))
    if budget is not None:
        node_sizes = [sizes[n_seeds + i] for i in best_order_idx]
        max_ckpt_bytes = max(node_sizes)
        max_allowed_ckpts = budget // max_ckpt_bytes if max_ckpt_bytes > 0 else t_steps
        m_star = max(1, min(m_unconstrained, max_allowed_ckpts))
        fits_budget: bool | None = peak_bytes <= budget
    else:
        m_star = m_unconstrained
        fits_budget = None

    griewank_min_bound = _canonical_zero(2.0 * math.sqrt(t_steps))
    recomp_factor = _canonical_zero(1.0 + (t_steps - m_star) / float(t_steps))
    ckpt_indices = [(k * t_steps) // m_star for k in range(m_star)]
    checkpoint_nodes = tuple(execution_order[idx] for idx in ckpt_indices)

    return PebbleScheduleReport(
        graph_digest=graph.digest,
        execution_order=execution_order,
        strahler_register_bound=strahler_bound,
        min_cut_live_slots=min_cut_slots,
        min_cut_live_bytes=min_cut_bytes,
        peak_live_slots=peak_slots,
        peak_live_bytes=peak_bytes,
        peak_memory_floor_holds=floor_holds,
        n_steps=t_steps,
        griewank_optimal_checkpoints=m_star,
        griewank_min_cost_bound=griewank_min_bound,
        recomputation_factor=recomp_factor,
        fits_memory_budget=fits_budget,
        checkpoint_nodes=checkpoint_nodes,
        copy_discard_reclaimable_bytes=reclaimable_bytes,
    )
