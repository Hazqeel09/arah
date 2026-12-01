"""Exact one-shot DAG live-buffer pebbling scheduler and step-aware mixed-precision planner (TGT.3).

* :func:`minimum_live_buffer_schedule`: generalizes exact minimum-register DAG pebbling to
  arbitrary tensor byte sizes. For DAGs with ``<= exact_threshold`` (default ``18``) internal
  nodes, runs exact minimax Dijkstra/DP over executed node subsets to find the globally
  optimal topological execution order minimizing peak live buffer bytes (matching exact
  register count when all tensors have unit size ``1``). For larger DAGs, combines
  highest-reclaim greedy and bottom-up Sethi-Ullman heuristics against the baseline order
  with a certified lower bound ``lower_bound_bytes``.
* :func:`plan_step_aware_precision`: combines Lean-verified two-stage precision drift
  (:func:`arah.claim.two_layer.hybrid_precision_drift`) with Amdahl speedup bounds
  (:func:`arah.tgt.roofline.amdahl_speedup_bound`) to choose the optimal fast-to-precise
  tail promotion boundary ``k_switch``.

Off-POSIX safe: pure Python standard library at import time (zero eager ``torch``,
``arah.store``, or ``fcntl`` imports).
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from arah._canonical import canonical_digest
from arah.errors import TargetError
from arah.tgt.profile import (
    TargetProfile,
    _req_bool,
    _req_int,
    _req_nonempty_str,
    _req_nonneg_float,
    _req_pos_float,
)
from arah.tgt.roofline import _fraction_round_up, _fraction_to_float, amdahl_speedup_bound

__all__ = [
    "DTYPE_UNIT_ROUNDOFF",
    "DAGNode",
    "DAGScheduleResult",
    "StepPrecisionSchedule",
    "StepPrecisionSpec",
    "minimum_live_buffer_schedule",
    "plan_step_aware_precision",
]

_INVALID = "tgt.invalid"
_OVERFLOW = "tgt.overflow"
_CYCLE = "tgt.cycle"
_MISSING_INPUT = "tgt.missing_input"

_DEFAULT_EXACT_THRESHOLD = 18

# Exact dyadic unit roundoffs / quantization half-steps for supported precision levels.
_DTYPE_ROUNDOFF_TABLE: dict[str, float] = {
    "fp64": 2.0**-53,
    "float64": 2.0**-53,
    "fp32": 2.0**-24,
    "float32": 2.0**-24,
    "fp16": 2.0**-11,
    "float16": 2.0**-11,
    "bf16": 2.0**-8,
    "bfloat16": 2.0**-8,
    "fp8": 2.0**-4,
    "float8_e4m3fn": 2.0**-4,
    "int8": 2.0**-7,
    "int4": 2.0**-3,
}

DTYPE_UNIT_ROUNDOFF: Mapping[str, float] = MappingProxyType(_DTYPE_ROUNDOFF_TABLE)

_DTYPE_BYTES_PER_ELEM: dict[str, float] = {
    "fp64": 8.0,
    "float64": 8.0,
    "fp32": 4.0,
    "float32": 4.0,
    "fp16": 2.0,
    "float16": 2.0,
    "bf16": 2.0,
    "bfloat16": 2.0,
    "fp8": 1.0,
    "float8_e4m3fn": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}

_DAG_NODE_KEYS = frozenset({"node_id", "inputs", "output_bytes"})

_DAG_RESULT_KEYS = frozenset(
    {
        "execution_order",
        "peak_live_bytes",
        "peak_live_tensors",
        "baseline_order_peak_bytes",
        "bytes_saved",
        "lower_bound_bytes",
        "exact_optimal",
        "fits_vram",
        "vram_budget_bytes",
    }
)

_STEP_SPEC_KEYS = frozenset(
    {
        "step_lipschitz",
        "step_magnitudes",
        "stage1_err",
        "max_allowed_drift",
        "fast_dtype",
        "precise_dtype",
        "fast_u",
        "precise_u",
    }
)

_STEP_SCHEDULE_KEYS = frozenset(
    {
        "n_steps",
        "k_switch",
        "fast_steps",
        "precise_steps",
        "fast_dtype",
        "precise_dtype",
        "step_dtypes",
        "certified_drift",
        "all_fast_drift",
        "all_precise_drift",
        "max_allowed_drift",
        "feasible",
        "estimated_speedup",
        "estimated_vram_ratio",
    }
)


# ------------------------------------------------------------------ DAG Live-Buffer Schedule


@dataclass(frozen=True)
class DAGNode:
    """Single node in a one-shot computation DAG."""

    node_id: str
    inputs: tuple[str, ...]
    output_bytes: int

    def __post_init__(self) -> None:
        nid = _req_nonempty_str(self.node_id, "DAGNode.node_id")
        if isinstance(self.inputs, str | bytes) or not isinstance(self.inputs, Sequence):
            raise TargetError("DAGNode.inputs must be a sequence of tensor names", code=_INVALID)
        inps = tuple(
            _req_nonempty_str(inp, f"DAGNode({nid!r}).inputs[{i}]")
            for i, inp in enumerate(self.inputs)
        )
        out_b = _req_int(self.output_bytes, f"DAGNode({nid!r}).output_bytes", min_value=0)
        object.__setattr__(self, "node_id", nid)
        object.__setattr__(self, "inputs", inps)
        object.__setattr__(self, "output_bytes", out_b)

    def to_json(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "inputs": list(self.inputs),
            "output_bytes": self.output_bytes,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> DAGNode:
        if not isinstance(data, Mapping) or set(data) != _DAG_NODE_KEYS:
            raise TargetError(
                f"DAGNode JSON must have exact keys {sorted(_DAG_NODE_KEYS)}",
                code=_INVALID,
            )
        raw_inputs = data["inputs"]
        if not isinstance(raw_inputs, list):
            raise TargetError("DAGNode.inputs must be a list", code=_INVALID)
        return cls(
            node_id=data["node_id"],
            inputs=tuple(raw_inputs),
            output_bytes=data["output_bytes"],
        )


@dataclass(frozen=True)
class DAGScheduleResult:
    """Optimal or heuristic topological execution order minimizing peak live buffer bytes."""

    execution_order: tuple[str, ...]
    peak_live_bytes: int
    peak_live_tensors: tuple[str, ...]
    baseline_order_peak_bytes: int
    bytes_saved: int
    lower_bound_bytes: int
    exact_optimal: bool
    fits_vram: bool
    vram_budget_bytes: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.execution_order, tuple):
            raise TargetError(
                "DAGScheduleResult.execution_order must be a tuple of non-empty node IDs",
                code=_INVALID,
            )
        exec_order = tuple(
            _req_nonempty_str(n, f"DAGScheduleResult.execution_order[{i}]")
            for i, n in enumerate(self.execution_order)
        )
        if not isinstance(self.peak_live_tensors, tuple):
            raise TargetError(
                "DAGScheduleResult.peak_live_tensors must be a tuple of non-empty tensor names",
                code=_INVALID,
            )
        peak_tensors = tuple(
            _req_nonempty_str(n, f"DAGScheduleResult.peak_live_tensors[{i}]")
            for i, n in enumerate(self.peak_live_tensors)
        )
        peak = _req_int(self.peak_live_bytes, "DAGScheduleResult.peak_live_bytes", min_value=0)
        base = _req_int(
            self.baseline_order_peak_bytes,
            "DAGScheduleResult.baseline_order_peak_bytes",
            min_value=0,
        )
        saved = _req_int(self.bytes_saved, "DAGScheduleResult.bytes_saved", min_value=0)
        lb = _req_int(self.lower_bound_bytes, "DAGScheduleResult.lower_bound_bytes", min_value=0)
        exact = _req_bool(self.exact_optimal, "DAGScheduleResult.exact_optimal")
        fits = _req_bool(self.fits_vram, "DAGScheduleResult.fits_vram")
        budget = (
            None
            if self.vram_budget_bytes is None
            else _req_int(
                self.vram_budget_bytes, "DAGScheduleResult.vram_budget_bytes", min_value=0
            )
        )

        object.__setattr__(self, "execution_order", exec_order)
        object.__setattr__(self, "peak_live_tensors", peak_tensors)
        object.__setattr__(self, "peak_live_bytes", peak)
        object.__setattr__(self, "baseline_order_peak_bytes", base)
        object.__setattr__(self, "bytes_saved", saved)
        object.__setattr__(self, "lower_bound_bytes", lb)
        object.__setattr__(self, "exact_optimal", exact)
        object.__setattr__(self, "fits_vram", fits)
        object.__setattr__(self, "vram_budget_bytes", budget)

    def to_json(self) -> dict[str, Any]:
        return {
            "execution_order": list(self.execution_order),
            "peak_live_bytes": self.peak_live_bytes,
            "peak_live_tensors": list(self.peak_live_tensors),
            "baseline_order_peak_bytes": self.baseline_order_peak_bytes,
            "bytes_saved": self.bytes_saved,
            "lower_bound_bytes": self.lower_bound_bytes,
            "exact_optimal": self.exact_optimal,
            "fits_vram": self.fits_vram,
            "vram_budget_bytes": self.vram_budget_bytes,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> DAGScheduleResult:
        if not isinstance(data, Mapping) or set(data) != _DAG_RESULT_KEYS:
            raise TargetError(
                f"DAGScheduleResult JSON must have exact keys {sorted(_DAG_RESULT_KEYS)}",
                code=_INVALID,
            )
        raw_order = data["execution_order"]
        raw_tensors = data["peak_live_tensors"]
        if not isinstance(raw_order, list) or not isinstance(raw_tensors, list):
            raise TargetError(
                "DAGScheduleResult.execution_order and peak_live_tensors must be lists",
                code=_INVALID,
            )
        return cls(
            execution_order=tuple(raw_order),
            peak_live_bytes=data["peak_live_bytes"],
            peak_live_tensors=tuple(raw_tensors),
            baseline_order_peak_bytes=data["baseline_order_peak_bytes"],
            bytes_saved=data["bytes_saved"],
            lower_bound_bytes=data["lower_bound_bytes"],
            exact_optimal=data["exact_optimal"],
            fits_vram=data["fits_vram"],
            vram_budget_bytes=data["vram_budget_bytes"],
        )

    def canonical_digest(self) -> str:
        return canonical_digest(self.to_json())


def _evaluate_order(
    order: Sequence[int],
    *,
    seed_names: tuple[str, ...],
    node_names: tuple[str, ...],
    all_names: tuple[str, ...],
    sizes: tuple[int, ...],
    unique_inputs: tuple[tuple[int, ...], ...],
    consumer_counts: tuple[int, ...],
    pinned_flags: tuple[bool, ...],
    n_seeds: int,
) -> tuple[int, tuple[str, ...]]:
    """Simulate exact read-then-reclaim live-buffer pebbling for a topological order."""
    rem_consumers = list(consumer_counts)
    # Initially all seed inputs occupy live buffers.
    peak_bytes = sum(sizes[i] for i in range(n_seeds))
    peak_tensors: tuple[str, ...] = seed_names

    # Active needed tensors before step 0: seeds that are pinned or consumed by at least one node.
    live: set[int] = {i for i in range(n_seeds) if pinned_flags[i] or rem_consumers[i] > 0}
    cur_bytes = sum(sizes[i] for i in live)

    def _ordered_names(tensor_ids: set[int]) -> tuple[str, ...]:
        return tuple(all_names[t] for t in sorted(tensor_ids))

    if cur_bytes > peak_bytes:
        peak_bytes = cur_bytes
        peak_tensors = _ordered_names(live)

    for node_idx in order:
        tensor_idx = n_seeds + node_idx
        if cur_bytes > peak_bytes:
            peak_bytes = cur_bytes
            peak_tensors = _ordered_names(live)

        # Decrement remaining consumer counts for unique inputs of this node; reclaim dead ones.
        for inp_tid in unique_inputs[node_idx]:
            rem_consumers[inp_tid] -= 1
            if rem_consumers[inp_tid] == 0 and not pinned_flags[inp_tid]:
                live.discard(inp_tid)
                cur_bytes -= sizes[inp_tid]

        # Node output is live during write (read-then-overwrite / in-place reclaim semantics).
        write_bytes = cur_bytes + sizes[tensor_idx]
        if write_bytes > peak_bytes:
            peak_bytes = write_bytes
            peak_tensors = _ordered_names(live | {tensor_idx})

        # Keep node output live if pinned or consumed by a later node.
        if pinned_flags[tensor_idx] or rem_consumers[tensor_idx] > 0:
            live.add(tensor_idx)
            cur_bytes += sizes[tensor_idx]

    final_pinned = {i for i, flag in enumerate(pinned_flags) if flag}
    final_bytes = sum(sizes[i] for i in final_pinned)
    if final_bytes > peak_bytes:
        peak_bytes = final_bytes
        peak_tensors = _ordered_names(final_pinned)

    return peak_bytes, peak_tensors


def _exact_minimax_schedule(
    *,
    n_nodes: int,
    n_seeds: int,
    sizes: tuple[int, ...],
    unique_inputs: tuple[tuple[int, ...], ...],
    dep_node_masks: tuple[int, ...],
    consumer_masks: tuple[int, ...],
    pinned_flags: tuple[bool, ...],
    initial_seed_bytes: int,
    final_pinned_bytes: int,
) -> tuple[int, tuple[int, ...]]:
    """Exact minimax Dijkstra/DP over executed node subsets (``0 .. (1 << n_nodes) - 1``)."""
    full_mask = (1 << n_nodes) - 1
    if n_nodes == 0:
        return max(initial_seed_bytes, final_pinned_bytes), ()

    # Initial needed bytes at done_mask == 0
    init_live = sum(
        sizes[i] for i in range(n_seeds) if pinned_flags[i] or (consumer_masks[i] & full_mask) != 0
    )
    start_peak = max(initial_seed_bytes, init_live, final_pinned_bytes)

    best_peak: dict[int, int] = {0: start_peak}
    live_at: dict[int, int] = {0: init_live}
    parent: dict[int, tuple[int, int]] = {}
    # Heap items: (peak_so_far, -popcount, done_mask)
    heap: list[tuple[int, int, int]] = [(start_peak, 0, 0)]

    while heap:
        cur_peak, neg_cnt, done = heapq.heappop(heap)
        if cur_peak > best_peak.get(done, cur_peak + 1):
            continue
        if done == full_mask:
            # Reconstruct exact execution order
            rev_order: list[int] = []
            cur = full_mask
            while cur != 0:
                prev, chosen = parent[cur]
                rev_order.append(chosen)
                cur = prev
            rev_order.reverse()
            return cur_peak, tuple(rev_order)

        cur_live = live_at[done]
        remaining = full_mask ^ done
        next_neg_cnt = neg_cnt - 1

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
                    reclaimed += sizes[u]

            out_tid = n_seeds + i
            out_size = sizes[out_tid]
            later_bytes = cur_live - reclaimed
            write_bytes = later_bytes + out_size
            step_peak = cur_live if cur_live >= write_bytes else write_bytes
            new_peak = cur_peak if cur_peak >= step_peak else step_peak

            nxt = done | bit
            prev_best = best_peak.get(nxt)
            if prev_best is None or new_peak < prev_best:
                best_peak[nxt] = new_peak
                parent[nxt] = (done, i)
                if nxt not in live_at:
                    keep_out = pinned_flags[out_tid] or (consumer_masks[out_tid] & rem_after) != 0
                    live_at[nxt] = later_bytes + (out_size if keep_out else 0)
                heapq.heappush(heap, (new_peak, next_neg_cnt, nxt))

    # Reachable only if graph had a cycle, which Kahn's algorithm already rejected.
    raise TargetError("cyclic computation graph detected", code=_CYCLE)


def _greedy_reclaim_order(
    *,
    n_nodes: int,
    n_seeds: int,
    sizes: tuple[int, ...],
    unique_inputs: tuple[tuple[int, ...], ...],
    dep_nodes: tuple[tuple[int, ...], ...],
    node_children: tuple[tuple[int, ...], ...],
    consumer_counts: tuple[int, ...],
    pinned_flags: tuple[bool, ...],
) -> tuple[int, ...]:
    """Highest-reclaim / minimum-immediate-peak topological heuristic."""
    in_deg = [len(deps) for deps in dep_nodes]
    rem_consumers = list(consumer_counts)
    ready: set[int] = {i for i in range(n_nodes) if in_deg[i] == 0}
    cur_live = sum(sizes[i] for i in range(n_seeds) if pinned_flags[i] or rem_consumers[i] > 0)
    order: list[int] = []

    while ready:
        best_i = -1
        best_key: tuple[int, int, int, int] | None = None
        for i in ready:
            reclaimed = sum(
                sizes[u] for u in unique_inputs[i] if not pinned_flags[u] and rem_consumers[u] == 1
            )
            out_tid = n_seeds + i
            out_size = sizes[out_tid]
            write_live = cur_live - reclaimed + out_size
            keep_out = pinned_flags[out_tid] or rem_consumers[out_tid] > 0
            net_delta = (out_size if keep_out else 0) - reclaimed
            key = (write_live, net_delta, -reclaimed, i)
            if best_key is None or key < best_key:
                best_key = key
                best_i = i

        ready.remove(best_i)
        order.append(best_i)
        for u in unique_inputs[best_i]:
            rem_consumers[u] -= 1
            if rem_consumers[u] == 0 and not pinned_flags[u]:
                cur_live -= sizes[u]
        out_tid = n_seeds + best_i
        if pinned_flags[out_tid] or rem_consumers[out_tid] > 0:
            cur_live += sizes[out_tid]
        for child in node_children[best_i]:
            in_deg[child] -= 1
            if in_deg[child] == 0:
                ready.add(child)

    return tuple(order)


def _sethi_ullman_order(
    *,
    n_nodes: int,
    n_seeds: int,
    sizes: tuple[int, ...],
    unique_inputs: tuple[tuple[int, ...], ...],
    dep_nodes: tuple[tuple[int, ...], ...],
    node_children: tuple[tuple[int, ...], ...],
    consumer_counts: tuple[int, ...],
    pinned_flags: tuple[bool, ...],
    kahn_order: tuple[int, ...],
) -> tuple[int, ...]:
    """Sethi-Ullman / Strahler-weighted topological heuristic prioritizing heavy chains."""
    # Bottom-up Sethi-Ullman cost estimate on topological order
    su_cost = [0] * n_nodes
    for i in kahn_order:
        dep_pairs = sorted(
            ((su_cost[d], sizes[n_seeds + d]) for d in dep_nodes[i]),
            reverse=True,
        )
        est = sizes[n_seeds + i]
        accum = 0
        for c, dep_size in dep_pairs:
            candidate = c + accum
            if candidate > est:
                est = candidate
            accum += dep_size
        su_cost[i] = est

    # Distance to sink (height): finishing deeper-started branches frees intermediate buffers sooner
    height = [0] * n_nodes
    for i in reversed(kahn_order):
        if node_children[i]:
            height[i] = 1 + max(height[c] for c in node_children[i])

    in_deg = [len(deps) for deps in dep_nodes]
    rem_consumers = list(consumer_counts)
    ready: set[int] = {i for i in range(n_nodes) if in_deg[i] == 0}
    cur_live = sum(sizes[i] for i in range(n_seeds) if pinned_flags[i] or rem_consumers[i] > 0)
    order: list[int] = []

    while ready:
        best_i = -1
        best_key: tuple[int, int, int, int] | None = None
        for i in ready:
            reclaimed = sum(
                sizes[u] for u in unique_inputs[i] if not pinned_flags[u] and rem_consumers[u] == 1
            )
            out_tid = n_seeds + i
            out_size = sizes[out_tid]
            write_live = cur_live - reclaimed + out_size
            # Prioritize nodes that reclaim live buffers (finishing active branch),
            # then heavier Sethi-Ullman subtrees, then lower immediate peak.
            reclaim_priority = 0 if reclaimed > 0 else 1
            key = (reclaim_priority, write_live, -su_cost[i], -height[i])
            if best_key is None or key < best_key:
                best_key = key
                best_i = i

        ready.remove(best_i)
        order.append(best_i)
        for u in unique_inputs[best_i]:
            rem_consumers[u] -= 1
            if rem_consumers[u] == 0 and not pinned_flags[u]:
                cur_live -= sizes[u]
        out_tid = n_seeds + best_i
        if pinned_flags[out_tid] or rem_consumers[out_tid] > 0:
            cur_live += sizes[out_tid]
        for child in node_children[best_i]:
            in_deg[child] -= 1
            if in_deg[child] == 0:
                ready.add(child)

    return tuple(order)


def minimum_live_buffer_schedule(
    nodes: Sequence[DAGNode],
    seed_inputs: Mapping[str, int] | None = None,
    keep_outputs: Sequence[str] = (),
    *,
    vram_budget_bytes: int | None = None,
    target: TargetProfile | None = None,
    exact_threshold: int = _DEFAULT_EXACT_THRESHOLD,
) -> DAGScheduleResult:
    """Compute minimum peak live-buffer schedule for a one-shot computation DAG.

    Validates acyclicity (``tgt.cycle``) and input completeness (``tgt.missing_input``).
    For ``len(nodes) <= exact_threshold`` (default 18), certifies global optimality via
    exact minimax Dijkstra/DP over executed subsets. For larger DAGs, selects the best of
    highest-reclaim greedy, Sethi-Ullman, and baseline topological orders alongside a
    certified lower bound ``lower_bound_bytes``.
    """
    if isinstance(nodes, str | bytes) or not isinstance(nodes, Sequence):
        raise TargetError("nodes must be a sequence of DAGNode", code=_INVALID)
    node_list = tuple(nodes)
    for i, node in enumerate(node_list):
        if not isinstance(node, DAGNode):
            raise TargetError(
                f"nodes[{i}] must be a DAGNode, got {type(node).__name__}",
                code=_INVALID,
            )

    if seed_inputs is None:
        seed_map: dict[str, int] = {}
    elif isinstance(seed_inputs, Mapping):
        seed_map = {}
        for k, v in seed_inputs.items():
            sk = _req_nonempty_str(k, "seed_inputs key")
            sv = _req_int(v, f"seed_inputs[{sk!r}]", min_value=0)
            seed_map[sk] = sv
    else:
        raise TargetError("seed_inputs must be a mapping of str -> int", code=_INVALID)

    if isinstance(keep_outputs, str | bytes) or not isinstance(keep_outputs, Sequence):
        raise TargetError("keep_outputs must be a sequence of tensor names", code=_INVALID)
    keep_list = tuple(
        _req_nonempty_str(name, f"keep_outputs[{i}]") for i, name in enumerate(keep_outputs)
    )

    if vram_budget_bytes is not None and target is not None:
        raise TargetError(
            "pass at most one of vram_budget_bytes or target",
            code=_INVALID,
        )
    if target is not None:
        if not isinstance(target, TargetProfile):
            raise TargetError(
                f"target must be a TargetProfile, got {type(target).__name__}",
                code=_INVALID,
            )
        budget: int | None = target.vram_bytes
    elif vram_budget_bytes is not None:
        budget = _req_int(vram_budget_bytes, "vram_budget_bytes", min_value=0)
    else:
        budget = None

    threshold = _req_int(exact_threshold, "exact_threshold", min_value=0)

    # Check unique node IDs and disjointness from seed inputs
    node_id_to_idx: dict[str, int] = {}
    for idx, node in enumerate(node_list):
        if node.node_id in node_id_to_idx:
            raise TargetError(f"duplicate node_id {node.node_id!r}", code=_INVALID)
        if node.node_id in seed_map:
            raise TargetError(
                f"node_id {node.node_id!r} collides with seed_inputs key",
                code=_INVALID,
            )
        node_id_to_idx[node.node_id] = idx

    seed_names = tuple(seed_map.keys())
    node_names = tuple(n.node_id for n in node_list)
    all_names = (*seed_names, *node_names)
    n_seeds = len(seed_names)
    n_nodes = len(node_list)
    tensor_id: dict[str, int] = {name: i for i, name in enumerate(all_names)}
    sizes = tuple(seed_map[s] for s in seed_names) + tuple(n.output_bytes for n in node_list)

    # Validate keep_outputs exist
    pinned_set: set[int] = set()
    for name in keep_list:
        tid = tensor_id.get(name)
        if tid is None:
            raise TargetError(
                f"keep_outputs references unknown tensor {name!r}",
                code=_MISSING_INPUT,
            )
        pinned_set.add(tid)
    pinned_flags = tuple(i in pinned_set for i in range(len(all_names)))

    # Validate node inputs and build dependency graphs
    unique_inputs_list: list[tuple[int, ...]] = []
    dep_nodes_list: list[tuple[int, ...]] = []
    dep_node_masks_list: list[int] = []
    children_sets: list[list[int]] = [[] for _ in range(n_nodes)]
    consumer_counts_list = [0] * len(all_names)
    consumer_masks_list = [0] * len(all_names)

    for idx, node in enumerate(node_list):
        seen_inps: list[int] = []
        seen_set: set[int] = set()
        deps_n: list[int] = []
        dep_mask = 0
        node_bit = 1 << idx
        for inp_name in node.inputs:
            tid = tensor_id.get(inp_name)
            if tid is None:
                raise TargetError(
                    f"node {node.node_id!r} references missing input {inp_name!r}",
                    code=_MISSING_INPUT,
                )
            if tid not in seen_set:
                seen_set.add(tid)
                seen_inps.append(tid)
                consumer_counts_list[tid] += 1
                consumer_masks_list[tid] |= node_bit
                if tid >= n_seeds:
                    dep_idx = tid - n_seeds
                    if dep_idx == idx:
                        raise TargetError(
                            f"self-loop cycle detected on node {node.node_id!r}",
                            code=_CYCLE,
                        )
                    deps_n.append(dep_idx)
                    dep_mask |= 1 << dep_idx
                    children_sets[dep_idx].append(idx)
        unique_inputs_list.append(tuple(seen_inps))
        dep_nodes_list.append(tuple(deps_n))
        dep_node_masks_list.append(dep_mask)

    unique_inputs = tuple(unique_inputs_list)
    dep_nodes = tuple(dep_nodes_list)
    dep_node_masks = tuple(dep_node_masks_list)
    node_children = tuple(tuple(ch) for ch in children_sets)
    consumer_counts = tuple(consumer_counts_list)
    consumer_masks = tuple(consumer_masks_list)

    # Kahn's topological sort for cycle detection + baseline topological order
    in_deg = [len(d) for d in dep_nodes]
    queue: deque[int] = deque(i for i in range(n_nodes) if in_deg[i] == 0)
    kahn_order_list: list[int] = []
    while queue:
        u = queue.popleft()
        kahn_order_list.append(u)
        for ch in node_children[u]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                queue.append(ch)
    if len(kahn_order_list) != n_nodes:
        raise TargetError(
            "computation DAG contains a directed cycle",
            code=_CYCLE,
        )
    kahn_order = tuple(kahn_order_list)

    # Determine baseline order: input sequence if already valid topological, else Kahn order
    pos_map = {i: i for i in range(n_nodes)}
    input_is_topo = all(all(pos_map[d] < pos_map[i] for d in dep_nodes[i]) for i in range(n_nodes))
    baseline_order = tuple(range(n_nodes)) if input_is_topo else kahn_order

    baseline_peak, baseline_tensors = _evaluate_order(
        baseline_order,
        seed_names=seed_names,
        node_names=node_names,
        all_names=all_names,
        sizes=sizes,
        unique_inputs=unique_inputs,
        consumer_counts=consumer_counts,
        pinned_flags=pinned_flags,
        n_seeds=n_seeds,
    )

    # Certified lower bound: max(initial seeds, final pinned, per-node minimum live footprint)
    initial_seed_bytes = sum(sizes[i] for i in range(n_seeds))
    final_pinned_bytes = sum(sizes[i] for i, flag in enumerate(pinned_flags) if flag)
    lb = max(initial_seed_bytes, final_pinned_bytes)
    for i in range(n_nodes):
        in_live = sum(sizes[u] for u in unique_inputs[i])
        out_and_pinned_in = sizes[n_seeds + i] + sum(
            sizes[u] for u in unique_inputs[i] if pinned_flags[u]
        )
        node_lb = max(in_live, out_and_pinned_in)
        if node_lb > lb:
            lb = node_lb

    if n_nodes <= threshold:
        _opt_peak, chosen_order = _exact_minimax_schedule(
            n_nodes=n_nodes,
            n_seeds=n_seeds,
            sizes=sizes,
            unique_inputs=unique_inputs,
            dep_node_masks=dep_node_masks,
            consumer_masks=consumer_masks,
            pinned_flags=pinned_flags,
            initial_seed_bytes=initial_seed_bytes,
            final_pinned_bytes=final_pinned_bytes,
        )
        peak_bytes, peak_tensors = _evaluate_order(
            chosen_order,
            seed_names=seed_names,
            node_names=node_names,
            all_names=all_names,
            sizes=sizes,
            unique_inputs=unique_inputs,
            consumer_counts=consumer_counts,
            pinned_flags=pinned_flags,
            n_seeds=n_seeds,
        )
        exact_optimal = True
    else:
        greedy_order = _greedy_reclaim_order(
            n_nodes=n_nodes,
            n_seeds=n_seeds,
            sizes=sizes,
            unique_inputs=unique_inputs,
            dep_nodes=dep_nodes,
            node_children=node_children,
            consumer_counts=consumer_counts,
            pinned_flags=pinned_flags,
        )
        su_order = _sethi_ullman_order(
            n_nodes=n_nodes,
            n_seeds=n_seeds,
            sizes=sizes,
            unique_inputs=unique_inputs,
            dep_nodes=dep_nodes,
            node_children=node_children,
            consumer_counts=consumer_counts,
            pinned_flags=pinned_flags,
            kahn_order=kahn_order,
        )
        best_order = baseline_order
        peak_bytes = baseline_peak
        peak_tensors = baseline_tensors
        for cand_order in (greedy_order, su_order):
            cand_peak, cand_tensors = _evaluate_order(
                cand_order,
                seed_names=seed_names,
                node_names=node_names,
                all_names=all_names,
                sizes=sizes,
                unique_inputs=unique_inputs,
                consumer_counts=consumer_counts,
                pinned_flags=pinned_flags,
                n_seeds=n_seeds,
            )
            if cand_peak < peak_bytes:
                best_order = cand_order
                peak_bytes = cand_peak
                peak_tensors = cand_tensors
        chosen_order = best_order
        exact_optimal = False

    bytes_saved = max(0, baseline_peak - peak_bytes)
    fits_vram = True if budget is None else (peak_bytes <= budget)

    return DAGScheduleResult(
        execution_order=tuple(node_names[i] for i in chosen_order),
        peak_live_bytes=peak_bytes,
        peak_live_tensors=peak_tensors,
        baseline_order_peak_bytes=baseline_peak,
        bytes_saved=bytes_saved,
        lower_bound_bytes=lb,
        exact_optimal=exact_optimal,
        fits_vram=fits_vram,
        vram_budget_bytes=budget,
    )


# ------------------------------------------------------------------ Step-Aware Mixed-Precision


def _resolve_dtype_roundoff(dtype: str, name: str) -> tuple[str, float]:
    dt = _req_nonempty_str(dtype, name).lower()
    u = _DTYPE_ROUNDOFF_TABLE.get(dt)
    if u is None:
        raise TargetError(
            f"unsupported {name} {dtype!r}; supported: {sorted(_DTYPE_ROUNDOFF_TABLE)}",
            code=_INVALID,
        )
    return dt, u


@dataclass(frozen=True)
class StepPrecisionSpec:
    """Specification for step-aware fast-to-precise tail promotion scheduling."""

    step_lipschitz: tuple[float, ...]
    step_magnitudes: tuple[float, ...]
    stage1_err: float
    max_allowed_drift: float
    fast_dtype: str = "bf16"
    precise_dtype: str = "fp32"
    fast_u: float | None = None
    precise_u: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.step_lipschitz, str | bytes) or not isinstance(
            self.step_lipschitz, Sequence
        ):
            raise TargetError(
                "StepPrecisionSpec.step_lipschitz must be a non-empty sequence of "
                "finite floats >= 0",
                code=_INVALID,
            )
        if isinstance(self.step_magnitudes, str | bytes) or not isinstance(
            self.step_magnitudes, Sequence
        ):
            raise TargetError(
                "StepPrecisionSpec.step_magnitudes must be a non-empty sequence of "
                "finite floats >= 0",
                code=_INVALID,
            )
        if len(self.step_lipschitz) == 0:
            raise TargetError(
                "StepPrecisionSpec.step_lipschitz must not be empty",
                code=_INVALID,
            )
        if len(self.step_lipschitz) != len(self.step_magnitudes):
            raise TargetError(
                f"step_lipschitz length ({len(self.step_lipschitz)}) must match "
                f"step_magnitudes length ({len(self.step_magnitudes)})",
                code=_INVALID,
            )
        lips = tuple(
            _req_nonneg_float(v, f"StepPrecisionSpec.step_lipschitz[{i}]")
            for i, v in enumerate(self.step_lipschitz)
        )
        mags = tuple(
            _req_nonneg_float(v, f"StepPrecisionSpec.step_magnitudes[{i}]")
            for i, v in enumerate(self.step_magnitudes)
        )
        eps1 = _req_nonneg_float(self.stage1_err, "StepPrecisionSpec.stage1_err")
        max_d = _req_nonneg_float(self.max_allowed_drift, "StepPrecisionSpec.max_allowed_drift")

        fast_dt, default_fast_u = _resolve_dtype_roundoff(self.fast_dtype, "fast_dtype")
        prec_dt, default_prec_u = _resolve_dtype_roundoff(self.precise_dtype, "precise_dtype")

        f_u = (
            None
            if self.fast_u is None
            else _req_nonneg_float(self.fast_u, "StepPrecisionSpec.fast_u")
        )
        p_u = (
            None
            if self.precise_u is None
            else _req_nonneg_float(self.precise_u, "StepPrecisionSpec.precise_u")
        )
        eff_fast_u = default_fast_u if f_u is None else f_u
        eff_prec_u = default_prec_u if p_u is None else p_u
        if eff_fast_u < eff_prec_u:
            raise TargetError(
                f"fast_dtype ({fast_dt!r}, u={eff_fast_u!r}) cannot be more precise than "
                f"precise_dtype ({prec_dt!r}, u={eff_prec_u!r})",
                code=_INVALID,
            )

        object.__setattr__(self, "step_lipschitz", lips)
        object.__setattr__(self, "step_magnitudes", mags)
        object.__setattr__(self, "stage1_err", eps1)
        object.__setattr__(self, "max_allowed_drift", max_d)
        object.__setattr__(self, "fast_dtype", fast_dt)
        object.__setattr__(self, "precise_dtype", prec_dt)
        object.__setattr__(self, "fast_u", f_u)
        object.__setattr__(self, "precise_u", p_u)

    @property
    def n_steps(self) -> int:
        return len(self.step_lipschitz)

    def resolved_fast_u(self) -> float:
        return _DTYPE_ROUNDOFF_TABLE[self.fast_dtype] if self.fast_u is None else self.fast_u

    def resolved_precise_u(self) -> float:
        return (
            _DTYPE_ROUNDOFF_TABLE[self.precise_dtype] if self.precise_u is None else self.precise_u
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "step_lipschitz": list(self.step_lipschitz),
            "step_magnitudes": list(self.step_magnitudes),
            "stage1_err": self.stage1_err,
            "max_allowed_drift": self.max_allowed_drift,
            "fast_dtype": self.fast_dtype,
            "precise_dtype": self.precise_dtype,
            "fast_u": self.fast_u,
            "precise_u": self.precise_u,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> StepPrecisionSpec:
        if not isinstance(data, Mapping) or set(data) != _STEP_SPEC_KEYS:
            raise TargetError(
                f"StepPrecisionSpec JSON must have exact keys {sorted(_STEP_SPEC_KEYS)}",
                code=_INVALID,
            )
        raw_lips = data["step_lipschitz"]
        raw_mags = data["step_magnitudes"]
        if not isinstance(raw_lips, list) or not isinstance(raw_mags, list):
            raise TargetError(
                "StepPrecisionSpec.step_lipschitz and step_magnitudes must be lists",
                code=_INVALID,
            )
        return cls(
            step_lipschitz=tuple(raw_lips),
            step_magnitudes=tuple(raw_mags),
            stage1_err=data["stage1_err"],
            max_allowed_drift=data["max_allowed_drift"],
            fast_dtype=data["fast_dtype"],
            precise_dtype=data["precise_dtype"],
            fast_u=data["fast_u"],
            precise_u=data["precise_u"],
        )

    def canonical_digest(self) -> str:
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class StepPrecisionSchedule:
    """Certified mixed-precision schedule placing tail steps in high precision."""

    n_steps: int
    k_switch: int
    fast_steps: int
    precise_steps: int
    fast_dtype: str
    precise_dtype: str
    step_dtypes: tuple[str, ...]
    certified_drift: float
    all_fast_drift: float
    all_precise_drift: float
    max_allowed_drift: float
    feasible: bool
    estimated_speedup: float
    estimated_vram_ratio: float

    def __post_init__(self) -> None:
        ns = _req_int(self.n_steps, "StepPrecisionSchedule.n_steps", min_value=1)
        ks = _req_int(self.k_switch, "StepPrecisionSchedule.k_switch", min_value=0)
        if ks > ns:
            raise TargetError(
                f"StepPrecisionSchedule.k_switch ({ks}) cannot exceed n_steps ({ns})",
                code=_INVALID,
            )
        fs = _req_int(self.fast_steps, "StepPrecisionSchedule.fast_steps", min_value=0)
        ps = _req_int(self.precise_steps, "StepPrecisionSchedule.precise_steps", min_value=0)
        if fs != ks or ps != ns - ks:
            raise TargetError(
                "StepPrecisionSchedule fast_steps/precise_steps inconsistent with k_switch",
                code=_INVALID,
            )
        fdt = _req_nonempty_str(self.fast_dtype, "StepPrecisionSchedule.fast_dtype")
        pdt = _req_nonempty_str(self.precise_dtype, "StepPrecisionSchedule.precise_dtype")
        if not isinstance(self.step_dtypes, tuple) or len(self.step_dtypes) != ns:
            raise TargetError(
                "StepPrecisionSchedule.step_dtypes must be a tuple of length n_steps",
                code=_INVALID,
            )
        cleaned_step_dtypes = tuple(
            _req_nonempty_str(dt, f"StepPrecisionSchedule.step_dtypes[{i}]")
            for i, dt in enumerate(self.step_dtypes)
        )
        expected_step_dtypes = (fdt,) * fs + (pdt,) * ps
        if cleaned_step_dtypes != expected_step_dtypes:
            raise TargetError(
                "StepPrecisionSchedule.step_dtypes must equal "
                "(fast_dtype,) * fast_steps + (precise_dtype,) * precise_steps",
                code=_INVALID,
            )
        cd = _req_nonneg_float(self.certified_drift, "StepPrecisionSchedule.certified_drift")
        afd = _req_nonneg_float(self.all_fast_drift, "StepPrecisionSchedule.all_fast_drift")
        apd = _req_nonneg_float(self.all_precise_drift, "StepPrecisionSchedule.all_precise_drift")
        mad = _req_nonneg_float(self.max_allowed_drift, "StepPrecisionSchedule.max_allowed_drift")
        feas = _req_bool(self.feasible, "StepPrecisionSchedule.feasible")
        sp = _req_pos_float(self.estimated_speedup, "StepPrecisionSchedule.estimated_speedup")
        vr = _req_pos_float(self.estimated_vram_ratio, "StepPrecisionSchedule.estimated_vram_ratio")

        object.__setattr__(self, "n_steps", ns)
        object.__setattr__(self, "k_switch", ks)
        object.__setattr__(self, "fast_steps", fs)
        object.__setattr__(self, "precise_steps", ps)
        object.__setattr__(self, "fast_dtype", fdt)
        object.__setattr__(self, "precise_dtype", pdt)
        object.__setattr__(self, "step_dtypes", cleaned_step_dtypes)
        object.__setattr__(self, "certified_drift", cd)
        object.__setattr__(self, "all_fast_drift", afd)
        object.__setattr__(self, "all_precise_drift", apd)
        object.__setattr__(self, "max_allowed_drift", mad)
        object.__setattr__(self, "feasible", feas)
        object.__setattr__(self, "estimated_speedup", sp)
        object.__setattr__(self, "estimated_vram_ratio", vr)

    def to_json(self) -> dict[str, Any]:
        return {
            "n_steps": self.n_steps,
            "k_switch": self.k_switch,
            "fast_steps": self.fast_steps,
            "precise_steps": self.precise_steps,
            "fast_dtype": self.fast_dtype,
            "precise_dtype": self.precise_dtype,
            "step_dtypes": list(self.step_dtypes),
            "certified_drift": self.certified_drift,
            "all_fast_drift": self.all_fast_drift,
            "all_precise_drift": self.all_precise_drift,
            "max_allowed_drift": self.max_allowed_drift,
            "feasible": self.feasible,
            "estimated_speedup": self.estimated_speedup,
            "estimated_vram_ratio": self.estimated_vram_ratio,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> StepPrecisionSchedule:
        if not isinstance(data, Mapping) or set(data) != _STEP_SCHEDULE_KEYS:
            raise TargetError(
                f"StepPrecisionSchedule JSON must have exact keys {sorted(_STEP_SCHEDULE_KEYS)}",
                code=_INVALID,
            )
        raw_dtypes = data["step_dtypes"]
        if not isinstance(raw_dtypes, list):
            raise TargetError("StepPrecisionSchedule.step_dtypes must be a list", code=_INVALID)
        return cls(
            n_steps=data["n_steps"],
            k_switch=data["k_switch"],
            fast_steps=data["fast_steps"],
            precise_steps=data["precise_steps"],
            fast_dtype=data["fast_dtype"],
            precise_dtype=data["precise_dtype"],
            step_dtypes=tuple(raw_dtypes),
            certified_drift=data["certified_drift"],
            all_fast_drift=data["all_fast_drift"],
            all_precise_drift=data["all_precise_drift"],
            max_allowed_drift=data["max_allowed_drift"],
            feasible=data["feasible"],
            estimated_speedup=data["estimated_speedup"],
            estimated_vram_ratio=data["estimated_vram_ratio"],
        )

    def canonical_digest(self) -> str:
        return canonical_digest(self.to_json())


def plan_step_aware_precision(
    spec: StepPrecisionSpec,
    *,
    target: TargetProfile | None = None,
) -> StepPrecisionSchedule:
    """Plan the optimal tail-promotion boundary ``k_switch`` under Lean-verified drift bounds.

    Steps ``0 .. k_switch - 1`` execute in ``spec.fast_dtype`` and tail steps
    ``k_switch .. n_steps - 1`` execute in ``spec.precise_dtype``. Chooses the largest
    ``k_switch`` (maximizing speedup and minimizing VRAM) whose two-stage
    :func:`arah.claim.two_layer.hybrid_precision_drift` ceiling stays
    ``<= spec.max_allowed_drift``.
    """
    if not isinstance(spec, StepPrecisionSpec):
        raise TargetError(
            f"spec must be a StepPrecisionSpec, got {type(spec).__name__}",
            code=_INVALID,
        )
    if target is not None and not isinstance(target, TargetProfile):
        raise TargetError(
            f"target must be a TargetProfile or None, got {type(target).__name__}",
            code=_INVALID,
        )

    n_steps = spec.n_steps
    lips = spec.step_lipschitz
    mags = spec.step_magnitudes
    eps1 = spec.stage1_err
    u_fast = spec.resolved_fast_u()
    u_prec = spec.resolved_precise_u()

    u_fast_frac = Fraction(u_fast)
    u_prec_frac = Fraction(u_prec)
    eps1_frac = Fraction(eps1)

    # Single O(n_steps) exact rational suffix-weight pass matching the two-stage recurrence of
    # hybrid_precision_drift without intermediate float64 rounding or false intermediate overflow:
    #   w_s = M_s * prod_{j=s+1}^{n_steps-1} L_j
    #   exact_drift(k) = eps_1 * prod_{j=0}^{n_steps-1} L_j
    #                    + u_fast * sum_{s < k} w_s + u_prec * sum_{s >= k} w_s
    weights: list[Fraction] = [Fraction(0)] * n_steps
    suffix_prod = Fraction(1)
    for s in range(n_steps - 1, -1, -1):
        weights[s] = Fraction(mags[s]) * suffix_prod
        suffix_prod *= Fraction(lips[s])

    base_err = eps1_frac * suffix_prod
    prefix_w: list[Fraction] = [Fraction(0)] * (n_steps + 1)
    running = Fraction(0)
    for s in range(n_steps):
        running += weights[s]
        prefix_w[s + 1] = running
    total_w = running
    u_diff = u_fast_frac - u_prec_frac
    precise_base = base_err + u_prec_frac * total_w

    def _exact_drift_at(k: int) -> Fraction:
        return precise_base + u_diff * prefix_w[k]

    all_precise_exact = _exact_drift_at(0)
    all_fast_exact = _exact_drift_at(n_steps)
    all_precise_drift = _fraction_round_up(all_precise_exact, "all_precise_drift")
    all_fast_drift = _fraction_round_up(all_fast_exact, "all_fast_drift")

    max_drift_frac = Fraction(spec.max_allowed_drift)
    if all_precise_exact > max_drift_frac:
        feasible = False
        k_switch = 0
        certified_drift = all_precise_drift
    elif all_fast_exact <= max_drift_frac:
        feasible = True
        k_switch = n_steps
        certified_drift = all_fast_drift
    else:
        feasible = True
        lo, hi = 0, n_steps
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _exact_drift_at(mid) <= max_drift_frac:
                lo = mid
            else:
                hi = mid - 1
        k_switch = lo
        certified_drift = _fraction_round_up(_exact_drift_at(k_switch), "certified_drift")

    step_dtypes = (spec.fast_dtype,) * k_switch + (spec.precise_dtype,) * (n_steps - k_switch)

    # Hardware or dtype-width acceleration factor for fast vs precise steps
    fast_bytes = _DTYPE_BYTES_PER_ELEM[spec.fast_dtype]
    prec_bytes = _DTYPE_BYTES_PER_ELEM[spec.precise_dtype]
    if target is not None:
        raw_accel_frac = Fraction(target.peak_flops_for(spec.fast_dtype)) / Fraction(
            target.peak_flops_for(spec.precise_dtype)
        )
        accel_factor = _fraction_to_float(max(Fraction(1), raw_accel_frac), "accel_factor")
    else:
        accel_factor = max(1.0, prec_bytes / fast_bytes)

    if k_switch == 0:
        estimated_speedup = 1.0
    elif k_switch == n_steps:
        estimated_speedup = accel_factor
    else:
        serial_fraction = (n_steps - k_switch) / n_steps
        estimated_speedup = amdahl_speedup_bound(serial_fraction, accel_factor).speedup

    fast_frac = k_switch / n_steps
    vram_ratio = fast_frac * (fast_bytes / prec_bytes) + (1.0 - fast_frac)

    return StepPrecisionSchedule(
        n_steps=n_steps,
        k_switch=k_switch,
        fast_steps=k_switch,
        precise_steps=n_steps - k_switch,
        fast_dtype=spec.fast_dtype,
        precise_dtype=spec.precise_dtype,
        step_dtypes=step_dtypes,
        certified_drift=certified_drift,
        all_fast_drift=all_fast_drift,
        all_precise_drift=all_precise_drift,
        max_allowed_drift=spec.max_allowed_drift,
        feasible=feasible,
        estimated_speedup=estimated_speedup + 0.0,
        estimated_vram_ratio=vram_ratio + 0.0,
    )
