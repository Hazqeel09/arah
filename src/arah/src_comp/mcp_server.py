"""Turnkey automated authoring loop driver and sandboxed JSON-RPC 2.0 MCP server
(``arah.src_comp.mcp_server``).

Provides:

* :func:`run_authoring_loop` — clean turnkey outer-epoch driver over
  :class:`~arah.run.loop.AuthoringRun` supporting both Copilot mode (caller-supplied
  ``author_fn``) and autonomous Autopilot mode (``author_fn=None`` using
  :class:`~arah.src_comp.procedures.ProcedureLibrary`, negative guardrails, and
  :class:`~arah.run.loop.UCB1EditPrior` / :class:`~arah.run.loop.EditFamilyPrior` rankings),
  with optional training-free certification enforcement when ``model`` is supplied on
  ``"no-training-observed"`` runs.
* :class:`ArahMCPServer` — zero-dependency, sandboxed JSON-RPC 2.0 / MCP tool server exposing
  thirty-six real ``arah`` scientific tools with default-deny unknown-parameter validation, strict
  UTF-8 and finite-number checks, bounded request/response payloads, zero ``eval``/``exec`` or
  shell execution, and structured JSON-RPC error mapping.

Off-POSIX safe: zero eager ``torch``, ``arah.store``, or ``fcntl`` imports at module load time.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from arah.errors import ArahError, BudgetError, RunnerError, SourceError
from arah.src_comp.procedures import ProcedureLibrary, RepairProcedure

if TYPE_CHECKING:
    from arah.claim.protocol import ProtocolComplianceCertificate, ProtocolSpec
    from arah.claim.report import ReportGuard
    from arah.run.brief import EpochBrief
    from arah.run.loop import AuthoringRun, RunSummary

__all__ = [
    "DEFAULT_MAX_PAYLOAD_BYTES",
    "MCP_PROTOCOL_VERSION",
    "ArahMCPServer",
    "ToolSpec",
    "run_authoring_loop",
    "verify_run_protocol",
]

MCP_PROTOCOL_VERSION = "2024-11-05"
DEFAULT_MAX_PAYLOAD_BYTES = 1_048_576  # 1 MiB

_JSONRPC_PARSE_ERROR = -32700
_JSONRPC_INVALID_REQUEST = -32600
_JSONRPC_METHOD_NOT_FOUND = -32601
_JSONRPC_INVALID_PARAMS = -32602
_JSONRPC_INTERNAL_ERROR = -32603
_JSONRPC_BUDGET_ERROR = -32001
_JSONRPC_ARAH_ERROR = -32002

_MAX_JSON_DEPTH = 64

# Strict server-side MCP DoS caps enforced before invoking heavy solvers
_MCP_MAX_HIDDEN_DIM = 1024
_MCP_MAX_IRLS_ITER = 2000
_MCP_MAX_LQR_ITER = 500
_MCP_MAX_LQR_STATE_DIM = 128
_MCP_MAX_LQR_CONTROL_DIM = 128
_MCP_MAX_RLDA_GRID_AXIS = 64
_MCP_MAX_RLDA_GRID_TOTAL = 256
_MCP_MAX_LAMBDAS_LEN = 256
_MCP_MAX_RATIONAL_DIM = 256
_MCP_MAX_SHIFT_BINS = 1024
_MCP_MAX_CALIBRATION_BINS = 1024
_MCP_MAX_EPISTASIS_EDITS = 10
_MCP_MAX_FAILURE_SLICES = 256
_MCP_MAX_GEOMETRY_DIM = 1024
_MCP_MAX_STRESS_SAMPLES = 4096
_MCP_MAX_STRESS_FEATURES = 512
_MCP_MAX_CHUNK_SIZE = 65536
_MCP_MAX_ARCH_NODES = 128
_MCP_MAX_ARCH_MODALITIES = 32
_MCP_MAX_ARCH_ROWS = 4096
_MCP_MAX_ARCH_DIM = 512
_MCP_MAX_ARCH_ACT_LAYERS = 32
_MCP_MAX_ARCH_SSM_EIGS = 512
_MCP_MAX_ARCH_PROPOSALS = 10
_MCP_MAX_ARCH_BYTES_PER_PARAM = 16
_MCP_MAX_ARCH_FINDINGS = 32
_MCP_MAX_ARCH_IMPORTANCES = 128
_MCP_MAX_ARCH_SPEC_DIM = 16384
_MCP_MAX_ARCH_MAX_STEPS = 64
_MCP_MAX_ARCH_REPORT_COLLECTION = 128
_MCP_ARCH_CONFIG_INT_CAPS: dict[str, int] = {
    "hidden_dim": _MCP_MAX_ARCH_SPEC_DIM,
    "d_ff": _MCP_MAX_ARCH_SPEC_DIM,
    "n_heads": _MCP_MAX_ARCH_SPEC_DIM,
    "latent_dim_dc": _MCP_MAX_ARCH_SPEC_DIM,
    "kv_dim": _MCP_MAX_ARCH_SPEC_DIM,
    "state_dim": _MCP_MAX_ARCH_SPEC_DIM,
    "memory_slots": _MCP_MAX_ARCH_SPEC_DIM,
    "memory_dim": _MCP_MAX_ARCH_SPEC_DIM,
    "max_steps": _MCP_MAX_ARCH_MAX_STEPS,
    "n_iters": _MCP_MAX_ARCH_MAX_STEPS,
}
_MCP_MAX_MODALITY_TENSORS = 50_000
_MCP_MAX_MODALITY_ROUTER_LAYERS = 256
_MCP_MAX_MODALITY_EXPERTS = 1024
_MCP_MAX_MODALITY_NDIM = 16
_MCP_MAX_PLATONIC_ROWS = 2048
_MCP_MAX_PLATONIC_DIM = 512
_MCP_MAX_PLATONIC_FOLDS = 20
_MCP_MAX_ANYTIME_STAGES = 256
_MCP_MAX_ANYTIME_CURVE_POINTS = 2048
_MCP_MAX_ARGMAX_SAMPLES = 4096
_MCP_MAX_ARGMAX_CLASSES = 1024
_MCP_MAX_NSP_ROWS = 512
_MCP_MAX_NSP_COLS = 1024
_MCP_MAX_NSP_SIGNAL_ROWS = 2048
_MCP_MAX_TAPED_ARCH_NODES = 256
_MCP_MAX_MARKOV_STATES = 128
_MCP_MAX_PLAN_STREAMS = 32
_MCP_MAX_PLAN_SAMPLES = 4096
_MCP_MAX_PLAN_CANDIDATES = 32
_MCP_MAX_PLAN_NOTES_LEN = 2048
_MCP_MAX_LW_SAMPLES = 2048
_MCP_MAX_LW_FEATURES = 256
_MCP_MAX_PAM_SAMPLES = 2048
_MCP_MAX_PAM_FEATURES = 128
_MCP_MAX_PAM_CLASSES = 32
_MCP_MAX_PAM_ITER = 500
_MCP_MAX_KERNEL_TILE_DIM = 4096
_MCP_MAX_KERNEL_INDEX = 1 << 48

_MCP_PARAM_ERROR_CODES = frozenset(
    {
        "src.mcp_invalid_params",
        "src.mcp_unknown_param",
        "src.mcp_missing_param",
        "src.mcp_type_error",
    }
)

_VALID_LOOP_ACTIONS = frozenset(
    {
        "edit",
        "explore_branch",
        "promote_branch",
        "abort_branch",
        "rollback_branch",
        "acquire",
        "stop",
    }
)


# --------------------------------------------------------------------------- Validation helpers


def _check_utf8_str(value: object, name: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise SourceError(
            f"{name} must be a str, got {type(value).__name__}",
            code="src.invalid",
        )
    if not allow_empty and not value.strip():
        raise SourceError(f"{name} must be a non-empty str", code="src.invalid")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SourceError(
            f"{name} contains a lone UTF-16 surrogate and cannot be UTF-8 encoded",
            code="src.invalid",
        ) from exc
    return value


def _check_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise SourceError(
            f"{name} must be an int (not bool), got {type(value).__name__}",
            code="src.invalid",
        )
    if min_value is not None and value < min_value:
        raise SourceError(f"{name} must be >= {min_value}, got {value}", code="src.invalid")
    return value


def _check_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise SourceError(f"{name} must be a bool, got {type(value).__name__}", code="src.invalid")
    return value


def _validate_json_tree(
    obj: Any,
    path: str,
    seen: frozenset[int] = frozenset(),
    *,
    _depth: int = 0,
    max_depth: int = _MAX_JSON_DEPTH,
) -> Any:
    """Validate that ``obj`` is strictly finite, UTF-8-clean, bounded-depth, acyclic JSON data."""
    if _depth > max_depth:
        raise SourceError(
            f"{path} exceeds maximum JSON nesting depth ({max_depth})",
            code="src.invalid",
        )
    if obj is None or isinstance(obj, bool):
        return obj
    if type(obj) is int:
        try:
            str(obj)
        except ValueError as exc:
            raise SourceError(
                f"{path} exceeds integer serialization limit", code="src.invalid"
            ) from exc
        return obj
    if type(obj) is float:
        if not math.isfinite(obj):
            raise SourceError(
                f"{path} must be finite (no NaN/Inf), got {obj!r}", code="src.invalid"
            )
        return 0.0 if obj == 0.0 else obj
    if type(obj) is str:
        _check_utf8_str(obj, path, allow_empty=True)
        return obj
    if isinstance(obj, complex):
        raise SourceError(f"{path} must not be complex", code="src.invalid")
    if isinstance(obj, Mapping):
        if id(obj) in seen:
            raise SourceError(f"{path} contains a cyclic structure", code="src.invalid")
        inner = seen | {id(obj)}
        out: dict[str, Any] = {}
        for k, v in obj.items():
            k_str = _check_utf8_str(k, f"{path} key", allow_empty=True)
            out[k_str] = _validate_json_tree(
                v, f"{path}.{k_str}", inner, _depth=_depth + 1, max_depth=max_depth
            )
        return out
    if isinstance(obj, list | tuple):
        if id(obj) in seen:
            raise SourceError(f"{path} contains a cyclic structure", code="src.invalid")
        inner = seen | {id(obj)}
        return [
            _validate_json_tree(v, f"{path}[{i}]", inner, _depth=_depth + 1, max_depth=max_depth)
            for i, v in enumerate(obj)
        ]
    raise SourceError(
        f"{path} has unsupported JSON type {type(obj).__name__}",
        code="src.invalid",
    )


def _check_mcp_int_bound(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise SourceError(
            f"{name} must be an int (not bool), got {type(value).__name__}",
            code="src.mcp_invalid_params",
        )
    if min_value is not None and value < min_value:
        raise SourceError(
            f"{name} must be >= {min_value}, got {value}",
            code="src.mcp_invalid_params",
        )
    if max_value is not None and value > max_value:
        raise SourceError(
            f"{name} exceeds server cap of {max_value}, got {value}",
            code="src.mcp_invalid_params",
        )
    return value


def _to_finite_mcp_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SourceError(
            f"{name} must be a finite real number (not bool), got {type(value).__name__}",
            code="src.mcp_invalid_params",
        )
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SourceError(
            f"{name} cannot be converted to finite float64: {exc}",
            code="src.mcp_invalid_params",
        ) from exc
    if not math.isfinite(out):
        raise SourceError(
            f"{name} must be finite (no NaN/Inf), got {value!r}",
            code="src.mcp_invalid_params",
        )
    return 0.0 if out == 0.0 else out


def _check_mcp_2d_dims(
    raw: Any,
    name: str,
    *,
    max_rows: int | None = None,
    max_cols: int | None = None,
) -> None:
    if not isinstance(raw, list):
        return
    if max_rows is not None and len(raw) > max_rows:
        raise SourceError(
            f"{name} row count ({len(raw)}) exceeds server cap of {max_rows}",
            code="src.mcp_invalid_params",
        )
    if max_cols is not None:
        for idx, row in enumerate(raw):
            if isinstance(row, list) and len(row) > max_cols:
                raise SourceError(
                    f"{name}[{idx}] column count ({len(row)}) exceeds server cap of {max_cols}",
                    code="src.mcp_invalid_params",
                )


def _check_mcp_1d_or_2d_dims(
    raw: Any,
    name: str,
    *,
    max_rows: int,
    max_cols: int,
    allow_1d: bool = True,
    max_1d_len: int | None = None,
) -> None:
    expected_rank = "1-D or 2-D" if allow_1d else "2-D"
    if not isinstance(raw, list) or len(raw) == 0:
        raise SourceError(
            f"{name} must be a non-empty {expected_rank} numeric array",
            code="src.mcp_invalid_params",
        )
    if isinstance(raw[0], list):
        if len(raw) > max_rows:
            raise SourceError(
                f"{name} row count ({len(raw)}) exceeds server cap of {max_rows}",
                code="src.mcp_invalid_params",
            )
        expected_cols = len(raw[0])
        if expected_cols == 0:
            raise SourceError(
                f"{name} rows must be non-empty",
                code="src.mcp_invalid_params",
            )
        if expected_cols > max_cols:
            raise SourceError(
                f"{name}[0] column count ({expected_cols}) exceeds server cap of {max_cols}",
                code="src.mcp_invalid_params",
            )
        for idx, row in enumerate(raw):
            if not isinstance(row, list):
                raise SourceError(
                    f"{name}[{idx}] must be a list "
                    "(ragged mix of scalars and lists is not allowed)",
                    code="src.mcp_invalid_params",
                )
            if len(row) > max_cols:
                raise SourceError(
                    f"{name}[{idx}] column count ({len(row)}) exceeds server cap of {max_cols}",
                    code="src.mcp_invalid_params",
                )
            if len(row) != expected_cols:
                raise SourceError(
                    f"{name}[{idx}] column count ({len(row)}) must match row 0 ({expected_cols})",
                    code="src.mcp_invalid_params",
                )
            for col_idx, cell in enumerate(row):
                if isinstance(cell, list):
                    raise SourceError(
                        f"{name}[{idx}][{col_idx}] must be a numeric scalar "
                        "(nested >= 3-D arrays are not allowed)",
                        code="src.mcp_invalid_params",
                    )
                if isinstance(cell, bool) or not isinstance(cell, int | float):
                    raise SourceError(
                        f"{name}[{idx}][{col_idx}] must be a finite real number (not bool), "
                        f"got {type(cell).__name__}",
                        code="src.mcp_invalid_params",
                    )
    else:
        if not allow_1d:
            raise SourceError(
                f"{name} must be a 2-D numeric array",
                code="src.mcp_invalid_params",
            )
        limit_1d = max_cols if max_1d_len is None else max_1d_len
        if len(raw) > limit_1d:
            raise SourceError(
                f"{name} length ({len(raw)}) exceeds server cap of {limit_1d}",
                code="src.mcp_invalid_params",
            )
        for idx, elem in enumerate(raw):
            if isinstance(elem, list):
                raise SourceError(
                    f"{name}[{idx}] must be a numeric scalar "
                    "(ragged mix of scalars and lists is not allowed)",
                    code="src.mcp_invalid_params",
                )
            if isinstance(elem, bool) or not isinstance(elem, int | float):
                raise SourceError(
                    f"{name}[{idx}] must be a finite real number (not bool), "
                    f"got {type(elem).__name__}",
                    code="src.mcp_invalid_params",
                )


def _screen_text_for_raw_gate_leaks(text: str, name: str) -> None:
    """Screen text for forbidden raw gate / holdout tokens while search is open."""
    from arah.run.brief import _reject_raw_gate_tokens_in_text

    _reject_raw_gate_tokens_in_text(text, name)


def _screen_for_raw_gate_leaks(
    obj: Any,
    path: str,
    *,
    seen: frozenset[int] = frozenset(),
) -> None:
    """Recursively screen mappings, sequences, strings, and report objects for raw gate leaks."""
    from arah.run.brief import _reject_raw_gate_payload

    _reject_raw_gate_payload(obj, path, seen=seen)


def _strict_json_dumps(obj: Any) -> str:
    clean = _validate_json_tree(obj, "payload")
    try:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SourceError(f"strict JSON serialization failed: {exc}", code="src.invalid") from exc


# ------------------------------------------------------------------ 1. Turnkey Authoring Loop


def _format_procedure_recommendations(
    library: ProcedureLibrary,
    sig: Mapping[str, Any],
) -> tuple[str, tuple[RepairProcedure, ...], tuple[RepairProcedure, ...]]:
    matched = library.match(sig)
    guardrails = library.matched_guardrails(sig)
    chunks: list[str] = []
    if matched:
        parts = [
            f"{p.name} (id={p.procedure_id}, pipeline={'->'.join(p.edit_pipeline)}, "
            f"sr={p.success_rate:.2f})"
            for p in matched[:3]
        ]
        chunks.append("Matched procedures: " + "; ".join(parts))
    if guardrails:
        g_parts = [
            f"{g.name} (avoid={'->'.join(g.edit_pipeline)}"
            + (f": {g.guardrail_reason}" if g.guardrail_reason else "")
            + ")"
            for g in guardrails[:4]
        ]
        chunks.append("Active guardrails (AVOID): " + "; ".join(g_parts))
    return " | ".join(chunks), matched, guardrails


def _autopilot_select_action(
    *,
    rec_action: str,
    rec_reason: str,
    brief: EpochBrief,
    matched_procs: tuple[RepairProcedure, ...],
    guardrails: tuple[RepairProcedure, ...],
    tried_non_prior_procs: set[str],
) -> dict[str, Any]:
    """Deterministic autonomous action selector for ``run_authoring_loop(..., author_fn=None)``.

    Never emits ``"edit"`` while ``brief.active_branch is not None`` (emitting
    ``"explore_branch"`` on an unblocked candidate or ``"abort_branch"`` when candidates are
    blocked/exhausted), and stops cleanly once all unblocked non-prior procedures are exhausted
    and no unblocked prior family remains.
    """
    if rec_action == "acquire":
        return {"action": "acquire", "reason": rec_reason}

    on_branch = brief.active_branch is not None
    step_action = "explore_branch" if on_branch else "edit"

    blocked: set[str] = set()
    for g in guardrails:
        blocked.update(g.edit_pipeline)

    unblocked_procs = [
        p for p in matched_procs if not any(step in blocked for step in p.edit_pipeline)
    ]
    raw_rankings: Sequence[tuple[str, float]] = getattr(
        brief, "prior_ranking", brief.edit_family_rankings
    )
    unblocked_prior = [(fam, w) for fam, w in raw_rankings if fam not in blocked]
    prior_family_set = {fam for fam, _ in unblocked_prior}

    matched_by_primary: dict[str, RepairProcedure] = {}
    for proc in unblocked_procs:
        primary = proc.edit_pipeline[0]
        if primary not in matched_by_primary:
            matched_by_primary[primary] = proc

    # 1. If any matched procedure aligns with run.prior's families, combine prior + procedure rank.
    overlapping = [p for p in unblocked_procs if p.edit_pipeline[0] in prior_family_set]
    if overlapping and unblocked_prior:
        top_w = unblocked_prior[0][1]
        tied_top = [fam for fam, w in unblocked_prior if abs(w - top_w) <= 1e-12]
        chosen_fam = next(
            (fam for fam in tied_top if fam in matched_by_primary),
            unblocked_prior[0][0],
        )
        chosen_proc = matched_by_primary.get(chosen_fam)
        spec: dict[str, Any] = {"action": step_action, "edit_family": chosen_fam}
        if chosen_proc is not None:
            spec["procedure_id"] = chosen_proc.procedure_id
            spec["edit_pipeline"] = list(chosen_proc.edit_pipeline)
        return spec

    # 2. If matched procedures exist outside run.prior.families, try untried ones in rank order.
    for proc in unblocked_procs:
        if proc.procedure_id not in tried_non_prior_procs:
            return {
                "action": step_action,
                "edit_family": proc.edit_pipeline[0],
                "procedure_id": proc.procedure_id,
                "edit_pipeline": list(proc.edit_pipeline),
            }

    # 3. Otherwise choose top-ranked unblocked family from brief prior ranking (UCB1 / Hedge).
    if unblocked_prior:
        return {"action": step_action, "edit_family": unblocked_prior[0][0]}

    # 4. No unblocked prior remains and all unblocked non-prior procedures were exhausted (or
    #    every candidate was blocked by guardrails): abort an active branch or stop cleanly.
    exhausted_reason = (
        "all_procedures_exhausted" if unblocked_procs else "all_candidates_blocked_by_guardrails"
    )
    if on_branch:
        return {
            "action": "abort_branch",
            "reason": exhausted_reason,
            "notes": f"autopilot aborted active branch ({exhausted_reason})",
        }

    return {"action": "stop", "reason": exhausted_reason}


def verify_run_protocol(
    run: AuthoringRun,
    protocol_spec: ProtocolSpec,
    *,
    include_final_holdout: bool = False,
    holdout_item_digests: Sequence[str] = (),
    panel_prefix: str = "run",
) -> ProtocolComplianceCertificate:
    """Compile and verify an :class:`~arah.run.loop.AuthoringRun`'s execution transcript
    against a declared :class:`~arah.claim.protocol.ProtocolSpec`."""
    from arah.claim.protocol import (
        ActorRole,
        InfoChannel,
        ProtocolStep,
        compile_and_verify_protocol,
    )
    from arah.claim.protocol import (
        ProtocolSpec as _ProtocolSpec,
    )
    from arah.run.loop import AuthoringRun as _AuthoringRun

    if not isinstance(run, _AuthoringRun):
        raise SourceError(
            f"run must be an AuthoringRun, got {type(run).__name__}",
            code="src.invalid",
        )
    if not isinstance(protocol_spec, _ProtocolSpec):
        raise SourceError(
            f"protocol_spec must be a ProtocolSpec, got {type(protocol_spec).__name__}",
            code="src.invalid",
        )
    include_holdout = _check_bool(include_final_holdout, "include_final_holdout")
    prefix = _check_utf8_str(panel_prefix, "panel_prefix")
    if isinstance(holdout_item_digests, str | bytes) or not isinstance(
        holdout_item_digests, Sequence
    ):
        raise SourceError(
            "holdout_item_digests must be a sequence of non-empty strings",
            code="src.invalid",
        )
    digests_tuple = tuple(
        _check_utf8_str(d, f"holdout_item_digests[{i}]") for i, d in enumerate(holdout_item_digests)
    )

    gate_panel_digest = f"{prefix}_gate_panel"
    while gate_panel_digest in digests_tuple:
        gate_panel_digest = f"{gate_panel_digest}_distinct"

    summary = run.summary()
    steps: list[ProtocolStep] = []
    n_epochs = len(summary.epochs)
    if n_epochs == 0:
        steps.append(
            ProtocolStep(
                step_id=f"{prefix}_ep0_stop",
                actor=ActorRole.author,
                action="stop_without_edit",
                reads=(InfoChannel.practice,),
                panel_id=f"{prefix}_practice",
                artifact_frozen=summary.search_closed,
            )
        )
    else:
        for idx, ep in enumerate(summary.epochs):
            is_last = idx == n_epochs - 1
            gate_dec = ep.gate_decision
            step_action = f"propose_{ep.edit_family}" if ep.edit_family is not None else ep.action
            steps.append(
                ProtocolStep(
                    step_id=f"{prefix}_ep{ep.epoch}_author_practice",
                    actor=ActorRole.author,
                    action=step_action,
                    reads=(InfoChannel.practice,),
                    panel_id=f"{prefix}_practice",
                    artifact_frozen=(
                        summary.search_closed if is_last and gate_dec is None else False
                    ),
                    influences_future_proposal=True,
                )
            )
            if gate_dec is not None:
                steps.append(
                    ProtocolStep(
                        step_id=f"{prefix}_ep{ep.epoch}_eval_gate",
                        actor=ActorRole.evaluator,
                        action="gate_eval",
                        reads=(InfoChannel.gate_raw,),
                        writes=(InfoChannel.gate_decision,),
                        panel_id=f"{prefix}_gate",
                        item_digests=(gate_panel_digest,),
                    )
                )
                steps.append(
                    ProtocolStep(
                        step_id=f"{prefix}_ep{ep.epoch}_author_decision",
                        actor=ActorRole.author,
                        action=f"observe_decision_{gate_dec.decision}",
                        reads=(InfoChannel.gate_decision,),
                        panel_id=f"{prefix}_gate",
                        item_digests=(gate_panel_digest,),
                        artifact_frozen=summary.search_closed if is_last else False,
                    )
                )

    if include_holdout or summary.holdout_decision is not None:
        steps.append(
            ProtocolStep(
                step_id=f"{prefix}_final_holdout",
                actor=ActorRole.evaluator,
                action="sealed_holdout_eval",
                reads=(InfoChannel.holdout,),
                panel_id=f"{prefix}_holdout",
                item_digests=digests_tuple,
                artifact_frozen=summary.search_closed,
            )
        )

    return compile_and_verify_protocol(protocol_spec, tuple(steps))


def run_authoring_loop(
    run: AuthoringRun,
    author_fn: Callable[[EpochBrief], Mapping[str, Any]] | None = None,
    execute_action_fn: Callable[[Mapping[str, Any], EpochBrief], Mapping[str, Any]] | None = None,
    *,
    procedure_library: ProcedureLibrary | None = None,
    diagnostic_signature: (
        Mapping[str, Any] | Callable[[AuthoringRun], Mapping[str, Any]] | None
    ) = None,
    max_iterations: int | None = None,
    close_on_exit: bool = True,
    brief_kwargs_fn: Callable[[AuthoringRun], Mapping[str, Any]] | None = None,
    voi_kwargs: Mapping[str, Any] | None = None,
    protocol_spec: ProtocolSpec | None = None,
    on_protocol_certificate: Callable[[ProtocolComplianceCertificate], None] | None = None,
    model: Any = None,
    fast_hash: bool = False,
    failure_report: Any = None,
    failure_fn: Callable[[AuthoringRun], Any] | None = None,
    arch_bottleneck_report: Any = None,
    arch_bottleneck_fn: Callable[[AuthoringRun], Any] | None = None,
) -> RunSummary:
    """Turnkey outer-epoch driver over :class:`~arah.run.loop.AuthoringRun`.

    Supports two operating modes:
    * **Copilot mode** (``author_fn`` provided): enriches :class:`~arah.run.brief.EpochBrief`
      with matched positive procedures, active negative guardrails, and optional failure-analysis
      and architecture-bottleneck summaries, then delegates action selection to
      ``author_fn(brief)``.
    * **Autonomous Autopilot mode** (``author_fn=None``): automatically selects the next action
      using ``procedure_library`` (defaulting to :meth:`ProcedureLibrary.default_library`),
      filtering out any edit family blocked by active negative guardrails and ranking remaining
      candidates with the brief's prior ranking (:class:`~arah.run.loop.UCB1EditPrior` or
      :class:`~arah.run.loop.EditFamilyPrior`).

    Training-free enforcement:
    When ``run.limits.pathway == "no-training-observed"`` and ``model is not None``, every
    ``execute_action_fn(action_spec, brief)`` call runs inside
    :meth:`~arah.run.loop.AuthoringRun.certify_step_training_free` (forwarding ``fast_hash``) so
    hidden autograd/optimizer updates raise ``RunnerError(code="run.pathway_violation")``.
    """
    from arah.run.brief import build_epoch_brief
    from arah.run.loop import AuthoringRun as _AuthoringRun

    if not isinstance(run, _AuthoringRun):
        raise SourceError(
            f"run must be an AuthoringRun, got {type(run).__name__}",
            code="src.invalid",
        )
    if author_fn is not None and not callable(author_fn):
        raise SourceError("author_fn must be callable or None", code="src.invalid")
    if execute_action_fn is None or not callable(execute_action_fn):
        raise SourceError("execute_action_fn must be callable", code="src.invalid")
    if procedure_library is not None and not isinstance(procedure_library, ProcedureLibrary):
        raise SourceError(
            f"procedure_library must be a ProcedureLibrary or None, "
            f"got {type(procedure_library).__name__}",
            code="src.invalid",
        )
    if (
        diagnostic_signature is not None
        and not isinstance(diagnostic_signature, Mapping)
        and not callable(diagnostic_signature)
    ):
        raise SourceError(
            "diagnostic_signature must be a mapping, callable, or None",
            code="src.invalid",
        )
    if protocol_spec is not None:
        from arah.claim.protocol import ProtocolSpec as _ProtocolSpec

        if not isinstance(protocol_spec, _ProtocolSpec):
            raise SourceError(
                f"protocol_spec must be a ProtocolSpec or None, got {type(protocol_spec).__name__}",
                code="src.invalid",
            )
    if on_protocol_certificate is not None and not callable(on_protocol_certificate):
        raise SourceError(
            "on_protocol_certificate must be callable or None",
            code="src.invalid",
        )
    iter_cap = (
        None
        if max_iterations is None
        else _check_int(max_iterations, "max_iterations", min_value=1)
    )
    close_flag = _check_bool(close_on_exit, "close_on_exit")
    fast_hash_flag = _check_bool(fast_hash, "fast_hash")
    if brief_kwargs_fn is not None and not callable(brief_kwargs_fn):
        raise SourceError("brief_kwargs_fn must be callable or None", code="src.invalid")
    if failure_fn is not None and not callable(failure_fn):
        raise SourceError("failure_fn must be callable or None", code="src.invalid")
    if arch_bottleneck_fn is not None and not callable(arch_bottleneck_fn):
        raise SourceError("arch_bottleneck_fn must be callable or None", code="src.invalid")
    if model is not None:
        from torch import nn as _nn

        if not isinstance(model, _nn.Module):
            raise SourceError(
                f"model must be a torch.nn.Module or None, got {type(model).__name__}",
                code="src.invalid",
            )
    voi_opts: dict[str, Any] = {}
    if voi_kwargs is not None:
        if not isinstance(voi_kwargs, Mapping):
            raise SourceError("voi_kwargs must be a mapping or None", code="src.invalid")
        voi_opts = dict(voi_kwargs)

    is_autopilot = author_fn is None
    active_library: ProcedureLibrary | None = (
        procedure_library
        if procedure_library is not None
        else (ProcedureLibrary.default_library() if is_autopilot else None)
    )

    def _exec_step(spec: Mapping[str, Any], cur_brief: EpochBrief) -> Any:
        if run.limits.pathway == "no-training-observed" and model is not None:
            result_box: list[Any] = []

            def _wrapped() -> None:
                result_box.append(execute_action_fn(spec, cur_brief))

            run.certify_step_training_free(
                _wrapped,
                model=model,
                fast_hash=fast_hash_flag,
            )
            return result_box[0]
        return execute_action_fn(spec, cur_brief)

    stop_reason = "completed"
    hard_cap = iter_cap if iter_cap is not None else max(1, run.limits.max_epochs * 4)
    tried_non_prior_procs: set[str] = set()

    for iteration in range(hard_cap):
        rec = run.recommend_next_action(**voi_opts)
        if rec.action == "stop":
            stop_reason = rec.reason
            break

        extra_brief: dict[str, Any] = {}
        if brief_kwargs_fn is not None:
            raw_bk = brief_kwargs_fn(run)
            if not isinstance(raw_bk, Mapping):
                raise SourceError(
                    "brief_kwargs_fn(run) must return a mapping",
                    code="src.invalid",
                )
            extra_brief = dict(raw_bk)

        notes_parts: list[str] = []
        if extra_brief.get("notes"):
            extra_note = _check_utf8_str(extra_brief.pop("notes"), "brief notes")
            if not run.search_closed:
                _screen_text_for_raw_gate_leaks(extra_note, "brief notes")
            notes_parts.append(extra_note)

        cur_failure = failure_fn(run) if failure_fn is not None else failure_report
        if cur_failure is not None:
            if not run.search_closed:
                _screen_for_raw_gate_leaks(cur_failure, "failure_report")
            extra_brief["failure_summary"] = cur_failure
        elif extra_brief.get("failure_summary") is not None and not run.search_closed:
            _screen_for_raw_gate_leaks(extra_brief["failure_summary"], "failure_summary")

        cur_arch_bn = (
            arch_bottleneck_fn(run) if arch_bottleneck_fn is not None else arch_bottleneck_report
        )
        if cur_arch_bn is not None:
            if not run.search_closed:
                _screen_for_raw_gate_leaks(cur_arch_bn, "arch_bottleneck_report")
            extra_brief["architecture_bottleneck_summary"] = cur_arch_bn
        elif (
            extra_brief.get("architecture_bottleneck_summary") is not None and not run.search_closed
        ):
            _screen_for_raw_gate_leaks(
                extra_brief["architecture_bottleneck_summary"],
                "architecture_bottleneck_summary",
            )

        matched_procs: tuple[RepairProcedure, ...] = ()
        active_guardrails: tuple[RepairProcedure, ...] = ()
        if active_library is not None and diagnostic_signature is not None:
            sig = (
                diagnostic_signature(run)
                if callable(diagnostic_signature)
                else diagnostic_signature
            )
            if not isinstance(sig, Mapping):
                raise SourceError(
                    "diagnostic_signature(run) must return a mapping",
                    code="src.invalid",
                )
            proc_note, matched_procs, active_guardrails = _format_procedure_recommendations(
                active_library, sig
            )
            if proc_note:
                notes_parts.append(proc_note)

        joined_notes = " | ".join(notes_parts)
        if joined_notes and not run.search_closed:
            _screen_text_for_raw_gate_leaks(joined_notes, "brief notes")

        brief = build_epoch_brief(
            run,
            top_error_regions=extra_brief.get("top_error_regions", ()),
            ulp_fragility_warnings=extra_brief.get("ulp_fragility_warnings", ()),
            capacity_diagnosis=extra_brief.get("capacity_diagnosis"),
            three_axis_verdict=extra_brief.get("three_axis_verdict"),
            readout_verdict=extra_brief.get("readout_verdict"),
            failure_summary=extra_brief.get("failure_summary"),
            architecture_bottleneck_summary=extra_brief.get("architecture_bottleneck_summary"),
            recommendation=rec,
            notes=joined_notes,
        )

        if author_fn is None:
            action_spec: Mapping[str, Any] = _autopilot_select_action(
                rec_action=rec.action,
                rec_reason=rec.reason,
                brief=brief,
                matched_procs=matched_procs,
                guardrails=active_guardrails,
                tried_non_prior_procs=tried_non_prior_procs,
            )
        else:
            action_spec = author_fn(brief)
            if not isinstance(action_spec, Mapping):
                raise SourceError(
                    f"author_fn(brief) must return a mapping, got {type(action_spec).__name__}",
                    code="src.invalid",
                )

        action = action_spec.get("action")
        if type(action) is not str or action not in _VALID_LOOP_ACTIONS:
            raise SourceError(
                f"author_fn returned invalid action {action!r}; expected one of "
                f"{sorted(_VALID_LOOP_ACTIONS)}",
                code="src.invalid",
            )

        if action == "stop":
            raw_reason = action_spec.get("reason", "author_stopped")
            stop_reason = _check_utf8_str(raw_reason, "stop reason")
            break

        try:
            if action == "edit":
                res = _exec_step(action_spec, brief)
                if not isinstance(res, Mapping):
                    raise SourceError(
                        "execute_action_fn must return a mapping",
                        code="src.invalid",
                    )
                edit_fam = res.get("edit_family", action_spec.get("edit_family"))
                if edit_fam is None:
                    raise SourceError(
                        "'edit' action requires 'edit_family' in action_spec or execution result",
                        code="src.invalid",
                    )
                ep_rec = run.record_epoch(
                    edit_family=edit_fam,
                    practice_metric=res["practice_metric"],
                    baseline_gate_scores=res["baseline_gate_scores"],
                    edit_gate_scores=res["edit_gate_scores"],
                    matched_control_scores=res["matched_control_scores"],
                    inference_only_scores=res.get("inference_only_scores"),
                    mechanical_edit_scores=res.get("mechanical_edit_scores"),
                    forward_passes=res.get("forward_passes", 0),
                    dof_delta=res.get("dof_delta", 0.0),
                    dof_name=res.get("dof_name"),
                    noise_sigma=res.get("noise_sigma"),
                    low=res.get("low", -1.0),
                    high=res.get("high", 1.0),
                    method=res.get("method", "grapa"),
                    require_beat_inference_only=res.get("require_beat_inference_only", True),
                    notes=res.get("notes", ""),
                )
                if (
                    is_autopilot
                    and not ep_rec.committed
                    and isinstance(action_spec.get("procedure_id"), str)
                ):
                    tried_non_prior_procs.add(str(action_spec["procedure_id"]))
            elif action == "explore_branch":
                if run.active_branch is None:
                    bname = _check_utf8_str(
                        action_spec.get("branch_name", f"branch_{iteration}"),
                        "branch_name",
                    )
                    run.begin_exploratory_branch(
                        bname,
                        base_rev=action_spec.get("base_rev"),
                        notes=str(action_spec.get("notes", "")),
                    )
                    if action_spec.get("edit_family") is not None:
                        res = _exec_step(action_spec, brief)
                        if not isinstance(res, Mapping):
                            raise SourceError(
                                "execute_action_fn must return a mapping",
                                code="src.invalid",
                            )
                        run.record_exploratory_step(
                            edit_family=res.get("edit_family", action_spec["edit_family"]),
                            practice_metric=res["practice_metric"],
                            forward_passes=res.get("forward_passes", 0),
                            dof_delta=res.get("dof_delta", 0.0),
                            dof_name=res.get("dof_name"),
                            notes=res.get("notes", ""),
                        )
                else:
                    res = _exec_step(action_spec, brief)
                    if not isinstance(res, Mapping):
                        raise SourceError(
                            "execute_action_fn must return a mapping",
                            code="src.invalid",
                        )
                    edit_fam = res.get("edit_family", action_spec.get("edit_family"))
                    if edit_fam is None:
                        raise SourceError(
                            "'explore_branch' step requires 'edit_family'",
                            code="src.invalid",
                        )
                    run.record_exploratory_step(
                        edit_family=edit_fam,
                        practice_metric=res["practice_metric"],
                        forward_passes=res.get("forward_passes", 0),
                        dof_delta=res.get("dof_delta", 0.0),
                        dof_name=res.get("dof_name"),
                        notes=res.get("notes", ""),
                    )
                    if is_autopilot and isinstance(action_spec.get("procedure_id"), str):
                        tried_non_prior_procs.add(str(action_spec["procedure_id"]))
            elif action == "promote_branch":
                res = _exec_step(action_spec, brief)
                if not isinstance(res, Mapping):
                    raise SourceError(
                        "execute_action_fn must return a mapping",
                        code="src.invalid",
                    )
                run.promote_exploratory_branch(
                    practice_metric=res["practice_metric"],
                    baseline_gate_scores=res["baseline_gate_scores"],
                    edit_gate_scores=res["edit_gate_scores"],
                    matched_control_scores=res["matched_control_scores"],
                    inference_only_scores=res.get("inference_only_scores"),
                    mechanical_edit_scores=res.get("mechanical_edit_scores"),
                    forward_passes=res.get("forward_passes", 0),
                    noise_sigma=res.get("noise_sigma"),
                    low=res.get("low", -1.0),
                    high=res.get("high", 1.0),
                    method=res.get("method", "grapa"),
                    require_beat_inference_only=res.get("require_beat_inference_only", True),
                    notes=res.get("notes", ""),
                )
            elif action in ("abort_branch", "rollback_branch"):
                res = _exec_step(action_spec, brief)
                notes_val = (
                    str(res.get("notes", action_spec.get("notes", "")))
                    if isinstance(res, Mapping)
                    else str(action_spec.get("notes", ""))
                )
                run.abort_exploratory_branch(notes=notes_val)
            elif action == "acquire":
                res = _exec_step(action_spec, brief)
                if not isinstance(res, Mapping):
                    raise SourceError(
                        "execute_action_fn must return a mapping",
                        code="src.invalid",
                    )
                run.record_acquire(
                    forward_passes=res.get("forward_passes", 0),
                    notes=res.get("notes", ""),
                )
        except KeyError as exc:
            raise SourceError(
                f"execute_action_fn result missing required key {exc} for action {action!r}",
                code="src.invalid",
            ) from exc
        except BudgetError:
            stop_reason = "budget_exhausted"
            break
        except RunnerError as exc:
            if exc.code == "run.budget":
                stop_reason = "budget_exhausted"
                break
            raise
    else:
        stop_reason = "max_iterations_reached"

    if close_flag and not run.search_closed:
        if run.active_branch is not None:
            run.abort_exploratory_branch(notes=f"auto-aborted on loop exit ({stop_reason})")
        summary = run.close_search(reason=stop_reason)
    else:
        summary = run.summary()

    if protocol_spec is not None:
        cert = verify_run_protocol(run, protocol_spec)
        if on_protocol_certificate is not None:
            on_protocol_certificate(cert)
        if not cert.passed:
            detail = "; ".join(f"{v.code}: {v.message}" for v in cert.violations)
            raise SourceError(
                f"Authoring loop violated protocol {protocol_spec.protocol_kind.value}: {detail}",
                code="src.protocol_violation",
            )
    return summary


# ------------------------------------------------------------------ 2. Sandboxed MCP Server


@dataclass(frozen=True)
class ToolSpec:
    """Typed, default-deny MCP tool registration."""

    name: str
    description: str
    input_schema: Mapping[str, Any]
    handler: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    allow_unknown_params: bool = False

    def to_mcp_descriptor(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "inputSchema": dict(self.input_schema),
            "name": self.name,
        }


def _matches_schema_type(value: Any, expected: str | Sequence[str]) -> bool:
    if isinstance(expected, str):
        types_allowed: tuple[str, ...] = (expected,)
    else:
        types_allowed = tuple(expected)
    for t in types_allowed:
        if t == "null" and value is None:
            return True
        if t == "boolean" and type(value) is bool:
            return True
        if t == "integer" and type(value) is int:
            return True
        if t == "number" and type(value) in (int, float):
            try:
                if math.isfinite(float(value)):
                    return True
            except OverflowError:
                return False
        if t == "string" and type(value) is str:
            return True
        if t == "array" and isinstance(value, list):
            return True
        if t == "object" and isinstance(value, Mapping):
            return True
    return False


def _matches_enum(value: Any, enum_vals: Sequence[Any]) -> bool:
    """Type-aware JSON enum membership (prevents ``bool`` matching integer ``0``/``1``)."""
    for opt in enum_vals:
        if type(value) is bool or type(opt) is bool:
            if type(value) is type(opt) and value == opt:
                return True
        elif (type(value) is type(opt) and value == opt) or (
            isinstance(value, int | float) and isinstance(opt, int | float) and value == opt
        ):
            return True
    return False


def _validate_tool_arguments(spec: ToolSpec, arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, Mapping):
        raise SourceError(
            f"arguments for tool {spec.name!r} must be a JSON object",
            code="src.mcp_invalid_params",
        )
    clean_args = _validate_json_tree(arguments, f"tools/call({spec.name}).arguments")
    assert isinstance(clean_args, dict)

    props = spec.input_schema.get("properties", {})
    required = spec.input_schema.get("required", [])
    allow_extra = spec.allow_unknown_params and bool(
        spec.input_schema.get("additionalProperties", True)
    )

    if not allow_extra:
        unknown = sorted(set(clean_args) - set(props))
        if unknown:
            raise SourceError(
                f"tool {spec.name!r} rejected unknown parameter(s): {unknown}",
                code="src.mcp_unknown_param",
            )

    missing = [k for k in required if k not in clean_args]
    if missing:
        raise SourceError(
            f"tool {spec.name!r} missing required parameter(s): {missing}",
            code="src.mcp_missing_param",
        )

    for k, val in clean_args.items():
        if k in props:
            p_schema = props[k]
            if isinstance(p_schema, Mapping) and "type" in p_schema:
                expected_type = p_schema["type"]
                if not _matches_schema_type(val, expected_type):
                    raise SourceError(
                        f"tool {spec.name!r} parameter {k!r} expected type {expected_type!r}, "
                        f"got {type(val).__name__}",
                        code="src.mcp_type_error",
                    )
            if (
                isinstance(p_schema, Mapping)
                and "enum" in p_schema
                and isinstance(p_schema["enum"], list | tuple)
                and not _matches_enum(val, p_schema["enum"])
            ):
                raise SourceError(
                    f"tool {spec.name!r} parameter {k!r} must be one of {p_schema['enum']!r}, "
                    f"got {val!r}",
                    code="src.mcp_invalid_params",
                )
    return clean_args


def _jsonrpc_error(
    req_id: int | str | None,
    code: int,
    message: str,
    *,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"error": err, "id": req_id, "jsonrpc": "2.0"}


class ArahMCPServer:
    """Zero-dependency sandboxed JSON-RPC 2.0 / MCP tool server wired to real ``arah`` tools.

    Enforces:
    * Strict JSON-RPC 2.0 framing (``initialize``, ``tools/list``, ``tools/call``).
    * Default-deny unknown tool parameters (``additionalProperties: False``).
    * Strict UTF-8 (no lone UTF-16 surrogates) and strict finite JSON (no ``NaN``/``Inf``).
    * Bounded request and response payload byte sizes.
    * Zero ``eval``/``exec``/shell execution.
    * Clean JSON-RPC error mapping for :class:`~arah.errors.ForwardBudgetError`,
      :class:`~arah.errors.BudgetError`, :class:`~arah.errors.SourceError`, and all
      :class:`~arah.errors.ArahError` subclasses.
    """

    def __init__(
        self,
        *,
        procedure_library: ProcedureLibrary | None = None,
        authoring_run: AuthoringRun | None = None,
        report_guard: ReportGuard | None = None,
        max_request_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        max_response_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    ) -> None:
        if procedure_library is not None and not isinstance(procedure_library, ProcedureLibrary):
            raise SourceError(
                "procedure_library must be a ProcedureLibrary or None",
                code="src.invalid",
            )
        if authoring_run is not None:
            from arah.run.loop import AuthoringRun as _AuthoringRun

            if not isinstance(authoring_run, _AuthoringRun):
                raise SourceError(
                    f"authoring_run must be an AuthoringRun or None, "
                    f"got {type(authoring_run).__name__}",
                    code="src.invalid",
                )
        if report_guard is not None:
            from arah.claim.report import ReportGuard as _ReportGuard

            if not isinstance(report_guard, _ReportGuard):
                raise SourceError(
                    f"report_guard must be a ReportGuard or None, "
                    f"got {type(report_guard).__name__}",
                    code="src.invalid",
                )
        self._procedure_library = (
            procedure_library if procedure_library is not None else ProcedureLibrary()
        )
        self._authoring_run = authoring_run
        self._report_guard = report_guard
        self._max_request_bytes = _check_int(max_request_bytes, "max_request_bytes", min_value=64)
        self._max_response_bytes = _check_int(
            max_response_bytes, "max_response_bytes", min_value=64
        )
        self._tools: dict[str, ToolSpec] = {}
        self._register_builtin_tools()

    @property
    def procedure_library(self) -> ProcedureLibrary:
        return self._procedure_library

    def register_tool(
        self,
        name: str,
        description: str,
        parameters_schema: Mapping[str, Any],
        handler: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        *,
        allow_unknown_params: bool = False,
        overwrite: bool = False,
    ) -> None:
        """Register a custom sandboxed tool with strict JSON-schema parameter allowlists."""
        tname = _check_utf8_str(name, "tool name")
        tdesc = _check_utf8_str(description, "tool description")
        if not isinstance(parameters_schema, Mapping):
            raise SourceError("parameters_schema must be a mapping", code="src.invalid")
        if not callable(handler):
            raise SourceError("handler must be callable", code="src.invalid")
        allow_unk = _check_bool(allow_unknown_params, "allow_unknown_params")
        overwrite_flag = _check_bool(overwrite, "overwrite")
        if not overwrite_flag and tname in self._tools:
            raise SourceError(
                f"tool {tname!r} is already registered; pass overwrite=True to replace it",
                code="src.conflict",
            )

        schema_copy = dict(_validate_json_tree(parameters_schema, "parameters_schema"))
        if schema_copy.get("type") != "object":
            schema_copy["type"] = "object"
        if "properties" not in schema_copy or not isinstance(schema_copy["properties"], Mapping):
            schema_copy["properties"] = {}
        if "additionalProperties" in schema_copy:
            add_props = _check_bool(
                schema_copy["additionalProperties"], "parameters_schema.additionalProperties"
            )
            if not allow_unk and add_props:
                raise SourceError(
                    "parameters_schema cannot set additionalProperties=True when "
                    "allow_unknown_params=False",
                    code="src.invalid",
                )
            if allow_unk and not add_props:
                raise SourceError(
                    "parameters_schema cannot set additionalProperties=False when "
                    "allow_unknown_params=True",
                    code="src.invalid",
                )
        else:
            schema_copy["additionalProperties"] = allow_unk

        self._tools[tname] = ToolSpec(
            name=tname,
            description=tdesc,
            input_schema=schema_copy,
            handler=handler,
            allow_unknown_params=allow_unk,
        )

    def list_tools(self) -> tuple[dict[str, Any], ...]:
        """Return deterministic MCP tool descriptors sorted by tool name."""
        return tuple(self._tools[name].to_mcp_descriptor() for name in sorted(self._tools))

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Invoke a registered MCP tool directly and return a strict JSON-serializable envelope."""
        safe_name = (
            name.encode("utf-8", errors="replace").decode("utf-8")
            if isinstance(name, str)
            else repr(name)
        )
        resp = self.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": {} if arguments is None else arguments},
            }
        )
        if "error" in resp:
            return {"error": resp["error"], "ok": False, "tool": safe_name}
        return {
            "ok": True,
            "result": resp["result"]["structuredContent"],
            "tool": safe_name,
        }

    def handle_json(self, raw_request: str) -> str:
        """Parse a UTF-8 JSON-RPC 2.0 string, handle the request, and return strict JSON."""
        if type(raw_request) is not str:
            resp = _jsonrpc_error(None, _JSONRPC_INVALID_REQUEST, "request must be a JSON string")
            return _strict_json_dumps(resp)
        try:
            raw_bytes = raw_request.encode("utf-8")
        except UnicodeEncodeError:
            resp = _jsonrpc_error(
                None, _JSONRPC_INVALID_REQUEST, "request contains invalid UTF-8 / lone surrogate"
            )
            return _strict_json_dumps(resp)
        if len(raw_bytes) > self._max_request_bytes:
            resp = _jsonrpc_error(
                None,
                _JSONRPC_INVALID_REQUEST,
                f"request payload ({len(raw_bytes)} bytes) exceeds max_request_bytes "
                f"({self._max_request_bytes})",
            )
            return _strict_json_dumps(resp)

        def _reject_const(tok: str) -> Any:
            raise ValueError(f"non-finite JSON constant {tok!r} is forbidden")

        try:
            parsed = json.loads(raw_request, parse_constant=_reject_const)
        except (ValueError, RecursionError) as exc:
            resp = _jsonrpc_error(None, _JSONRPC_PARSE_ERROR, f"JSON parse error: {exc}")
            return _strict_json_dumps(resp)
        return _strict_json_dumps(self.handle_request(parsed))

    def handle_request(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Handle one JSON-RPC 2.0 request dict and return a JSON-RPC 2.0 response dict."""
        if not isinstance(request, Mapping):
            return _jsonrpc_error(None, _JSONRPC_INVALID_REQUEST, "request must be a JSON object")

        raw_id = request.get("id")
        if raw_id is not None and (isinstance(raw_id, bool) or not isinstance(raw_id, int | str)):
            return _jsonrpc_error(
                None, _JSONRPC_INVALID_REQUEST, "request id must be int, str, or null"
            )
        req_id: int | str | None = raw_id
        if type(req_id) is str:
            try:
                _check_utf8_str(req_id, "id", allow_empty=True)
            except SourceError as exc:
                return _jsonrpc_error(None, _JSONRPC_INVALID_REQUEST, str(exc))
        elif type(req_id) is int:
            try:
                str(req_id)
            except ValueError:
                return _jsonrpc_error(
                    None,
                    _JSONRPC_INVALID_REQUEST,
                    "request id exceeds integer serialization limit",
                )

        try:
            encoded_req = _strict_json_dumps(request).encode("utf-8")
        except SourceError as exc:
            return _jsonrpc_error(req_id, _JSONRPC_INVALID_REQUEST, str(exc))
        if len(encoded_req) > self._max_request_bytes:
            return _jsonrpc_error(
                req_id,
                _JSONRPC_INVALID_REQUEST,
                f"request payload ({len(encoded_req)} bytes) exceeds max_request_bytes "
                f"({self._max_request_bytes})",
            )

        if request.get("jsonrpc") != "2.0":
            return _jsonrpc_error(req_id, _JSONRPC_INVALID_REQUEST, "jsonrpc field must be '2.0'")

        method = request.get("method")
        if type(method) is not str or not method:
            return _jsonrpc_error(
                req_id, _JSONRPC_INVALID_REQUEST, "method must be a non-empty string"
            )

        params = request.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            return _jsonrpc_error(req_id, _JSONRPC_INVALID_PARAMS, "params must be a JSON object")

        if method == "initialize":
            from arah import __version__ as arah_version

            result: dict[str, Any] = {
                "capabilities": {"tools": {}},
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "serverInfo": {"name": "arah-mcp", "version": arah_version},
            }
            return self._bounded_success(req_id, result)

        if method == "tools/list":
            if params:
                return _jsonrpc_error(
                    req_id,
                    _JSONRPC_INVALID_PARAMS,
                    f"tools/list does not accept unknown parameters: {sorted(params)}",
                )
            return self._bounded_success(req_id, {"tools": list(self.list_tools())})

        if method == "tools/call":
            unknown_top = sorted(set(params) - {"name", "arguments"})
            if unknown_top:
                return _jsonrpc_error(
                    req_id,
                    _JSONRPC_INVALID_PARAMS,
                    f"tools/call rejected unknown parameter(s): {unknown_top}",
                )
            tool_name = params.get("name")
            if type(tool_name) is not str or not tool_name:
                return _jsonrpc_error(
                    req_id, _JSONRPC_INVALID_PARAMS, "tools/call requires non-empty string 'name'"
                )
            spec = self._tools.get(tool_name)
            if spec is None:
                return _jsonrpc_error(
                    req_id, _JSONRPC_METHOD_NOT_FOUND, f"unknown tool {tool_name!r}"
                )
            raw_args = params.get("arguments", {})
            try:
                validated_args = _validate_tool_arguments(spec, raw_args)
            except SourceError as exc:
                return _jsonrpc_error(
                    req_id,
                    _JSONRPC_INVALID_PARAMS,
                    str(exc),
                    data={"code": exc.code, "hint": exc.hint, "path": exc.path},
                )
            try:
                tool_out = spec.handler(validated_args)
                if not isinstance(tool_out, Mapping):
                    raise SourceError(
                        f"tool {tool_name!r} handler must return a mapping",
                        code="src.mcp_handler",
                    )
                text_out = _strict_json_dumps(tool_out)
                structured = json.loads(text_out)
            except BudgetError as exc:
                return _jsonrpc_error(
                    req_id,
                    _JSONRPC_BUDGET_ERROR,
                    str(exc),
                    data={"code": exc.code, "hint": exc.hint, "path": exc.path},
                )
            except ArahError as exc:
                rpc_code = (
                    _JSONRPC_INVALID_PARAMS
                    if exc.code in _MCP_PARAM_ERROR_CODES
                    else _JSONRPC_ARAH_ERROR
                )
                return _jsonrpc_error(
                    req_id,
                    rpc_code,
                    str(exc),
                    data={"code": exc.code, "hint": exc.hint, "path": exc.path},
                )
            except Exception as exc:
                safe_msg = f"internal tool error: {type(exc).__name__}: {exc}".encode(
                    "utf-8", errors="replace"
                ).decode("utf-8")
                return _jsonrpc_error(
                    req_id,
                    _JSONRPC_INTERNAL_ERROR,
                    safe_msg,
                    data={"code": "src.mcp_internal_error"},
                )
            mcp_result = {
                "content": [{"text": text_out, "type": "text"}],
                "isError": False,
                "structuredContent": structured,
            }
            return self._bounded_success(req_id, mcp_result)

        return _jsonrpc_error(req_id, _JSONRPC_METHOD_NOT_FOUND, f"unknown method {method!r}")

    def _bounded_success(self, req_id: int | str | None, result: dict[str, Any]) -> dict[str, Any]:
        resp = {"id": req_id, "jsonrpc": "2.0", "result": result}
        try:
            raw = _strict_json_dumps(resp).encode("utf-8")
        except SourceError as exc:
            return _jsonrpc_error(req_id, _JSONRPC_ARAH_ERROR, str(exc))
        if len(raw) > self._max_response_bytes:
            return _jsonrpc_error(
                req_id,
                _JSONRPC_ARAH_ERROR,
                f"response payload ({len(raw)} bytes) exceeds max_response_bytes "
                f"({self._max_response_bytes})",
                data={"code": "src.payload_too_large"},
            )
        return resp

    # ------------------------------------------------------------------ Built-in 36 arah tools

    def _register_builtin_tools(self) -> None:
        # 1. arah_ridge_fit
        def _tool_ridge_fit(args: Mapping[str, Any]) -> Mapping[str, Any]:
            raw_lams = args.get("lambdas")
            if isinstance(raw_lams, list) and len(raw_lams) > _MCP_MAX_LAMBDAS_LEN:
                raise SourceError(
                    f"lambdas length ({len(raw_lams)}) exceeds server cap of "
                    f"{_MCP_MAX_LAMBDAS_LEN}",
                    code="src.mcp_invalid_params",
                )
            from arah.fb.solvers import ridge_fit

            res = ridge_fit(
                args["X"],
                args["Y"],
                lambdas=raw_lams,
                auto_loo=args.get("auto_loo", True),
                fit_intercept=args.get("fit_intercept", False),
            )
            return res.to_json()

        self.register_tool(
            "arah_ridge_fit",
            "Closed-form float64 SVD/Woodbury ridge regression with exact PRESS/LOO selection.",
            {
                "type": "object",
                "properties": {
                    "X": {"type": "array"},
                    "Y": {"type": "array"},
                    "lambdas": {"type": ["array", "number", "null"]},
                    "auto_loo": {"type": "boolean"},
                    "fit_intercept": {"type": "boolean"},
                },
                "required": ["X", "Y"],
                "additionalProperties": False,
            },
            _tool_ridge_fit,
        )

        # 2. arah_null_space_fit
        def _tool_null_space_fit(args: Mapping[str, Any]) -> Mapping[str, Any]:
            from arah.fb.solvers import null_space_fit

            res = null_space_fit(
                args["K_edit"],
                args["R_target"],
                args["K_preserve"],
                lam=args.get("lam", 1.0),
                auto_loo=args.get("auto_loo", False),
                max_null_drift=args.get("max_null_drift"),
                eps=args.get("eps", 1e-8),
                exact_null=args.get("exact_null"),
            )
            return res.to_json()

        self.register_tool(
            "arah_null_space_fit",
            "AlphaEdit closed-form null-space-projected weight update preserving K_preserve.",
            {
                "type": "object",
                "properties": {
                    "K_edit": {"type": "array"},
                    "R_target": {"type": "array"},
                    "K_preserve": {"type": "array"},
                    "lam": {"type": "number"},
                    "auto_loo": {"type": "boolean"},
                    "max_null_drift": {"type": ["number", "null"]},
                    "eps": {"type": "number"},
                    "exact_null": {"type": ["boolean", "null"]},
                },
                "required": ["K_edit", "R_target", "K_preserve"],
                "additionalProperties": False,
            },
            _tool_null_space_fit,
        )

        # 3. arah_exact_rational_ridge_fit
        def _tool_exact_rational_ridge_fit(args: Mapping[str, Any]) -> Mapping[str, Any]:
            max_dim = _check_mcp_int_bound(
                args.get("max_dim", 256),
                "max_dim",
                min_value=1,
                max_value=_MCP_MAX_RATIONAL_DIM,
            )
            _check_mcp_2d_dims(args["X"], "X", max_cols=_MCP_MAX_RATIONAL_DIM)
            import torch

            from arah.fb.solvers import exact_rational_ridge_fit

            dtype_map = {
                "float64": torch.float64,
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }
            dt_name = args.get("target_dtype", "float32")
            if dt_name not in dtype_map:
                raise SourceError(
                    f"target_dtype must be one of {sorted(dtype_map)}, got {dt_name!r}",
                    code="src.invalid",
                )
            res = exact_rational_ridge_fit(
                args["X"],
                args["Y"],
                lam=args.get("lam", 0.0),
                max_dim=max_dim,
                target_dtype=dtype_map[dt_name],
            )
            return res.to_json()

        self.register_tool(
            "arah_exact_rational_ridge_fit",
            "Exact dyadic-rational Bareiss ridge regression in Q with single final rounding.",
            {
                "type": "object",
                "properties": {
                    "X": {"type": "array"},
                    "Y": {"type": "array"},
                    "lam": {"type": "number"},
                    "max_dim": {"type": "integer"},
                    "target_dtype": {
                        "type": "string",
                        "enum": ["float64", "float32", "float16", "bfloat16"],
                    },
                },
                "required": ["X", "Y"],
                "additionalProperties": False,
            },
            _tool_exact_rational_ridge_fit,
        )

        # 4. arah_diagnose_capacity
        def _tool_diagnose_capacity(args: Mapping[str, Any]) -> Mapping[str, Any]:
            from arah.cap.diagnose import diagnose_capacity

            diag = diagnose_capacity(
                train_loss=args["train_loss"],
                val_loss=args["val_loss"],
                loo_loss=args.get("loo_loss"),
                linear_probe_val_loss=args.get("linear_probe_val_loss"),
                nonlinear_probe_val_loss=args.get("nonlinear_probe_val_loss"),
                n_eff=args["n_eff"],
                dof_count=args["dof_count"],
                target_loss=args.get("target_loss"),
                zero_weight_fraction=args.get("zero_weight_fraction"),
                editability_score=args.get("editability_score"),
                wider_val_loss=args.get("wider_val_loss"),
                more_data_val_loss=args.get("more_data_val_loss"),
                probe_class_scope=args.get("probe_class_scope", "linear-ridge-probe"),
                n_min=args.get("n_min"),
            )
            return diag.to_json()

        self.register_tool(
            "arah_diagnose_capacity",
            "Evidence-gated, probe-class-scoped capacity diagnosis.",
            {
                "type": "object",
                "properties": {
                    "train_loss": {"type": "number"},
                    "val_loss": {"type": "number"},
                    "loo_loss": {"type": ["number", "null"]},
                    "linear_probe_val_loss": {"type": ["number", "null"]},
                    "nonlinear_probe_val_loss": {"type": ["number", "null"]},
                    "n_eff": {"type": "number"},
                    "dof_count": {"type": "number"},
                    "target_loss": {"type": ["number", "null"]},
                    "zero_weight_fraction": {"type": ["number", "null"]},
                    "editability_score": {"type": ["number", "null"]},
                    "wider_val_loss": {"type": ["number", "null"]},
                    "more_data_val_loss": {"type": ["number", "null"]},
                    "probe_class_scope": {"type": "string"},
                    "n_min": {"type": ["integer", "null"]},
                },
                "required": ["train_loss", "val_loss", "n_eff", "dof_count"],
                "additionalProperties": False,
            },
            _tool_diagnose_capacity,
        )

        # 5. arah_check_shift
        def _tool_check_shift(args: Mapping[str, Any]) -> Mapping[str, Any]:
            n_bins = _check_mcp_int_bound(
                args.get("n_bins", 10),
                "n_bins",
                min_value=1,
                max_value=_MCP_MAX_SHIFT_BINS,
            )
            from arah.eval.shift import check_shift

            report = check_shift(
                args["source_covariates"],
                args["target_covariates"],
                lipschitz_bounds=args.get("lipschitz_bounds"),
                n_bins=n_bins,
            )
            return {
                "covariates": {
                    name: {
                        "disjoint_support": cov.disjoint_support,
                        "kind": cov.kind,
                        "lipschitz_constant": cov.lipschitz_constant,
                        "lipschitz_risk_shift": cov.lipschitz_risk_shift,
                        "name": cov.name,
                        "support_overlap": cov.support_overlap,
                        "tv": cov.tv,
                        "wasserstein1": cov.wasserstein1,
                    }
                    for name, cov in report.covariates.items()
                },
                "disjoint_covariates": list(report.disjoint_covariates),
                "findings": list(report.findings),
                "max_tv": report.max_tv,
                "tv_envelope_vacuous": report.tv_envelope_vacuous,
            }

        self.register_tool(
            "arah_check_shift",
            "Multi-covariate distribution shift, disjoint-support vacuity, and W1 Lipschitz audit.",
            {
                "type": "object",
                "properties": {
                    "source_covariates": {"type": "object"},
                    "target_covariates": {"type": "object"},
                    "lipschitz_bounds": {"type": ["object", "null"]},
                    "n_bins": {"type": "integer"},
                },
                "required": ["source_covariates", "target_covariates"],
                "additionalProperties": False,
            },
            _tool_check_shift,
        )

        # 6. arah_surrogate_paradox_check
        def _tool_surrogate_paradox_check(args: Mapping[str, Any]) -> Mapping[str, Any]:
            from arah.eval.shift import surrogate_paradox_check

            res = surrogate_paradox_check(args["rho_ts"], args["rho_sy"])
            return {
                "rho_sy": res.rho_sy,
                "rho_ts": res.rho_ts,
                "rho_ty_lower": res.rho_ty_lower,
                "rho_ty_upper": res.rho_ty_upper,
                "sign_guaranteed": res.sign_guaranteed,
            }

        self.register_tool(
            "arah_surrogate_paradox_check",
            "Exact 3x3 correlation-cone surrogate-paradox check and sign-preservation barrier.",
            {
                "type": "object",
                "properties": {
                    "rho_ts": {"type": "number"},
                    "rho_sy": {"type": "number"},
                },
                "required": ["rho_ts", "rho_sy"],
                "additionalProperties": False,
            },
            _tool_surrogate_paradox_check,
        )

        # 7. arah_build_epoch_brief
        def _tool_build_epoch_brief(args: Mapping[str, Any]) -> Mapping[str, Any]:
            from arah.run.brief import EpochBrief, build_epoch_brief

            max_chars = args.get("max_chars", 8000)
            notes_val = args.get("notes", "")
            if self._authoring_run is not None and "epoch" not in args:
                if notes_val and not self._authoring_run.search_closed:
                    _screen_text_for_raw_gate_leaks(notes_val, "brief notes")
                brief = build_epoch_brief(
                    self._authoring_run,
                    top_error_regions=args.get("top_error_regions", ()),
                    ulp_fragility_warnings=args.get("ulp_fragility_warnings", ()),
                    capacity_diagnosis=args.get("capacity_diagnosis"),
                    three_axis_verdict=args.get("three_axis_verdict"),
                    readout_verdict=args.get("readout_verdict"),
                    failure_summary=args.get("failure_summary"),
                    architecture_bottleneck_summary=args.get("architecture_bottleneck_summary"),
                    notes=notes_val,
                )
            else:
                search_closed_val = bool(args.get("search_closed", False))
                if notes_val and not search_closed_val:
                    _screen_text_for_raw_gate_leaks(notes_val, "brief notes")
                raw_rankings = args.get("edit_family_rankings", ())
                parsed_rankings: list[tuple[str, float]] = []
                for idx, pair in enumerate(raw_rankings):
                    if not isinstance(pair, list | tuple) or len(pair) != 2:
                        raise SourceError(
                            f"edit_family_rankings[{idx}] must be a 2-element [name, score] list",
                            code="src.invalid",
                        )
                    fam_name = _check_utf8_str(pair[0], f"edit_family_rankings[{idx}][0]")
                    raw_score = pair[1]
                    if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
                        raise SourceError(
                            f"edit_family_rankings[{idx}][1] must be a finite number",
                            code="src.invalid",
                        )
                    try:
                        score_f = float(raw_score)
                    except OverflowError as exc:
                        raise SourceError(
                            f"edit_family_rankings[{idx}][1] overflows float64",
                            code="src.overflow",
                        ) from exc
                    if not math.isfinite(score_f):
                        raise SourceError(
                            f"edit_family_rankings[{idx}][1] must be finite",
                            code="src.invalid",
                        )
                    parsed_rankings.append((fam_name, 0.0 if score_f == 0.0 else score_f))

                brief = EpochBrief(
                    epoch=args.get("epoch", 0),
                    pathway=args.get("pathway", "no-training-observed"),
                    search_closed=args.get("search_closed", False),
                    remaining_budgets=args.get("remaining_budgets", {}),
                    practice_curve=tuple(args.get("practice_curve", ())),
                    practice_trend=args.get("practice_trend", "insufficient_data"),
                    coarse_gate_status=args.get("coarse_gate_status", {}),
                    top_error_regions=tuple(args.get("top_error_regions", ())),
                    ulp_fragility_warnings=tuple(args.get("ulp_fragility_warnings", ())),
                    capacity_diagnosis=args.get("capacity_diagnosis"),
                    three_axis_verdict=args.get("three_axis_verdict"),
                    readout_verdict=args.get("readout_verdict"),
                    failure_summary=args.get("failure_summary"),
                    architecture_bottleneck_summary=args.get("architecture_bottleneck_summary"),
                    next_action=args.get("next_action", "edit"),
                    next_action_reason=args.get("next_action_reason", ""),
                    edit_family_rankings=tuple(parsed_rankings),
                    active_branch=args.get("active_branch"),
                    notes=args.get("notes", ""),
                )
            return {
                "brief": brief.to_json(),
                "markdown": brief.to_markdown(max_chars=max_chars),
            }

        self.register_tool(
            "arah_build_epoch_brief",
            "Build a deterministic, bounded, leak-free EpochBrief (JSON + Markdown).",
            {
                "type": "object",
                "properties": {
                    "epoch": {"type": "integer"},
                    "pathway": {
                        "type": "string",
                        "enum": ["no-training-observed", "write-then-polish"],
                    },
                    "search_closed": {"type": "boolean"},
                    "remaining_budgets": {"type": "object"},
                    "practice_curve": {"type": "array"},
                    "practice_trend": {"type": "string"},
                    "coarse_gate_status": {"type": "object"},
                    "top_error_regions": {"type": "array"},
                    "ulp_fragility_warnings": {"type": "array"},
                    "capacity_diagnosis": {"type": ["string", "null"]},
                    "three_axis_verdict": {"type": ["string", "null"]},
                    "readout_verdict": {"type": ["string", "null"]},
                    "failure_summary": {"type": ["string", "object", "null"]},
                    "architecture_bottleneck_summary": {"type": ["string", "object", "null"]},
                    "next_action": {
                        "type": "string",
                        "enum": ["edit", "explore_branch", "acquire", "stop"],
                    },
                    "next_action_reason": {"type": "string"},
                    "edit_family_rankings": {"type": "array"},
                    "active_branch": {"type": ["string", "null"]},
                    "notes": {"type": "string"},
                    "max_chars": {"type": "integer"},
                },
                "required": [],
                "additionalProperties": False,
            },
            _tool_build_epoch_brief,
        )

        # 8. arah_render_report
        def _tool_render_report(args: Mapping[str, Any]) -> Mapping[str, Any]:
            from arah.claim.report import LedgerRecord, ReportGuard

            if "records" in args and args["records"] is not None:
                recs = [LedgerRecord.from_json(r) for r in args["records"]]
                guard = ReportGuard(recs)
            elif self._report_guard is not None:
                guard = self._report_guard
            else:
                guard = ReportGuard()
            rendered = guard.render(
                args["template"],
                declared_claims=args.get("declared_claims", ()),
                require_wsp12=args.get("require_wsp12", False),
                wsp12_metadata=args.get("wsp12_metadata"),
            )
            return rendered.to_json()

        self.register_tool(
            "arah_render_report",
            "Render a ledger-bound report audited for unlinked numbers and overstatements.",
            {
                "type": "object",
                "properties": {
                    "template": {"type": "string"},
                    "records": {"type": ["array", "null"]},
                    "declared_claims": {"type": "array"},
                    "require_wsp12": {"type": "boolean"},
                    "wsp12_metadata": {"type": ["object", "null"]},
                },
                "required": ["template"],
                "additionalProperties": False,
            },
            _tool_render_report,
        )

        # 9. arah_match_procedures
        def _tool_match_procedures(args: Mapping[str, Any]) -> Mapping[str, Any]:
            matched = self._procedure_library.match(
                args["diagnostic_signature"],
                min_success_rate=args.get("min_success_rate", 0.5),
                max_false_repair_rate=args.get("max_false_repair_rate", 0.1),
                include_guardrails=args.get("include_guardrails", False),
            )
            guardrails = self._procedure_library.matched_guardrails(args["diagnostic_signature"])
            return {
                "count": len(matched),
                "guardrails": [g.to_json() for g in guardrails],
                "procedures": [p.to_json() for p in matched],
            }

        self.register_tool(
            "arah_match_procedures",
            "Retrieve ranked model-agnostic repair procedures and active guardrails for a "
            "diagnostic signature.",
            {
                "type": "object",
                "properties": {
                    "diagnostic_signature": {"type": "object"},
                    "min_success_rate": {"type": "number"},
                    "max_false_repair_rate": {"type": "number"},
                    "include_guardrails": {"type": "boolean"},
                },
                "required": ["diagnostic_signature"],
                "additionalProperties": False,
            },
            _tool_match_procedures,
        )

        # 10. arah_fit_noise_scaling
        def _tool_fit_noise_scaling(args: Mapping[str, Any]) -> Mapping[str, Any]:
            from arah.cap.noise_scaling import (
                NoiseScalingPoint,
                diagnose_three_axis_bottleneck,
                fit_noise_scaling_law,
            )

            raw_pts = args["points"]
            if not isinstance(raw_pts, list) or not raw_pts:
                raise SourceError("points must be a non-empty list of objects", code="src.invalid")
            allowed_pt_keys = frozenset({"snr", "mutual_info_nats", "label", "loo_r2"})
            pts: list[NoiseScalingPoint] = []
            for idx, item in enumerate(raw_pts):
                if not isinstance(item, Mapping):
                    raise SourceError(f"points[{idx}] must be an object", code="src.invalid")
                unknown = sorted(set(item) - allowed_pt_keys)
                if unknown:
                    raise SourceError(
                        f"points[{idx}] has unknown keys: {unknown}", code="src.invalid"
                    )
                if "snr" not in item or "mutual_info_nats" not in item:
                    raise SourceError(
                        f"points[{idx}] requires 'snr' and 'mutual_info_nats'",
                        code="src.invalid",
                    )
                pts.append(
                    NoiseScalingPoint(
                        snr=item["snr"],
                        mutual_info_nats=item["mutual_info_nats"],
                        label=item.get("label"),
                        loo_r2=item.get("loo_r2"),
                    )
                )
            operating_snr = args.get("operating_snr")
            fit = fit_noise_scaling_law(pts, operating_snr=operating_snr)
            diag_json: dict[str, Any] | None = None
            if operating_snr is not None:
                diag = diagnose_three_axis_bottleneck(
                    fit,
                    operating_snr=operating_snr,
                    capacity_gain_per_2x=args.get("capacity_gain_per_2x"),
                    data_gain_per_2x=args.get("data_gain_per_2x"),
                )
                diag_json = diag.to_json()
            return {"fit": fit.to_json(), "three_axis_diagnosis": diag_json}

        self.register_tool(
            "arah_fit_noise_scaling",
            "Fit the 3-axis measurement-noise scaling law I(SNR) and optionally diagnose "
            "the 3-axis bottleneck at an operating SNR.",
            {
                "type": "object",
                "properties": {
                    "points": {"type": "array"},
                    "operating_snr": {"type": ["number", "null"]},
                    "capacity_gain_per_2x": {"type": ["number", "null"]},
                    "data_gain_per_2x": {"type": ["number", "null"]},
                },
                "required": ["points"],
                "additionalProperties": False,
            },
            _tool_fit_noise_scaling,
        )

        # 11. arah_diagnose_readout_vs_reasoning
        def _tool_diagnose_readout_vs_reasoning(args: Mapping[str, Any]) -> Mapping[str, Any]:
            from arah.xfer.dark_fold import diagnose_readout_vs_reasoning

            diag = diagnose_readout_vs_reasoning(
                args["output_scores"],
                args["native_probe_scores"],
                args["labels"],
                transferred_probe_scores=args.get("transferred_probe_scores"),
                inference_only_scores=args.get("inference_only_scores"),
                solved_threshold=args.get("solved_threshold", 0.85),
                probe_threshold=args.get("probe_threshold", 0.7),
                min_probe_lift=args.get("min_probe_lift", 0.05),
            )
            return diag.to_json()

        self.register_tool(
            "arah_diagnose_readout_vs_reasoning",
            "Diagnose whether a task failure is a recoverable readout bottleneck vs "
            "a genuine latent reasoning failure.",
            {
                "type": "object",
                "properties": {
                    "output_scores": {"type": "array"},
                    "native_probe_scores": {"type": "array"},
                    "labels": {"type": "array"},
                    "transferred_probe_scores": {"type": ["array", "null"]},
                    "inference_only_scores": {"type": ["array", "null"]},
                    "solved_threshold": {"type": "number"},
                    "probe_threshold": {"type": "number"},
                    "min_probe_lift": {"type": "number"},
                },
                "required": ["output_scores", "native_probe_scores", "labels"],
                "additionalProperties": False,
            },
            _tool_diagnose_readout_vs_reasoning,
        )

        # 12. arah_verify_protocol
        def _tool_verify_protocol(args: Mapping[str, Any]) -> Mapping[str, Any]:
            from arah.claim.protocol import (
                ProtocolSpec,
                ProtocolStep,
                compile_and_verify_protocol,
            )

            spec = ProtocolSpec.from_json(args["spec"])
            raw_steps = args["transcript"]
            if not isinstance(raw_steps, list):
                raise SourceError("transcript must be a list of step objects", code="src.invalid")
            steps = tuple(ProtocolStep.from_json(s) for s in raw_steps)
            cert = compile_and_verify_protocol(spec, steps)
            return cert.to_json()

        self.register_tool(
            "arah_verify_protocol",
            "Compile and verify an experimental evaluation transcript against a ProtocolSpec.",
            {
                "type": "object",
                "properties": {
                    "spec": {"type": "object"},
                    "transcript": {"type": "array"},
                },
                "required": ["spec", "transcript"],
                "additionalProperties": False,
            },
            _tool_verify_protocol,
        )

        # 13. arah_rlda_fit
        def _tool_rlda_fit(args: Mapping[str, Any]) -> Mapping[str, Any]:
            auto_loo = args.get("auto_loo", True)
            raw_lams = args.get("lambdas")
            raw_gammas = args.get("shrink_gamma")
            if isinstance(raw_lams, list):
                if len(raw_lams) > _MCP_MAX_RLDA_GRID_AXIS:
                    raise SourceError(
                        f"lambdas length ({len(raw_lams)}) exceeds server cap of "
                        f"{_MCP_MAX_RLDA_GRID_AXIS}",
                        code="src.mcp_invalid_params",
                    )
                n_lam = len(raw_lams)
            elif raw_lams is None:
                n_lam = 9 if auto_loo else 1
            else:
                n_lam = 1
            if isinstance(raw_gammas, list):
                if len(raw_gammas) > _MCP_MAX_RLDA_GRID_AXIS:
                    raise SourceError(
                        f"shrink_gamma length ({len(raw_gammas)}) exceeds server cap of "
                        f"{_MCP_MAX_RLDA_GRID_AXIS}",
                        code="src.mcp_invalid_params",
                    )
                n_gamma = len(raw_gammas)
            elif raw_gammas is None:
                n_gamma = 5 if auto_loo else 1
            else:
                n_gamma = 1
            if n_lam * n_gamma > _MCP_MAX_RLDA_GRID_TOTAL:
                raise SourceError(
                    f"rlda_fit grid size len(lambdas) * len(shrink_gamma) = "
                    f"{n_lam} * {n_gamma} = {n_lam * n_gamma} exceeds server cap of "
                    f"{_MCP_MAX_RLDA_GRID_TOTAL}",
                    code="src.mcp_invalid_params",
                )
            from arah.fb.solvers import rlda_fit

            res = rlda_fit(
                args["X"],
                args["y"],
                lambdas=raw_lams,
                shrink_gamma=raw_gammas,
                auto_loo=auto_loo,
            )
            return res.to_json()

        self.register_tool(
            "arah_rlda_fit",
            "Exact zero-training Regularized Linear Discriminant Analysis with exact LOO "
            "hyperparameter selection over (shrink_gamma, lam).",
            {
                "type": "object",
                "properties": {
                    "X": {"type": "array"},
                    "y": {"type": "array"},
                    "lambdas": {"type": ["array", "number", "null"]},
                    "shrink_gamma": {"type": ["array", "number", "null"]},
                    "auto_loo": {"type": "boolean"},
                },
                "required": ["X", "y"],
                "additionalProperties": False,
            },
            _tool_rlda_fit,
        )

        # 14. arah_multinomial_irls_fit
        def _tool_multinomial_irls_fit(args: Mapping[str, Any]) -> Mapping[str, Any]:
            max_iter = _check_mcp_int_bound(
                args.get("max_iter", 25),
                "max_iter",
                min_value=1,
                max_value=_MCP_MAX_IRLS_ITER,
            )
            from arah.fb.solvers import multinomial_irls_fit

            res = multinomial_irls_fit(
                args["X"],
                args["y"],
                lam=args.get("lam", 1.0),
                max_iter=max_iter,
                tol=args.get("tol", 1e-6),
                fit_intercept=args.get("fit_intercept", True),
            )
            return res.to_json()

        self.register_tool(
            "arah_multinomial_irls_fit",
            "Exact Bohning zero-autograd single-Cholesky multinomial MM-IRLS classifier.",
            {
                "type": "object",
                "properties": {
                    "X": {"type": "array"},
                    "y": {"type": "array"},
                    "lam": {"type": "number"},
                    "max_iter": {"type": "integer"},
                    "tol": {"type": "number"},
                    "fit_intercept": {"type": "boolean"},
                },
                "required": ["X", "y"],
                "additionalProperties": False,
            },
            _tool_multinomial_irls_fit,
        )

        # 15. arah_solve_residual_block
        def _tool_solve_residual_block(args: Mapping[str, Any]) -> Mapping[str, Any]:
            hidden_dim = _check_mcp_int_bound(
                args.get("hidden_dim", 64),
                "hidden_dim",
                min_value=1,
                max_value=_MCP_MAX_HIDDEN_DIM,
            )
            chunk_size = _check_mcp_int_bound(
                args.get("chunk_size", 2048),
                "chunk_size",
                min_value=1,
                max_value=_MCP_MAX_CHUNK_SIZE,
            )
            raw_lams = args.get("lambdas")
            if isinstance(raw_lams, list) and len(raw_lams) > _MCP_MAX_RLDA_GRID_AXIS:
                raise SourceError(
                    f"lambdas length ({len(raw_lams)}) exceeds server cap of "
                    f"{_MCP_MAX_RLDA_GRID_AXIS}",
                    code="src.mcp_invalid_params",
                )
            from arah.fb.construct import solve_residual_block

            res = solve_residual_block(
                args["X"],
                args["residuals"],
                hidden_dim=hidden_dim,
                activation=args.get("activation", "relu"),
                projection_kind=args.get("projection_kind", "orthogonal_random"),
                lambdas=raw_lams,
                seed=args.get("seed", 0),
                chunk_size=chunk_size,
            )
            full = res.to_json()
            out: dict[str, Any] = {
                "activation": full["activation"],
                "after_loo_mse": full["after_loo_mse"],
                "after_mse": full["after_mse"],
                "alpha": full["alpha"],
                "alpha_star": full["alpha"],
                "before_mse": full["before_mse"],
                "best_lambda": full["best_lambda"],
                "d_in": full["d_in"],
                "d_out": full["d_out"],
                "effective_dof": full["effective_dof"],
                "hidden_dim": full["hidden_dim"],
                "loo_r2_gain": full["loo_r2_gain"],
                "n_samples": full["n_samples"],
                "projection_kind": full["projection_kind"],
                "train_r2_gain": full["train_r2_gain"],
            }
            if args.get("include_weights", False):
                out["b_in"] = full["b_in"]
                out["b_out"] = full["b_out"]
                out["w_in"] = full["w_in"]
                out["w_out"] = full["w_out"]
            return out

        self.register_tool(
            "arah_solve_residual_block",
            "Construct a closed-form nonlinear residual correction block with exact LOO damping.",
            {
                "type": "object",
                "properties": {
                    "X": {"type": "array"},
                    "residuals": {"type": "array"},
                    "hidden_dim": {"type": "integer"},
                    "activation": {
                        "type": "string",
                        "enum": ["relu", "gelu", "tanh", "silu", "cos"],
                    },
                    "projection_kind": {
                        "type": "string",
                        "enum": ["orthogonal_random", "svd_whitened", "gaussian_random"],
                    },
                    "lambdas": {"type": ["array", "number", "null"]},
                    "seed": {"type": "integer"},
                    "chunk_size": {"type": "integer"},
                    "include_weights": {"type": "boolean"},
                },
                "required": ["X", "residuals"],
                "additionalProperties": False,
            },
            _tool_solve_residual_block,
        )

        # 16. arah_analyze_failures
        def _tool_analyze_failures(args: Mapping[str, Any]) -> Mapping[str, Any]:
            top_k_slices = _check_mcp_int_bound(
                args.get("top_k_slices", 5),
                "top_k_slices",
                min_value=1,
                max_value=_MCP_MAX_FAILURE_SLICES,
            )
            min_slice_size = _check_mcp_int_bound(
                args.get("min_slice_size", 5),
                "min_slice_size",
                min_value=1,
            )
            from arah.fb.failure_analysis import analyze_failures

            rep = analyze_failures(
                args["predictions"],
                args["targets"],
                features=args.get("features"),
                feature_names=args.get("feature_names"),
                confidences=args.get("confidences"),
                group_labels=args.get("group_labels"),
                harness_errors=args.get("harness_errors", ()),
                top_k_slices=top_k_slices,
                min_slice_size=min_slice_size,
                sample_ids=args.get("sample_ids"),
            )
            return rep.to_json()

        self.register_tool(
            "arah_analyze_failures",
            "Run preflight anti-cheating screen, top-down failure taxonomy, and failure-slice "
            "discovery returning prescribed levers.",
            {
                "type": "object",
                "properties": {
                    "predictions": {"type": "array"},
                    "targets": {"type": "array"},
                    "features": {"type": ["array", "null"]},
                    "feature_names": {"type": ["array", "null"]},
                    "confidences": {"type": ["array", "null"]},
                    "group_labels": {"type": ["array", "null"]},
                    "harness_errors": {"type": "array"},
                    "top_k_slices": {"type": "integer"},
                    "min_slice_size": {"type": "integer"},
                    "sample_ids": {"type": ["array", "null"]},
                },
                "required": ["predictions", "targets"],
                "additionalProperties": False,
            },
            _tool_analyze_failures,
        )

        # 17. arah_audit_geometric_cleanliness
        def _tool_audit_geometric_cleanliness(args: Mapping[str, Any]) -> Mapping[str, Any]:
            _check_mcp_2d_dims(args["donor_states"], "donor_states", max_cols=_MCP_MAX_GEOMETRY_DIM)
            if args.get("recipient_states") is not None:
                _check_mcp_2d_dims(
                    args["recipient_states"], "recipient_states", max_cols=_MCP_MAX_GEOMETRY_DIM
                )
            from arah.xfer.geometry import audit_geometric_cleanliness

            rep = audit_geometric_cleanliness(
                args["donor_states"],
                args.get("recipient_states"),
                mlp_keys=args.get("mlp_keys"),
                sink_pr_threshold=args.get("sink_pr_threshold", 2.0),
                cka_high_threshold=args.get("cka_high_threshold", 0.8),
                direct_mse_threshold=args.get("direct_mse_threshold", 0.5),
            )
            return rep.to_json()

        self.register_tool(
            "arah_audit_geometric_cleanliness",
            "Audit representation geometry for attention-sink collapse, superposition "
            "interference, CKA decoupling, and MLP selectivity.",
            {
                "type": "object",
                "properties": {
                    "donor_states": {"type": "array"},
                    "recipient_states": {"type": ["array", "null"]},
                    "mlp_keys": {"type": ["array", "null"]},
                    "sink_pr_threshold": {"type": "number"},
                    "cka_high_threshold": {"type": "number"},
                    "direct_mse_threshold": {"type": "number"},
                },
                "required": ["donor_states"],
                "additionalProperties": False,
            },
            _tool_audit_geometric_cleanliness,
        )

        # 18. arah_summarize_calibration
        def _tool_summarize_calibration(args: Mapping[str, Any]) -> Mapping[str, Any]:
            n_bins = _check_mcp_int_bound(
                args.get("n_bins", 10),
                "n_bins",
                min_value=1,
                max_value=_MCP_MAX_CALIBRATION_BINS,
            )
            from arah.eval.panels import summarize_calibration

            res = summarize_calibration(
                args["panels"],
                n_bins=n_bins,
                method=args.get("method", "empirical"),
                calibration_n=args.get("calibration_n"),
                conformal_verified=args.get("conformal_verified", False),
                log_loss_eps=args.get("log_loss_eps", 1e-15),
            )
            return res.to_json()

        self.register_tool(
            "arah_summarize_calibration",
            "Audit multi-panel calibration (ECE, Brier decomposition, log-loss, AUROC, and "
            "nuisance-confounding checks).",
            {
                "type": "object",
                "properties": {
                    "panels": {"type": "object"},
                    "n_bins": {"type": "integer"},
                    "method": {"type": "string", "enum": ["empirical", "conformal"]},
                    "calibration_n": {"type": ["integer", "null"]},
                    "conformal_verified": {"type": "boolean"},
                    "log_loss_eps": {"type": "number"},
                },
                "required": ["panels"],
                "additionalProperties": False,
            },
            _tool_summarize_calibration,
        )

        # 19. arah_paired_eb_eprocess
        def _tool_paired_eb_eprocess(args: Mapping[str, Any]) -> Mapping[str, Any]:
            raw_deltas = args["deltas"]
            if not isinstance(raw_deltas, list) or not raw_deltas:
                raise SourceError(
                    "deltas must be a non-empty array of finite numbers",
                    code="src.invalid",
                )
            clean_deltas: list[float] = []
            for idx, item in enumerate(raw_deltas):
                if isinstance(item, bool) or not isinstance(item, int | float):
                    raise SourceError(
                        f"deltas[{idx}] must be a finite real number, got {type(item).__name__}",
                        code="src.invalid",
                    )
                try:
                    val = float(item)
                except OverflowError as exc:
                    raise SourceError(
                        f"deltas[{idx}] overflows float64",
                        code="src.invalid",
                    ) from exc
                if not math.isfinite(val):
                    raise SourceError(
                        f"deltas[{idx}] must be finite (no NaN/Inf)",
                        code="src.invalid",
                    )
                clean_deltas.append(0.0 if val == 0.0 else val)

            from arah.eval.sequential import paired_eb_eprocess

            res = paired_eb_eprocess(
                clean_deltas,
                alpha=args.get("alpha", 0.05),
                mu0=args.get("mu0", 0.0),
                low=args.get("low", -1.0),
                high=args.get("high", 1.0),
                c=args.get("c", 0.75),
                record_history=args.get("record_history", True),
            )
            return res.to_json()

        self.register_tool(
            "arah_paired_eb_eprocess",
            "Run an anytime-valid paired Empirical-Bernstein sequential e-process on paired "
            "score differences.",
            {
                "type": "object",
                "properties": {
                    "deltas": {"type": "array"},
                    "alpha": {"type": "number"},
                    "mu0": {"type": "number"},
                    "low": {"type": "number"},
                    "high": {"type": "number"},
                    "c": {"type": "number"},
                    "record_history": {"type": "boolean"},
                },
                "required": ["deltas"],
                "additionalProperties": False,
            },
            _tool_paired_eb_eprocess,
        )

        # 20. arah_walsh_hadamard_epistasis
        def _tool_walsh_hadamard_epistasis(args: Mapping[str, Any]) -> Mapping[str, Any]:
            edit_names = args["edit_names"]
            outcomes = args["outcomes"]
            if len(edit_names) > _MCP_MAX_EPISTASIS_EDITS:
                raise SourceError(
                    f"edit_names length ({len(edit_names)}) exceeds server cap of "
                    f"{_MCP_MAX_EPISTASIS_EDITS}",
                    code="src.mcp_invalid_params",
                )
            max_outcomes = 1 << _MCP_MAX_EPISTASIS_EDITS
            if len(outcomes) > max_outcomes:
                raise SourceError(
                    f"outcomes length ({len(outcomes)}) exceeds server cap of {max_outcomes}",
                    code="src.mcp_invalid_params",
                )
            from arah.fb.epistasis import walsh_hadamard_epistasis

            res = walsh_hadamard_epistasis(outcomes, edit_names)
            return res.to_json()

        self.register_tool(
            "arah_walsh_hadamard_epistasis",
            "Compute exact Walsh-Hadamard Fourier variance decomposition and sign-epistasis "
            "diagnostics over edit subsets.",
            {
                "type": "object",
                "properties": {
                    "outcomes": {"type": "array"},
                    "edit_names": {"type": "array"},
                },
                "required": ["outcomes", "edit_names"],
                "additionalProperties": False,
            },
            _tool_walsh_hadamard_epistasis,
        )

        # 21. arah_stress_test_regimes
        def _tool_stress_test_regimes(args: Mapping[str, Any]) -> Mapping[str, Any]:
            _check_mcp_2d_dims(
                args["X"],
                "X",
                max_rows=_MCP_MAX_STRESS_SAMPLES,
                max_cols=_MCP_MAX_STRESS_FEATURES,
            )
            import numpy as np

            from arah.eval.controls import stress_test_regimes

            def _reject_bools(obj: Any, name: str) -> None:
                if type(obj) is bool:
                    raise SourceError(f"{name} must not contain booleans", code="src.invalid")
                if isinstance(obj, list | tuple):
                    for item in obj:
                        _reject_bools(item, name)

            def _as_real_f64(raw: Any, name: str, expected_ndim: int | tuple[int, ...]) -> Any:
                _reject_bools(raw, name)
                try:
                    arr = np.asarray(raw, dtype=np.float64)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise SourceError(f"{name} must be numeric: {exc}", code="src.invalid") from exc
                ndims = (expected_ndim,) if isinstance(expected_ndim, int) else expected_ndim
                if arr.ndim not in ndims or arr.size == 0 or not bool(np.all(np.isfinite(arr))):
                    raise SourceError(
                        f"{name} must be a non-empty finite array with ndim in {ndims}",
                        code="src.invalid",
                    )
                return arr

            def _parse_bias(raw_b_val: Any, w_matrix: Any) -> Any:
                if raw_b_val is None:
                    return None
                if isinstance(raw_b_val, int | float) and not isinstance(raw_b_val, bool):
                    try:
                        b_scalar = float(raw_b_val)
                    except OverflowError as exc:
                        raise SourceError("bias overflows float64", code="src.invalid") from exc
                    if not math.isfinite(b_scalar):
                        raise SourceError("bias must be finite", code="src.invalid")
                    return b_scalar
                b_arr = _as_real_f64(raw_b_val, "bias", 1)
                if w_matrix.ndim == 1:
                    if int(b_arr.shape[0]) != 1:
                        raise SourceError(
                            f"bias length ({b_arr.shape[0]}) is incompatible with 1D weights "
                            "(expected scalar or length 1)",
                            code="src.invalid",
                        )
                    return float(b_arr[0])
                out_dim = int(w_matrix.shape[1])
                if int(b_arr.shape[0]) != out_dim:
                    raise SourceError(
                        f"bias length ({b_arr.shape[0]}) must match weights output dim ({out_dim})",
                        code="src.invalid",
                    )
                return b_arr

            x_arr = _as_real_f64(args["X"], "X", 2)
            y_arr = _as_real_f64(args["y"], "y", 1)
            n_rows, d_feat = int(x_arr.shape[0]), int(x_arr.shape[1])
            if int(y_arr.shape[0]) != n_rows:
                raise SourceError(
                    f"X rows ({n_rows}) must match y length ({y_arr.shape[0]})",
                    code="src.invalid",
                )

            raw_w = args.get("weights")
            raw_b = args.get("bias")
            if raw_w is None:
                from arah.fb.solvers import ridge_fit

                fit = ridge_fit(x_arr, y_arr, auto_loo=True, fit_intercept=True)
                w_arr = np.asarray(fit.weights.detach().cpu().numpy(), dtype=np.float64)
                if raw_b is not None:
                    b_val: Any = _parse_bias(raw_b, w_arr)
                elif fit.intercept is not None:
                    b_val = np.asarray(fit.intercept.detach().cpu().numpy(), dtype=np.float64)
                else:
                    b_val = 0.0
            else:
                w_arr = _as_real_f64(raw_w, "weights", (1, 2))
                if int(w_arr.shape[0]) != d_feat:
                    raise SourceError(
                        f"weights first dim ({w_arr.shape[0]}) must match X cols ({d_feat})",
                        code="src.invalid",
                    )
                parsed_b = _parse_bias(raw_b, w_arr)
                b_val = 0.0 if parsed_b is None else parsed_b

            mode = args.get("mode", "inductive")

            def _inductive(xb: Any) -> Any:
                xa = np.asarray(xb, dtype=np.float64)
                return xa @ w_arr + b_val

            if mode == "inductive":
                pred_fn = _inductive
                ind_fn = None
            elif mode == "batch_center":

                def _batch_center(xb: Any) -> Any:
                    xa = np.asarray(xb, dtype=np.float64)
                    xc = xa - np.mean(xa, axis=0, keepdims=True)
                    return xc @ w_arr + b_val

                pred_fn = _batch_center
                ind_fn = _inductive
            elif mode == "batch_zscore":

                def _batch_zscore(xb: Any) -> Any:
                    xa = np.asarray(xb, dtype=np.float64)
                    if xa.shape[0] < 2:
                        raise ValueError("batch_zscore requires batch size >= 2")
                    mu = np.mean(xa, axis=0, keepdims=True)
                    sd = np.std(xa, axis=0, keepdims=True)
                    sd = np.where(sd > 1e-12, sd, 1.0)
                    return ((xa - mu) / sd) @ w_arr + b_val

                pred_fn = _batch_zscore
                ind_fn = _inductive
            else:
                raise SourceError(f"unsupported mode {mode!r}", code="src.invalid")

            rep = stress_test_regimes(
                pred_fn,
                x_arr,
                y_arr,
                inductive_predict_fn=ind_fn,
                skew_factor=args.get("skew_factor", 3.0),
                seed=args.get("seed", 0),
                atol=args.get("atol", 1e-6),
                score_drop_tol=args.get("score_drop_tol", 0.05),
            )
            return rep.to_json()

        self.register_tool(
            "arah_stress_test_regimes",
            "Stress-test a linear probe or supplied linear model across inductive ablation, "
            "prior skew, singleton batch-size-1 fallback, and permutation invariance.",
            {
                "type": "object",
                "properties": {
                    "X": {"type": "array"},
                    "y": {"type": "array"},
                    "weights": {"type": ["array", "null"]},
                    "bias": {"type": ["number", "array", "null"]},
                    "mode": {
                        "type": "string",
                        "enum": ["inductive", "batch_center", "batch_zscore"],
                    },
                    "skew_factor": {"type": "number"},
                    "seed": {"type": "integer"},
                    "atol": {"type": "number"},
                    "score_drop_tol": {"type": "number"},
                },
                "required": ["X", "y"],
                "additionalProperties": False,
            },
            _tool_stress_test_regimes,
        )

        # 22. arah_compile_lqr_circuit
        def _tool_compile_lqr_circuit(args: Mapping[str, Any]) -> Mapping[str, Any]:
            max_iter = _check_mcp_int_bound(
                args.get("max_iter", 100),
                "max_iter",
                min_value=1,
                max_value=_MCP_MAX_LQR_ITER,
            )
            _check_mcp_2d_dims(
                args["A"],
                "A",
                max_rows=_MCP_MAX_LQR_STATE_DIM,
                max_cols=_MCP_MAX_LQR_STATE_DIM,
            )
            _check_mcp_2d_dims(
                args["B"],
                "B",
                max_rows=_MCP_MAX_LQR_STATE_DIM,
                max_cols=_MCP_MAX_LQR_CONTROL_DIM,
            )
            _check_mcp_2d_dims(
                args["Q"],
                "Q",
                max_rows=_MCP_MAX_LQR_STATE_DIM,
                max_cols=_MCP_MAX_LQR_STATE_DIM,
            )
            _check_mcp_2d_dims(
                args["R"],
                "R",
                max_rows=_MCP_MAX_LQR_CONTROL_DIM,
                max_cols=_MCP_MAX_LQR_CONTROL_DIM,
            )
            from arah.src_comp.circuits import compile_lqr_circuit

            res = compile_lqr_circuit(
                args["A"],
                args["B"],
                args["Q"],
                args["R"],
                x_ref=args.get("x_ref"),
                u_max=args.get("u_max"),
                tol=args.get("tol", 1e-10),
                max_iter=max_iter,
            )
            return res.to_json()

        self.register_tool(
            "arah_compile_lqr_circuit",
            "Compile an exact zero-training discrete-time LQR feedback circuit via pure-NumPy "
            "SDA DARE solver returning gain K, spectral radius, contraction factor, and residual.",
            {
                "type": "object",
                "properties": {
                    "A": {"type": "array"},
                    "B": {"type": "array"},
                    "Q": {"type": "array"},
                    "R": {"type": "array"},
                    "x_ref": {"type": ["array", "null"]},
                    "u_max": {"type": ["number", "array", "null"]},
                    "tol": {"type": "number"},
                    "max_iter": {"type": "integer"},
                },
                "required": ["A", "B", "Q", "R"],
                "additionalProperties": False,
            },
            _tool_compile_lqr_circuit,
        )

        # Shared helpers for architecture-copilot MCP tools (23, 24, 31, 36)
        def _parse_arch_spec_mcp(raw_spec: Any, *, max_nodes: int = _MCP_MAX_ARCH_NODES) -> Any:
            if not isinstance(raw_spec, Mapping):
                raise SourceError(
                    "spec must be a JSON object representing an ArchSpec",
                    code="src.mcp_invalid_params",
                )
            raw_mods = raw_spec.get("modalities")
            if isinstance(raw_mods, list):
                if len(raw_mods) > _MCP_MAX_ARCH_MODALITIES:
                    raise SourceError(
                        f"spec.modalities length ({len(raw_mods)}) exceeds server cap of "
                        f"{_MCP_MAX_ARCH_MODALITIES}",
                        code="src.mcp_invalid_params",
                    )
                for idx, mod in enumerate(raw_mods):
                    if isinstance(mod, Mapping) and "input_dim" in mod:
                        _check_mcp_int_bound(
                            mod["input_dim"],
                            f"spec.modalities[{idx}].input_dim",
                            min_value=1,
                            max_value=_MCP_MAX_ARCH_SPEC_DIM,
                        )
            raw_nodes = raw_spec.get("nodes")
            if isinstance(raw_nodes, list):
                if len(raw_nodes) > max_nodes:
                    raise SourceError(
                        f"spec.nodes length ({len(raw_nodes)}) exceeds server cap of {max_nodes}",
                        code="src.mcp_invalid_params",
                    )
                for idx, node in enumerate(raw_nodes):
                    if not isinstance(node, Mapping):
                        continue
                    if "in_dim" in node:
                        _check_mcp_int_bound(
                            node["in_dim"],
                            f"spec.nodes[{idx}].in_dim",
                            min_value=1,
                            max_value=_MCP_MAX_ARCH_SPEC_DIM,
                        )
                    if "out_dim" in node:
                        _check_mcp_int_bound(
                            node["out_dim"],
                            f"spec.nodes[{idx}].out_dim",
                            min_value=1,
                            max_value=_MCP_MAX_ARCH_SPEC_DIM,
                        )
                    cfg = node.get("config")
                    if isinstance(cfg, Mapping):
                        if len(cfg) > _MCP_MAX_ARCH_REPORT_COLLECTION:
                            raise SourceError(
                                f"spec.nodes[{idx}].config key count ({len(cfg)}) exceeds server "
                                f"cap of {_MCP_MAX_ARCH_REPORT_COLLECTION}",
                                code="src.mcp_invalid_params",
                            )
                        for field_name, max_cap in _MCP_ARCH_CONFIG_INT_CAPS.items():
                            if field_name in cfg:
                                _check_mcp_int_bound(
                                    cfg[field_name],
                                    f"spec.nodes[{idx}].config.{field_name}",
                                    min_value=1,
                                    max_value=max_cap,
                                )
            from arah.arch.spec import ArchSpec

            return ArchSpec.from_json(raw_spec)

        def _parse_ssm_eigenvalues_mcp(raw_eigs: Any) -> list[complex] | None:
            if raw_eigs is None:
                return None
            if not isinstance(raw_eigs, list) or not raw_eigs:
                raise SourceError(
                    "ssm_eigenvalues must be a non-empty array of real numbers or [re, im] pairs",
                    code="src.mcp_invalid_params",
                )
            if len(raw_eigs) > _MCP_MAX_ARCH_SSM_EIGS:
                raise SourceError(
                    f"ssm_eigenvalues length ({len(raw_eigs)}) exceeds server cap of "
                    f"{_MCP_MAX_ARCH_SSM_EIGS}",
                    code="src.mcp_invalid_params",
                )
            parsed: list[complex] = []
            for idx, item in enumerate(raw_eigs):
                if isinstance(item, list):
                    if len(item) != 2:
                        raise SourceError(
                            f"ssm_eigenvalues[{idx}] pair must have length 2 ([re, im])",
                            code="src.mcp_invalid_params",
                        )
                    re_f = _to_finite_mcp_float(item[0], f"ssm_eigenvalues[{idx}][0]")
                    im_f = _to_finite_mcp_float(item[1], f"ssm_eigenvalues[{idx}][1]")
                    parsed.append(complex(re_f, im_f))
                else:
                    val_f = _to_finite_mcp_float(item, f"ssm_eigenvalues[{idx}]")
                    parsed.append(complex(val_f, 0.0))
            return parsed

        def _diagnose_arch_from_args(args: Mapping[str, Any]) -> tuple[Any, Any, Any, int]:
            spec_obj = _parse_arch_spec_mcp(args["spec"])
            bpp = _check_mcp_int_bound(
                args.get("bytes_per_param", 4),
                "bytes_per_param",
                min_value=1,
                max_value=_MCP_MAX_ARCH_BYTES_PER_PARAM,
            )
            seed_val = _check_mcp_int_bound(
                args.get("seed", 0),
                "seed",
                min_value=0,
                max_value=(1 << 31) - 1,
            )
            raw_acts = args.get("activations")
            if raw_acts is not None:
                if isinstance(raw_acts, Mapping):
                    if len(raw_acts) > _MCP_MAX_ARCH_ACT_LAYERS:
                        raise SourceError(
                            f"activations layer count ({len(raw_acts)}) exceeds server cap of "
                            f"{_MCP_MAX_ARCH_ACT_LAYERS}",
                            code="src.mcp_invalid_params",
                        )
                    for lname, mat in raw_acts.items():
                        _check_mcp_2d_dims(
                            mat,
                            f"activations[{lname!r}]",
                            max_rows=_MCP_MAX_ARCH_ROWS,
                            max_cols=_MCP_MAX_ARCH_DIM,
                        )
                else:
                    _check_mcp_2d_dims(
                        raw_acts,
                        "activations",
                        max_rows=_MCP_MAX_ARCH_ROWS,
                        max_cols=_MCP_MAX_ARCH_DIM,
                    )

            raw_feats = args.get("features")
            if raw_feats is not None:
                _check_mcp_2d_dims(
                    raw_feats,
                    "features",
                    max_rows=_MCP_MAX_ARCH_ROWS,
                    max_cols=_MCP_MAX_ARCH_DIM,
                )
            raw_resids = args.get("residuals")
            if raw_resids is not None:
                _check_mcp_2d_dims(
                    raw_resids,
                    "residuals",
                    max_rows=_MCP_MAX_ARCH_ROWS,
                    max_cols=_MCP_MAX_ARCH_DIM,
                )
            raw_imps = args.get("layer_importances")
            if raw_imps is not None and len(raw_imps) > _MCP_MAX_ARCH_IMPORTANCES:
                raise SourceError(
                    f"layer_importances length ({len(raw_imps)}) exceeds server cap of "
                    f"{_MCP_MAX_ARCH_IMPORTANCES}",
                    code="src.mcp_invalid_params",
                )

            target_obj = None
            raw_preset = args.get("target_preset")
            if raw_preset is not None:
                from arah.tgt.profile import get_target_preset

                target_obj = get_target_preset(raw_preset)

            ssm_rep = None
            parsed_eigs = _parse_ssm_eigenvalues_mcp(args.get("ssm_eigenvalues"))
            if parsed_eigs is not None:
                from arah.arch.diagnostics import ssm_stability_diagnostic

                ssm_rep = ssm_stability_diagnostic(
                    parsed_eigs,
                    dt=args.get("ssm_dt", 0.1),
                    discretization=args.get("ssm_discretization", "euler"),
                )

            from arah.arch.diagnostics import diagnose_architecture_bottlenecks

            rep = diagnose_architecture_bottlenecks(
                spec_obj,
                activations=raw_acts,
                features=raw_feats,
                residuals=raw_resids,
                layer_importances=raw_imps,
                target=target_obj,
                ssm_report=ssm_rep,
                bytes_per_param=bpp,
                seed=seed_val,
            )
            return spec_obj, rep, target_obj, bpp

        def _parse_bottleneck_report_mcp(raw_rep: Any) -> Any:
            from types import MappingProxyType

            from arah.arch.diagnostics import ArchitectureBottleneckReport, BottleneckFinding

            valid_kinds = {
                "capacity_rank_starved",
                "representation_anisotropy",
                "redundant_depth",
                "recurrence_instability",
                "readout_limited",
                "attention_efficiency",
                "hardware_budget_exceeded",
            }
            req_keys = {
                "spec_name",
                "spec_digest",
                "bottlenecks",
                "primary_bottleneck",
                "prescribed_mutations",
                "recommended_width_multiplier",
                "metrics",
                "brief_summary",
            }
            if not isinstance(raw_rep, Mapping):
                raise SourceError(
                    "bottleneck_report must be a JSON object",
                    code="src.mcp_invalid_params",
                )
            if set(raw_rep) != req_keys:
                raise SourceError(
                    f"bottleneck_report keys must be {sorted(req_keys)}, got {sorted(raw_rep)}",
                    code="src.mcp_invalid_params",
                )
            raw_bns = raw_rep["bottlenecks"]
            if not isinstance(raw_bns, list):
                raise SourceError(
                    "bottleneck_report.bottlenecks must be a list",
                    code="src.mcp_invalid_params",
                )
            if len(raw_bns) > _MCP_MAX_ARCH_FINDINGS:
                raise SourceError(
                    f"bottleneck_report.bottlenecks length ({len(raw_bns)}) exceeds server cap "
                    f"of {_MCP_MAX_ARCH_FINDINGS}",
                    code="src.mcp_invalid_params",
                )

            def _parse_metric_map(raw_m: Any, path: str) -> Mapping[str, float]:
                if not isinstance(raw_m, Mapping):
                    raise SourceError(f"{path} must be a mapping", code="src.mcp_invalid_params")
                if len(raw_m) > _MCP_MAX_ARCH_REPORT_COLLECTION:
                    raise SourceError(
                        f"{path} length ({len(raw_m)}) exceeds server cap of "
                        f"{_MCP_MAX_ARCH_REPORT_COLLECTION}",
                        code="src.mcp_invalid_params",
                    )
                out_m: dict[str, float] = {}
                for mk, mv in raw_m.items():
                    mk_s = _check_utf8_str(mk, f"{path} key")
                    out_m[mk_s] = _to_finite_mcp_float(mv, f"{path}[{mk_s!r}]")
                return MappingProxyType(out_m)

            finding_req = {
                "kind",
                "severity",
                "evidence",
                "affected_nodes",
                "prescribed_action",
                "metrics",
            }
            findings: list[BottleneckFinding] = []
            for idx, item in enumerate(raw_bns):
                if not isinstance(item, Mapping) or set(item) != finding_req:
                    raise SourceError(
                        f"bottleneck_report.bottlenecks[{idx}] must be an object with keys "
                        f"{sorted(finding_req)}",
                        code="src.mcp_invalid_params",
                    )
                kind = item["kind"]
                if type(kind) is not str or kind not in valid_kinds:
                    raise SourceError(
                        f"bottleneck_report.bottlenecks[{idx}].kind invalid: {kind!r}",
                        code="src.mcp_invalid_params",
                    )
                sev_f = _to_finite_mcp_float(
                    item["severity"], f"bottleneck_report.bottlenecks[{idx}].severity"
                )
                if not (0.0 <= sev_f <= 1.0):
                    raise SourceError(
                        f"bottleneck_report.bottlenecks[{idx}].severity must be in [0, 1]",
                        code="src.mcp_invalid_params",
                    )
                ev = _check_utf8_str(
                    item["evidence"], f"bottleneck_report.bottlenecks[{idx}].evidence"
                )
                aff = item["affected_nodes"]
                if not isinstance(aff, list):
                    raise SourceError(
                        f"bottleneck_report.bottlenecks[{idx}].affected_nodes must be a list",
                        code="src.mcp_invalid_params",
                    )
                if len(aff) > _MCP_MAX_ARCH_REPORT_COLLECTION:
                    raise SourceError(
                        f"bottleneck_report.bottlenecks[{idx}].affected_nodes length ({len(aff)}) "
                        f"exceeds server cap of {_MCP_MAX_ARCH_REPORT_COLLECTION}",
                        code="src.mcp_invalid_params",
                    )
                aff_t = tuple(
                    _check_utf8_str(n, f"bottleneck_report.bottlenecks[{idx}].affected_nodes[{j}]")
                    for j, n in enumerate(aff)
                )
                act = _check_utf8_str(
                    item["prescribed_action"],
                    f"bottleneck_report.bottlenecks[{idx}].prescribed_action",
                )
                f_metrics = _parse_metric_map(
                    item["metrics"], f"bottleneck_report.bottlenecks[{idx}].metrics"
                )
                findings.append(
                    BottleneckFinding(
                        kind=kind,  # type: ignore[arg-type]
                        severity=sev_f,
                        evidence=ev,
                        affected_nodes=aff_t,
                        prescribed_action=act,
                        metrics=f_metrics,
                    )
                )

            spec_name = _check_utf8_str(raw_rep["spec_name"], "bottleneck_report.spec_name")
            spec_digest = _check_utf8_str(raw_rep["spec_digest"], "bottleneck_report.spec_digest")
            valid_primary = valid_kinds | {"none"}
            primary_bn = raw_rep["primary_bottleneck"]
            if type(primary_bn) is not str or primary_bn not in valid_primary:
                raise SourceError(
                    f"bottleneck_report.primary_bottleneck invalid: {primary_bn!r}; "
                    f"expected one of {sorted(valid_primary)}",
                    code="src.mcp_invalid_params",
                )
            raw_muts = raw_rep["prescribed_mutations"]
            if not isinstance(raw_muts, list):
                raise SourceError(
                    "bottleneck_report.prescribed_mutations must be a list",
                    code="src.mcp_invalid_params",
                )
            if len(raw_muts) > _MCP_MAX_ARCH_REPORT_COLLECTION:
                raise SourceError(
                    f"bottleneck_report.prescribed_mutations length ({len(raw_muts)}) exceeds "
                    f"server cap of {_MCP_MAX_ARCH_REPORT_COLLECTION}",
                    code="src.mcp_invalid_params",
                )
            muts_t = tuple(
                _check_utf8_str(m, f"bottleneck_report.prescribed_mutations[{i}]")
                for i, m in enumerate(raw_muts)
            )
            raw_wm = raw_rep["recommended_width_multiplier"]
            if raw_wm is None:
                wm_val: float | None = None
            else:
                wm_f = _to_finite_mcp_float(
                    raw_wm, "bottleneck_report.recommended_width_multiplier"
                )
                if wm_f <= 0.0:
                    raise SourceError(
                        "bottleneck_report.recommended_width_multiplier must be finite > 0",
                        code="src.mcp_invalid_params",
                    )
                wm_val = wm_f
            top_metrics = _parse_metric_map(raw_rep["metrics"], "bottleneck_report.metrics")
            brief_sum = _check_utf8_str(raw_rep["brief_summary"], "bottleneck_report.brief_summary")
            return ArchitectureBottleneckReport(
                spec_name=spec_name,
                spec_digest=spec_digest,
                bottlenecks=tuple(findings),
                primary_bottleneck=primary_bn,
                prescribed_mutations=muts_t,
                recommended_width_multiplier=wm_val,
                metrics=top_metrics,
                brief_summary=brief_sum,
            )

        # 23. arah_diagnose_architecture
        def _tool_diagnose_architecture(args: Mapping[str, Any]) -> Mapping[str, Any]:
            _spec_obj, report, _target_obj, _bpp = _diagnose_arch_from_args(args)
            out: dict[str, Any] = report.to_json()
            return out

        self.register_tool(
            "arah_diagnose_architecture",
            "Quantitatively diagnose structural, spectral, residual-capacity, SSM-stability, and "
            "hardware VRAM bottlenecks on an ArchSpec DAG.",
            {
                "type": "object",
                "properties": {
                    "spec": {"type": "object"},
                    "activations": {"type": ["array", "object", "null"]},
                    "features": {"type": ["array", "null"]},
                    "residuals": {"type": ["array", "null"]},
                    "layer_importances": {"type": ["array", "null"]},
                    "target_preset": {"type": ["string", "null"]},
                    "ssm_eigenvalues": {"type": ["array", "null"]},
                    "ssm_dt": {"type": "number"},
                    "ssm_discretization": {
                        "type": "string",
                        "enum": ["euler", "zoh", "bilinear"],
                    },
                    "bytes_per_param": {"type": "integer"},
                    "seed": {"type": "integer"},
                },
                "required": ["spec"],
                "additionalProperties": False,
            },
            _tool_diagnose_architecture,
        )

        # 24. arah_propose_architecture_mutations
        def _tool_propose_architecture_mutations(args: Mapping[str, Any]) -> Mapping[str, Any]:
            max_props = _check_mcp_int_bound(
                args.get("max_proposals", 5),
                "max_proposals",
                min_value=1,
                max_value=_MCP_MAX_ARCH_PROPOSALS,
            )
            _check_mcp_int_bound(
                args.get("seed", 0),
                "seed",
                min_value=0,
                max_value=(1 << 31) - 1,
            )
            raw_rep = args.get("bottleneck_report")
            if raw_rep is not None:
                conflicting = [
                    k
                    for k in (
                        "activations",
                        "features",
                        "residuals",
                        "layer_importances",
                        "ssm_eigenvalues",
                    )
                    if args.get(k) is not None
                ]
                for k in ("ssm_dt", "ssm_discretization"):
                    if k in args:
                        conflicting.append(k)
                if conflicting:
                    raise SourceError(
                        "arah_propose_architecture_mutations cannot combine 'bottleneck_report' "
                        f"with raw diagnostic parameter(s): {conflicting}",
                        code="src.mcp_invalid_params",
                    )
                spec_obj = _parse_arch_spec_mcp(args["spec"])
                bpp = _check_mcp_int_bound(
                    args.get("bytes_per_param", 4),
                    "bytes_per_param",
                    min_value=1,
                    max_value=_MCP_MAX_ARCH_BYTES_PER_PARAM,
                )
                target_obj = None
                raw_preset = args.get("target_preset")
                if raw_preset is not None:
                    from arah.tgt.profile import get_target_preset

                    target_obj = get_target_preset(raw_preset)
                report_obj = _parse_bottleneck_report_mcp(raw_rep)
            else:
                spec_obj, report_obj, target_obj, bpp = _diagnose_arch_from_args(args)

            from arah.arch.ops import propose_architecture_mutations

            proposals = propose_architecture_mutations(
                spec_obj,
                report_obj,
                target=target_obj,
                max_proposals=max_props,
                bytes_per_param=bpp,
            )
            return {
                "n_proposals": len(proposals),
                "primary_bottleneck": report_obj.primary_bottleneck,
                "proposals": [p.to_json() for p in proposals],
                "spec_digest": spec_obj.digest,
                "spec_name": spec_obj.name,
            }

        self.register_tool(
            "arah_propose_architecture_mutations",
            "Synthesize ranked, runnable candidate ArchSpec mutations and closed-form constructor "
            "recipes from a supplied or auto-diagnosed ArchitectureBottleneckReport.",
            {
                "type": "object",
                "properties": {
                    "spec": {"type": "object"},
                    "bottleneck_report": {"type": ["object", "null"]},
                    "activations": {"type": ["array", "object", "null"]},
                    "features": {"type": ["array", "null"]},
                    "residuals": {"type": ["array", "null"]},
                    "layer_importances": {"type": ["array", "null"]},
                    "target_preset": {"type": ["string", "null"]},
                    "ssm_eigenvalues": {"type": ["array", "null"]},
                    "ssm_dt": {"type": "number"},
                    "ssm_discretization": {
                        "type": "string",
                        "enum": ["euler", "zoh", "bilinear"],
                    },
                    "max_proposals": {"type": "integer"},
                    "bytes_per_param": {"type": "integer"},
                    "seed": {"type": "integer"},
                },
                "required": ["spec"],
                "additionalProperties": False,
            },
            _tool_propose_architecture_mutations,
        )

        # 25. arah_identify_modality_components
        def _tool_identify_modality_components(args: Mapping[str, Any]) -> Mapping[str, Any]:
            raw_tensors = args["tensors"]
            if not isinstance(raw_tensors, Mapping):
                raise SourceError(
                    "tensors must be a JSON object mapping tensor name to metadata",
                    code="src.mcp_invalid_params",
                )
            if len(raw_tensors) > _MCP_MAX_MODALITY_TENSORS:
                raise SourceError(
                    f"tensors count ({len(raw_tensors)}) exceeds server cap of "
                    f"{_MCP_MAX_MODALITY_TENSORS}",
                    code="src.mcp_invalid_params",
                )

            allowed_meta_keys = frozenset({"shape", "nbytes", "numel", "bytes_per_elem"})
            source_map: dict[str, tuple[tuple[int, ...], int]] = {}
            for tname, meta in raw_tensors.items():
                clean_name = _check_utf8_str(tname, "tensors key")
                if isinstance(meta, Mapping):
                    unknown_k = sorted(set(meta) - allowed_meta_keys)
                    if unknown_k:
                        raise SourceError(
                            f"tensors[{clean_name!r}] has unknown keys: {unknown_k}",
                            code="src.mcp_invalid_params",
                        )
                    if "shape" not in meta or not isinstance(meta["shape"], list):
                        raise SourceError(
                            f"tensors[{clean_name!r}] requires list field 'shape'",
                            code="src.mcp_invalid_params",
                        )
                    raw_shape = meta["shape"]
                    if len(raw_shape) > _MCP_MAX_MODALITY_NDIM:
                        raise SourceError(
                            f"tensors[{clean_name!r}].shape rank ({len(raw_shape)}) exceeds "
                            f"cap of {_MCP_MAX_MODALITY_NDIM}",
                            code="src.mcp_invalid_params",
                        )
                    dims = tuple(
                        _check_mcp_int_bound(d, f"tensors[{clean_name!r}].shape[{i}]", min_value=0)
                        for i, d in enumerate(raw_shape)
                    )
                    bpe = _check_mcp_int_bound(
                        meta.get("bytes_per_elem", 4),
                        f"tensors[{clean_name!r}].bytes_per_elem",
                        min_value=1,
                        max_value=16,
                    )
                    if "nbytes" in meta:
                        nbytes_val = _check_mcp_int_bound(
                            meta["nbytes"], f"tensors[{clean_name!r}].nbytes", min_value=0
                        )
                        if "numel" in meta:
                            _check_mcp_int_bound(
                                meta["numel"], f"tensors[{clean_name!r}].numel", min_value=0
                            )
                    elif "numel" in meta:
                        numel_val = _check_mcp_int_bound(
                            meta["numel"], f"tensors[{clean_name!r}].numel", min_value=0
                        )
                        nbytes_val = numel_val * bpe
                    else:
                        nbytes_val = int(math.prod(dims)) * bpe
                elif isinstance(meta, list) and len(meta) == 2:
                    raw_shape, raw_size = meta
                    if not isinstance(raw_shape, list):
                        raise SourceError(
                            f"tensors[{clean_name!r}][0] must be a shape list",
                            code="src.mcp_invalid_params",
                        )
                    if len(raw_shape) > _MCP_MAX_MODALITY_NDIM:
                        raise SourceError(
                            f"tensors[{clean_name!r}] shape rank ({len(raw_shape)}) exceeds "
                            f"cap of {_MCP_MAX_MODALITY_NDIM}",
                            code="src.mcp_invalid_params",
                        )
                    dims = tuple(
                        _check_mcp_int_bound(d, f"tensors[{clean_name!r}][0][{i}]", min_value=0)
                        for i, d in enumerate(raw_shape)
                    )
                    nbytes_val = _check_mcp_int_bound(
                        raw_size, f"tensors[{clean_name!r}][1]", min_value=0
                    )
                else:
                    raise SourceError(
                        f"tensors[{clean_name!r}] must be {{shape, numel/nbytes}} or [shape, size]",
                        code="src.mcp_invalid_params",
                    )
                source_map[clean_name] = (dims, nbytes_val)

            raw_router = args.get("router_stats")
            clean_router: dict[str, dict[str, list[float]]] | None = None
            if raw_router is not None:
                if not isinstance(raw_router, Mapping):
                    raise SourceError(
                        "router_stats must be an object or null", code="src.mcp_invalid_params"
                    )
                if len(raw_router) > _MCP_MAX_MODALITY_ROUTER_LAYERS:
                    raise SourceError(
                        f"router_stats layer count ({len(raw_router)}) exceeds server cap of "
                        f"{_MCP_MAX_MODALITY_ROUTER_LAYERS}",
                        code="src.mcp_invalid_params",
                    )
                clean_router = {}
                for layer_k, mod_map in raw_router.items():
                    lk = _check_utf8_str(layer_k, "router_stats key")
                    if not isinstance(mod_map, Mapping) or len(mod_map) > 16:
                        raise SourceError(
                            f"router_stats[{lk!r}] must be a mapping with <= 16 modalities",
                            code="src.mcp_invalid_params",
                        )
                    parsed_mods: dict[str, list[float]] = {}
                    for mod_k, counts in mod_map.items():
                        mk = _check_utf8_str(mod_k, f"router_stats[{lk!r}] key")
                        if not isinstance(counts, list) or len(counts) > _MCP_MAX_MODALITY_EXPERTS:
                            raise SourceError(
                                f"router_stats[{lk!r}][{mk!r}] must be a list with <= "
                                f"{_MCP_MAX_MODALITY_EXPERTS} experts",
                                code="src.mcp_invalid_params",
                            )
                        parsed_mods[mk] = [
                            _to_finite_mcp_float(v, f"router_stats[{lk!r}][{mk!r}][{idx}]")
                            for idx, v in enumerate(counts)
                        ]
                    clean_router[lk] = parsed_mods

            raw_acts = args.get("modality_activations")
            clean_acts: dict[str, dict[str, float]] | None = None
            if raw_acts is not None:
                if not isinstance(raw_acts, Mapping):
                    raise SourceError(
                        "modality_activations must be an object or null",
                        code="src.mcp_invalid_params",
                    )
                if len(raw_acts) > _MCP_MAX_MODALITY_TENSORS:
                    raise SourceError(
                        f"modality_activations count ({len(raw_acts)}) exceeds server cap of "
                        f"{_MCP_MAX_MODALITY_TENSORS}",
                        code="src.mcp_invalid_params",
                    )
                clean_acts = {}
                for comp_k, scores_map in raw_acts.items():
                    ck = _check_utf8_str(comp_k, "modality_activations key")
                    if not isinstance(scores_map, Mapping) or len(scores_map) > 16:
                        raise SourceError(
                            f"modality_activations[{ck!r}] must be a mapping with <= 16 modalities",
                            code="src.mcp_invalid_params",
                        )
                    clean_acts[ck] = {
                        _check_utf8_str(mk, f"modality_activations[{ck!r}] key"): (
                            _to_finite_mcp_float(mv, f"modality_activations[{ck!r}][{mk!r}]")
                        )
                        for mk, mv in scores_map.items()
                    }

            thresh = _to_finite_mcp_float(
                args.get("expert_text_mass_threshold", 0.05),
                "expert_text_mass_threshold",
            )
            from arah.donor.surgery import identify_modality_components

            inv = identify_modality_components(
                source_map,
                target_modality=args.get("target_modality", "text"),
                router_stats=clean_router,
                modality_activations=clean_acts,
                expert_text_mass_threshold=thresh,
            )
            return inv.to_json()

        self.register_tool(
            "arah_identify_modality_components",
            "Classify tensor metadata by modality and identify excisable foreign-modality "
            "submodules and MoE experts without loading weights.",
            {
                "type": "object",
                "properties": {
                    "tensors": {"type": "object"},
                    "target_modality": {
                        "type": "string",
                        "enum": [
                            "text",
                            "vision",
                            "audio",
                            "multimodal_bridge",
                            "shared_backbone",
                            "moe_expert",
                            "unknown",
                        ],
                    },
                    "router_stats": {"type": ["object", "null"]},
                    "modality_activations": {"type": ["object", "null"]},
                    "expert_text_mass_threshold": {"type": "number"},
                },
                "required": ["tensors"],
                "additionalProperties": False,
            },
            _tool_identify_modality_components,
        )

        # 26. arah_fit_platos_key
        def _tool_fit_platos_key(args: Mapping[str, Any]) -> Mapping[str, Any]:
            _check_mcp_2d_dims(
                args["donor_keys"],
                "donor_keys",
                max_rows=_MCP_MAX_PLATONIC_ROWS,
                max_cols=_MCP_MAX_PLATONIC_DIM,
            )
            _check_mcp_2d_dims(
                args["target_keys"],
                "target_keys",
                max_rows=_MCP_MAX_PLATONIC_ROWS,
                max_cols=_MCP_MAX_PLATONIC_DIM,
            )
            b_dim = args.get("bottleneck_dim")
            if b_dim is not None:
                _check_mcp_int_bound(
                    b_dim,
                    "bottleneck_dim",
                    min_value=1,
                    max_value=_MCP_MAX_PLATONIC_DIM,
                )
            ceil_lam = _to_finite_mcp_float(
                args.get("ceiling_ridge_lam", 1e-4), "ceiling_ridge_lam"
            )
            from arah.xfer.platonic import audit_anchor_alignment_ceiling, fit_platos_key

            key_map = fit_platos_key(
                args["donor_keys"],
                args["target_keys"],
                bottleneck_dim=b_dim,
                proper_rotation=args.get("proper_rotation", False),
                scale_mode=args.get("scale_mode", "rms_ratio"),
            )
            ceiling = audit_anchor_alignment_ceiling(
                args["donor_keys"],
                args["target_keys"],
                ridge_lam=ceil_lam,
            )
            full = key_map.to_json()
            out: dict[str, Any] = {
                "anchor_ceiling": ceiling.to_json(),
                "bottleneck_dim": full["bottleneck_dim"],
                "fit_cosine": full["fit_cosine"],
                "fit_r2": full["fit_r2"],
                "global_scale": full["global_scale"],
                "map_digest": full["map_digest"],
                "n_samples": full["n_samples"],
                "orthogonality_defect": full["orthogonality_defect"],
                "proper_rotation": full["proper_rotation"],
                "scale_mode": full["scale_mode"],
                "source_dim": full["source_dim"],
                "target_dim": full["target_dim"],
            }
            if args.get("include_matrices", False):
                out["rotation"] = full["rotation"]
                out["source_mean"] = full["source_mean"]
                out["target_mean"] = full["target_mean"]
                if "source_basis" in full:
                    out["source_basis"] = full["source_basis"]
                    out["target_basis"] = full["target_basis"]
            return out

        self.register_tool(
            "arah_fit_platos_key",
            "Fit a minimal cross-model Plato's Key orthogonal rotation + global scale alignment "
            "alongside the exact Anchor Alignment Ceiling canonical-correlation audit.",
            {
                "type": "object",
                "properties": {
                    "donor_keys": {"type": "array"},
                    "target_keys": {"type": "array"},
                    "bottleneck_dim": {"type": ["integer", "null"]},
                    "proper_rotation": {"type": "boolean"},
                    "scale_mode": {"type": "string", "enum": ["rms_ratio", "optimal"]},
                    "ceiling_ridge_lam": {"type": "number"},
                    "include_matrices": {"type": "boolean"},
                },
                "required": ["donor_keys", "target_keys"],
                "additionalProperties": False,
            },
            _tool_fit_platos_key,
        )

        # 27. arah_fit_platonic_bridge
        def _tool_fit_platonic_bridge(args: Mapping[str, Any]) -> Mapping[str, Any]:
            _check_mcp_2d_dims(
                args["donor_anchors"],
                "donor_anchors",
                max_rows=_MCP_MAX_PLATONIC_ROWS,
                max_cols=_MCP_MAX_PLATONIC_DIM,
            )
            _check_mcp_2d_dims(
                args["target_anchors"],
                "target_anchors",
                max_rows=_MCP_MAX_PLATONIC_ROWS,
                max_cols=_MCP_MAX_PLATONIC_DIM,
            )
            n_folds = _check_mcp_int_bound(
                args.get("n_folds", 5),
                "n_folds",
                min_value=2,
                max_value=_MCP_MAX_PLATONIC_FOLDS,
            )
            raw_lam = args.get("ridge_lam")
            lam_val = None if raw_lam is None else _to_finite_mcp_float(raw_lam, "ridge_lam")
            raw_unlabeled = args.get("unlabeled_anchors")
            if raw_unlabeled is not None:
                _check_mcp_2d_dims(
                    raw_unlabeled,
                    "unlabeled_anchors",
                    max_rows=_MCP_MAX_PLATONIC_ROWS,
                    max_cols=_MCP_MAX_PLATONIC_DIM,
                )
            active_k = args.get("active_budget_k")
            if active_k is not None:
                active_k = _check_mcp_int_bound(
                    active_k,
                    "active_budget_k",
                    min_value=1,
                    max_value=_MCP_MAX_PLATONIC_ROWS,
                )
            elif raw_unlabeled is not None:
                raise SourceError(
                    "unlabeled_anchors requires active_budget_k to be provided",
                    code="src.mcp_invalid_params",
                )
            seed_val = _check_mcp_int_bound(
                args.get("seed", 0),
                "seed",
                min_value=0,
                max_value=(1 << 31) - 1,
            )

            from arah.xfer.platonic import fit_platonic_bridge, select_anchor_labeling_samples

            bridge = fit_platonic_bridge(
                args["donor_anchors"],
                args["target_anchors"],
                mode=args.get("mode", "auto"),
                ridge_lam=lam_val,
                n_folds=n_folds,
            )
            active_sel_json: dict[str, Any] | None = None
            if active_k is not None:
                pool = raw_unlabeled if raw_unlabeled is not None else args["donor_anchors"]
                sel = select_anchor_labeling_samples(
                    pool,
                    active_k,
                    strategy=args.get("active_strategy", "farthest_first"),
                    seed=seed_val,
                )
                active_sel_json = sel.to_json()

            full = bridge.to_json()
            out: dict[str, Any] = {
                "active_anchor_selection": active_sel_json,
                "anchor_dim": full["anchor_dim"],
                "anchor_nuisance_floor": full["anchor_nuisance_floor"],
                "bridge_digest": full["bridge_digest"],
                "cv_linear_mrr": full["cv_linear_mrr"],
                "cv_linear_rel_mse": full["cv_linear_rel_mse"],
                "cv_orthogonal_mrr": full["cv_orthogonal_mrr"],
                "cv_orthogonal_rel_mse": full["cv_orthogonal_rel_mse"],
                "fit_r2": full["fit_r2"],
                "n_pairs": full["n_pairs"],
                "requested_mode": full["requested_mode"],
                "ridge_lam": full["ridge_lam"],
                "selected_mode": full["selected_mode"],
                "text_dim": full["text_dim"],
            }
            if args.get("include_matrices", False):
                out["linear_map"] = full["linear_map"]
                out["source_mean"] = full["source_mean"]
                out["target_mean"] = full["target_mean"]
            return out

        self.register_tool(
            "arah_fit_platonic_bridge",
            "Fit a few-pair closed-form cross-modal Platonic bridge with leak-free K-fold mode "
            "selection and optional active anchor labeling recommendations.",
            {
                "type": "object",
                "properties": {
                    "donor_anchors": {"type": "array"},
                    "target_anchors": {"type": "array"},
                    "mode": {
                        "type": "string",
                        "enum": ["auto", "orthogonal", "polar_linear", "ridge"],
                    },
                    "ridge_lam": {"type": ["number", "null"]},
                    "n_folds": {"type": "integer"},
                    "unlabeled_anchors": {"type": ["array", "null"]},
                    "active_budget_k": {"type": ["integer", "null"]},
                    "active_strategy": {
                        "type": "string",
                        "enum": ["farthest_first", "leverage_d_opt", "k_medoids"],
                    },
                    "seed": {"type": "integer"},
                    "include_matrices": {"type": "boolean"},
                },
                "required": ["donor_anchors", "target_anchors"],
                "additionalProperties": False,
            },
            _tool_fit_platonic_bridge,
        )

        # 28. arah_realtime_anytime_schedule
        def _tool_realtime_anytime_schedule(args: Mapping[str, Any]) -> Mapping[str, Any]:
            dt = _to_finite_mcp_float(args["tick_period_ms"], "tick_period_ms")
            t_sens = _to_finite_mcp_float(args.get("sensor_latency_ms", 0.0), "sensor_latency_ms")
            t_act = _to_finite_mcp_float(
                args.get("actuator_latency_ms", 0.0), "actuator_latency_ms"
            )
            raw_stages = args.get("stage_compute_ms")
            stages_clean: dict[str, float] | None = None
            if raw_stages is not None:
                if not isinstance(raw_stages, Mapping):
                    raise SourceError(
                        "stage_compute_ms must be an object or null", code="src.mcp_invalid_params"
                    )
                if len(raw_stages) > _MCP_MAX_ANYTIME_STAGES:
                    raise SourceError(
                        f"stage_compute_ms count ({len(raw_stages)}) exceeds server cap of "
                        f"{_MCP_MAX_ANYTIME_STAGES}",
                        code="src.mcp_invalid_params",
                    )
                stages_clean = {
                    _check_utf8_str(k, "stage_compute_ms key"): _to_finite_mcp_float(
                        v, f"stage_compute_ms[{k!r}]"
                    )
                    for k, v in raw_stages.items()
                }

            raw_curve = args.get("anytime_quality_curve")
            curve_clean: list[tuple[float, float]] | None = None
            if raw_curve is not None:
                if not isinstance(raw_curve, list):
                    raise SourceError(
                        "anytime_quality_curve must be an array of [time_ms, quality] pairs",
                        code="src.mcp_invalid_params",
                    )
                if len(raw_curve) > _MCP_MAX_ANYTIME_CURVE_POINTS:
                    raise SourceError(
                        f"anytime_quality_curve length ({len(raw_curve)}) exceeds server cap of "
                        f"{_MCP_MAX_ANYTIME_CURVE_POINTS}",
                        code="src.mcp_invalid_params",
                    )
                curve_clean = []
                for idx, pt in enumerate(raw_curve):
                    if not isinstance(pt, list) or len(pt) != 2:
                        raise SourceError(
                            f"anytime_quality_curve[{idx}] must be a 2-element "
                            "[time, quality] list",
                            code="src.mcp_invalid_params",
                        )
                    curve_clean.append(
                        (
                            _to_finite_mcp_float(pt[0], f"anytime_quality_curve[{idx}][0]"),
                            _to_finite_mcp_float(pt[1], f"anytime_quality_curve[{idx}][1]"),
                        )
                    )

            raw_weights = args.get("stage_weights")
            weights_clean: dict[str, float] | None = None
            if raw_weights is not None:
                if not isinstance(raw_weights, Mapping):
                    raise SourceError(
                        "stage_weights must be an object or null", code="src.mcp_invalid_params"
                    )
                if len(raw_weights) > _MCP_MAX_ANYTIME_STAGES:
                    raise SourceError(
                        f"stage_weights count ({len(raw_weights)}) exceeds server cap of "
                        f"{_MCP_MAX_ANYTIME_STAGES}",
                        code="src.mcp_invalid_params",
                    )
                weights_clean = {
                    _check_utf8_str(k, "stage_weights key"): _to_finite_mcp_float(
                        v, f"stage_weights[{k!r}]"
                    )
                    for k, v in raw_weights.items()
                }

            def _opt_float(key: str) -> float | None:
                val = args.get(key)
                return None if val is None else _to_finite_mcp_float(val, key)

            from arah.tgt.schedule import realtime_anytime_schedule

            rep = realtime_anytime_schedule(
                dt,
                sensor_latency_ms=t_sens,
                actuator_latency_ms=t_act,
                stage_compute_ms=stages_clean,
                anytime_quality_curve=curve_clean,
                quality_asymptote=_to_finite_mcp_float(
                    args.get("quality_asymptote", 1.0), "quality_asymptote"
                ),
                quality_rate_per_ms=_to_finite_mcp_float(
                    args.get("quality_rate_per_ms", 0.1), "quality_rate_per_ms"
                ),
                quality_floor=_to_finite_mcp_float(args.get("quality_floor", 0.0), "quality_floor"),
                time_cost_per_ms=_to_finite_mcp_float(
                    args.get("time_cost_per_ms", 0.01), "time_cost_per_ms"
                ),
                deadline_ms=_opt_float("deadline_ms"),
                episode_budget_ms=_opt_float("episode_budget_ms"),
                stage_weights=weights_clean,
                score_lipschitz_L=_opt_float("score_lipschitz_L"),
                score_clamp_min=_opt_float("score_clamp_min"),
                score_clamp_max=_opt_float("score_clamp_max"),
            )
            return rep.to_json()

        self.register_tool(
            "arah_realtime_anytime_schedule",
            "Certify real-time lockstep quantization lag sandwich, Zilberstein optimal anytime "
            "stopping time, proportional stage budget allocation, and clamped Lipschitz stability.",
            {
                "type": "object",
                "properties": {
                    "tick_period_ms": {"type": "number"},
                    "sensor_latency_ms": {"type": "number"},
                    "actuator_latency_ms": {"type": "number"},
                    "stage_compute_ms": {"type": ["object", "null"]},
                    "anytime_quality_curve": {"type": ["array", "null"]},
                    "quality_asymptote": {"type": "number"},
                    "quality_rate_per_ms": {"type": "number"},
                    "quality_floor": {"type": "number"},
                    "time_cost_per_ms": {"type": "number"},
                    "deadline_ms": {"type": ["number", "null"]},
                    "episode_budget_ms": {"type": ["number", "null"]},
                    "stage_weights": {"type": ["object", "null"]},
                    "score_lipschitz_L": {"type": ["number", "null"]},
                    "score_clamp_min": {"type": ["number", "null"]},
                    "score_clamp_max": {"type": ["number", "null"]},
                },
                "required": ["tick_period_ms"],
                "additionalProperties": False,
            },
            _tool_realtime_anytime_schedule,
        )

        # 29. arah_quantization_argmax_margin
        def _tool_quantization_argmax_margin(args: Mapping[str, Any]) -> Mapping[str, Any]:
            _check_mcp_1d_or_2d_dims(
                args["logits"],
                "logits",
                max_rows=_MCP_MAX_ARGMAX_SAMPLES,
                max_cols=_MCP_MAX_ARGMAX_CLASSES,
            )
            raw_ref = args.get("reference_logits")
            if raw_ref is not None:
                _check_mcp_1d_or_2d_dims(
                    raw_ref,
                    "reference_logits",
                    max_rows=_MCP_MAX_ARGMAX_SAMPLES,
                    max_cols=_MCP_MAX_ARGMAX_CLASSES,
                )
            raw_err = args.get("max_logit_error_inf")
            clean_err: float | list[float] | None
            if raw_err is None:
                clean_err = None
            elif isinstance(raw_err, list):
                if len(raw_err) > _MCP_MAX_ARGMAX_SAMPLES:
                    raise SourceError(
                        f"max_logit_error_inf length ({len(raw_err)}) exceeds server cap of "
                        f"{_MCP_MAX_ARGMAX_SAMPLES}",
                        code="src.mcp_invalid_params",
                    )
                clean_err = [
                    _to_finite_mcp_float(v, f"max_logit_error_inf[{i}]")
                    for i, v in enumerate(raw_err)
                ]
            else:
                clean_err = _to_finite_mcp_float(raw_err, "max_logit_error_inf")

            raw_qs = args.get("quant_step")
            qs_val = None if raw_qs is None else _to_finite_mcp_float(raw_qs, "quant_step")

            from arah.compress.error import quantization_argmax_margin_certificate

            rep = quantization_argmax_margin_certificate(
                args["logits"],
                clean_err,
                quant_step=qs_val,
                reference_logits=raw_ref,
            )
            return rep.to_json()

        self.register_tool(
            "arah_quantization_argmax_margin",
            "Certify exact 2*delta top-1 argmax preservation, Sterbenz exact-difference "
            "coverage, half-ULP rounding ceilings, and cancellation conditioning.",
            {
                "type": "object",
                "properties": {
                    "logits": {"type": "array"},
                    "max_logit_error_inf": {"type": ["number", "array", "null"]},
                    "quant_step": {"type": ["number", "null"]},
                    "reference_logits": {"type": ["array", "null"]},
                },
                "required": ["logits"],
                "additionalProperties": False,
            },
            _tool_quantization_argmax_margin,
        )

        # 30. arah_audit_compressed_sensing_nsp
        def _tool_audit_compressed_sensing_nsp(args: Mapping[str, Any]) -> Mapping[str, Any]:
            _check_mcp_1d_or_2d_dims(
                args["dictionary"],
                "dictionary",
                max_rows=_MCP_MAX_NSP_ROWS,
                max_cols=_MCP_MAX_NSP_COLS,
                allow_1d=False,
            )
            k_val = _check_mcp_int_bound(
                args["sparsity_k"],
                "sparsity_k",
                min_value=1,
                max_value=_MCP_MAX_NSP_COLS,
            )
            raw_sig = args.get("signal")
            if raw_sig is not None:
                _check_mcp_1d_or_2d_dims(
                    raw_sig,
                    "signal",
                    max_rows=_MCP_MAX_NSP_SIGNAL_ROWS,
                    max_cols=_MCP_MAX_NSP_COLS,
                )

            from arah.xfer.geometry import audit_compressed_sensing_nsp

            cert = audit_compressed_sensing_nsp(
                args["dictionary"],
                sparsity_k=k_val,
                signal=raw_sig,
            )
            return cert.to_json()

        self.register_tool(
            "arah_audit_compressed_sensing_nsp",
            "Certify sparse-dictionary mutual coherence, Welch lower bound, Null Space Property "
            "(NSP) exact k-sparse recovery sufficiency, and top-k tail energy contraction.",
            {
                "type": "object",
                "properties": {
                    "dictionary": {"type": "array"},
                    "sparsity_k": {"type": "integer"},
                    "signal": {"type": ["array", "null"]},
                },
                "required": ["dictionary", "sparsity_k"],
                "additionalProperties": False,
            },
            _tool_audit_compressed_sensing_nsp,
        )

        # 31. arah_pebble_memory_schedule
        def _tool_pebble_memory_schedule(args: Mapping[str, Any]) -> Mapping[str, Any]:
            spec_obj = _parse_arch_spec_mcp(args["spec"], max_nodes=_MCP_MAX_TAPED_ARCH_NODES)
            bpe = _check_mcp_int_bound(
                args.get("bytes_per_element", 4),
                "bytes_per_element",
                min_value=1,
                max_value=_MCP_MAX_ARCH_BYTES_PER_PARAM,
            )
            raw_budget = args.get("memory_budget_bytes")
            budget_val: int | None = None
            if raw_budget is not None:
                budget_val = _check_mcp_int_bound(
                    raw_budget,
                    "memory_budget_bytes",
                    min_value=1,
                    max_value=1 << 60,
                )
            seq_len = _check_mcp_int_bound(
                args.get("seq_len", 1),
                "seq_len",
                min_value=1,
                max_value=1_000_000,
            )
            batch_size = _check_mcp_int_bound(
                args.get("batch_size", 1),
                "batch_size",
                min_value=1,
                max_value=65_536,
            )

            raw_cut = args.get("cut_nodes")
            cut_clean: list[str] | None = None
            if raw_cut is not None:
                if not isinstance(raw_cut, list) or len(raw_cut) == 0:
                    raise SourceError(
                        "cut_nodes must be a non-empty array of node IDs or null",
                        code="src.mcp_invalid_params",
                    )
                if len(raw_cut) > _MCP_MAX_TAPED_ARCH_NODES:
                    raise SourceError(
                        f"cut_nodes length ({len(raw_cut)}) exceeds server cap of "
                        f"{_MCP_MAX_TAPED_ARCH_NODES}",
                        code="src.mcp_invalid_params",
                    )
                cut_clean = [
                    _check_utf8_str(node_id, f"cut_nodes[{i}]") for i, node_id in enumerate(raw_cut)
                ]

            raw_glue = args.get("glue_rewire")
            glue_clean: dict[str, str] | None = None
            if raw_glue is not None:
                if cut_clean is None:
                    raise SourceError(
                        "glue_rewire requires cut_nodes to be provided",
                        code="src.mcp_invalid_params",
                    )
                if not isinstance(raw_glue, Mapping):
                    raise SourceError(
                        "glue_rewire must be a JSON object mapping node IDs to slot IDs",
                        code="src.mcp_invalid_params",
                    )
                if len(raw_glue) > _MCP_MAX_TAPED_ARCH_NODES:
                    raise SourceError(
                        f"glue_rewire length ({len(raw_glue)}) exceeds server cap of "
                        f"{_MCP_MAX_TAPED_ARCH_NODES}",
                        code="src.mcp_invalid_params",
                    )
                glue_clean = {
                    _check_utf8_str(k, "glue_rewire key"): _check_utf8_str(v, f"glue_rewire[{k!r}]")
                    for k, v in raw_glue.items()
                }

            from arah.arch.taped import (
                arch_spec_to_taped_graph,
                cut_and_glue_taped_graph,
                pebble_memory_schedule,
            )

            graph = arch_spec_to_taped_graph(spec_obj, bytes_per_element=bpe)
            sched = pebble_memory_schedule(
                graph,
                memory_budget_bytes=budget_val,
                bytes_per_element=bpe,
                seq_len=seq_len,
                batch_size=batch_size,
            )
            cut_glue_json: dict[str, Any] | None = None
            if cut_clean is not None:
                cg = cut_and_glue_taped_graph(
                    graph,
                    cut_clean,
                    glue_rewire=glue_clean,
                    allow_output_cut=args.get("allow_output_cut", False),
                )
                cut_glue_json = cg.to_json()

            out: dict[str, Any] = dict(sched.to_json())
            out["n_slots"] = len(graph.slots)
            out["n_morphisms"] = len(graph.morphisms)
            out["cut_glue"] = cut_glue_json
            if args.get("include_graph", False):
                out["taped_graph"] = graph.to_json()
            return out

        self.register_tool(
            "arah_pebble_memory_schedule",
            "Compile an ArchSpec to a taped category graph, compute formal Sethi-Ullman / "
            "Griewank pebbling memory bounds and optimal schedule, and optionally run "
            "categorical cut-and-glue surgery.",
            {
                "type": "object",
                "properties": {
                    "spec": {"type": "object"},
                    "bytes_per_element": {"type": "integer"},
                    "memory_budget_bytes": {"type": ["integer", "null"]},
                    "seq_len": {"type": "integer"},
                    "batch_size": {"type": "integer"},
                    "cut_nodes": {"type": ["array", "null"]},
                    "glue_rewire": {"type": ["object", "null"]},
                    "allow_output_cut": {"type": "boolean"},
                    "include_graph": {"type": "boolean"},
                },
                "required": ["spec"],
                "additionalProperties": False,
            },
            _tool_pebble_memory_schedule,
        )

        # 32. arah_markov_mixing_diagnostic
        def _tool_markov_mixing_diagnostic(args: Mapping[str, Any]) -> Mapping[str, Any]:
            raw_tm = args["transition_matrix"]
            _check_mcp_1d_or_2d_dims(
                raw_tm,
                "transition_matrix",
                max_rows=_MCP_MAX_MARKOV_STATES,
                max_cols=_MCP_MAX_MARKOV_STATES,
                allow_1d=False,
            )
            n_states = len(raw_tm)
            if n_states < 2 or len(raw_tm[0]) != n_states:
                raise SourceError(
                    f"transition_matrix must be a square n x n matrix with 2 <= n <= "
                    f"{_MCP_MAX_MARKOV_STATES}, got {n_states} x {len(raw_tm[0])}",
                    code="src.mcp_invalid_params",
                )
            mat_clean: list[list[float]] = []
            for i, row in enumerate(raw_tm):
                row_clean: list[float] = []
                for j, cell in enumerate(row):
                    val = _to_finite_mcp_float(cell, f"transition_matrix[{i}][{j}]")
                    if val < 0.0 or val > 1.0 + 1e-6:
                        raise SourceError(
                            f"transition_matrix[{i}][{j}] must be in [0, 1], got {val}",
                            code="src.mcp_invalid_params",
                        )
                    row_clean.append(val)
                mat_clean.append(row_clean)

            raw_stat = args.get("stationary")
            stat_clean: list[float] | None = None
            if raw_stat is not None:
                _check_mcp_1d_or_2d_dims(
                    raw_stat,
                    "stationary",
                    max_rows=1,
                    max_cols=_MCP_MAX_MARKOV_STATES,
                    allow_1d=True,
                )
                if isinstance(raw_stat[0], list) or len(raw_stat) != n_states:
                    raise SourceError(
                        f"stationary must be a 1-D probability vector of length {n_states}",
                        code="src.mcp_invalid_params",
                    )
                stat_clean = []
                for i, v in enumerate(raw_stat):
                    sval = _to_finite_mcp_float(v, f"stationary[{i}]")
                    if sval < 0.0 or sval > 1.0 + 1e-6:
                        raise SourceError(
                            f"stationary[{i}] must be in [0, 1], got {sval}",
                            code="src.mcp_invalid_params",
                        )
                    stat_clean.append(sval)

            eps_val = _to_finite_mcp_float(args.get("eps", 0.01), "eps")
            if not (0.0 < eps_val < 1.0):
                raise SourceError(
                    f"eps must be strictly inside (0, 1), got {eps_val}",
                    code="src.mcp_invalid_params",
                )

            from arah.arch.diagnostics import markov_mixing_diagnostic

            rep = markov_mixing_diagnostic(
                mat_clean,
                stationary=stat_clean,
                eps=eps_val,
                lazy=args.get("lazy", False),
            )
            return rep.to_json()

        self.register_tool(
            "arah_markov_mixing_diagnostic",
            "Analyze Markov chain spectral gap, reversibility, relaxation and mixing time "
            "bounds, and two-sided Cheeger conductance.",
            {
                "type": "object",
                "properties": {
                    "transition_matrix": {"type": "array"},
                    "stationary": {"type": ["array", "null"]},
                    "eps": {"type": "number"},
                    "lazy": {"type": "boolean"},
                },
                "required": ["transition_matrix"],
                "additionalProperties": False,
            },
            _tool_markov_mixing_diagnostic,
        )

        # 33. arah_plan_next_experiment
        def _tool_plan_next_experiment(args: Mapping[str, Any]) -> Mapping[str, Any]:
            raw_base = args["baseline_errors"]
            if not isinstance(raw_base, Mapping) or len(raw_base) == 0:
                raise SourceError(
                    "baseline_errors must be a non-empty object mapping stream name to 1-D errors",
                    code="src.mcp_invalid_params",
                )
            if len(raw_base) > _MCP_MAX_PLAN_STREAMS:
                raise SourceError(
                    f"baseline_errors stream count ({len(raw_base)}) exceeds server cap of "
                    f"{_MCP_MAX_PLAN_STREAMS}",
                    code="src.mcp_invalid_params",
                )
            base_clean: dict[str, list[float]] = {}
            panel_len: int | None = None
            for sname, raw_vec in raw_base.items():
                sk = _check_utf8_str(sname, "baseline_errors key")
                if not isinstance(raw_vec, list) or len(raw_vec) < 2:
                    raise SourceError(
                        f"baseline_errors[{sk!r}] must be a 1-D list of at least 2 finite numbers",
                        code="src.mcp_invalid_params",
                    )
                if len(raw_vec) > _MCP_MAX_PLAN_SAMPLES:
                    raise SourceError(
                        f"baseline_errors[{sk!r}] length ({len(raw_vec)}) exceeds server cap of "
                        f"{_MCP_MAX_PLAN_SAMPLES}",
                        code="src.mcp_invalid_params",
                    )
                if panel_len is None:
                    panel_len = len(raw_vec)
                elif len(raw_vec) != panel_len:
                    raise SourceError(
                        f"baseline_errors[{sk!r}] length ({len(raw_vec)}) must match panel "
                        f"length ({panel_len})",
                        code="src.mcp_invalid_params",
                    )
                base_clean[sk] = [
                    _to_finite_mcp_float(v, f"baseline_errors[{sk!r}][{i}]")
                    for i, v in enumerate(raw_vec)
                ]

            raw_cands = args["candidates"]
            if not isinstance(raw_cands, list) or len(raw_cands) == 0:
                raise SourceError(
                    "candidates must be a non-empty array of candidate stream specifications",
                    code="src.mcp_invalid_params",
                )
            if len(raw_cands) > _MCP_MAX_PLAN_CANDIDATES:
                raise SourceError(
                    f"candidates length ({len(raw_cands)}) exceeds server cap of "
                    f"{_MCP_MAX_PLAN_CANDIDATES}",
                    code="src.mcp_invalid_params",
                )

            from arah.eval.cache import HARDWARE_TIERS
            from arah.eval.sequential import CandidateStreamSpec, plan_next_experiment

            allowed_cand_keys = frozenset(
                {
                    "name",
                    "hardware_tier",
                    "estimated_cost_usd",
                    "estimated_wall_seconds",
                    "pilot_errors",
                    "prior_correlation_with_baseline",
                    "expected_error_std",
                    "stream_family",
                    "recommended_lever",
                }
            )
            cand_specs: list[CandidateStreamSpec] = []
            for idx, item in enumerate(raw_cands):
                if not isinstance(item, Mapping):
                    raise SourceError(
                        f"candidates[{idx}] must be a JSON object",
                        code="src.mcp_invalid_params",
                    )
                unk = sorted(set(item) - allowed_cand_keys)
                if unk:
                    raise SourceError(
                        f"candidates[{idx}] has unknown field(s): {unk}",
                        code="src.mcp_invalid_params",
                    )
                for req_k in (
                    "name",
                    "hardware_tier",
                    "estimated_cost_usd",
                    "estimated_wall_seconds",
                ):
                    if req_k not in item:
                        raise SourceError(
                            f"candidates[{idx}] missing required field {req_k!r}",
                            code="src.mcp_invalid_params",
                        )
                c_name = _check_utf8_str(item["name"], f"candidates[{idx}].name")
                c_tier = item["hardware_tier"]
                if type(c_tier) is not str or c_tier not in HARDWARE_TIERS:
                    raise SourceError(
                        f"candidates[{idx}].hardware_tier must be one of "
                        f"{list(HARDWARE_TIERS)!r}, got {c_tier!r}",
                        code="src.mcp_invalid_params",
                    )
                c_cost = _to_finite_mcp_float(
                    item["estimated_cost_usd"], f"candidates[{idx}].estimated_cost_usd"
                )
                c_wall = _to_finite_mcp_float(
                    item["estimated_wall_seconds"], f"candidates[{idx}].estimated_wall_seconds"
                )
                raw_pilot = item.get("pilot_errors")
                pilot_clean: Any = None
                if raw_pilot is not None:
                    if not isinstance(raw_pilot, list) or len(raw_pilot) == 0:
                        raise SourceError(
                            f"candidates[{idx}].pilot_errors must be a non-empty 1-D array or null",
                            code="src.mcp_invalid_params",
                        )
                    if len(raw_pilot) > _MCP_MAX_PLAN_SAMPLES:
                        raise SourceError(
                            f"candidates[{idx}].pilot_errors length ({len(raw_pilot)}) exceeds "
                            f"server cap of {_MCP_MAX_PLAN_SAMPLES}",
                            code="src.mcp_invalid_params",
                        )
                    pilot_clean = [
                        _to_finite_mcp_float(v, f"candidates[{idx}].pilot_errors[{j}]")
                        for j, v in enumerate(raw_pilot)
                    ]
                raw_corr = item.get("prior_correlation_with_baseline")
                corr_val = (
                    None
                    if raw_corr is None
                    else _to_finite_mcp_float(
                        raw_corr, f"candidates[{idx}].prior_correlation_with_baseline"
                    )
                )
                raw_std = item.get("expected_error_std")
                std_val = (
                    None
                    if raw_std is None
                    else _to_finite_mcp_float(raw_std, f"candidates[{idx}].expected_error_std")
                )
                c_family = _check_utf8_str(
                    item.get("stream_family", "general"), f"candidates[{idx}].stream_family"
                )
                raw_lever = item.get("recommended_lever")
                c_lever = (
                    None
                    if raw_lever is None
                    else _check_utf8_str(raw_lever, f"candidates[{idx}].recommended_lever")
                )
                cand_specs.append(
                    CandidateStreamSpec(
                        name=c_name,
                        hardware_tier=c_tier,
                        estimated_cost_usd=c_cost,
                        estimated_wall_seconds=c_wall,
                        pilot_errors=pilot_clean,
                        prior_correlation_with_baseline=corr_val,
                        expected_error_std=std_val,
                        stream_family=c_family,
                        recommended_lever=c_lever,
                    )
                )

            ds_digest = _check_utf8_str(args["dataset_digest"], "dataset_digest")
            val_gain = _to_finite_mcp_float(
                args.get("value_per_unit_gain", 1.0), "value_per_unit_gain"
            )
            min_indep = _to_finite_mcp_float(
                args.get("min_independence_ratio", 0.15), "min_independence_ratio"
            )
            min_roi = _to_finite_mcp_float(args.get("min_voi_roi", 1.0), "min_voi_roi")
            raw_max_b = args.get("max_budget_usd")
            max_b = None if raw_max_b is None else _to_finite_mcp_float(raw_max_b, "max_budget_usd")
            alpha_val = _to_finite_mcp_float(args.get("alpha", 0.05), "alpha")
            raw_mde = args.get("min_detectable_effect")
            mde_val = (
                None if raw_mde is None else _to_finite_mcp_float(raw_mde, "min_detectable_effect")
            )
            notes = _check_utf8_str(
                args.get("preregistration_notes", ""), "preregistration_notes", allow_empty=True
            )
            if len(notes) > _MCP_MAX_PLAN_NOTES_LEN:
                raise SourceError(
                    f"preregistration_notes length ({len(notes)}) exceeds server cap of "
                    f"{_MCP_MAX_PLAN_NOTES_LEN}",
                    code="src.mcp_invalid_params",
                )

            rep = plan_next_experiment(
                base_clean,
                cand_specs,
                dataset_digest=ds_digest,
                value_per_unit_gain=val_gain,
                min_independence_ratio=min_indep,
                min_voi_roi=min_roi,
                max_budget_usd=max_b,
                alpha=alpha_val,
                min_detectable_effect=mde_val,
                preregistration_notes=notes,
            )
            return rep.to_json()

        self.register_tool(
            "arah_plan_next_experiment",
            "Plan the highest-ROI cross-tier experiment against cached baseline streams using "
            "multi-stream orthogonal projection, GLS variance reduction, VoI gating, and "
            "fingerprinted pre-registration.",
            {
                "type": "object",
                "properties": {
                    "baseline_errors": {"type": "object"},
                    "candidates": {"type": "array"},
                    "dataset_digest": {"type": "string"},
                    "value_per_unit_gain": {"type": "number"},
                    "min_independence_ratio": {"type": "number"},
                    "min_voi_roi": {"type": "number"},
                    "max_budget_usd": {"type": ["number", "null"]},
                    "alpha": {"type": "number"},
                    "min_detectable_effect": {"type": ["number", "null"]},
                    "preregistration_notes": {"type": "string"},
                },
                "required": ["baseline_errors", "candidates", "dataset_digest"],
                "additionalProperties": False,
            },
            _tool_plan_next_experiment,
        )

        # 34. arah_ledoit_wolf_covariance
        def _tool_ledoit_wolf_covariance(args: Mapping[str, Any]) -> Mapping[str, Any]:
            raw_x = args["x"]
            _check_mcp_1d_or_2d_dims(
                raw_x,
                "x",
                max_rows=_MCP_MAX_LW_SAMPLES,
                max_cols=_MCP_MAX_LW_FEATURES,
                allow_1d=False,
            )
            if len(raw_x) < 2:
                raise SourceError(
                    f"x must have at least 2 rows, got {len(raw_x)}",
                    code="src.mcp_invalid_params",
                )
            x_clean = [
                [_to_finite_mcp_float(cell, f"x[{i}][{j}]") for j, cell in enumerate(row)]
                for i, row in enumerate(raw_x)
            ]
            from arah.fb.solvers import ledoit_wolf_covariance

            res = ledoit_wolf_covariance(x_clean, centered=args.get("centered", False))
            return res.to_json()

        self.register_tool(
            "arah_ledoit_wolf_covariance",
            "Compute the exact Ledoit-Wolf (2004) optimal linear shrinkage covariance estimator "
            "with Marchenko-Pastur rank-wall and condition-number diagnostics.",
            {
                "type": "object",
                "properties": {
                    "x": {"type": "array"},
                    "centered": {"type": "boolean"},
                },
                "required": ["x"],
                "additionalProperties": False,
            },
            _tool_ledoit_wolf_covariance,
        )

        # 35. arah_prior_anchored_map_fit
        def _tool_prior_anchored_map_fit(args: Mapping[str, Any]) -> Mapping[str, Any]:
            raw_x = args["x"]
            _check_mcp_1d_or_2d_dims(
                raw_x,
                "x",
                max_rows=_MCP_MAX_PAM_SAMPLES,
                max_cols=_MCP_MAX_PAM_FEATURES,
                allow_1d=False,
            )
            n_rows = len(raw_x)
            if n_rows < 2:
                raise SourceError(
                    f"x must have at least 2 rows, got {n_rows}",
                    code="src.mcp_invalid_params",
                )
            x_clean = [
                [_to_finite_mcp_float(cell, f"x[{i}][{j}]") for j, cell in enumerate(row)]
                for i, row in enumerate(raw_x)
            ]

            raw_y = args["y"]
            if not isinstance(raw_y, list) or len(raw_y) != n_rows:
                raise SourceError(
                    f"y must be a 1-D integer label list of length {n_rows}",
                    code="src.mcp_invalid_params",
                )
            y_clean = [_check_mcp_int_bound(v, f"y[{i}]") for i, v in enumerate(raw_y)]
            n_classes = len(set(y_clean))
            if n_classes < 2 or n_classes > _MCP_MAX_PAM_CLASSES:
                raise SourceError(
                    f"y must contain between 2 and {_MCP_MAX_PAM_CLASSES} distinct integer "
                    f"classes, got {n_classes}",
                    code="src.mcp_invalid_params",
                )

            def _clean_opt_1d_or_2d(
                raw: Any,
                name: str,
                *,
                max_rows: int,
                max_cols: int,
                allow_1d: bool,
                max_1d_len: int | None = None,
            ) -> Any:
                if raw is None:
                    return None
                _check_mcp_1d_or_2d_dims(
                    raw,
                    name,
                    max_rows=max_rows,
                    max_cols=max_cols,
                    allow_1d=allow_1d,
                    max_1d_len=max_1d_len,
                )
                if isinstance(raw[0], list):
                    return [
                        [
                            _to_finite_mcp_float(cell, f"{name}[{i}][{j}]")
                            for j, cell in enumerate(row)
                        ]
                        for i, row in enumerate(raw)
                    ]
                return [_to_finite_mcp_float(v, f"{name}[{i}]") for i, v in enumerate(raw)]

            pl_clean = _clean_opt_1d_or_2d(
                args.get("prior_logits"),
                "prior_logits",
                max_rows=_MCP_MAX_PAM_SAMPLES,
                max_cols=_MCP_MAX_PAM_CLASSES,
                allow_1d=True,
                max_1d_len=_MCP_MAX_PAM_SAMPLES,
            )
            pw_clean = _clean_opt_1d_or_2d(
                args.get("prior_weights"),
                "prior_weights",
                max_rows=_MCP_MAX_PAM_FEATURES,
                max_cols=_MCP_MAX_PAM_CLASSES,
                allow_1d=True,
                max_1d_len=_MCP_MAX_PAM_FEATURES,
            )
            nc_clean = _clean_opt_1d_or_2d(
                args.get("nuisance_cov"),
                "nuisance_cov",
                max_rows=_MCP_MAX_PAM_FEATURES,
                max_cols=_MCP_MAX_PAM_FEATURES,
                allow_1d=False,
            )
            lam_val = _to_finite_mcp_float(args.get("lam", 1.0), "lam")
            gamma_val = _to_finite_mcp_float(args.get("gamma_nuisance", 0.0), "gamma_nuisance")
            alpha_val = _to_finite_mcp_float(args.get("alpha_prior", 1.0), "alpha_prior")
            max_iter = _check_mcp_int_bound(
                args.get("max_iter", 200),
                "max_iter",
                min_value=1,
                max_value=_MCP_MAX_PAM_ITER,
            )
            tol_val = _to_finite_mcp_float(args.get("tol", 1e-8), "tol")

            from arah.fb.solvers import prior_anchored_map_fit

            res = prior_anchored_map_fit(
                x_clean,
                y_clean,
                prior_logits=pl_clean,
                prior_weights=pw_clean,
                nuisance_cov=nc_clean,
                lam=lam_val,
                gamma_nuisance=gamma_val,
                alpha_prior=alpha_val,
                fit_intercept=args.get("fit_intercept", True),
                max_iter=max_iter,
                tol=tol_val,
            )
            return res.to_json()

        self.register_tool(
            "arah_prior_anchored_map_fit",
            "Fit an exact single-Cholesky offset-anchored Böhning MM-IRLS MAP classifier with "
            "optional prior logits, prior weights, and nuisance covariance penalty.",
            {
                "type": "object",
                "properties": {
                    "x": {"type": "array"},
                    "y": {"type": "array"},
                    "prior_logits": {"type": ["array", "null"]},
                    "prior_weights": {"type": ["array", "null"]},
                    "nuisance_cov": {"type": ["array", "null"]},
                    "lam": {"type": "number"},
                    "gamma_nuisance": {"type": "number"},
                    "alpha_prior": {"type": "number"},
                    "fit_intercept": {"type": "boolean"},
                    "max_iter": {"type": "integer"},
                    "tol": {"type": "number"},
                },
                "required": ["x", "y"],
                "additionalProperties": False,
            },
            _tool_prior_anchored_map_fit,
        )

        # 36. arah_audit_arch_kernel_readiness
        def _tool_audit_arch_kernel_readiness(args: Mapping[str, Any]) -> Mapping[str, Any]:
            raw_spec = args.get("spec")
            raw_preset = args.get("preset")
            if (raw_spec is None) == (raw_preset is None):
                raise SourceError(
                    "arah_audit_arch_kernel_readiness requires exactly one of 'spec' or 'preset'",
                    code="src.mcp_invalid_params",
                )
            if raw_spec is not None:
                spec_obj = _parse_arch_spec_mcp(raw_spec, max_nodes=_MCP_MAX_TAPED_ARCH_NODES)
            else:
                from arah.arch.shootout import make_bert_encoder_spec, propose_better_bert_spec

                if raw_preset == "bert":
                    spec_obj = make_bert_encoder_spec()
                elif raw_preset == "better_bert":
                    spec_obj = propose_better_bert_spec(make_bert_encoder_spec())
                else:
                    raise SourceError(
                        f"unknown preset {raw_preset!r}; expected 'bert' or 'better_bert'",
                        code="src.mcp_invalid_params",
                    )

            from arah.tgt.kernel_verify import IndexRange, audit_arch_kernel_readiness

            def _parse_int_or_range(val: Any, name: str, *, min_value: int) -> int | IndexRange:
                if isinstance(val, list):
                    if len(val) != 2:
                        raise SourceError(
                            f"{name} range must be a 2-element [lo, hi] integer array",
                            code="src.mcp_invalid_params",
                        )
                    lo = _check_mcp_int_bound(
                        val[0], f"{name}[0]", min_value=min_value, max_value=_MCP_MAX_KERNEL_INDEX
                    )
                    hi = _check_mcp_int_bound(
                        val[1], f"{name}[1]", min_value=min_value, max_value=_MCP_MAX_KERNEL_INDEX
                    )
                    if lo > hi:
                        raise SourceError(
                            f"{name} range requires lo <= hi, got [{lo}, {hi}]",
                            code="src.mcp_invalid_params",
                        )
                    return IndexRange(lo, hi)
                return _check_mcp_int_bound(
                    val, name, min_value=min_value, max_value=_MCP_MAX_KERNEL_INDEX
                )

            batch_val = _parse_int_or_range(args.get("batch", 1), "batch", min_value=1)
            seqlen_q_val = _parse_int_or_range(args.get("seqlen_q", 512), "seqlen_q", min_value=1)
            raw_sk = args.get("seqlen_k")
            seqlen_k_val = (
                None if raw_sk is None else _parse_int_or_range(raw_sk, "seqlen_k", min_value=0)
            )

            raw_tile = args.get("tile_shape", [128, 64, 64])
            if not isinstance(raw_tile, list) or len(raw_tile) != 3:
                raise SourceError(
                    "tile_shape must be a 3-element [M, N, K] positive integer array",
                    code="src.mcp_invalid_params",
                )
            tile_tuple = (
                _check_mcp_int_bound(
                    raw_tile[0], "tile_shape[0]", min_value=1, max_value=_MCP_MAX_KERNEL_TILE_DIM
                ),
                _check_mcp_int_bound(
                    raw_tile[1], "tile_shape[1]", min_value=1, max_value=_MCP_MAX_KERNEL_TILE_DIM
                ),
                _check_mcp_int_bound(
                    raw_tile[2], "tile_shape[2]", min_value=1, max_value=_MCP_MAX_KERNEL_TILE_DIM
                ),
            )
            index_bits_val = _check_mcp_int_bound(args.get("index_bits", 32), "index_bits")
            if index_bits_val not in (32, 64):
                raise SourceError(
                    f"index_bits must be 32 or 64, got {index_bits_val}",
                    code="src.mcp_invalid_params",
                )
            vec_align = _check_mcp_int_bound(
                args.get("vector_align_bytes", 16),
                "vector_align_bytes",
                min_value=1,
                max_value=256,
            )

            raw_target = args.get("target")
            if raw_target is not None:
                _check_utf8_str(raw_target, "target")
            in_fmt = _check_utf8_str(args.get("input_format", "bf16"), "input_format")
            acc_fmt = _check_utf8_str(args.get("accum_format", "fp32"), "accum_format")
            raw_out_fmt = args.get("output_format")
            out_fmt = None if raw_out_fmt is None else _check_utf8_str(raw_out_fmt, "output_format")
            raw_scale_fmt = args.get("scale_format")
            scale_fmt = (
                None if raw_scale_fmt is None else _check_utf8_str(raw_scale_fmt, "scale_format")
            )

            rep = audit_arch_kernel_readiness(
                spec_obj,
                target=raw_target,
                batch=batch_val,
                seqlen_q=seqlen_q_val,
                seqlen_k=seqlen_k_val,
                input_format=in_fmt,
                accum_format=acc_fmt,
                output_format=out_fmt,
                scale_format=scale_fmt,
                tile_shape=tile_tuple,
                index_bits=index_bits_val,  # type: ignore[arg-type]
                signed_index=args.get("signed_index", True),
                vector_align_bytes=vec_align,
                predicated_tail=args.get("predicated_tail", True),
                allow_all_masked_first_tile=args.get("allow_all_masked_first_tile", False),
                uses_varlen_div=args.get("uses_varlen_div", False),
                allows_zero_context=args.get("allows_zero_context", False),
            )
            return rep.to_json()

        self.register_tool(
            "arah_audit_arch_kernel_readiness",
            "Run formal tensor-kernel readiness verification (exact index arithmetic, "
            "IEEE/MXFP numerics, tile memory footprints, and pipeline DRF/DLF) over an "
            "ArchSpec or named preset, emitting exact counterexamples on violations.",
            {
                "type": "object",
                "properties": {
                    "spec": {"type": ["object", "null"]},
                    "preset": {"type": ["string", "null"], "enum": ["bert", "better_bert", None]},
                    "target": {"type": ["string", "null"]},
                    "batch": {"type": ["integer", "array"]},
                    "seqlen_q": {"type": ["integer", "array"]},
                    "seqlen_k": {"type": ["integer", "array", "null"]},
                    "input_format": {"type": "string"},
                    "accum_format": {"type": "string"},
                    "output_format": {"type": ["string", "null"]},
                    "scale_format": {"type": ["string", "null"]},
                    "tile_shape": {"type": "array"},
                    "index_bits": {"type": "integer", "enum": [32, 64]},
                    "signed_index": {"type": "boolean"},
                    "vector_align_bytes": {"type": "integer"},
                    "predicated_tail": {"type": "boolean"},
                    "allow_all_masked_first_tile": {"type": "boolean"},
                    "uses_varlen_div": {"type": "boolean"},
                    "allows_zero_context": {"type": "boolean"},
                },
                "required": [],
                "additionalProperties": False,
            },
            _tool_audit_arch_kernel_readiness,
        )
