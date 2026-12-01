"""Turnkey automated authoring loop driver and sandboxed JSON-RPC 2.0 MCP server
(``arah.src_comp.mcp_server``).

Provides:

* :func:`run_authoring_loop` — clean turnkey outer-epoch driver over
  :class:`~arah.run.loop.AuthoringRun` that builds deterministic bounded
  :class:`~arah.run.brief.EpochBrief`s (optionally enriched with matched
  :class:`~arah.src_comp.procedures.RepairProcedure` recommendations), invokes the caller's
  author callback (e.g. an LLM client), executes inner closed-form math and controls locally,
  and stops cleanly on ``target_metric``, ``voi_stopping_bound``, ``"stop"``, or ``RunLimits``
  exhaustion.
* :class:`ArahMCPServer` — zero-dependency, sandboxed JSON-RPC 2.0 / MCP tool server exposing
  twelve real ``arah`` scientific tools with default-deny unknown-parameter validation, strict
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
from arah.src_comp.procedures import ProcedureLibrary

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
) -> str:
    matched = library.match(sig)
    if not matched:
        return ""
    parts = [
        f"{p.name} (id={p.procedure_id}, pipeline={'->'.join(p.edit_pipeline)}, "
        f"sr={p.success_rate:.2f})"
        for p in matched[:3]
    ]
    return "Matched procedures: " + "; ".join(parts)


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
    author_fn: Callable[[EpochBrief], Mapping[str, Any]],
    execute_action_fn: Callable[[Mapping[str, Any], EpochBrief], Mapping[str, Any]],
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
) -> RunSummary:
    """Turnkey outer-epoch driver over :class:`~arah.run.loop.AuthoringRun`.

    On each iteration:
    1. Queries ``run.recommend_next_action(**voi_kwargs)`` and stops cleanly on
       ``target_metric``, ``voi_stopping_bound``, or ``RunLimits`` exhaustion.
    2. Builds a deterministic bounded :class:`~arah.run.brief.EpochBrief` (enriched with
       matched :class:`~arah.src_comp.procedures.RepairProcedure` recommendations when
       ``procedure_library`` and ``diagnostic_signature`` are supplied).
    3. Invokes ``author_fn(brief)`` to obtain the next structured action dict with ``"action"``
       in ``{"edit", "explore_branch", "promote_branch", "abort_branch", "rollback_branch",
       "acquire", "stop"}``.
    4. Executes inner closed-form math and matched controls locally via
       ``execute_action_fn(action_spec, brief)`` and records the epoch into ``run``.
    5. When ``protocol_spec`` is provided, compiles and verifies the run's execution transcript
       via :func:`verify_run_protocol`, delivering the sealed certificate to
       ``on_protocol_certificate`` and raising :class:`~arah.errors.SourceError`
       (``code="src.protocol_violation"``) on any violation.
    """
    from arah.run.brief import build_epoch_brief
    from arah.run.loop import AuthoringRun as _AuthoringRun

    if not isinstance(run, _AuthoringRun):
        raise SourceError(
            f"run must be an AuthoringRun, got {type(run).__name__}",
            code="src.invalid",
        )
    if not callable(author_fn):
        raise SourceError("author_fn must be callable", code="src.invalid")
    if not callable(execute_action_fn):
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
    if brief_kwargs_fn is not None and not callable(brief_kwargs_fn):
        raise SourceError("brief_kwargs_fn must be callable or None", code="src.invalid")
    voi_opts: dict[str, Any] = {}
    if voi_kwargs is not None:
        if not isinstance(voi_kwargs, Mapping):
            raise SourceError("voi_kwargs must be a mapping or None", code="src.invalid")
        voi_opts = dict(voi_kwargs)

    stop_reason = "completed"
    hard_cap = iter_cap if iter_cap is not None else max(1, run.limits.max_epochs * 4)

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
            notes_parts.append(_check_utf8_str(extra_brief.pop("notes"), "brief notes"))

        if procedure_library is not None and diagnostic_signature is not None:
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
            proc_note = _format_procedure_recommendations(procedure_library, sig)
            if proc_note:
                notes_parts.append(proc_note)

        brief = build_epoch_brief(
            run,
            top_error_regions=extra_brief.get("top_error_regions", ()),
            ulp_fragility_warnings=extra_brief.get("ulp_fragility_warnings", ()),
            capacity_diagnosis=extra_brief.get("capacity_diagnosis"),
            three_axis_verdict=extra_brief.get("three_axis_verdict"),
            readout_verdict=extra_brief.get("readout_verdict"),
            recommendation=rec,
            notes=" | ".join(notes_parts),
        )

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
                res = execute_action_fn(action_spec, brief)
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
                run.record_epoch(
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
                        res = execute_action_fn(action_spec, brief)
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
                    res = execute_action_fn(action_spec, brief)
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
            elif action == "promote_branch":
                res = execute_action_fn(action_spec, brief)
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
                res = execute_action_fn(action_spec, brief)
                notes_val = (
                    str(res.get("notes", action_spec.get("notes", "")))
                    if isinstance(res, Mapping)
                    else str(action_spec.get("notes", ""))
                )
                run.abort_exploratory_branch(notes=notes_val)
            elif action == "acquire":
                res = execute_action_fn(action_spec, brief)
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
            result: dict[str, Any] = {
                "capabilities": {"tools": {}},
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "serverInfo": {"name": "arah-mcp", "version": "0.1.0"},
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
                return _jsonrpc_error(
                    req_id,
                    _JSONRPC_ARAH_ERROR,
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

    # ------------------------------------------------------------------ Built-in 12 arah tools

    def _register_builtin_tools(self) -> None:
        # 1. arah_ridge_fit
        def _tool_ridge_fit(args: Mapping[str, Any]) -> Mapping[str, Any]:
            from arah.fb.solvers import ridge_fit

            res = ridge_fit(
                args["X"],
                args["Y"],
                lambdas=args.get("lambdas"),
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
                max_dim=args.get("max_dim", 256),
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
            from arah.eval.shift import check_shift

            report = check_shift(
                args["source_covariates"],
                args["target_covariates"],
                lipschitz_bounds=args.get("lipschitz_bounds"),
                n_bins=args.get("n_bins", 10),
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
            if self._authoring_run is not None and "epoch" not in args:
                brief = build_epoch_brief(
                    self._authoring_run,
                    top_error_regions=args.get("top_error_regions", ()),
                    ulp_fragility_warnings=args.get("ulp_fragility_warnings", ()),
                    capacity_diagnosis=args.get("capacity_diagnosis"),
                    three_axis_verdict=args.get("three_axis_verdict"),
                    readout_verdict=args.get("readout_verdict"),
                    notes=args.get("notes", ""),
                )
            else:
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
            )
            return {
                "count": len(matched),
                "procedures": [p.to_json() for p in matched],
            }

        self.register_tool(
            "arah_match_procedures",
            "Retrieve ranked model-agnostic repair procedures for a diagnostic signature.",
            {
                "type": "object",
                "properties": {
                    "diagnostic_signature": {"type": "object"},
                    "min_success_rate": {"type": "number"},
                    "max_false_repair_rate": {"type": "number"},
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
