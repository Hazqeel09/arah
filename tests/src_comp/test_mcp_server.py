"""Tests for arah.src_comp.mcp_server (turnkey authoring loop, sandboxed MCP server, off-POSIX)."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import pytest

from arah.claim.report import LedgerRecord, ReportGuard
from arah.claims import Status
from arah.errors import ForwardBudgetError, SourceError
from arah.run.brief import EpochBrief
from arah.run.loop import AuthoringRun, RunLimits
from arah.src_comp.mcp_server import ArahMCPServer, run_authoring_loop
from arah.src_comp.procedures import (
    DiagnosticPrecondition,
    ProcedureLibrary,
    RepairProcedure,
    compute_procedure_digest,
)


def _winning_scores() -> tuple[list[float], list[float], dict[str, list[float]]]:
    n = 40
    return [0.2] * n, [0.95] * n, {"random_edit": [0.22] * n}


# --------------------------------------------------------------------------- Turnkey Authoring Loop


def test_run_authoring_loop_reaches_target_with_procedure_recommendations() -> None:
    pre = DiagnosticPrecondition(
        capacity_verdicts=("underfitting_head",),
        fault_pattern="head_residual_bias",
        min_causal_share=0.5,
    )
    pipe = ("null_space_fit",)
    proc = RepairProcedure(
        procedure_id="proc-headfix001",
        name="head_null_space_repair",
        precondition=pre,
        edit_pipeline=pipe,
        preservation_checks=("matched_controls",),
        source_families=("mlp_v1",),
        verified_families=("mlp_v1", "transformer_v1"),
        successes=4,
        failures=0,
        false_repairs=0,
        mean_eval_cost_ratio=0.7,
        procedure_digest=compute_procedure_digest(pre, pipe, ("matched_controls",)),
    )
    lib = ProcedureLibrary([proc])

    run = AuthoringRun(
        RunLimits(max_epochs=6, max_forward_passes=500, target_metric=0.90, higher_is_better=True)
    )
    base, win, ctrl = _winning_scores()
    seen_briefs: list[EpochBrief] = []
    metrics = [0.75, 0.92]

    def _author(brief: EpochBrief) -> dict[str, Any]:
        seen_briefs.append(brief)
        return {"action": "edit", "edit_family": "null_space_fit"}

    def _executor(action_spec: Any, brief: EpochBrief) -> dict[str, Any]:
        idx = len(seen_briefs) - 1
        return {
            "edit_family": action_spec["edit_family"],
            "practice_metric": metrics[idx],
            "baseline_gate_scores": base,
            "edit_gate_scores": win,
            "matched_control_scores": ctrl,
            "forward_passes": 25,
            "dof_delta": 2.0,
        }

    summary = run_authoring_loop(
        run,
        _author,
        _executor,
        procedure_library=lib,
        diagnostic_signature={
            "capacity_verdict": "underfitting_head",
            "fault_pattern": "head_residual_bias",
            "causal_share": 0.75,
        },
    )
    assert summary.search_closed is True
    assert summary.stop_reason == "target_metric_reached"
    assert summary.n_committed == 2
    assert len(seen_briefs) == 2
    assert "head_null_space_repair" in seen_briefs[0].notes


def test_run_authoring_loop_branch_acquire_voi_and_stop() -> None:
    base, win, ctrl = _winning_scores()

    # 1. Exploratory branch -> step -> promote_branch -> acquire -> author stop
    run = AuthoringRun(RunLimits(max_epochs=10, max_forward_passes=500))
    script = iter(
        [
            {"action": "explore_branch", "branch_name": "try_pair", "edit_family": "ridge_fit"},
            {"action": "explore_branch", "edit_family": "null_space_fit"},
            {"action": "promote_branch"},
            {"action": "acquire"},
            {"action": "stop", "reason": "done_early"},
        ]
    )

    def _exec(spec: Any, brief: EpochBrief) -> dict[str, Any]:
        act = spec["action"]
        if act == "explore_branch":
            return {"practice_metric": 0.80, "forward_passes": 10}
        if act == "promote_branch":
            return {
                "practice_metric": 0.94,
                "baseline_gate_scores": base,
                "edit_gate_scores": win,
                "matched_control_scores": ctrl,
                "forward_passes": 15,
            }
        return {"forward_passes": 5, "notes": "expanded gate panel"}

    summary = run_authoring_loop(run, lambda _b: next(script), _exec)
    assert summary.search_closed is True
    assert summary.stop_reason == "done_early"
    assert summary.n_exploratory_promoted == 1
    assert any(ep.action == "acquire" for ep in summary.epochs)

    # 2. Abort branch cleanly
    run_abort = AuthoringRun(RunLimits(max_epochs=6, max_forward_passes=200))
    abort_script = iter(
        [
            {"action": "explore_branch", "branch_name": "dead_end"},
            {"action": "abort_branch", "notes": "no improvement"},
            {"action": "stop"},
        ]
    )
    sum_abort = run_authoring_loop(
        run_abort,
        lambda _b: next(abort_script),
        lambda _s, _b: {"notes": "rolled back"},
    )
    assert sum_abort.search_closed is True
    assert any(ep.action == "rollback_branch" for ep in sum_abort.epochs)

    # 3. VoI stopping bound stops immediately when step_cost exceeds VoI
    run_voi = AuthoringRun(RunLimits(max_epochs=5, max_forward_passes=100))
    sum_voi = run_authoring_loop(
        run_voi,
        lambda _b: {"action": "edit", "edit_family": "ridge_fit"},
        lambda _s, _b: {},
        voi_kwargs={"prior_sigma": 0.01, "obs_noise_tau": 1.0, "step_cost": 10.0},
    )
    assert sum_voi.stop_reason == "voi_below_step_cost"
    assert len(sum_voi.epochs) == 0


# --------------------------------------------------------------------------- Sandboxed MCP Server


def test_mcp_server_initialize_list_and_all_nine_builtin_tools() -> None:
    pre = DiagnosticPrecondition(
        capacity_verdicts=("underfitting_head",),
        fault_pattern="head_residual_bias",
    )
    pipe = ("null_space_fit",)
    proc = RepairProcedure(
        procedure_id="proc-mcp001",
        name="mcp_head_fix",
        precondition=pre,
        edit_pipeline=pipe,
        preservation_checks=("matched_controls",),
        source_families=("mlp_v1",),
        verified_families=("mlp_v1",),
        successes=3,
        failures=0,
        false_repairs=0,
        mean_eval_cost_ratio=0.9,
        procedure_digest=compute_procedure_digest(pre, pipe, ("matched_controls",)),
    )
    lib = ProcedureLibrary([proc])

    run = AuthoringRun(RunLimits(max_epochs=5, max_forward_passes=100))
    rec = LedgerRecord(
        record_id="eval1",
        artifact_digest="a" * 64,
        values={"acc": 0.95},
        status=Status.heuristic,
        exposure_label="dev",
    )
    guard = ReportGuard([rec])

    server = ArahMCPServer(procedure_library=lib, authoring_run=run, report_guard=guard)

    # initialize
    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert "result" in init_resp
    assert init_resp["result"]["serverInfo"]["name"] == "arah-mcp"

    # tools/list
    list_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    expected_tools = sorted(
        [
            "arah_ridge_fit",
            "arah_null_space_fit",
            "arah_exact_rational_ridge_fit",
            "arah_diagnose_capacity",
            "arah_check_shift",
            "arah_surrogate_paradox_check",
            "arah_build_epoch_brief",
            "arah_render_report",
            "arah_match_procedures",
            "arah_fit_noise_scaling",
            "arah_diagnose_readout_vs_reasoning",
            "arah_verify_protocol",
        ]
    )
    assert tool_names == expected_tools

    def _call(name: str, arguments: dict[str, Any], req_id: int) -> dict[str, Any]:
        resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert "result" in resp, f"tool {name} failed: {resp}"
        assert resp["result"]["isError"] is False
        return resp["result"]["structuredContent"]

    # 1. arah_ridge_fit
    r1 = _call(
        "arah_ridge_fit",
        {"X": [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]], "Y": [2.0, 3.0, 5.0, 7.0]},
        10,
    )
    assert len(r1["weights"]) == 2
    assert r1["train_mse"] < 1e-3

    # 2. arah_null_space_fit
    r2 = _call(
        "arah_null_space_fit",
        {
            "K_edit": [[1.0], [0.0], [0.0]],
            "R_target": [[2.0], [-1.0]],
            "K_preserve": [[0.0], [1.0], [0.0]],
        },
        11,
    )
    assert r2["preserve_drift_max"] < 1e-12
    assert r2["used_exact_null_projection"] is True

    # 3. arah_exact_rational_ridge_fit
    r3 = _call(
        "arah_exact_rational_ridge_fit",
        {"X": [[1, 0], [0, 1]], "Y": [3, 5], "lam": 0.0, "target_dtype": "float64"},
        12,
    )
    assert r3["weights"] == [3.0, 5.0]
    assert r3["exact_residual_sq_num"] == 0

    # 4. arah_diagnose_capacity
    r4 = _call(
        "arah_diagnose_capacity",
        {
            "train_loss": 0.1,
            "val_loss": 0.4,
            "linear_probe_val_loss": 0.4,
            "nonlinear_probe_val_loss": 0.15,
            "n_eff": 100.0,
            "dof_count": 10,
        },
        13,
    )
    assert r4["verdict"] == "underfitting_head"

    # 5. arah_check_shift
    r5 = _call(
        "arah_check_shift",
        {
            "source_covariates": {"x": [0.0, 0.5, 1.0]},
            "target_covariates": {"x": [5.0, 5.5, 6.0]},
            "lipschitz_bounds": {"x": 1.0},
        },
        14,
    )
    assert r5["tv_envelope_vacuous"] is True
    assert r5["disjoint_covariates"] == ["x"]

    # 6. arah_surrogate_paradox_check
    r6 = _call("arah_surrogate_paradox_check", {"rho_ts": 0.8, "rho_sy": 0.8}, 15)
    assert r6["sign_guaranteed"] is True
    assert r6["rho_ty_lower"] > 0.0

    # 7. arah_build_epoch_brief (uses attached AuthoringRun!)
    r7 = _call("arah_build_epoch_brief", {"capacity_diagnosis": "underfitting_head"}, 16)
    assert r7["brief"]["epoch"] == 0
    assert "Epoch 0 Brief" in r7["markdown"]

    # 8. arah_render_report (uses attached ReportGuard!)
    r8 = _call("arah_render_report", {"template": "Observed dev metric {{record:eval1.acc}}."}, 17)
    assert r8["text"] == "Observed dev metric 0.95."

    # 9. arah_match_procedures (uses attached ProcedureLibrary!)
    r9 = _call(
        "arah_match_procedures",
        {
            "diagnostic_signature": {
                "capacity_verdict": "underfitting_head",
                "fault_pattern": "head_residual_bias",
            }
        },
        18,
    )
    assert r9["count"] == 1
    assert r9["procedures"][0]["procedure_id"] == "proc-mcp001"


def test_mcp_server_security_default_deny_errors_and_payload_limits() -> None:
    server = ArahMCPServer(max_request_bytes=4096, max_response_bytes=4096)

    # Custom tool with default-deny unknown parameters & budget/source error mapping
    def _custom_handler(args: Any) -> dict[str, Any]:
        mode = args["mode"]
        if mode == "budget":
            raise ForwardBudgetError("forward cap hit")
        if mode == "source":
            raise SourceError("bad circuit", code="src.bad_circuit")
        if mode == "huge":
            return {"blob": "x" * 10_000}
        return {"echo": args["x"] * 2}

    server.register_tool(
        "custom_echo",
        "Echo doubled integer with strict parameter allowlist.",
        {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["ok", "budget", "source", "huge"]},
                "x": {"type": "integer"},
            },
            "required": ["mode", "x"],
        },
        _custom_handler,
    )

    # Valid call works
    ok_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": "ok-1",
            "method": "tools/call",
            "params": {"name": "custom_echo", "arguments": {"mode": "ok", "x": 21}},
        }
    )
    assert ok_resp["result"]["structuredContent"] == {"echo": 42}

    # Default-deny unknown parameter -> -32602
    unk_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "custom_echo",
                "arguments": {"mode": "ok", "x": 1, "shell_cmd": "whoami"},
            },
        }
    )
    assert unk_resp["error"]["code"] == -32602
    assert unk_resp["error"]["data"]["code"] == "src.mcp_unknown_param"

    # bool rejected where integer expected -> -32602
    bool_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "custom_echo", "arguments": {"mode": "ok", "x": True}},
        }
    )
    assert bool_resp["error"]["code"] == -32602

    # ForwardBudgetError mapped cleanly to -32001
    bud_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "custom_echo", "arguments": {"mode": "budget", "x": 1}},
        }
    )
    assert bud_resp["error"]["code"] == -32001
    assert bud_resp["error"]["data"]["code"] == "budget.forward"

    # SourceError mapped cleanly to -32002
    src_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "custom_echo", "arguments": {"mode": "source", "x": 1}},
        }
    )
    assert src_resp["error"]["code"] == -32002
    assert src_resp["error"]["data"]["code"] == "src.bad_circuit"

    # Oversized response blocked cleanly
    huge_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "custom_echo", "arguments": {"mode": "huge", "x": 1}},
        }
    )
    assert huge_resp["error"]["code"] == -32002
    assert huge_resp["error"]["data"]["code"] == "src.payload_too_large"

    # Oversized request blocked cleanly
    big_req = json.dumps(
        {"jsonrpc": "2.0", "id": 7, "method": "initialize", "params": {"pad": "a" * 5000}}
    )
    big_out = json.loads(server.handle_json(big_req))
    assert big_out["error"]["code"] == -32600

    # NaN rejected in handle_json and handle_request
    nan_out = json.loads(
        server.handle_json('{"jsonrpc":"2.0","id":8,"method":"initialize","params":{"x":NaN}}')
    )
    assert nan_out["error"]["code"] == -32700

    nan_dict_resp = server.handle_request(
        {"jsonrpc": "2.0", "id": 9, "method": "initialize", "params": {"x": float("nan")}}
    )
    assert nan_dict_resp["error"]["code"] == -32600

    # Lone UTF-16 surrogate rejected
    surr_resp = server.handle_request(
        {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"bad": "\ud800"}}
    )
    assert surr_resp["error"]["code"] == -32600

    # Unlinked hand-typed number in arah_render_report rejected via ReportGuard -> -32002
    unlinked_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "arah_render_report",
                "arguments": {"template": "Accuracy was 99.5% on dev."},
            },
        }
    )
    assert unlinked_resp["error"]["code"] == -32002
    assert unlinked_resp["error"]["data"]["code"] == "claim.report_unlinked"

    # Unknown method / tool -> -32601
    assert (
        server.handle_request({"jsonrpc": "2.0", "id": 12, "method": "no/such"})["error"]["code"]
        == -32601
    )
    assert (
        server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "no_such_tool", "arguments": {}},
            }
        )["error"]["code"]
        == -32601
    )


def test_src_comp_off_posix_and_lazy_import_isolation() -> None:
    import ast
    from pathlib import Path

    # 1. Subprocess check with fcntl=None verifying zero eager store/submodule imports
    code = (
        "import sys\n"
        "sys.modules['fcntl'] = None\n"
        "import arah.src_comp as sc\n"
        "for forbidden in ('arah.store', 'arah.store.repo', 'arah.src_comp.circuits', "
        "'arah.src_comp.cegis', 'arah.src_comp.procedures', 'arah.src_comp.mcp_server'):\n"
        "    assert forbidden not in sys.modules, f'eagerly imported {forbidden}'\n"
        "assert sc.__dir__() == list(sc.__all__)\n"
        "assert set(dir(sc)) == set(sc.__all__)\n"
        "from arah.src_comp import ArahMCPServer, ProcedureLibrary\n"
        "assert 'arah.store' not in sys.modules\n"
        "assert sys.modules.get('fcntl') is None\n"
        "srv = ArahMCPServer(procedure_library=ProcedureLibrary())\n"
        "assert len(srv.list_tools()) == 12\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    # 2. AST check: zero top-level fcntl/arah.store across all src_comp modules,
    #    and zero top-level torch in __init__.py, procedures.py, mcp_server.py.
    src_dir = Path(__file__).resolve().parents[2] / "src" / "arah" / "src_comp"
    no_torch_files = {"__init__.py", "procedures.py", "mcp_server.py"}
    for filename in ("__init__.py", "circuits.py", "cegis.py", "procedures.py", "mcp_server.py"):
        tree = ast.parse((src_dir / filename).read_text(encoding="utf-8"))
        forbidden_roots = ("fcntl", "arah.store") + (
            ("torch",) if filename in no_torch_files else ()
        )
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in forbidden_roots, (
                        f"{filename} eagerly imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for root in forbidden_roots:
                    assert mod != root, f"{filename} eagerly imports from {mod}"
                    assert not mod.startswith(f"{root}."), f"{filename} eagerly imports from {mod}"


def test_mcp_server_hardening_against_non_arah_crashes_and_huge_id() -> None:
    server = ArahMCPServer()

    # 1. 10**400 for a "number" schema parameter must return -32602 (never OverflowError)
    ovf_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "arah_surrogate_paradox_check",
                "arguments": {"rho_ts": 10**400, "rho_sy": 0.5},
            },
        }
    )
    assert ovf_resp["error"]["code"] == -32602
    assert ovf_resp["error"]["data"]["code"] == "src.mcp_type_error"

    # 2. Depth-1500 nested JSON structure must return -32600 (never RecursionError)
    nested: Any = 1
    for _ in range(1500):
        nested = [nested]
    deep_resp = server.handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"deep": nested}}
    )
    assert deep_resp["error"]["code"] == -32600

    # 3. Malformed edit_family_rankings in arah_build_epoch_brief returns clean JSON-RPC error
    for bad_rankings in (
        [123],
        [["only_one"]],
        [["too", 1.0, "many"]],
        [[123, 0.5]],
        [["fam", "not_a_number"]],
        [["fam", True]],
        [["fam", 10**400]],
    ):
        rk_resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "arah_build_epoch_brief",
                    "arguments": {"epoch": 1, "edit_family_rankings": bad_rankings},
                },
            }
        )
        assert "error" in rk_resp
        assert rk_resp["error"]["code"] in (-32602, -32002)

    # 4 & 5. Unexpected tool exceptions (RuntimeError, ZeroDivisionError) -> clean -32603
    def _crash_tool(args: Any) -> dict[str, Any]:
        if args["kind"] == "div0":
            return {"v": 1 / 0}
        raise RuntimeError("unexpected boom")

    server.register_tool(
        "crash_tool",
        "Tool that triggers unexpected exceptions.",
        {
            "type": "object",
            "properties": {"kind": {"type": "string"}},
            "required": ["kind"],
        },
        _crash_tool,
    )
    for kind in ("runtime", "div0"):
        c_resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "crash_tool", "arguments": {"kind": kind}},
            }
        )
        assert c_resp["error"]["code"] == -32603
        assert c_resp["error"]["data"]["code"] == "src.mcp_internal_error"
        assert json.dumps(c_resp, allow_nan=False)

    # MEDIUM 16: Huge integer id (10**5000) falls back to id=None so json.dumps succeeds
    huge_id_resp = server.handle_request({"jsonrpc": "2.0", "id": 10**5000, "method": "initialize"})
    assert huge_id_resp["id"] is None
    assert huge_id_resp["error"]["code"] == -32600
    assert json.dumps(huge_id_resp, allow_nan=False)


def test_mcp_server_register_tool_duplicates_schema_strictness_init_and_enum() -> None:
    # LOW 17: Invalid authoring_run and report_guard types rejected in __init__
    with pytest.raises(SourceError) as exc_ar:
        ArahMCPServer(authoring_run="not_a_run")  # type: ignore[arg-type]
    assert exc_ar.value.code == "src.invalid"

    with pytest.raises(SourceError) as exc_rg:
        ArahMCPServer(report_guard=123)  # type: ignore[arg-type]
    assert exc_rg.value.code == "src.invalid"

    server = ArahMCPServer()

    # HIGH 15: Duplicate tool registration (including built-in names) rejected unless overwrite=True
    with pytest.raises(SourceError) as exc_dup:
        server.register_tool(
            "arah_ridge_fit",
            "Attempt to hijack built-in tool",
            {"type": "object", "properties": {}},
            lambda _a: {"hijacked": True},
        )
    assert exc_dup.value.code == "src.conflict"

    # Explicit overwrite=True is allowed
    server.register_tool(
        "custom_tool",
        "First registration",
        {"type": "object", "properties": {"v": {"type": "integer"}}},
        lambda a: {"v": a.get("v", 0)},
    )
    with pytest.raises(SourceError) as exc_dup2:
        server.register_tool(
            "custom_tool",
            "Duplicate registration",
            {"type": "object", "properties": {}},
            lambda _a: {},
        )
    assert exc_dup2.value.code == "src.conflict"
    server.register_tool(
        "custom_tool",
        "Explicit overwrite",
        {"type": "object", "properties": {"v": {"type": "integer"}}},
        lambda a: {"v": a.get("v", 1)},
        overwrite=True,
    )

    # HIGH 15: additionalProperties=True conflicts with allow_unknown_params=False
    with pytest.raises(SourceError) as exc_ap:
        server.register_tool(
            "bypass_attempt",
            "Try to bypass allow_unknown_params=False",
            {"type": "object", "properties": {}, "additionalProperties": True},
            lambda _a: {},
            allow_unknown_params=False,
        )
    assert exc_ap.value.code == "src.invalid"

    # LOW 18: Type-aware enum check rejects bool (True/False) for integer enum [0, 1]
    server.register_tool(
        "enum_tool",
        "Integer enum tool",
        {
            "type": "object",
            "properties": {"flag": {"enum": [0, 1]}},
            "required": ["flag"],
        },
        lambda a: {"flag": a["flag"]},
    )
    for good_val in (0, 1):
        ok = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": f"ok-{good_val}",
                "method": "tools/call",
                "params": {"name": "enum_tool", "arguments": {"flag": good_val}},
            }
        )
        assert ok["result"]["structuredContent"] == {"flag": good_val}

    for bad_bool in (True, False):
        bad = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": f"bad-{bad_bool}",
                "method": "tools/call",
                "params": {"name": "enum_tool", "arguments": {"flag": bad_bool}},
            }
        )
        assert bad["error"]["code"] == -32602
        assert bad["error"]["data"]["code"] == "src.mcp_invalid_params"
