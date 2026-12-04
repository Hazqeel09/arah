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
            "arah_rlda_fit",
            "arah_multinomial_irls_fit",
            "arah_solve_residual_block",
            "arah_analyze_failures",
            "arah_audit_geometric_cleanliness",
            "arah_summarize_calibration",
            "arah_paired_eb_eprocess",
            "arah_walsh_hadamard_epistasis",
            "arah_stress_test_regimes",
            "arah_compile_lqr_circuit",
            "arah_diagnose_architecture",
            "arah_propose_architecture_mutations",
            "arah_identify_modality_components",
            "arah_fit_platos_key",
            "arah_fit_platonic_bridge",
            "arah_realtime_anytime_schedule",
            "arah_quantization_argmax_margin",
            "arah_audit_compressed_sensing_nsp",
            "arah_pebble_memory_schedule",
            "arah_markov_mixing_diagnostic",
            "arah_plan_next_experiment",
            "arah_ledoit_wolf_covariance",
            "arah_prior_anchored_map_fit",
            "arah_audit_arch_kernel_readiness",
        ]
    )
    assert len(expected_tools) == 36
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
    src_root = str(Path(__file__).resolve().parents[2] / "src")
    code = (
        "import sys\n"
        f"sys.path.insert(0, {src_root!r})\n"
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
        "assert len(srv.list_tools()) == 36\n"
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


# ------------------------------------------- v1.1 Loop (Training-Free, Autopilot) & 10 New Tools


@pytest.mark.parametrize("fast_hash", [False, True])
def test_run_authoring_loop_training_free_enforcement_catches_hidden_autograd(
    fast_hash: bool,
) -> None:
    import torch
    from torch import nn

    from arah.errors import RunnerError

    base, win, ctrl = _winning_scores()

    # 1. Hidden autograd update inside execute_action_fn triggers run.pathway_violation!
    bad_model = nn.Linear(4, 2)
    run_bad = AuthoringRun(
        RunLimits(
            max_epochs=3,
            max_forward_passes=200,
            pathway="no-training-observed",
        )
    )

    def _cheating_executor(_spec: Any, _brief: EpochBrief) -> dict[str, Any]:
        x = torch.randn(4, 4)
        loss = bad_model(x).pow(2).mean()
        loss.backward()
        with torch.no_grad():
            for p in bad_model.parameters():
                assert p.grad is not None
                p -= 0.01 * p.grad
        return {
            "edit_family": "ridge_fit",
            "practice_metric": 0.9,
            "baseline_gate_scores": base,
            "edit_gate_scores": win,
            "matched_control_scores": ctrl,
            "forward_passes": 5,
        }

    with pytest.raises(RunnerError) as exc_viol:
        run_authoring_loop(
            run_bad,
            lambda _b: {"action": "edit", "edit_family": "ridge_fit"},
            _cheating_executor,
            model=bad_model,
            fast_hash=fast_hash,
        )
    assert exc_viol.value.code == "run.pathway_violation"

    # 2. Clean torch.no_grad() direct write succeeds under no-training-observed!
    clean_model = nn.Linear(4, 2)
    run_ok = AuthoringRun(
        RunLimits(
            max_epochs=2,
            max_forward_passes=200,
            target_metric=0.90,
            higher_is_better=True,
            pathway="no-training-observed",
        )
    )

    def _clean_executor(_spec: Any, _brief: EpochBrief) -> dict[str, Any]:
        with torch.no_grad():
            clean_model.bias.add_(0.01)
        return {
            "edit_family": "ridge_fit",
            "practice_metric": 0.95,
            "baseline_gate_scores": base,
            "edit_gate_scores": win,
            "matched_control_scores": ctrl,
            "forward_passes": 5,
        }

    summary_ok = run_authoring_loop(
        run_ok,
        lambda _b: {"action": "edit", "edit_family": "ridge_fit"},
        _clean_executor,
        model=clean_model,
        fast_hash=fast_hash,
    )
    assert summary_ok.stop_reason == "target_metric_reached"
    assert summary_ok.n_committed == 1

    # 3. Under pathway="write-then-polish", gradient step is explicitly permitted
    wtp_model = nn.Linear(4, 2)
    run_wtp = AuthoringRun(
        RunLimits(
            max_epochs=2,
            max_forward_passes=200,
            target_metric=0.90,
            higher_is_better=True,
            pathway="write-then-polish",
        )
    )

    def _wtp_executor(_spec: Any, _brief: EpochBrief) -> dict[str, Any]:
        x = torch.randn(4, 4)
        loss = wtp_model(x).pow(2).mean()
        loss.backward()
        return {
            "edit_family": "ridge_fit",
            "practice_metric": 0.95,
            "baseline_gate_scores": base,
            "edit_gate_scores": win,
            "matched_control_scores": ctrl,
            "forward_passes": 5,
        }

    sum_wtp = run_authoring_loop(
        run_wtp,
        lambda _b: {"action": "edit", "edit_family": "ridge_fit"},
        _wtp_executor,
        model=wtp_model,
        fast_hash=fast_hash,
    )
    assert sum_wtp.stop_reason == "target_metric_reached"


def test_run_authoring_loop_autonomous_autopilot_with_guardrails_and_ucb1() -> None:
    from arah.run.loop import UCB1EditPrior

    base, win, ctrl = _winning_scores()
    lose = [0.15] * len(base)

    # 1. Autopilot with default_library() + UCB1EditPrior:
    #    - 'ridge_fit' is BLOCKED by default guardrail block_raw_mse_ridge_data_starved_clf
    #    - 'rlda_fit' is recommended by default_library() -> selected FIRST!
    #    - If 'rlda_fit' fails epoch 0, UCB1 automatically explores 'multinomial_irls_fit' next
    #      while STILL never selecting blocked 'ridge_fit'!
    prior = UCB1EditPrior(("ridge_fit", "rlda_fit", "multinomial_irls_fit"))
    run = AuthoringRun(
        RunLimits(max_epochs=5, max_forward_passes=500, target_metric=0.92, higher_is_better=True),
        prior=prior,
    )
    chosen_families: list[str] = []
    seen_brief_notes: list[str] = []
    seen_failure_summaries: list[str | None] = []
    seen_brief_markdowns: list[str] = []

    def _exec(spec: Any, brief: EpochBrief) -> dict[str, Any]:
        fam = str(spec["edit_family"])
        chosen_families.append(fam)
        seen_brief_notes.append(brief.notes)
        seen_failure_summaries.append(brief.failure_summary)
        seen_brief_markdowns.append(brief.to_markdown())
        if fam == "rlda_fit":
            return {
                "edit_family": fam,
                "practice_metric": 0.60,
                "baseline_gate_scores": base,
                "edit_gate_scores": lose,
                "matched_control_scores": ctrl,
                "forward_passes": 10,
            }
        return {
            "edit_family": fam,
            "practice_metric": 0.96,
            "baseline_gate_scores": base,
            "edit_gate_scores": win,
            "matched_control_scores": ctrl,
            "forward_passes": 10,
        }

    summary = run_authoring_loop(
        run,
        None,  # Autopilot mode!
        _exec,
        diagnostic_signature={"fault_pattern": "data_starved_classification"},
        failure_report={
            "primary_mode": "model_fault",
            "overall_error_rate": 0.35,
            "prescribed_levers": ["rlda_fit", "multinomial_irls_fit"],
        },
    )
    assert summary.search_closed is True
    assert summary.stop_reason == "target_metric_reached"
    assert chosen_families == ["rlda_fit", "multinomial_irls_fit"]
    assert "ridge_fit" not in chosen_families
    assert "block_raw_mse_ridge_data_starved_clf" in seen_brief_notes[0]
    assert seen_failure_summaries[0] is not None
    assert "primary_mode=model_fault" in seen_failure_summaries[0]
    assert "Failure summary:" in seen_brief_markdowns[0]

    # 2. If ALL candidate families are blocked by guardrails, Autopilot stops cleanly
    pre = DiagnosticPrecondition(capacity_verdicts=(), fault_pattern="all_bad")
    guard = RepairProcedure(
        procedure_id="guard-all",
        name="block_only_family",
        precondition=pre,
        edit_pipeline=("only_fam",),
        preservation_checks=(),
        source_families=("mlp",),
        verified_families=(),
        successes=0,
        failures=3,
        false_repairs=3,
        mean_eval_cost_ratio=1.0,
        procedure_digest=compute_procedure_digest(pre, ("only_fam",)),
        is_negative_guardrail=True,
        guardrail_reason="always collapses",
    )
    run_blocked = AuthoringRun(
        RunLimits(max_epochs=3, max_forward_passes=100),
        edit_families=("only_fam",),
    )
    sum_blocked = run_authoring_loop(
        run_blocked,
        execute_action_fn=lambda _s, _b: {},
        procedure_library=ProcedureLibrary([guard]),
        diagnostic_signature={"fault_pattern": "all_bad"},
    )
    assert sum_blocked.stop_reason == "all_candidates_blocked_by_guardrails"
    assert len(sum_blocked.epochs) == 0


def test_mcp_server_all_ten_new_v11_tools_end_to_end() -> None:
    server = ArahMCPServer(procedure_library=ProcedureLibrary.default_library())
    assert len(server.list_tools()) == 36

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
        out = resp["result"]["structuredContent"]
        assert json.dumps(out, allow_nan=False)
        return out

    # 13. arah_rlda_fit
    x_clf = [
        [-2.0, -1.5],
        [-1.8, -2.1],
        [-2.2, -1.7],
        [-1.5, -1.9],
        [2.0, 1.5],
        [1.8, 2.1],
        [2.2, 1.7],
        [1.5, 1.9],
    ]
    y_clf = [0, 0, 0, 0, 1, 1, 1, 1]
    r_rlda = _call("arah_rlda_fit", {"X": x_clf, "y": y_clf}, 101)
    assert r_rlda["train_accuracy"] == pytest.approx(1.0)
    assert r_rlda["loo_accuracy"] == pytest.approx(1.0)
    assert "best_shrink_gamma" in r_rlda
    assert "best_lambda" in r_rlda

    # 14. arah_multinomial_irls_fit
    r_irls = _call("arah_multinomial_irls_fit", {"X": x_clf, "y": y_clf, "lam": 0.5}, 102)
    assert r_irls["converged"] is True
    assert r_irls["train_accuracy"] == pytest.approx(1.0)
    assert r_irls["n_iter"] >= 1

    # 15. arah_solve_residual_block
    x_res = [[float(i) / 10.0, float(i % 3) - 1.0] for i in range(-10, 10)]
    e_res = [[(x[0] ** 2) + 0.5 * x[1]] for x in x_res]
    r_rb = _call(
        "arah_solve_residual_block",
        {"X": x_res, "residuals": e_res, "hidden_dim": 16, "activation": "relu"},
        103,
    )
    assert r_rb["after_mse"] <= r_rb["before_mse"]
    assert r_rb["alpha_star"] == r_rb["alpha"]
    assert "loo_r2_gain" in r_rb
    assert "w_in" not in r_rb  # omitted unless include_weights=True

    # 16. arah_analyze_failures
    preds = [0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    targs = [0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1]
    confs = [0.95] * len(preds)
    r_fa = _call(
        "arah_analyze_failures",
        {"predictions": preds, "targets": targs, "confidences": confs},
        104,
    )
    assert "primary_mode" in r_fa
    assert isinstance(r_fa["prescribed_levers"], list)
    assert isinstance(r_fa["evidence"], list)

    # 17. arah_audit_geometric_cleanliness
    donor = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    ]
    r_geo = _call("arah_audit_geometric_cleanliness", {"donor_states": donor}, 105)
    assert r_geo["participation_ratio"] > 2.0
    assert r_geo["sink_collapse_detected"] is False

    # 18. arah_summarize_calibration
    r_cal = _call(
        "arah_summarize_calibration",
        {
            "panels": {
                "dev": {
                    "confidences": [0.9, 0.85, 0.2, 0.15, 0.8, 0.1],
                    "outcomes": [1, 1, 0, 0, 1, 0],
                }
            }
        },
        106,
    )
    assert r_cal["n_panels"] == 1
    assert r_cal["worst_ece"] >= 0.0

    # 19. arah_paired_eb_eprocess
    r_eb = _call("arah_paired_eb_eprocess", {"deltas": [0.4] * 30}, 107)
    assert r_eb["rejected"] is True
    assert r_eb["e_value"] > 20.0

    # 20. arah_walsh_hadamard_epistasis
    r_epi = _call(
        "arah_walsh_hadamard_epistasis",
        {"outcomes": [0.0, -0.5, -0.5, 1.0], "edit_names": ["e1", "e2"]},
        108,
    )
    assert r_epi["has_sign_epistasis"] is True
    assert r_epi["best_subset"] == ["e1", "e2"]

    # 21. arah_stress_test_regimes (both clean inductive and brittle batch_zscore)
    x_st = [[float(i) - 5.0, float((i % 2) * 2 - 1)] for i in range(12)]
    y_st = [1 if x[0] > 0.0 else 0 for x in x_st]
    r_st_ok = _call(
        "arah_stress_test_regimes",
        {"X": x_st, "y": y_st, "weights": [1.0, 0.0], "bias": 0.0, "mode": "inductive"},
        109,
    )
    assert r_st_ok["order_invariant"] is True
    assert r_st_ok["singleton_consistent"] is True

    r_st_bad = _call(
        "arah_stress_test_regimes",
        {"X": x_st, "y": y_st, "weights": [1.0, 0.0], "bias": 0.0, "mode": "batch_zscore"},
        110,
    )
    assert r_st_bad["is_brittle"] is True
    assert r_st_bad["singleton_supported"] is False

    # Auto-fitted closed-form ridge linear probe when weights omitted
    r_st_auto = _call("arah_stress_test_regimes", {"X": x_st, "y": y_st}, 113)
    assert r_st_auto["order_invariant"] is True
    assert r_st_auto["singleton_consistent"] is True

    # 22. arah_compile_lqr_circuit (valid + non-stabilizable error mapping)
    r_lqr = _call(
        "arah_compile_lqr_circuit",
        {"A": [[1.5]], "B": [[1.0]], "Q": [[1.0]], "R": [[1.0]]},
        111,
    )
    assert r_lqr["is_schur_stable"] is True
    assert r_lqr["spectral_radius"] < 1.0
    assert r_lqr["contraction_factor"] < 1.0
    assert r_lqr["dare_residual"] < 1e-10

    bad_lqr = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 112,
            "method": "tools/call",
            "params": {
                "name": "arah_compile_lqr_circuit",
                "arguments": {"A": [[2.0]], "B": [[0.0]], "Q": [[1.0]], "R": [[1.0]]},
            },
        }
    )
    assert bad_lqr["error"]["code"] == -32002
    assert bad_lqr["error"]["data"]["code"] == "src.lqr_not_stabilizable"


def test_mcp_server_dos_caps_and_clean_validation_errors() -> None:
    server = ArahMCPServer(max_request_bytes=4 * 1024 * 1024)

    def _call_err(name: str, arguments: dict[str, Any], req_id: int) -> dict[str, Any]:
        resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert "error" in resp, f"expected error for {name}, got {resp}"
        return resp["error"]

    # HIGH-1: Strict server-side DoS caps enforced BEFORE invoking solvers
    cap_cases: list[tuple[str, dict[str, Any]]] = [
        (
            "arah_solve_residual_block",
            {"X": [[1.0], [2.0]], "residuals": [[0.5], [-0.5]], "hidden_dim": 1025},
        ),
        (
            "arah_solve_residual_block",
            {"X": [[1.0], [2.0]], "residuals": [[0.5], [-0.5]], "chunk_size": 100_000},
        ),
        (
            "arah_multinomial_irls_fit",
            {"X": [[-1.0], [1.0]], "y": [0, 1], "max_iter": 2001},
        ),
        (
            "arah_compile_lqr_circuit",
            {"A": [[0.5]], "B": [[1.0]], "Q": [[1.0]], "R": [[1.0]], "max_iter": 501},
        ),
        (
            "arah_compile_lqr_circuit",
            {
                "A": [[0.0] * 129 for _ in range(129)],
                "B": [[0.0] for _ in range(129)],
                "Q": [[0.0] * 129 for _ in range(129)],
                "R": [[1.0]],
            },
        ),
        (
            "arah_compile_lqr_circuit",
            {
                "A": [[0.5]],
                "B": [[1.0] * 129],
                "Q": [[1.0]],
                "R": [[0.0] * 129 for _ in range(129)],
            },
        ),
        (
            "arah_rlda_fit",
            {"X": [[-1.0], [1.0]], "y": [0, 1], "lambdas": [0.1] * 65, "shrink_gamma": 0.5},
        ),
        (
            "arah_rlda_fit",
            {"X": [[-1.0], [1.0]], "y": [0, 1], "lambdas": 0.1, "shrink_gamma": [0.5] * 65},
        ),
        (
            "arah_rlda_fit",
            {
                "X": [[-1.0], [1.0]],
                "y": [0, 1],
                "lambdas": [0.1] * 20,
                "shrink_gamma": [0.5] * 20,
            },
        ),
        (
            "arah_rlda_fit",
            # 60 lambdas * default 5 shrink_gamma = 300 > 256
            {"X": [[-1.0], [1.0]], "y": [0, 1], "lambdas": [0.1] * 60},
        ),
        (
            "arah_summarize_calibration",
            {
                "panels": {"dev": {"confidences": [0.2, 0.8], "outcomes": [0, 1]}},
                "n_bins": 1025,
            },
        ),
        (
            "arah_check_shift",
            {
                "source_covariates": {"x": [0.0, 1.0]},
                "target_covariates": {"x": [0.5, 1.5]},
                "n_bins": 1025,
            },
        ),
        (
            "arah_walsh_hadamard_epistasis",
            {"outcomes": [0.0, 1.0], "edit_names": [f"e{i}" for i in range(11)]},
        ),
        (
            "arah_analyze_failures",
            {"predictions": [0, 1, 0, 1], "targets": [0, 1, 1, 0], "top_k_slices": 257},
        ),
        (
            "arah_exact_rational_ridge_fit",
            {"X": [[1, 0], [0, 1]], "Y": [1, 2], "max_dim": 257},
        ),
        (
            "arah_stress_test_regimes",
            {"X": [[0.0] * 513, [1.0] * 513], "y": [0, 1]},
        ),
    ]
    for idx, (tool_name, tool_args) in enumerate(cap_cases, start=300):
        err = _call_err(tool_name, tool_args, idx)
        assert err["code"] == -32602, (tool_name, err)
        assert err["data"]["code"] == "src.mcp_invalid_params", (tool_name, err)

    # MEDIUM-1: OverflowError in _as_real_f64, bias shape mismatch, and huge deltas
    # MUST return -32002 with code='src.invalid' (NEVER -32603 internal error!)
    x_ok = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
    y_ok = [1, 1, 0, 0]
    medium1_cases: list[tuple[str, dict[str, Any]]] = [
        ("arah_stress_test_regimes", {"X": [[10**400, 0.0], [0.0, 1.0]], "y": [0, 1]}),
        ("arah_stress_test_regimes", {"X": x_ok, "y": [10**400, 1, 0, 0]}),
        (
            "arah_stress_test_regimes",
            {"X": x_ok, "y": y_ok, "weights": [10**400, 1.0], "bias": 0.0},
        ),
        (
            "arah_stress_test_regimes",
            {"X": x_ok, "y": y_ok, "weights": [1.0, 0.0], "bias": [10**400]},
        ),
        # Mismatched bias shape against 1D weights
        (
            "arah_stress_test_regimes",
            {"X": x_ok, "y": y_ok, "weights": [1.0, 0.0], "bias": [0.0, 1.0, 2.0]},
        ),
        # Mismatched bias shape against 2D weights (out_dim=2 vs bias len=3)
        (
            "arah_stress_test_regimes",
            {
                "X": x_ok,
                "y": y_ok,
                "weights": [[1.0, 0.0], [0.0, 1.0]],
                "bias": [0.0, 1.0, 2.0],
            },
        ),
        # Huge integer overflow in paired_eb_eprocess deltas
        ("arah_paired_eb_eprocess", {"deltas": [10**400, 0.1]}),
        ("arah_paired_eb_eprocess", {"deltas": [True, 0.1]}),
    ]
    for idx, (tool_name, tool_args) in enumerate(medium1_cases, start=400):
        err = _call_err(tool_name, tool_args, idx)
        assert err["code"] == -32002, (tool_name, err)
        assert err["data"]["code"] == "src.invalid", (tool_name, err)


def test_run_authoring_loop_leak_screening_active_branch_and_exhaustion_stop() -> None:
    from arah.errors import RunnerError

    base, _win, ctrl = _winning_scores()
    lose = [0.15] * len(base)

    # HIGH-2: Leak screening on failure_report (keys + string values) and extra_brief['notes']
    for label, kw in (
        (
            "failure_dict_key",
            {
                "failure_report": {
                    "primary_mode": "model_fault",
                    "nested": {"raw_gate_scores": [0.91, 0.92]},
                }
            },
        ),
        (
            "failure_dict_val",
            {
                "failure_report": {
                    "primary_mode": "model_fault",
                    "prescribed_levers": ["leak_holdout_score_now"],
                }
            },
        ),
        (
            "failure_str",
            {"failure_report": "observed holdout_scores = 0.99"},
        ),
        (
            "extra_notes",
            {"brief_kwargs_fn": lambda _r: {"notes": "leaked raw_gate_mean=0.95"}},
        ),
    ):
        run_lk = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=100))
        with pytest.raises(RunnerError) as exc_lk:
            run_authoring_loop(
                run_lk,
                lambda _b: {"action": "stop"},
                lambda _s, _b: {},
                **kw,
            )
        assert exc_lk.value.code == "run.leak", label

    # Also verify arah_build_epoch_brief MCP tool rejects leaked notes while search is open
    server = ArahMCPServer()
    leak_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 501,
            "method": "tools/call",
            "params": {
                "name": "arah_build_epoch_brief",
                "arguments": {"epoch": 0, "search_closed": False, "notes": "holdout_score=0.99"},
            },
        }
    )
    assert leak_resp["error"]["code"] == -32002
    assert leak_resp["error"]["data"]["code"] == "run.leak"

    # MEDIUM-5a: Autopilot while active_branch is open emits 'explore_branch' (NEVER 'edit'!)
    run_br = AuthoringRun(
        RunLimits(max_epochs=4, max_forward_passes=200, target_metric=0.90, higher_is_better=True),
        edit_families=("rlda_fit",),
    )
    run_br.begin_exploratory_branch("existing_branch")
    seen_actions: list[str] = []

    def _branch_exec(spec: Any, _brief: EpochBrief) -> dict[str, Any]:
        seen_actions.append(str(spec["action"]))
        return {
            "edit_family": spec.get("edit_family", "rlda_fit"),
            "practice_metric": 0.95,
            "forward_passes": 5,
        }

    sum_br = run_authoring_loop(run_br, None, _branch_exec)
    assert seen_actions == ["explore_branch"]
    assert "edit" not in seen_actions
    assert sum_br.stop_reason == "target_metric_reached"
    assert sum_br.search_closed is True

    # MEDIUM-5b: Active branch with all candidates blocked -> aborts branch cleanly then stops!
    pre_blk = DiagnosticPrecondition(capacity_verdicts=(), fault_pattern="branch_blocked")
    guard_blk = RepairProcedure(
        procedure_id="guard-br-blk",
        name="block_br_fam",
        precondition=pre_blk,
        edit_pipeline=("only_fam",),
        preservation_checks=(),
        source_families=("mlp",),
        verified_families=(),
        successes=0,
        failures=3,
        false_repairs=3,
        mean_eval_cost_ratio=1.0,
        procedure_digest=compute_procedure_digest(pre_blk, ("only_fam",)),
        is_negative_guardrail=True,
        guardrail_reason="unsafe on branch",
    )
    run_br_blk = AuthoringRun(
        RunLimits(max_epochs=4, max_forward_passes=100),
        edit_families=("only_fam",),
    )
    run_br_blk.begin_exploratory_branch("doomed_branch")
    blk_actions: list[str] = []

    def _blk_exec(spec: Any, _brief: EpochBrief) -> dict[str, Any]:
        blk_actions.append(str(spec["action"]))
        return {"notes": "aborted by autopilot"}

    sum_br_blk = run_authoring_loop(
        run_br_blk,
        None,
        _blk_exec,
        procedure_library=ProcedureLibrary([guard_blk]),
        diagnostic_signature={"fault_pattern": "branch_blocked"},
    )
    assert blk_actions == ["abort_branch"]
    assert sum_br_blk.stop_reason == "all_candidates_blocked_by_guardrails"
    assert any(ep.action == "rollback_branch" for ep in sum_br_blk.epochs)

    # LOW-4: Exhausted non-prior procedures stop cleanly instead of retrying until max_epochs
    pre_ex = DiagnosticPrecondition(capacity_verdicts=(), fault_pattern="exhaust_case")
    guard_ex = RepairProcedure(
        procedure_id="guard-ex",
        name="block_prior_fam",
        precondition=pre_ex,
        edit_pipeline=("blocked_prior",),
        preservation_checks=(),
        source_families=("mlp",),
        verified_families=(),
        successes=0,
        failures=3,
        false_repairs=3,
        mean_eval_cost_ratio=1.0,
        procedure_digest=compute_procedure_digest(pre_ex, ("blocked_prior",)),
        is_negative_guardrail=True,
        guardrail_reason="blocked",
    )
    proc_ex = RepairProcedure(
        procedure_id="proc-ex-only",
        name="only_non_prior_proc",
        precondition=pre_ex,
        edit_pipeline=("fallback_non_prior",),
        preservation_checks=(),
        source_families=("mlp",),
        verified_families=("mlp",),
        successes=3,
        failures=0,
        false_repairs=0,
        mean_eval_cost_ratio=0.5,
        procedure_digest=compute_procedure_digest(pre_ex, ("fallback_non_prior",)),
    )
    run_ex = AuthoringRun(
        RunLimits(max_epochs=5, max_forward_passes=200),
        edit_families=("blocked_prior",),
    )
    ex_calls: list[str] = []

    def _failing_exec(spec: Any, _brief: EpochBrief) -> dict[str, Any]:
        fam = str(spec["edit_family"])
        ex_calls.append(fam)
        return {
            "edit_family": fam,
            "practice_metric": 0.40,
            "baseline_gate_scores": base,
            "edit_gate_scores": lose,
            "matched_control_scores": ctrl,
            "forward_passes": 10,
        }

    sum_ex = run_authoring_loop(
        run_ex,
        None,
        _failing_exec,
        procedure_library=ProcedureLibrary([guard_ex, proc_ex]),
        diagnostic_signature={"fault_pattern": "exhaust_case"},
    )
    assert ex_calls == ["fallback_non_prior"]  # tried ONCE, never retried until max_epochs=5!
    assert sum_ex.stop_reason == "all_procedures_exhausted"
    assert len(sum_ex.epochs) == 1


def test_mcp_architecture_copilot_tools_and_dos_caps() -> None:
    import numpy as np
    import torch

    from arah.arch.diagnostics import diagnose_architecture_bottlenecks
    from arah.arch.shootout import make_bert_encoder_spec
    from arah.arch.spec import ArchSpec, build_module
    from arah.errors import RunnerError

    server = ArahMCPServer(procedure_library=ProcedureLibrary.default_library())
    assert len(server.list_tools()) == 36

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
        out = resp["result"]["structuredContent"]
        assert json.dumps(out, allow_nan=False)
        return out

    bert = make_bert_encoder_spec(d_model=16, n_layers=1, n_heads=2, d_ff=32)
    bert_json = bert.to_json()

    # 1. arah_diagnose_architecture with nonlinear residuals + unstable Euler SSM eigenvalues
    rng = np.random.default_rng(7)
    x_feat = rng.normal(size=(48, 8))
    resid = np.maximum(0.0, x_feat[:, 0]) * 2.0 + np.abs(x_feat[:, 1])
    acts = rng.normal(size=(48, 16))
    diag = _call(
        "arah_diagnose_architecture",
        {
            "spec": bert_json,
            "activations": {"block0": acts.tolist()},
            "features": x_feat.tolist(),
            "residuals": resid.tolist(),
            "ssm_eigenvalues": [[-25.0, 0.0], [-2.0, 1.0]],
            "ssm_dt": 0.2,
            "ssm_discretization": "euler",
            "target_preset": "rtx_5060_8gb_16gb_ram",
        },
        701,
    )
    kinds = {b["kind"] for b in diag["bottlenecks"]}
    assert "recurrence_instability" in kinds
    assert "attention_efficiency" in kinds
    assert diag["spec_digest"] == bert.digest

    # 2. arah_propose_architecture_mutations with supplied bottleneck_report JSON
    props_from_rep = _call(
        "arah_propose_architecture_mutations",
        {"spec": bert_json, "bottleneck_report": diag, "max_proposals": 4},
        702,
    )
    assert props_from_rep["n_proposals"] >= 2
    for prop in props_from_rep["proposals"]:
        cand_spec = ArchSpec.from_json(prop["candidate_spec"])
        mod = build_module(cand_spec, seed=0)
        y = mod({"tokens": torch.randn(2, 4, 16)})
        assert torch.isfinite(y).all()
        assert isinstance(prop["constructor_recipe"], dict)

    # 3. arah_propose_architecture_mutations auto-diagnosing without bottleneck_report
    props_auto = _call(
        "arah_propose_architecture_mutations",
        {
            "spec": bert_json,
            "features": x_feat.tolist(),
            "residuals": resid.tolist(),
            "max_proposals": 3,
        },
        703,
    )
    assert props_auto["n_proposals"] >= 1
    assert props_auto["spec_digest"] == bert.digest

    # 4. Strict MCP DoS caps (max_proposals > 10, rows > 4096, dim > 512, too many nodes)
    for req_id, tool_name, bad_args in (
        (
            710,
            "arah_propose_architecture_mutations",
            {"spec": bert_json, "max_proposals": 11},
        ),
        (
            711,
            "arah_diagnose_architecture",
            {"spec": bert_json, "activations": [[1.0] for _ in range(4097)]},
        ),
        (
            712,
            "arah_diagnose_architecture",
            {"spec": bert_json, "features": [[0.0] * 513] * 4, "residuals": [0.0] * 4},
        ),
        (
            713,
            "arah_diagnose_architecture",
            {"spec": bert_json, "ssm_eigenvalues": [-1.0] * 513},
        ),
    ):
        resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": bad_args},
            }
        )
        assert "error" in resp, (req_id, resp)
        assert resp["error"]["code"] == -32602, resp

    # 5. run_authoring_loop arch_bottleneck_report wiring + leak screening + fast_hash routing
    arch_rep = diagnose_architecture_bottlenecks(bert)
    seen_arch_sums: list[str | None] = []
    seen_prompts: list[str] = []
    run = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=50))
    tiny_model = torch.nn.Linear(2, 2)

    def _copilot(brief: EpochBrief) -> dict[str, Any]:
        seen_arch_sums.append(brief.architecture_bottleneck_summary)
        seen_prompts.append(brief.render_prompt())
        return {"action": "stop", "reason": "inspected"}

    summary = run_authoring_loop(
        run,
        _copilot,
        lambda _s, _b: {},
        arch_bottleneck_report=arch_rep,
        model=tiny_model,
        fast_hash=True,
    )
    assert summary.search_closed is True
    assert seen_arch_sums == [arch_rep.brief_summary]
    assert "Architecture bottlenecks:" in seen_prompts[0]

    # Direct AuthoringRun.certify_step_training_free(..., fast_hash=True)
    run_fh = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=50))
    verdict = run_fh.certify_step_training_free(
        lambda: tiny_model(torch.ones(1, 2)),
        model=tiny_model,
        fast_hash=True,
    )
    assert verdict.verdict == "no-training-observed"

    # Leak screening on arch_bottleneck_report while search is open
    run_leak = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=50))
    with pytest.raises(RunnerError) as exc_arch_leak:
        run_authoring_loop(
            run_leak,
            lambda _b: {"action": "stop"},
            lambda _s, _b: {},
            arch_bottleneck_report={"brief_summary": "leaked holdout_scores=0.99"},
        )
    assert exc_arch_leak.value.code == "run.leak"


def test_mcp_v11_adversarial_hardening_overflow_spec_caps_unicode_and_report_bounds() -> None:
    import copy

    from arah.arch.shootout import make_bert_encoder_spec
    from arah.errors import RunnerError

    server = ArahMCPServer(
        procedure_library=ProcedureLibrary.default_library(),
        max_request_bytes=4 * 1024 * 1024,
    )
    bert = make_bert_encoder_spec(d_model=16, n_layers=1, n_heads=2, d_ff=32)
    bert_json = bert.to_json()

    def _call_err(name: str, arguments: dict[str, Any], req_id: int) -> dict[str, Any]:
        resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert "error" in resp, f"expected error for {name} (id={req_id}), got {resp}"
        return resp["error"]

    # Baseline valid bottleneck report from arah_diagnose_architecture
    diag_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 800,
            "method": "tools/call",
            "params": {
                "name": "arah_diagnose_architecture",
                "arguments": {"spec": bert_json},
            },
        }
    )
    base_rep = diag_resp["result"]["structuredContent"]
    assert len(base_rep["bottlenecks"]) >= 1

    # H2: Huge ints (10**400) / bools / invalid types at ALL 5 float sites MUST return -32602
    # (src.mcp_invalid_params), NEVER -32603 internal error!
    rep_top_metric_ov = copy.deepcopy(base_rep)
    rep_top_metric_ov["metrics"]["total_params"] = 10**400

    rep_finding_metric_ov = copy.deepcopy(base_rep)
    rep_finding_metric_ov["bottlenecks"][0]["metrics"]["mha_count"] = 10**400

    rep_sev_ov = copy.deepcopy(base_rep)
    rep_sev_ov["bottlenecks"][0]["severity"] = 10**400

    rep_sev_bool = copy.deepcopy(base_rep)
    rep_sev_bool["bottlenecks"][0]["severity"] = True

    rep_wm_ov = copy.deepcopy(base_rep)
    rep_wm_ov["recommended_width_multiplier"] = 10**400

    rep_wm_bool = copy.deepcopy(base_rep)
    rep_wm_bool["recommended_width_multiplier"] = True

    h2_cases: list[tuple[str, dict[str, Any]]] = [
        ("arah_diagnose_architecture", {"spec": bert_json, "ssm_eigenvalues": [10**400]}),
        ("arah_diagnose_architecture", {"spec": bert_json, "ssm_eigenvalues": [[10**400, 0.0]]}),
        ("arah_diagnose_architecture", {"spec": bert_json, "ssm_eigenvalues": [[0.0, 10**400]]}),
        ("arah_diagnose_architecture", {"spec": bert_json, "ssm_eigenvalues": [True]}),
        ("arah_diagnose_architecture", {"spec": bert_json, "ssm_eigenvalues": [[False, 1.0]]}),
        (
            "arah_propose_architecture_mutations",
            {"spec": bert_json, "bottleneck_report": rep_top_metric_ov},
        ),
        (
            "arah_propose_architecture_mutations",
            {"spec": bert_json, "bottleneck_report": rep_finding_metric_ov},
        ),
        (
            "arah_propose_architecture_mutations",
            {"spec": bert_json, "bottleneck_report": rep_sev_ov},
        ),
        (
            "arah_propose_architecture_mutations",
            {"spec": bert_json, "bottleneck_report": rep_sev_bool},
        ),
        (
            "arah_propose_architecture_mutations",
            {"spec": bert_json, "bottleneck_report": rep_wm_ov},
        ),
        (
            "arah_propose_architecture_mutations",
            {"spec": bert_json, "bottleneck_report": rep_wm_bool},
        ),
    ]
    for idx, (tname, targs) in enumerate(h2_cases, start=810):
        err = _call_err(tname, targs, idx)
        assert err["code"] == -32602, (idx, err)
        assert err["data"]["code"] == "src.mcp_invalid_params", (idx, err)

    # H3 (MCP): Cap ArchSpec modality/node dims and numeric config fields in _parse_arch_spec_mcp
    def _mut_spec(mutator: Any) -> dict[str, Any]:
        s = copy.deepcopy(bert_json)
        mutator(s)
        return s

    h3_specs: list[dict[str, Any]] = [
        _mut_spec(lambda s: s["modalities"][0].__setitem__("input_dim", 16385)),
        _mut_spec(lambda s: s["modalities"][0].__setitem__("input_dim", 10**200)),
        _mut_spec(lambda s: s["nodes"][0].__setitem__("in_dim", 16385)),
        _mut_spec(lambda s: s["nodes"][0].__setitem__("out_dim", 16385)),
        _mut_spec(lambda s: s["nodes"][0]["config"].__setitem__("hidden_dim", 16385)),
        _mut_spec(lambda s: s["nodes"][0]["config"].__setitem__("d_ff", 16385)),
        _mut_spec(lambda s: s["nodes"][0]["config"].__setitem__("n_heads", 16385)),
        _mut_spec(lambda s: s["nodes"][0]["config"].__setitem__("latent_dim_dc", 16385)),
        _mut_spec(lambda s: s["nodes"][0]["config"].__setitem__("kv_dim", 16385)),
        _mut_spec(lambda s: s["nodes"][0]["config"].__setitem__("state_dim", 16385)),
        _mut_spec(lambda s: s["nodes"][0]["config"].__setitem__("memory_slots", 16385)),
        _mut_spec(lambda s: s["nodes"][0]["config"].__setitem__("memory_dim", 16385)),
        _mut_spec(lambda s: s["nodes"][0]["config"].__setitem__("max_steps", 65)),
        _mut_spec(lambda s: s["nodes"][0]["config"].__setitem__("n_iters", 65)),
    ]
    for idx, bad_spec in enumerate(h3_specs, start=830):
        err = _call_err("arah_diagnose_architecture", {"spec": bad_spec}, idx)
        assert err["code"] == -32602, (idx, err)
        assert err["data"]["code"] == "src.mcp_invalid_params", (idx, err)

    # H4 (MCP delegation): Unicode Cf/Cc & NFKC leak tokens caught in MCP brief & run_authoring_loop
    for idx, bad_note in enumerate(
        (
            "r\u200baw_gate_score=0.95",
            "ra\u00adw\u202e_gate\u202c_score=0.95",
            "\uff52\uff41\uff57_\uff47\uff41\uff54\uff45_\uff53\uff43\uff4f\uff52\uff45=0.95",
            "holdout.score/0.99",
        ),
        start=860,
    ):
        err = _call_err(
            "arah_build_epoch_brief",
            {"epoch": 0, "search_closed": False, "notes": bad_note},
            idx,
        )
        assert err["code"] == -32002, (idx, err)
        assert err["data"]["code"] == "run.leak", (idx, err)

        run_u = AuthoringRun(RunLimits(max_epochs=2, max_forward_passes=50))
        with pytest.raises(RunnerError) as exc_u:
            run_authoring_loop(
                run_u,
                lambda _b: {"action": "stop"},
                lambda _s, _b: {},
                brief_kwargs_fn=lambda _r, n=bad_note: {"notes": n},
            )
        assert exc_u.value.code == "run.leak", bad_note

    # M2: primary_bottleneck validation, collection caps (<= 128), and mutually exclusive diag args
    rep_bad_primary = copy.deepcopy(base_rep)
    rep_bad_primary["primary_bottleneck"] = "not_a_real_bottleneck"

    rep_many_metrics = copy.deepcopy(base_rep)
    rep_many_metrics["metrics"] = {f"m{i}": float(i) for i in range(129)}

    rep_many_finding_metrics = copy.deepcopy(base_rep)
    rep_many_finding_metrics["bottlenecks"][0]["metrics"] = {f"m{i}": float(i) for i in range(129)}

    rep_many_affected = copy.deepcopy(base_rep)
    rep_many_affected["bottlenecks"][0]["affected_nodes"] = [f"n{i}" for i in range(129)]

    rep_many_muts = copy.deepcopy(base_rep)
    rep_many_muts["prescribed_mutations"] = [f"mut{i}" for i in range(129)]

    m2_cases: list[dict[str, Any]] = [
        {"spec": bert_json, "bottleneck_report": rep_bad_primary},
        {"spec": bert_json, "bottleneck_report": rep_many_metrics},
        {"spec": bert_json, "bottleneck_report": rep_many_finding_metrics},
        {"spec": bert_json, "bottleneck_report": rep_many_affected},
        {"spec": bert_json, "bottleneck_report": rep_many_muts},
        # Mutually exclusive diagnostic params alongside bottleneck_report MUST NOT be ignored!
        {
            "spec": bert_json,
            "bottleneck_report": base_rep,
            "activations": [[1.0] for _ in range(4097)],
        },
        {
            "spec": bert_json,
            "bottleneck_report": base_rep,
            "features": [[1.0, 2.0]],
            "residuals": [0.5],
        },
        {
            "spec": bert_json,
            "bottleneck_report": base_rep,
            "ssm_eigenvalues": [-1.0],
        },
        {
            "spec": bert_json,
            "bottleneck_report": base_rep,
            "layer_importances": [{"node_id": "n0", "importance_per_flop": 0.1}],
        },
    ]
    for idx, m2_args in enumerate(m2_cases, start=880):
        err = _call_err("arah_propose_architecture_mutations", m2_args, idx)
        assert err["code"] == -32602, (idx, err)
        assert err["data"]["code"] == "src.mcp_invalid_params", (idx, err)

    # Valid primary_bottleneck == "none" is accepted cleanly
    rep_none = copy.deepcopy(base_rep)
    rep_none["bottlenecks"] = []
    rep_none["primary_bottleneck"] = "none"
    rep_none["prescribed_mutations"] = []
    ok_none = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 899,
            "method": "tools/call",
            "params": {
                "name": "arah_propose_architecture_mutations",
                "arguments": {"spec": bert_json, "bottleneck_report": rep_none},
            },
        }
    )
    assert "result" in ok_none, ok_none
    assert ok_none["result"]["structuredContent"]["primary_bottleneck"] == "none"
