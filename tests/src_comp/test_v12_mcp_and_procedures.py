"""Tests for expanded ProcedureLibrary recipes and sandboxed MCP tools."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from arah.src_comp.mcp_server import ArahMCPServer
from arah.src_comp.procedures import ProcedureLibrary


def test_default_library_contains_all_v12_procedures_and_correlated_compute_guardrail() -> None:
    lib = ProcedureLibrary.default_library()
    assert len(lib) == 24

    positives = [p for p in lib.procedures if not p.is_negative_guardrail]
    guardrails = [p for p in lib.procedures if p.is_negative_guardrail]
    assert len(positives) == 19
    assert len(guardrails) == 5

    expected_new_positives = {
        "multimodal_to_specialized_excision": (
            "identify_modality_components",
            "excise_modality",
        ),
        "causal_to_bidirectional_metamorphosis": ("metamorphose_causal_to_bidirectional",),
        "few_pair_platonic_modality_bridge": (
            "select_anchor_labeling_samples",
            "audit_anchor_alignment_ceiling",
            "fit_platonic_bridge",
        ),
        "cross_model_dark_memory_unlock": ("fit_platos_key", "unlock_dark_memories"),
        "domain_shift_prior_anchored_map": ("prior_anchored_map_fit",),
        "inductive_null_space_confounder_centering": ("null_space_confounder_center",),
        "high_dim_ledoit_wolf_shrinkage": ("ledoit_wolf_covariance", "rlda_fit"),
    }
    for pattern, expected_pipe in expected_new_positives.items():
        matched = lib.match({"fault_pattern": pattern})
        assert len(matched) == 1, f"expected 1 positive match for {pattern}, got {matched}"
        assert matched[0].name == pattern
        assert matched[0].edit_pipeline == expected_pipe
        assert matched[0].is_negative_guardrail is False

    # New negative guardrail fires on correlated_model_ensemble alongside positive fusion recipe
    corr_sig = {"fault_pattern": "correlated_model_ensemble"}
    corr_pos = lib.match(corr_sig)
    assert len(corr_pos) == 1
    assert corr_pos[0].edit_pipeline == ("optimal_correlated_fusion",)

    corr_guards = lib.matched_guardrails(corr_sig)
    assert len(corr_guards) == 1
    assert corr_guards[0].name == "block_redundant_correlated_compute"
    assert corr_guards[0].is_negative_guardrail is True
    assert corr_guards[0].guardrail_reason is not None
    assert "plan_next_experiment" in corr_guards[0].guardrail_reason

    # Canonical JSON round-trip preserves all 24 procedures cleanly with allow_nan=False
    payload = lib.to_json()
    assert json.dumps(payload, allow_nan=False)
    reloaded = ProcedureLibrary.from_json(payload)
    assert reloaded.to_json() == payload
    assert len(reloaded) == 24


def test_mcp_six_new_sandboxed_tools_end_to_end_via_call_tool() -> None:
    server = ArahMCPServer(procedure_library=ProcedureLibrary.default_library())
    tool_names = [t["name"] for t in server.list_tools()]
    assert len(tool_names) == 36
    for expected in (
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
    ):
        assert expected in tool_names

    def _ok(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        env = server.call_tool(name, arguments)
        assert json.dumps(env, allow_nan=False)
        assert env["ok"] is True, f"{name} failed: {env}"
        assert env["tool"] == name
        return env["result"]

    # 25. arah_identify_modality_components (both dict and list metadata + router_stats)
    inv = _ok(
        "arah_identify_modality_components",
        {
            "tensors": {
                "model.embed_tokens.weight": {"shape": [100, 16], "numel": 1600},
                "vision_tower.patch_embed.weight": {"shape": [16, 3, 4, 4], "nbytes": 3072},
                "mm_projector.weight": [[16, 16], 1024],
                "model.layers.0.moe.experts.0.w1.weight": {"shape": [16, 16], "nbytes": 1024},
                "model.layers.0.moe.experts.1.w1.weight": {"shape": [16, 16], "nbytes": 1024},
            },
            "target_modality": "text",
            "router_stats": {
                "model.layers.0.moe": {
                    "text": [95.0, 1.0],
                    "vision": [5.0, 99.0],
                }
            },
        },
    )
    assert inv["target_modality"] == "text"
    assert "vision_tower.patch_embed.weight" in inv["recommended_drop_names"]
    assert "mm_projector.weight" in inv["recommended_drop_names"]
    assert inv["recommended_drop_experts"]["model.layers.0.moe"] == [1]

    # 26. arah_fit_platos_key
    rng = np.random.default_rng(42)
    q_mat, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    x_keys = rng.normal(size=(24, 6))
    y_keys = 2.0 * (x_keys @ q_mat) + 0.5
    pk = _ok(
        "arah_fit_platos_key",
        {
            "donor_keys": x_keys.tolist(),
            "target_keys": y_keys.tolist(),
            "scale_mode": "rms_ratio",
            "include_matrices": True,
        },
    )
    assert pk["fit_r2"] > 0.999
    assert pk["global_scale"] == pytest.approx(2.0, rel=1e-6)
    assert pk["orthogonality_defect"] < 1e-12
    assert pk["anchor_ceiling"]["predictable_signal_fraction"] > 0.99
    assert len(pk["rotation"]) == 6

    # 27. arah_fit_platonic_bridge (with active anchor labeling selection)
    br = _ok(
        "arah_fit_platonic_bridge",
        {
            "donor_anchors": x_keys[:16].tolist(),
            "target_anchors": y_keys[:16].tolist(),
            "mode": "auto",
            "n_folds": 4,
            "unlabeled_anchors": x_keys[16:].tolist(),
            "active_budget_k": 3,
            "active_strategy": "farthest_first",
        },
    )
    assert br["selected_mode"] in ("orthogonal", "polar_linear")
    assert br["fit_r2"] > 0.99
    assert br["active_anchor_selection"] is not None
    assert len(br["active_anchor_selection"]["selected_indices"]) == 3

    # 28. arah_realtime_anytime_schedule
    sched = _ok(
        "arah_realtime_anytime_schedule",
        {
            "tick_period_ms": 10.0,
            "sensor_latency_ms": 1.0,
            "actuator_latency_ms": 0.5,
            "stage_compute_ms": {"vision": 3.5, "bridge": 0.5, "lqr": 0.2, "pocs": 0.3},
            "episode_budget_ms": 15.0,
            "score_lipschitz_L": 0.4,
            "score_clamp_min": -1.0,
            "score_clamp_max": 1.0,
        },
    )
    assert sched["lag_sandwich_holds"] is True
    assert sched["deadline_met"] is True
    assert sched["zilberstein_optimality_holds"] is True
    assert sched["lipschitz_stability_holds"] is True
    assert sched["tick_periods_required"] == 1

    # 29. arah_quantization_argmax_margin
    marg = _ok(
        "arah_quantization_argmax_margin",
        {
            "logits": [[4.0, 2.0, 0.5], [1.5, 1.4, 0.0]],
            "max_logit_error_inf": 0.2,
            "quant_step": 0.4,
            "reference_logits": [[3.9, 2.1, 0.5], [1.4, 1.5, 0.0]],
        },
    )
    assert marg["n_certified"] == 1
    assert marg["n_at_risk"] == 1
    assert marg["at_risk_indices"] == [1]
    assert marg["empirical_flip_count"] == 1
    assert marg["bound_respected"] is True

    # 30. arah_audit_compressed_sensing_nsp
    angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0])
    etf = np.vstack([np.cos(angles), np.sin(angles)])
    nsp = _ok(
        "arah_audit_compressed_sensing_nsp",
        {
            "dictionary": etf.tolist(),
            "sparsity_k": 1,
            "signal": [1.0, 0.0, 0.0],
        },
    )
    assert nsp["mutual_coherence"] == pytest.approx(0.5, abs=1e-12)
    assert nsp["welch_bound"] == pytest.approx(0.5, abs=1e-12)
    assert nsp["nsp_certified"] is True
    assert nsp["max_certified_sparsity_k"] == 1
    assert nsp["tail_contraction_verified"] is True


def test_mcp_new_tools_reject_malformed_nonfinite_missing_and_dos_caps_cleanly() -> None:
    """Every new MCP tool must return structured ok=False JSON with zero raw crashes."""
    server = ArahMCPServer(
        procedure_library=ProcedureLibrary.default_library(),
        max_request_bytes=16 * 1024 * 1024,
    )

    def _expect_fail(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        env = server.call_tool(name, arguments)
        assert json.dumps(env, allow_nan=False)
        assert env["ok"] is False, f"expected {name} to reject {arguments!r:.120}, got {env}"
        assert isinstance(env["error"], dict)
        assert "code" in env["error"]
        assert "message" in env["error"]
        return env

    # Missing required params, unknown params, and non-finite inputs across all 6 new tools
    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("arah_identify_modality_components", {}),
        ("arah_identify_modality_components", {"tensors": {}, "bogus": 1}),
        ("arah_identify_modality_components", {"tensors": {"a": {"shape": [2], "bad": 1}}}),
        (
            "arah_identify_modality_components",
            {"tensors": {f"t{i}": [[1], 4] for i in range(50_001)}},
        ),
        ("arah_fit_platos_key", {"donor_keys": [[1.0, 2.0]]}),
        (
            "arah_fit_platos_key",
            {
                "donor_keys": [[float("nan"), 1.0], [1.0, 2.0]],
                "target_keys": [[1.0, 2.0], [3.0, 4.0]],
            },
        ),
        (
            "arah_fit_platos_key",
            {
                "donor_keys": [[0.0] * 513, [1.0] * 513],
                "target_keys": [[0.0] * 513, [1.0] * 513],
            },
        ),
        ("arah_fit_platonic_bridge", {"donor_anchors": [[1.0, 2.0]]}),
        (
            "arah_fit_platonic_bridge",
            {
                "donor_anchors": [[1.0, 2.0], [3.0, 4.0]],
                "target_anchors": [[1.0, 2.0], [3.0, 4.0]],
                "unlabeled_anchors": [[1.0, 2.0]],  # missing active_budget_k
            },
        ),
        (
            "arah_fit_platonic_bridge",
            {
                "donor_anchors": [[1.0, 2.0], [3.0, 4.0]],
                "target_anchors": [[1.0, 2.0], [3.0, 4.0]],
                "n_folds": 21,  # exceeds cap of 20
            },
        ),
        ("arah_realtime_anytime_schedule", {}),
        ("arah_realtime_anytime_schedule", {"tick_period_ms": float("inf")}),
        ("arah_realtime_anytime_schedule", {"tick_period_ms": -5.0}),
        (
            "arah_realtime_anytime_schedule",
            {
                "tick_period_ms": 10.0,
                "stage_compute_ms": {f"s{i}": 0.01 for i in range(257)},
            },
        ),
        (
            "arah_realtime_anytime_schedule",
            {
                "tick_period_ms": 10.0,
                "anytime_quality_curve": [[float(i), float(i) / 3000.0] for i in range(2049)],
            },
        ),
        ("arah_quantization_argmax_margin", {}),
        ("arah_quantization_argmax_margin", {"logits": [[1.0, 2.0]]}),
        (
            "arah_quantization_argmax_margin",
            {"logits": [[1.0, float("nan")]], "max_logit_error_inf": 0.1},
        ),
        (
            "arah_quantization_argmax_margin",
            {"logits": [[0.0] * 1025], "max_logit_error_inf": 0.1},
        ),
        (
            "arah_quantization_argmax_margin",
            {"logits": [[1.0, 0.0]] * 4097, "max_logit_error_inf": 0.1},
        ),
        ("arah_audit_compressed_sensing_nsp", {"dictionary": [[1.0, 0.0]]}),
        (
            "arah_audit_compressed_sensing_nsp",
            {"dictionary": [[1.0, float("inf")]], "sparsity_k": 1},
        ),
        (
            "arah_audit_compressed_sensing_nsp",
            {"dictionary": [[0.0] * 1025], "sparsity_k": 1},
        ),
        (
            "arah_audit_compressed_sensing_nsp",
            {"dictionary": [[1.0, 0.0]] * 513, "sparsity_k": 1},
        ),
    ]
    for tool_name, bad_args in bad_cases:
        _expect_fail(tool_name, bad_args)

    # Lone surrogate tool name and unknown tool handled without crashing
    env_surr = server.call_tool("bad\ud800tool", {})
    assert env_surr["ok"] is False
    assert json.dumps(env_surr, allow_nan=False)

    # Boundary float64 safety ratio overflow succeeds cleanly via MCP with valid JSON
    env_edge = server.call_tool(
        "arah_quantization_argmax_margin",
        {"logits": [sys.float_info.max, 0.0], "max_logit_error_inf": 0.5 * (1.0 - 1e-15)},
    )
    assert env_edge["ok"] is True
    assert env_edge["result"]["min_safety_ratio"] is None
    assert json.dumps(env_edge, allow_nan=False)

    # bytes_per_elem is strictly validated even when nbytes is also supplied
    for bad_bpe in (True, False, 0, -1, "4", 1.5, 32):
        env_bpe = _expect_fail(
            "arah_identify_modality_components",
            {"tensors": {"w": {"shape": [4], "nbytes": 16, "bytes_per_elem": bad_bpe}}},
        )
        assert env_bpe["error"]["data"]["code"] == "src.mcp_invalid_params"

    env_bpe_ok = server.call_tool(
        "arah_identify_modality_components",
        {"tensors": {"w": {"shape": [4], "nbytes": 16, "bytes_per_elem": 4}}},
    )
    assert env_bpe_ok["ok"] is True

    # Ragged scalar/list mixes and nested >= 3-D arrays rejected upfront as mcp_invalid_params
    ragged_and_nested: list[tuple[str, dict[str, Any]]] = [
        (
            "arah_quantization_argmax_margin",
            {"logits": [1.0, [1.0] * 128], "max_logit_error_inf": 0.1},
        ),
        (
            "arah_quantization_argmax_margin",
            {"logits": [[1.0, 2.0], 3.0], "max_logit_error_inf": 0.1},
        ),
        (
            "arah_quantization_argmax_margin",
            {"logits": [[1.0, 2.0], [3.0]], "max_logit_error_inf": 0.1},
        ),
        (
            "arah_quantization_argmax_margin",
            {"logits": [[[1.0] * 128]], "max_logit_error_inf": 0.1},
        ),
        (
            "arah_quantization_argmax_margin",
            {
                "logits": [1.0, 2.0],
                "max_logit_error_inf": 0.1,
                "reference_logits": [1.0, [1.0] * 128],
            },
        ),
        (
            "arah_quantization_argmax_margin",
            {
                "logits": [1.0, 2.0],
                "max_logit_error_inf": 0.1,
                "reference_logits": [[[1.0] * 128]],
            },
        ),
        (
            "arah_audit_compressed_sensing_nsp",
            {"dictionary": [[1.0, 0.0], [0.0, 1.0]], "sparsity_k": 1, "signal": [1.0, [1.0] * 128]},
        ),
        (
            "arah_audit_compressed_sensing_nsp",
            {"dictionary": [[1.0, 0.0], [0.0, 1.0]], "sparsity_k": 1, "signal": [[[1.0] * 128]]},
        ),
        (
            "arah_audit_compressed_sensing_nsp",
            {"dictionary": [[[1.0] * 128]], "sparsity_k": 1},
        ),
        (
            "arah_audit_compressed_sensing_nsp",
            {"dictionary": [1.0, [1.0] * 128], "sparsity_k": 1},
        ),
    ]
    for tool_name, bad_args in ragged_and_nested:
        env_rn = _expect_fail(tool_name, bad_args)
        assert env_rn["error"]["data"]["code"] == "src.mcp_invalid_params"


def test_off_posix_and_pure_numpy_isolation_for_new_modules() -> None:
    """Subprocess check under sys.modules['fcntl']=None + AST zero-scipy/torch/store hygiene."""
    import ast

    src_root = Path(__file__).resolve().parents[2] / "src"

    # 1. AST check: zero top-level scipy/torch/fcntl/arah.store in pure modules
    pure_paths = (
        src_root / "arah" / "tgt" / "schedule.py",
        src_root / "arah" / "xfer" / "geometry.py",
        src_root / "arah" / "src_comp" / "procedures.py",
        src_root / "arah" / "src_comp" / "mcp_server.py",
    )
    for path in pure_paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("scipy", "torch", "fcntl", "arah.store"), (
                        f"{path.name} eagerly imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                is_forbidden = mod in ("scipy", "torch", "fcntl", "arah.store") or mod.startswith(
                    ("scipy.", "torch.", "arah.store.")
                )
                assert not is_forbidden, f"{path.name} eagerly imports from {mod}"

    # compress/error.py must also never import scipy, fcntl, or arah.store
    err_tree = ast.parse((src_root / "arah" / "compress" / "error.py").read_text(encoding="utf-8"))
    for node in ast.walk(err_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in ("scipy", "fcntl", "arah.store")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            is_forbidden = mod in ("scipy", "fcntl", "arah.store") or mod.startswith(
                ("scipy.", "arah.store.")
            )
            assert not is_forbidden

    # 2. Subprocess check with fcntl=None verifying all new tools execute cleanly off-POSIX
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(src_root)!r})\n"
        "sys.modules['fcntl'] = None\n"
        "from arah.tgt.schedule import realtime_anytime_schedule\n"
        "from arah.xfer.geometry import audit_compressed_sensing_nsp\n"
        "from arah.src_comp.procedures import ProcedureLibrary\n"
        "from arah.src_comp.mcp_server import ArahMCPServer\n"
        "for forbidden in ('scipy', 'arah.store', 'arah.store.repo'):\n"
        "    assert forbidden not in sys.modules, f'eagerly imported {forbidden}'\n"
        "assert sys.modules.get('fcntl') is None\n"
        "rep = realtime_anytime_schedule(\n"
        "    10.0, sensor_latency_ms=1.0, stage_compute_ms={'a': 2.0}\n"
        ")\n"
        "assert json.dumps(rep.to_json(), allow_nan=False)\n"
        "cert = audit_compressed_sensing_nsp([[1.0, 0.0], [0.0, 1.0]], sparsity_k=2)\n"
        "assert json.dumps(cert.to_json(), allow_nan=False)\n"
        "srv = ArahMCPServer(procedure_library=ProcedureLibrary.default_library())\n"
        "assert len(srv.list_tools()) == 36\n"
        "r = srv.call_tool('arah_realtime_anytime_schedule', {'tick_period_ms': 5.0})\n"
        "assert r['ok'] is True\n"
        "r2 = srv.call_tool('arah_audit_compressed_sensing_nsp', "
        "{'dictionary': [[1.0, 0.0], [0.0, 1.0]], 'sparsity_k': 1})\n"
        "assert r2['ok'] is True\n"
        "r3 = srv.call_tool('arah_identify_modality_components', "
        "{'tensors': {'vision_tower.w': {'shape': [2, 2], 'numel': 4}}})\n"
        "assert r3['ok'] is True\n"
        "r4 = srv.call_tool('arah_fit_platos_key', "
        "{'donor_keys': [[1.0, 0.0], [0.0, 1.0]], 'target_keys': [[0.0, 1.0], [1.0, 0.0]]})\n"
        "assert r4['ok'] is True\n"
        "r5 = srv.call_tool('arah_fit_platonic_bridge', "
        "{'donor_anchors': [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], "
        "'target_anchors': [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], 'n_folds': 2})\n"
        "assert r5['ok'] is True\n"
        "r6 = srv.call_tool('arah_quantization_argmax_margin', "
        "{'logits': [[3.0, 1.0], [2.0, 0.5]], 'max_logit_error_inf': 0.2})\n"
        "assert r6['ok'] is True\n"
        "r7 = srv.call_tool('arah_markov_mixing_diagnostic', "
        "{'transition_matrix': [[0.7, 0.3], [0.4, 0.6]], 'lazy': True})\n"
        "assert r7['ok'] is True\n"
        "r8 = srv.call_tool('arah_ledoit_wolf_covariance', "
        "{'x': [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]})\n"
        "assert r8['ok'] is True\n"
        "r9 = srv.call_tool('arah_prior_anchored_map_fit', "
        "{'x': [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], 'y': [0, 1, 0, 1]})\n"
        "assert r9['ok'] is True\n"
        "r10 = srv.call_tool('arah_plan_next_experiment', "
        "{'baseline_errors': {'b0': [1.0, -1.0, 1.0, -1.0]}, "
        "'candidates': [{'name': 'c0', 'hardware_tier': 'cpu', 'estimated_cost_usd': 0.1, "
        "'estimated_wall_seconds': 1.0, 'pilot_errors': [1.0, 1.0, -1.0, -1.0]}], "
        "'dataset_digest': 'sha256:test'})\n"
        "assert r10['ok'] is True\n"
        "r11 = srv.call_tool('arah_audit_arch_kernel_readiness', "
        "{'preset': 'bert', 'index_bits': 64})\n"
        "assert r11['ok'] is True\n"
        "from arah.arch.shootout import make_bert_encoder_spec\n"
        "r12 = srv.call_tool('arah_pebble_memory_schedule', "
        "{'spec': make_bert_encoder_spec(d_model=8, n_layers=1, n_heads=2, d_ff=16).to_json()})\n"
        "assert r12['ok'] is True\n"
        "for forbidden in ('scipy', 'arah.store'):\n"
        "    assert forbidden not in sys.modules, f'loaded {forbidden} during execution'\n"
        "assert sys.modules.get('fcntl') is None\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"


def test_mcp_tools_31_through_36_end_to_end_and_security_caps() -> None:
    """Exercise all 6 integrated v1.2 MCP tools (31-36): valid paths, edge cases, and DoS caps."""
    from arah.arch.shootout import make_bert_encoder_spec

    server = ArahMCPServer(
        procedure_library=ProcedureLibrary.default_library(),
        max_request_bytes=16 * 1024 * 1024,
    )
    assert len(server.list_tools()) == 36

    def _ok(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        env = server.call_tool(name, arguments)
        assert json.dumps(env, allow_nan=False)
        assert env["ok"] is True, f"{name} failed: {env}"
        return env["result"]

    def _fail(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        env = server.call_tool(name, arguments)
        assert json.dumps(env, allow_nan=False)
        assert env["ok"] is False, f"expected {name} to fail on {arguments!r:.120}, got {env}"
        assert env["error"]["code"] != -32603, f"internal error on {name}: {env}"
        return env

    # 31. arah_pebble_memory_schedule (with and without cut_nodes)
    bert = make_bert_encoder_spec(d_model=16, n_layers=1, n_heads=2, d_ff=32)
    peb = _ok(
        "arah_pebble_memory_schedule",
        {
            "spec": bert.to_json(),
            "bytes_per_element": 2,
            "seq_len": 32,
            "batch_size": 2,
            "cut_nodes": ["l0_ffn"],
            "include_graph": True,
        },
    )
    assert peb["peak_memory_floor_holds"] is True
    assert peb["peak_live_bytes"] > 0
    assert peb["n_slots"] >= 1
    assert peb["n_morphisms"] >= 1
    assert peb["cut_glue"] is not None
    assert peb["cut_glue"]["congruence_valid"] is True
    assert peb["taped_graph"]["name"] == bert.name

    # 32. arah_markov_mixing_diagnostic (reversible + lazy + reducible)
    mk = _ok(
        "arah_markov_mixing_diagnostic",
        {
            "transition_matrix": [[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]],
            "eps": 0.01,
            "lazy": True,
        },
    )
    assert mk["is_reversible"] is True
    assert mk["lazy_applied"] is True
    assert mk["cheeger_sandwich_holds"] is True
    assert mk["spectral_gap"] > 0.0

    mk_red = _ok("arah_markov_mixing_diagnostic", {"transition_matrix": [[1.0, 0.0], [0.0, 1.0]]})
    assert mk_red["spectral_gap"] == 0.0
    assert mk_red["relaxation_time"] is None

    # 33. arah_plan_next_experiment (rejects linearly redundant candidate, approves orthogonal)
    rng = np.random.default_rng(123)
    e0 = rng.normal(size=64)
    e1 = rng.normal(size=64)
    e_redundant = 0.6 * e0 + 0.4 * e1
    e_orth = rng.normal(size=64)
    plan = _ok(
        "arah_plan_next_experiment",
        {
            "baseline_errors": {"s0": e0.tolist(), "s1": e1.tolist()},
            "candidates": [
                {
                    "name": "redundant_pod",
                    "hardware_tier": "remote_pod",
                    "estimated_cost_usd": 50.0,
                    "estimated_wall_seconds": 3600.0,
                    "pilot_errors": e_redundant.tolist(),
                    "stream_family": "llm",
                },
                {
                    "name": "orthogonal_cpu",
                    "hardware_tier": "cpu",
                    "estimated_cost_usd": 0.25,
                    "estimated_wall_seconds": 5.0,
                    "pilot_errors": e_orth.tolist(),
                    "stream_family": "symbolic",
                },
            ],
            "dataset_digest": "sha256:panel-mcp-test",
            "value_per_unit_gain": 200.0,
            "min_independence_ratio": 0.15,
            "min_voi_roi": 1.0,
            "max_budget_usd": 10.0,
        },
    )
    assert plan["selected_candidate"] == "orthogonal_cpu"
    assert plan["preregistration"] is not None
    audits_by_name = {a["candidate_name"]: a for a in plan["audits"]}
    assert audits_by_name["redundant_pod"]["independence_ratio"] < 1e-6
    assert audits_by_name["orthogonal_cpu"]["independence_ratio"] > 0.5

    # 34. arah_ledoit_wolf_covariance (including rank-deficient n < p)
    x_lw = rng.normal(size=(8, 12))
    lw = _ok("arah_ledoit_wolf_covariance", {"x": x_lw.tolist(), "centered": False})
    assert lw["rank_wall_hit"] is True
    assert 0.0 <= lw["shrinkage"] <= 1.0
    assert len(lw["covariance"]) == 12

    # 35. arah_prior_anchored_map_fit (with 1-D prior_logits n>32 & 1-D prior_weights p>32)
    x_pam = np.vstack([rng.normal(loc=1.5, size=(20, 40)), rng.normal(loc=-1.5, size=(20, 40))])
    y_pam = [0] * 20 + [1] * 20
    pam = _ok(
        "arah_prior_anchored_map_fit",
        {
            "x": x_pam.tolist(),
            "y": y_pam,
            "prior_logits": ([1.0] * 20 + [-1.0] * 20),
            "prior_weights": [0.1] + [0.0] * 39,
            "nuisance_cov": np.eye(40).tolist(),
            "lam": 0.5,
            "gamma_nuisance": 0.2,
            "alpha_prior": 0.5,
            "fit_intercept": True,
            "max_iter": 100,
        },
    )
    assert pam["converged"] is True
    assert pam["monotone_objective_verified"] is True
    assert pam["n_cholesky_factorizations"] == 1
    assert pam["train_accuracy"] >= 0.85

    # 36. arah_audit_arch_kernel_readiness (safe preset + unsafe int32/e8m0 disproof + spec)
    kr_safe = _ok(
        "arah_audit_arch_kernel_readiness",
        {
            "preset": "better_bert",
            "target": "rtx_5060_8gb_16gb_ram",
            "batch": [1, 8],
            "seqlen_q": [128, 2048],
            "input_format": "bf16",
            "accum_format": "fp32",
            "output_format": "bf16",
            "tile_shape": [128, 64, 64],
            "index_bits": 64,
            "predicated_tail": True,
        },
    )
    assert kr_safe["ready_for_deployment"] is True
    assert kr_safe["total_violations"] == 0

    kr_unsafe = _ok(
        "arah_audit_arch_kernel_readiness",
        {
            "spec": bert.to_json(),
            "batch": 32,
            "seqlen_q": 524_288,
            "input_format": "fp4_e2m1",
            "accum_format": "fp32",
            "output_format": "fp16",
            "scale_format": "e8m0",
            "index_bits": 32,
            "predicated_tail": False,
        },
    )
    assert kr_unsafe["ready_for_deployment"] is False
    assert kr_unsafe["critical_violations"] >= 1
    assert len(kr_unsafe["counterexamples"]) >= 1

    # Strict validation, DoS caps, non-finite, and ragged rejections across tools 31-36
    too_many_nodes_spec = {
        "name": "huge",
        "modalities": [{"name": "x", "kind": "tabular", "input_dim": 4}],
        "nodes": [
            {
                "node_id": f"n{i}",
                "op": "linear",
                "inputs": ["x" if i == 0 else f"n{i - 1}"],
                "in_dim": 4,
                "out_dim": 4,
            }
            for i in range(257)
        ],
        "output_node": "n256",
    }
    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("arah_pebble_memory_schedule", {}),
        ("arah_pebble_memory_schedule", {"spec": too_many_nodes_spec}),
        (
            "arah_pebble_memory_schedule",
            {"spec": bert.to_json(), "glue_rewire": {"l0_ffn": "tokens"}},
        ),
        ("arah_pebble_memory_schedule", {"spec": bert.to_json(), "bogus": 1}),
        ("arah_markov_mixing_diagnostic", {}),
        ("arah_markov_mixing_diagnostic", {"transition_matrix": [[1.0]]}),
        ("arah_markov_mixing_diagnostic", {"transition_matrix": [[0.5, 0.5, 0.0], [0.5, 0.5]]}),
        (
            "arah_markov_mixing_diagnostic",
            {"transition_matrix": [[0.5, float("nan")], [0.5, 0.5]]},
        ),
        ("arah_markov_mixing_diagnostic", {"transition_matrix": [[-0.1, 1.1], [0.5, 0.5]]}),
        (
            "arah_markov_mixing_diagnostic",
            {"transition_matrix": [[1e308, 1e308], [0.5, 0.5]]},
        ),
        (
            "arah_markov_mixing_diagnostic",
            {"transition_matrix": [[0.5, 0.5], [0.5, 0.5]], "stationary": [1e308, 1e308]},
        ),
        (
            "arah_markov_mixing_diagnostic",
            {"transition_matrix": [[1.0 / 129.0] * 129 for _ in range(129)]},
        ),
        ("arah_plan_next_experiment", {}),
        (
            "arah_plan_next_experiment",
            {
                "baseline_errors": {f"s{i}": [0.1, 0.2] for i in range(33)},
                "candidates": [
                    {
                        "name": "c",
                        "hardware_tier": "cpu",
                        "estimated_cost_usd": 1.0,
                        "estimated_wall_seconds": 1.0,
                    }
                ],
                "dataset_digest": "d",
            },
        ),
        (
            "arah_plan_next_experiment",
            {
                "baseline_errors": {"s0": [0.1] * 4097},
                "candidates": [
                    {
                        "name": "c",
                        "hardware_tier": "cpu",
                        "estimated_cost_usd": 1.0,
                        "estimated_wall_seconds": 1.0,
                    }
                ],
                "dataset_digest": "d",
            },
        ),
        (
            "arah_plan_next_experiment",
            {
                "baseline_errors": {"s0": [0.1, 0.2]},
                "candidates": [
                    {
                        "name": "c",
                        "hardware_tier": "invalid_tier",
                        "estimated_cost_usd": 1.0,
                        "estimated_wall_seconds": 1.0,
                    }
                ],
                "dataset_digest": "d",
            },
        ),
        (
            "arah_plan_next_experiment",
            {
                "baseline_errors": {"s0": [0.1, float("inf")]},
                "candidates": [
                    {
                        "name": "c",
                        "hardware_tier": "cpu",
                        "estimated_cost_usd": 1.0,
                        "estimated_wall_seconds": 1.0,
                    }
                ],
                "dataset_digest": "d",
            },
        ),
        ("arah_ledoit_wolf_covariance", {}),
        ("arah_ledoit_wolf_covariance", {"x": [[1.0, 2.0]]}),
        ("arah_ledoit_wolf_covariance", {"x": [[1.0, 2.0], [3.0]]}),
        ("arah_ledoit_wolf_covariance", {"x": [[1.0, float("nan")], [2.0, 3.0]]}),
        ("arah_ledoit_wolf_covariance", {"x": [[0.0] * 257, [1.0] * 257]}),
        ("arah_prior_anchored_map_fit", {}),
        ("arah_prior_anchored_map_fit", {"x": [[1.0], [2.0]], "y": [True, False]}),
        ("arah_prior_anchored_map_fit", {"x": [[1.0], [2.0]], "y": [0, 0]}),
        ("arah_prior_anchored_map_fit", {"x": [[1.0], [2.0]], "y": [0, 1], "max_iter": 501}),
        (
            "arah_prior_anchored_map_fit",
            {"x": [[1.0, float("nan")], [2.0, 3.0]], "y": [0, 1]},
        ),
        ("arah_prior_anchored_map_fit", {"x": [[0.0] * 129, [1.0] * 129], "y": [0, 1]}),
        (
            "arah_prior_anchored_map_fit",
            {"x": [[1.0], [2.0]], "y": [0, 1], "prior_logits": [0.0] * 2049},
        ),
        (
            "arah_prior_anchored_map_fit",
            {"x": [[1.0], [2.0]], "y": [0, 1], "prior_weights": [0.0] * 129},
        ),
        ("arah_audit_arch_kernel_readiness", {}),
        ("arah_audit_arch_kernel_readiness", {"spec": bert.to_json(), "preset": "bert"}),
        ("arah_audit_arch_kernel_readiness", {"spec": too_many_nodes_spec}),
        ("arah_audit_arch_kernel_readiness", {"preset": "bert", "seqlen_q": [512, 128]}),
        ("arah_audit_arch_kernel_readiness", {"preset": "bert", "tile_shape": [128, 64]}),
        ("arah_audit_arch_kernel_readiness", {"preset": "bert", "index_bits": 16}),
    ]
    for tool_name, bad_args in bad_cases:
        _fail(tool_name, bad_args)

    # Explicit JSON-RPC error code assertions for overflow / cap regressions
    ov_env = server.call_tool(
        "arah_markov_mixing_diagnostic",
        {"transition_matrix": [[0.5, 0.5], [0.5, 0.5]], "stationary": [1e308, 1e308]},
    )
    assert ov_env["ok"] is False
    assert ov_env["error"]["code"] == -32602
    assert ov_env["error"]["data"]["code"] == "src.mcp_invalid_params"

    for cap_args in (
        {"x": [[1.0], [2.0]], "y": [0, 1], "prior_logits": [0.0] * 2049},
        {"x": [[1.0], [2.0]], "y": [0, 1], "prior_weights": [0.0] * 129},
    ):
        cap_env = server.call_tool("arah_prior_anchored_map_fit", cap_args)
        assert cap_env["ok"] is False
        assert cap_env["error"]["code"] == -32602
        assert cap_env["error"]["data"]["code"] == "src.mcp_invalid_params"

    # Multiclass extreme-scale prior_anchored_map_fit probes must never yield -32603
    for extreme_pam in (
        {
            "x": [[1e308], [0.0], [-1e308]],
            "y": [0, 1, 2],
            "prior_weights": [[1e308, 0.0, -1e308]],
            "lam": 1e308,
        },
        {
            "x": [[1e160], [1e160 + 1e150], [1e160 - 1e150]],
            "y": [0, 1, 2],
            "prior_weights": [[1e149, 1e149, -2e149]],
            "lam": 1.0,
            "fit_intercept": True,
        },
        {
            "x": [[1e308, 1e-5], [1e308, 0.0], [1e308, -1e-5]],
            "y": [0, 1, 2],
            "nuisance_cov": [[1.0, 0.9], [0.9, 1.0]],
            "gamma_nuisance": 1e-12,
            "lam": 1e-14,
            "fit_intercept": True,
        },
        {
            "x": [[1.0], [-1.0], [0.5], [-0.5], [0.2], [-0.2]],
            "y": [0, 1, 2, 0, 1, 2],
            "prior_logits": [
                [0.0, 1e305, 0.0],
                [0.0, 0.0, 1e305],
                [1e305, 0.0, 0.0],
                [0.0, 1e305, 0.0],
                [0.0, 0.0, 1e305],
                [1e305, 0.0, 0.0],
            ],
            "lam": 1e-310,
            "fit_intercept": False,
            "max_iter": 10,
        },
        {
            "x": [[1.0, 0.2], [-1.0, 0.3], [0.5, -0.5], [-0.5, 0.1]],
            "y": [0, 1, 0, 1],
            "prior_logits": [1e304, -1e304, 1e304, -1e304],
            "lam": 1e-310,
            "fit_intercept": False,
            "max_iter": 10,
        },
    ):
        ext_env = server.call_tool("arah_prior_anchored_map_fit", extreme_pam)
        assert json.dumps(ext_env, allow_nan=False)
        if not ext_env["ok"]:
            assert ext_env["error"]["code"] != -32603

    # Tiny-scale plan_next_experiment without pilot_errors must compute KL in log-space (no /0)
    tiny_plan = _ok(
        "arah_plan_next_experiment",
        {
            "baseline_errors": {"s0": [1e-100, -1e-100, 1e-100, -1e-100]},
            "candidates": [
                {
                    "name": "c0",
                    "hardware_tier": "cpu",
                    "estimated_cost_usd": 1.0,
                    "estimated_wall_seconds": 1.0,
                    "prior_correlation_with_baseline": 0.0,
                    "expected_error_std": 1e-100,
                }
            ],
            "dataset_digest": "sha256:tiny-scale",
        },
    )
    assert len(tiny_plan["audits"]) == 1
    assert tiny_plan["audits"][0]["independence_ratio"] == pytest.approx(1.0)

    from arah.arch.diagnostics import markov_mixing_diagnostic
    from arah.errors import ArchError

    with pytest.raises(ArchError) as exc_info:
        markov_mixing_diagnostic([[0.5, 0.5], [0.5, 0.5]], stationary=[1e308, 1e308])
    assert exc_info.value.code == "arch.invalid_distribution"
