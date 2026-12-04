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
    assert len(tool_names) == 30
    for expected in (
        "arah_identify_modality_components",
        "arah_fit_platos_key",
        "arah_fit_platonic_bridge",
        "arah_realtime_anytime_schedule",
        "arah_quantization_argmax_margin",
        "arah_audit_compressed_sensing_nsp",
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
        "assert len(srv.list_tools()) == 30\n"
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
