"""Tests for arah.run.brief (EpochBrief, build_epoch_brief, Markdown sanitization & bounds)."""

from __future__ import annotations

import pytest

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import RunnerError
from arah.run.brief import EpochBrief, build_epoch_brief
from arah.run.loop import AuthoringRun, RunLimits


def _sample_run() -> AuthoringRun:
    run = AuthoringRun(RunLimits(max_epochs=8, max_forward_passes=100, max_edits=6, alpha=0.05))
    n = 80
    run.record_epoch(
        edit_family="ridge_fit",
        practice_metric=0.65,
        baseline_gate_scores=[0.2] * n,
        edit_gate_scores=[0.82] * n,
        matched_control_scores={"rand": [0.22] * n},
        forward_passes=12,
        notes="epoch 1",
    )
    run.record_epoch(
        edit_family="null_space_fit",
        practice_metric=0.78,
        baseline_gate_scores=[0.2] * n,
        edit_gate_scores=[0.84] * n,
        matched_control_scores={"rand": [0.21] * n},
        forward_passes=15,
        notes="epoch 2",
    )
    return run


def test_build_epoch_brief_deterministic_and_no_raw_gate_leakage() -> None:
    run = _sample_run()
    brief = build_epoch_brief(
        run,
        top_error_regions=[
            {
                "region": "blocks.0.mlp.w1[0:8, :]",
                "direction": "increase",
                "magnitude": 0.045,
                "counterfactual_preview": "+0.07 practice gain",
            }
        ],
        ulp_fragility_warnings=[
            {"tensor": "blocks.0.mlp.w1", "ulp_margin": 1.5, "severity": "warn"}
        ],
        capacity_diagnosis="ok",
        notes="focus on block 0",
    )
    assert isinstance(brief, EpochBrief)
    assert brief.epoch == 2
    assert brief.search_closed is False
    assert brief.practice_trend == "improving"
    assert brief.remaining_budgets["epochs"] == 6
    assert brief.remaining_budgets["forward_passes"] == 73
    assert brief.remaining_budgets["edits"] == 4
    assert brief.next_action == "edit"
    assert len(brief.edit_family_rankings) == 5

    # Canonical JSON round-trip & determinism
    j1 = canonical_dumps(brief.to_json())
    j2 = canonical_dumps(brief.to_json())
    assert j1 == j2
    decoded = canonical_loads(j1)
    assert "raw_gate_score" not in decoded["coarse_gate_status"]
    assert "0.84" not in j1
    assert "0.82" not in j1

    md1 = brief.to_markdown(max_chars=8000)
    md2 = brief.to_markdown(max_chars=8000)
    assert md1 == md2
    assert len(md1) <= 8000
    assert "0.84" not in md1
    assert "0.82" not in md1
    assert "blocks.0.mlp.w1" in md1
    assert "ridge_fit" in md1


def test_epoch_brief_rejects_raw_gate_keys_while_search_open() -> None:
    for forbidden_key in (
        "raw_gate_score",
        "raw_score",
        "mean_gate_score",
        "gate_scores",
        "item_scores",
    ):
        with pytest.raises(RunnerError) as exc:
            EpochBrief(
                epoch=1,
                pathway="no-training-observed",
                search_closed=False,
                remaining_budgets={"epochs": 5, "forward_passes": 100},
                practice_curve=(0.5,),
                practice_trend="insufficient_data",
                coarse_gate_status={"last_decision": "pass", forbidden_key: 0.91},
            )
        assert exc.value.code == "run.leak"


def test_markdown_sanitization_blocks_injection_and_bidi_controls() -> None:
    malicious = (
        "w1|INJECTED|\n## Fake Heading\r\n<script>alert(1)</script>"
        "\u202ereversed\u2066iso\x00\x1b[31m`code`[link](http://evil)"
    )
    brief = EpochBrief(
        epoch=3,
        pathway="no-training-observed",
        search_closed=False,
        remaining_budgets={
            "epochs": 5,
            "forward_passes": 50,
            "edits": 3,
            "online_alpha_wealth": 0.04,
        },
        practice_curve=(0.4, 0.5, 0.6),
        practice_trend="improving",
        coarse_gate_status={"last_decision": "pass", "last_bucket": "above_threshold"},
        top_error_regions=(
            {
                "region": malicious,
                "direction": "up|down\nnow",
                "magnitude": 0.12,
                "counterfactual_preview": malicious,
            },
        ),
        ulp_fragility_warnings=({"tensor": malicious, "detail": "sub-ULP\x07\u202ealert"},),
        capacity_diagnosis=malicious,
        next_action="acquire",
        next_action_reason=malicious,
        edit_family_rankings=((malicious, 0.7), ("polish", 0.3)),
        notes=malicious,
    )
    md = brief.to_markdown(max_chars=8000)

    # Zero bidi overrides, zero NUL/ESC/BEL controls, zero raw HTML tags
    for bad_ch in ("\u202e", "\u2066", "\x00", "\x1b", "\x07", "\r"):
        assert bad_ch not in md
    assert "<script>" not in md
    assert "## Fake Heading" not in md

    # Every Markdown table row must stay on one line with uniform unescaped pipe count
    lines = md.splitlines()
    in_table = False
    expected_cols: int | None = None
    for line in lines:
        if line.startswith("| "):
            # Count unescaped pipes
            unescaped = 0
            i = 0
            while i < len(line):
                if line[i] == "\\" and i + 1 < len(line):
                    i += 2
                    continue
                if line[i] == "|":
                    unescaped += 1
                i += 1
            if not in_table:
                in_table = True
                expected_cols = unescaped
            else:
                assert unescaped == expected_cols, f"broken table row: {line!r}"
        else:
            in_table = False
            expected_cols = None


@pytest.mark.parametrize("max_chars", [8000, 500, 180, 60, 20, 10, 1])
def test_markdown_strict_max_chars_bound(max_chars: int) -> None:
    run = _sample_run()
    brief = build_epoch_brief(
        run,
        top_error_regions=[
            {
                "region": f"layer_{i}.weight",
                "direction": "increase",
                "magnitude": 0.01 * (i + 1),
                "counterfactual_preview": f"expected +{0.01 * (i + 1):.2f} gain",
            }
            for i in range(20)
        ],
        ulp_fragility_warnings=[f"warning-{i}-" + ("x" * 60) for i in range(15)],
        notes="long note " * 100,
    )
    md = brief.to_markdown(max_chars=max_chars)
    assert len(md) <= max_chars


@pytest.mark.parametrize("bad_max", [0, -1, True, False, 10.5, float("nan"), "100"])
def test_markdown_rejects_invalid_max_chars(bad_max: object) -> None:
    run = _sample_run()
    brief = build_epoch_brief(run)
    with pytest.raises(RunnerError):
        brief.to_markdown(max_chars=bad_max)  # type: ignore[arg-type]


def test_brief_active_branch_and_validation() -> None:
    run = _sample_run()
    run.begin_exploratory_branch("exp/two-step")
    brief = build_epoch_brief(run)
    assert brief.active_branch == "exp/two-step"
    assert brief.next_action == "explore_branch"
    assert "Active branch: exp/two-step" in brief.to_markdown()

    with pytest.raises(RunnerError):
        EpochBrief(
            epoch=1,
            pathway="no-training-observed",
            search_closed=False,
            remaining_budgets={"epochs": True},  # type: ignore[dict-item]
            practice_curve=(0.5,),
            practice_trend="flat",
            coarse_gate_status={},
        )
    with pytest.raises(RunnerError):
        EpochBrief(
            epoch=1,
            pathway="no-training-observed",
            search_closed=False,
            remaining_budgets={"epochs": 3},
            practice_curve=(float("nan"),),
            practice_trend="flat",
            coarse_gate_status={},
        )


@pytest.mark.parametrize(
    "forbidden_key",
    [
        "gate_score",
        "gate_scores",
        "raw_gate_score",
        "raw_gate_scores",
        "gate_delta",
        "gate_deltas",
        "raw_gate_delta",
        "raw_gate_deltas",
        "per_item_gate_scores",
        "per_item_gate_deltas",
        "mean_gain_over_baseline",
        "control_mean_gains",
        "marginal_gain_over_inference_only",
        "marginal_gain_over_mechanical",
        "  Raw_Gate_Score \t",
        "  GATE_DELTA  ",
        "Mean_Gain_Over_Baseline",
    ],
)
def test_epoch_brief_recursive_case_whitespace_raw_gate_leak_guard(forbidden_key: str) -> None:
    base_kwargs = {
        "epoch": 1,
        "pathway": "no-training-observed",
        "search_closed": False,
        "remaining_budgets": {"epochs": 5, "forward_passes": 100},
        "practice_curve": (0.5,),
        "practice_trend": "insufficient_data",
    }

    # Nested mapping & list inside coarse_gate_status
    with pytest.raises(RunnerError) as exc_gate:
        EpochBrief(
            **base_kwargs,  # type: ignore[arg-type]
            coarse_gate_status={"last_decision": "pass", "details": [{forbidden_key: 0.91}]},
        )
    assert exc_gate.value.code == "run.leak"

    # Nested inside top_error_regions
    with pytest.raises(RunnerError) as exc_reg:
        EpochBrief(
            **base_kwargs,  # type: ignore[arg-type]
            coarse_gate_status={"last_decision": "pass"},
            top_error_regions=({"region": "r0", "nested": {forbidden_key: [0.1, 0.2]}},),
        )
    assert exc_reg.value.code == "run.leak"

    # Nested inside ulp_fragility_warnings
    with pytest.raises(RunnerError) as exc_warn:
        EpochBrief(
            **base_kwargs,  # type: ignore[arg-type]
            coarse_gate_status={"last_decision": "pass"},
            ulp_fragility_warnings=({"tensor": "w1", "meta": [{"inner": {forbidden_key: 0.4}}]},),
        )
    assert exc_warn.value.code == "run.leak"


def test_epoch_brief_allows_raw_gate_keys_after_search_closed() -> None:
    brief = EpochBrief(
        epoch=1,
        pathway="no-training-observed",
        search_closed=True,
        remaining_budgets={"epochs": 0},
        practice_curve=(0.5,),
        practice_trend="insufficient_data",
        coarse_gate_status={"last_decision": "pass", "mean_gain_over_baseline": 0.42},
        top_error_regions=({"region": "r0", "gate_delta": 0.1},),
        ulp_fragility_warnings=({"tensor": "w1", "raw_gate_scores": [0.9]},),
    )
    assert brief.search_closed is True


def test_build_epoch_brief_validation_and_deterministic_nested_dict_order() -> None:
    run = _sample_run()

    # Reject str/bytes/non-Sequence ulp_fragility_warnings and top_error_regions
    for bad_seq in ("single-string-warning", b"bytes-warning", 123, {"detail": "not-a-seq"}):
        with pytest.raises(RunnerError):
            build_epoch_brief(run, ulp_fragility_warnings=bad_seq)  # type: ignore[arg-type]
        with pytest.raises(RunnerError):
            build_epoch_brief(run, top_error_regions=bad_seq)  # type: ignore[arg-type]

    # Reject non-ActionRecommendation recommendation
    for bad_rec in ("stop", {"action": "stop"}, object()):
        with pytest.raises(RunnerError):
            build_epoch_brief(run, recommendation=bad_rec)  # type: ignore[arg-type]

    # Reject nested raw gate leak via build_epoch_brief while search is open
    with pytest.raises(RunnerError) as exc_leak:
        build_epoch_brief(
            run,
            ulp_fragility_warnings=[{"tensor": "w1", "nested": {"  Gate_Score ": 0.88}}],
        )
    assert exc_leak.value.code == "run.leak"

    # Deterministic Markdown regardless of nested dict insertion order
    brief_a = EpochBrief(
        epoch=2,
        pathway="no-training-observed",
        search_closed=False,
        remaining_budgets={"forward_passes": 50, "epochs": 4},
        practice_curve=(0.5, 0.7),
        practice_trend="improving",
        coarse_gate_status={"meta": {"z": 1, "a": 2}, "last_decision": "pass"},
        top_error_regions=(
            {
                "region": "r0",
                "direction": "up",
                "magnitude": 0.2,
                "counterfactual_preview": {"b": 2, "a": 1},
            },
        ),
        ulp_fragility_warnings=({"tensor": "w1", "extra": {"k2": 2, "k1": 1}},),
    )
    brief_b = EpochBrief(
        epoch=2,
        pathway="no-training-observed",
        search_closed=False,
        remaining_budgets={"epochs": 4, "forward_passes": 50},
        practice_curve=(0.5, 0.7),
        practice_trend="improving",
        coarse_gate_status={"last_decision": "pass", "meta": {"a": 2, "z": 1}},
        top_error_regions=(
            {
                "counterfactual_preview": {"a": 1, "b": 2},
                "magnitude": 0.2,
                "direction": "up",
                "region": "r0",
            },
        ),
        ulp_fragility_warnings=({"extra": {"k1": 1, "k2": 2}, "tensor": "w1"},),
    )
    assert brief_a.to_markdown() == brief_b.to_markdown()
    assert canonical_dumps(brief_a.to_json()) == canonical_dumps(brief_b.to_json())


def test_epoch_brief_failure_and_arch_bottleneck_summaries_compat_and_leak_guard() -> None:
    import numpy as np

    from arah.arch.diagnostics import diagnose_architecture_bottlenecks
    from arah.arch.shootout import make_bert_encoder_spec
    from arah.fb.failure_analysis import analyze_failures

    run = _sample_run()

    # 1. v1 to_json() backwards compatibility: omitted when None
    base_brief = build_epoch_brief(run)
    base_json = base_brief.to_json()
    assert "failure_summary" not in base_json
    assert "architecture_bottleneck_summary" not in base_json
    assert base_brief.render_prompt() == base_brief.to_markdown()

    # 2. Accepts FailureAnalysisReport and ArchitectureBottleneckReport objects cleanly
    fa_rep = analyze_failures(
        np.array([[0.95, 0.05], [0.92, 0.08], [0.90, 0.10], [0.94, 0.06], [0.1, 0.9], [0.1, 0.9]]),
        np.array([1, 1, 1, 0, 1, 1]),
        features=np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]),
    )
    bert = make_bert_encoder_spec(d_model=16, n_layers=1, n_heads=2, d_ff=32)
    arch_rep = diagnose_architecture_bottlenecks(bert)

    enriched = build_epoch_brief(
        run,
        failure_summary=fa_rep,
        architecture_bottleneck_summary=arch_rep,
    )
    assert enriched.failure_summary is not None
    assert "primary_mode=" in enriched.failure_summary
    assert enriched.architecture_bottleneck_summary == arch_rep.brief_summary
    ej = enriched.to_json()
    assert ej["failure_summary"] == enriched.failure_summary
    assert ej["architecture_bottleneck_summary"] == arch_rep.brief_summary

    md = enriched.to_markdown()
    prompt = enriched.render_prompt()
    assert md == prompt
    assert "- Failure summary:" in md
    assert "- Architecture bottlenecks:" in md
    assert "attention_efficiency" in md

    # 3. Also accepts safe strings and mappings
    str_brief = build_epoch_brief(
        run,
        failure_summary="primary_mode=model_fault, levers=rlda_fit",
        architecture_bottleneck_summary={
            "primary_bottleneck": "capacity_rank_starved",
            "prescribed_mutations": ["widen_bottleneck", "insert_solved_residual"],
        },
    )
    assert str_brief.failure_summary == "primary_mode=model_fault, levers=rlda_fit"
    assert str_brief.architecture_bottleneck_summary == (
        "primary=capacity_rank_starved; prescribed=widen_bottleneck,insert_solved_residual"
    )

    # 4. Strict leak screening while search is open (strings, dicts, and reports)
    for field_name, bad_val in (
        ("failure_summary", "leaked raw_gate_scores = 0.95"),
        ("failure_summary", {"primary_mode": "model_fault", "raw_gate_score": 0.91}),
        (
            "failure_summary",
            {"primary_mode": "model_fault", "prescribed_levers": ["holdout score"]},
        ),
        ("architecture_bottleneck_summary", "contains mean-gate-score=0.88"),
        (
            "architecture_bottleneck_summary",
            {"brief_summary": "ok", "nested": {"gate_delta": 0.3}},
        ),
    ):
        with pytest.raises(RunnerError) as exc_lk:
            build_epoch_brief(run, **{field_name: bad_val})
        assert exc_lk.value.code == "run.leak", (field_name, bad_val)

    # 5. Allowed once search is closed
    run.close_search(reason="done")
    closed_brief = build_epoch_brief(
        run,
        failure_summary="post-hoc raw_gate_score=0.91",
        architecture_bottleneck_summary="post-hoc gate_delta=0.25",
    )
    assert closed_brief.search_closed is True
    assert closed_brief.failure_summary == "post-hoc raw_gate_score=0.91"
    assert closed_brief.architecture_bottleneck_summary == "post-hoc gate_delta=0.25"


def test_epoch_brief_unicode_leak_screening_summary_bounds_and_strict_coercion() -> None:
    from arah.run.brief import _MAX_DIAGNOSTIC_SUMMARY_CHARS

    run = _sample_run()

    # H4: Unicode Cf/Cc, fullwidth NFKC, and dot/slash separator bypasses MUST be caught
    unicode_bypass_payloads = (
        "r\u200baw_gate_score=0.91",
        "raw_\u200bgate_score=0.91",
        "ra\u00adw_gate_score=0.91",
        "raw\u202e_gate\u202c_score=0.91",
        "raw\x00_gate\x07_score=0.91",
        "\uff52\uff41\uff57_\uff47\uff41\uff54\uff45_\uff53\uff43\uff4f\uff52\uff45=0.91",
        "raw.gate/score=0.91",
        "\uff52\uff41\uff57\u200b.\uff47\uff41\uff54\uff45\u202e/\uff53\uff43\uff4f\uff52\uff45",
        "holdout\u00ad_scores=0.99",
    )
    for payload in unicode_bypass_payloads:
        with pytest.raises(RunnerError) as exc_f:
            build_epoch_brief(run, failure_summary=payload)
        assert exc_f.value.code == "run.leak", payload

        with pytest.raises(RunnerError) as exc_a:
            build_epoch_brief(run, architecture_bottleneck_summary=payload)
        assert exc_a.value.code == "run.leak", payload

    # Unicode-obfuscated mapping key in coarse_gate_status MUST also be rejected
    for bad_key in (
        "r\u200baw_gate_score",
        "ra\u00adw_gate_score",
        "\uff52\uff41\uff57_\uff47\uff41\uff54\uff45_\uff53\uff43\uff4f\uff52\uff45",
        "raw.gate/score",
    ):
        with pytest.raises(RunnerError) as exc_k:
            EpochBrief(
                epoch=1,
                pathway="no-training-observed",
                search_closed=False,
                remaining_budgets={"epochs": 3},
                practice_curve=(0.5,),
                practice_trend="flat",
                coarse_gate_status={"last_decision": "pass", bad_key: 0.9},
            )
        assert exc_k.value.code == "run.leak", bad_key

    # M1: Deterministic per-field character bound (1000 chars) applied AFTER full leak screening
    long_fail = "model_fault detail " * 300
    long_arch = "capacity_rank_starved detail " * 300
    bounded = build_epoch_brief(
        run,
        failure_summary=long_fail,
        architecture_bottleneck_summary=long_arch,
        notes="Active guardrails (AVOID): block_raw_mse_ridge_data_starved_clf",
    )
    assert bounded.failure_summary is not None
    assert bounded.architecture_bottleneck_summary is not None
    assert len(bounded.failure_summary) <= _MAX_DIAGNOSTIC_SUMMARY_CHARS
    assert len(bounded.architecture_bottleneck_summary) <= _MAX_DIAGNOSTIC_SUMMARY_CHARS
    assert bounded.failure_summary.endswith("...(truncated)")
    assert bounded.architecture_bottleneck_summary.endswith("...(truncated)")
    md = bounded.to_markdown(max_chars=8000)
    assert "## Edit-Family Prior Rankings" in md
    assert "Active guardrails" in md

    # Leak beyond index 5000 MUST STILL raise run.leak (never silently truncated away!)
    late_leak = ("safe diagnostic context " * 250) + " raw_gate_score=0.95"
    assert len(late_leak) > 5000
    with pytest.raises(RunnerError) as exc_late:
        build_epoch_brief(run, failure_summary=late_leak)
    assert exc_late.value.code == "run.leak"

    late_unicode_leak = ("safe context " * 450) + " \uff52\uff41\uff57\u200b_gate_score=0.95"
    with pytest.raises(RunnerError) as exc_late_u:
        build_epoch_brief(run, architecture_bottleneck_summary=late_unicode_leak)
    assert exc_late_u.value.code == "run.leak"

    # L1: Strict validation of overall_error_rate, prescribed_levers, and prescribed_mutations
    for bad_rate in (True, False, "0.25", float("nan"), float("inf"), 10**400, [0.1]):
        with pytest.raises(RunnerError) as exc_err:
            build_epoch_brief(
                run,
                failure_summary={"primary_mode": "model_fault", "overall_error_rate": bad_rate},
            )
        assert exc_err.value.code == "run.brief_invalid", bad_rate

    for bad_seq in ("rlda_fit", b"rlda_fit", bytearray(b"rlda"), 123, {"a": 1}):
        with pytest.raises(RunnerError) as exc_lev:
            build_epoch_brief(
                run,
                failure_summary={"primary_mode": "model_fault", "prescribed_levers": bad_seq},
            )
        assert exc_lev.value.code == "run.brief_invalid", bad_seq

        with pytest.raises(RunnerError) as exc_mut1:
            build_epoch_brief(
                run,
                architecture_bottleneck_summary={
                    "primary_bottleneck": "redundant_depth",
                    "prescribed_mutations": bad_seq,
                },
            )
        assert exc_mut1.value.code == "run.brief_invalid", bad_seq

        with pytest.raises(RunnerError) as exc_mut2:
            build_epoch_brief(
                run,
                architecture_bottleneck_summary={
                    "brief_summary": "short summary",
                    "prescribed_mutations": bad_seq,
                },
            )
        assert exc_mut2.value.code == "run.brief_invalid", bad_seq

    # Explicit None values remain accepted
    ok_none = build_epoch_brief(
        run,
        failure_summary={
            "primary_mode": "model_fault",
            "overall_error_rate": None,
            "prescribed_levers": None,
        },
        architecture_bottleneck_summary={
            "primary_bottleneck": "none",
            "prescribed_mutations": None,
        },
    )
    assert ok_none.failure_summary == "primary_mode=model_fault"
    assert ok_none.architecture_bottleneck_summary == "primary=none"
