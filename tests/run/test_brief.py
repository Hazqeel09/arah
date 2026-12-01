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
