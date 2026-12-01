"""Deterministic, bounded LLM epoch brief (``arah.run.brief``).

Produces canonical-JSON and strictly sanitized, character-bounded Markdown briefs summarizing
remaining budgets, practice trends, strictly coarse gate status (zero raw gate score leakage
while search is open), top located error regions & counterfactual previews, ULP fragility
warnings, capacity diagnosis, VoI next-action recommendation, and current Hedge edit-family
prior rankings.

Off-POSIX safe: pure Python stdlib + :mod:`arah.errors`.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from arah.errors import RunnerError

if TYPE_CHECKING:
    from arah.run.loop import ActionRecommendation, AuthoringRun, Pathway

__all__ = [
    "BriefAction",
    "EpochBrief",
    "build_epoch_brief",
]

BriefAction = Literal["edit", "explore_branch", "acquire", "stop"]

_TRUNCATED_SUFFIX = "\n...(truncated)"
_FORBIDDEN_RAW_GATE_KEYS = frozenset(
    {
        "baseline_gate_scores",
        "control_mean_gains",
        "edit_gate_scores",
        "gate_delta",
        "gate_deltas",
        "gate_raw",
        "gate_score",
        "gate_scores",
        "holdout_score",
        "holdout_scores",
        "item_scores",
        "marginal_gain_over_inference_only",
        "marginal_gain_over_mechanical",
        "mean_gain_over_baseline",
        "mean_gate_score",
        "per_item_gate_deltas",
        "per_item_gate_scores",
        "per_item_scores",
        "raw_gate",
        "raw_gate_delta",
        "raw_gate_deltas",
        "raw_gate_mean",
        "raw_gate_score",
        "raw_gate_scores",
        "raw_score",
    }
)


# ------------------------------------------------------------------- Validation & Sanitization


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _invalid(message: str, *, code: str = "run.brief_invalid") -> RunnerError:
    return RunnerError(message, code=code)


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _invalid(f"{name} must be a finite real number, got {type(value).__name__}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise _invalid(f"{name} overflows float64, got {value!r}") from exc
    if not math.isfinite(out):
        raise _invalid(f"{name} must be finite, got {value!r}")
    return _canon_zero(out)


def _int_value(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _invalid(f"{name} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise _invalid(f"{name} must be >= {min_value}, got {value}")
    return value


def _freeze_scalar(value: object, name: str) -> bool | int | float | str | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return _finite_float(value, name)
    if isinstance(value, str):
        return value
    raise _invalid(
        f"{name} must be a JSON scalar (None, bool, int, float, str), got {type(value).__name__}"
    )


def _freeze_value(value: object, name: str) -> Any:
    if isinstance(value, Mapping):
        return _freeze_record_mapping(value, name)
    if isinstance(value, list | tuple):
        return tuple(_freeze_value(item, f"{name}[{i}]") for i, item in enumerate(value))
    return _freeze_scalar(value, name)


def _freeze_record_mapping(raw: object, name: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise _invalid(f"{name} must be a mapping, got {type(raw).__name__}")
    validated_keys: list[str] = []
    for k in raw:
        if not isinstance(k, str) or not k.strip():
            raise _invalid(f"{name} keys must be non-empty str, got {k!r}")
        validated_keys.append(k)
    cleaned: dict[str, Any] = {}
    for k in sorted(validated_keys):
        cleaned[k] = _freeze_value(raw[k], f"{name}[{k!r}]")
    return MappingProxyType(cleaned)


def _reject_raw_gate_keys(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, sub in value.items():
            if isinstance(key, str) and key.strip().lower() in _FORBIDDEN_RAW_GATE_KEYS:
                raise RunnerError(
                    f"raw gate key {key!r} at {path} is forbidden in EpochBrief while "
                    "search is open",
                    code="run.leak",
                    hint=(
                        "expose only coarse gate decision, bucket, and threshold "
                        "until close_search()"
                    ),
                )
            _reject_raw_gate_keys(sub, f"{path}[{key!r}]")
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes):
        for i, item in enumerate(value):
            _reject_raw_gate_keys(item, f"{path}[{i}]")


def _coerce_diagnostic_verdict(
    value: object,
    name: str,
    *,
    kind: Literal["three_axis", "readout"],
    search_closed: bool,
) -> str | None:
    """Normalize a 3-axis noise or readout diagnostic verdict to a UTF-8, leak-free string
    without eagerly importing ``arah.cap.noise_scaling`` or ``arah.xfer.dark_fold``."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    elif (
        kind == "three_axis"
        and hasattr(value, "bottleneck")
        and hasattr(value, "recommended_action")
    ):
        val_any: Any = value
        bottleneck = val_any.bottleneck
        action = val_any.recommended_action
        if not isinstance(bottleneck, str) or not isinstance(action, str):
            raise _invalid(f"{name} must provide str bottleneck and recommended_action")
        if not bottleneck.strip() or not action.strip():
            raise _invalid(f"{name} must provide non-empty bottleneck and recommended_action")
        text = f"{bottleneck.strip()} -> {action.strip()}"
    elif kind == "readout" and hasattr(value, "verdict") and hasattr(value, "recommended_action"):
        val_any = value
        verdict = val_any.verdict
        verdict_str = verdict.value if hasattr(verdict, "value") else verdict
        action = val_any.recommended_action
        if not isinstance(verdict_str, str) or not isinstance(action, str):
            raise _invalid(f"{name} must provide str verdict and recommended_action")
        if not verdict_str.strip() or not action.strip():
            raise _invalid(f"{name} must provide non-empty verdict and recommended_action")
        text = f"{verdict_str.strip()} -> {action.strip()}"
    else:
        raise _invalid(f"{name} must be a str, compatible diagnosis object, or None")

    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _invalid(f"{name} contains invalid UTF-8 surrogate characters") from exc
    if not text.strip():
        raise _invalid(f"{name} must be a non-empty str or None")
    if not search_closed:
        lowered = text.lower()
        for key in _FORBIDDEN_RAW_GATE_KEYS:
            if key in lowered:
                raise RunnerError(
                    f"raw gate token {key!r} in {name} is forbidden in EpochBrief while "
                    "search is open",
                    code="run.leak",
                    hint=(
                        "expose only coarse gate decision, bucket, and threshold "
                        "until close_search()"
                    ),
                )
    return text


def _thaw_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_value(v) for v in value]
    return value


def _strip_unsafe_unicode(text: str) -> str:
    """Strip Unicode bidi/formatting (``Cf``), control (``Cc``), surrogate/private-use, and
    collapse line/paragraph separators into spaces."""
    chars: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            # Drop bidi overrides/isolates/zero-width formatting completely
            continue
        if cat in ("Cc", "Zl", "Zp"):
            if ch in ("\r", "\n", "\t", "\v", "\f", "\x85", "\u2028", "\u2029"):
                chars.append(" ")
            # Drop NUL, ESC, BEL, and other non-whitespace control characters
            continue
        if cat in ("Cs", "Co"):
            continue
        chars.append(ch)
    return " ".join("".join(chars).split())


def _sanitize_md_inline(text: object) -> str:
    """Sanitize arbitrary text for safe single-line inline Markdown (no HTML, no heading/fence
    injection, no bidi/control characters)."""
    cleaned = _strip_unsafe_unicode(str(text))
    return (
        cleaned.replace("\\", "\\\\")
        .replace("`", "\\`")
        .replace("#", "\\#")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def _sanitize_md_cell(text: object) -> str:
    """Sanitize arbitrary text for a single Markdown table cell (escapes ``|`` and all inline
    injection vectors)."""
    return _sanitize_md_inline(text).replace("|", "\\|")


def _fmt_num(val: Any) -> str:
    if val is None:
        return "none"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.6g}"
    return _sanitize_md_cell(_thaw_value(val))


def _fit_max_chars(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= len(_TRUNCATED_SUFFIX):
        return text[:max_chars]
    return text[: max_chars - len(_TRUNCATED_SUFFIX)] + _TRUNCATED_SUFFIX


def _compute_practice_trend(curve: Sequence[float], *, higher_is_better: bool) -> str:
    if len(curve) < 2:
        return "insufficient_data"
    delta = curve[-1] - curve[0]
    signed = delta if higher_is_better else -delta
    if abs(signed) <= 1e-12:
        return "flat"
    return "improving" if signed > 0.0 else "regressing"


# --------------------------------------------------------------------------- EpochBrief


@dataclass(frozen=True)
class EpochBrief:
    """Deterministic, strictly bounded epoch brief for human or LLM authors."""

    epoch: int
    pathway: Pathway
    search_closed: bool
    remaining_budgets: Mapping[str, int | float | None]
    practice_curve: tuple[float, ...]
    practice_trend: str
    coarse_gate_status: Mapping[str, Any]
    top_error_regions: tuple[Mapping[str, Any], ...] = ()
    ulp_fragility_warnings: tuple[Mapping[str, Any], ...] = ()
    capacity_diagnosis: str | None = None
    next_action: BriefAction = "edit"
    next_action_reason: str = ""
    edit_family_rankings: tuple[tuple[str, float], ...] = ()
    active_branch: str | None = None
    notes: str = ""
    three_axis_verdict: str | None = None
    readout_verdict: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "epoch", _int_value(self.epoch, "epoch", min_value=0))
        if self.pathway not in ("no-training-observed", "write-then-polish"):
            raise _invalid(f"invalid pathway {self.pathway!r}")
        if not isinstance(self.search_closed, bool):
            raise _invalid("search_closed must be a bool")

        if not isinstance(self.remaining_budgets, Mapping):
            raise _invalid("remaining_budgets must be a mapping")
        frozen_budgets: dict[str, int | float | None] = {}
        for k, v in self.remaining_budgets.items():
            if not isinstance(k, str) or not k.strip():
                raise _invalid(f"remaining_budgets key must be non-empty str, got {k!r}")
            if v is None:
                frozen_budgets[k] = None
            elif isinstance(v, bool):
                raise _invalid(f"remaining_budgets[{k!r}] must not be bool")
            elif isinstance(v, int):
                frozen_budgets[k] = v
            else:
                frozen_budgets[k] = _finite_float(v, f"remaining_budgets[{k!r}]")
        object.__setattr__(self, "remaining_budgets", MappingProxyType(frozen_budgets))

        if isinstance(self.practice_curve, str | bytes) or not isinstance(
            self.practice_curve, Sequence
        ):
            raise _invalid("practice_curve must be a sequence of finite floats")
        object.__setattr__(
            self,
            "practice_curve",
            tuple(
                _finite_float(v, f"practice_curve[{i}]") for i, v in enumerate(self.practice_curve)
            ),
        )

        if not isinstance(self.practice_trend, str) or not self.practice_trend.strip():
            raise _invalid("practice_trend must be a non-empty str")

        frozen_gate = _freeze_record_mapping(self.coarse_gate_status, "coarse_gate_status")
        if not self.search_closed:
            _reject_raw_gate_keys(frozen_gate, "coarse_gate_status")
        object.__setattr__(self, "coarse_gate_status", frozen_gate)

        if isinstance(self.top_error_regions, str | bytes) or not isinstance(
            self.top_error_regions, Sequence
        ):
            raise _invalid("top_error_regions must be a sequence of mappings")
        frozen_regions = tuple(
            _freeze_record_mapping(r, f"top_error_regions[{i}]")
            for i, r in enumerate(self.top_error_regions)
        )
        if not self.search_closed:
            _reject_raw_gate_keys(frozen_regions, "top_error_regions")
        object.__setattr__(self, "top_error_regions", frozen_regions)

        if isinstance(self.ulp_fragility_warnings, str | bytes) or not isinstance(
            self.ulp_fragility_warnings, Sequence
        ):
            raise _invalid("ulp_fragility_warnings must be a sequence of mappings or strings")
        norm_warnings: list[Mapping[str, Any]] = []
        for i, w in enumerate(self.ulp_fragility_warnings):
            if isinstance(w, str):
                norm_warnings.append(MappingProxyType({"detail": w}))
            else:
                norm_warnings.append(_freeze_record_mapping(w, f"ulp_fragility_warnings[{i}]"))
        frozen_warnings = tuple(norm_warnings)
        if not self.search_closed:
            _reject_raw_gate_keys(frozen_warnings, "ulp_fragility_warnings")
        object.__setattr__(self, "ulp_fragility_warnings", frozen_warnings)

        if self.capacity_diagnosis is not None and not isinstance(self.capacity_diagnosis, str):
            raise _invalid("capacity_diagnosis must be a str or None")
        if self.next_action not in ("edit", "explore_branch", "acquire", "stop"):
            raise _invalid(f"invalid next_action {self.next_action!r}")
        if not isinstance(self.next_action_reason, str):
            raise _invalid("next_action_reason must be a str")

        if isinstance(self.edit_family_rankings, str | bytes) or not isinstance(
            self.edit_family_rankings, Sequence
        ):
            raise _invalid("edit_family_rankings must be a sequence of (family, weight) pairs")
        norm_rank: list[tuple[str, float]] = []
        for i, pair in enumerate(self.edit_family_rankings):
            if not isinstance(pair, tuple | list) or len(pair) != 2:
                raise _invalid(f"edit_family_rankings[{i}] must be a (family, weight) pair")
            fam, weight = pair
            if not isinstance(fam, str) or not fam.strip():
                raise _invalid(f"edit_family_rankings[{i}][0] must be a non-empty str")
            norm_rank.append((fam, _finite_float(weight, f"edit_family_rankings[{i}][1]")))
        object.__setattr__(self, "edit_family_rankings", tuple(norm_rank))

        if self.active_branch is not None and (
            not isinstance(self.active_branch, str) or not self.active_branch.strip()
        ):
            raise _invalid("active_branch must be a non-empty str or None")
        if not isinstance(self.notes, str):
            raise _invalid("notes must be a str")
        object.__setattr__(
            self,
            "three_axis_verdict",
            _coerce_diagnostic_verdict(
                self.three_axis_verdict,
                "three_axis_verdict",
                kind="three_axis",
                search_closed=self.search_closed,
            ),
        )
        object.__setattr__(
            self,
            "readout_verdict",
            _coerce_diagnostic_verdict(
                self.readout_verdict,
                "readout_verdict",
                kind="readout",
                search_closed=self.search_closed,
            ),
        )

    def to_json(self) -> dict[str, Any]:
        """Canonical-JSON-ready representation."""
        out: dict[str, Any] = {
            "active_branch": self.active_branch,
            "capacity_diagnosis": self.capacity_diagnosis,
            "coarse_gate_status": _thaw_value(self.coarse_gate_status),
            "edit_family_rankings": [[f, w] for f, w in self.edit_family_rankings],
            "epoch": self.epoch,
            "next_action": self.next_action,
            "next_action_reason": self.next_action_reason,
            "notes": self.notes,
            "pathway": self.pathway,
            "practice_curve": list(self.practice_curve),
            "practice_trend": self.practice_trend,
            "remaining_budgets": dict(self.remaining_budgets),
            "search_closed": self.search_closed,
            "top_error_regions": [_thaw_value(r) for r in self.top_error_regions],
            "ulp_fragility_warnings": [_thaw_value(w) for w in self.ulp_fragility_warnings],
        }
        if self.three_axis_verdict is not None:
            out["three_axis_verdict"] = self.three_axis_verdict
        if self.readout_verdict is not None:
            out["readout_verdict"] = self.readout_verdict
        return out

    def to_markdown(self, max_chars: int = 8000) -> str:
        """Render a deterministic, injection-safe Markdown brief bounded to ``max_chars``."""
        limit = _int_value(max_chars, "max_chars", min_value=1)

        lines: list[str] = []
        status = "closed" if self.search_closed else "open"
        lines.append(f"# Epoch {self.epoch} Brief ({self.pathway}, search={status})")
        if self.active_branch is not None:
            lines.append(f"- Active branch: {_sanitize_md_inline(self.active_branch)}")

        lines.append("")
        lines.append("## Remaining Budgets")
        lines.append("| Budget | Remaining |")
        lines.append("| --- | --- |")
        for key in sorted(self.remaining_budgets):
            lines.append(f"| {_sanitize_md_cell(key)} | {_fmt_num(self.remaining_budgets[key])} |")

        lines.append("")
        lines.append("## Practice & Coarse Gate Status")
        last_practice = _fmt_num(self.practice_curve[-1]) if self.practice_curve else "none"
        lines.append(
            f"- Practice trend: {_sanitize_md_inline(self.practice_trend)} "
            f"(latest={last_practice}, n={len(self.practice_curve)})"
        )
        if self.coarse_gate_status:
            parts = [
                f"{_sanitize_md_inline(k)}={_fmt_num(self.coarse_gate_status[k])}"
                for k in sorted(self.coarse_gate_status)
            ]
            lines.append("- Coarse gate: " + ", ".join(parts))

        lines.append("")
        lines.append("## Next Action & Capacity")
        reason_str = (
            f" ({_sanitize_md_inline(self.next_action_reason)})" if self.next_action_reason else ""
        )
        lines.append(f"- Recommended action: {self.next_action}{reason_str}")
        if self.capacity_diagnosis is not None:
            lines.append(f"- Capacity diagnosis: {_sanitize_md_inline(self.capacity_diagnosis)}")
        if self.three_axis_verdict is not None:
            lines.append(f"- Three-axis bottleneck: {_sanitize_md_inline(self.three_axis_verdict)}")
        if self.readout_verdict is not None:
            lines.append(f"- Readout diagnosis: {_sanitize_md_inline(self.readout_verdict)}")

        if self.edit_family_rankings:
            lines.append("")
            lines.append("## Edit-Family Prior Rankings")
            lines.append("| Family | Weight |")
            lines.append("| --- | --- |")
            for fam, w in self.edit_family_rankings:
                lines.append(f"| {_sanitize_md_cell(fam)} | {_fmt_num(w)} |")

        if self.top_error_regions:
            lines.append("")
            lines.append("## Top Error Regions & Counterfactual Previews")
            lines.append("| Region | Direction | Magnitude | Preview |")
            lines.append("| --- | --- | --- | --- |")
            for reg in self.top_error_regions:
                r_name = _sanitize_md_cell(reg.get("region", reg.get("name", "unknown")))
                r_dir = _sanitize_md_cell(reg.get("direction", "n/a"))
                r_mag = _fmt_num(reg.get("magnitude", "n/a"))
                r_prev = _sanitize_md_cell(
                    reg.get("counterfactual_preview", reg.get("preview", "n/a"))
                )
                lines.append(f"| {r_name} | {r_dir} | {r_mag} | {r_prev} |")

        if self.ulp_fragility_warnings:
            lines.append("")
            lines.append("## ULP Fragility Warnings")
            lines.append("| Target | Detail |")
            lines.append("| --- | --- |")
            for warn in self.ulp_fragility_warnings:
                target = _sanitize_md_cell(warn.get("tensor", warn.get("region", "general")))
                detail_parts = [
                    f"{_sanitize_md_cell(k)}={_fmt_num(warn[k])}"
                    for k in sorted(warn)
                    if k not in ("tensor", "region")
                ]
                detail = "; ".join(detail_parts) if detail_parts else "fragile"
                lines.append(f"| {target} | {detail} |")

        if self.notes:
            lines.append("")
            lines.append("## Notes")
            lines.append(f"- {_sanitize_md_inline(self.notes)}")

        rendered = "\n".join(lines)
        return _fit_max_chars(rendered, limit)


def build_epoch_brief(
    run: AuthoringRun,
    *,
    top_error_regions: Sequence[Mapping[str, Any]] = (),
    ulp_fragility_warnings: Sequence[Mapping[str, Any] | str] = (),
    capacity_diagnosis: str | None = None,
    three_axis_verdict: Any | None = None,
    readout_verdict: Any | None = None,
    recommendation: ActionRecommendation | None = None,
    notes: str = "",
) -> EpochBrief:
    """Build a deterministic :class:`EpochBrief` from an :class:`~arah.run.loop.AuthoringRun`
    without leaking any raw gate scores."""
    from arah.run.loop import ActionRecommendation as _ActionRecommendation
    from arah.run.loop import AuthoringRun as _AuthoringRun

    if not isinstance(run, _AuthoringRun):
        raise _invalid(f"run must be an AuthoringRun, got {type(run).__name__}")
    if recommendation is not None and not isinstance(recommendation, _ActionRecommendation):
        raise _invalid(
            "recommendation must be an ActionRecommendation or None, "
            f"got {type(recommendation).__name__}"
        )
    if isinstance(top_error_regions, str | bytes) or not isinstance(top_error_regions, Sequence):
        raise _invalid("top_error_regions must be a sequence of mappings")
    if isinstance(ulp_fragility_warnings, str | bytes) or not isinstance(
        ulp_fragility_warnings, Sequence
    ):
        raise _invalid("ulp_fragility_warnings must be a sequence of mappings or strings")

    summary = run.summary()
    rec = run.recommend_next_action() if recommendation is None else recommendation

    next_act: BriefAction
    if rec.action == "stop":
        next_act = "stop"
    elif rec.action == "acquire":
        next_act = "acquire"
    elif run.active_branch is not None:
        next_act = "explore_branch"
    else:
        next_act = "edit"

    n_pass = sum(1 for g in summary.gate_decisions if g.decision == "pass")
    n_fail = sum(1 for g in summary.gate_decisions if g.decision == "fail")
    n_inc = sum(1 for g in summary.gate_decisions if g.decision == "inconclusive")
    last_gate = summary.gate_decisions[-1] if summary.gate_decisions else None
    coarse_gate: dict[str, Any] = {
        "last_bucket": None if last_gate is None else last_gate.bucket,
        "last_decision": None if last_gate is None else last_gate.decision,
        "n_fail": n_fail,
        "n_inconclusive": n_inc,
        "n_pass": n_pass,
        "threshold": None if last_gate is None else last_gate.threshold,
    }

    budgets: dict[str, int | float | None] = {
        "edits": run.remaining_edits,
        "epochs": run.remaining_epochs,
        "forward_passes": run.remaining_forward_passes,
        "online_alpha_wealth": run.remaining_alpha_wealth,
        "wall_seconds": run.remaining_wall_seconds,
    }

    trend = _compute_practice_trend(
        summary.practice_curve, higher_is_better=run.limits.higher_is_better
    )

    return EpochBrief(
        epoch=len(summary.epochs),
        pathway=summary.pathway,
        search_closed=summary.search_closed,
        remaining_budgets=budgets,
        practice_curve=summary.practice_curve,
        practice_trend=trend,
        coarse_gate_status=coarse_gate,
        top_error_regions=tuple(top_error_regions),
        ulp_fragility_warnings=tuple(
            {"detail": w} if isinstance(w, str) else w for w in ulp_fragility_warnings
        ),
        capacity_diagnosis=capacity_diagnosis,
        next_action=next_act,
        next_action_reason=rec.reason,
        edit_family_rankings=run.prior.ranked(),
        active_branch=run.active_branch,
        notes=notes,
        three_axis_verdict=three_axis_verdict,
        readout_verdict=readout_verdict,
    )
