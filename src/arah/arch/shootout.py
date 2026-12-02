"""Matched-capacity architecture shootouts, modern BERT proposals, and lifecycle Pareto archives.

Reuses :func:`arah.eval.sequential.grapa_eprocess`, :func:`arah.eval.compare.compare_arms`,
:func:`arah.tgt.profile.profile_model_on_target`, and :func:`arah.arch.ops.matched_random_arch_op`
with zero duplication.

Off-POSIX safe: zero eager ``torch``, ``arah.store``, or ``fcntl`` imports at module load time.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from arah._canonical import canonical_digest
from arah.arch.ops import matched_random_arch_op
from arah.arch.spec import (
    ArchSpec,
    BlockSpec,
    ModalitySpec,
    _canonical_zero,
    _freeze_json_value,
    _pow2_scale,
    _req_bool,
    _req_finite_float,
    _req_int,
    _req_nonempty_str,
    _req_nonneg_float,
    _req_open_unit_float,
    _thaw_json_value,
    build_module,
)
from arah.errors import ArchError, EvalError, TargetError
from arah.eval.compare import ArmRecord, ComparisonResult, compare_arms
from arah.eval.sequential import EProcessResult, grapa_eprocess
from arah.tgt.profile import ModelProfileReport, TargetProfile, profile_model_on_target

__all__ = [
    "EQUIVALENCE_CLASSES",
    "PROVENANCE_PATHWAYS",
    "ArchitectureShootoutResult",
    "EquivalenceClass",
    "LifecycleCostBreakdown",
    "ParetoArchive",
    "ParetoCandidate",
    "ProvenancePathway",
    "ShootoutVerdict",
    "classify_equivalence_class",
    "make_bert_encoder_spec",
    "propose_better_bert_spec",
    "run_architecture_shootout",
]

ShootoutVerdict = Literal[
    "candidate_wins",
    "baseline_wins",
    "not_significant",
    "no_better_than_random_op",
]

ProvenancePathway = Literal["authored", "inherited", "fitted", "trained-short"]

EquivalenceClass = Literal[
    "exact-bit",
    "exact-value",
    "approximate-training-free",
    "fitted",
    "trained-short",
]

PROVENANCE_PATHWAYS: tuple[ProvenancePathway, ...] = (
    "authored",
    "inherited",
    "fitted",
    "trained-short",
)

EQUIVALENCE_CLASSES: tuple[EquivalenceClass, ...] = (
    "exact-bit",
    "exact-value",
    "approximate-training-free",
    "fitted",
    "trained-short",
)

_PROVENANCE_SET = frozenset(PROVENANCE_PATHWAYS)
_EQUIVALENCE_SET = frozenset(EQUIVALENCE_CLASSES)

_LIFECYCLE_KEYS = frozenset(
    {
        "construction_cost",
        "evaluation_cost",
        "verification_cost",
        "deployment_cost_per_use",
        "n_uses",
        "total_lifecycle_cost",
    }
)


# --------------------------------------------------------------------------- 1. BERT Specs


def make_bert_encoder_spec(
    d_model: int = 128,
    n_layers: int = 2,
    n_heads: int = 4,
    d_ff: int = 256,
    *,
    name: str = "bert_encoder",
) -> ArchSpec:
    """Build a baseline BERT-style transformer encoder :class:`ArchSpec` (MHA + MLP + LayerNorm)."""
    d = _req_int(d_model, "d_model", min_value=1)
    layers = _req_int(n_layers, "n_layers", min_value=1)
    heads = _req_int(n_heads, "n_heads", min_value=1)
    ff = _req_int(d_ff, "d_ff", min_value=1)
    arch_name = _req_nonempty_str(name, "name")
    if d % heads != 0:
        raise ArchError(
            f"d_model ({d}) must be divisible by n_heads ({heads})",
            code="arch.dim_mismatch",
        )

    modality = ModalitySpec(name="tokens", input_dim=d, kind="sequence")
    nodes: list[BlockSpec] = []
    prev = "tokens"
    for i in range(layers):
        attn_id = f"l{i}_attn"
        attn_add_id = f"l{i}_attn_add"
        norm1_id = f"l{i}_norm1"
        ffn_id = f"l{i}_ffn"
        ffn_add_id = f"l{i}_ffn_add"
        norm2_id = f"l{i}_norm2"

        nodes.extend(
            [
                BlockSpec(
                    node_id=attn_id,
                    op_kind="mha",
                    inputs=(prev,),
                    in_dim=d,
                    out_dim=d,
                    config={"n_heads": heads, "bias": True},
                ),
                BlockSpec(
                    node_id=attn_add_id,
                    op_kind="add",
                    inputs=(prev, attn_id),
                    in_dim=d,
                    out_dim=d,
                ),
                BlockSpec(
                    node_id=norm1_id,
                    op_kind="layernorm",
                    inputs=(attn_add_id,),
                    in_dim=d,
                    out_dim=d,
                    config={"eps": 1e-5, "bias": True},
                ),
                BlockSpec(
                    node_id=ffn_id,
                    op_kind="mlp",
                    inputs=(norm1_id,),
                    in_dim=d,
                    out_dim=d,
                    config={"hidden_dim": ff, "activation": "gelu", "bias": True},
                ),
                BlockSpec(
                    node_id=ffn_add_id,
                    op_kind="add",
                    inputs=(norm1_id, ffn_id),
                    in_dim=d,
                    out_dim=d,
                ),
                BlockSpec(
                    node_id=norm2_id,
                    op_kind="layernorm",
                    inputs=(ffn_add_id,),
                    in_dim=d,
                    out_dim=d,
                    config={"eps": 1e-5, "bias": True},
                ),
            ]
        )
        prev = norm2_id

    return ArchSpec(
        name=arch_name,
        modalities=(modality,),
        nodes=tuple(nodes),
        output_node=prev,
    )


def propose_better_bert_spec(
    baseline_spec: ArchSpec,
    *,
    latent_dim_dc: int | None = None,
    use_glu: bool = True,
    use_rmsnorm: bool = True,
    name: str | None = None,
) -> ArchSpec:
    """Synthesize a modern MLA + SwiGLU + RMSNorm upgrade at a matched parameter budget.

    Upgrades ``mha -> mla``, ``layernorm -> rmsnorm`` (when ``use_rmsnorm``), and
    ``mlp -> glu`` (when ``use_glu``), algebraically sizing GLU hidden width to match
    ``baseline_spec.total_params()`` without exceeding it whenever feasible.
    """
    if not isinstance(baseline_spec, ArchSpec):
        raise ArchError(
            f"baseline_spec must be an ArchSpec, got {type(baseline_spec).__name__}",
            code="arch.invalid",
        )
    glu_flag = _req_bool(use_glu, "use_glu")
    rms_flag = _req_bool(use_rmsnorm, "use_rmsnorm")
    dc_override = (
        None if latent_dim_dc is None else _req_int(latent_dim_dc, "latent_dim_dc", min_value=1)
    )
    out_name = f"{baseline_spec.name}_modern" if name is None else _req_nonempty_str(name, "name")

    base_total = baseline_spec.total_params()

    # Pass 1: convert mha -> mla and layernorm -> rmsnorm; collect mlp indices for budget matching
    converted: list[BlockSpec] = []
    mlp_positions: list[int] = []

    for idx, node in enumerate(baseline_spec.nodes):
        if node.op_kind == "mha":
            d_c = max(1, node.in_dim // 4) if dc_override is None else dc_override
            converted.append(
                BlockSpec(
                    node_id=node.node_id,
                    op_kind="mla",
                    inputs=node.inputs,
                    in_dim=node.in_dim,
                    out_dim=node.out_dim,
                    config={
                        "n_heads": int(node.config["n_heads"]),
                        "latent_dim_dc": d_c,
                        "kv_dim": int(node.config["kv_dim"]),
                        "bias": bool(node.config["bias"]),
                    },
                )
            )
        elif node.op_kind == "layernorm" and rms_flag:
            converted.append(
                BlockSpec(
                    node_id=node.node_id,
                    op_kind="rmsnorm",
                    inputs=node.inputs,
                    in_dim=node.in_dim,
                    out_dim=node.out_dim,
                    config={"eps": float(node.config["eps"])},
                )
            )
        elif node.op_kind == "mlp" and glu_flag:
            mlp_positions.append(idx)
            converted.append(node)  # placeholder replaced in Pass 2
        else:
            converted.append(node)

    # Pass 2: convert mlp -> glu sized to match baseline_spec.total_params() cleanly
    if mlp_positions:
        non_mlp_params = sum(
            blk.param_count() for i, blk in enumerate(converted) if i not in set(mlp_positions)
        )
        rem_budget = base_total - non_mlp_params
        base_mlp_total = sum(baseline_spec.nodes[i].param_count() for i in mlp_positions)

        for pos in mlp_positions:
            orig = baseline_spec.nodes[pos]
            bias = bool(orig.config["bias"])
            # Proportional share of remaining parameter budget
            if rem_budget > 0 and base_mlp_total > 0:
                share = round(rem_budget * (orig.param_count() / base_mlp_total))
                per_h = 2 * orig.in_dim + orig.out_dim + (2 if bias else 0)
                const_b = orig.out_dim if bias else 0
                h_glu = max(1, (share - const_b) // max(1, per_h))
            else:
                orig_h = int(orig.config["hidden_dim"])
                h_glu = max(1, (2 * orig_h) // 3)

            converted[pos] = BlockSpec(
                node_id=orig.node_id,
                op_kind="glu",
                inputs=orig.inputs,
                in_dim=orig.in_dim,
                out_dim=orig.out_dim,
                config={
                    "hidden_dim": h_glu,
                    "activation": "silu",
                    "bias": bias,
                },
            )

        # Trim by 1 hidden unit on largest GLU blocks if rounding pushed total over base_total
        if rem_budget > 0:
            while sum(b.param_count() for b in converted) > base_total:
                reducible = [p for p in mlp_positions if int(converted[p].config["hidden_dim"]) > 1]
                if not reducible:
                    break
                for p in reducible:
                    if sum(b.param_count() for b in converted) <= base_total:
                        break
                    blk = converted[p]
                    converted[p] = BlockSpec(
                        node_id=blk.node_id,
                        op_kind="glu",
                        inputs=blk.inputs,
                        in_dim=blk.in_dim,
                        out_dim=blk.out_dim,
                        config={
                            "hidden_dim": int(blk.config["hidden_dim"]) - 1,
                            "activation": str(blk.config["activation"]),
                            "bias": bool(blk.config["bias"]),
                        },
                    )

    return ArchSpec(
        name=out_name,
        modalities=baseline_spec.modalities,
        nodes=tuple(converted),
        output_node=baseline_spec.output_node,
    )


# --------------------------------------------------------------------------- 2. Shootout


def _scaled_mean(values: Sequence[float]) -> float:
    """Compute exact arithmetic mean via power-of-2 scaling without intermediate overflow."""
    n = len(values)
    if n == 0:
        return 0.0
    max_abs = max(abs(v) for v in values)
    if max_abs == 0.0:
        return 0.0
    scale = _pow2_scale(max_abs)
    try:
        scaled_sum = math.fsum(v / scale for v in values)
    except OverflowError as exc:
        raise ArchError("mean computation overflowed float64", code="arch.overflow") from exc
    mean_val = (scaled_sum / float(n)) * scale
    if not math.isfinite(mean_val):
        raise ArchError("mean computation overflowed float64", code="arch.overflow")
    return _canonical_zero(mean_val)


def _finite_float_seq(values: object, name: str) -> tuple[float, ...]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence | np.ndarray):
        raise ArchError(
            f"{name} must be a non-empty 1-D sequence of finite real scores, "
            f"got {type(values).__name__}",
            code="arch.invalid",
        )
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ArchError(f"{name} must be 1-D, got shape {values.shape}", code="arch.invalid")
    out = tuple(_req_finite_float(v, f"{name}[{i}]") for i, v in enumerate(values))
    if not out:
        raise ArchError(f"{name} must not be empty", code="arch.invalid")
    return out


def _sanitize_eprocess_json(res: EProcessResult) -> dict[str, Any]:
    """Serialize EProcessResult ensuring strict JSON compliance (no Infinity/NaN)."""
    raw = res.to_json()
    saturated = False

    def _clamp(x: Any) -> float:
        nonlocal saturated
        if x is None:
            saturated = True
            return sys.float_info.max
        xf = float(x)
        if math.isfinite(xf):
            return _canonical_zero(xf)
        saturated = True
        return sys.float_info.max if xf > 0 else -sys.float_info.max

    raw["e_value"] = _clamp(raw["e_value"])
    raw["max_e_value"] = _clamp(raw["max_e_value"])
    raw["history"] = [_clamp(v) for v in raw["history"]]
    raw["e_value_saturated"] = saturated
    return raw


def _make_sample_inputs(spec: ArchSpec, *, seed: int) -> Any:
    import torch

    gen = torch.Generator().manual_seed(seed)
    if len(spec.modalities) == 1:
        m = spec.modalities[0]
        shape = (1, 4, m.input_dim) if m.kind == "sequence" else (1, m.input_dim)
        return torch.randn(shape, generator=gen, dtype=torch.float32)
    return {
        m.name: torch.randn(
            (1, 4, m.input_dim) if m.kind == "sequence" else (1, m.input_dim),
            generator=gen,
            dtype=torch.float32,
        )
        for m in spec.modalities
    }


@dataclass(frozen=True)
class ArchitectureShootoutResult:
    """Matched-capacity architecture shootout result with anytime-valid sequential evidence."""

    verdict: ShootoutVerdict
    baseline_name: str
    candidate_name: str
    random_control_name: str
    baseline_digest: str
    candidate_digest: str
    random_control_digest: str
    baseline_params: int
    candidate_params: int
    random_control_params: int
    param_ratio: float
    max_param_ratio: float
    n_cases: int
    alpha: float
    baseline_mean: float
    candidate_mean: float
    random_control_mean: float
    mean_gain_vs_baseline: float
    mean_gain_vs_random_control: float
    eprocess_vs_baseline: EProcessResult
    eprocess_baseline_vs_candidate: EProcessResult
    eprocess_vs_random_control: EProcessResult
    comparison: ComparisonResult
    baseline_profile: ModelProfileReport | None = None
    candidate_profile: ModelProfileReport | None = None
    random_control_profile: ModelProfileReport | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "baseline_name": self.baseline_name,
            "candidate_name": self.candidate_name,
            "random_control_name": self.random_control_name,
            "baseline_digest": self.baseline_digest,
            "candidate_digest": self.candidate_digest,
            "random_control_digest": self.random_control_digest,
            "baseline_params": self.baseline_params,
            "candidate_params": self.candidate_params,
            "random_control_params": self.random_control_params,
            "param_ratio": self.param_ratio,
            "max_param_ratio": self.max_param_ratio,
            "n_cases": self.n_cases,
            "alpha": self.alpha,
            "baseline_mean": self.baseline_mean,
            "candidate_mean": self.candidate_mean,
            "random_control_mean": self.random_control_mean,
            "mean_gain_vs_baseline": self.mean_gain_vs_baseline,
            "mean_gain_vs_random_control": self.mean_gain_vs_random_control,
            "eprocess_vs_baseline": _sanitize_eprocess_json(self.eprocess_vs_baseline),
            "eprocess_baseline_vs_candidate": _sanitize_eprocess_json(
                self.eprocess_baseline_vs_candidate
            ),
            "eprocess_vs_random_control": _sanitize_eprocess_json(self.eprocess_vs_random_control),
            "comparison": self.comparison.to_json(),
            "baseline_profile": (
                None if self.baseline_profile is None else self.baseline_profile.to_json()
            ),
            "candidate_profile": (
                None if self.candidate_profile is None else self.candidate_profile.to_json()
            ),
            "random_control_profile": (
                None
                if self.random_control_profile is None
                else self.random_control_profile.to_json()
            ),
        }


def run_architecture_shootout(
    baseline_spec: ArchSpec,
    candidate_spec: ArchSpec,
    eval_scores_fn: Callable[[ArchSpec], Sequence[float]],
    *,
    random_control_spec: ArchSpec | None = None,
    target: TargetProfile | None = None,
    sample_inputs: Any = None,
    max_param_ratio: float = 1.10,
    alpha: float = 0.05,
    score_low: float | None = None,
    score_high: float | None = None,
    seed: int = 0,
) -> ArchitectureShootoutResult:
    """Run a matched-capacity shootout against baseline AND a matched random ``ArchOp`` control.

    * Rejects capacity inflation (`cand_params > max_param_ratio * base_params`) with
      ``ArchError(code="arch.unmatched_capacity")``.
    * Validates arm alignment via :func:`arah.eval.compare.compare_arms` and sequential
      dominance via :func:`arah.eval.sequential.grapa_eprocess`.
    * Optionally profiles all three architectures on ``target`` via
      :func:`arah.tgt.profile.profile_model_on_target`.
    """
    if not isinstance(baseline_spec, ArchSpec):
        raise ArchError(
            f"baseline_spec must be an ArchSpec, got {type(baseline_spec).__name__}",
            code="arch.invalid",
        )
    if not isinstance(candidate_spec, ArchSpec):
        raise ArchError(
            f"candidate_spec must be an ArchSpec, got {type(candidate_spec).__name__}",
            code="arch.invalid",
        )
    if not callable(eval_scores_fn):
        raise ArchError("eval_scores_fn must be callable", code="arch.invalid")
    if target is not None and not isinstance(target, TargetProfile):
        raise ArchError(
            f"target must be a TargetProfile or None, got {type(target).__name__}",
            code="arch.invalid",
        )
    max_ratio = _req_finite_float(max_param_ratio, "max_param_ratio")
    if max_ratio < 1.0:
        raise ArchError(f"max_param_ratio must be >= 1.0, got {max_ratio!r}", code="arch.invalid")
    alpha_val = _req_open_unit_float(alpha, "alpha")
    seed_int = _req_int(seed, "seed", min_value=0)

    if (score_low is None) != (score_high is None):
        raise ArchError(
            "pass both score_low and score_high, or neither",
            code="arch.invalid",
        )
    explicit_span: float | None = None
    explicit_bounds: tuple[float, float] | None = None
    if score_low is not None and score_high is not None:
        lo = _req_finite_float(score_low, "score_low")
        hi = _req_finite_float(score_high, "score_high")
        if lo >= hi:
            raise ArchError(f"score_low ({lo}) must be < score_high ({hi})", code="arch.invalid")
        span = hi - lo
        if not math.isfinite(span) or span <= 0.0:
            raise ArchError("score_high - score_low overflowed float64", code="arch.overflow")
        explicit_span = span
        explicit_bounds = (lo, hi)

    base_params = baseline_spec.total_params()
    cand_params = candidate_spec.total_params()
    max_ratio_frac = Fraction(str(max_ratio))

    if base_params == 0:
        if cand_params > 0:
            raise ArchError(
                f"unmatched capacity: candidate has {cand_params} params vs baseline 0 params",
                code="arch.unmatched_capacity",
            )
        param_ratio = 1.0
    else:
        if Fraction(cand_params, base_params) > max_ratio_frac:
            raise ArchError(
                f"unmatched capacity: candidate has {cand_params} params vs baseline "
                f"{base_params} params (ratio={cand_params / base_params:.4f} > "
                f"max_param_ratio={max_ratio})",
                code="arch.unmatched_capacity",
            )
        param_ratio = float(cand_params) / float(base_params)

    if random_control_spec is None:
        ctrl_spec = matched_random_arch_op(
            baseline_spec,
            seed=seed_int,
            target_params=min(cand_params, int(Fraction(base_params) * max_ratio_frac))
            if base_params > 0
            else 0,
        )
    else:
        if not isinstance(random_control_spec, ArchSpec):
            raise ArchError(
                f"random_control_spec must be an ArchSpec or None, "
                f"got {type(random_control_spec).__name__}",
                code="arch.invalid",
            )
        ctrl_spec = random_control_spec
        ctrl_params_chk = ctrl_spec.total_params()
        if (base_params == 0 and ctrl_params_chk > 0) or (
            base_params > 0 and Fraction(ctrl_params_chk, base_params) > max_ratio_frac
        ):
            raise ArchError(
                f"random_control_spec exceeds matched capacity ({ctrl_params_chk} vs "
                f"{base_params}, max_param_ratio={max_ratio})",
                code="arch.unmatched_capacity",
            )

    ctrl_params = ctrl_spec.total_params()

    base_scores = _finite_float_seq(eval_scores_fn(baseline_spec), "baseline scores")
    cand_scores = _finite_float_seq(eval_scores_fn(candidate_spec), "candidate scores")
    ctrl_scores = _finite_float_seq(eval_scores_fn(ctrl_spec), "random_control scores")

    n_cases = len(base_scores)
    if len(cand_scores) != n_cases or len(ctrl_scores) != n_cases:
        raise ArchError(
            f"score sequences must have equal length (got baseline={n_cases}, "
            f"candidate={len(cand_scores)}, random_control={len(ctrl_scores)})",
            code="arch.dim_mismatch",
        )

    if explicit_bounds is not None:
        lo_bound, hi_bound = explicit_bounds
        for arm_label, arm_scores in (
            ("baseline", base_scores),
            ("candidate", cand_scores),
            ("random_control", ctrl_scores),
        ):
            for idx, score in enumerate(arm_scores):
                if score < lo_bound or score > hi_bound:
                    raise ArchError(
                        f"{arm_label} score[{idx}]={score!r} is outside declared range "
                        f"[{lo_bound!r}, {hi_bound!r}]",
                        code="arch.invalid",
                    )

    diff_cb = [c - b for c, b in zip(cand_scores, base_scores, strict=True)]
    diff_bc = [b - c for c, b in zip(cand_scores, base_scores, strict=True)]
    diff_cr = [c - r for c, r in zip(cand_scores, ctrl_scores, strict=True)]
    for label, seq in (
        ("candidate - baseline", diff_cb),
        ("candidate - random_control", diff_cr),
    ):
        if any(not math.isfinite(d) for d in seq):
            raise ArchError(
                f"paired score difference ({label}) overflowed float64",
                code="arch.overflow",
            )

    max_abs_diff = max(
        max(abs(d) for d in diff_cb),
        max(abs(d) for d in diff_cr),
    )
    if explicit_span is not None:
        if max_abs_diff > explicit_span:
            raise ArchError(
                f"observed paired score difference ({max_abs_diff}) exceeds declared "
                f"score_high - score_low ({explicit_span})",
                code="arch.invalid",
            )
        bound = explicit_span
    else:
        if max_abs_diff <= 1.0:
            bound = 1.0
        else:
            _, exp = math.frexp(max_abs_diff)
            if exp > 1022:
                raise ArchError("paired score span overflowed float64", code="arch.overflow")
            bound = math.ldexp(1.0, exp)

    try:
        # Two-sided split alpha/2 between candidate > baseline and baseline > candidate
        eproc_cb = grapa_eprocess(
            diff_cb,
            alpha=alpha_val / 2.0,
            mu0=0.0,
            low=-bound,
            high=bound,
        )
        eproc_bc = grapa_eprocess(
            diff_bc,
            alpha=alpha_val / 2.0,
            mu0=0.0,
            low=-bound,
            high=bound,
        )
        eproc_cr = grapa_eprocess(
            diff_cr,
            alpha=alpha_val,
            mu0=0.0,
            low=-bound,
            high=bound,
        )
    except EvalError as exc:
        raise ArchError(str(exc), code="arch.shootout_eval_failed") from exc

    if eproc_cb.rejected:
        verdict: ShootoutVerdict = (
            "candidate_wins" if eproc_cr.rejected else "no_better_than_random_op"
        )
    elif eproc_bc.rejected:
        verdict = "baseline_wins"
    else:
        verdict = "not_significant"

    # Build aligned ArmRecords and certify via arah.eval.compare.compare_arms
    case_digests = tuple(
        canonical_digest({"shootout_case_index": i, "seed": seed_int}) for i in range(n_cases)
    )
    input_digest = canonical_digest({"n_cases": n_cases, "seed": seed_int})
    source_digest = canonical_digest({"baseline": baseline_spec.digest, "seed": seed_int})
    metric_digest = canonical_digest({"shootout_metric": "eval_scores_fn"})
    info_budget = {"max_param_ratio": max_ratio, "baseline_params": base_params}

    arms = (
        ArmRecord(
            arm_id="baseline",
            case_digests=case_digests,
            input_digest=input_digest,
            source_digest=source_digest,
            info_budget=info_budget,
            compute_budget={"params": base_params},
            metric_name="shootout_score",
            metric_impl_digest=metric_digest,
            provenance="measured",
            cache_key=None,
            scores=base_scores,
            factors={"architecture": f"baseline:{baseline_spec.digest[:12]}"},
        ),
        ArmRecord(
            arm_id="candidate",
            case_digests=case_digests,
            input_digest=input_digest,
            source_digest=source_digest,
            info_budget=info_budget,
            compute_budget={"params": cand_params},
            metric_name="shootout_score",
            metric_impl_digest=metric_digest,
            provenance="measured",
            cache_key=None,
            scores=cand_scores,
            factors={"architecture": f"candidate:{candidate_spec.digest[:12]}"},
        ),
        ArmRecord(
            arm_id="random_control",
            case_digests=case_digests,
            input_digest=input_digest,
            source_digest=source_digest,
            info_budget=info_budget,
            compute_budget={"params": ctrl_params},
            metric_name="shootout_score",
            metric_impl_digest=metric_digest,
            provenance="measured",
            cache_key=None,
            scores=ctrl_scores,
            factors={"architecture": f"random_control:{ctrl_spec.digest[:12]}"},
        ),
    )
    try:
        comparison = compare_arms(arms, credit_factor="architecture")
    except EvalError as exc:
        raise ArchError(str(exc), code="arch.shootout_eval_failed") from exc

    base_prof: ModelProfileReport | None = None
    cand_prof: ModelProfileReport | None = None
    ctrl_prof: ModelProfileReport | None = None
    if target is not None:
        inputs = (
            _make_sample_inputs(baseline_spec, seed=seed_int)
            if sample_inputs is None
            else sample_inputs
        )
        try:
            base_mod = build_module(baseline_spec, seed=seed_int)
            cand_mod = build_module(candidate_spec, seed=seed_int)
            ctrl_mod = build_module(ctrl_spec, seed=seed_int)
            base_prof = profile_model_on_target(base_mod, inputs, target=target)
            cand_prof = profile_model_on_target(cand_mod, inputs, target=target)
            ctrl_prof = profile_model_on_target(ctrl_mod, inputs, target=target)
        except TargetError as exc:
            raise ArchError(str(exc), code="arch.profile_failed") from exc

    base_mean = _scaled_mean(base_scores)
    cand_mean = _scaled_mean(cand_scores)
    ctrl_mean = _scaled_mean(ctrl_scores)
    gain_base = _scaled_mean(diff_cb)
    gain_ctrl = _scaled_mean(diff_cr)

    return ArchitectureShootoutResult(
        verdict=verdict,
        baseline_name=baseline_spec.name,
        candidate_name=candidate_spec.name,
        random_control_name=ctrl_spec.name,
        baseline_digest=baseline_spec.digest,
        candidate_digest=candidate_spec.digest,
        random_control_digest=ctrl_spec.digest,
        baseline_params=base_params,
        candidate_params=cand_params,
        random_control_params=ctrl_params,
        param_ratio=_canonical_zero(param_ratio),
        max_param_ratio=max_ratio,
        n_cases=n_cases,
        alpha=alpha_val,
        baseline_mean=base_mean,
        candidate_mean=cand_mean,
        random_control_mean=ctrl_mean,
        mean_gain_vs_baseline=gain_base,
        mean_gain_vs_random_control=gain_ctrl,
        eprocess_vs_baseline=eproc_cb,
        eprocess_baseline_vs_candidate=eproc_bc,
        eprocess_vs_random_control=eproc_cr,
        comparison=comparison,
        baseline_profile=base_prof,
        candidate_profile=cand_prof,
        random_control_profile=ctrl_prof,
    )


# --------------------------------------------------------------------------- 3. Lifecycle Pareto


def classify_equivalence_class(
    *,
    provenance_pathway: ProvenancePathway,
    exact_bit_verified: bool = False,
    exact_value_verified: bool = False,
    training_free_bound: float | None = None,
) -> EquivalenceClass:
    """Framework-computed equivalence class strictly separating exact vs empirical pathways.

    Refuses with ``ArchError(code="arch.equivalence_violation")`` if an empirical pathway
    (``"fitted"`` or ``"trained-short"``) attempts to claim ``exact_bit_verified`` or
    ``exact_value_verified``.
    """
    if type(provenance_pathway) is not str or provenance_pathway not in _PROVENANCE_SET:
        raise ArchError(
            f"provenance_pathway must be one of {list(PROVENANCE_PATHWAYS)}, "
            f"got {provenance_pathway!r}",
            code="arch.invalid",
        )
    bit_ok = _req_bool(exact_bit_verified, "exact_bit_verified")
    val_ok = _req_bool(exact_value_verified, "exact_value_verified")
    if training_free_bound is not None:
        _req_nonneg_float(training_free_bound, "training_free_bound")

    if provenance_pathway in ("fitted", "trained-short"):
        if bit_ok or val_ok:
            raise ArchError(
                f"provenance_pathway {provenance_pathway!r} cannot be placed in an exact-bit "
                f"or exact-value equivalence class",
                code="arch.equivalence_violation",
            )
        return provenance_pathway

    # authored or inherited
    if bit_ok:
        return "exact-bit"
    if val_ok:
        return "exact-value"
    return "approximate-training-free"


@dataclass(frozen=True)
class LifecycleCostBreakdown:
    """Verification-aware full lifecycle cost model.

    ``total_lifecycle_cost = construction_cost + evaluation_cost + verification_cost +
    n_uses * deployment_cost_per_use``.
    """

    construction_cost: float
    evaluation_cost: float
    verification_cost: float
    deployment_cost_per_use: float
    n_uses: int
    total_lifecycle_cost: float = field(init=False)

    def __post_init__(self) -> None:
        c_con = _req_nonneg_float(
            self.construction_cost, "LifecycleCostBreakdown.construction_cost"
        )
        c_eval = _req_nonneg_float(self.evaluation_cost, "LifecycleCostBreakdown.evaluation_cost")
        c_ver = _req_nonneg_float(
            self.verification_cost, "LifecycleCostBreakdown.verification_cost"
        )
        c_dep = _req_nonneg_float(
            self.deployment_cost_per_use, "LifecycleCostBreakdown.deployment_cost_per_use"
        )
        uses = _req_int(self.n_uses, "LifecycleCostBreakdown.n_uses", min_value=0)

        dep_total = float(uses) * c_dep
        if not math.isfinite(dep_total):
            raise ArchError(
                "n_uses * deployment_cost_per_use overflowed float64",
                code="arch.overflow",
            )
        try:
            total = math.fsum((c_con, c_eval, c_ver, dep_total))
        except OverflowError as exc:
            raise ArchError(
                "total_lifecycle_cost overflowed float64", code="arch.overflow"
            ) from exc
        if not math.isfinite(total):
            raise ArchError("total_lifecycle_cost overflowed float64", code="arch.overflow")

        object.__setattr__(self, "construction_cost", c_con)
        object.__setattr__(self, "evaluation_cost", c_eval)
        object.__setattr__(self, "verification_cost", c_ver)
        object.__setattr__(self, "deployment_cost_per_use", c_dep)
        object.__setattr__(self, "n_uses", uses)
        object.__setattr__(self, "total_lifecycle_cost", _canonical_zero(total))

    def to_json(self) -> dict[str, Any]:
        return {
            "construction_cost": self.construction_cost,
            "evaluation_cost": self.evaluation_cost,
            "verification_cost": self.verification_cost,
            "deployment_cost_per_use": self.deployment_cost_per_use,
            "n_uses": self.n_uses,
            "total_lifecycle_cost": self.total_lifecycle_cost,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> LifecycleCostBreakdown:
        if not isinstance(data, Mapping) or set(data) != _LIFECYCLE_KEYS:
            raise ArchError(
                f"LifecycleCostBreakdown JSON must have exact keys {sorted(_LIFECYCLE_KEYS)}",
                code="arch.invalid",
            )
        obj = cls(
            construction_cost=data["construction_cost"],
            evaluation_cost=data["evaluation_cost"],
            verification_cost=data["verification_cost"],
            deployment_cost_per_use=data["deployment_cost_per_use"],
            n_uses=data["n_uses"],
        )
        declared = _req_nonneg_float(
            data["total_lifecycle_cost"], "LifecycleCostBreakdown.total_lifecycle_cost"
        )
        if abs(declared - obj.total_lifecycle_cost) > 1e-9 * max(1.0, obj.total_lifecycle_cost):
            raise ArchError(
                f"LifecycleCostBreakdown.total_lifecycle_cost ({declared}) does not match "
                f"computed total ({obj.total_lifecycle_cost})",
                code="arch.invalid",
            )
        return obj


@dataclass(frozen=True)
class ParetoCandidate:
    """Candidate architecture evaluated on quality, hardware cost, and lifecycle economics."""

    candidate_id: str
    quality: float
    latency_ms: float
    peak_vram_bytes: int
    lifecycle_cost: LifecycleCostBreakdown
    provenance_pathway: ProvenancePathway
    exact_bit_verified: bool = False
    exact_value_verified: bool = False
    training_free_bound: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    equivalence_class: EquivalenceClass = field(init=False)

    def __post_init__(self) -> None:
        cid = _req_nonempty_str(self.candidate_id, "ParetoCandidate.candidate_id")
        qual = _req_finite_float(self.quality, "ParetoCandidate.quality")
        lat = _req_nonneg_float(self.latency_ms, "ParetoCandidate.latency_ms")
        vram = _req_int(self.peak_vram_bytes, "ParetoCandidate.peak_vram_bytes", min_value=0)
        if not isinstance(self.lifecycle_cost, LifecycleCostBreakdown):
            raise ArchError(
                f"ParetoCandidate.lifecycle_cost must be a LifecycleCostBreakdown, "
                f"got {type(self.lifecycle_cost).__name__}",
                code="arch.invalid",
            )
        tf_bound = (
            None
            if self.training_free_bound is None
            else _req_nonneg_float(self.training_free_bound, "ParetoCandidate.training_free_bound")
        )
        eq_class = classify_equivalence_class(
            provenance_pathway=self.provenance_pathway,
            exact_bit_verified=self.exact_bit_verified,
            exact_value_verified=self.exact_value_verified,
            training_free_bound=tf_bound,
        )
        if not isinstance(self.metadata, Mapping):
            raise ArchError(
                f"ParetoCandidate.metadata must be a mapping, got {type(self.metadata).__name__}",
                code="arch.invalid",
            )
        frozen_meta = _freeze_json_value(self.metadata, f"ParetoCandidate({cid!r}).metadata")

        object.__setattr__(self, "candidate_id", cid)
        object.__setattr__(self, "quality", qual)
        object.__setattr__(self, "latency_ms", lat)
        object.__setattr__(self, "peak_vram_bytes", vram)
        object.__setattr__(self, "training_free_bound", tf_bound)
        object.__setattr__(self, "metadata", frozen_meta)
        object.__setattr__(self, "equivalence_class", eq_class)

    @property
    def verification_cost(self) -> float:
        return self.lifecycle_cost.verification_cost

    @property
    def total_lifecycle_cost(self) -> float:
        return self.lifecycle_cost.total_lifecycle_cost

    def dominates(self, other: ParetoCandidate) -> bool:
        """Return True iff ``self`` Pareto-dominates ``other`` within the same equivalence class.

        Strictly returns ``False`` across different equivalence classes so empirically similar
        networks can NEVER dominate or merge into exact equivalence partitions.
        """
        if not isinstance(other, ParetoCandidate):
            raise ArchError(
                f"other must be a ParetoCandidate, got {type(other).__name__}",
                code="arch.invalid",
            )
        if self.equivalence_class != other.equivalence_class:
            return False

        ge_all = (
            self.quality >= other.quality
            and self.latency_ms <= other.latency_ms
            and self.peak_vram_bytes <= other.peak_vram_bytes
            and self.verification_cost <= other.verification_cost
            and self.total_lifecycle_cost <= other.total_lifecycle_cost
        )
        if not ge_all:
            return False
        return (
            self.quality > other.quality
            or self.latency_ms < other.latency_ms
            or self.peak_vram_bytes < other.peak_vram_bytes
            or self.verification_cost < other.verification_cost
            or self.total_lifecycle_cost < other.total_lifecycle_cost
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "quality": self.quality,
            "latency_ms": self.latency_ms,
            "peak_vram_bytes": self.peak_vram_bytes,
            "verification_cost": self.verification_cost,
            "total_lifecycle_cost": self.total_lifecycle_cost,
            "lifecycle_cost": self.lifecycle_cost.to_json(),
            "provenance_pathway": self.provenance_pathway,
            "equivalence_class": self.equivalence_class,
            "exact_bit_verified": self.exact_bit_verified,
            "exact_value_verified": self.exact_value_verified,
            "training_free_bound": self.training_free_bound,
            "metadata": _thaw_json_value(self.metadata),
        }


def _candidate_sort_key(c: ParetoCandidate) -> tuple[float, float, int, float, float, str]:
    return (
        -c.quality,
        c.latency_ms,
        c.peak_vram_bytes,
        c.verification_cost,
        c.total_lifecycle_cost,
        c.candidate_id,
    )


class ParetoArchive:
    """Non-dominated frontier archive strictly partitioned by :data:`EquivalenceClass`.

    Computes 5-objective Pareto frontiers over
    ``(quality [max], latency_ms [min], peak_vram_bytes [min], verification_cost [min],
    total_lifecycle_cost [min])`` independently within each equivalence class, never merging
    empirical pathways into exact equivalence partitions.
    """

    def __init__(self) -> None:
        self._frontiers: dict[EquivalenceClass, list[ParetoCandidate]] = {
            eq: [] for eq in EQUIVALENCE_CLASSES
        }
        self._all: list[ParetoCandidate] = []
        self._seen_ids: set[str] = set()

    def add(self, candidate: ParetoCandidate) -> bool:
        """Insert ``candidate`` into its equivalence-class frontier.

        Returns ``True`` if ``candidate`` is non-dominated and enters its partition's frontier,
        or ``False`` if it is dominated by an existing member of the same equivalence class.
        """
        if not isinstance(candidate, ParetoCandidate):
            raise ArchError(
                f"candidate must be a ParetoCandidate, got {type(candidate).__name__}",
                code="arch.invalid",
            )
        if candidate.candidate_id in self._seen_ids:
            raise ArchError(
                f"duplicate candidate_id {candidate.candidate_id!r} in ParetoArchive",
                code="arch.duplicate_candidate",
            )
        self._seen_ids.add(candidate.candidate_id)
        self._all.append(candidate)

        bucket = self._frontiers[candidate.equivalence_class]
        for existing in bucket:
            if existing.dominates(candidate):
                return False

        kept = [existing for existing in bucket if not candidate.dominates(existing)]
        kept.append(candidate)
        kept.sort(key=_candidate_sort_key)
        self._frontiers[candidate.equivalence_class] = kept
        return True

    def frontier(
        self,
        equivalence_class: EquivalenceClass | None = None,
    ) -> tuple[ParetoCandidate, ...]:
        """Return the non-dominated frontier for one equivalence class or all partitions."""
        if equivalence_class is not None:
            if type(equivalence_class) is not str or equivalence_class not in _EQUIVALENCE_SET:
                raise ArchError(
                    f"equivalence_class must be one of {list(EQUIVALENCE_CLASSES)}, "
                    f"got {equivalence_class!r}",
                    code="arch.invalid",
                )
            return tuple(self._frontiers[equivalence_class])
        combined: list[ParetoCandidate] = []
        for eq in EQUIVALENCE_CLASSES:
            combined.extend(self._frontiers[eq])
        return tuple(combined)

    def partitions(self) -> Mapping[EquivalenceClass, tuple[ParetoCandidate, ...]]:
        """Read-only mapping from equivalence class to its non-dominated frontier tuple."""
        return MappingProxyType(
            {eq: tuple(self._frontiers[eq]) for eq in EQUIVALENCE_CLASSES if self._frontiers[eq]}
        )

    def all_candidates(self) -> tuple[ParetoCandidate, ...]:
        """All candidates ever submitted to this archive (both frontier and dominated)."""
        return tuple(self._all)

    def to_json(self) -> dict[str, Any]:
        return {
            "n_total_candidates": len(self._all),
            "n_frontier_candidates": sum(len(v) for v in self._frontiers.values()),
            "partitions": {
                eq: [c.to_json() for c in self._frontiers[eq]]
                for eq in EQUIVALENCE_CLASSES
                if self._frontiers[eq]
            },
        }
