"""Local-equivalence transplants, Surgical Compilation Ladder, pre-flight teacher signal
audit, and mandatory 3-arm teacher ablation (INH.4, INH.12).

Reuses :func:`arah.eval.sequential.certification_sample_size`,
:func:`arah.eval.sequential.grapa_eprocess`,
:func:`arah.eval.shift.surrogate_paradox_check`,
:func:`arah.eval.shift.goodhart_chi2_bound`,
:func:`arah.eval.shift.linear_smoother_null_r2`, and
:func:`arah._exact.exact_diff_norms` with zero duplication and zero eager ``arah.store`` or
``fcntl`` imports (off-POSIX safe).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from arah._canonical import canonical_digest
from arah._exact import exact_diff_norms
from arah.errors import CompressionError, DonorError, EvalError
from arah.eval.sequential import EProcessResult, certification_sample_size, grapa_eprocess
from arah.eval.shift import (
    GoodhartBound,
    SurrogateParadoxResult,
    goodhart_chi2_bound,
    linear_smoother_null_r2,
    surrogate_paradox_check,
)

__all__ = [
    "InterfaceKind",
    "LocalEquivalenceResult",
    "SurgicalLadderResult",
    "SurgicalLadderRung",
    "SurgicalLadderRungReport",
    "TeacherSignalAudit",
    "ThreeArmTeacherAblationResult",
    "TransplantPlan",
    "audit_teacher_signal",
    "check_local_equivalence",
    "evaluate_surgical_ladder",
    "evaluate_three_arm_teacher_ablation",
    "plan_transplant",
]

InterfaceKind = Literal["identity", "permutation", "certified_rotation", "fitted"]

_EXACT_INTERFACE_KINDS = frozenset({"identity", "permutation", "certified_rotation"})
_ALL_INTERFACE_KINDS = _EXACT_INTERFACE_KINDS | {"fitted"}
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_MEAN_DOWNSCALE_THRESHOLD = math.ldexp(1.0, 512)


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _req_nonempty_str(value: object, name: str, *, code: str = "donor.transplant_invalid") -> str:
    if type(value) is not str or not value.strip():
        raise DonorError(f"{name} must be a non-empty str, got {value!r}", code=code)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DonorError(f"{name} must be valid UTF-8 (no lone surrogates)", code=code) from exc
    return value


def _req_hex64(value: object, name: str, *, code: str = "donor.transplant_invalid") -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise DonorError(
            f"{name} must be 64 lowercase hex characters, got {value!r}",
            code=code,
        )
    return value


def _req_finite_float(value: object, name: str, *, code: str = "donor.transplant_invalid") -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise DonorError(
            f"{name} must be a finite real number (not bool/complex), got {type(value).__name__}",
            code=code,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise DonorError(f"{name} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise DonorError(f"{name} must be finite, got {value!r}", code=code)
    return _canonical_zero(out)


def _req_nonneg_float(value: object, name: str, *, code: str = "donor.transplant_invalid") -> float:
    x = _req_finite_float(value, name, code=code)
    if x < 0.0:
        raise DonorError(f"{name} must be >= 0, got {x!r}", code=code)
    return x


def _req_open_unit_float(
    value: object, name: str, *, code: str = "donor.transplant_invalid"
) -> float:
    x = _req_finite_float(value, name, code=code)
    if not (0.0 < x < 1.0):
        raise DonorError(f"{name} must lie strictly in (0, 1), got {x!r}", code=code)
    return x


def _req_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    code: str = "donor.transplant_invalid",
) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise DonorError(f"{name} must be an int (not bool), got {type(value).__name__}", code=code)
    n = int(value)
    if min_value is not None and n < min_value:
        raise DonorError(f"{name} must be >= {min_value}, got {n}", code=code)
    return n


def _exact_mean(xs: Sequence[float]) -> float:
    max_abs = max(abs(x) for x in xs)
    if max_abs == 0.0:
        return 0.0
    if max_abs > _MEAN_DOWNSCALE_THRESHOLD:
        _, exp = math.frexp(max_abs)
        scale = math.ldexp(1.0, max(0, exp - 512))
        return _canonical_zero((math.fsum(x / scale for x in xs) / len(xs)) * scale)
    return _canonical_zero(math.fsum(xs) / len(xs))


def _as_real_float_tensor(value: object, label: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu()
    elif isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or np.iscomplexobj(value) or value.dtype.kind not in "iuf":
            raise DonorError(
                f"{label} must be a real numeric tensor/ndarray, got dtype {value.dtype}",
                code="donor.transplant_invalid",
            )
        t = torch.from_numpy(np.asarray(value, dtype=np.float64))
    else:
        raise DonorError(
            f"{label} must return a torch.Tensor (or numeric ndarray), got {type(value).__name__}",
            code="donor.transplant_invalid",
        )
    if t.dtype == torch.bool or t.is_complex():
        raise DonorError(
            f"{label} must be a real numeric tensor (not bool/complex), got {t.dtype}",
            code="donor.transplant_invalid",
        )
    if not t.is_floating_point():
        t = t.to(torch.float64)
    if not bool(torch.isfinite(t).all().item()):
        raise DonorError(
            f"{label} produced non-finite values (NaN or Inf)",
            code="donor.transplant_nonfinite",
        )
    return t


# ----------------------------------------------------------- Section 1: Local-Equivalence Checks


@dataclass(frozen=True)
class TransplantPlan:
    """Plan specifying a donor unit transplant and its interface map digests (INH.4)."""

    donor_digest: str
    unit_name: str
    interface_kind: InterfaceKind
    input_map_digest: str
    output_map_digest: str
    scope_note: str = "local-unit-only-not-whole-model"

    def __post_init__(self) -> None:
        _req_hex64(self.donor_digest, "TransplantPlan.donor_digest")
        _req_nonempty_str(self.unit_name, "TransplantPlan.unit_name")
        if self.interface_kind not in _ALL_INTERFACE_KINDS:
            raise DonorError(
                f"TransplantPlan.interface_kind must be one of {sorted(_ALL_INTERFACE_KINDS)}, "
                f"got {self.interface_kind!r}",
                code="donor.transplant_invalid",
            )
        _req_hex64(self.input_map_digest, "TransplantPlan.input_map_digest")
        _req_hex64(self.output_map_digest, "TransplantPlan.output_map_digest")
        _req_nonempty_str(self.scope_note, "TransplantPlan.scope_note")

    def to_json(self) -> dict[str, Any]:
        return {
            "donor_digest": self.donor_digest,
            "input_map_digest": self.input_map_digest,
            "interface_kind": self.interface_kind,
            "output_map_digest": self.output_map_digest,
            "scope_note": self.scope_note,
            "unit_name": self.unit_name,
        }

    def digest(self) -> str:
        return canonical_digest(self.to_json())


def plan_transplant(
    *,
    donor_digest: str,
    unit_name: str,
    interface_kind: InterfaceKind,
    input_map_digest: str,
    output_map_digest: str,
    scope_note: str = "local-unit-only-not-whole-model",
) -> TransplantPlan:
    """Construct a validated :class:`TransplantPlan` for local-equivalence verification."""
    return TransplantPlan(
        donor_digest=donor_digest,
        unit_name=unit_name,
        interface_kind=interface_kind,
        input_map_digest=input_map_digest,
        output_map_digest=output_map_digest,
        scope_note=scope_note,
    )


@dataclass(frozen=True)
class LocalEquivalenceResult:
    """Result of verifying local unit equivalence between donor and target on probes.

    ``whole_model_quality_claimed`` is ALWAYS ``False``: local equivalence never claims
    whole-model quality.
    """

    plan: TransplantPlan
    passed: bool
    claim_kind: Literal["exact", "empirical"]
    n_probes: int
    min_required_probes: int
    max_abs_diff: float
    max_rel_diff: float
    atol: float
    rtol: float
    alpha: float
    delta: float
    n_failed_probes: int
    failed_probe_indices: tuple[int, ...]
    whole_model_quality_claimed: Literal[False] = False
    scope_note: str = "local-unit-only-not-whole-model"

    def __post_init__(self) -> None:
        if not isinstance(self.plan, TransplantPlan):
            raise DonorError(
                "LocalEquivalenceResult.plan must be a TransplantPlan",
                code="donor.transplant_invalid",
            )
        if self.whole_model_quality_claimed is not False:
            raise DonorError(
                "LocalEquivalenceResult.whole_model_quality_claimed must ALWAYS be False; "
                "local equivalence never claims whole-model quality",
                code="donor.transplant_scope_violation",
            )
        if self.claim_kind not in ("exact", "empirical"):
            raise DonorError(
                f"LocalEquivalenceResult.claim_kind must be 'exact' or 'empirical', "
                f"got {self.claim_kind!r}",
                code="donor.transplant_invalid",
            )
        _req_nonempty_str(self.scope_note, "LocalEquivalenceResult.scope_note")

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "atol": self.atol,
            "claim_kind": self.claim_kind,
            "delta": self.delta,
            "failed_probe_indices": list(self.failed_probe_indices),
            "max_abs_diff": self.max_abs_diff,
            "max_rel_diff": self.max_rel_diff,
            "min_required_probes": self.min_required_probes,
            "n_failed_probes": self.n_failed_probes,
            "n_probes": self.n_probes,
            "passed": self.passed,
            "plan": self.plan.to_json(),
            "rtol": self.rtol,
            "scope_note": self.scope_note,
            "whole_model_quality_claimed": self.whole_model_quality_claimed,
        }


def check_local_equivalence(
    donor_unit_fn: Callable[[Any], Any],
    target_unit_fn: Callable[[Any], Any],
    probes: Sequence[Any] | torch.Tensor,
    *,
    plan: TransplantPlan,
    alpha: float = 0.05,
    delta: float = 0.05,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> LocalEquivalenceResult:
    """Verify local equivalence of a transplanted unit behind its interface maps (INH.4).

    * For exact interfaces (``"identity"``, ``"permutation"``, ``"certified_rotation"``),
      labels ``claim_kind="exact"``.
    * For ``"fitted"`` interfaces, enforces
      ``len(probes) >= certification_sample_size(alpha, delta).n_min``
      (``59`` at ``alpha=0.05, delta=0.05``) and labels ``claim_kind="empirical"``.
    * Always attaches ``whole_model_quality_claimed=False``.
    """
    if not callable(donor_unit_fn):
        raise DonorError("donor_unit_fn must be callable", code="donor.transplant_invalid")
    if not callable(target_unit_fn):
        raise DonorError("target_unit_fn must be callable", code="donor.transplant_invalid")
    if not isinstance(plan, TransplantPlan):
        raise DonorError(
            f"plan must be a TransplantPlan, got {type(plan).__name__}",
            code="donor.transplant_invalid",
        )
    a = _req_open_unit_float(alpha, "alpha")
    d = _req_open_unit_float(delta, "delta")
    abs_tol = _req_nonneg_float(atol, "atol")
    rel_tol = _req_nonneg_float(rtol, "rtol")

    if isinstance(probes, torch.Tensor):
        if probes.ndim < 1 or probes.shape[0] == 0:
            raise DonorError(
                "probes tensor must be at least 1-D and non-empty",
                code="donor.transplant_invalid",
            )
        probe_list: list[Any] = [probes[i] for i in range(probes.shape[0])]
    elif isinstance(probes, str | bytes) or not isinstance(probes, Sequence):
        raise DonorError(
            f"probes must be a non-empty sequence or tensor, got {type(probes).__name__}",
            code="donor.transplant_invalid",
        )
    else:
        probe_list = list(probes)
        if not probe_list:
            raise DonorError("probes must be non-empty", code="donor.transplant_invalid")

    n_probes = len(probe_list)
    if plan.interface_kind == "fitted":
        req_n = certification_sample_size(a, d).n_min
        if n_probes < req_n:
            raise DonorError(
                f"fitted transplant interface requires at least n_min={req_n} probes "
                f"for alpha={a:g}, delta={d:g}, got {n_probes}",
                code="donor.transplant_underpowered",
                hint=f"provide at least {req_n} independent probe inputs",
            )
        claim_kind: Literal["exact", "empirical"] = "empirical"
    else:
        req_n = 1
        claim_kind = "exact"

    max_abs = 0.0
    max_rel = 0.0
    failed_indices: list[int] = []

    with torch.no_grad():
        for idx, probe in enumerate(probe_list):
            y_d = _as_real_float_tensor(donor_unit_fn(probe), f"donor_unit_fn(probes[{idx}])")
            y_t = _as_real_float_tensor(target_unit_fn(probe), f"target_unit_fn(probes[{idx}])")
            if y_d.shape != y_t.shape:
                raise DonorError(
                    f"output shape mismatch at probe {idx}: donor {tuple(y_d.shape)} != "
                    f"target {tuple(y_t.shape)}",
                    code="donor.transplant_shape_mismatch",
                )
            try:
                norms = exact_diff_norms(y_d, y_t)
            except CompressionError as exc:
                err_code = (
                    "donor.transplant_overflow"
                    if exc.code == "compress.overflow"
                    else "donor.transplant_nonfinite"
                )
                raise DonorError(str(exc), code=err_code) from exc

            probe_max_abs = _canonical_zero(norms.max_abs.round_up())
            if probe_max_abs > max_abs:
                max_abs = probe_max_abs

            d_f64 = y_d.to(torch.float64)
            t_f64 = y_t.to(torch.float64)
            abs_err = (d_f64 - t_f64).abs()
            ref_abs = d_f64.abs()
            tol_tensor = abs_tol + rel_tol * ref_abs
            if bool((abs_err > tol_tensor).any().item()):
                failed_indices.append(idx)

            nonzero_ref = ref_abs > 0.0
            if bool(nonzero_ref.any().item()):
                rel_vals = abs_err[nonzero_ref] / ref_abs[nonzero_ref]
                probe_rel = float(rel_vals.max().item())
                if probe_rel > max_rel:
                    max_rel = probe_rel
            if bool(((~nonzero_ref) & (abs_err > 0.0)).any().item()):
                max_rel = math.inf

    return LocalEquivalenceResult(
        plan=plan,
        passed=(len(failed_indices) == 0),
        claim_kind=claim_kind,
        n_probes=n_probes,
        min_required_probes=req_n,
        max_abs_diff=_canonical_zero(max_abs),
        max_rel_diff=_canonical_zero(max_rel),
        atol=abs_tol,
        rtol=rel_tol,
        alpha=a,
        delta=d,
        n_failed_probes=len(failed_indices),
        failed_probe_indices=tuple(failed_indices),
        whole_model_quality_claimed=False,
        scope_note=plan.scope_note,
    )


# ------------------------------------------------------- Section 2: Surgical Compilation Ladder


@dataclass(frozen=True)
class SurgicalLadderRung:
    """Single rung on a progressive surgical subgraph compilation ladder."""

    name: str
    retained_params: int
    quality_metric: float
    latency_ms: float
    vram_bytes: int
    artifact_digest: str | None = None

    def __post_init__(self) -> None:
        _req_nonempty_str(self.name, "SurgicalLadderRung.name", code="donor.ladder_invalid")
        rp = _req_int(
            self.retained_params,
            "SurgicalLadderRung.retained_params",
            min_value=0,
            code="donor.ladder_invalid",
        )
        qm = _req_finite_float(
            self.quality_metric, "SurgicalLadderRung.quality_metric", code="donor.ladder_invalid"
        )
        lat = _req_nonneg_float(
            self.latency_ms, "SurgicalLadderRung.latency_ms", code="donor.ladder_invalid"
        )
        vram = _req_int(
            self.vram_bytes,
            "SurgicalLadderRung.vram_bytes",
            min_value=0,
            code="donor.ladder_invalid",
        )
        if self.artifact_digest is not None:
            _req_hex64(
                self.artifact_digest,
                "SurgicalLadderRung.artifact_digest",
                code="donor.ladder_invalid",
            )
        object.__setattr__(self, "retained_params", rp)
        object.__setattr__(self, "quality_metric", qm)
        object.__setattr__(self, "latency_ms", lat)
        object.__setattr__(self, "vram_bytes", vram)

    def to_json(self) -> dict[str, Any]:
        return {
            "artifact_digest": self.artifact_digest,
            "latency_ms": self.latency_ms,
            "name": self.name,
            "quality_metric": self.quality_metric,
            "retained_params": self.retained_params,
            "vram_bytes": self.vram_bytes,
        }


@dataclass(frozen=True)
class SurgicalLadderRungReport:
    """Evaluated metrics for one rung of the surgical compilation ladder."""

    name: str
    retained_params: int
    param_retention_ratio: float
    quality_metric: float
    quality_retention_ratio: float | None
    step_quality_drop: float
    relative_step_drop: float
    cumulative_quality_drop: float
    latency_ms: float
    speedup_vs_baseline: float | None
    vram_bytes: int
    vram_retention_ratio: float | None
    is_cliff: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "cumulative_quality_drop": self.cumulative_quality_drop,
            "is_cliff": self.is_cliff,
            "latency_ms": self.latency_ms,
            "name": self.name,
            "param_retention_ratio": self.param_retention_ratio,
            "quality_metric": self.quality_metric,
            "quality_retention_ratio": self.quality_retention_ratio,
            "relative_step_drop": self.relative_step_drop,
            "retained_params": self.retained_params,
            "speedup_vs_baseline": self.speedup_vs_baseline,
            "step_quality_drop": self.step_quality_drop,
            "vram_bytes": self.vram_bytes,
            "vram_retention_ratio": self.vram_retention_ratio,
        }


@dataclass(frozen=True)
class SurgicalLadderResult:
    """Complete evaluation of a progressive surgical compilation ladder with cliff detection."""

    rungs: tuple[SurgicalLadderRungReport, ...]
    baseline_name: str
    baseline_params: int
    baseline_quality: float
    cliff_drop_threshold: float
    min_retention_ratio: float | None
    higher_is_better: bool
    cliff_detected: bool
    cliff_detected_at_rung: str | None
    cliff_rungs: tuple[str, ...]
    best_safe_rung: str
    monotone_param_reduction: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "baseline_params": self.baseline_params,
            "baseline_quality": self.baseline_quality,
            "best_safe_rung": self.best_safe_rung,
            "cliff_detected": self.cliff_detected,
            "cliff_detected_at_rung": self.cliff_detected_at_rung,
            "cliff_drop_threshold": self.cliff_drop_threshold,
            "cliff_rungs": list(self.cliff_rungs),
            "higher_is_better": self.higher_is_better,
            "min_retention_ratio": self.min_retention_ratio,
            "monotone_param_reduction": self.monotone_param_reduction,
            "rungs": [r.to_json() for r in self.rungs],
        }


def evaluate_surgical_ladder(
    rungs: Sequence[SurgicalLadderRung],
    *,
    cliff_drop_threshold: float = 0.05,
    min_retention_ratio: float | None = None,
    higher_is_better: bool = True,
) -> SurgicalLadderResult:
    """Evaluate a progressive compression/extraction sequence (e.g. ``100% -> 50% -> 20% ->
    standalone``), tracking parameter retention, quality retention, latency, VRAM, and
    detecting accuracy cliffs (``cliff_detected_at_rung``)."""
    if isinstance(rungs, str | bytes) or not isinstance(rungs, Sequence) or len(rungs) == 0:
        raise DonorError(
            "rungs must be a non-empty sequence of SurgicalLadderRung",
            code="donor.ladder_invalid",
        )
    rung_list: list[SurgicalLadderRung] = []
    seen_names: set[str] = set()
    for idx, r in enumerate(rungs):
        if not isinstance(r, SurgicalLadderRung):
            raise DonorError(
                f"rungs[{idx}] must be a SurgicalLadderRung, got {type(r).__name__}",
                code="donor.ladder_invalid",
            )
        if r.name in seen_names:
            raise DonorError(f"duplicate ladder rung name {r.name!r}", code="donor.ladder_invalid")
        seen_names.add(r.name)
        rung_list.append(r)

    thresh = _req_nonneg_float(
        cliff_drop_threshold, "cliff_drop_threshold", code="donor.ladder_invalid"
    )
    min_ret = (
        None
        if min_retention_ratio is None
        else _req_finite_float(
            min_retention_ratio, "min_retention_ratio", code="donor.ladder_invalid"
        )
    )
    if min_ret is not None and not (0.0 < min_ret <= 1.0):
        raise DonorError(
            f"min_retention_ratio must lie in (0, 1], got {min_ret!r}",
            code="donor.ladder_invalid",
        )
    if type(higher_is_better) is not bool:
        raise DonorError(
            f"higher_is_better must be a bool, got {type(higher_is_better).__name__}",
            code="donor.ladder_invalid",
        )

    base = rung_list[0]
    if base.retained_params <= 0:
        raise DonorError(
            "baseline (first) rung retained_params must be > 0",
            code="donor.ladder_invalid",
        )

    def _safe_ratio(num: int | float, den: int | float, label: str) -> float:
        try:
            ratio = num / den
        except OverflowError as exc:
            raise DonorError(
                f"{label} overflowed float64", code="donor.transplant_overflow"
            ) from exc
        if not math.isfinite(ratio):
            raise DonorError(f"{label} overflowed float64", code="donor.transplant_overflow")
        return _canonical_zero(ratio)

    base_q = base.quality_metric
    base_scale = abs(base_q)
    reports: list[SurgicalLadderRungReport] = []
    cliff_rungs: list[str] = []
    monotone = True

    for idx, r in enumerate(rung_list):
        if idx > 0 and r.retained_params > rung_list[idx - 1].retained_params:
            monotone = False

        param_ratio = _safe_ratio(r.retained_params, base.retained_params, "param_retention_ratio")

        if higher_is_better:
            q_ret: float | None = (
                _safe_ratio(r.quality_metric, base_q, "quality_retention_ratio")
                if base_q > 0.0
                else None
            )
            raw_step_drop = (
                0.0 if idx == 0 else rung_list[idx - 1].quality_metric - r.quality_metric
            )
            raw_cum_drop = base_q - r.quality_metric
        else:
            q_ret = (
                _safe_ratio(base_q, r.quality_metric, "quality_retention_ratio")
                if (base_q > 0.0 and r.quality_metric > 0.0)
                else None
            )
            raw_step_drop = (
                0.0 if idx == 0 else r.quality_metric - rung_list[idx - 1].quality_metric
            )
            raw_cum_drop = r.quality_metric - base_q

        if not math.isfinite(raw_step_drop):
            raise DonorError(
                f"step_quality_drop overflowed float64 at rung {r.name!r}",
                code="donor.transplant_overflow",
            )
        if not math.isfinite(raw_cum_drop):
            raise DonorError(
                f"cumulative_quality_drop overflowed float64 at rung {r.name!r}",
                code="donor.transplant_overflow",
            )
        step_drop = _canonical_zero(raw_step_drop)
        cum_drop = _canonical_zero(raw_cum_drop)

        rel_step_drop = (
            _safe_ratio(step_drop, base_scale, "relative_step_drop")
            if base_scale > 0.0
            else step_drop
        )
        speedup = (
            _safe_ratio(base.latency_ms, r.latency_ms, "speedup_vs_baseline")
            if (r.latency_ms > 0.0 and base.latency_ms > 0.0)
            else None
        )
        vram_ratio = (
            _safe_ratio(r.vram_bytes, base.vram_bytes, "vram_retention_ratio")
            if base.vram_bytes > 0
            else None
        )

        is_cliff = False
        if idx > 0:
            if rel_step_drop > thresh:
                is_cliff = True
            if min_ret is not None and q_ret is not None and q_ret < min_ret:
                is_cliff = True
        if is_cliff:
            cliff_rungs.append(r.name)

        reports.append(
            SurgicalLadderRungReport(
                name=r.name,
                retained_params=r.retained_params,
                param_retention_ratio=param_ratio,
                quality_metric=r.quality_metric,
                quality_retention_ratio=q_ret,
                step_quality_drop=step_drop,
                relative_step_drop=rel_step_drop,
                cumulative_quality_drop=cum_drop,
                latency_ms=r.latency_ms,
                speedup_vs_baseline=speedup,
                vram_bytes=r.vram_bytes,
                vram_retention_ratio=vram_ratio,
                is_cliff=is_cliff,
            )
        )

    first_cliff = cliff_rungs[0] if cliff_rungs else None
    best_safe = base.name
    for rep in reports:
        if rep.is_cliff:
            break
        best_safe = rep.name

    return SurgicalLadderResult(
        rungs=tuple(reports),
        baseline_name=base.name,
        baseline_params=base.retained_params,
        baseline_quality=base_q,
        cliff_drop_threshold=thresh,
        min_retention_ratio=min_ret,
        higher_is_better=higher_is_better,
        cliff_detected=bool(cliff_rungs),
        cliff_detected_at_rung=first_cliff,
        cliff_rungs=tuple(cliff_rungs),
        best_safe_rung=best_safe,
        monotone_param_reduction=monotone,
    )


# ----------------------------------------- Section 3: Teacher Signal Audit & 3-Arm Ablation


@dataclass(frozen=True)
class TeacherSignalAudit:
    """Pre-flight teacher signal audit before distillation (INH.12)."""

    rho_teacher_surrogate: float
    rho_surrogate_truth: float
    paradox_check: SurrogateParadoxResult
    sign_guaranteed: bool
    rho_teacher_truth_lower: float
    rho_teacher_truth_upper: float
    linear_null_r2: float | None
    goodhart_bound: GoodhartBound | None
    passed: bool
    recommendation: str
    pathway: Literal["trained"] = "trained"
    teacher_kl_excess_floor: float | None = None
    coverage_generalization_floor: float | None = None
    p_seen: float | None = None
    ood_risk: float | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "goodhart_bound": (
                None
                if self.goodhart_bound is None
                else {
                    "catastrophic_kl_risk": self.goodhart_bound.catastrophic_kl_risk,
                    "chi2": self.goodhart_bound.chi2,
                    "chi2_gap_bound": self.goodhart_bound.chi2_gap_bound,
                    "kish_ess": self.goodhart_bound.kish_ess,
                    "kl": self.goodhart_bound.kl,
                    "relative_ess": self.goodhart_bound.relative_ess,
                    "subgaussian_kl_bound": self.goodhart_bound.subgaussian_kl_bound,
                }
            ),
            "linear_null_r2": self.linear_null_r2,
            "passed": self.passed,
            "pathway": self.pathway,
            "recommendation": self.recommendation,
            "rho_surrogate_truth": self.rho_surrogate_truth,
            "rho_teacher_surrogate": self.rho_teacher_surrogate,
            "rho_teacher_truth_lower": self.rho_teacher_truth_lower,
            "rho_teacher_truth_upper": self.rho_teacher_truth_upper,
            "sign_guaranteed": self.sign_guaranteed,
        }
        if self.teacher_kl_excess_floor is not None:
            out["teacher_kl_excess_floor"] = self.teacher_kl_excess_floor
        if self.coverage_generalization_floor is not None:
            out["coverage_generalization_floor"] = self.coverage_generalization_floor
        if self.p_seen is not None:
            out["p_seen"] = self.p_seen
        if self.ood_risk is not None:
            out["ood_risk"] = self.ood_risk
        return out


def _check_prob_dist_1d(values: object, name: str) -> list[float]:
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool or values.is_complex():
            raise DonorError(
                f"{name} must be a real numeric tensor (not bool/complex), got {values.dtype}",
                code="donor.teacher_audit_invalid",
            )
        if values.ndim != 1 or values.numel() == 0:
            raise DonorError(
                f"{name} tensor must be non-empty 1-D, got shape {tuple(values.shape)}",
                code="donor.teacher_audit_invalid",
            )
        raw: Sequence[Any] = values.detach().to("cpu", dtype=torch.float64).tolist()
    elif isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or np.iscomplexobj(values) or values.dtype.kind not in "fiu":
            raise DonorError(
                f"{name} ndarray must be real numeric (not bool/complex), got {values.dtype}",
                code="donor.teacher_audit_invalid",
            )
        if values.ndim != 1 or values.size == 0:
            raise DonorError(
                f"{name} ndarray must be non-empty 1-D, got shape {values.shape}",
                code="donor.teacher_audit_invalid",
            )
        raw = values.tolist()
    elif isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise DonorError(
            f"{name} must be a non-empty 1-D probability sequence, got {type(values).__name__}",
            code="donor.teacher_audit_invalid",
        )
    else:
        raw = values
        if len(raw) == 0:
            raise DonorError(f"{name} must be non-empty", code="donor.teacher_audit_invalid")
    probs = [
        _req_nonneg_float(v, f"{name}[{i}]", code="donor.teacher_audit_invalid")
        for i, v in enumerate(raw)
    ]
    total = math.fsum(probs)
    if abs(total - 1.0) > 1e-6:
        raise DonorError(
            f"{name} must sum to 1.0 within 1e-6, got {total!r}",
            code="donor.teacher_audit_invalid",
        )
    return probs


def audit_teacher_signal(
    rho_teacher_surrogate: float,
    rho_surrogate_truth: float,
    *,
    hat_matrix: Any | None = None,
    q_weights: Any | None = None,
    p0_weights: Any | None = None,
    error_std: float | None = None,
    true_probs: Any | None = None,
    teacher_probs: Any | None = None,
    p_seen: float | None = None,
    ood_risk: float | None = None,
) -> TeacherSignalAudit:
    """Audit teacher-to-truth correlation via :func:`~arah.eval.shift.surrogate_paradox_check`
    BEFORE distillation (INH.12).

    Optionally also computes:
    * :func:`~arah.eval.shift.linear_smoother_null_r2` (when ``hat_matrix`` is supplied);
    * :func:`~arah.eval.shift.goodhart_chi2_bound` (when ``q_weights``, ``p0_weights``, and
      ``error_std`` are supplied);
    * exact teacher KL excess risk floor ``D_KL(p || q_T)`` (when ``true_probs`` and
      ``teacher_probs`` are supplied);
    * finite-corpus coverage generalization floor ``(1 - p_seen) * R_ood`` (when ``p_seen``
      and ``ood_risk`` are supplied).
    """
    paradox = surrogate_paradox_check(rho_teacher_surrogate, rho_surrogate_truth)

    null_r2: float | None = None
    if hat_matrix is not None:
        null_r2 = _canonical_zero(linear_smoother_null_r2(hat_matrix))

    goodhart: GoodhartBound | None = None
    gh_args = (q_weights is not None, p0_weights is not None, error_std is not None)
    if any(gh_args):
        if not all(gh_args):
            raise DonorError(
                "q_weights, p0_weights, and error_std must all be provided together for "
                "Goodhart audit",
                code="donor.teacher_audit_invalid",
            )
        assert q_weights is not None
        assert p0_weights is not None
        assert error_std is not None
        goodhart = goodhart_chi2_bound(q_weights, p0_weights, error_std)

    teacher_kl_floor: float | None = None
    if (true_probs is not None) or (teacher_probs is not None):
        if true_probs is None or teacher_probs is None:
            raise DonorError(
                "true_probs and teacher_probs must both be provided together for teacher KL floor",
                code="donor.teacher_audit_invalid",
            )
        p_vec = _check_prob_dist_1d(true_probs, "true_probs")
        qt_vec = _check_prob_dist_1d(teacher_probs, "teacher_probs")
        if len(p_vec) != len(qt_vec):
            raise DonorError(
                f"true_probs length ({len(p_vec)}) must equal teacher_probs length ({len(qt_vec)})",
                code="donor.teacher_audit_invalid",
            )
        kl_terms: list[float] = []
        for pi, qti in zip(p_vec, qt_vec, strict=True):
            if pi == 0.0:
                continue
            if qti == 0.0:
                raise DonorError(
                    "teacher_probs assigns zero probability where true_probs has positive "
                    "support (D_KL(p || q_T) = +inf)",
                    code="donor.teacher_support",
                )
            term = pi * (math.log(pi) - math.log(qti))
            if not math.isfinite(term):
                raise DonorError(
                    "teacher_kl_excess_floor overflowed float64",
                    code="donor.transplant_overflow",
                )
            kl_terms.append(term)
        try:
            kl_sum = math.fsum(kl_terms)
        except OverflowError as exc:
            raise DonorError(
                "teacher_kl_excess_floor overflowed float64",
                code="donor.transplant_overflow",
            ) from exc
        if not math.isfinite(kl_sum):
            raise DonorError(
                "teacher_kl_excess_floor overflowed float64",
                code="donor.transplant_overflow",
            )
        teacher_kl_floor = _canonical_zero(max(0.0, kl_sum))

    cov_floor: float | None = None
    checked_p_seen: float | None = None
    checked_ood_risk: float | None = None
    if (p_seen is not None) or (ood_risk is not None):
        if p_seen is None or ood_risk is None:
            raise DonorError(
                "p_seen and ood_risk must both be provided together for finite-corpus "
                "coverage floor",
                code="donor.teacher_audit_invalid",
            )
        checked_p_seen = _req_finite_float(p_seen, "p_seen", code="donor.teacher_audit_invalid")
        if not (0.0 <= checked_p_seen <= 1.0):
            raise DonorError(
                f"p_seen must lie in [0, 1], got {checked_p_seen!r}",
                code="donor.teacher_audit_invalid",
            )
        checked_ood_risk = _req_nonneg_float(
            ood_risk, "ood_risk", code="donor.teacher_audit_invalid"
        )
        raw_cov = (1.0 - checked_p_seen) * checked_ood_risk
        if not math.isfinite(raw_cov):
            raise DonorError(
                "coverage_generalization_floor overflowed float64",
                code="donor.transplant_overflow",
            )
        cov_floor = _canonical_zero(raw_cov)

    passed = paradox.sign_guaranteed and (goodhart is None or not goodhart.catastrophic_kl_risk)
    if not paradox.sign_guaranteed:
        rec = (
            "refuse single-input teacher surrogate distillation: rho_TS^2 + rho_SY^2 <= 1 "
            "(surrogate-paradox cone permits sign reversal); use richer intermediate/multi-context "
            "representations or direct ground-truth supervision"
        )
    elif goodhart is not None and goodhart.catastrophic_kl_risk:
        rec = (
            "catastrophic chi2/KL Goodhart risk detected on teacher selection weights; "
            "soften selection weights or increase target coverage before distillation"
        )
    else:
        rec = (
            "teacher signal passes surrogate-paradox sign barrier; proceed with mandatory "
            "3-arm teacher ablation on pathway='trained'"
        )

    return TeacherSignalAudit(
        rho_teacher_surrogate=_canonical_zero(paradox.rho_ts),
        rho_surrogate_truth=_canonical_zero(paradox.rho_sy),
        paradox_check=paradox,
        sign_guaranteed=paradox.sign_guaranteed,
        rho_teacher_truth_lower=_canonical_zero(paradox.rho_ty_lower),
        rho_teacher_truth_upper=_canonical_zero(paradox.rho_ty_upper),
        linear_null_r2=null_r2,
        goodhart_bound=goodhart,
        passed=passed,
        recommendation=rec,
        pathway="trained",
        teacher_kl_excess_floor=teacher_kl_floor,
        coverage_generalization_floor=cov_floor,
        p_seen=checked_p_seen,
        ood_risk=checked_ood_risk,
    )


@dataclass(frozen=True)
class ThreeArmTeacherAblationResult:
    """Mandatory 3-arm teacher ablation on the explicitly labelled ``pathway='trained'`` (INH.12).

    Compares ``ground_truth_only`` vs ``unfiltered_teacher`` vs ``soft_weighted_teacher`` at
    matched budget. Can NEVER be labelled ``pathway='written'``.
    """

    pathway: Literal["trained"]
    teacher_digest: str
    student_init_digest: str
    data_digest: str
    teacher_cache_digest: str
    n_items: int
    ground_truth_only_mean: float
    unfiltered_teacher_mean: float
    soft_weighted_teacher_mean: float
    unfiltered_beats_ground_truth: bool
    soft_weighted_beats_ground_truth: bool
    soft_weighted_beats_unfiltered: bool
    teacher_beats_ground_truth: bool
    filtering_verdict: Literal["helped", "hurt", "neutral"]
    winner: Literal["ground_truth_only", "unfiltered_teacher", "soft_weighted_teacher"]
    unfiltered_vs_gt_eprocess: EProcessResult | None = None
    soft_vs_gt_eprocess: EProcessResult | None = None
    soft_vs_unfiltered_eprocess: EProcessResult | None = None
    unfiltered_vs_gt_significant: bool = False
    soft_vs_gt_significant: bool = False
    soft_vs_unfiltered_significant: bool = False
    teacher_audit: TeacherSignalAudit | None = None
    trainable_regions: tuple[str, ...] = ()
    seed: int = 0
    alpha: float = 0.05
    higher_is_better: bool = True

    def __post_init__(self) -> None:
        if self.pathway != "trained":
            raise DonorError(
                f"distillation / teacher ablation requires pathway='trained', "
                f"got {self.pathway!r}; a distilled model can NEVER be presented as written",
                code="donor.distill_not_written",
            )
        if type(self.higher_is_better) is not bool:
            raise DonorError(
                f"higher_is_better must be a bool, got {type(self.higher_is_better).__name__}",
                code="donor.ablation_invalid",
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "data_digest": self.data_digest,
            "filtering_verdict": self.filtering_verdict,
            "ground_truth_only_mean": self.ground_truth_only_mean,
            "higher_is_better": self.higher_is_better,
            "n_items": self.n_items,
            "pathway": self.pathway,
            "seed": self.seed,
            "soft_vs_gt_eprocess": (
                None if self.soft_vs_gt_eprocess is None else self.soft_vs_gt_eprocess.to_json()
            ),
            "soft_vs_gt_significant": self.soft_vs_gt_significant,
            "soft_vs_unfiltered_eprocess": (
                None
                if self.soft_vs_unfiltered_eprocess is None
                else self.soft_vs_unfiltered_eprocess.to_json()
            ),
            "soft_vs_unfiltered_significant": self.soft_vs_unfiltered_significant,
            "soft_weighted_beats_ground_truth": self.soft_weighted_beats_ground_truth,
            "soft_weighted_beats_unfiltered": self.soft_weighted_beats_unfiltered,
            "soft_weighted_teacher_mean": self.soft_weighted_teacher_mean,
            "student_init_digest": self.student_init_digest,
            "teacher_audit": None if self.teacher_audit is None else self.teacher_audit.to_json(),
            "teacher_beats_ground_truth": self.teacher_beats_ground_truth,
            "teacher_cache_digest": self.teacher_cache_digest,
            "teacher_digest": self.teacher_digest,
            "trainable_regions": list(self.trainable_regions),
            "unfiltered_beats_ground_truth": self.unfiltered_beats_ground_truth,
            "unfiltered_teacher_mean": self.unfiltered_teacher_mean,
            "unfiltered_vs_gt_eprocess": (
                None
                if self.unfiltered_vs_gt_eprocess is None
                else self.unfiltered_vs_gt_eprocess.to_json()
            ),
            "unfiltered_vs_gt_significant": self.unfiltered_vs_gt_significant,
            "winner": self.winner,
        }


def _parse_arm(
    value: Sequence[float] | float, name: str
) -> tuple[Literal["scalar", "sequence"], list[float]]:
    if isinstance(value, bool | np.bool_):
        raise DonorError(f"{name} must not be bool", code="donor.ablation_invalid")
    if isinstance(value, int | float | np.integer | np.floating):
        return "scalar", [_req_finite_float(value, name, code="donor.ablation_invalid")]
    if isinstance(value, str | bytes) or not isinstance(value, Sequence | np.ndarray):
        raise DonorError(
            f"{name} must be a finite number or non-empty 1-D numeric sequence, "
            f"got {type(value).__name__}",
            code="donor.ablation_invalid",
        )
    if isinstance(value, np.ndarray) and value.ndim != 1:
        raise DonorError(
            f"{name} ndarray must be 1-D, got shape {value.shape}",
            code="donor.ablation_invalid",
        )
    out = [
        _req_finite_float(v, f"{name}[{i}]", code="donor.ablation_invalid")
        for i, v in enumerate(value)
    ]
    if not out:
        raise DonorError(f"{name} must be non-empty", code="donor.ablation_invalid")
    return "sequence", out


def evaluate_three_arm_teacher_ablation(
    ground_truth_only: Sequence[float] | float,
    unfiltered_teacher: Sequence[float] | float,
    soft_weighted_teacher: Sequence[float] | float,
    *,
    teacher_digest: str,
    student_init_digest: str,
    data_digest: str,
    teacher_cache_digest: str,
    trainable_regions: Sequence[str] = (),
    seed: int = 0,
    alpha: float = 0.05,
    low: float = -1.0,
    high: float = 1.0,
    teacher_audit: TeacherSignalAudit | None = None,
    pathway: Literal["trained"] = "trained",
    higher_is_better: bool = True,
) -> ThreeArmTeacherAblationResult:
    """Enforce the mandatory 3-arm teacher ablation (``ground_truth_only``,
    ``unfiltered_teacher``, ``soft_weighted_teacher``) on ``pathway='trained'`` (INH.12).

    Refuses ``pathway != 'trained'`` with ``DonorError(code='donor.distill_not_written')``.
    When ``higher_is_better=False`` (e.g., loss/MSE metrics), paired-difference signs and
    winner/verdict comparisons are inverted so lower values are better.
    """
    if pathway != "trained":
        raise DonorError(
            f"teacher distillation ablation must use pathway='trained', got {pathway!r}; "
            "a distilled model can NEVER be presented as written",
            code="donor.distill_not_written",
        )
    if type(higher_is_better) is not bool:
        raise DonorError(
            f"higher_is_better must be a bool, got {type(higher_is_better).__name__}",
            code="donor.ablation_invalid",
        )
    t_dig = _req_hex64(teacher_digest, "teacher_digest", code="donor.ablation_invalid")
    s_dig = _req_hex64(student_init_digest, "student_init_digest", code="donor.ablation_invalid")
    d_dig = _req_hex64(data_digest, "data_digest", code="donor.ablation_invalid")
    c_dig = _req_hex64(teacher_cache_digest, "teacher_cache_digest", code="donor.ablation_invalid")
    sd = _req_int(seed, "seed", code="donor.ablation_invalid")
    a = _req_open_unit_float(alpha, "alpha", code="donor.ablation_invalid")
    lo = _req_finite_float(low, "low", code="donor.ablation_invalid")
    hi = _req_finite_float(high, "high", code="donor.ablation_invalid")
    if not (lo < 0.0 < hi):
        raise DonorError(
            f"e-process bounds must satisfy low < 0 < high, got [{lo!r}, {hi!r}]",
            code="donor.ablation_invalid",
        )
    if teacher_audit is not None and not isinstance(teacher_audit, TeacherSignalAudit):
        raise DonorError(
            "teacher_audit must be a TeacherSignalAudit or None",
            code="donor.ablation_invalid",
        )
    if isinstance(trainable_regions, str | bytes) or not isinstance(trainable_regions, Sequence):
        raise DonorError(
            "trainable_regions must be a sequence of non-empty strings",
            code="donor.ablation_invalid",
        )
    regions = tuple(
        _req_nonempty_str(r, f"trainable_regions[{i}]", code="donor.ablation_invalid")
        for i, r in enumerate(trainable_regions)
    )

    k_gt, gt_vals = _parse_arm(ground_truth_only, "ground_truth_only")
    k_un, un_vals = _parse_arm(unfiltered_teacher, "unfiltered_teacher")
    k_sw, sw_vals = _parse_arm(soft_weighted_teacher, "soft_weighted_teacher")
    if not (k_gt == k_un == k_sw):
        raise DonorError(
            "ground_truth_only, unfiltered_teacher, and soft_weighted_teacher must all be scalars "
            "or all be equal-length sequences",
            code="donor.ablation_invalid",
        )
    if not (len(gt_vals) == len(un_vals) == len(sw_vals)):
        raise DonorError(
            f"all three arms must have equal length, got "
            f"{len(gt_vals)}, {len(un_vals)}, {len(sw_vals)}",
            code="donor.ablation_invalid",
        )

    n = len(gt_vals)
    gt_mean = _exact_mean(gt_vals)
    un_mean = _exact_mean(un_vals)
    sw_mean = _exact_mean(sw_vals)

    un_vs_gt_ep: EProcessResult | None = None
    sw_vs_gt_ep: EProcessResult | None = None
    sw_vs_un_ep: EProcessResult | None = None
    un_vs_gt_sig = False
    sw_vs_gt_sig = False
    sw_vs_un_sig = False

    if k_gt == "sequence":

        def _paired(xs: list[float], ys: list[float], label: str) -> list[float]:
            out: list[float] = []
            for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
                diff = _canonical_zero(x - y)
                if not math.isfinite(diff):
                    raise DonorError(
                        f"{label}[{i}] difference overflowed float64",
                        code="donor.ablation_invalid",
                    )
                out.append(diff)
            return out

        try:
            if higher_is_better:
                un_vs_gt_deltas = _paired(un_vals, gt_vals, "unfiltered - ground_truth")
                sw_vs_gt_deltas = _paired(sw_vals, gt_vals, "soft_weighted - ground_truth")
                sw_vs_un_deltas = _paired(sw_vals, un_vals, "soft_weighted - unfiltered")
            else:
                un_vs_gt_deltas = _paired(gt_vals, un_vals, "ground_truth - unfiltered")
                sw_vs_gt_deltas = _paired(gt_vals, sw_vals, "ground_truth - soft_weighted")
                sw_vs_un_deltas = _paired(un_vals, sw_vals, "unfiltered - soft_weighted")

            un_vs_gt_ep = grapa_eprocess(
                un_vs_gt_deltas,
                alpha=a,
                mu0=0.0,
                low=lo,
                high=hi,
            )
            sw_vs_gt_ep = grapa_eprocess(
                sw_vs_gt_deltas,
                alpha=a,
                mu0=0.0,
                low=lo,
                high=hi,
            )
            sw_vs_un_ep = grapa_eprocess(
                sw_vs_un_deltas,
                alpha=a,
                mu0=0.0,
                low=lo,
                high=hi,
            )
        except EvalError as exc:
            raise DonorError(
                f"3-arm e-process evaluation failed: {exc}",
                code="donor.ablation_invalid",
                hint=exc.hint,
            ) from exc
        un_vs_gt_sig = un_vs_gt_ep.rejected
        sw_vs_gt_sig = sw_vs_gt_ep.rejected
        sw_vs_un_sig = sw_vs_un_ep.rejected

    if higher_is_better:
        un_beats_gt = un_mean > gt_mean
        sw_beats_gt = sw_mean > gt_mean
        sw_beats_un = sw_mean > un_mean
        sw_worse_than_un = sw_mean < un_mean
    else:
        un_beats_gt = un_mean < gt_mean
        sw_beats_gt = sw_mean < gt_mean
        sw_beats_un = sw_mean < un_mean
        sw_worse_than_un = sw_mean > un_mean
    teacher_beats_gt = un_beats_gt or sw_beats_gt

    if sw_beats_un:
        filtering_verdict: Literal["helped", "hurt", "neutral"] = "helped"
    elif sw_worse_than_un:
        filtering_verdict = "hurt"
    else:
        filtering_verdict = "neutral"

    # Deterministic tie-breaking preferring simpler ground_truth_only on exact tie
    arms: list[
        tuple[
            float, int, Literal["ground_truth_only", "unfiltered_teacher", "soft_weighted_teacher"]
        ]
    ] = [
        (gt_mean if higher_is_better else -gt_mean, 2, "ground_truth_only"),
        (un_mean if higher_is_better else -un_mean, 1, "unfiltered_teacher"),
        (sw_mean if higher_is_better else -sw_mean, 0, "soft_weighted_teacher"),
    ]
    winner = max(arms, key=lambda item: (item[0], item[1]))[2]

    return ThreeArmTeacherAblationResult(
        pathway="trained",
        teacher_digest=t_dig,
        student_init_digest=s_dig,
        data_digest=d_dig,
        teacher_cache_digest=c_dig,
        n_items=n,
        ground_truth_only_mean=gt_mean,
        unfiltered_teacher_mean=un_mean,
        soft_weighted_teacher_mean=sw_mean,
        unfiltered_beats_ground_truth=un_beats_gt,
        soft_weighted_beats_ground_truth=sw_beats_gt,
        soft_weighted_beats_unfiltered=sw_beats_un,
        teacher_beats_ground_truth=teacher_beats_gt,
        filtering_verdict=filtering_verdict,
        winner=winner,
        unfiltered_vs_gt_eprocess=un_vs_gt_ep,
        soft_vs_gt_eprocess=sw_vs_gt_ep,
        soft_vs_unfiltered_eprocess=sw_vs_un_ep,
        unfiltered_vs_gt_significant=un_vs_gt_sig,
        soft_vs_gt_significant=sw_vs_gt_sig,
        soft_vs_unfiltered_significant=sw_vs_un_sig,
        teacher_audit=teacher_audit,
        trainable_regions=regions,
        seed=sd,
        alpha=a,
        higher_is_better=higher_is_better,
    )
