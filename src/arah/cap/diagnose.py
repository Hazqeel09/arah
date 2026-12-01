"""Scoped, evidence-gated capacity diagnostics and ERT-style editability scoring.

Every verdict in this module is strictly scoped to the tested ``probe_class_scope`` and
refuses to overclaim universal representation impossibility or push bloat onto compact,
task-conditionally sparse models.

Off-POSIX safe: pure Python stdlib + NumPy (zero eager imports of ``arah.store``,
``fcntl``, or ``torch``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import CanonicalFormError, CanonicalTypeError, CapacityError

__all__ = [
    "CapacityDiagnosis",
    "CapacityVerdict",
    "compute_editability_score",
    "diagnose_capacity",
]

_INVALID = "cap.invalid"
_SPARSITY_THRESHOLD = 0.8
_LOO_RATIO_THRESHOLD = 1.5
_LOO_TRAIN_FLOOR = 1e-12
_NONLINEAR_IMPROVEMENT_RATIO = 0.85


# --- strict validation helpers -----------------------------------------------------------


def _invalid(message: str, *, hint: str | None = None) -> CapacityError:
    return CapacityError(message, code=_INVALID, hint=hint)


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise _invalid(f"{name} must be a finite real number, got {type(value).__name__}")
    try:
        x = float(value)
    except OverflowError as exc:
        raise _invalid(f"{name} overflows float64, got {value!r}") from exc
    if not math.isfinite(x):
        raise _invalid(f"{name} must be finite, got {x!r}")
    return x + 0.0


def _nonneg_float(value: object, name: str) -> float:
    x = _finite_float(value, name)
    if x < 0.0:
        raise _invalid(f"{name} must be >= 0, got {x!r}")
    return x


def _unit_float(value: object, name: str) -> float:
    x = _finite_float(value, name)
    if not (0.0 <= x <= 1.0):
        raise _invalid(f"{name} must lie in [0, 1], got {x!r}")
    return x


def _pos_int(value: object, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise _invalid(f"{name} must be a positive int, got {type(value).__name__}")
    n = int(value)
    if n < 1:
        raise _invalid(f"{name} must be >= 1, got {n}")
    try:
        f = float(n)
    except OverflowError as exc:
        raise _invalid(f"{name} overflows float64, got {n!r}") from exc
    if not math.isfinite(f):
        raise _invalid(f"{name} overflows float64, got {n!r}")
    return n


def _nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _invalid(f"{name} must be a non-empty string, got {value!r}")
    s = value.strip()
    try:
        s.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _invalid(f"{name} contains a lone surrogate and is not valid UTF-8") from exc
    return s


def _str_tuple(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        raise _invalid(
            f"{name} must be a sequence of non-empty strings, got {type(values).__name__}"
        )
    out: list[str] = []
    for idx, item in enumerate(values):
        out.append(_nonempty_str(item, f"{name}[{idx}]"))
    return tuple(out)


def _canonicalize_json_value(value: object, path: str, seen: frozenset[int] = frozenset()) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        n = int(value)
        try:
            str(n)
        except ValueError as exc:
            raise _invalid(f"{path} exceeds integer canonical serialization limit") from exc
        return n
    if isinstance(value, float | np.floating):
        x = float(value)
        if not math.isfinite(x):
            raise _invalid(f"{path} must be finite, got {x!r}")
        return x + 0.0
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise _invalid(f"{path} contains a lone surrogate and is not valid UTF-8") from exc
        return str(value)
    if isinstance(value, Mapping):
        if id(value) in seen:
            raise _invalid(f"{path} contains a cyclic structure")
        inner = seen | {id(value)}
        out_map: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str) or not k:
                raise _invalid(f"{path} keys must be non-empty strings, got {k!r}")
            try:
                k.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise _invalid(
                    f"{path} key {k!r} contains a lone surrogate and is not valid UTF-8"
                ) from exc
            out_map[k] = _canonicalize_json_value(v, f"{path}[{k!r}]", inner)
        return out_map
    if isinstance(value, list | tuple):
        if id(value) in seen:
            raise _invalid(f"{path} contains a cyclic structure")
        inner = seen | {id(value)}
        return [_canonicalize_json_value(v, f"{path}[{i}]", inner) for i, v in enumerate(value)]
    raise _invalid(
        f"{path} contains unsupported evidence value of type {type(value).__name__}",
    )


def _freeze_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze_json_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json_value(v) for v in value)
    return value


def _thaw_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw_json_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json_value(v) for v in value]
    return value


def _nonneg_float_sequence(values: object, name: str) -> list[float]:
    if isinstance(values, str | bytes | bytearray) or not isinstance(values, Sequence | np.ndarray):
        raise _invalid(f"{name} must be a non-empty 1-D sequence of finite numbers")
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise _invalid(f"{name} must be a 1-D sequence, got {values.ndim}-D ndarray")
        if values.dtype == np.bool_:
            raise _invalid(f"{name} must not contain bool values")
        if values.dtype.kind == "c":
            raise _invalid(f"{name} must not contain complex values")
    out: list[float] = []
    for idx, item in enumerate(values):
        out.append(_nonneg_float(item, f"{name}[{idx}]"))
    if not out:
        raise _invalid(f"{name} must be non-empty")
    return out


# --- public API --------------------------------------------------------------------------


class CapacityVerdict(StrEnum):
    """Evidence-gated capacity verdict scoped to the tested probe class."""

    UNDERFITTING_HEAD = "underfitting_head"
    REPRESENTATION_LIMITED = "representation_limited"
    DATA_STARVED = "data_starved"
    CORPUS_MEMORY_LIMITED = "corpus_memory_limited"
    TASK_CONDITIONAL_SPARSITY = "task_conditional_sparsity"
    UNRESOLVED_COMPETING_HYPOTHESES = "unresolved_competing_hypotheses"


@dataclass(frozen=True)
class CapacityDiagnosis:
    """Immutable, canonical-JSON-serializable scoped capacity diagnosis."""

    verdict: CapacityVerdict
    probe_class_scope: str
    evidence: Mapping[str, Any]
    competing_hypotheses: tuple[str, ...]
    recommended_actions: tuple[str, ...]
    editability_score: float | None
    dof_ratio: float | None
    freeze_constants: bool

    def __post_init__(self) -> None:
        if isinstance(self.verdict, CapacityVerdict):
            verdict = self.verdict
        elif isinstance(self.verdict, str):
            try:
                verdict = CapacityVerdict(self.verdict)
            except ValueError as exc:
                raise _invalid(f"unknown CapacityVerdict {self.verdict!r}") from exc
        else:
            raise _invalid(
                "CapacityDiagnosis.verdict must be a CapacityVerdict, "
                f"got {type(self.verdict).__name__}"
            )
        scope = _nonempty_str(self.probe_class_scope, "probe_class_scope")
        if not isinstance(self.evidence, Mapping):
            raise _invalid(
                f"evidence must be a mapping, got {type(self.evidence).__name__}",
            )
        clean_evidence = _canonicalize_json_value(self.evidence, "evidence")
        try:
            canonical_dumps(clean_evidence)
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise _invalid(f"evidence is not canonical-JSON-serializable: {exc}") from exc

        competing = _str_tuple(self.competing_hypotheses, "competing_hypotheses")
        actions = _str_tuple(self.recommended_actions, "recommended_actions")
        edit_score = (
            None
            if self.editability_score is None
            else _unit_float(self.editability_score, "editability_score")
        )
        dof_r = None if self.dof_ratio is None else _nonneg_float(self.dof_ratio, "dof_ratio")
        if not isinstance(self.freeze_constants, bool):
            raise _invalid(
                f"freeze_constants must be a bool, got {type(self.freeze_constants).__name__}"
            )

        object.__setattr__(self, "verdict", verdict)
        object.__setattr__(self, "probe_class_scope", scope)
        object.__setattr__(self, "evidence", _freeze_json_value(clean_evidence))
        object.__setattr__(self, "competing_hypotheses", competing)
        object.__setattr__(self, "recommended_actions", actions)
        object.__setattr__(self, "editability_score", edit_score)
        object.__setattr__(self, "dof_ratio", dof_r)

    def to_json(self) -> dict[str, Any]:
        """Return a canonical-JSON-ready dictionary."""
        return {
            "competing_hypotheses": list(self.competing_hypotheses),
            "dof_ratio": self.dof_ratio,
            "editability_score": self.editability_score,
            "evidence": _thaw_json_value(self.evidence),
            "freeze_constants": self.freeze_constants,
            "probe_class_scope": self.probe_class_scope,
            "recommended_actions": list(self.recommended_actions),
            "verdict": str(self.verdict.value),
        }

    def canonical_json(self) -> str:
        """Serialize to canonical JSON."""
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        """Return the SHA-256 canonical digest of this diagnosis."""
        return canonical_digest(self.to_json())


def compute_editability_score(
    baseline_loss: float,
    probe_losses: Sequence[float],
) -> float:
    """Quantify ERT-style model editability in ``[0, 1]`` from bounded perturbation probes.

    Higher scores correspond to cleaner, smoother, more editable basins where small bounded
    weight perturbations improve loss without catastrophic blow-up; lower scores indicate
    brittle or unresponsive basins. Exact scale invariance holds for ``baseline_loss > 0``.
    """
    b = _nonneg_float(baseline_loss, "baseline_loss")
    probes = _nonneg_float_sequence(probe_losses, "probe_losses")
    m = len(probes)

    if b == 0.0:
        # Already at exact zero loss; score reflects perturbation stability in (0, 1].
        max_p = max(probes)
        if max_p == 0.0:
            return 1.0
        _, exp = math.frexp(max_p)
        scale = math.ldexp(1.0, max(-1022, min(1023, exp - 1)))
        mean_reg = (math.fsum(p / scale for p in probes) / m) * scale
        if not math.isfinite(mean_reg):
            return 0.0
        return (1.0 / (1.0 + mean_reg)) + 0.0

    best_imp = 0.0
    improve_count = 0
    reg_terms: list[float] = []
    for p in probes:
        if p < b:
            improve_count += 1
            imp = b - p
            if imp > best_imp:
                best_imp = imp
        elif p > b:
            reg_terms.append(p - b)

    rel_best_imp = min(1.0, best_imp / b)
    improve_frac = improve_count / float(m)

    if not reg_terms:
        stability = 1.0
    else:
        max_reg = max(reg_terms)
        _, exp = math.frexp(max_reg)
        scale = math.ldexp(1.0, max(-1022, min(1023, exp - 1)))
        mean_reg_scaled = math.fsum(r / scale for r in reg_terms) / float(m)
        rel_reg = mean_reg_scaled * (scale / b)
        stability = 0.0 if not math.isfinite(rel_reg) or rel_reg < 0.0 else 1.0 / (1.0 + rel_reg)

    responsiveness = 0.5 + 0.5 * (0.5 * rel_best_imp + 0.5 * improve_frac)
    score = max(0.0, min(1.0, stability * responsiveness))
    return score + 0.0


def diagnose_capacity(
    *,
    train_loss: float,
    val_loss: float,
    loo_loss: float | None = None,
    linear_probe_val_loss: float | None = None,
    nonlinear_probe_val_loss: float | None = None,
    n_eff: float,
    dof_count: int | float,
    target_loss: float | None = None,
    zero_weight_fraction: float | None = None,
    editability_score: float | None = None,
    wider_val_loss: float | None = None,
    more_data_val_loss: float | None = None,
    probe_class_scope: str = "linear-ridge-probe",
    n_min: int | None = None,
) -> CapacityDiagnosis:
    """Produce a strictly probe-class-scoped, evidence-gated capacity diagnosis.

    Evidence-gated rule order:
    1. Healthy task-conditional sparsity (``zero_weight_fraction >= 0.8`` and
       ``val_loss <= target_loss``) -> ``"task_conditional_sparsity"`` (refuses dense bloat).
    2. Controlled widening degraded validation while more data improved (or was not yet run)
       -> ``"corpus_memory_limited"`` (recommends external retrieval memory / data acquisition).
    3. Complexity outruns effective evidence (``dof_count > n_eff``, ``n_eff == 0``,
       ``n_eff < n_min``, or ``loo_loss > 1.5 * max(train_loss, 1e-12)`` with
       ``val_loss > train_loss``) -> ``"data_starved"`` with ``freeze_constants=True``.
    4. Nonlinear probe clearly beats linear probe on the same frozen representation
       (``nonlinear_probe_val_loss < 0.85 * linear_probe_val_loss``) -> ``"underfitting_head"``.
    5. Both linear and nonlinear probes fail ``target_loss`` while ``n_eff >= dof_count``
       -> ``"representation_limited"``, strictly scoped to ``probe_class_scope``.
    6. Otherwise -> ``"unresolved_competing_hypotheses"``, naming plausible causes and
       recommending a distinguishing experiment via :mod:`arah.cap.planner`.
    """
    tr = _nonneg_float(train_loss, "train_loss")
    vl = _nonneg_float(val_loss, "val_loss")
    loo = None if loo_loss is None else _nonneg_float(loo_loss, "loo_loss")
    lin_p = (
        None
        if linear_probe_val_loss is None
        else _nonneg_float(linear_probe_val_loss, "linear_probe_val_loss")
    )
    nl_p = (
        None
        if nonlinear_probe_val_loss is None
        else _nonneg_float(nonlinear_probe_val_loss, "nonlinear_probe_val_loss")
    )
    neff = _nonneg_float(n_eff, "n_eff")
    dof = _nonneg_float(dof_count, "dof_count")
    target = None if target_loss is None else _nonneg_float(target_loss, "target_loss")
    zwf = (
        None
        if zero_weight_fraction is None
        else _unit_float(zero_weight_fraction, "zero_weight_fraction")
    )
    edit = (
        None if editability_score is None else _unit_float(editability_score, "editability_score")
    )
    wider = None if wider_val_loss is None else _nonneg_float(wider_val_loss, "wider_val_loss")
    more_data = (
        None
        if more_data_val_loss is None
        else _nonneg_float(more_data_val_loss, "more_data_val_loss")
    )
    scope = _nonempty_str(probe_class_scope, "probe_class_scope")
    n_min_val = None if n_min is None else _pos_int(n_min, "n_min")

    dof_ratio: float | None
    dof_ratio_overflow = False
    if neff > 0.0:
        ratio = dof / neff
        if math.isfinite(ratio):
            dof_ratio = ratio + 0.0
        else:
            dof_ratio = None
            dof_ratio_overflow = True
    else:
        dof_ratio = None

    evidence: dict[str, Any] = {
        "dof_count": dof,
        "dof_ratio": dof_ratio,
        "n_eff": neff,
        "probe_class_scope": scope,
        "train_loss": tr,
        "val_loss": vl,
    }
    if dof_ratio_overflow:
        evidence["dof_ratio_overflow"] = True
    if loo is not None:
        evidence["loo_loss"] = loo
    if lin_p is not None:
        evidence["linear_probe_val_loss"] = lin_p
    if nl_p is not None:
        evidence["nonlinear_probe_val_loss"] = nl_p
    if target is not None:
        evidence["target_loss"] = target
    if zwf is not None:
        evidence["zero_weight_fraction"] = zwf
    if edit is not None:
        evidence["editability_score"] = edit
        if edit < 0.3:
            evidence["editability_regime"] = "fragile"
        elif edit < 0.65:
            evidence["editability_regime"] = "moderate"
        else:
            evidence["editability_regime"] = "editable"
    if wider is not None:
        evidence["wider_val_loss"] = wider
    if more_data is not None:
        evidence["more_data_val_loss"] = more_data
    if n_min_val is not None:
        evidence["n_min"] = n_min_val

    # Rule 1: Task-conditional sparsity (healthy compact sparse program meeting target)
    if zwf is not None and zwf >= _SPARSITY_THRESHOLD and target is not None and vl <= target:
        evidence["scope_statement"] = (
            f"Compact sparse weights ({zwf:.1%} zeros) already meet target loss "
            f"({vl:g} <= {target:g}); no evidence to widen beyond {scope}."
        )
        return CapacityDiagnosis(
            verdict=CapacityVerdict.TASK_CONDITIONAL_SPARSITY,
            probe_class_scope=scope,
            evidence=evidence,
            competing_hypotheses=(),
            recommended_actions=(
                "preserve_sparse_structure",
                "avoid_dense_widening",
                "verify_on_held_out_panel",
            ),
            editability_score=edit,
            dof_ratio=dof_ratio,
            freeze_constants=bool(dof > neff or neff == 0.0),
        )

    # Rule 2: Corpus / memory limited (widening degraded val while more data helped or absent)
    if wider is not None and wider > vl and (more_data is None or more_data < vl):
        evidence["widening_val_delta"] = (wider - vl) + 0.0
        if more_data is not None:
            evidence["more_data_val_delta"] = (more_data - vl) + 0.0
        evidence["scope_statement"] = (
            f"Controlled widening degraded validation loss ({vl:g} -> {wider:g}); "
            "evidence points to corpus/memory limitation rather than dense width deficit "
            f"within {scope}."
        )
        return CapacityDiagnosis(
            verdict=CapacityVerdict.CORPUS_MEMORY_LIMITED,
            probe_class_scope=scope,
            evidence=evidence,
            competing_hypotheses=(),
            recommended_actions=(
                "add_external_retrieval_memory",
                "acquire_targeted_data",
                "avoid_dense_widening",
            ),
            editability_score=edit,
            dof_ratio=dof_ratio,
            freeze_constants=bool(dof > neff or neff == 0.0),
        )

    # Rule 3: Data starved (DoF > N_eff, zero N_eff, n_eff < n_min, or large LOO/train gap)
    dof_exceeds_neff = (dof > neff) or (neff == 0.0)
    loo_gap_triggered = (
        loo is not None and loo > _LOO_RATIO_THRESHOLD * max(tr, _LOO_TRAIN_FLOOR) and vl > tr
    )
    underpowered = n_min_val is not None and neff < float(n_min_val)
    if dof_exceeds_neff or loo_gap_triggered or underpowered:
        triggers: list[str] = []
        if dof_exceeds_neff:
            triggers.append("dof_exceeds_n_eff")
        if loo_gap_triggered:
            triggers.append("loo_train_optimism_gap")
        if underpowered:
            triggers.append("below_certification_n_min")
        evidence["data_starved_triggers"] = triggers
        evidence["scope_statement"] = (
            f"Effective sample size (n_eff={neff:g}) cannot reliably determine free degrees of "
            f"freedom (dof={dof:g}) within {scope}; freeze undetermined constants before scaling."
        )
        actions = [
            "freeze_undetermined_constants",
            "acquire_more_effective_samples",
            "reduce_degrees_of_freedom",
        ]
        if loo_gap_triggered:
            actions.append("audit_high_leverage_points")
        return CapacityDiagnosis(
            verdict=CapacityVerdict.DATA_STARVED,
            probe_class_scope=scope,
            evidence=evidence,
            competing_hypotheses=(),
            recommended_actions=tuple(actions),
            editability_score=edit,
            dof_ratio=dof_ratio,
            freeze_constants=True,
        )

    # Rule 4: Underfitting head (nonlinear probe clearly beats linear probe on same representation)
    if lin_p is not None and nl_p is not None and nl_p < _NONLINEAR_IMPROVEMENT_RATIO * lin_p:
        evidence["probe_improvement_ratio"] = (nl_p / lin_p) + 0.0 if lin_p > 0.0 else 0.0
        evidence["scope_statement"] = (
            f"Nonlinear probe ({nl_p:g}) beats linear probe ({lin_p:g}) by >15% on the same "
            f"frozen representation within {scope}; signal is present and the head underfits."
        )
        return CapacityDiagnosis(
            verdict=CapacityVerdict.UNDERFITTING_HEAD,
            probe_class_scope=scope,
            evidence=evidence,
            competing_hypotheses=(),
            recommended_actions=(
                "upgrade_readout_head_within_frozen_representation",
                "preserve_frozen_backbone",
                "verify_with_matched_controls",
            ),
            editability_score=edit,
            dof_ratio=dof_ratio,
            freeze_constants=False,
        )

    # Rule 5: Representation limited (strictly scoped to tested probe_class_scope!)
    if (
        lin_p is not None
        and nl_p is not None
        and target is not None
        and min(lin_p, nl_p) > target
        and neff >= dof
    ):
        best_probe = min(lin_p, nl_p)
        evidence["best_probe_val_loss"] = best_probe
        evidence["target_shortfall"] = (best_probe - target) + 0.0
        evidence["scope_statement"] = (
            f"Certified lower bound strictly within tested probe class '{scope}': both linear "
            f"({lin_p:g}) and nonlinear ({nl_p:g}) probes exceed target ({target:g}) with "
            f"n_eff={neff:g} >= dof={dof:g}. Does NOT claim impossibility outside '{scope}'."
        )
        return CapacityDiagnosis(
            verdict=CapacityVerdict.REPRESENTATION_LIMITED,
            probe_class_scope=scope,
            evidence=evidence,
            competing_hypotheses=(),
            recommended_actions=(
                "revise_frozen_representation_or_features",
                f"verify_beyond_probe_class:{scope}",
                "run_controlled_width_vs_data_ablation",
            ),
            editability_score=edit,
            dof_ratio=dof_ratio,
            freeze_constants=False,
        )

    # Rule 6: Unresolved competing hypotheses -> trigger diagnostic experiment planner
    competing: list[str] = []
    actions_unresolved: list[str] = ["plan_distinguishing_experiment"]
    if lin_p is None or nl_p is None:
        competing.extend(["underfitting_head", f"representation_limited:{scope}"])
        actions_unresolved.append("run_linear_and_nonlinear_probes")
    if wider is None or more_data is None:
        competing.append("corpus_memory_limited")
        actions_unresolved.append("run_controlled_width_vs_data_ablation")
    if loo is None:
        competing.append("data_starved")
        actions_unresolved.append("compute_loo_leverage_residuals")
    if len(competing) < 2:
        for fallback in (
            f"residual_probe_class_ambiguity:{scope}",
            "optimization_or_basin_noise",
        ):
            if fallback not in competing:
                competing.append(fallback)

    evidence["scope_statement"] = (
        f"Available evidence cannot separate competing hypotheses within '{scope}'; "
        "schedule a distinguishing experiment via arah.cap.plan_diagnostic_experiment."
    )
    return CapacityDiagnosis(
        verdict=CapacityVerdict.UNRESOLVED_COMPETING_HYPOTHESES,
        probe_class_scope=scope,
        evidence=evidence,
        competing_hypotheses=tuple(competing),
        recommended_actions=tuple(actions_unresolved),
        editability_score=edit,
        dof_ratio=dof_ratio,
        freeze_constants=False,
    )
