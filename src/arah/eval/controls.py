"""Per-edit matched random overlays, whole-model control baselines, and anytime-valid
e-process control gating (with e-Bonferroni multiplicity, inference-only elicitation checks,
mechanical-edit baselines, and noise-unit stability gates).

Reuses :mod:`arah.eval.sequential` (:func:`~arah.eval.sequential.grapa_eprocess`,
:func:`~arah.eval.sequential.paired_eb_eprocess`, :func:`~arah.eval.sequential.e_bonferroni`,
:func:`~arah.eval.sequential.stability_gate`) and :mod:`arah.region` (:class:`~arah.region.Region`)
with zero eager ``arah.store`` or ``fcntl`` imports (off-POSIX safe).
"""

from __future__ import annotations

import copy
import hashlib
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from arah.errors import EvalError, RegionError
from arah.eval.sequential import (
    EBonferroniResult,
    EProcessResult,
    StabilityVerdict,
    e_bonferroni,
    grapa_eprocess,
    paired_eb_eprocess,
    stability_gate,
)
from arah.region import Region

__all__ = [
    "ControlComparisonResult",
    "ControlVerdict",
    "DecisionLinkageReport",
    "DecisionLinkageStatus",
    "RegimeStressReport",
    "check_decision_linkage",
    "evaluate_edit_against_controls",
    "matched_random_overlay",
    "stress_test_regimes",
    "whole_model_controls",
]

ControlVerdict = Literal["beat_controls", "no_fix_found", "not_significant", "inconclusive"]
DecisionLinkageStatus = Literal[
    "fortified_improved",
    "fortified_non_inferior",
    "cosmetic_only",
    "regressed",
    "no_change",
    "actions_changed_unscored",
]

_CONTROL_INVALID = "eval.control_invalid"
_MAX_SEED = (1 << 63) - 1
_MEAN_DOWNSCALE_THRESHOLD = math.ldexp(1.0, 512)


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _finite_float(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise EvalError(
            f"{name} must be a finite real number, got {type(value).__name__}",
            code=_CONTROL_INVALID,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise EvalError(
            f"{name} overflows float64, got {value!r}",
            code=_CONTROL_INVALID,
        ) from exc
    if not math.isfinite(out):
        raise EvalError(f"{name} must be finite, got {value!r}", code=_CONTROL_INVALID)
    return _canonical_zero(out)


def _check_seed(seed: object) -> int:
    if isinstance(seed, bool | np.bool_) or not isinstance(seed, int | np.integer):
        raise EvalError(
            f"seed must be a non-negative int < 2**63, got {type(seed).__name__}",
            code=_CONTROL_INVALID,
        )
    s = int(seed)
    if s < 0 or s > _MAX_SEED:
        raise EvalError(
            f"seed must lie in [0, {_MAX_SEED}], got {s!r}",
            code=_CONTROL_INVALID,
        )
    return s


def _derive_seed(base_seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"arah-control-v1:{base_seed}:{tag}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & _MAX_SEED


def _float_sequence(values: object, name: str) -> list[float]:
    if isinstance(values, str | bytes) or not isinstance(values, Sequence | np.ndarray):
        raise EvalError(
            f"{name} must be a 1-D sequence of finite numbers, got {type(values).__name__}",
            code=_CONTROL_INVALID,
        )
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise EvalError(
            f"{name} must be a 1-D array, got {values.ndim}-D array with shape {values.shape}",
            code=_CONTROL_INVALID,
        )
    out = [_finite_float(v, f"{name}[{i}]") for i, v in enumerate(values)]
    if not out:
        raise EvalError(f"{name} must be non-empty", code=_CONTROL_INVALID)
    return out


def _exact_mean(xs: Sequence[float]) -> float:
    max_abs = max(abs(x) for x in xs)
    if max_abs == 0.0:
        return 0.0
    if max_abs > _MEAN_DOWNSCALE_THRESHOLD:
        _, exp = math.frexp(max_abs)
        scale = math.ldexp(1.0, max(0, exp - 512))
        return _canonical_zero((math.fsum(x / scale for x in xs) / len(xs)) * scale)
    return _canonical_zero(math.fsum(xs) / len(xs))


def _normalize_control_scores(
    matched_control_scores: Mapping[str, Sequence[float]]
    | Sequence[Sequence[float]]
    | Sequence[float],
    expected_len: int,
) -> dict[str, list[float]]:
    if isinstance(matched_control_scores, Mapping):
        if not matched_control_scores:
            raise EvalError(
                "matched_control_scores must contain at least one control arm",
                code=_CONTROL_INVALID,
            )
        for raw_k in matched_control_scores:
            if not isinstance(raw_k, str) or not raw_k.strip():
                raise EvalError(
                    f"matched_control_scores keys must be non-empty str, got {raw_k!r}",
                    code=_CONTROL_INVALID,
                )
        out: dict[str, list[float]] = {}
        for k in sorted(matched_control_scores):
            seq = _float_sequence(matched_control_scores[k], f"matched_control_scores[{k!r}]")
            if len(seq) != expected_len:
                raise EvalError(
                    f"matched_control_scores[{k!r}] length ({len(seq)}) must equal "
                    f"baseline_scores length ({expected_len})",
                    code=_CONTROL_INVALID,
                )
            out[k] = seq
        return out

    if isinstance(matched_control_scores, np.ndarray):
        if matched_control_scores.ndim == 1:
            seq = _float_sequence(matched_control_scores, "matched_control_scores")
            if len(seq) != expected_len:
                raise EvalError(
                    f"matched_control_scores length ({len(seq)}) must equal {expected_len}",
                    code=_CONTROL_INVALID,
                )
            return {"control_0": seq}
        if matched_control_scores.ndim == 2:
            if matched_control_scores.shape[0] == 0:
                raise EvalError(
                    "matched_control_scores must contain at least one control arm",
                    code=_CONTROL_INVALID,
                )
            out = {}
            for idx in range(matched_control_scores.shape[0]):
                seq = _float_sequence(matched_control_scores[idx], f"matched_control_scores[{idx}]")
                if len(seq) != expected_len:
                    raise EvalError(
                        f"matched_control_scores[{idx}] length ({len(seq)}) must equal "
                        f"{expected_len}",
                        code=_CONTROL_INVALID,
                    )
                out[f"control_{idx}"] = seq
            return out
        raise EvalError(
            f"matched_control_scores ndarray must be 1-D or 2-D, "
            f"got {matched_control_scores.ndim}-D",
            code=_CONTROL_INVALID,
        )

    if isinstance(matched_control_scores, str | bytes) or not isinstance(
        matched_control_scores, Sequence
    ):
        raise EvalError(
            "matched_control_scores must be a non-empty mapping or sequence of score sequences",
            code=_CONTROL_INVALID,
        )
    if not matched_control_scores:
        raise EvalError(
            "matched_control_scores must contain at least one control arm",
            code=_CONTROL_INVALID,
        )

    first = matched_control_scores[0]
    if isinstance(first, Sequence | np.ndarray) and not isinstance(first, str | bytes):
        out = {}
        for idx, arm in enumerate(matched_control_scores):
            seq = _float_sequence(arm, f"matched_control_scores[{idx}]")
            if len(seq) != expected_len:
                raise EvalError(
                    f"matched_control_scores[{idx}] length ({len(seq)}) must equal {expected_len}",
                    code=_CONTROL_INVALID,
                )
            out[f"control_{idx}"] = seq
        return out

    seq = _float_sequence(matched_control_scores, "matched_control_scores")
    if len(seq) != expected_len:
        raise EvalError(
            f"matched_control_scores length ({len(seq)}) must equal {expected_len}",
            code=_CONTROL_INVALID,
        )
    return {"control_0": seq}


# ----------------------------------------------------------- Section 1: Matched Tensor Controls


def matched_random_overlay(
    tensor: torch.Tensor,
    *,
    region: Region | object | None = None,
    seed: int = 0,
    preserve_norm: bool = True,
) -> torch.Tensor:
    """Generate a deterministic random overlay tensor matching the exact region shape, dtype,
    device, and magnitude distribution (L2 norm and entrywise RMS) of ``tensor`` without
    mutating ``tensor``."""
    if not isinstance(tensor, torch.Tensor):
        raise EvalError(
            f"tensor must be a torch.Tensor, got {type(tensor).__name__}",
            code=_CONTROL_INVALID,
        )
    if not tensor.is_floating_point():
        raise EvalError(
            f"tensor must have a real floating-point dtype, got {tensor.dtype}",
            code=_CONTROL_INVALID,
        )
    s = _check_seed(seed)
    if not isinstance(preserve_norm, bool):
        raise EvalError(
            f"preserve_norm must be a bool, got {type(preserve_norm).__name__}",
            code=_CONTROL_INVALID,
        )

    if region is None:
        block = tensor
    else:
        try:
            reg = (
                region if isinstance(region, Region) else Region.parse(region, tuple(tensor.shape))
            )
            block = tensor[reg.apply(tensor)]
        except RegionError as exc:
            raise EvalError(
                f"invalid region for tensor of shape {tuple(tensor.shape)}: {exc}",
                code=_CONTROL_INVALID,
            ) from exc

    src = block.detach().to(device="cpu", dtype=torch.float64)
    if src.numel() == 0:
        return torch.empty(src.shape, dtype=tensor.dtype, device=tensor.device)
    if not bool(torch.isfinite(src).all().item()):
        raise EvalError(
            "tensor region contains non-finite values (NaN or Inf)",
            code=_CONTROL_INVALID,
        )

    max_abs = float(src.abs().max().item())
    if max_abs == 0.0:
        return torch.zeros(src.shape, dtype=tensor.dtype, device=tensor.device)

    scaled_norm = float(torch.linalg.vector_norm(src / max_abs).item())

    gen = torch.Generator(device="cpu")
    gen.manual_seed(_derive_seed(s, f"overlay:{tuple(src.shape)}"))

    if preserve_norm:
        z = torch.randn(src.shape, generator=gen, dtype=torch.float64)
        z_norm = float(torch.linalg.vector_norm(z).item())
        while z_norm == 0.0:
            z = torch.randn(src.shape, generator=gen, dtype=torch.float64)
            z_norm = float(torch.linalg.vector_norm(z).item())
        out = ((z / z_norm) * scaled_norm) * max_abs
    else:
        scaled_rms = scaled_norm / math.sqrt(float(src.numel()))
        z = torch.randn(src.shape, generator=gen, dtype=torch.float64)
        out = (z * scaled_rms) * max_abs

    if not bool(torch.isfinite(out).all().item()):
        raise EvalError(
            f"matched random overlay overflowed float64 for dtype {tensor.dtype}",
            code=_CONTROL_INVALID,
        )
    out_cast = out.to(device=tensor.device, dtype=tensor.dtype)
    if not bool(torch.isfinite(out_cast).all().item()):
        raise EvalError(
            f"matched random overlay overflowed target dtype {tensor.dtype}",
            code=_CONTROL_INVALID,
        )
    return out_cast


def whole_model_controls(model: nn.Module, *, seed: int = 0) -> dict[str, nn.Module]:
    """Return fresh deep-copied ``"random"`` (per-tensor magnitude-matched), ``"shuffled"``
    (per-tensor entry-shuffled), and ``"zeroed"`` control models without mutating ``model``."""
    if not isinstance(model, nn.Module):
        raise EvalError(
            f"model must be a torch.nn.Module, got {type(model).__name__}",
            code=_CONTROL_INVALID,
        )
    s = _check_seed(seed)

    for name, param in model.named_parameters():
        if (param.is_floating_point() or param.is_complex()) and not bool(
            torch.isfinite(param.detach()).all().item()
        ):
            raise EvalError(
                f"model parameter {name!r} contains non-finite values (NaN or Inf)",
                code=_CONTROL_INVALID,
            )

    random_model = copy.deepcopy(model)
    shuffled_model = copy.deepcopy(model)
    zeroed_model = copy.deepcopy(model)

    with torch.no_grad():
        for idx, (name, param) in enumerate(random_model.named_parameters()):
            if param.numel() == 0:
                continue
            if param.is_floating_point():
                p_seed = _derive_seed(s, f"random:{idx}:{name}")
                overlay = matched_random_overlay(param.data, seed=p_seed, preserve_norm=True)
                param.data.copy_(overlay)
            elif param.is_complex():
                p_seed = _derive_seed(s, f"random:{idx}:{name}")
                real_view = torch.view_as_real(param.detach())
                overlay_real = matched_random_overlay(real_view, seed=p_seed, preserve_norm=True)
                overlay_complex = torch.view_as_complex(overlay_real.contiguous())
                param.data.copy_(overlay_complex)

        for idx, (name, param) in enumerate(shuffled_model.named_parameters()):
            if param.numel() > 1:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(_derive_seed(s, f"shuffled:{idx}:{name}"))
                perm = torch.randperm(param.numel(), generator=gen)
                shuffled = (
                    param.detach()
                    .to(device="cpu")
                    .reshape(-1)[perm]
                    .reshape(param.shape)
                    .to(device=param.device, dtype=param.dtype)
                )
                param.data.copy_(shuffled)

        for param in zeroed_model.parameters():
            param.data.zero_()

    return {
        "random": random_model,
        "shuffled": shuffled_model,
        "zeroed": zeroed_model,
    }


# ------------------------------------------------------- Section 2: Anytime-Valid Control Gating


@dataclass(frozen=True)
class ControlComparisonResult:
    """Result of gating a weight edit against baseline, matched controls (e-Bonferroni),
    optional inference-only and mechanical-edit baselines, and noise-unit stability."""

    verdict: ControlVerdict
    n_items: int
    alpha: float
    method: Literal["grapa", "empirical_bernstein"]
    mean_gain_over_baseline: float
    baseline_eprocess: EProcessResult
    control_mean_gains: Mapping[str, float]
    control_eprocesses: Mapping[str, EProcessResult]
    control_bonferroni: EBonferroniResult
    beats_all_controls: bool
    marginal_gain_over_inference_only: float | None = None
    inference_only_eprocess: EProcessResult | None = None
    beats_inference_only: bool | None = None
    elicited_by_inference_only: bool | None = None
    marginal_gain_over_mechanical: float | None = None
    mechanical_edit_eprocess: EProcessResult | None = None
    beats_mechanical_edit: bool | None = None
    stability: StabilityVerdict | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "baseline_eprocess": self.baseline_eprocess.to_json(),
            "beats_all_controls": self.beats_all_controls,
            "beats_inference_only": self.beats_inference_only,
            "beats_mechanical_edit": self.beats_mechanical_edit,
            "control_bonferroni": self.control_bonferroni.to_json(),
            "control_eprocesses": {k: v.to_json() for k, v in self.control_eprocesses.items()},
            "control_mean_gains": dict(self.control_mean_gains),
            "elicited_by_inference_only": self.elicited_by_inference_only,
            "inference_only_eprocess": (
                None
                if self.inference_only_eprocess is None
                else self.inference_only_eprocess.to_json()
            ),
            "marginal_gain_over_inference_only": self.marginal_gain_over_inference_only,
            "marginal_gain_over_mechanical": self.marginal_gain_over_mechanical,
            "mean_gain_over_baseline": self.mean_gain_over_baseline,
            "mechanical_edit_eprocess": (
                None
                if self.mechanical_edit_eprocess is None
                else self.mechanical_edit_eprocess.to_json()
            ),
            "method": self.method,
            "n_items": self.n_items,
            "stability": None if self.stability is None else self.stability.to_json(),
            "verdict": self.verdict,
        }


def _finite_e_for_bonferroni(e_val: float) -> float:
    if math.isfinite(e_val):
        return max(0.0, e_val)
    return sys.float_info.max


def evaluate_edit_against_controls(
    baseline_scores: Sequence[float],
    edit_scores: Sequence[float],
    matched_control_scores: (
        Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | Sequence[float]
    ),
    *,
    inference_only_scores: Sequence[float] | None = None,
    mechanical_edit_scores: Sequence[float] | None = None,
    alpha: float = 0.05,
    low: float = -1.0,
    high: float = 1.0,
    noise_sigma: float | None = None,
    method: Literal["grapa", "empirical_bernstein"] = "grapa",
    require_beat_inference_only: bool = True,
) -> ControlComparisonResult:
    """Evaluate a weight edit against baseline, every matched control arm (with e-Bonferroni
    multiplicity control), optional zero-weight-change inference-only baseline, optional
    mechanical-edit baseline, and optional noise-unit stability gate."""
    base = _float_sequence(baseline_scores, "baseline_scores")
    edit = _float_sequence(edit_scores, "edit_scores")
    n = len(base)
    if len(edit) != n:
        raise EvalError(
            f"baseline_scores length ({n}) must equal edit_scores length ({len(edit)})",
            code=_CONTROL_INVALID,
        )

    controls = _normalize_control_scores(matched_control_scores, n)

    inf_scores: list[float] | None = None
    if inference_only_scores is not None:
        inf_scores = _float_sequence(inference_only_scores, "inference_only_scores")
        if len(inf_scores) != n:
            raise EvalError(
                f"inference_only_scores length ({len(inf_scores)}) must equal {n}",
                code=_CONTROL_INVALID,
            )

    mech_scores: list[float] | None = None
    if mechanical_edit_scores is not None:
        mech_scores = _float_sequence(mechanical_edit_scores, "mechanical_edit_scores")
        if len(mech_scores) != n:
            raise EvalError(
                f"mechanical_edit_scores length ({len(mech_scores)}) must equal {n}",
                code=_CONTROL_INVALID,
            )

    a = _finite_float(alpha, "alpha")
    if not (0.0 < a < 1.0):
        raise EvalError(f"alpha must lie strictly in (0, 1), got {a!r}", code=_CONTROL_INVALID)
    lo = _finite_float(low, "low")
    hi = _finite_float(high, "high")
    if not (lo < 0.0 < hi):
        raise EvalError(
            f"bounds must satisfy low < 0 < high for paired differences, got [{lo!r}, {hi!r}]",
            code=_CONTROL_INVALID,
        )
    if method not in ("grapa", "empirical_bernstein"):
        raise EvalError(
            f"method must be 'grapa' or 'empirical_bernstein', got {method!r}",
            code=_CONTROL_INVALID,
        )
    if not isinstance(require_beat_inference_only, bool):
        raise EvalError(
            f"require_beat_inference_only must be a bool, got "
            f"{type(require_beat_inference_only).__name__}",
            code=_CONTROL_INVALID,
        )
    sigma = None if noise_sigma is None else _finite_float(noise_sigma, "noise_sigma")
    if sigma is not None and sigma < 0.0:
        raise EvalError(f"noise_sigma must be >= 0, got {sigma!r}", code=_CONTROL_INVALID)

    runner = grapa_eprocess if method == "grapa" else paired_eb_eprocess

    def _paired_deltas(other: Sequence[float], label: str) -> list[float]:
        out: list[float] = []
        for i, (e_val, o_val) in enumerate(zip(edit, other, strict=True)):
            d = _canonical_zero(e_val - o_val)
            if not math.isfinite(d):
                raise EvalError(
                    f"edit_scores[{i}] - {label}[{i}] overflowed float64",
                    code=_CONTROL_INVALID,
                )
            out.append(d)
        return out

    base_deltas = _paired_deltas(base, "baseline_scores")
    mean_gain_base = _exact_mean(base_deltas)
    base_eproc = runner(base_deltas, alpha=a, mu0=0.0, low=lo, high=hi)

    ctrl_gains: dict[str, float] = {}
    ctrl_eprocs: dict[str, EProcessResult] = {}
    ctrl_max_es: list[float] = []
    for name in sorted(controls):
        d_c = _paired_deltas(controls[name], f"matched_control_scores[{name!r}]")
        ctrl_gains[name] = _exact_mean(d_c)
        eproc_c = runner(d_c, alpha=a, mu0=0.0, low=lo, high=hi)
        ctrl_eprocs[name] = eproc_c
        ctrl_max_es.append(_finite_e_for_bonferroni(eproc_c.max_e_value))

    bonf = e_bonferroni(ctrl_max_es, alpha=a)
    beats_all_ctrl = (bonf.n_rejected == len(controls)) and all(
        g > 0.0 for g in ctrl_gains.values()
    )

    marg_inf: float | None = None
    inf_eproc: EProcessResult | None = None
    beats_inf: bool | None = None
    elicited_inf: bool | None = None
    if inf_scores is not None:
        inf_deltas = _paired_deltas(inf_scores, "inference_only_scores")
        marg_inf = _exact_mean(inf_deltas)
        inf_eproc = runner(inf_deltas, alpha=a, mu0=0.0, low=lo, high=hi)
        beats_inf = inf_eproc.rejected and marg_inf > 0.0
        elicited_inf = not beats_inf

    marg_mech: float | None = None
    mech_eproc: EProcessResult | None = None
    beats_mech: bool | None = None
    if mech_scores is not None:
        mech_deltas = _paired_deltas(mech_scores, "mechanical_edit_scores")
        marg_mech = _exact_mean(mech_deltas)
        mech_eproc = runner(mech_deltas, alpha=a, mu0=0.0, low=lo, high=hi)
        beats_mech = mech_eproc.rejected and marg_mech > 0.0

    # Stability gate on bottleneck margin when noise_sigma is provided
    stability: StabilityVerdict | None = None
    if sigma is not None:
        margins = [mean_gain_base, *ctrl_gains.values()]
        if marg_inf is not None and require_beat_inference_only:
            margins.append(marg_inf)
        bottleneck = min(margins)
        stability = stability_gate(bottleneck, sigma, threshold=0.0, n_samples=n)

    min_ctrl_gain = min(ctrl_gains.values())
    inf_leq = marg_inf is not None and require_beat_inference_only and marg_inf <= 0.0
    inf_not_beaten = beats_inf is not None and require_beat_inference_only and not beats_inf

    if mean_gain_base <= 0.0 or min_ctrl_gain <= 0.0 or inf_leq:
        verdict: ControlVerdict = "no_fix_found"
    elif stability is not None and stability.verdict == "inconclusive":
        verdict = "inconclusive"
    elif base_eproc.rejected and beats_all_ctrl and not inf_not_beaten:
        verdict = "beat_controls"
    else:
        verdict = "not_significant"

    return ControlComparisonResult(
        verdict=verdict,
        n_items=n,
        alpha=a,
        method=method,
        mean_gain_over_baseline=mean_gain_base,
        baseline_eprocess=base_eproc,
        control_mean_gains=MappingProxyType(ctrl_gains),
        control_eprocesses=MappingProxyType(ctrl_eprocs),
        control_bonferroni=bonf,
        beats_all_controls=beats_all_ctrl,
        marginal_gain_over_inference_only=marg_inf,
        inference_only_eprocess=inf_eproc,
        beats_inference_only=beats_inf,
        elicited_by_inference_only=elicited_inf,
        marginal_gain_over_mechanical=marg_mech,
        mechanical_edit_eprocess=mech_eproc,
        beats_mechanical_edit=beats_mech,
        stability=stability,
    )


# ----------------------------------------- Section 3: Regime Stress-Tests & Decision Linkage


def _index_rows(x: Any, indices: Sequence[int]) -> Any:
    if isinstance(x, np.ndarray):
        return x[np.asarray(indices, dtype=np.intp)]
    if isinstance(x, torch.Tensor):
        return x[torch.as_tensor(list(indices), dtype=torch.long, device=x.device)]
    return [x[i] for i in indices]


def _sample_count(x: Any) -> int:
    if isinstance(x, np.ndarray):
        if x.ndim not in (1, 2):
            raise EvalError(
                f"X ndarray must be 1-D or 2-D, got {x.ndim}-D with shape {x.shape}",
                code=_CONTROL_INVALID,
            )
        return int(x.shape[0])
    if isinstance(x, torch.Tensor):
        if x.ndim < 1:
            raise EvalError("X tensor must have at least 1 dimension", code=_CONTROL_INVALID)
        return int(x.shape[0])
    if isinstance(x, str | bytes) or not isinstance(x, Sequence):
        raise EvalError(
            f"X must be a sequence, ndarray, or torch.Tensor, got {type(x).__name__}",
            code=_CONTROL_INVALID,
        )
    return len(x)


def _to_pred_array(raw: Any, expected_n: int, label: str) -> np.ndarray[Any, np.dtype[np.float64]]:
    if isinstance(raw, torch.Tensor):
        arr = raw.detach().cpu().numpy()
    else:
        if isinstance(raw, str | bytes):
            raise EvalError(
                f"{label} must return numeric predictions, got {type(raw).__name__}",
                code=_CONTROL_INVALID,
            )
        arr = np.asarray(raw)
    if arr.dtype == np.bool_ or arr.dtype.kind not in ("i", "u", "f"):
        raise EvalError(
            f"{label} returned non-numeric dtype {arr.dtype}",
            code=_CONTROL_INVALID,
        )
    out = arr.astype(np.float64, copy=False)
    if out.ndim == 0:
        if expected_n == 1:
            out = out.reshape(1)
        else:
            raise EvalError(
                f"{label} returned scalar for batch size {expected_n}",
                code=_CONTROL_INVALID,
            )
    if out.ndim not in (1, 2) or int(out.shape[0]) != expected_n:
        raise EvalError(
            f"{label} returned shape {out.shape}, expected leading dimension {expected_n}",
            code=_CONTROL_INVALID,
        )
    if not bool(np.all(np.isfinite(out))):
        raise EvalError(f"{label} returned non-finite predictions (NaN/Inf)", code=_CONTROL_INVALID)
    return out


def _infer_regime_metric_mode(
    y_true: np.ndarray[Any, np.dtype[np.float64]],
    base_pred: np.ndarray[Any, np.dtype[np.float64]],
) -> tuple[bool, bool, float]:
    """Infer ``(is_discrete, is_binary_1d, binary_threshold)`` ONCE from baseline ``(y, preds)``
    so every stress regime is scored under the exact same metric semantics."""
    is_discrete = bool(np.all(np.equal(np.floor(y_true), y_true))) and (
        len(np.unique(y_true)) <= max(2, min(20, int(y_true.size) // 2 + 1))
    )
    if not is_discrete:
        return False, False, 0.0
    if base_pred.ndim == 2:
        return True, False, 0.0
    unique_y = set(y_true.tolist())
    if unique_y.issubset({0.0, 1.0}):
        thresh = 0.5 if bool(np.all((base_pred >= 0.0) & (base_pred <= 1.0))) else 0.0
        return True, True, thresh
    return True, False, 0.0


def _default_regime_metric(
    y_true: np.ndarray[Any, np.dtype[np.float64]],
    y_pred: np.ndarray[Any, np.dtype[np.float64]],
    *,
    is_discrete: bool,
    is_binary_1d: bool,
    binary_threshold: float,
) -> float:
    if is_discrete:
        if y_pred.ndim == 2:
            pred_cls = np.argmax(y_pred, axis=1).astype(np.float64)
            return _canonical_zero(float(np.mean(pred_cls == y_true)))
        if is_binary_1d:
            pred_cls = (y_pred >= binary_threshold).astype(np.float64)
            return _canonical_zero(float(np.mean(pred_cls == y_true)))
        return _canonical_zero(float(np.mean(np.rint(y_pred) == y_true)))
    pred_1d = y_pred[:, 0] if y_pred.ndim == 2 else y_pred
    diff = pred_1d - y_true
    max_abs = float(np.max(np.abs(diff)))
    if not math.isfinite(max_abs):
        raise EvalError("regime RMSE difference overflowed float64", code=_CONTROL_INVALID)
    if max_abs == 0.0:
        return 0.0
    rmse = float(np.sqrt(np.mean((diff / max_abs) ** 2))) * max_abs
    if not math.isfinite(rmse):
        raise EvalError("regime RMSE overflowed float64", code=_CONTROL_INVALID)
    return _canonical_zero(-rmse)


@dataclass(frozen=True)
class RegimeStressReport:
    """Pipeline regime stress-test report auditing pure-inductive ablation, class-prior skew,
    singleton (batch-size-1) fallback, and row-order permutation invariance."""

    n_samples: int
    seed: int
    skew_factor: float
    atol: float
    baseline_score: float
    inductive_score: float | None
    transductive_gap: float | None
    max_inductive_pred_diff: float | None
    transductive_over_reliance: bool
    skewed_score: float
    skew_score_drop: float
    skew_pred_drift: float
    singleton_supported: bool
    singleton_score: float | None
    singleton_max_diff: float | None
    singleton_consistent: bool
    singleton_error: str | None
    order_invariant: bool
    order_max_diff: float
    permuted_score: float
    brittle_flags: tuple[str, ...]
    is_brittle: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "atol": self.atol,
            "baseline_score": self.baseline_score,
            "brittle_flags": list(self.brittle_flags),
            "inductive_score": self.inductive_score,
            "is_brittle": self.is_brittle,
            "max_inductive_pred_diff": self.max_inductive_pred_diff,
            "n_samples": self.n_samples,
            "order_invariant": self.order_invariant,
            "order_max_diff": self.order_max_diff,
            "permuted_score": self.permuted_score,
            "seed": self.seed,
            "singleton_consistent": self.singleton_consistent,
            "singleton_error": self.singleton_error,
            "singleton_max_diff": self.singleton_max_diff,
            "singleton_score": self.singleton_score,
            "singleton_supported": self.singleton_supported,
            "skew_factor": self.skew_factor,
            "skew_pred_drift": self.skew_pred_drift,
            "skew_score_drop": self.skew_score_drop,
            "skewed_score": self.skewed_score,
            "transductive_gap": self.transductive_gap,
            "transductive_over_reliance": self.transductive_over_reliance,
        }


def stress_test_regimes(
    predict_fn: Callable[[Any], Any],
    X: Any,
    y: Sequence[float] | np.ndarray[Any, Any],
    *,
    inductive_predict_fn: Callable[[Any], Any] | None = None,
    skew_factor: float = 3.0,
    seed: int = 0,
    atol: float = 1e-6,
    score_drop_tol: float = 0.05,
    metric_fn: Callable[
        [np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]], float
    ]
    | None = None,
) -> RegimeStressReport:
    """Stress-test ``predict_fn`` across four deployment-failure regimes:

    1. **Pure-inductive ablation** (comparing ``predict_fn`` against ``inductive_predict_fn``
       or singleton evaluation to catch transductive over-reliance);
    2. **Class-prior / target-prior skew** (resampling at ``skew_factor`` odds shift to catch
       prior-coupled post-processing and batch threshold drift);
    3. **Singleton (batch-size-1) fallback** (evaluating each row individually to catch
       batch-norm/batch-ranking crashes or drift);
    4. **Row-order permutation invariance** (verifying ``predict_fn(X[perm])`` matches
       ``predict_fn(X)[perm]`` within ``atol``).
    """
    if not callable(predict_fn):
        raise EvalError(
            f"predict_fn must be callable, got {type(predict_fn).__name__}",
            code=_CONTROL_INVALID,
        )
    if inductive_predict_fn is not None and not callable(inductive_predict_fn):
        raise EvalError(
            "inductive_predict_fn must be callable or None, "
            f"got {type(inductive_predict_fn).__name__}",
            code=_CONTROL_INVALID,
        )
    if metric_fn is not None and not callable(metric_fn):
        raise EvalError(
            f"metric_fn must be callable or None, got {type(metric_fn).__name__}",
            code=_CONTROL_INVALID,
        )
    s = _check_seed(seed)
    sf = _finite_float(skew_factor, "skew_factor")
    if sf <= 1.0:
        raise EvalError(f"skew_factor must be > 1.0, got {sf!r}", code=_CONTROL_INVALID)
    tol = _finite_float(atol, "atol")
    if tol < 0.0:
        raise EvalError(f"atol must be >= 0, got {tol!r}", code=_CONTROL_INVALID)
    drop_tol = _finite_float(score_drop_tol, "score_drop_tol")
    if drop_tol < 0.0:
        raise EvalError(f"score_drop_tol must be >= 0, got {drop_tol!r}", code=_CONTROL_INVALID)

    y_list = _float_sequence(y, "y")
    n = len(y_list)
    if n < 2:
        raise EvalError(
            f"stress_test_regimes requires at least 2 samples, got {n}",
            code=_CONTROL_INVALID,
        )
    n_x = _sample_count(X)
    if n_x != n:
        raise EvalError(f"X sample count ({n_x}) must equal y length ({n})", code=_CONTROL_INVALID)
    y_arr = np.asarray(y_list, dtype=np.float64)

    base_preds = _to_pred_array(predict_fn(X), n, "predict_fn(X)")
    mode_discrete, mode_binary_1d, mode_bin_thresh = _infer_regime_metric_mode(y_arr, base_preds)

    def _score(
        yt: np.ndarray[Any, np.dtype[np.float64]], yp: np.ndarray[Any, np.dtype[np.float64]]
    ) -> float:
        if metric_fn is not None:
            return _finite_float(metric_fn(yt, yp), "metric_fn result")
        return _default_regime_metric(
            yt,
            yp,
            is_discrete=mode_discrete,
            is_binary_1d=mode_binary_1d,
            binary_threshold=mode_bin_thresh,
        )

    def _max_abs_diff(
        a: np.ndarray[Any, np.dtype[np.float64]],
        b: np.ndarray[Any, np.dtype[np.float64]],
        label: str,
    ) -> float:
        d = float(np.max(np.abs(a - b)))
        if not math.isfinite(d):
            raise EvalError(f"{label} difference overflowed float64", code=_CONTROL_INVALID)
        return _canonical_zero(d)

    base_score = _score(y_arr, base_preds)

    # (d) Row-order permutation invariance
    perm_rng = np.random.default_rng(_derive_seed(s, "regime_perm"))
    perm = perm_rng.permutation(n)
    if bool(np.array_equal(perm, np.arange(n))):
        perm = np.roll(perm, 1)
    perm_preds = _to_pred_array(
        predict_fn(_index_rows(X, perm.tolist())), n, "predict_fn(X_permuted)"
    )
    if perm_preds.shape != base_preds.shape:
        raise EvalError(
            f"predict_fn(X_permuted) output shape {perm_preds.shape} does not match "
            f"predict_fn(X) output shape {base_preds.shape}",
            code=_CONTROL_INVALID,
        )
    inv_perm = np.argsort(perm)
    unpermuted_preds = perm_preds[inv_perm]
    order_max_diff = _max_abs_diff(unpermuted_preds, base_preds, "permuted prediction")
    order_invariant = order_max_diff <= tol
    permuted_score = _score(y_arr, unpermuted_preds)

    # (c) Singleton / batch-size-1 fallback
    singleton_supported = True
    singleton_error: str | None = None
    singleton_score: float | None = None
    singleton_max_diff: float | None = None
    singleton_consistent = False
    singleton_preds: np.ndarray[Any, np.dtype[np.float64]] | None = None
    try:
        rows_out: list[np.ndarray[Any, np.dtype[np.float64]]] = []
        for i in range(n):
            p_i = _to_pred_array(predict_fn(_index_rows(X, [i])), 1, f"predict_fn(X[{i}:{i + 1}])")
            rows_out.append(p_i)
        singleton_preds = np.concatenate(rows_out, axis=0)
        if singleton_preds.shape != base_preds.shape:
            raise ValueError(
                f"singleton stacked shape {singleton_preds.shape} != batch shape {base_preds.shape}"
            )
        singleton_score = _score(y_arr, singleton_preds)
        singleton_max_diff = _max_abs_diff(singleton_preds, base_preds, "singleton prediction")
        singleton_consistent = singleton_max_diff <= tol
    except Exception as exc:
        singleton_supported = False
        singleton_error = f"{type(exc).__name__}: {exc}"
        singleton_consistent = False

    # (a) Pure-inductive ablation
    ind_score: float | None = None
    trans_gap: float | None = None
    max_ind_diff: float | None = None
    if inductive_predict_fn is not None:
        ind_preds = _to_pred_array(inductive_predict_fn(X), n, "inductive_predict_fn(X)")
        if ind_preds.shape != base_preds.shape:
            raise EvalError(
                f"inductive_predict_fn output shape {ind_preds.shape} does not match "
                f"predict_fn output shape {base_preds.shape}",
                code=_CONTROL_INVALID,
            )
        ind_score = _score(y_arr, ind_preds)
        raw_tgap = base_score - ind_score
        if not math.isfinite(raw_tgap):
            raise EvalError("transductive_gap overflowed float64", code=_CONTROL_INVALID)
        trans_gap = _canonical_zero(raw_tgap)
        max_ind_diff = _max_abs_diff(base_preds, ind_preds, "inductive prediction")
    elif singleton_supported and singleton_score is not None and singleton_max_diff is not None:
        ind_score = singleton_score
        raw_tgap = base_score - singleton_score
        if not math.isfinite(raw_tgap):
            raise EvalError("transductive_gap overflowed float64", code=_CONTROL_INVALID)
        trans_gap = _canonical_zero(raw_tgap)
        max_ind_diff = singleton_max_diff

    trans_over_reliance = (
        (trans_gap is not None and trans_gap > drop_tol)
        or (max_ind_diff is not None and max_ind_diff > tol)
        or (inductive_predict_fn is None and not singleton_supported)
    )

    # (b) Class-prior / target-prior skew (overflow-safe normalized weights for arbitrary sf > 1)
    skew_rng = np.random.default_rng(_derive_seed(s, "regime_skew"))
    unique_vals = np.unique(y_arr)
    if unique_vals.size >= 2 and unique_vals.size <= max(2, min(20, n // 2 + 1)):
        target_cls = float(unique_vals[-1])
        is_target = y_arr == target_cls
    else:
        med_y = float(np.median(y_arr))
        is_target = y_arr >= med_y
    n_t = int(np.sum(is_target))
    n_o = n - n_t
    inv_sf = 1.0 / sf
    denom_w = float(n_t) + float(n_o) * inv_sf
    probs = np.where(is_target, 1.0 / denom_w, inv_sf / denom_w)
    probs = probs / float(np.sum(probs))
    skew_idx = skew_rng.choice(n, size=n, replace=True, p=probs).tolist()
    skew_preds = _to_pred_array(predict_fn(_index_rows(X, skew_idx)), n, "predict_fn(X_skewed)")
    if skew_preds.shape != base_preds.shape:
        raise EvalError(
            f"predict_fn(X_skewed) output shape {skew_preds.shape} does not match "
            f"predict_fn(X) output shape {base_preds.shape}",
            code=_CONTROL_INVALID,
        )
    skew_y = y_arr[np.asarray(skew_idx, dtype=np.intp)]
    skewed_score = _score(skew_y, skew_preds)
    raw_skew_drop = base_score - skewed_score
    if not math.isfinite(raw_skew_drop):
        raise EvalError("skew_score_drop overflowed float64", code=_CONTROL_INVALID)
    skew_score_drop = _canonical_zero(raw_skew_drop)
    expected_skew_preds = base_preds[np.asarray(skew_idx, dtype=np.intp)]
    skew_pred_drift = _max_abs_diff(skew_preds, expected_skew_preds, "skewed prediction")

    flags: list[str] = []
    if not order_invariant:
        flags.append("order_dependent")
    if not singleton_supported:
        flags.append("singleton_crash")
    elif not singleton_consistent:
        flags.append("batch_dependent_predictions")
    if skew_pred_drift > tol:
        flags.append("prior_skew_pred_drift")
    if skew_score_drop > drop_tol:
        flags.append("prior_skew_degradation")
    if trans_over_reliance:
        flags.append("transductive_over_reliance")

    return RegimeStressReport(
        n_samples=n,
        seed=s,
        skew_factor=sf,
        atol=tol,
        baseline_score=base_score,
        inductive_score=ind_score,
        transductive_gap=trans_gap,
        max_inductive_pred_diff=max_ind_diff,
        transductive_over_reliance=trans_over_reliance,
        skewed_score=skewed_score,
        skew_score_drop=skew_score_drop,
        skew_pred_drift=skew_pred_drift,
        singleton_supported=singleton_supported,
        singleton_score=singleton_score,
        singleton_max_diff=singleton_max_diff,
        singleton_consistent=singleton_consistent,
        singleton_error=singleton_error,
        order_invariant=order_invariant,
        order_max_diff=order_max_diff,
        permuted_score=permuted_score,
        brittle_flags=tuple(flags),
        is_brittle=bool(flags),
    )


def _scalar_or_mean_sequence(
    value: float | Sequence[float] | np.ndarray[Any, Any],
    name: str,
    expected_len: int,
) -> tuple[float, list[float] | None]:
    if isinstance(value, int | float | np.integer | np.floating) and not isinstance(
        value, bool | np.bool_
    ):
        return _finite_float(value, name), None
    seq = _float_sequence(value, name)
    if len(seq) != expected_len:
        raise EvalError(
            f"{name} length ({len(seq)}) must equal action length ({expected_len})",
            code=_CONTROL_INVALID,
        )
    return _exact_mean(seq), seq


@dataclass(frozen=True)
class DecisionLinkageReport:
    """Decision-linkage and fortified non-inferiority audit linking surrogate losses to
    actual downstream discrete action changes."""

    n_items: int
    n_divergent: int
    action_divergence_rate: float
    zero_behavioral_change: bool
    cosmetic_loss_improvement: bool
    fortified_non_inferior: bool | None
    status: DecisionLinkageStatus
    parent_loss: float | None = None
    candidate_loss: float | None = None
    loss_delta: float | None = None
    parent_score: float | None = None
    candidate_score: float | None = None
    score_delta: float | None = None
    divergent_score_delta: float | None = None
    non_inferiority_margin: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "action_divergence_rate": self.action_divergence_rate,
            "candidate_loss": self.candidate_loss,
            "candidate_score": self.candidate_score,
            "cosmetic_loss_improvement": self.cosmetic_loss_improvement,
            "divergent_score_delta": self.divergent_score_delta,
            "fortified_non_inferior": self.fortified_non_inferior,
            "loss_delta": self.loss_delta,
            "n_divergent": self.n_divergent,
            "n_items": self.n_items,
            "non_inferiority_margin": self.non_inferiority_margin,
            "parent_loss": self.parent_loss,
            "parent_score": self.parent_score,
            "score_delta": self.score_delta,
            "status": self.status,
            "zero_behavioral_change": self.zero_behavioral_change,
        }


def check_decision_linkage(
    parent_actions: Sequence[Any] | np.ndarray[Any, Any],
    candidate_actions: Sequence[Any] | np.ndarray[Any, Any],
    *,
    parent_loss: float | Sequence[float] | np.ndarray[Any, Any] | None = None,
    candidate_loss: float | Sequence[float] | np.ndarray[Any, Any] | None = None,
    candidate_scores: float | Sequence[float] | np.ndarray[Any, Any] | None = None,
    parent_scores: float | Sequence[float] | np.ndarray[Any, Any] | None = None,
    non_inferiority_margin: float = 0.0,
) -> DecisionLinkageReport:
    """Compute exact action divergence rate between ``parent_actions`` and
    ``candidate_actions``, flagging zero-behavioral-change surrogate/NLL improvements and
    auditing fortified non-inferiority."""
    for arr_val, arr_name in (
        (parent_actions, "parent_actions"),
        (candidate_actions, "candidate_actions"),
    ):
        if isinstance(arr_val, str | bytes) or not isinstance(arr_val, Sequence | np.ndarray):
            raise EvalError(
                f"{arr_name} must be a 1-D sequence or array, got {type(arr_val).__name__}",
                code=_CONTROL_INVALID,
            )
        if isinstance(arr_val, np.ndarray) and arr_val.ndim != 1:
            raise EvalError(
                f"{arr_name} must be 1-D, got shape {arr_val.shape}",
                code=_CONTROL_INVALID,
            )

    p_acts = (
        parent_actions.tolist() if isinstance(parent_actions, np.ndarray) else list(parent_actions)
    )
    c_acts = (
        candidate_actions.tolist()
        if isinstance(candidate_actions, np.ndarray)
        else list(candidate_actions)
    )
    n = len(p_acts)
    if n == 0:
        raise EvalError("parent_actions must be non-empty", code=_CONTROL_INVALID)
    if len(c_acts) != n:
        raise EvalError(
            f"parent_actions length ({n}) must equal candidate_actions length ({len(c_acts)})",
            code=_CONTROL_INVALID,
        )
    if (parent_loss is None) != (candidate_loss is None):
        raise EvalError(
            "parent_loss and candidate_loss must either both be provided or both be None",
            code=_CONTROL_INVALID,
        )
    if (parent_scores is None) != (candidate_scores is None):
        raise EvalError(
            "parent_scores and candidate_scores must either both be provided or both be None",
            code=_CONTROL_INVALID,
        )
    margin = _finite_float(non_inferiority_margin, "non_inferiority_margin")
    if margin < 0.0:
        raise EvalError(
            f"non_inferiority_margin must be >= 0, got {margin!r}",
            code=_CONTROL_INVALID,
        )

    for arr_items, arr_name in ((p_acts, "parent_actions"), (c_acts, "candidate_actions")):
        for idx, elem in enumerate(arr_items):
            if (isinstance(elem, float | np.floating) and math.isnan(float(elem))) or (
                isinstance(elem, complex | np.complexfloating)
                and (math.isnan(float(elem.real)) or math.isnan(float(elem.imag)))
            ):
                raise EvalError(
                    f"{arr_name}[{idx}] must not contain NaN",
                    code=_CONTROL_INVALID,
                )

    divergent_indices = [
        i for i, (pa, ca) in enumerate(zip(p_acts, c_acts, strict=True)) if pa != ca
    ]
    n_div = len(divergent_indices)
    div_rate = _canonical_zero(n_div / n)
    zero_beh = n_div == 0

    p_loss_mean: float | None = None
    c_loss_mean: float | None = None
    loss_delta: float | None = None
    loss_improved: bool | None = None
    loss_non_inf: bool | None = None
    if parent_loss is not None and candidate_loss is not None:
        p_loss_mean, _ = _scalar_or_mean_sequence(parent_loss, "parent_loss", n)
        c_loss_mean, _ = _scalar_or_mean_sequence(candidate_loss, "candidate_loss", n)
        raw_ld = c_loss_mean - p_loss_mean
        if not math.isfinite(raw_ld):
            raise EvalError(
                "candidate_loss - parent_loss overflowed float64",
                code=_CONTROL_INVALID,
            )
        loss_delta = _canonical_zero(raw_ld)
        loss_improved = c_loss_mean < p_loss_mean
        loss_non_inf = loss_delta <= margin

    p_score_mean: float | None = None
    c_score_mean: float | None = None
    score_delta: float | None = None
    score_improved: bool | None = None
    score_non_inf: bool | None = None
    div_score_delta: float | None = None
    if parent_scores is not None and candidate_scores is not None:
        p_score_mean, p_seq = _scalar_or_mean_sequence(parent_scores, "parent_scores", n)
        c_score_mean, c_seq = _scalar_or_mean_sequence(candidate_scores, "candidate_scores", n)
        raw_sd = c_score_mean - p_score_mean
        if not math.isfinite(raw_sd):
            raise EvalError(
                "candidate_scores - parent_scores overflowed float64", code=_CONTROL_INVALID
            )
        score_delta = _canonical_zero(raw_sd)
        score_improved = c_score_mean > p_score_mean
        score_non_inf = score_delta >= -margin
        if p_seq is not None and c_seq is not None and divergent_indices:
            div_diffs: list[float] = []
            for i in divergent_indices:
                di = c_seq[i] - p_seq[i]
                if not math.isfinite(di):
                    raise EvalError(
                        f"divergent score difference at index {i} overflowed float64",
                        code=_CONTROL_INVALID,
                    )
                div_diffs.append(di)
            div_score_delta = _exact_mean(div_diffs)
            if not math.isfinite(div_score_delta):
                raise EvalError("divergent_score_delta overflowed float64", code=_CONTROL_INVALID)

    cosmetic = zero_beh and bool(loss_improved)
    fortified: bool | None
    if score_non_inf is False or loss_non_inf is False:
        fortified = False
        status: DecisionLinkageStatus = "regressed"
    elif score_non_inf is None and loss_non_inf is None:
        fortified = None
        status = "no_change" if zero_beh else "actions_changed_unscored"
    else:
        fortified = True
        if zero_beh:
            status = "cosmetic_only" if cosmetic else "no_change"
        elif score_improved is True or (score_improved is None and loss_improved is True):
            status = "fortified_improved"
        else:
            status = "fortified_non_inferior"

    return DecisionLinkageReport(
        n_items=n,
        n_divergent=n_div,
        action_divergence_rate=div_rate,
        zero_behavioral_change=zero_beh,
        cosmetic_loss_improvement=cosmetic,
        fortified_non_inferior=fortified,
        status=status,
        parent_loss=p_loss_mean,
        candidate_loss=c_loss_mean,
        loss_delta=loss_delta,
        parent_score=p_score_mean,
        candidate_score=c_score_mean,
        score_delta=score_delta,
        divergent_score_delta=div_score_delta,
        non_inferiority_margin=margin,
    )
