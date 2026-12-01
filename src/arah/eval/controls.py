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
from collections.abc import Mapping, Sequence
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
    "evaluate_edit_against_controls",
    "matched_random_overlay",
    "whole_model_controls",
]

ControlVerdict = Literal["beat_controls", "no_fix_found", "not_significant", "inconclusive"]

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
