"""Forward-only causal attribution, 2x2 Location x Construction factorial decomposition,
counterfactual-first edit previews, and 1-ULP stability spectra.

Every function snapshots and restores all model parameters and buffers bit-identically in a
``finally`` block so the model is never left mutated, even if a callback or forward budget
raises mid-evaluation. Off-POSIX safe: zero imports of ``arah.store`` or ``fcntl``.
"""

from __future__ import annotations

import hashlib
import inspect
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from arah.claim.two_layer import (
    SubULPReport,
    WeightGapCertificate,
    check_sub_ulp_stagnation,
    verify_weight_gap,
)
from arah.errors import ClaimError, EvalError, FeedbackError, ForwardBudgetError
from arah.eval.controls import matched_random_overlay
from arah.meter import ForwardMeter, with_budget
from arah.reach import ReachReport

__all__ = [
    "AblationMode",
    "DriverClass",
    "EditPreview",
    "LocationConstructionReport",
    "LocationReport",
    "ReachedStatus",
    "RegionFinding",
    "ULPSpectrumEntry",
    "ULPSpectrumReport",
    "decompose_location_construction",
    "locate_causal_regions",
    "preview_edit",
    "ulp_stability_spectrum",
]

AblationMode = Literal["zero", "negate", "mean", "noise"]
ReachedStatus = Literal["reached", "read_without_effect", "never_read", "unknown"]
DriverClass = Literal[
    "location_and_construction",
    "construction_dominant",
    "location_dominant",
    "no_clear_effect",
]

_MAX_SEED = (1 << 63) - 1
_ABLATION_MODES: frozenset[str] = frozenset({"zero", "negate", "mean", "noise"})
_MEAN_DOWNSCALE_THRESHOLD = math.ldexp(1.0, 512)
_REACH_PRIORITY: dict[ReachedStatus, int] = {
    "reached": 3,
    "read_without_effect": 2,
    "never_read": 1,
    "unknown": 0,
}


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_model(model: object) -> nn.Module:
    if not isinstance(model, nn.Module):
        raise FeedbackError(
            f"model must be a torch.nn.Module, got {type(model).__name__}",
            code="fb.invalid",
        )
    return model


def _check_callable(fn: object, name: str) -> Callable[..., Any]:
    if not callable(fn):
        raise FeedbackError(
            f"{name} must be callable, got {type(fn).__name__}",
            code="fb.invalid",
        )
    return fn


def _check_seed(seed: object) -> int:
    if isinstance(seed, bool | np.bool_) or not isinstance(seed, int | np.integer):
        raise FeedbackError(
            f"seed must be an int in [0, {_MAX_SEED}], got {type(seed).__name__}",
            code="fb.invalid",
        )
    s = int(seed)
    if s < 0 or s > _MAX_SEED:
        raise FeedbackError(
            f"seed must lie in [0, {_MAX_SEED}], got {s!r}",
            code="fb.invalid",
        )
    return s


def _derive_seed(base_seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"arah-fb-v1:{base_seed}:{tag}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & _MAX_SEED


def _check_pos_int(value: object, name: str) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise FeedbackError(
            f"{name} must be a positive int, got {type(value).__name__}",
            code="fb.invalid",
        )
    n = int(value)
    if n < 1:
        raise FeedbackError(f"{name} must be >= 1, got {n!r}", code="fb.invalid")
    return n


def _check_finite_scalar(value: object, name: str) -> float:
    if isinstance(value, torch.Tensor):
        t = value.detach()
        if t.dtype == torch.bool or t.is_complex():
            raise FeedbackError(
                f"{name} returned unsupported tensor dtype {t.dtype}",
                code="fb.invalid",
            )
        if t.numel() != 1:
            raise FeedbackError(
                f"{name} must return a scalar, got tensor with shape {tuple(t.shape)}",
                code="fb.invalid",
            )
        raw: object = t.reshape(()).item()
    else:
        raw = value
    if isinstance(raw, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        raw, int | float | np.integer | np.floating
    ):
        raise FeedbackError(
            f"{name} must return a finite real scalar, got {type(raw).__name__}",
            code="fb.invalid",
        )
    try:
        out = float(raw)
    except OverflowError as exc:
        raise FeedbackError(
            f"{name} overflowed float64, got {raw!r}",
            code="fb.overflow",
        ) from exc
    if not math.isfinite(out):
        raise FeedbackError(
            f"{name} returned non-finite scalar {raw!r}",
            code="fb.nonfinite",
        )
    return _canonical_zero(out)


def _check_pos_float(value: object, name: str) -> float:
    x = _check_finite_scalar(value, name)
    if x <= 0.0:
        raise FeedbackError(f"{name} must be strictly > 0, got {x!r}", code="fb.invalid")
    return x


def _call_model_fn(fn: Callable[..., Any], model: nn.Module) -> Any:
    """Invoke ``fn(model)`` if it accepts a positional argument, otherwise ``fn()``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(model)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if positional or has_varargs:
        return fn(model)
    return fn()


def _all_named_parameters(
    model: nn.Module,
) -> tuple[dict[str, nn.Parameter], dict[int, list[str]]]:
    """Return every parameter name (including tied aliases) and alias lists keyed by ``id(p)``."""
    all_named: dict[str, nn.Parameter] = {}
    aliases_by_id: dict[int, list[str]] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        all_named[name] = p
        aliases_by_id.setdefault(id(p), []).append(name)
    return all_named, aliases_by_id


def _resolve_params(
    model: nn.Module,
    params: Sequence[str] | None,
) -> list[tuple[str, nn.Parameter]]:
    all_named, _ = _all_named_parameters(model)
    if params is None:
        seen_ids: set[int] = set()
        out: list[tuple[str, nn.Parameter]] = []
        for name, p in all_named.items():
            pid = id(p)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            if p.is_floating_point() and p.numel() > 0:
                out.append((name, p))
        if not out:
            raise FeedbackError(
                "model has no non-empty floating-point parameters to probe",
                code="fb.invalid",
            )
        return out
    if isinstance(params, str | bytes) or not isinstance(params, Sequence):
        raise FeedbackError(
            f"params must be a sequence of parameter names, got {type(params).__name__}",
            code="fb.invalid",
        )
    if not params:
        raise FeedbackError("params must be non-empty", code="fb.invalid")
    seen: set[str] = set()
    resolved: list[tuple[str, nn.Parameter]] = []
    for item in params:
        if not isinstance(item, str) or not item:
            raise FeedbackError(
                f"parameter names must be non-empty str, got {item!r}",
                code="fb.invalid",
            )
        if item in seen:
            raise FeedbackError(
                f"duplicate parameter name {item!r} in params",
                code="fb.invalid",
                path=item,
            )
        if item not in all_named:
            raise FeedbackError(
                f"parameter {item!r} not found in model",
                code="fb.not_found",
                path=item,
            )
        p = all_named[item]
        if not p.is_floating_point():
            raise FeedbackError(
                f"parameter {item!r} must have a real floating-point dtype, got {p.dtype}",
                code="fb.invalid",
                path=item,
            )
        if p.numel() == 0:
            raise FeedbackError(
                f"parameter {item!r} is empty (numel == 0)",
                code="fb.invalid",
                path=item,
            )
        seen.add(item)
        resolved.append((item, p))
    return resolved


def _check_finite_float_tensor(tensor: object, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise FeedbackError(
            f"{name} must be a torch.Tensor, got {type(tensor).__name__}",
            code="fb.invalid",
        )
    if not tensor.is_floating_point():
        raise FeedbackError(
            f"{name} must have a real floating-point dtype, got {tensor.dtype}",
            code="fb.invalid",
        )
    if tensor.numel() == 0:
        raise FeedbackError(f"{name} must be non-empty", code="fb.invalid")
    if not bool(torch.isfinite(tensor.detach()).all().item()):
        raise FeedbackError(
            f"{name} contains non-finite values (NaN or Inf)",
            code="fb.nonfinite",
        )
    return tensor.detach()


class _ModelSnapshot:
    """Bit-identical snapshot of every unique parameter and buffer in a module."""

    def __init__(
        self,
        param_snaps: list[tuple[torch.Tensor, torch.Tensor]],
        buffer_snaps: list[tuple[torch.Tensor, torch.Tensor]],
        by_id: dict[int, torch.Tensor],
    ) -> None:
        self._param_snaps = param_snaps
        self._buffer_snaps = buffer_snaps
        self.by_id = by_id

    def restore_buffers(self) -> None:
        with torch.no_grad():
            for buf, snap in self._buffer_snaps:
                buf.detach().copy_(snap.to(device=buf.device, dtype=buf.dtype))

    def restore_all(self) -> None:
        with torch.no_grad():
            for param, snap in self._param_snaps:
                param.detach().copy_(snap.to(device=param.device, dtype=param.dtype))
            for buf, snap in self._buffer_snaps:
                buf.detach().copy_(snap.to(device=buf.device, dtype=buf.dtype))


@contextmanager
def _snapshot_model_state(model: nn.Module) -> Iterator[_ModelSnapshot]:
    """Snapshot every unique parameter and buffer byte-identically and restore in ``finally``."""
    param_snaps: list[tuple[torch.Tensor, torch.Tensor]] = []
    buffer_snaps: list[tuple[torch.Tensor, torch.Tensor]] = []
    seen: set[int] = set()
    by_id: dict[int, torch.Tensor] = {}

    for _, p in model.named_parameters(remove_duplicate=False):
        tid = id(p)
        if tid not in seen:
            seen.add(tid)
            snap = p.detach().cpu().clone()
            param_snaps.append((p, snap))
            by_id[tid] = snap
    for _, b in model.named_buffers(remove_duplicate=False):
        tid = id(b)
        if tid not in seen:
            seen.add(tid)
            snap = b.detach().cpu().clone()
            buffer_snaps.append((b, snap))
            by_id[tid] = snap

    state = _ModelSnapshot(param_snaps, buffer_snaps, by_id)
    try:
        yield state
    finally:
        state.restore_all()


def _restore_param(param: nn.Parameter, snap_cpu: torch.Tensor) -> None:
    with torch.no_grad():
        param.detach().copy_(snap_cpu.to(device=param.device, dtype=param.dtype))


def _safe_apply_delta(
    param: nn.Parameter,
    snap_cpu: torch.Tensor,
    delta_t: torch.Tensor,
    param_name: str,
) -> None:
    """Apply ``snap + delta`` in ``param.dtype`` and raise ``fb.overflow`` on non-finite result."""
    w_new = snap_cpu.to(device=param.device, dtype=param.dtype) + delta_t.to(
        device=param.device, dtype=param.dtype
    )
    if not bool(torch.isfinite(w_new).all().item()):
        raise FeedbackError(
            f"applying delta to {param_name!r} overflowed dtype {param.dtype}",
            code="fb.overflow",
            path=param_name,
        )
    param.detach().copy_(w_new)


def _step_one_ulp(w: torch.Tensor, positive_mask: torch.Tensor) -> torch.Tensor:
    """Exact ``+-1 ULP`` step via ``torch.nextafter`` without overflowing to ``+-inf``."""
    finfo = torch.finfo(w.dtype)
    pos_target = torch.full_like(w, math.inf)
    neg_target = torch.full_like(w, -math.inf)
    # Guard boundary elements already at +-finfo.max so they step inward instead of to +-inf
    go_pos = positive_mask.to(device=w.device)
    go_pos = torch.where(w >= finfo.max, torch.zeros_like(go_pos), go_pos)
    go_pos = torch.where(w <= -finfo.max, torch.ones_like(go_pos), go_pos)
    target = torch.where(go_pos, pos_target, neg_target)
    return torch.nextafter(w, target)


def _exact_mean(values: Sequence[float]) -> float:
    max_abs = max(abs(x) for x in values)
    if max_abs == 0.0:
        return 0.0
    if max_abs > _MEAN_DOWNSCALE_THRESHOLD:
        _, exp = math.frexp(max_abs)
        scale = math.ldexp(1.0, max(0, exp - 512))
        return _canonical_zero((math.fsum(x / scale for x in values) / float(len(values))) * scale)
    return _canonical_zero(math.fsum(values) / float(len(values)))


# ------------------------------------------- 1. Forward-Only Causal Attribution & Editability


@dataclass(frozen=True)
class RegionFinding:
    """Causal importance, local editability, and 1-ULP sensitivity for one parameter region."""

    param_name: str
    region_desc: str
    base_loss: float
    ablated_loss: float
    causal_delta: float
    editability_delta: float
    ulp_flip_rate: float
    max_output_drift_1ulp: float
    reached_status: ReachedStatus

    def to_json(self) -> dict[str, Any]:
        return {
            "ablated_loss": self.ablated_loss,
            "base_loss": self.base_loss,
            "causal_delta": self.causal_delta,
            "editability_delta": self.editability_delta,
            "max_output_drift_1ulp": self.max_output_drift_1ulp,
            "param_name": self.param_name,
            "reached_status": self.reached_status,
            "region_desc": self.region_desc,
            "ulp_flip_rate": self.ulp_flip_rate,
        }


@dataclass(frozen=True)
class LocationReport:
    """Forward-only causal attribution and editability report across parameter regions."""

    base_loss: float
    mode: AblationMode
    findings: tuple[RegionFinding, ...]
    causal_ranking: tuple[str, ...]
    editability_ranking: tuple[str, ...]
    skipped_never_read: tuple[str, ...]
    skipped_budget: tuple[str, ...]
    forward_passes_used: int

    def to_json(self) -> dict[str, Any]:
        return {
            "base_loss": self.base_loss,
            "causal_ranking": list(self.causal_ranking),
            "editability_ranking": list(self.editability_ranking),
            "findings": [f.to_json() for f in self.findings],
            "forward_passes_used": self.forward_passes_used,
            "mode": self.mode,
            "skipped_budget": list(self.skipped_budget),
            "skipped_never_read": list(self.skipped_never_read),
        }


def _reach_status_for(aliases: Sequence[str], reach_report: ReachReport | None) -> ReachedStatus:
    if reach_report is None:
        return "unknown"
    best: ReachedStatus = "unknown"
    for alias in aliases:
        if alias in reach_report.reached:
            status: ReachedStatus = "reached"
        elif alias in reach_report.read_without_effect:
            status = "read_without_effect"
        elif alias in reach_report.never_read:
            status = "never_read"
        else:
            status = "unknown"
        if _REACH_PRIORITY[status] > _REACH_PRIORITY[best]:
            best = status
    return best


def _apply_ablation(param: nn.Parameter, mode: AblationMode, seed: int) -> None:
    with torch.no_grad():
        if mode == "zero":
            param.detach().zero_()
        elif mode == "negate":
            param.detach().neg_()
        elif mode == "mean":
            t_f64 = param.detach().to(device="cpu", dtype=torch.float64)
            max_abs = float(t_f64.abs().max().item())
            if max_abs == 0.0:
                mean_f64 = 0.0
            elif max_abs > _MEAN_DOWNSCALE_THRESHOLD:
                _, exp = math.frexp(max_abs)
                scale = math.ldexp(1.0, max(0, exp - 512))
                mean_f64 = float((t_f64 / scale).mean().item()) * scale
            else:
                mean_f64 = float(t_f64.mean().item())
            mean_val = torch.tensor(mean_f64, dtype=torch.float64).to(dtype=param.dtype)
            if not bool(torch.isfinite(mean_val).item()):
                raise FeedbackError("mean ablation overflowed parameter dtype", code="fb.overflow")
            param.detach().fill_(float(mean_val.item()))
        elif mode == "noise":
            try:
                overlay = matched_random_overlay(param.detach(), seed=seed, preserve_norm=True)
            except EvalError as exc:
                code = "fb.overflow" if "overflow" in str(exc).lower() else "fb.invalid"
                raise FeedbackError(str(exc), code=code) from exc
            param.detach().copy_(overlay)


def locate_causal_regions(
    model: nn.Module,
    loss_fn: Callable[..., Any],
    *,
    params: Sequence[str] | None = None,
    mode: AblationMode = "zero",
    budget: int | ForwardMeter | None = None,
    reach_report: ReachReport | None = None,
    seed: int = 0,
) -> LocationReport:
    """Forward-only causal ablation separating causal importance from local editability.

    Parameters tagged ``never_read`` in ``reach_report`` are recorded with zero deltas without
    spending any forward passes. Every parameter and buffer is restored bit-identically in
    ``finally``.
    """
    mod = _check_model(model)
    fn = _check_callable(loss_fn, "loss_fn")
    if mode not in _ABLATION_MODES:
        raise FeedbackError(
            f"mode must be one of {sorted(_ABLATION_MODES)}, got {mode!r}",
            code="fb.invalid",
        )
    s = _check_seed(seed)
    if reach_report is not None and not isinstance(reach_report, ReachReport):
        raise FeedbackError(
            f"reach_report must be a ReachReport or None, got {type(reach_report).__name__}",
            code="fb.invalid",
        )

    budget_int: int | None = None
    external_meter: ForwardMeter | None = None
    if budget is not None:
        if isinstance(budget, ForwardMeter):
            external_meter = budget
        else:
            budget_int = _check_pos_int(budget, "budget")

    _, aliases_by_id = _all_named_parameters(mod)
    targets = _resolve_params(mod, params)
    for name, p in targets:
        if not bool(torch.isfinite(p.detach()).all().item()):
            raise FeedbackError(
                f"parameter {name!r} contains non-finite values",
                code="fb.nonfinite",
                path=name,
            )

    @contextmanager
    def _budget_ctx() -> Iterator[ForwardMeter | None]:
        if budget_int is not None:
            with with_budget(mod, forward=budget_int) as m:
                yield m
        else:
            yield external_meter

    with _snapshot_model_state(mod) as snap_state, _budget_ctx() as meter, torch.no_grad():
        snaps = snap_state.by_id
        start_meter_count = 0 if meter is None else meter.count
        eval_calls = 0

        def _used_passes() -> int:
            m_used = 0 if meter is None else (meter.count - start_meter_count)
            return max(eval_calls, m_used)

        def _remaining_passes() -> int | None:
            if meter is None:
                return None
            return max(0, meter.limit - (start_meter_count + _used_passes()))

        def _eval_loss() -> float:
            nonlocal eval_calls
            rem = _remaining_passes()
            if rem is not None and rem <= 0:
                raise ForwardBudgetError("forward budget exhausted during locate_causal_regions")
            eval_calls += 1
            snap_state.restore_buffers()
            try:
                return _check_finite_scalar(_call_model_fn(fn, mod), "loss_fn")
            finally:
                snap_state.restore_buffers()

        try:
            base_loss = _eval_loss()
        except ForwardBudgetError as exc:
            raise FeedbackError(
                f"forward budget exhausted before baseline evaluation: {exc}",
                code="fb.budget",
            ) from exc

        findings: list[RegionFinding] = []
        skipped_never_read: list[str] = []
        skipped_budget: list[str] = []

        for idx, (name, p) in enumerate(targets):
            aliases = aliases_by_id.get(id(p), [name])
            status = _reach_status_for(aliases, reach_report)
            region_desc = f"shape={tuple(p.shape)},dtype={p.dtype}"
            if status == "never_read":
                skipped_never_read.append(name)
                findings.append(
                    RegionFinding(
                        param_name=name,
                        region_desc=region_desc,
                        base_loss=base_loss,
                        ablated_loss=base_loss,
                        causal_delta=0.0,
                        editability_delta=0.0,
                        ulp_flip_rate=0.0,
                        max_output_drift_1ulp=0.0,
                        reached_status="never_read",
                    )
                )
                continue

            rem = _remaining_passes()
            if rem is not None and rem <= 0:
                skipped_budget.append(name)
                continue

            snap_cpu = snaps[id(p)]
            # 1. Causal ablation
            _apply_ablation(p, mode, _derive_seed(s, f"ablate:{idx}:{name}"))
            try:
                ablated_loss = _eval_loss()
            except ForwardBudgetError:
                _restore_param(p, snap_cpu)
                snap_state.restore_buffers()
                skipped_budget.append(name)
                continue
            finally:
                _restore_param(p, snap_cpu)
                snap_state.restore_buffers()

            causal_delta = _canonical_zero(ablated_loss - base_loss)
            if not math.isfinite(causal_delta):
                raise FeedbackError(
                    f"causal_delta for {name!r} overflowed float64",
                    code="fb.overflow",
                    path=name,
                )

            # 2. Local editability probes (scale +-10% and small matched directional step)
            best_probe_loss = base_loss
            snap_f64 = snap_cpu.to(torch.float64)
            max_abs_w = float(snap_f64.abs().max().item())
            edit_candidates: list[torch.Tensor] = []
            if max_abs_w > 0.0:
                edit_candidates.append((snap_f64 * 0.9).to(dtype=p.dtype))
                edit_candidates.append((snap_f64 * 1.1).to(dtype=p.dtype))
                dir_seed = _derive_seed(s, f"editdir:{idx}:{name}")
                try:
                    overlay = matched_random_overlay(snap_f64, seed=dir_seed, preserve_norm=True)
                except EvalError:
                    overlay = None
                if overlay is not None:
                    step = 0.05 * overlay
                    edit_candidates.append((snap_f64 + step).to(dtype=p.dtype))
                    edit_candidates.append((snap_f64 - step).to(dtype=p.dtype))
            else:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(_derive_seed(s, f"editzero:{idx}:{name}"))
                unit = torch.randn(snap_cpu.shape, generator=gen, dtype=torch.float64)
                u_norm = float(torch.linalg.vector_norm(unit).item())
                if u_norm > 0.0:
                    unit = (unit / u_norm) * 0.05
                    edit_candidates.append(unit.to(dtype=p.dtype))
                    edit_candidates.append((-unit).to(dtype=p.dtype))

            for cand in edit_candidates:
                rem = _remaining_passes()
                if rem is not None and rem <= 0:
                    break
                if not bool(torch.isfinite(cand).all().item()):
                    continue
                p.detach().copy_(cand.to(device=p.device, dtype=p.dtype))
                try:
                    probe_loss = _eval_loss()
                except ForwardBudgetError:
                    break
                finally:
                    _restore_param(p, snap_cpu)
                    snap_state.restore_buffers()
                if probe_loss < best_probe_loss:
                    best_probe_loss = probe_loss

            edit_diff = base_loss - best_probe_loss
            if not math.isfinite(edit_diff):
                raise FeedbackError(
                    f"editability_delta for {name!r} overflowed float64",
                    code="fb.overflow",
                    path=name,
                )
            editability_delta = _canonical_zero(max(0.0, edit_diff))

            # 3. 1-ULP sensitivity probe (if budget permits)
            max_drift_1ulp = 0.0
            ulp_changes = 0
            ulp_trials = 0
            for sign_flag in (True, False):
                rem = _remaining_passes()
                if rem is not None and rem <= 0:
                    break
                mask = torch.full(p.shape, sign_flag, dtype=torch.bool)
                stepped = _step_one_ulp(snap_cpu, mask)
                p.detach().copy_(stepped.to(device=p.device, dtype=p.dtype))
                try:
                    ulp_loss = _eval_loss()
                except ForwardBudgetError:
                    break
                finally:
                    _restore_param(p, snap_cpu)
                    snap_state.restore_buffers()
                ulp_trials += 1
                drift = _canonical_zero(abs(ulp_loss - base_loss))
                if not math.isfinite(drift):
                    raise FeedbackError(
                        f"1-ULP output drift for {name!r} overflowed float64",
                        code="fb.overflow",
                        path=name,
                    )
                if drift > max_drift_1ulp:
                    max_drift_1ulp = drift
                if drift > 0.0:
                    ulp_changes += 1

            ulp_flip_rate = _canonical_zero(
                ulp_changes / float(ulp_trials) if ulp_trials > 0 else 0.0
            )

            findings.append(
                RegionFinding(
                    param_name=name,
                    region_desc=region_desc,
                    base_loss=base_loss,
                    ablated_loss=ablated_loss,
                    causal_delta=causal_delta,
                    editability_delta=editability_delta,
                    ulp_flip_rate=ulp_flip_rate,
                    max_output_drift_1ulp=max_drift_1ulp,
                    reached_status=status,
                )
            )

        causal_ranking = tuple(
            f.param_name
            for f in sorted(findings, key=lambda x: (-abs(x.causal_delta), x.param_name))
        )
        editability_ranking = tuple(
            f.param_name
            for f in sorted(findings, key=lambda x: (-x.editability_delta, x.param_name))
        )

        return LocationReport(
            base_loss=base_loss,
            mode=mode,
            findings=tuple(findings),
            causal_ranking=causal_ranking,
            editability_ranking=editability_ranking,
            skipped_never_read=tuple(skipped_never_read),
            skipped_budget=tuple(skipped_budget),
            forward_passes_used=_used_passes(),
        )


# ----------------------------------------- 2. 2x2 Location x Construction Decomposition


@dataclass(frozen=True)
class LocationConstructionReport:
    """WeightCode Table 10 2x2 Location x Construction factorial decomposition."""

    chosen_param: str
    baseline_score: float
    chosen_construction_score: float
    random_location_construction_mean: float
    random_location_construction_scores: tuple[float, ...]
    random_locations_tested: tuple[str, ...]
    chosen_random_noise_mean: float
    chosen_random_noise_scores: tuple[float, ...]
    higher_is_better: bool
    gain_chosen_construction: float
    gain_random_location_construction: float
    gain_chosen_random_noise: float
    location_effect: float
    construction_effect: float
    interaction_effect: float
    dominant_driver: DriverClass

    def to_json(self) -> dict[str, Any]:
        return {
            "baseline_score": self.baseline_score,
            "chosen_construction_score": self.chosen_construction_score,
            "chosen_param": self.chosen_param,
            "chosen_random_noise_mean": self.chosen_random_noise_mean,
            "chosen_random_noise_scores": list(self.chosen_random_noise_scores),
            "construction_effect": self.construction_effect,
            "dominant_driver": self.dominant_driver,
            "gain_chosen_construction": self.gain_chosen_construction,
            "gain_chosen_random_noise": self.gain_chosen_random_noise,
            "gain_random_location_construction": self.gain_random_location_construction,
            "higher_is_better": self.higher_is_better,
            "interaction_effect": self.interaction_effect,
            "location_effect": self.location_effect,
            "random_location_construction_mean": self.random_location_construction_mean,
            "random_location_construction_scores": list(self.random_location_construction_scores),
            "random_locations_tested": list(self.random_locations_tested),
        }


def _classify_driver(
    g_both: float,
    g_const_only: float,
    g_loc_only: float,
    location_effect: float,
    construction_effect: float,
    tol: float = 1e-9,
) -> DriverClass:
    if g_both <= tol:
        return "no_clear_effect"
    loc_contrib = g_both - g_const_only
    const_contrib = g_both - g_loc_only
    threshold = 0.25 * g_both
    loc_needed = loc_contrib > threshold
    const_needed = const_contrib > threshold
    if loc_needed and const_needed:
        return "location_and_construction"
    if const_needed and not loc_needed:
        return "construction_dominant"
    if loc_needed and not const_needed:
        return "location_dominant"
    # Both single factors alone achieve >= 75% of g_both
    if abs(construction_effect - location_effect) <= 0.1 * g_both:
        return "location_and_construction"
    return "construction_dominant" if construction_effect > location_effect else "location_dominant"


def decompose_location_construction(
    model: nn.Module,
    eval_fn: Callable[..., Any],
    *,
    chosen_param: str,
    construction_delta: torch.Tensor,
    candidate_params: Sequence[str],
    seed: int = 0,
    n_random_locations: int = 4,
    higher_is_better: bool = True,
) -> LocationConstructionReport:
    """Run WeightCode Table 10's 2x2 Location x Construction factorial decomposition.

    Evaluates four cells:
    1. ``chosen_location + construction`` (proposed edit),
    2. ``random_location + same_construction`` (matched-shape random parameters),
    3. ``chosen_location + matched_random_noise`` (:func:`matched_random_overlay`),
    4. ``baseline`` (unedited model).

    Restores every parameter and buffer bit-identically in ``finally``.
    """
    mod = _check_model(model)
    fn = _check_callable(eval_fn, "eval_fn")
    if not isinstance(chosen_param, str) or not chosen_param:
        raise FeedbackError(
            f"chosen_param must be a non-empty str, got {chosen_param!r}",
            code="fb.invalid",
        )
    if not isinstance(higher_is_better, bool):
        raise FeedbackError(
            f"higher_is_better must be a bool, got {type(higher_is_better).__name__}",
            code="fb.invalid",
        )
    s = _check_seed(seed)
    n_rand = _check_pos_int(n_random_locations, "n_random_locations")
    delta = _check_finite_float_tensor(construction_delta, "construction_delta")

    all_named, _ = _all_named_parameters(mod)
    if chosen_param not in all_named:
        raise FeedbackError(
            f"chosen_param {chosen_param!r} not found in model",
            code="fb.not_found",
            path=chosen_param,
        )
    chosen_tensor = all_named[chosen_param]
    if not chosen_tensor.is_floating_point():
        raise FeedbackError(
            f"chosen_param {chosen_param!r} must be floating-point, got {chosen_tensor.dtype}",
            code="fb.invalid",
            path=chosen_param,
        )
    if chosen_tensor.numel() == 0:
        raise FeedbackError(
            f"chosen_param {chosen_param!r} is empty (numel == 0)",
            code="fb.invalid",
            path=chosen_param,
        )
    if not bool(torch.isfinite(chosen_tensor.detach()).all().item()):
        raise FeedbackError(
            f"chosen_param {chosen_param!r} contains non-finite values",
            code="fb.nonfinite",
            path=chosen_param,
        )
    if tuple(delta.shape) != tuple(chosen_tensor.shape):
        raise FeedbackError(
            f"construction_delta shape {tuple(delta.shape)} does not match "
            f"{chosen_param!r} shape {tuple(chosen_tensor.shape)}",
            code="fb.invalid",
            path=chosen_param,
        )

    resolved_cands = _resolve_params(mod, candidate_params)
    chosen_id = id(chosen_tensor)
    seen_cand_ids: set[int] = {chosen_id}
    eligible: list[tuple[str, nn.Parameter]] = []
    for name, p in resolved_cands:
        pid = id(p)
        if pid in seen_cand_ids or tuple(p.shape) != tuple(chosen_tensor.shape):
            continue
        seen_cand_ids.add(pid)
        eligible.append((name, p))
    if not eligible:
        raise FeedbackError(
            f"candidate_params must include at least one parameter other than {chosen_param!r} "
            f"with matching shape {tuple(chosen_tensor.shape)}",
            code="fb.invalid",
            path=chosen_param,
            hint="pass matched-shape sibling parameters in candidate_params",
        )

    # Deterministic permutation of eligible random locations
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_derive_seed(s, f"randloc:{chosen_param}"))
    perm = torch.randperm(len(eligible), generator=gen).tolist()
    selected_locs = [eligible[i] for i in perm[: min(n_rand, len(eligible))]]
    for loc_name, loc_param in selected_locs:
        if not bool(torch.isfinite(loc_param.detach()).all().item()):
            raise FeedbackError(
                f"candidate parameter {loc_name!r} contains non-finite values",
                code="fb.nonfinite",
                path=loc_name,
            )

    def _gain(score: float, base: float) -> float:
        g = _canonical_zero((score - base) if higher_is_better else (base - score))
        if not math.isfinite(g):
            raise FeedbackError(
                "decompose_location_construction gain overflowed float64",
                code="fb.overflow",
                path=chosen_param,
            )
        return g

    with _snapshot_model_state(mod) as snap_state, torch.no_grad():
        snaps = snap_state.by_id

        def _eval_once() -> float:
            snap_state.restore_buffers()
            try:
                return _check_finite_scalar(_call_model_fn(fn, mod), "eval_fn")
            finally:
                snap_state.restore_buffers()

        # Cell 4: Baseline
        baseline_score = _eval_once()

        # Cell 1: chosen_location + construction
        chosen_snap = snaps[id(chosen_tensor)]
        _safe_apply_delta(chosen_tensor, chosen_snap, delta, chosen_param)
        try:
            chosen_const_score = _eval_once()
        finally:
            _restore_param(chosen_tensor, chosen_snap)
            snap_state.restore_buffers()

        # Cell 2: random_location + same_construction
        rand_loc_scores: list[float] = []
        rand_loc_names: list[str] = []
        for loc_name, loc_param in selected_locs:
            loc_snap = snaps[id(loc_param)]
            _safe_apply_delta(loc_param, loc_snap, delta, loc_name)
            try:
                sc = _eval_once()
            finally:
                _restore_param(loc_param, loc_snap)
                snap_state.restore_buffers()
            rand_loc_scores.append(sc)
            rand_loc_names.append(loc_name)

        # Cell 3: chosen_location + matched_random_noise
        noise_scores: list[float] = []
        delta_f64 = delta.to(torch.float64)
        for trial in range(n_rand):
            try:
                noise_delta = matched_random_overlay(
                    delta_f64,
                    seed=_derive_seed(s, f"noise:{chosen_param}:{trial}"),
                    preserve_norm=True,
                )
            except EvalError as exc:
                code = "fb.overflow" if "overflow" in str(exc).lower() else "fb.invalid"
                raise FeedbackError(str(exc), code=code, path=chosen_param) from exc
            _safe_apply_delta(chosen_tensor, chosen_snap, noise_delta, chosen_param)
            try:
                sc = _eval_once()
            finally:
                _restore_param(chosen_tensor, chosen_snap)
                snap_state.restore_buffers()
            noise_scores.append(sc)

    rand_loc_mean = _exact_mean(rand_loc_scores)
    noise_mean = _exact_mean(noise_scores)

    g_both = _gain(chosen_const_score, baseline_score)
    g_const_only = _gain(rand_loc_mean, baseline_score)
    g_loc_only = _gain(noise_mean, baseline_score)

    loc_eff = _canonical_zero(0.5 * ((g_both - g_const_only) + g_loc_only))
    const_eff = _canonical_zero(0.5 * ((g_both - g_loc_only) + g_const_only))
    inter_eff = _canonical_zero((g_both - g_const_only) - g_loc_only)
    if not (math.isfinite(loc_eff) and math.isfinite(const_eff) and math.isfinite(inter_eff)):
        raise FeedbackError(
            "decompose_location_construction factorial effects overflowed float64",
            code="fb.overflow",
            path=chosen_param,
        )
    driver = _classify_driver(g_both, g_const_only, g_loc_only, loc_eff, const_eff)

    return LocationConstructionReport(
        chosen_param=chosen_param,
        baseline_score=baseline_score,
        chosen_construction_score=chosen_const_score,
        random_location_construction_mean=rand_loc_mean,
        random_location_construction_scores=tuple(rand_loc_scores),
        random_locations_tested=tuple(rand_loc_names),
        chosen_random_noise_mean=noise_mean,
        chosen_random_noise_scores=tuple(noise_scores),
        higher_is_better=higher_is_better,
        gain_chosen_construction=g_both,
        gain_random_location_construction=g_const_only,
        gain_chosen_random_noise=g_loc_only,
        location_effect=loc_eff,
        construction_effect=const_eff,
        interaction_effect=inter_eff,
        dominant_driver=driver,
    )


# --------------------------------------------------- 3. Counterfactual-First Edit Preview


@dataclass(frozen=True)
class EditPreview:
    """Counterfactual preview of applying ``delta`` to ``param_name`` before committing."""

    param_name: str
    baseline_metric: float
    edited_metric: float
    predicted_gain: float
    baseline_preserve: float | None
    edited_preserve: float | None
    preservation_delta: float | None
    weight_gap: WeightGapCertificate
    sub_ulp_report: SubULPReport

    def to_json(self) -> dict[str, Any]:
        return {
            "baseline_metric": self.baseline_metric,
            "baseline_preserve": self.baseline_preserve,
            "edited_metric": self.edited_metric,
            "edited_preserve": self.edited_preserve,
            "param_name": self.param_name,
            "predicted_gain": self.predicted_gain,
            "preservation_delta": self.preservation_delta,
            "sub_ulp_report": self.sub_ulp_report.to_json(),
            "weight_gap": self.weight_gap.to_json(),
        }


def preview_edit(
    model: nn.Module,
    eval_fn: Callable[..., Any],
    param_name: str,
    delta: torch.Tensor,
    *,
    preserve_fn: Callable[..., Any] | None = None,
) -> EditPreview:
    """Counterfactually apply ``delta`` to ``param_name``, evaluate ``eval_fn`` and optional
    ``preserve_fn``, restore the model bit-identically, and return exact gain, preservation
    delta, exact dyadic :class:`WeightGapCertificate`, and :class:`SubULPReport`."""
    mod = _check_model(model)
    fn = _check_callable(eval_fn, "eval_fn")
    p_fn = None if preserve_fn is None else _check_callable(preserve_fn, "preserve_fn")
    if not isinstance(param_name, str) or not param_name:
        raise FeedbackError(
            f"param_name must be a non-empty str, got {param_name!r}",
            code="fb.invalid",
        )
    d_tensor = _check_finite_float_tensor(delta, "delta")

    all_named, _ = _all_named_parameters(mod)
    if param_name not in all_named:
        raise FeedbackError(
            f"parameter {param_name!r} not found in model",
            code="fb.not_found",
            path=param_name,
        )
    param = all_named[param_name]
    if not param.is_floating_point():
        raise FeedbackError(
            f"parameter {param_name!r} must be floating-point, got {param.dtype}",
            code="fb.invalid",
            path=param_name,
        )
    if param.numel() == 0:
        raise FeedbackError(
            f"parameter {param_name!r} is empty (numel == 0)",
            code="fb.invalid",
            path=param_name,
        )
    if tuple(d_tensor.shape) != tuple(param.shape):
        raise FeedbackError(
            f"delta shape {tuple(d_tensor.shape)} does not match "
            f"{param_name!r} shape {tuple(param.shape)}",
            code="fb.invalid",
            path=param_name,
        )
    if not bool(torch.isfinite(param.detach()).all().item()):
        raise FeedbackError(
            f"parameter {param_name!r} contains non-finite values",
            code="fb.nonfinite",
            path=param_name,
        )

    with _snapshot_model_state(mod) as snap_state, torch.no_grad():
        w_before_cpu = snap_state.by_id[id(param)]
        try:
            sub_ulp = check_sub_ulp_stagnation(w_before_cpu, d_tensor.cpu())
        except ClaimError as exc:
            raise FeedbackError(str(exc), code="fb.invalid", path=param_name) from exc

        snap_state.restore_buffers()
        try:
            base_metric = _check_finite_scalar(_call_model_fn(fn, mod), "eval_fn")
        finally:
            snap_state.restore_buffers()

        base_pres: float | None = None
        if p_fn is not None:
            snap_state.restore_buffers()
            try:
                base_pres = _check_finite_scalar(_call_model_fn(p_fn, mod), "preserve_fn")
            finally:
                snap_state.restore_buffers()

        w_after = param.detach() + d_tensor.to(device=param.device, dtype=param.dtype)
        if not bool(torch.isfinite(w_after).all().item()):
            raise FeedbackError(
                f"applying delta to {param_name!r} overflowed dtype {param.dtype}",
                code="fb.overflow",
                path=param_name,
            )
        w_after_cpu = w_after.detach().cpu().clone()
        try:
            w_gap = verify_weight_gap(w_before_cpu, w_after_cpu)
        except ClaimError as exc:
            raise FeedbackError(str(exc), code="fb.invalid", path=param_name) from exc

        param.detach().copy_(w_after)
        snap_state.restore_buffers()
        try:
            edited_metric = _check_finite_scalar(_call_model_fn(fn, mod), "eval_fn")
        finally:
            snap_state.restore_buffers()

        predicted_gain = _canonical_zero(edited_metric - base_metric)
        if not math.isfinite(predicted_gain):
            raise FeedbackError(
                f"predicted_gain for {param_name!r} overflowed float64",
                code="fb.overflow",
                path=param_name,
            )

        edited_pres: float | None = None
        pres_delta: float | None = None
        if p_fn is not None:
            assert base_pres is not None
            snap_state.restore_buffers()
            try:
                edited_pres = _check_finite_scalar(_call_model_fn(p_fn, mod), "preserve_fn")
            finally:
                snap_state.restore_buffers()
            pres_delta = _canonical_zero(edited_pres - base_pres)
            if not math.isfinite(pres_delta):
                raise FeedbackError(
                    f"preservation_delta for {param_name!r} overflowed float64",
                    code="fb.overflow",
                    path=param_name,
                )

    return EditPreview(
        param_name=param_name,
        baseline_metric=base_metric,
        edited_metric=edited_metric,
        predicted_gain=predicted_gain,
        baseline_preserve=base_pres,
        edited_preserve=edited_pres,
        preservation_delta=pres_delta,
        weight_gap=w_gap,
        sub_ulp_report=sub_ulp,
    )


# ------------------------------------------------------- 4. 1-ULP Stability Spectrum


@dataclass(frozen=True)
class ULPSpectrumEntry:
    """1-ULP output drift and discrete prediction flip statistics for one parameter."""

    param_name: str
    dtype: str
    n_probes: int
    max_abs_output_drift: float
    rel_output_drift: float
    amplification_factor: float
    prediction_flip_rate: float
    fragile: bool
    fragility_reason: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "amplification_factor": self.amplification_factor,
            "dtype": self.dtype,
            "fragile": self.fragile,
            "fragility_reason": self.fragility_reason,
            "max_abs_output_drift": self.max_abs_output_drift,
            "n_probes": self.n_probes,
            "param_name": self.param_name,
            "prediction_flip_rate": self.prediction_flip_rate,
            "rel_output_drift": self.rel_output_drift,
        }


@dataclass(frozen=True)
class ULPSpectrumReport:
    """Model-wide 1-ULP numerical stability and fragility spectrum."""

    entries: tuple[ULPSpectrumEntry, ...]
    fragile_regions: tuple[str, ...]
    n_probes: int
    amplification_threshold: float

    def to_json(self) -> dict[str, Any]:
        return {
            "amplification_threshold": self.amplification_threshold,
            "entries": [e.to_json() for e in self.entries],
            "fragile_regions": list(self.fragile_regions),
            "n_probes": self.n_probes,
        }


def _extract_primary_tensor(output: object, name: str) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        t = output.detach()
    elif isinstance(output, tuple | list) and output and isinstance(output[0], torch.Tensor):
        t = output[0].detach()
    else:
        raise FeedbackError(
            f"{name} must return a torch.Tensor (or sequence starting with a torch.Tensor), "
            f"got {type(output).__name__}",
            code="fb.invalid",
        )
    if t.dtype == torch.bool or t.is_complex():
        raise FeedbackError(
            f"{name} returned unsupported tensor dtype {t.dtype}",
            code="fb.invalid",
        )
    if t.numel() == 0:
        raise FeedbackError(f"{name} returned an empty tensor", code="fb.invalid")
    if not bool(torch.isfinite(t).all().item()):
        raise FeedbackError(f"{name} returned non-finite values", code="fb.nonfinite")
    return t.cpu().to(torch.float64)


def _default_flip_rate(base: torch.Tensor, pert: torch.Tensor) -> float:
    if base.ndim == 1 and base.numel() >= 2:
        return 1.0 if int(torch.argmax(base).item()) != int(torch.argmax(pert).item()) else 0.0
    if base.ndim >= 2 and base.shape[-1] >= 2:
        b_idx = torch.argmax(base, dim=-1)
        p_idx = torch.argmax(pert, dim=-1)
        return _canonical_zero(float((b_idx != p_idx).to(torch.float64).mean().item()))
    return 0.0


def _eval_flip_fn(
    flip_fn: Callable[[Any, Any], Any],
    base_raw: Any,
    pert_raw: Any,
) -> float:
    res = flip_fn(base_raw, pert_raw)
    if isinstance(res, bool | np.bool_):
        return 1.0 if bool(res) else 0.0
    rate = _check_finite_scalar(res, "flip_fn")
    if not (0.0 <= rate <= 1.0):
        raise FeedbackError(
            f"flip_fn must return a bool or float in [0, 1], got {rate!r}",
            code="fb.invalid",
        )
    return rate


def _check_single_model_callable(
    fn: object, name: str, model: nn.Module
) -> Callable[[nn.Module], Any]:
    """Validate that ``fn`` is callable and accepts ``model`` as a single positional argument."""
    checked = _check_callable(fn, name)
    try:
        sig = inspect.signature(checked)
    except (TypeError, ValueError):
        return checked
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if not positional and not has_varargs:
        if len(sig.parameters) == 0:
            raise FeedbackError(
                f"{name} must accept the model as its first positional argument "
                f"(Callable[[nn.Module], Any]), got a 0-argument callable",
                code="fb.invalid",
                hint=f"pass a 1-argument callable like `lambda m: m(x)` to {name} "
                "instead of a 0-argument closure `lambda: model(x)`",
            )
        raise FeedbackError(
            f"{name} must accept the model as its first positional argument "
            f"(Callable[[nn.Module], Any]), got a callable with no positional parameters "
            f"(signature {sig})",
            code="fb.invalid",
            hint=f"pass a callable accepting `model` positionally like `lambda m: m(x)` to {name}",
        )
    try:
        sig.bind(model)
    except TypeError as exc:
        raise FeedbackError(
            f"{name} could not be bound with a single model argument: {exc}",
            code="fb.invalid",
            hint=f"pass a 1-argument callable `{name}(model)` such as `lambda m: m(x)`",
        ) from exc
    return checked


def ulp_stability_spectrum(
    model: nn.Module,
    forward_fn: Callable[[nn.Module], Any],
    *,
    params: Sequence[str] | None = None,
    seed: int = 0,
    n_probes: int = 4,
    flip_fn: Callable[[Any, Any], Any] | None = None,
    amplification_threshold: float = 1000.0,
) -> ULPSpectrumReport:
    """Perturb each parameter by exact ``+-1 ULP`` (``torch.nextafter``) along deterministic
    probe directions, measuring output drift, prediction flip rate, and fragile regions.

    ``forward_fn`` must accept ``model`` as a single positional argument (e.g.
    ``lambda m: m(x)``). Restores every parameter and buffer bit-identically in ``finally``.
    """
    mod = _check_model(model)
    fn = _check_single_model_callable(forward_fn, "forward_fn", mod)
    if flip_fn is not None:
        _check_callable(flip_fn, "flip_fn")
    s = _check_seed(seed)
    probes = _check_pos_int(n_probes, "n_probes")
    amp_thresh = _check_pos_float(amplification_threshold, "amplification_threshold")

    targets = _resolve_params(mod, params)
    for name, p in targets:
        if not bool(torch.isfinite(p.detach()).all().item()):
            raise FeedbackError(
                f"parameter {name!r} contains non-finite values",
                code="fb.nonfinite",
                path=name,
            )

    with _snapshot_model_state(mod) as snap_state, torch.no_grad():
        snaps = snap_state.by_id
        snap_state.restore_buffers()
        try:
            base_raw = fn(mod)
            base_tensor = _extract_primary_tensor(base_raw, "forward_fn")
        finally:
            snap_state.restore_buffers()
        base_max_abs = float(base_tensor.abs().max().item())

        entries: list[ULPSpectrumEntry] = []

        for idx, (name, p) in enumerate(targets):
            snap_cpu = snaps[id(p)]
            dtype_eps = float(torch.finfo(p.dtype).eps)
            max_abs_drift = 0.0
            flip_rates: list[float] = []

            for k in range(probes):
                if k == 0:
                    pos_mask = torch.ones(p.shape, dtype=torch.bool)
                elif k == 1:
                    pos_mask = torch.zeros(p.shape, dtype=torch.bool)
                elif k == 2:
                    pos_mask = (torch.arange(p.numel(), dtype=torch.int64) % 2 == 0).reshape(
                        p.shape
                    )
                elif k == 3:
                    pos_mask = (torch.arange(p.numel(), dtype=torch.int64) % 2 == 1).reshape(
                        p.shape
                    )
                else:
                    gen = torch.Generator(device="cpu")
                    gen.manual_seed(_derive_seed(s, f"ulp:{idx}:{name}:{k}"))
                    pos_mask = torch.randint(0, 2, p.shape, generator=gen, dtype=torch.int8) == 1

                perturbed = _step_one_ulp(snap_cpu, pos_mask)
                p.detach().copy_(perturbed.to(device=p.device, dtype=p.dtype))
                snap_state.restore_buffers()
                try:
                    pert_raw = fn(mod)
                    pert_tensor = _extract_primary_tensor(pert_raw, "forward_fn")
                finally:
                    _restore_param(p, snap_cpu)
                    snap_state.restore_buffers()

                if tuple(pert_tensor.shape) != tuple(base_tensor.shape):
                    raise FeedbackError(
                        f"forward_fn output shape changed from {tuple(base_tensor.shape)} "
                        f"to {tuple(pert_tensor.shape)} under 1-ULP probe of {name!r}",
                        code="fb.invalid",
                        path=name,
                    )
                drift = _canonical_zero(float((pert_tensor - base_tensor).abs().max().item()))
                if not math.isfinite(drift):
                    raise FeedbackError(
                        f"1-ULP output drift for {name!r} overflowed float64",
                        code="fb.overflow",
                        path=name,
                    )
                if drift > max_abs_drift:
                    max_abs_drift = drift

                if flip_fn is not None:
                    flip_rates.append(_eval_flip_fn(flip_fn, base_raw, pert_raw))
                else:
                    flip_rates.append(_default_flip_rate(base_tensor, pert_tensor))

            rel_drift = _canonical_zero(
                max_abs_drift / base_max_abs if base_max_abs > 0.0 else max_abs_drift
            )
            if not math.isfinite(rel_drift):
                raise FeedbackError(
                    f"1-ULP relative output drift for {name!r} overflowed float64",
                    code="fb.overflow",
                    path=name,
                )
            amp = _canonical_zero(rel_drift / dtype_eps if dtype_eps > 0.0 else 0.0)
            if not math.isfinite(amp):
                raise FeedbackError(
                    f"1-ULP amplification_factor for {name!r} overflowed float64",
                    code="fb.overflow",
                    path=name,
                )
            mean_flip = _exact_mean(flip_rates)

            reasons: list[str] = []
            if mean_flip > 0.0:
                reasons.append("prediction_flip_under_1ulp")
            if amp > amp_thresh:
                reasons.append("high_1ulp_amplification")
            fragile = bool(reasons)
            reason_str = ",".join(reasons) if reasons else None

            entries.append(
                ULPSpectrumEntry(
                    param_name=name,
                    dtype=str(p.dtype).removeprefix("torch."),
                    n_probes=probes,
                    max_abs_output_drift=max_abs_drift,
                    rel_output_drift=rel_drift,
                    amplification_factor=amp,
                    prediction_flip_rate=mean_flip,
                    fragile=fragile,
                    fragility_reason=reason_str,
                )
            )

    fragile_regions = tuple(
        e.param_name
        for e in sorted(
            (e for e in entries if e.fragile),
            key=lambda x: (-x.prediction_flip_rate, -x.amplification_factor, x.param_name),
        )
    )
    return ULPSpectrumReport(
        entries=tuple(entries),
        fragile_regions=fragile_regions,
        n_probes=probes,
        amplification_threshold=amp_thresh,
    )
