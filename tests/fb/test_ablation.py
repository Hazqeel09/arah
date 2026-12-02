"""Tests for forward-only causal attribution, 2x2 location x construction decomposition,
counterfactual edit preview, and 1-ULP stability spectrum (src/arah/fb/ablation.py)."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps
from arah.errors import FeedbackError
from arah.fb.ablation import (
    EditPreview,
    LocationConstructionReport,
    LocationReport,
    RegionFinding,
    ULPSpectrumReport,
    decompose_location_construction,
    locate_causal_regions,
    preview_edit,
    ulp_stability_spectrum,
)
from arah.meter import with_budget
from arah.reach import trace_reach


def _raw_state_bytes(model: nn.Module) -> dict[str, bytes]:
    """Exact bit-level snapshot of every parameter and buffer (distinguishes -0.0 from +0.0)."""
    out: dict[str, bytes] = {}
    for name, p in model.named_parameters():
        raw = p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        out[f"param:{name}"] = raw
    for name, b in model.named_buffers():
        raw = b.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        out[f"buf:{name}"] = raw
    return out


class _CausalVsEditableNet(nn.Module):
    """Toy network where `gate` is causally essential (zeroing it destroys output) while
    `scale_out` is the best local edit site (scaling it directly reduces loss to 0)."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Parameter(torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32))
        self.scale_out = nn.Parameter(torch.tensor([[0.5, 0.0], [0.0, 0.5]], dtype=torch.float32))
        self.unused = nn.Parameter(torch.tensor([[3.0, -2.0], [1.0, -0.0]], dtype=torch.float32))
        self.register_buffer("buf", torch.tensor([-0.0, 1.5], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mutate nothing; `unused` is never read.
        h = x @ self.gate.t()
        return h @ self.scale_out.t() + self.buf * 0.0


class _MultiBlockNet(nn.Module):
    """Network with multiple matched-shape layers for 2x2 Location x Construction tests."""

    def __init__(self, n_blocks: int = 5) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(n_blocks)])
        with torch.no_grad():
            for blk in self.blocks:
                blk.weight.copy_(torch.eye(4, dtype=torch.float32))
        self.register_buffer("tag", torch.tensor([-0.0, 2.0, -3.5, 4.0], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h


def test_locate_causal_regions_separates_causal_from_editability_and_skips_never_read() -> None:
    model = _CausalVsEditableNet()
    before = _raw_state_bytes(model)

    x = torch.tensor([[2.0, -1.0], [1.0, 3.0]], dtype=torch.float32)

    # Target is 1.05 * x (so scaling `scale_out` from 0.5 upward improves loss dramatically,
    # while `gate` is an identity matrix whose local scale also changes output, wait: make
    # gate saturated by tanh so gate is causally critical when zeroed but flat locally!).
    class _SaturatedGateNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Parameter(torch.tensor([10.0, 10.0], dtype=torch.float32))
            self.head = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
            self.unused = nn.Parameter(torch.tensor([-0.0, 2.0], dtype=torch.float32))
            self.register_buffer("buf", torch.tensor([-0.0, 1.0], dtype=torch.float32))

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            # tanh(10.0) ~= 1.0 so +/-10% perturbation of `gate` barely moves output,
            # while zeroing `gate` drops tanh(0) = 0 (huge causal delta!).
            # Meanwhile `head` is at 0.5 vs target 0.55 so +10% hits target exactly!
            return torch.tanh(self.gate) * self.head * inp + self.buf * 0.0

    net = _SaturatedGateNet()
    net_before = _raw_state_bytes(net)
    inp = torch.tensor([2.0, 2.0], dtype=torch.float32)
    target = torch.tensor([1.1, 1.1], dtype=torch.float32)  # 0.55 * 2.0

    reach = trace_reach(net, lambda: net(inp), max_ablations=10, deterministic=True)
    assert "unused" in reach.never_read

    calls = 0

    def loss_fn(m: nn.Module) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return ((m(inp) - target) ** 2).mean()

    report = locate_causal_regions(net, loss_fn, mode="zero", reach_report=reach, seed=7)
    assert isinstance(report, LocationReport)
    assert _raw_state_bytes(net) == net_before
    assert "unused" in report.skipped_never_read

    by_name = {f.param_name: f for f in report.findings}
    assert by_name["unused"].reached_status == "never_read"
    assert by_name["unused"].causal_delta == 0.0
    assert by_name["unused"].editability_delta == 0.0
    assert by_name["gate"].reached_status == "reached"
    assert by_name["head"].reached_status == "reached"

    # Causal importance: zeroing `gate` wipes output to 0 -> huge causal delta (same as head),
    # whereas local editability: `head` improves loss to ~0 while `gate` is saturated in tanh!
    assert by_name["gate"].causal_delta > 0.5
    assert by_name["head"].editability_delta > 10.0 * by_name["gate"].editability_delta
    assert report.editability_ranking[0] == "head"

    # Canonical JSON round-trip works cleanly
    encoded = canonical_dumps(report.to_json())
    assert '"param_name":"head"' in encoded

    # Verify unused model also preserved on default call
    r2 = locate_causal_regions(model, lambda m: ((m(x) - x) ** 2).mean(), mode="noise", seed=1)
    assert len(r2.findings) == 3
    assert _raw_state_bytes(model) == before


def test_locate_causal_regions_respects_budget_and_restores_on_exception() -> None:
    model = _MultiBlockNet(n_blocks=4)
    before = _raw_state_bytes(model)
    x = torch.ones(2, 4, dtype=torch.float32)

    # Budget allows baseline + 1 ablation pass -> remaining blocks skipped cleanly
    report = locate_causal_regions(
        model,
        lambda m: (m(x) ** 2).mean(),
        budget=2,
        mode="negate",
        seed=0,
    )
    assert report.forward_passes_used <= 2
    assert len(report.skipped_budget) >= 2
    assert _raw_state_bytes(model) == before

    # Existing ForwardMeter passed directly
    with with_budget(model, forward=3) as meter:
        rep_m = locate_causal_regions(
            model,
            lambda m: (m(x) ** 2).mean(),
            budget=meter,
            mode="mean",
            seed=0,
        )
        assert meter.count <= 3
        assert len(rep_m.skipped_budget) >= 1
    assert _raw_state_bytes(model) == before

    # Exception mid-scan MUST still restore model bit-identically
    counter = 0

    def exploding_loss(m: nn.Module) -> float:
        nonlocal counter
        counter += 1
        if counter == 2:
            raise RuntimeError("boom during ablation")
        return float((m(x) ** 2).mean().item())

    with pytest.raises(RuntimeError, match="boom during ablation"):
        locate_causal_regions(model, exploding_loss, mode="zero")
    assert _raw_state_bytes(model) == before


def test_decompose_location_construction_all_four_drivers() -> None:
    # 1. location_and_construction: only specific delta at specific block improves score
    class _TargetedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w0 = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.w1 = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.w2 = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.w3 = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.register_buffer("negz", torch.tensor([-0.0, 1.0], dtype=torch.float32))

    m = _TargetedModel()
    before = _raw_state_bytes(m)
    target_dir = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    # Case 1: Only w0 aligned with target_dir scores high
    def eval_both(mod: _TargetedModel) -> float:
        return float(torch.dot(mod.w0, target_dir).item())

    rep_both = decompose_location_construction(
        m,
        eval_both,
        chosen_param="w0",
        construction_delta=target_dir,
        candidate_params=["w0", "w1", "w2", "w3"],
        seed=42,
        n_random_locations=3,
    )
    assert isinstance(rep_both, LocationConstructionReport)
    assert rep_both.dominant_driver == "location_and_construction"
    assert rep_both.chosen_construction_score == pytest.approx(1.0)
    assert rep_both.random_location_construction_mean == pytest.approx(0.0)
    assert _raw_state_bytes(m) == before

    # Case 2: construction_dominant: any location with target_dir scores 1.0
    def eval_const_dom(mod: _TargetedModel) -> float:
        return float(torch.dot(mod.w0 + mod.w1 + mod.w2 + mod.w3, target_dir).item())

    rep_const = decompose_location_construction(
        m,
        eval_const_dom,
        chosen_param="w0",
        construction_delta=target_dir,
        candidate_params=["w0", "w1", "w2", "w3"],
        seed=42,
        n_random_locations=3,
    )
    assert rep_const.dominant_driver == "construction_dominant"
    assert _raw_state_bytes(m) == before

    # Case 3: location_dominant: any unit-norm perturbation at w0 scores 1.0
    def eval_loc_dom(mod: _TargetedModel) -> float:
        return float(torch.linalg.vector_norm(mod.w0).item())

    rep_loc = decompose_location_construction(
        m,
        eval_loc_dom,
        chosen_param="w0",
        construction_delta=target_dir,
        candidate_params=["w0", "w1", "w2", "w3"],
        seed=42,
        n_random_locations=3,
    )
    assert rep_loc.dominant_driver == "location_dominant"
    assert _raw_state_bytes(m) == before

    # Case 4: no_clear_effect: zero delta
    rep_none = decompose_location_construction(
        m,
        eval_both,
        chosen_param="w0",
        construction_delta=torch.zeros(4, dtype=torch.float32),
        candidate_params=["w0", "w1", "w2", "w3"],
        seed=42,
        n_random_locations=2,
    )
    assert rep_none.dominant_driver == "no_clear_effect"
    assert canonical_dumps(rep_both.to_json())
    assert _raw_state_bytes(m) == before


def test_decompose_location_construction_restores_on_exception() -> None:
    model = _MultiBlockNet(n_blocks=3)
    before = _raw_state_bytes(model)
    calls = 0

    def failing_eval(m: nn.Module) -> float:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("eval blew up")
        return 0.0

    with pytest.raises(ValueError, match="eval blew up"):
        decompose_location_construction(
            model,
            failing_eval,
            chosen_param="blocks.0.weight",
            construction_delta=torch.eye(4, dtype=torch.float32) * 0.1,
            candidate_params=["blocks.0.weight", "blocks.1.weight", "blocks.2.weight"],
        )
    assert _raw_state_bytes(model) == before


def test_preview_edit_counterfactual_sub_ulp_and_preservation() -> None:
    layer = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float32))
    layer.register_buffer("guard_buf", torch.tensor([-0.0, 3.0], dtype=torch.float32))
    before = _raw_state_bytes(layer)

    x_edit = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    x_pres = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32)

    delta = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
    prev = preview_edit(
        layer,
        lambda m: float(m(x_edit)[0, 0].item()),
        "weight",
        delta,
        preserve_fn=lambda m: float(m(x_pres)[0, 1].item()),
    )
    assert isinstance(prev, EditPreview)
    assert prev.baseline_metric == pytest.approx(1.0)
    assert prev.edited_metric == pytest.approx(1.5)
    assert prev.predicted_gain == pytest.approx(0.5)
    assert prev.preservation_delta == pytest.approx(0.0)
    assert prev.weight_gap.max_abs == pytest.approx(0.5)
    assert not prev.sub_ulp_report.nonzero_stagnated_count
    assert _raw_state_bytes(layer) == before
    assert canonical_dumps(prev.to_json())

    # Sub-ULP stagnation detection: 1e-10 on weight=1.0 in float32 is < ulp(1.0)/2 = 2^-24
    tiny_delta = torch.full_like(layer.weight, 1e-10)
    prev_tiny = preview_edit(
        layer,
        lambda m: float(m(x_edit)[0, 0].item()),
        "weight",
        tiny_delta,
    )
    assert prev_tiny.sub_ulp_report.any_stagnated
    assert prev_tiny.sub_ulp_report.nonzero_stagnated_count >= 2
    assert prev_tiny.predicted_gain == 0.0
    assert _raw_state_bytes(layer) == before

    # Exception in preserve_fn still restores byte-identically
    def bad_preserve(m: nn.Module) -> float:
        raise RuntimeError("preserve failed")

    with pytest.raises(RuntimeError, match="preserve failed"):
        preview_edit(layer, lambda m: 0.0, "weight", delta, preserve_fn=bad_preserve)
    assert _raw_state_bytes(layer) == before


def test_ulp_stability_spectrum_detects_flip_and_restores_bits() -> None:
    class _KnifeEdgeNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Two logits differing by 5e-8 (< ulp_f32(1.0) = 1.19e-7) -> 1 ULP step flips argmax!
            self.fragile = nn.Parameter(torch.tensor([1.0, 1.0], dtype=torch.float32))
            self.safe = nn.Parameter(torch.tensor([1.0, 0.0], dtype=torch.float32))
            self.register_buffer("negz", torch.tensor([-0.0], dtype=torch.float32))

        def forward(self) -> torch.Tensor:
            f64 = self.fragile.to(torch.float64)
            s64 = self.safe.to(torch.float64)
            return torch.stack([f64[0] + 5e-8 * s64[0], f64[1] + 5e-8 * s64[1]])

    net = _KnifeEdgeNet()
    before = _raw_state_bytes(net)
    spec = ulp_stability_spectrum(net, lambda m: m(), n_probes=4, seed=3)
    assert isinstance(spec, ULPSpectrumReport)
    assert _raw_state_bytes(net) == before

    entries = {e.param_name: e for e in spec.entries}
    assert entries["fragile"].prediction_flip_rate > 0.0
    assert "fragile" in spec.fragile_regions
    assert entries["safe"].prediction_flip_rate == 0.0
    assert entries["fragile"].max_abs_output_drift > 0.0
    assert canonical_dumps(spec.to_json())

    # Also test bfloat16 & custom flip_fn & exception restoration
    bf_layer = nn.Linear(2, 2, bias=False).to(torch.bfloat16)
    bf_before = _raw_state_bytes(bf_layer)
    x_bf = torch.tensor([[1.0, -1.0]], dtype=torch.bfloat16)
    spec_bf = ulp_stability_spectrum(
        bf_layer,
        lambda m: m(x_bf),
        n_probes=3,
        seed=0,
        flip_fn=lambda base, pert: bool((pert.sum() > base.sum()).item()),
    )
    assert len(spec_bf.entries) == 1
    assert spec_bf.entries[0].max_abs_output_drift > 0.0
    assert _raw_state_bytes(bf_layer) == bf_before

    def bad_fwd(m: nn.Module) -> torch.Tensor:
        raise RuntimeError("fwd boom")

    with pytest.raises(RuntimeError, match="fwd boom"):
        ulp_stability_spectrum(net, bad_fwd)
    assert _raw_state_bytes(net) == before


def test_ablation_strict_validation_errors() -> None:
    model = nn.Linear(2, 2, bias=False)
    x = torch.ones(1, 2)

    with pytest.raises(FeedbackError):
        locate_causal_regions("not_a_model", lambda m: 0.0)  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, "not_callable")  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, lambda m: 0.0, mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, lambda m: 0.0, budget=True)  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, lambda m: 0.0, budget=0)
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, lambda m: 0.0, seed=True)  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, lambda m: math.nan)
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, lambda m: math.inf)
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, lambda m: True)  # type: ignore[arg-type,return-value]
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, lambda m: 10**400)
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, lambda m: 0.0, params="weight")  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        locate_causal_regions(model, lambda m: 0.0, params=[])
    with pytest.raises(FeedbackError) as exc_nf:
        locate_causal_regions(model, lambda m: 0.0, params=["missing"])
    assert exc_nf.value.code == "fb.not_found"

    # Negative zero canonicalization
    rep_z = locate_causal_regions(model, lambda m: -0.0)
    assert math.copysign(1.0, rep_z.base_loss) == 1.0
    assert isinstance(rep_z.findings[0], RegionFinding)
    assert math.copysign(1.0, rep_z.findings[0].causal_delta) == 1.0

    # preview_edit validation
    with pytest.raises(FeedbackError):
        preview_edit(model, lambda m: 0.0, "missing", torch.zeros(2, 2))
    with pytest.raises(FeedbackError):
        preview_edit(model, lambda m: 0.0, "weight", torch.zeros(3, 3))
    with pytest.raises(FeedbackError):
        preview_edit(model, lambda m: 0.0, "weight", torch.full((2, 2), float("nan")))
    with pytest.raises(FeedbackError):
        preview_edit(model, lambda m: 0.0, "weight", torch.zeros(2, 2, dtype=torch.bool))

    # decompose_location_construction validation (no other matched-shape candidate)
    with pytest.raises(FeedbackError):
        decompose_location_construction(
            model,
            lambda m: float(m(x).sum().item()),
            chosen_param="weight",
            construction_delta=torch.ones(2, 2),
            candidate_params=["weight"],
        )

    # ulp_stability_spectrum validation
    with pytest.raises(FeedbackError):
        ulp_stability_spectrum(model, lambda m: m(x), n_probes=0)
    with pytest.raises(FeedbackError):
        ulp_stability_spectrum(model, lambda m: m(x), n_probes=True)  # type: ignore[arg-type]
    with pytest.raises(FeedbackError):
        ulp_stability_spectrum(model, lambda m: torch.tensor([float("nan"), 1.0]), n_probes=2)
    # 0-argument callable rejected with clear hint for Callable[[nn.Module], Any]
    with pytest.raises(FeedbackError) as exc_zero_arg:
        ulp_stability_spectrum(model, lambda: model(x))  # type: ignore[arg-type,misc]
    assert exc_zero_arg.value.code == "fb.invalid"
    assert exc_zero_arg.value.hint is not None
    assert "lambda m: m(x)" in exc_zero_arg.value.hint
    # 2-required-argument callable also rejected cleanly
    with pytest.raises(FeedbackError) as exc_two_arg:
        ulp_stability_spectrum(model, lambda m, inp: m(inp))  # type: ignore[arg-type,misc]
    assert exc_two_arg.value.code == "fb.invalid"


def test_fb_lazy_exports_and_off_posix_safety() -> None:
    """Verify PEP 562 lazy exports, __dir__ == list(__all__), zero eager submodule/store imports,
    and full off-POSIX safety when fcntl is unavailable."""
    code = """
import sys
sys.modules["fcntl"] = None

import arah.fb as fb

assert dir(fb) == list(fb.__all__), (dir(fb), fb.__all__)
for forbidden in ("arah.store", "arah.fb.ablation", "arah.fb.solvers", "arah.fb.epistasis"):
    assert forbidden not in sys.modules, f"eagerly imported {forbidden}"

try:
    _ = fb.definitely_not_an_export
except AttributeError:
    pass
else:
    raise AssertionError("expected AttributeError for unknown attr")

# Access every exported attribute lazily under fcntl=None
for name in fb.__all__:
    val = getattr(fb, name)
    assert val is not None

assert "arah.store" not in sys.modules, "arah.store must not be imported by arah.fb"
print("OK", len(fb.__all__))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "OK " in proc.stdout


def test_locate_causal_regions_float16_near_finfo_max() -> None:
    # HIGH #8: float16 weights at +-65504.0 must not crash with uncaught EvalError
    class _HalfMaxNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(
                torch.tensor([[65504.0, -65504.0], [65504.0, 65504.0]], dtype=torch.float16)
            )

        def forward(self) -> torch.Tensor:
            return (self.w.to(torch.float64) * 1e-4).sum()

    net = _HalfMaxNet()
    before = _raw_state_bytes(net)
    rep = locate_causal_regions(net, lambda m: m() ** 2, mode="zero", seed=0)
    assert len(rep.findings) == 1
    assert math.isfinite(rep.findings[0].causal_delta)
    assert math.isfinite(rep.findings[0].editability_delta)
    assert _raw_state_bytes(net) == before


def test_buffer_restoration_between_every_probe_on_stateful_models() -> None:
    # MEDIUM #9: Stateful buffer mutation (running_bias & BatchNorm train mode) must NOT
    # contaminate untouched parameters or zero-delta previews/decompositions.
    class _StatefulNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.active = nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
            self.untouched = nn.Parameter(torch.tensor([3.0, -1.0], dtype=torch.float32))
            self.bn = nn.BatchNorm1d(2)
            self.register_buffer("running_bias", torch.tensor([0.5, -0.5], dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.running_bias.add_(1.0)
            return self.bn(x * self.active) + self.running_bias

    net = _StatefulNet()
    net.train()
    before = _raw_state_bytes(net)
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [2.0, -1.0]], dtype=torch.float32)

    # 1. locate_causal_regions: untouched parameter must have exact 0.0 deltas
    loc_rep = locate_causal_regions(net, lambda m: (m(x) ** 2).mean(), mode="zero", seed=0)
    by_name = {f.param_name: f for f in loc_rep.findings}
    assert by_name["untouched"].causal_delta == 0.0
    assert by_name["untouched"].editability_delta == 0.0
    assert by_name["untouched"].max_output_drift_1ulp == 0.0
    assert _raw_state_bytes(net) == before

    # 2. preview_edit: zero delta must produce exact 0.0 gain and preservation_delta
    prev = preview_edit(
        net,
        lambda m: float(m(x).sum().item()),
        "active",
        torch.zeros_like(net.active),
        preserve_fn=lambda m: float((m(x) ** 2).mean().item()),
    )
    assert prev.predicted_gain == 0.0
    assert prev.preservation_delta == 0.0
    assert _raw_state_bytes(net) == before

    # 3. decompose_location_construction: zero delta yields exact 0.0 gains
    dec = decompose_location_construction(
        net,
        lambda m: float(m(x).sum().item()),
        chosen_param="active",
        construction_delta=torch.zeros_like(net.active),
        candidate_params=["active", "untouched"],
        seed=0,
        n_random_locations=1,
    )
    assert dec.gain_chosen_construction == 0.0
    assert dec.gain_random_location_construction == 0.0
    assert dec.gain_chosen_random_noise == 0.0
    assert _raw_state_bytes(net) == before

    # 4. ulp_stability_spectrum: untouched parameter must have exact 0.0 drift
    spec = ulp_stability_spectrum(net, lambda m: m(x), params=["untouched"], n_probes=4)
    assert spec.entries[0].max_abs_output_drift == 0.0
    assert spec.entries[0].prediction_flip_rate == 0.0
    assert _raw_state_bytes(net) == before


def test_tied_parameter_alias_resolution_and_reach_status() -> None:
    # MEDIUM #10: tied aliases resolve explicitly, check all aliases in reach_report,
    # and are excluded from random_locations in decompose_location_construction.
    class _TiedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float32))
            self.b = self.a  # tied alias
            self.c = nn.Parameter(torch.tensor([0.5, -0.5], dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x * self.b).sum() + 0.1 * (x * self.c).sum()

    net = _TiedNet()
    before = _raw_state_bytes(net)
    x = torch.tensor([2.0, 3.0], dtype=torch.float32)

    # trace_reach records canonical first name "a" as reached
    reach = trace_reach(net, lambda: net(x), max_ablations=10, deterministic=True)
    assert "a" in reach.reached

    # Explicit tied alias "b" resolves in locate_causal_regions & gets "reached" via alias "a"
    rep_alias = locate_causal_regions(
        net, lambda m: m(x) ** 2, params=["b"], reach_report=reach, mode="zero"
    )
    assert len(rep_alias.findings) == 1
    assert rep_alias.findings[0].param_name == "b"
    assert rep_alias.findings[0].reached_status == "reached"
    assert rep_alias.findings[0].causal_delta != 0.0
    assert _raw_state_bytes(net) == before

    # Default params=None deduplicates tied parameters by id(p)
    rep_all = locate_causal_regions(net, lambda m: m(x) ** 2, reach_report=reach, mode="zero")
    assert [f.param_name for f in rep_all.findings] == ["a", "c"]

    # preview_edit and ulp_stability_spectrum resolve explicit tied alias "b"
    prev = preview_edit(net, lambda m: float(m(x).item()), "b", torch.tensor([1.0, 0.0]))
    assert prev.predicted_gain == pytest.approx(2.0)
    spec = ulp_stability_spectrum(net, lambda m: m(x).unsqueeze(0), params=["b"], n_probes=2)
    assert spec.entries[0].param_name == "b"
    assert spec.entries[0].max_abs_output_drift > 0.0
    assert _raw_state_bytes(net) == before

    # decompose_location_construction excludes tied alias "b" when chosen_param="a"
    dec = decompose_location_construction(
        net,
        lambda m: float(m(x).item()),
        chosen_param="a",
        construction_delta=torch.tensor([1.0, 0.0]),
        candidate_params=["a", "b", "c"],
        n_random_locations=4,
    )
    assert dec.random_locations_tested == ("c",)
    assert _raw_state_bytes(net) == before

    # If only tied alias is passed as candidate alongside chosen_param, raise fb.invalid
    with pytest.raises(FeedbackError) as exc_tied:
        decompose_location_construction(
            net,
            lambda m: float(m(x).item()),
            chosen_param="a",
            construction_delta=torch.tensor([1.0, 0.0]),
            candidate_params=["a", "b"],
        )
    assert exc_tied.value.code == "fb.invalid"

    # Tied aliases among non-chosen candidate_params (b1.weight, b2.weight) are deduplicated
    # by id(p) preserving order so the same tensor is never evaluated twice as two random locations.
    class _TiedSiblingsNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(2, 2, bias=False)
            self.b1 = nn.Linear(2, 2, bias=False)
            self.b2 = nn.Linear(2, 2, bias=False)
            self.b2.weight = self.b1.weight  # tied sibling alias
            self.c = nn.Linear(2, 2, bias=False)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.a(inp) + self.b1(inp) + self.c(inp)

    sib_net = _TiedSiblingsNet()
    sib_before = _raw_state_bytes(sib_net)
    inp_2 = torch.tensor([[1.0, -0.5]], dtype=torch.float32)

    dec_sib1 = decompose_location_construction(
        sib_net,
        lambda m: float(m(inp_2).sum().item()),
        chosen_param="a.weight",
        construction_delta=torch.eye(2, dtype=torch.float32),
        candidate_params=["a.weight", "b1.weight", "b2.weight"],
        seed=0,
        n_random_locations=4,
    )
    assert dec_sib1.random_locations_tested == ("b1.weight",)
    assert len(dec_sib1.random_location_construction_scores) == 1
    assert _raw_state_bytes(sib_net) == sib_before

    dec_sib2 = decompose_location_construction(
        sib_net,
        lambda m: float(m(inp_2).sum().item()),
        chosen_param="a.weight",
        construction_delta=torch.eye(2, dtype=torch.float32),
        candidate_params=["a.weight", "b1.weight", "b2.weight", "c.weight"],
        seed=0,
        n_random_locations=4,
    )
    assert len(dec_sib2.random_locations_tested) == 2
    assert set(dec_sib2.random_locations_tested) == {"b1.weight", "c.weight"}
    assert "b2.weight" not in dec_sib2.random_locations_tested
    assert _raw_state_bytes(sib_net) == sib_before


def test_external_forward_meter_prespent_budget_accounting() -> None:
    # MEDIUM #11: meter with count == 3 and limit == 5 allows at most 2 additional evaluations
    model = _MultiBlockNet(n_blocks=4)
    before = _raw_state_bytes(model)
    x = torch.ones(2, 4, dtype=torch.float32)

    with with_budget(model, forward=5) as meter:
        for _ in range(3):
            _ = model(x)
        assert meter.count == 3

        calls = 0

        def direct_weight_loss(m: nn.Module) -> float:
            nonlocal calls
            calls += 1
            return float(sum(p.sum().item() for p in m.parameters()))

        rep = locate_causal_regions(model, direct_weight_loss, budget=meter, mode="zero")
        assert calls <= 2
        assert rep.forward_passes_used <= 2
        assert len(rep.skipped_budget) >= 3
    assert _raw_state_bytes(model) == before

    # Already exhausted meter raises fb.budget before baseline
    with with_budget(model, forward=2) as meter2:
        _ = model(x)
        _ = model(x)
        assert meter2.count == 2
        with pytest.raises(FeedbackError) as exc_b:
            locate_causal_regions(model, lambda m: 0.0, budget=meter2)
        assert exc_b.value.code == "fb.budget"


def test_empty_tensors_overflow_guards_and_mean_downscaling() -> None:
    # MEDIUM #12: empty tensors, finiteness/overflow guards, and mode="mean" downscaling
    class _EmptyParamNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.empty_p = nn.Parameter(torch.empty((0,), dtype=torch.float32))
            self.other_p = nn.Parameter(torch.empty((0,), dtype=torch.float32))

    empty_net = _EmptyParamNet()
    with pytest.raises(FeedbackError) as exc_e1:
        preview_edit(empty_net, lambda m: 0.0, "empty_p", torch.empty((0,), dtype=torch.float32))
    assert exc_e1.value.code == "fb.invalid"
    with pytest.raises(FeedbackError) as exc_e2:
        decompose_location_construction(
            empty_net,
            lambda m: 0.0,
            chosen_param="empty_p",
            construction_delta=torch.empty((0,), dtype=torch.float32),
            candidate_params=["empty_p", "other_p"],
        )
    assert exc_e2.value.code == "fb.invalid"

    # decompose_location_construction: non-finite chosen_tensor & selected_locs + post-add overflow
    class _PairHalfNet(nn.Module):
        def __init__(self, v0: float, v1: float) -> None:
            super().__init__()
            self.p0 = nn.Parameter(torch.full((2,), v0, dtype=torch.float16))
            self.p1 = nn.Parameter(torch.full((2,), v1, dtype=torch.float16))

    nan_chosen = _PairHalfNet(float("nan"), 1.0)
    with pytest.raises(FeedbackError) as exc_nc:
        decompose_location_construction(
            nan_chosen,
            lambda m: 0.0,
            chosen_param="p0",
            construction_delta=torch.ones(2, dtype=torch.float16),
            candidate_params=["p0", "p1"],
        )
    assert exc_nc.value.code == "fb.nonfinite"

    nan_sibling = _PairHalfNet(1.0, float("nan"))
    with pytest.raises(FeedbackError) as exc_ns:
        decompose_location_construction(
            nan_sibling,
            lambda m: 0.0,
            chosen_param="p0",
            construction_delta=torch.ones(2, dtype=torch.float16),
            candidate_params=["p0", "p1"],
        )
    assert exc_ns.value.code == "fb.nonfinite"

    ovf_net = _PairHalfNet(65000.0, 1.0)
    ovf_before = _raw_state_bytes(ovf_net)
    with pytest.raises(FeedbackError) as exc_ovf_add:
        decompose_location_construction(
            ovf_net,
            lambda m: 0.0,
            chosen_param="p0",
            construction_delta=torch.full((2,), 2000.0, dtype=torch.float16),
            candidate_params=["p0", "p1"],
        )
    assert exc_ovf_add.value.code == "fb.overflow"
    assert _raw_state_bytes(ovf_net) == ovf_before

    # Overflowing diffs/ratios in locate_causal_regions, preview_edit, and ulp_stability_spectrum
    simple = nn.Linear(2, 2, bias=False).to(torch.float64)
    with torch.no_grad():
        simple.weight.fill_(1.0)
    simple_before = _raw_state_bytes(simple)

    with pytest.raises(FeedbackError) as exc_loc_ovf:
        locate_causal_regions(
            simple,
            lambda m: -1e308 if float(m.weight[0, 0].item()) == 1.0 else 1e308,
            mode="zero",
        )
    assert exc_loc_ovf.value.code == "fb.overflow"
    assert _raw_state_bytes(simple) == simple_before

    with pytest.raises(FeedbackError) as exc_prev_ovf:
        preview_edit(
            simple,
            lambda m: -1e308 if float(m.weight[0, 0].item()) == 1.0 else 1e308,
            "weight",
            torch.ones(2, 2, dtype=torch.float64),
        )
    assert exc_prev_ovf.value.code == "fb.overflow"
    assert _raw_state_bytes(simple) == simple_before

    # ulp_stability_spectrum amplification_factor overflow (rel_drift=1e300 / eps_f64 -> inf)
    with pytest.raises(FeedbackError) as exc_ulp_ovf:
        ulp_stability_spectrum(
            simple,
            lambda m: (
                torch.tensor([1.0, 0.0], dtype=torch.float64)
                if float(m.weight[0, 0].item()) == 1.0
                else torch.tensor([1e300, 0.0], dtype=torch.float64)
            ),
            n_probes=2,
        )
    assert exc_ulp_ovf.value.code == "fb.overflow"
    assert _raw_state_bytes(simple) == simple_before

    # mode="mean" on float64 parameter at 1e308 downscales without overflowing to inf
    class _MaxF64Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.full((4,), 1e308, dtype=torch.float64))

    max_f64 = _MaxF64Net()
    max_before = _raw_state_bytes(max_f64)
    rep_mean = locate_causal_regions(
        max_f64,
        lambda m: float((m.w / 1e308).mean().item()),
        mode="mean",
        seed=0,
    )
    assert rep_mean.findings[0].causal_delta == pytest.approx(0.0, abs=1e-12)
    assert _raw_state_bytes(max_f64) == max_before
    assert json.dumps(rep_mean.to_json(), allow_nan=False)

    # L4: keyword-only callable error wording does not falsely claim "0-argument"
    with pytest.raises(FeedbackError) as exc_kwonly:
        ulp_stability_spectrum(simple, lambda *, model: model(torch.ones(1, 2)))
    assert exc_kwonly.value.code == "fb.invalid"
    assert "0-argument" not in str(exc_kwonly.value)
    assert "no positional parameters" in str(exc_kwonly.value)

    # L5: strict allow_nan=False JSON serialization on ULP spectrum and edit preview
    ulp_rep = ulp_stability_spectrum(
        simple, lambda m: m(torch.tensor([[1.0, 2.0]], dtype=torch.float64)), n_probes=2
    )
    assert json.dumps(ulp_rep.to_json(), allow_nan=False)
    prev_rep = preview_edit(
        simple,
        lambda m: float(m(torch.tensor([[1.0, 2.0]], dtype=torch.float64)).sum().item()),
        "weight",
        torch.full((2, 2), 0.1, dtype=torch.float64),
    )
    assert json.dumps(prev_rep.to_json(), allow_nan=False)
