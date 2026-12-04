"""Tests for arah.src_comp.circuits (SE(3), POCS, Fourier mod-add, neural & general decompiler)."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest
import torch
from torch import nn

from arah.errors import SourceError
from arah.eval.contracts import EvidenceKind, FiniteDomain
from arah.recipe.recipe import Recipe
from arah.src_comp.circuits import (
    FiniteStateTransitionCircuit,
    FourierModAddCircuit,
    LinearThresholdCircuit,
    POCSConvergenceReport,
    POCSProjectionLayer,
    SE3FrameCircuit,
    decompile_mod_add_circuit,
    decompile_to_symbolic_ir,
    pocs_convergence_certificate,
    recompile_portable,
    verify_se3_equivariance,
)

# --------------------------------------------------------------------------- SE3FrameCircuit


def test_se3_frame_circuit_zero_params_and_exact_so3() -> None:
    circuit = SE3FrameCircuit()
    assert sum(p.numel() for p in circuit.parameters()) == 0

    p0 = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    p1 = torch.tensor([2.5, -1.0, 1.2], dtype=torch.float64)
    p2 = torch.tensor([0.2, 1.3, -0.7], dtype=torch.float64)

    r_mat, origin = circuit.build_frame(p0, p1, p2)
    assert r_mat.shape == (3, 3)
    assert torch.allclose(origin, p0)
    assert torch.allclose(r_mat.T @ r_mat, torch.eye(3, dtype=torch.float64), atol=1e-12)
    assert math.isclose(float(torch.linalg.det(r_mat).item()), 1.0, abs_tol=1e-12)

    pts = torch.tensor(
        [[1.0, -2.0, 0.5], [3.0, 0.0, -1.0], [-4.0, 2.0, 5.0], [0.1, 0.2, 0.3]],
        dtype=torch.float64,
    )
    local = circuit.to_local(pts, p0, p1, p2)
    reconstructed = circuit.to_world(local, p0, p1, p2)
    assert torch.allclose(reconstructed, pts, atol=1e-12)

    # Single-point (..., 3) transform round-trip
    single = torch.tensor([3.5, -0.5, 2.2], dtype=torch.float64)
    assert torch.allclose(
        circuit.to_world(circuit.to_local(single, p0, p1, p2), p0, p1, p2),
        single,
        atol=1e-12,
    )


def test_se3_frame_circuit_equivariance_with_local_offset_and_batch() -> None:
    circuit = SE3FrameCircuit()
    offset = torch.tensor([0.25, -0.5, 1.0], dtype=torch.float64)

    def _shifted(x: torch.Tensor) -> torch.Tensor:
        return circuit.forward(x, local_offset=offset)

    gen = torch.Generator().manual_seed(42)
    probes = [
        torch.randn((2, 6, 3), generator=gen, dtype=torch.float64) + torch.arange(6).unsqueeze(-1)
        for _ in range(3)
    ]

    report = verify_se3_equivariance(circuit, probes, seed=7, n_transforms=5)
    assert report.passed is True
    assert report.max_abs_err < 1e-11
    assert report.max_orthogonality_err < 1e-12
    assert report.max_det_err < 1e-12
    assert json.dumps(report.to_json(), allow_nan=False)

    report_shifted = verify_se3_equivariance(_shifted, probes, seed=11, n_transforms=5)
    assert report_shifted.passed is True
    assert report_shifted.max_abs_err < 1e-11

    # Non-equivariant model must fail verify_se3_equivariance
    def _broken(x: torch.Tensor) -> torch.Tensor:
        return x + torch.tensor([1.0, 0.0, 0.0], dtype=x.dtype)

    bad_report = verify_se3_equivariance(_broken, probes, seed=3, n_transforms=3)
    assert bad_report.passed is False


def test_se3_frame_circuit_rejects_degenerate_and_invalid_inputs() -> None:
    circuit = SE3FrameCircuit()
    p0 = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    p1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    p2_collinear = torch.tensor([3.0, 0.0, 0.0], dtype=torch.float64)

    with pytest.raises(SourceError) as exc_info:
        circuit.build_frame(p0, p1, p2_collinear)
    assert exc_info.value.code == "src.degenerate_frame"

    with pytest.raises(SourceError) as exc_info:
        circuit.build_frame(p0, p0, p1)
    assert exc_info.value.code == "src.degenerate_frame"

    with pytest.raises(SourceError):
        SE3FrameCircuit(eps=True)

    with pytest.raises(SourceError):
        SE3FrameCircuit(eps=float("nan"))

    with pytest.raises(SourceError):
        circuit.build_frame(
            torch.tensor([float("nan"), 0.0, 0.0], dtype=torch.float64),
            p1,
            torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),
        )


# --------------------------------------------------------------------------- POCSProjectionLayer


def test_pocs_projection_layer_exact_links_clearance_and_se3_equivariance() -> None:
    constraints = [(0, 1, 1.5), (1, 2, 1.5), (2, 3, 1.5)]
    layer = POCSProjectionLayer(
        constraints,
        min_clearance=1.2,
        n_iters=25,
        inner_rigid_iters=10,
        max_clearance_step=0.3,
    )
    assert sum(p.numel() for p in layer.parameters()) == 0

    # Folded chain where points 0 and 3 are dangerously close (0.3 < 1.2) and links are stretched
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.9, 0.2, 0.0],
            [1.6, 1.1, 0.1],
            [0.2, 0.2, 0.05],
        ],
        dtype=torch.float64,
    )
    before = layer.constraint_violations(coords)
    assert before["max_distance_err"] > 0.3
    assert before["max_clearance_violation"] > 0.5

    projected = layer(coords)
    after = layer.constraint_violations(projected)
    # Soft clearance pushes must NEVER corrupt exact rigid link lengths on the final step
    assert after["max_distance_err"] < 1e-6
    assert after["max_clearance_violation"] < 1e-3

    # Exact SE(3) equivariance of the POCS solver
    report = verify_se3_equivariance(layer, [coords, coords + 0.1], seed=19, n_transforms=4)
    assert report.passed is True
    assert report.max_abs_err < 1e-10


def test_pocs_projection_layer_validation() -> None:
    with pytest.raises(SourceError):
        POCSProjectionLayer()
    with pytest.raises(SourceError):
        POCSProjectionLayer([(0, 1, -1.0)])
    with pytest.raises(SourceError):
        POCSProjectionLayer([(0, 1, 0.0)])
    with pytest.raises(SourceError):
        POCSProjectionLayer([(0, 0, 1.0)])
    with pytest.raises(SourceError):
        POCSProjectionLayer([(0, 1, 1.0), (1, 0, 2.0)])
    with pytest.raises(SourceError):
        POCSProjectionLayer([(0, 1, 1.0)], min_clearance=0.0)
    with pytest.raises(SourceError):
        POCSProjectionLayer([(0, 1, 1.0)], min_clearance=-0.5)
    with pytest.raises(SourceError):
        POCSProjectionLayer([(0, 1, 1.0)], n_iters=True)

    layer = POCSProjectionLayer([(0, 1, 1.0)], min_clearance=0.5)
    coincident = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    with pytest.raises(SourceError) as exc_info:
        layer(coincident)
    assert exc_info.value.code == "src.degenerate_coords"


# --------------------------------------------------------------------------- FourierModAddCircuit


@pytest.mark.parametrize("p", [5, 7, 10, 13])
def test_fourier_mod_add_circuit_exhaustive_exactness_and_recipe(p: int) -> None:
    circuit = FourierModAddCircuit(p)
    verdict = circuit.verify_exhaustive()
    assert verdict.passed is True
    assert verdict.evidence_kind is EvidenceKind.exhaustive
    assert verdict.n_checked == p * p
    assert verdict.max_abs_err == 0.0

    # Two-argument call matches single-argument call
    a = torch.tensor([0, 1, p - 1], dtype=torch.int64)
    b = torch.tensor([1, p - 1, p - 1], dtype=torch.int64)
    ab = torch.stack((a, b), dim=-1)
    assert torch.equal(circuit.predict(a, b), circuit.predict(ab))
    assert torch.equal(circuit.predict(a, b), (a + b) % p)

    # Recipe spec is genuine rebuildable arah.recipe JSON with exact sign alignment
    spec = circuit.to_recipe_spec()
    real_rec = Recipe.from_json(spec["recipes"]["dft_real"])
    imag_rec = Recipe.from_json(spec["recipes"]["dft_imag"])
    real_mat = real_rec.materialize()
    imag_mat = imag_rec.materialize()
    assert tuple(real_mat.shape) == (p, p)
    assert tuple(imag_mat.shape) == (p, p)
    cols = list(circuit.active_freqs)
    assert torch.equal(real_mat[:, cols], circuit.cos_table)
    assert torch.equal(imag_mat[:, cols], circuit.sin_table)


def test_decompile_mod_add_circuit_clean_noisy_and_corrupted() -> None:
    p = 11
    rng = np.random.default_rng(123)
    # Build a synthetic "grokked" noisy logit table using sparse frequencies {2, 5}
    a_idx = np.arange(p)[:, None, None]
    b_idx = np.arange(p)[None, :, None]
    c_idx = np.arange(p)[None, None, :]
    clean_logits = 2.5 * np.cos(2.0 * np.pi * 2 * (a_idx + b_idx - c_idx) / p) + 1.8 * np.cos(
        2.0 * np.pi * 5 * (a_idx + b_idx - c_idx) / p
    )
    noisy_logits = clean_logits + rng.normal(0.0, 0.05, size=clean_logits.shape)

    res = decompile_mod_add_circuit(noisy_logits, p, energy_threshold=0.95)
    assert res.round_trip_exact is True
    assert res.exhaustive_accuracy == 1.0
    assert res.evidence_kind == "exhaustive"
    assert res.verdict.evidence_kind is EvidenceKind.exhaustive
    assert set(res.active_freqs).issubset({2, 5})
    assert res.spectral_energy_ratio >= 0.95
    assert json.dumps(res.to_json(), allow_nan=False)

    # Corrupted donor (wrong predictions) must NOT falsely claim exhaustive round-trip exactness
    corrupted = noisy_logits.copy()
    corrupted[0, 0, :] = -10.0
    corrupted[0, 0, 3] = 50.0  # wrong class (0 + 0 != 3)
    bad_res = decompile_mod_add_circuit(corrupted, p, energy_threshold=0.95)
    assert bad_res.round_trip_exact is False
    assert bad_res.exhaustive_accuracy < 1.0
    assert bad_res.evidence_kind == "sampled"


# ------------------------------------------------------------------ General Inverse Compiler


def test_general_inverse_compiler_mod_add_both_targets() -> None:
    p = 13
    donor = FourierModAddCircuit(p, active_freqs=[1, 4])
    ir = decompile_to_symbolic_ir(donor, "mod_add_fourier", modulus_p=p)
    assert ir.kind == "mod_add_fourier"
    assert ir.compact is True
    assert ir.program_description_bits < ir.table_bits
    assert ir.compression_ratio > 5.0
    assert json.dumps(ir.to_json(), allow_nan=False)

    py_res = recompile_portable(ir, target="python")
    assert py_res.exact_on_domain is True
    assert py_res.compact is True
    assert py_res.evidence_kind == "exhaustive"
    assert py_res.recipe_spec is None
    assert py_res.callable_program(7, 9) == (7 + 9) % p

    th_res = recompile_portable(ir, target="torch_exact_recipe")
    assert th_res.exact_on_domain is True
    assert th_res.evidence_kind == "exhaustive"
    assert isinstance(th_res.callable_program, FourierModAddCircuit)
    assert th_res.recipe_spec is not None
    assert Recipe.from_json(th_res.recipe_spec["recipes"]["dft_real"]).materialize().shape == (p, p)


def test_general_inverse_compiler_linear_threshold_both_targets() -> None:
    # Donor neural network implementing 1[2*x0 - 3*x1 + 1 >= 0]
    def _donor(x: torch.Tensor) -> torch.Tensor:
        score = 2.0 * x[0] - 3.0 * x[1] + 1.0
        return (score >= 0.0).to(torch.int64)

    rng = np.random.default_rng(7)
    pts = rng.uniform(-3.0, 3.0, size=(120, 2))
    # Keep clear of the exact boundary for unambiguous labeling
    margin = np.abs(2.0 * pts[:, 0] - 3.0 * pts[:, 1] + 1.0)
    pts = pts[margin > 0.15]
    domain_in = [torch.tensor(row, dtype=torch.float64) for row in pts[:80]]
    held_out = [torch.tensor(row, dtype=torch.float64) for row in pts[80:]]

    ir = decompile_to_symbolic_ir(_donor, "linear_threshold", domain_in)
    assert ir.kind == "linear_threshold"
    assert ir.compact is True
    assert ir.program_description_bits < ir.table_bits

    py_res = recompile_portable(
        ir,
        target="python",
        verify_inputs=domain_in,
        reference_fn=_donor,
        held_out_inputs=held_out,
        held_out_reference_fn=_donor,
    )
    assert py_res.exact_on_domain is True
    assert py_res.held_out_accuracy >= 0.95
    assert py_res.compact is True

    th_res = recompile_portable(
        ir,
        target="torch_exact_recipe",
        verify_inputs=domain_in,
        reference_fn=_donor,
        held_out_inputs=held_out,
    )
    assert th_res.exact_on_domain is True
    assert isinstance(th_res.callable_program, LinearThresholdCircuit)
    assert th_res.recipe_spec is not None
    w_rec = Recipe.from_json(th_res.recipe_spec["recipes"]["weight"])
    assert tuple(w_rec.materialize().shape) == (2,)


def test_general_inverse_compiler_finite_state_length_generalization() -> None:
    # Mod-3 sum-of-symbols automaton over alphabet {0, 1, 2}
    def _mod3_donor(seq: torch.Tensor) -> torch.Tensor:
        return torch.tensor(int(seq.sum().item()) % 3, dtype=torch.int64)

    # Domain: short sequences of length 0..3 (40 sequences)
    domain_seqs: list[tuple[int, ...]] = [()]
    for length in (1, 2, 3):
        cur: list[tuple[int, ...]] = [()]
        for _ in range(length):
            cur = [(*prefix, sym) for prefix in cur for sym in (0, 1, 2)]
        domain_seqs.extend(cur)

    ir = decompile_to_symbolic_ir(_mod3_donor, "finite_state_transition", domain_seqs, n_symbols=3)
    assert ir.kind == "finite_state_transition"
    assert ir.params["n_states"] == 3
    assert ir.compact is True
    assert ir.program_description_bits < ir.table_bits

    # Held-out length generalization on much longer sequences (length 12..18)!
    rng = np.random.default_rng(99)
    long_seqs = [
        torch.tensor(rng.integers(0, 3, size=length).tolist(), dtype=torch.int64)
        for length in range(12, 20)
    ]
    dom_tensors = [torch.tensor(s, dtype=torch.int64) for s in domain_seqs]
    dom_desc = FiniteDomain(
        name="mod3_len_le_3",
        size=len(dom_tensors),
        domain_digest=FiniteDomain.digest_of(dom_tensors),
    )

    py_res = recompile_portable(
        ir,
        target="python",
        verify_inputs=dom_tensors,
        reference_fn=_mod3_donor,
        held_out_inputs=long_seqs,
        held_out_reference_fn=_mod3_donor,
        exact_domain=dom_desc,
    )
    assert py_res.exact_on_domain is True
    assert py_res.held_out_accuracy == 1.0
    assert py_res.evidence_kind == "exhaustive"

    th_res = recompile_portable(
        ir,
        target="torch_exact_recipe",
        verify_inputs=dom_tensors,
        reference_fn=_mod3_donor,
        held_out_inputs=long_seqs,
        exact_domain=dom_desc,
    )
    assert th_res.exact_on_domain is True
    assert th_res.held_out_accuracy == 1.0
    assert isinstance(th_res.callable_program, FiniteStateTransitionCircuit)
    assert th_res.recipe_spec is not None
    t_rec = Recipe.from_json(th_res.recipe_spec["recipes"]["transition_table"])
    assert tuple(t_rec.materialize().shape) == (3, 3)


def test_circuits_strict_input_validation() -> None:
    with pytest.raises(SourceError):
        FourierModAddCircuit(1)
    with pytest.raises(SourceError):
        FourierModAddCircuit(True)
    with pytest.raises(SourceError):
        decompile_mod_add_circuit(np.zeros((5, 5, 5)), 5, energy_threshold=0.0)
    with pytest.raises(SourceError):
        decompile_to_symbolic_ir(lambda x: x, "unknown_kind", [1])  # type: ignore[arg-type]
    with pytest.raises(SourceError):
        decompile_to_symbolic_ir(lambda x: x, "mod_add_fourier")
    ir = decompile_to_symbolic_ir(FourierModAddCircuit(5), "mod_add_fourier", modulus_p=5)
    with pytest.raises(SourceError):
        recompile_portable(ir, target="wasm")  # type: ignore[arg-type]

    # Lone surrogate rejection in SymbolicProgramIR
    from arah.src_comp.circuits import SymbolicProgramIR

    with pytest.raises(SourceError):
        SymbolicProgramIR(
            kind="mod_add_fourier",
            params={"modulus_p": 5},
            expression="bad\ud800expr",
            input_domain_size=25,
            program_description_bits=10,
            table_bits=75,
            compression_ratio=7.5,
            ir_digest="a" * 64,
        )

    # Zero-param nn.Module sanity check
    mod = nn.Identity()
    assert sum(p.numel() for p in mod.parameters()) == 0


def test_se3_frame_circuit_scale_invariance_and_relative_collinearity() -> None:
    circuit = SE3FrameCircuit()

    # 1. Extreme large float64 scale (1e200): must NOT overflow norm
    p0 = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    p1 = torch.tensor([1e200, 0.0, 0.0], dtype=torch.float64)
    p2 = torch.tensor([0.0, 1e200, 0.0], dtype=torch.float64)
    r_big, _ = circuit.build_frame(p0, p1, p2)
    assert bool(torch.isfinite(r_big).all().item())
    assert torch.allclose(r_big, torch.eye(3, dtype=torch.float64), atol=1e-12)

    # 2. Extreme small float64 scale (1e-200): must NOT underflow to zero
    p1_tiny = torch.tensor([1e-200, 0.0, 0.0], dtype=torch.float64)
    p2_tiny = torch.tensor([0.0, 1e-200, 0.0], dtype=torch.float64)
    r_tiny, _ = circuit.build_frame(p0, p1_tiny, p2_tiny)
    assert bool(torch.isfinite(r_tiny).all().item())
    assert torch.allclose(r_tiny, torch.eye(3, dtype=torch.float64), atol=1e-12)

    # 3. Float32 large scale (1e20): 1e20^2 overflows fp32 without max-abs scaling
    circuit_f32 = SE3FrameCircuit(dtype=torch.float32)
    r_f32, _ = circuit_f32.build_frame(
        torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
        torch.tensor([1e20, 0.0, 0.0], dtype=torch.float32),
        torch.tensor([0.0, 1e20, 0.0], dtype=torch.float32),
    )
    assert bool(torch.isfinite(r_f32).all().item())
    assert torch.allclose(r_f32, torch.eye(3, dtype=torch.float32), atol=1e-6)

    # 4. Difference overflow ([-1e308, 1e308]) raises src.nonfinite
    with pytest.raises(SourceError) as exc_ovf:
        circuit.build_frame(
            torch.tensor([-1e308, 0.0, 0.0], dtype=torch.float64),
            torch.tensor([1e308, 0.0, 0.0], dtype=torch.float64),
            torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),
        )
    assert exc_ovf.value.code == "src.nonfinite"

    # 5. Large-scale collinear anchors (1e8) must be rejected via relative collinearity
    with pytest.raises(SourceError) as exc_col:
        circuit.build_frame(
            torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64),
            torch.tensor([1e8, 2e8, 3e8], dtype=torch.float64),
            torch.tensor([2e8, 4e8, 6e8], dtype=torch.float64),
        )
    assert exc_col.value.code == "src.degenerate_frame"


def test_pocs_projection_layer_overflow_and_underflow_safety() -> None:
    # 1. Large coordinates (1e200) must not produce NaN/Inf in clearance repulsion
    layer_clr = POCSProjectionLayer(min_clearance=1.0, n_iters=2)
    coords_big = torch.tensor([[0.0, 0.0, 0.0], [1e200, 1e200, 1e200]], dtype=torch.float64)
    out_big = layer_clr(coords_big)
    assert bool(torch.isfinite(out_big).all().item())

    # 2. Tiny coordinates (1e-200) with small eps must not underflow norm to zero
    layer_tiny = POCSProjectionLayer([(0, 1, 1e-199)], n_iters=1, inner_rigid_iters=2, eps=1e-250)
    coords_tiny = torch.tensor([[0.0, 0.0, 0.0], [1e-200, 0.0, 0.0]], dtype=torch.float64)
    out_tiny = layer_tiny(coords_tiny)
    assert bool(torch.isfinite(out_tiny).all().item())

    # 3. Overflowing coordinate differences ([-1e308, 1e308]) raise src.nonfinite
    layer_dist = POCSProjectionLayer([(0, 1, 1.0)], n_iters=1)
    with pytest.raises(SourceError) as exc1:
        layer_dist(torch.tensor([[-1e308, 0.0, 0.0], [1e308, 0.0, 0.0]], dtype=torch.float64))
    assert exc1.value.code == "src.nonfinite"

    # 4. Overflowing Euclidean norm (1.5e308 * sqrt(3) > DBL_MAX) raises src.nonfinite
    with pytest.raises(SourceError) as exc2:
        layer_clr(torch.tensor([[0.0, 0.0, 0.0], [1.5e308, 1.5e308, 1.5e308]], dtype=torch.float64))
    assert exc2.value.code == "src.nonfinite"


def test_inverse_compiler_honest_exactness_for_zero_donor_and_xor() -> None:
    # 1. All-zero logit table is NOT modular addition: must NEVER claim exhaustive exactness
    ir_zero = decompile_to_symbolic_ir(np.zeros((7, 7, 7)), "mod_add_fourier", modulus_p=7)
    assert ir_zero.round_trip_exact is False
    for target in ("python", "torch_exact_recipe"):
        res = recompile_portable(ir_zero, target=target)
        assert res.exact_on_domain is False
        assert res.held_out_accuracy == 0.0
        assert res.evidence_kind == "sampled"

    # 2. Non-separable XOR donor for linear_threshold: must NEVER claim exact_on_domain=True
    xor_inputs = [
        torch.tensor([0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 1.0], dtype=torch.float64),
        torch.tensor([1.0, 0.0], dtype=torch.float64),
        torch.tensor([1.0, 1.0], dtype=torch.float64),
    ]

    def _xor_donor(x: torch.Tensor) -> torch.Tensor:
        return torch.tensor(int((x[0].item() > 0.5) != (x[1].item() > 0.5)), dtype=torch.int64)

    ir_xor = decompile_to_symbolic_ir(_xor_donor, "linear_threshold", xor_inputs)
    assert ir_xor.round_trip_exact is False
    res_no_ver = recompile_portable(ir_xor, target="python")
    assert res_no_ver.exact_on_domain is False
    assert res_no_ver.held_out_accuracy == 0.0
    assert res_no_ver.evidence_kind == "sampled"

    xor_dom = FiniteDomain(
        name="xor_2d",
        size=len(xor_inputs),
        domain_digest=FiniteDomain.digest_of(xor_inputs),
    )
    res_ver = recompile_portable(
        ir_xor,
        target="python",
        verify_inputs=xor_inputs,
        reference_fn=_xor_donor,
        exact_domain=xor_dom,
    )
    assert res_ver.exact_on_domain is False
    assert res_ver.evidence_kind == "sampled"


def test_linear_threshold_sigmoid_classifier_and_nan_rejection() -> None:
    # Sigmoid classifier: torch.sigmoid(2*x - 2) >= 0.5 iff x >= 1
    def _sig_donor(x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(2.0 * x[0] - 2.0)

    train_in = [
        torch.tensor([float(v)], dtype=torch.float64)
        for v in np.linspace(-3.0, 5.0, 41)
        if abs(v - 1.0) > 0.05
    ]
    held_in = [torch.tensor([v], dtype=torch.float64) for v in (-2.5, 0.0, 0.5, 1.5, 3.0)]

    ir = decompile_to_symbolic_ir(_sig_donor, "linear_threshold", train_in)
    assert ir.round_trip_exact is True
    res = recompile_portable(
        ir,
        target="python",
        verify_inputs=train_in,
        reference_fn=_sig_donor,
        held_out_inputs=held_in,
        held_out_reference_fn=_sig_donor,
    )
    assert res.exact_on_domain is True
    assert res.held_out_accuracy == 1.0
    assert res.callable_program([0.0]) == 0
    assert res.callable_program([2.0]) == 1

    # NaN / Inf tensor outputs (both 1-element and 2-element logits) must raise src.nonfinite
    probe = [torch.tensor([1.0], dtype=torch.float64)]
    for bad_donor in (
        lambda _x: torch.tensor(float("nan"), dtype=torch.float64),
        lambda _x: torch.tensor(float("inf"), dtype=torch.float64),
        lambda _x: torch.tensor([float("nan"), 1.0], dtype=torch.float64),
        lambda _x: torch.tensor([0.0, float("-inf")], dtype=torch.float64),
    ):
        with pytest.raises(SourceError) as exc_info:
            decompile_to_symbolic_ir(bad_donor, "linear_threshold", probe)
        assert exc_info.value.code == "src.nonfinite"


def test_symbolic_program_ir_strict_params_schema_validation() -> None:
    from collections.abc import Mapping

    from arah.src_comp.circuits import SymbolicProgramIR

    def _make_ir(
        kind: str, params: Mapping[str, object], round_trip_exact: bool = True
    ) -> SymbolicProgramIR:
        return SymbolicProgramIR(
            kind=kind,  # type: ignore[arg-type]
            params=params,
            expression="expr",
            input_domain_size=10,
            program_description_bits=8,
            table_bits=20,
            compression_ratio=2.5,
            ir_digest="a" * 64,
            round_trip_exact=round_trip_exact,
        )

    # Missing modulus_p / active_freqs, negative modulus_p
    for bad_params in (
        {},
        {"modulus_p": 5},
        {"modulus_p": -5, "active_freqs": [1]},
        {"modulus_p": 5, "active_freqs": [99]},
    ):
        with pytest.raises(SourceError) as exc:
            _make_ir("mod_add_fourier", bad_params)
        assert exc.value.code == "src.invalid"

    # Linear threshold NaN weights/bias, mismatched in_features
    for bad_lt in (
        {"weights": [float("nan")], "bias": 0.0, "in_features": 1},
        {"weights": [1.0], "bias": float("nan"), "in_features": 1},
        {"weights": [1.0, 2.0], "bias": 0.0, "in_features": 1},
        {"weights": [], "bias": 0.0, "in_features": 0},
    ):
        with pytest.raises(SourceError) as exc:
            _make_ir("linear_threshold", bad_lt)
        assert exc.value.code == "src.invalid"

    # Finite state transition out-of-range targets [[99]]
    for bad_fsm in (
        {
            "transitions": [[99]],
            "state_outputs": [0],
            "initial_state": 0,
            "n_states": 1,
            "n_symbols": 1,
        },
        {
            "transitions": [[0]],
            "state_outputs": [-1],
            "initial_state": 0,
            "n_states": 1,
            "n_symbols": 1,
        },
        {
            "transitions": [[0]],
            "state_outputs": [0],
            "initial_state": 5,
            "n_states": 1,
            "n_symbols": 1,
        },
    ):
        with pytest.raises(SourceError) as exc:
            _make_ir("finite_state_transition", bad_fsm)
        assert exc.value.code == "src.invalid"

    # Linear threshold rejects non-finite optional threshold param
    with pytest.raises(SourceError) as exc_th:
        _make_ir(
            "linear_threshold",
            {"weights": [1.0], "bias": 0.0, "in_features": 1, "threshold": float("nan")},
        )
    assert exc_th.value.code == "src.invalid"


def test_linear_threshold_signed_logit_and_custom_threshold_round_trip() -> None:
    from arah.src_comp import circuits as circuits_mod
    from arah.src_comp.circuits import SymbolicProgramIR

    assert not hasattr(circuits_mod, "_eval_binary_label")

    # 1. Signed-logit donor 2*x - 1 with points producing outputs strictly in (0, 0.5)
    def _signed_logit_donor(x: torch.Tensor) -> torch.Tensor:
        return 2.0 * x[0] - 1.0

    # x=0.6 -> 0.2 in (0, 0.5), x=0.7 -> 0.4 in (0, 0.5), plus negative & >1 values
    train_xs = [
        -2.0,
        -1.0,
        -0.2,
        0.2,
        0.35,
        0.4,
        0.6,
        0.65,
        0.7,
        0.8,
        1.2,
        2.0,
        3.0,
    ]
    train_in = [torch.tensor([v], dtype=torch.float64) for v in train_xs]
    # Held-out points specifically test the (0, 0.5) signed-logit zone (0.55 -> 0.1, 0.7 -> 0.4)
    held_in = [torch.tensor([v], dtype=torch.float64) for v in (-1.5, 0.3, 0.55, 0.62, 0.7, 1.8)]

    ir = decompile_to_symbolic_ir(_signed_logit_donor, "linear_threshold", train_in)
    assert ir.round_trip_exact is True
    assert ir.params["threshold"] == 0.0

    for target in ("python", "torch_exact_recipe"):
        res = recompile_portable(
            ir,
            target=target,
            verify_inputs=train_in,
            reference_fn=_signed_logit_donor,
            held_out_inputs=held_in,
            held_out_reference_fn=_signed_logit_donor,
        )
        assert res.exact_on_domain is True
        assert res.held_out_accuracy == 1.0
        if target == "python":
            assert res.callable_program([0.6]) == 1
            assert res.callable_program([0.7]) == 1
            assert res.callable_program([0.4]) == 0

    # Fallback when IR omits params['threshold'] and recompile_portable infers 0.0 over all outputs
    stripped_params = {k: v for k, v in ir.params.items() if k != "threshold"}
    ir_no_thresh = SymbolicProgramIR(
        kind=ir.kind,
        params=stripped_params,
        expression=ir.expression,
        input_domain_size=ir.input_domain_size,
        program_description_bits=ir.program_description_bits,
        table_bits=ir.table_bits,
        compression_ratio=ir.compression_ratio,
        ir_digest=ir.ir_digest,
        round_trip_exact=ir.round_trip_exact,
    )
    res_inferred = recompile_portable(
        ir_no_thresh,
        target="python",
        verify_inputs=train_in,
        reference_fn=_signed_logit_donor,
        held_out_inputs=held_in,
        held_out_reference_fn=_signed_logit_donor,
    )
    assert res_inferred.exact_on_domain is True
    assert res_inferred.held_out_accuracy == 1.0

    # 2. Explicit custom threshold (2*x - 1 >= 0.6 <=> x >= 0.8) through decompile & recompile
    custom_train_xs = [-1.0, 0.0, 0.4, 0.6, 0.7, 0.9, 1.0, 1.4, 2.0, 2.5]
    custom_train = [torch.tensor([v], dtype=torch.float64) for v in custom_train_xs]
    custom_held = [torch.tensor([v], dtype=torch.float64) for v in (0.5, 0.7, 0.95, 1.5)]

    ir_custom = decompile_to_symbolic_ir(
        _signed_logit_donor, "linear_threshold", custom_train, threshold=0.6
    )
    assert ir_custom.round_trip_exact is True
    assert ir_custom.params["threshold"] == 0.6

    res_custom = recompile_portable(
        ir_custom,
        target="python",
        verify_inputs=custom_train,
        reference_fn=_signed_logit_donor,
        held_out_inputs=custom_held,
        held_out_reference_fn=_signed_logit_donor,
    )
    assert res_custom.exact_on_domain is True
    assert res_custom.held_out_accuracy == 1.0
    assert res_custom.callable_program([0.7]) == 0
    assert res_custom.callable_program([0.95]) == 1

    # Explicit threshold override on recompile_portable when IR omits threshold
    stripped_custom = {k: v for k, v in ir_custom.params.items() if k != "threshold"}
    ir_custom_no_th = SymbolicProgramIR(
        kind=ir_custom.kind,
        params=stripped_custom,
        expression=ir_custom.expression,
        input_domain_size=ir_custom.input_domain_size,
        program_description_bits=ir_custom.program_description_bits,
        table_bits=ir_custom.table_bits,
        compression_ratio=ir_custom.compression_ratio,
        ir_digest=ir_custom.ir_digest,
        round_trip_exact=ir_custom.round_trip_exact,
    )
    res_override = recompile_portable(
        ir_custom_no_th,
        target="python",
        verify_inputs=custom_train,
        reference_fn=_signed_logit_donor,
        held_out_inputs=custom_held,
        held_out_reference_fn=_signed_logit_donor,
        threshold=0.6,
    )
    assert res_override.exact_on_domain is True
    assert res_override.held_out_accuracy == 1.0

    with pytest.raises(SourceError) as exc_bad_th:
        recompile_portable(ir_custom, target="python", threshold=float("nan"))
    assert exc_bad_th.value.code == "src.invalid"


def test_finite_state_and_recompile_reject_nan_and_complex_tensors() -> None:
    seqs = [(), (0,), (1,), (0, 1)]

    # NaN / Inf tensors in finite_state_transition decompilation -> src.nonfinite
    for bad_fsm_donor in (
        lambda _s: torch.tensor(float("nan"), dtype=torch.float64),
        lambda _s: torch.tensor([float("nan"), 1.0], dtype=torch.float64),
        lambda _s: torch.tensor([0.0, float("inf")], dtype=torch.float64),
    ):
        with pytest.raises(SourceError) as exc_nf:
            decompile_to_symbolic_ir(bad_fsm_donor, "finite_state_transition", seqs, n_symbols=2)
        assert exc_nf.value.code == "src.nonfinite"

    # Complex tensor in finite_state_transition decompilation -> src.invalid
    with pytest.raises(SourceError) as exc_cx:
        decompile_to_symbolic_ir(
            lambda _s: torch.tensor([1.0 + 2.0j, 0.0 + 0.0j]),
            "finite_state_transition",
            seqs,
            n_symbols=2,
        )
    assert exc_cx.value.code == "src.invalid"

    # Build a clean finite_state IR and test _coerce_ref_int rejection in recompile_portable
    clean_ir = decompile_to_symbolic_ir(
        lambda s: int(sum(s)) % 2, "finite_state_transition", seqs, n_symbols=2
    )
    dom_tensors = [torch.tensor(s, dtype=torch.int64) for s in seqs]

    with pytest.raises(SourceError) as exc_ref_nf:
        recompile_portable(
            clean_ir,
            target="python",
            verify_inputs=dom_tensors,
            reference_fn=lambda _x: torch.tensor(float("nan"), dtype=torch.float64),
        )
    assert exc_ref_nf.value.code == "src.nonfinite"

    with pytest.raises(SourceError) as exc_ref_cx:
        recompile_portable(
            clean_ir,
            target="python",
            verify_inputs=dom_tensors,
            reference_fn=lambda _x: torch.tensor(1.0 + 1.0j),
        )
    assert exc_ref_cx.value.code == "src.invalid"


def test_se3_to_local_and_to_world_overflow_raises_nonfinite() -> None:
    circuit = SE3FrameCircuit()

    # Valid frame anchored near -1e308 so build_frame succeeds, but x_world - p0 overflows
    p0_neg = torch.tensor([-1e308, 0.0, 0.0], dtype=torch.float64)
    p1_neg = torch.tensor([-1e308 + 1e300, 0.0, 0.0], dtype=torch.float64)
    p2_neg = torch.tensor([-1e308, 1e300, 0.0], dtype=torch.float64)
    x_pos = torch.tensor([1e308, 0.0, 0.0], dtype=torch.float64)

    with pytest.raises(SourceError) as exc_loc:
        circuit.to_local(x_pos, p0_neg, p1_neg, p2_neg)
    assert exc_loc.value.code == "src.nonfinite"

    with pytest.raises(SourceError) as exc_loc_cloud:
        circuit.to_local(x_pos.unsqueeze(0), p0_neg, p1_neg, p2_neg)
    assert exc_loc_cloud.value.code == "src.nonfinite"

    # Valid frame anchored near +1e308 so R^T x_local + p0 overflows
    p0_pos = torch.tensor([1e308, 0.0, 0.0], dtype=torch.float64)
    p1_pos = torch.tensor([1.5e308, 0.0, 0.0], dtype=torch.float64)
    p2_pos = torch.tensor([1e308, 1e307, 0.0], dtype=torch.float64)
    x_local_big = torch.tensor([1e308, 0.0, 0.0], dtype=torch.float64)

    with pytest.raises(SourceError) as exc_world:
        circuit.to_world(x_local_big, p0_pos, p1_pos, p2_pos)
    assert exc_world.value.code == "src.nonfinite"

    with pytest.raises(SourceError) as exc_world_cloud:
        circuit.to_world(x_local_big.unsqueeze(0), p0_pos, p1_pos, p2_pos)
    assert exc_world_cloud.value.code == "src.nonfinite"


# ------------------------------------------------------------------ 5. Exact LQR Control Circuits


def test_compile_lqr_circuit_scalar_exact_golden_ratio_and_unstable() -> None:
    from arah.src_comp.circuits import LQRCircuit, compile_lqr_circuit

    # Classic exact closed-form DARE: A=1, B=1, Q=1, R=1 -> P = (1 + sqrt(5))/2
    res = compile_lqr_circuit([[1.0]], [[1.0]], [[1.0]], [[1.0]])
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    k_expected = phi / (1.0 + phi)

    assert isinstance(res.circuit, LQRCircuit)
    assert list(res.circuit.parameters()) == []
    assert res.P[0, 0] == pytest.approx(phi, abs=1e-13)
    assert res.K[0, 0] == pytest.approx(k_expected, abs=1e-13)
    assert res.dare_residual < 1e-13
    assert res.is_schur_stable is True
    assert res.spectral_radius < 1.0
    assert 0.0 < res.contraction_factor < 1.0
    assert res.dare_iterations <= 15
    assert json.dumps(res.to_json(), allow_nan=False)

    # Unstable open-loop scalar system A=2.5 -> closed-loop Schur stable & exponentially decaying
    res_u = compile_lqr_circuit([[2.5]], [[1.0]], [[1.0]], [[0.5]])
    assert res_u.dare_residual < 1e-12
    assert res_u.spectral_radius < 1.0
    assert res_u.contraction_factor < 1.0

    x = torch.tensor([4.0], dtype=torch.float64)
    for _ in range(25):
        x = res_u.circuit.step(x, [[2.5]], [[1.0]])
    assert float(x.abs().max().item()) < 1e-6

    # Stable open-loop with Q=0 yields exact P=0, K=0 and certified PD lyapunov_P
    res_q0 = compile_lqr_circuit([[0.5]], [[1.0]], [[0.0]], [[1.0]])
    assert res_q0.dare_residual == 0.0
    assert res_q0.spectral_radius == pytest.approx(0.5)
    assert res_q0.contraction_factor == pytest.approx(0.25)
    assert res_q0.lyapunov_P[0, 0] > 0.0
    assert json.dumps(res_q0.to_json(), allow_nan=False)


def test_compile_lqr_circuit_double_integrator_cartpole_and_mimo() -> None:
    from arah.src_comp.circuits import compile_lqr_circuit

    # 1. Double integrator with PSD Q = diag(1, 0), nonzero reference, and actuator clamp u_max
    dt = 0.1
    a_di = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    b_di = np.array([[0.5 * dt * dt], [dt]], dtype=np.float64)
    q_di = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    r_di = np.array([[0.1]], dtype=np.float64)

    res_di = compile_lqr_circuit(a_di, b_di, q_di, r_di, x_ref=[3.0, 0.0], u_max=2.0)
    assert res_di.dare_residual < 1e-11
    assert res_di.spectral_radius < 1.0
    assert res_di.contraction_factor < 1.0
    assert res_di.x_ref == (3.0, 0.0)
    assert res_di.u_max == 2.0

    # Batched forward obeys clamp [-u_max, +u_max]
    x_big = torch.tensor([[100.0, 0.0], [-100.0, 0.0]], dtype=torch.float64)
    u_clamped = res_di.circuit(x_big)
    assert u_clamped.shape == (2, 1)
    assert float(u_clamped.abs().max().item()) <= 2.0 + 1e-12

    # Unclamped trajectory converges to x_ref = [3.0, 0.0] (since A x_ref = x_ref)
    res_di_free = compile_lqr_circuit(a_di, b_di, q_di, r_di, x_ref=[3.0, 0.0])
    x_cur = torch.tensor([0.0, 0.0], dtype=torch.float64)
    for _ in range(160):
        x_cur = res_di_free.circuit.step(x_cur, a_di, b_di)
    assert torch.allclose(x_cur, torch.tensor([3.0, 0.0], dtype=torch.float64), atol=1e-5)

    # 2. 4-state linearized discrete cartpole (unstable open-loop)
    a_cp = np.array(
        [
            [1.0, 0.02, 0.0002, 0.0],
            [0.0, 1.0, 0.02, 0.0002],
            [0.0, 0.0, 1.004, 0.02],
            [0.0, 0.0, 0.4, 1.004],
        ],
        dtype=np.float64,
    )
    b_cp = np.array([[0.0002], [0.02], [-0.0004], [-0.04]], dtype=np.float64)
    q_cp = np.diag([1.0, 0.5, 10.0, 1.0])
    r_cp = np.array([[0.1]], dtype=np.float64)
    assert float(np.max(np.abs(np.linalg.eigvals(a_cp)))) > 1.05
    res_cp = compile_lqr_circuit(a_cp, b_cp, q_cp, r_cp)
    assert res_cp.dare_residual < 1e-10
    assert res_cp.spectral_radius < 1.0
    assert res_cp.contraction_factor < 1.0
    assert res_cp.dare_iterations <= 25
    assert json.dumps(res_cp.to_json(), allow_nan=False)

    # 3. Lightly-damped MIMO with huge Q/R scale mismatch + stable uncontrollable mode
    theta = 0.08
    c_th, s_th = math.cos(theta), math.sin(theta)
    a_mimo = np.array(
        [
            [0.9999 * c_th, -0.9999 * s_th, 0.0, 0.0],
            [0.9999 * s_th, 0.9999 * c_th, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0, 1.5],
        ],
        dtype=np.float64,
    )
    b_mimo = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    q_mimo = np.diag([1e4, 1e4, 0.0, 1e4])  # mode 2 is stable & unobservable in Q!
    r_mimo = np.diag([1e-3, 1e-3])
    res_mimo = compile_lqr_circuit(a_mimo, b_mimo, q_mimo, r_mimo)
    assert res_mimo.dare_residual < 1e-8
    assert res_mimo.spectral_radius < 1.0
    assert res_mimo.contraction_factor < 1.0
    # lyapunov_P is strictly positive definite even when mode 2 has Q=0
    assert float(np.linalg.eigvalsh(res_mimo.lyapunov_P)[0]) > 0.0

    # Disturbance helper works on batched states
    x_batch = torch.randn(5, 4, dtype=torch.float64)
    w_batch = np.full((5, 4), 0.01, dtype=np.float64)
    x_next = res_mimo.circuit.step(x_batch, a_mimo, b_mimo, disturbance=w_batch)
    assert x_next.shape == (5, 4)
    assert torch.isfinite(x_next).all()


def test_compile_lqr_circuit_rejects_invalid_and_non_stabilizable_systems() -> None:
    from arah.src_comp.circuits import compile_lqr_circuit

    # Non-stabilizable unstable mode
    with pytest.raises(SourceError) as exc1:
        compile_lqr_circuit([[2.0, 0.0], [0.0, 0.5]], [[0.0], [1.0]], np.eye(2), [[1.0]])
    assert exc1.value.code == "src.lqr_not_stabilizable"

    # Marginally unstable uncontrollable mode (lambda = 1.0)
    with pytest.raises(SourceError) as exc2:
        compile_lqr_circuit([[1.0]], [[0.0]], [[1.0]], [[1.0]])
    assert exc2.value.code == "src.lqr_not_stabilizable"

    # Unobservable unstable mode in Q
    with pytest.raises(SourceError) as exc3:
        compile_lqr_circuit([[2.0]], [[1.0]], [[0.0]], [[1.0]])
    assert exc3.value.code == "src.lqr_not_stabilizable"

    # Non-PSD Q
    with pytest.raises(SourceError) as exc_q:
        compile_lqr_circuit(
            [[0.5, 0.0], [0.0, 0.5]], np.eye(2), [[1.0, 0.0], [0.0, -0.1]], np.eye(2)
        )
    assert exc_q.value.code == "src.lqr_invalid"

    # Non-PD R (singular & negative)
    for bad_r in ([[0.0]], [[-1.0]]):
        with pytest.raises(SourceError) as exc_r:
            compile_lqr_circuit([[0.5]], [[1.0]], [[1.0]], bad_r)
        assert exc_r.value.code == "src.lqr_invalid"

    # NaN, Inf, bool, complex, mismatched shapes
    for bad_a in (
        [[float("nan")]],
        [[float("inf")]],
        [[True]],
        [[1.0 + 1.0j]],
        [[1.0, 0.0]],  # non-square
    ):
        with pytest.raises(SourceError) as exc_bad:
            compile_lqr_circuit(bad_a, [[1.0]], [[1.0]], [[1.0]])
        assert exc_bad.value.code == "src.lqr_invalid"

    # Mismatched B / Q / R shapes and invalid u_max
    with pytest.raises(SourceError) as exc_b:
        compile_lqr_circuit(np.eye(2), [[1.0]], np.eye(2), [[1.0]])
    assert exc_b.value.code == "src.lqr_invalid"

    with pytest.raises(SourceError) as exc_um:
        compile_lqr_circuit([[0.5]], [[1.0]], [[1.0]], [[1.0]], u_max=-1.0)
    assert exc_um.value.code == "src.lqr_invalid"


def test_lqr_scale_invariance_overflow_safety_float32_and_disturbance_shapes() -> None:
    from arah.src_comp.circuits import LQRCircuit, compile_lqr_circuit

    # HIGH-3a: Strictly reject negative definite tiny Q (NEVER clamp to 0!)
    for bad_q in ([[-1e-11]], [[1.0, 0.0], [0.0, -1e-11]]):
        a_dim = len(bad_q)
        with pytest.raises(SourceError) as exc_neg:
            compile_lqr_circuit(np.eye(a_dim) * 0.5, np.eye(a_dim), bad_q, np.eye(a_dim))
        assert exc_neg.value.code == "src.lqr_invalid"

    # HIGH-3b: Strictly reject 100%-asymmetric small matrices in Q and R
    asym_small = [[1e-9, 1e-9], [0.0, 1e-9]]
    with pytest.raises(SourceError) as exc_aq:
        compile_lqr_circuit(np.eye(2) * 0.5, np.eye(2), asym_small, np.eye(2))
    assert exc_aq.value.code == "src.lqr_invalid"
    with pytest.raises(SourceError) as exc_ar:
        compile_lqr_circuit(np.eye(2) * 0.5, np.eye(2), np.eye(2), asym_small)
    assert exc_ar.value.code == "src.lqr_invalid"

    # HIGH-3c: Scale invariance for small-scale (1e-50, 1e-22) and large-scale (1e200) Q/R
    ref = compile_lqr_circuit([[1.5]], [[1.0]], [[1.0]], [[1.0]])
    for scale in (1e-50, 1e200):
        res_s = compile_lqr_circuit([[1.5]], [[1.0]], [[scale]], [[scale]])
        assert res_s.is_schur_stable is True
        assert res_s.K[0, 0] == pytest.approx(ref.K[0, 0], rel=1e-12)
        assert res_s.P[0, 0] == pytest.approx(ref.P[0, 0] * scale, rel=1e-12)
        assert res_s.contraction_factor == pytest.approx(ref.contraction_factor, abs=1e-12)
        assert math.isfinite(res_s.dare_residual)
        assert res_s.dare_residual / abs(res_s.P[0, 0]) <= 1e-10
        assert json.dumps(res_s.to_json(), allow_nan=False)

    # HIGH-3d: PBH detectability invariant to tiny positive Q on unstable open-loop A=[[2.0]]
    for q_tiny in (1e-50, 1e-22):
        res_tiny = compile_lqr_circuit([[2.0]], [[1.0]], [[q_tiny]], [[1.0]])
        assert res_tiny.is_schur_stable is True
        assert res_tiny.K[0, 0] == pytest.approx(1.5, rel=1e-10)
        assert res_tiny.spectral_radius == pytest.approx(0.5, rel=1e-10)
        assert res_tiny.contraction_factor < 1.0

    # HIGH-3e: Unconverged huge-scale Q=R=[[1e200]] MUST NOT bypass residual check via inf norm
    with pytest.raises(SourceError) as exc_unconv:
        compile_lqr_circuit(
            [[1.0001]],
            [[1e-4]],
            [[1e200]],
            [[1e200]],
            tol=1e-14,
            max_iter=1,
        )
    assert exc_unconv.value.code == "src.lqr_not_stabilizable"

    # HIGH-3f: Post-rescaling overflow of P raises src.lqr_invalid cleanly
    with pytest.raises(SourceError) as exc_ovf:
        compile_lqr_circuit([[1.5]], [[1.0]], [[1e308]], [[1e308]])
    assert exc_ovf.value.code == "src.lqr_invalid"

    # MEDIUM-2: LQRCircuit.__init__ rejects float32 cast overflow and u_max underflow to 0
    with pytest.raises(SourceError) as exc_k32:
        LQRCircuit([[1e40]], dtype=torch.float32)
    assert exc_k32.value.code == "src.lqr_invalid"

    with pytest.raises(SourceError) as exc_xref32:
        LQRCircuit([[1.0]], x_ref=[1e40], dtype=torch.float32)
    assert exc_xref32.value.code == "src.lqr_invalid"

    with pytest.raises(SourceError) as exc_umax_ovf:
        LQRCircuit([[1.0]], u_max=1e40, dtype=torch.float32)
    assert exc_umax_ovf.value.code == "src.lqr_invalid"

    with pytest.raises(SourceError) as exc_umax_unf:
        LQRCircuit([[1.0]], u_max=1e-50, dtype=torch.float32)
    assert exc_umax_unf.value.code == "src.lqr_invalid"

    # LOW-1: LQRCircuit.step disturbance shape invariants & 2D Python list support
    a2 = np.array([[0.8, 0.1], [0.0, 0.8]], dtype=np.float64)
    b2 = np.eye(2, dtype=np.float64)
    lqr2 = compile_lqr_circuit(a2, b2, np.eye(2), np.eye(2))
    x1d = torch.tensor([1.0, -1.0], dtype=torch.float64)
    x2d = torch.tensor([[1.0, -1.0], [0.5, 0.25]], dtype=torch.float64)

    # Reject silent up-broadcasting of 1D x to 2D via 2D disturbance
    for bad_w_up in (
        torch.ones(3, 2, dtype=torch.float64),
        np.ones((3, 2), dtype=np.float64),
        [[0.1, 0.2], [0.3, 0.4]],
    ):
        with pytest.raises(SourceError) as exc_up:
            lqr2.circuit.step(x1d, a2, b2, disturbance=bad_w_up)
        assert exc_up.value.code == "src.lqr_invalid"

    # Reject wrong last dim (1,) when state_dim == 2
    for bad_w_dim in (
        torch.tensor([0.1], dtype=torch.float64),
        np.array([0.1], dtype=np.float64),
        [0.1],
    ):
        with pytest.raises(SourceError) as exc_wd:
            lqr2.circuit.step(x1d, a2, b2, disturbance=bad_w_dim)
        assert exc_wd.value.code == "src.lqr_invalid"

    # Reject silent batch expansion of (1, 2) state by (3, 2) disturbance
    with pytest.raises(SourceError) as exc_bexp:
        lqr2.circuit.step(
            x1d.unsqueeze(0), a2, b2, disturbance=torch.ones(3, 2, dtype=torch.float64)
        )
    assert exc_bexp.value.code == "src.lqr_invalid"

    # Accept 2D Python list disturbance when x is 2D
    w_list_2d = [[0.1, -0.2], [0.3, 0.4]]
    x_no_w = lqr2.circuit.step(x2d, a2, b2)
    x_with_w = lqr2.circuit.step(x2d, a2, b2, disturbance=w_list_2d)
    assert x_with_w.shape == (2, 2)
    assert torch.allclose(x_with_w - x_no_w, torch.tensor(w_list_2d, dtype=torch.float64))


# ------------------------------------------------------------ POCS Convergence Certificates


def test_pocs_projection_layer_forward_with_trajectory_and_certificate() -> None:
    constraints = [(0, 1, 1.5), (1, 2, 1.5)]
    layer = POCSProjectionLayer(
        constraints,
        min_clearance=1.2,
        n_iters=12,
        inner_rigid_iters=6,
        max_clearance_step=0.25,
    )
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.1, 0.0],
            [0.3, 0.4, 0.0],
        ],
        dtype=torch.float64,
    )
    out_plain = layer(coords)
    out_traj, traj = layer.forward_with_trajectory(coords)
    out_flag, traj_flag = layer(coords, return_trajectory=True)

    assert torch.equal(out_plain, out_traj)
    assert torch.equal(out_plain, out_flag)
    assert len(traj) == layer.n_iters + 1
    assert len(traj_flag) == layer.n_iters + 1
    assert torch.equal(traj[0], coords)
    assert torch.equal(traj[-1], out_plain)

    cert = pocs_convergence_certificate(traj)
    assert isinstance(cert, POCSConvergenceReport)
    assert cert.n_steps == layer.n_iters
    assert cert.final_step_norm <= cert.initial_step_norm
    json.dumps(cert.to_json(), allow_nan=False)

    with pytest.raises(SourceError):
        layer(coords, return_trajectory=1)

    # Autograd preservation on out, zero grad graph leakage on traj, out is not traj[-1]
    coords_grad = coords.clone().requires_grad_(True)
    out_g, traj_g = layer.forward_with_trajectory(coords_grad)
    assert out_g.requires_grad is True
    assert out_g is not traj_g[-1]
    assert torch.equal(out_g.detach(), traj_g[-1])
    assert all(not t.requires_grad and t.grad_fn is None for t in traj_g)
    (grad_c,) = torch.autograd.grad(out_g.sum(), (coords_grad,))
    assert bool(torch.isfinite(grad_c).all().item())
    # Mutating detached trajectory snapshot must not mutate output
    orig_out_val = out_g.detach().clone()
    traj_g[-1].add_(99.0)
    assert torch.equal(out_g.detach(), orig_out_val)


def test_pocs_five_theorems_fejer_friedrichs_gap_lipschitz_and_relaxation() -> None:
    # 1. Fejér monotonicity & exact variational contraction on half-space C = {x_0 <= 0}
    # Projection of [4, 0] onto {x_0 <= 0} is [0, 0]; interior feasible point y = [-2, 0]
    traj_half = [np.array([4.0, 0.0]), np.array([0.0, 0.0])]
    cert_sub = pocs_convergence_certificate(traj_half, reference_point=np.array([0.0, 0.0]))
    assert cert_sub.fejer_monotone is True
    assert cert_sub.variational_contraction_holds is True
    assert cert_sub.min_contraction_surplus == pytest.approx(0.0, abs=1e-12)

    cert_int = pocs_convergence_certificate(traj_half, reference_point=np.array([-2.0, 0.0]))
    assert cert_int.fejer_monotone is True
    assert cert_int.variational_contraction_holds is True
    # ||x-y||^2 = 36, ||p-y||^2 = 4, ||x-p||^2 = 16 -> surplus = (36 - 20) / 36 = 4/9
    assert cert_int.min_contraction_surplus == pytest.approx(4.0 / 9.0, abs=1e-12)

    # Non-monotone expanding trajectory violates Fejér & non-expansiveness
    bad_traj = [np.array([1.0, 0.0]), np.array([2.0, 0.0]), np.array([4.0, 0.0])]
    cert_bad = pocs_convergence_certificate(bad_traj, reference_point=np.array([0.0, 0.0]))
    assert cert_bad.fejer_monotone is False
    assert cert_bad.variational_contraction_holds is False
    assert cert_bad.non_expansive is False
    assert cert_bad.empirical_lipschitz == pytest.approx(2.0, abs=1e-12)

    # 2. Friedrichs alternating projections on two lines at angle theta = pi/6 (c = cos(pi/6))
    theta = math.pi / 6.0
    c = math.cos(theta)
    u = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)

    def _proj_a(v: np.ndarray) -> np.ndarray:
        return np.array([v[0], 0.0], dtype=np.float64)

    def _proj_b(v: np.ndarray) -> np.ndarray:
        return float(np.dot(v, u)) * u

    # Full-cycle iterates x_{k+1} = P_A(P_B(x_k)) satisfy exact e_k = c^(2k) * e_0
    x = np.array([10.0, 0.0], dtype=np.float64)
    traj_f = [x]
    for _ in range(10):
        x = _proj_a(_proj_b(x))
        traj_f.append(x)

    cert_f = pocs_convergence_certificate(
        traj_f,
        reference_point=np.array([0.0, 0.0]),
        friedrichs_cosine=c,
    )
    assert cert_f.fejer_monotone is True
    assert cert_f.variational_contraction_holds is True
    assert cert_f.friedrichs_rate_bound == pytest.approx(c * c, abs=1e-12)
    assert cert_f.friedrichs_bound_holds is True
    assert cert_f.non_expansive is True
    assert cert_f.empirical_lipschitz == pytest.approx(c * c, abs=1e-12)

    eps_target = 1e-4
    k_needed = cert_f.steps_to_eps(eps_target)
    assert (c ** (2 * k_needed)) * 10.0 <= eps_target
    assert (c ** (2 * (k_needed - 1))) * 10.0 > eps_target
    # Zero Friedrichs cosine (orthogonal subspaces) converges in 1 step
    cert_orth = pocs_convergence_certificate(
        [[3.0, 4.0], [0.0, 0.0]],
        reference_point=[0.0, 0.0],
        friedrichs_cosine=0.0,
    )
    assert cert_orth.steps_to_eps(1e-9) == 1
    assert cert_orth.steps_to_eps(10.0) == 0

    # 3. Infeasible gap floor: disjoint parallel lines y=0 and y=3 (gap delta = 3.0)
    disjoint_traj = [
        np.array([1.0, 0.0]),
        np.array([1.0, 3.0]),
        np.array([1.0, 0.0]),
        np.array([1.0, 3.0]),
    ]
    cert_gap_ok = pocs_convergence_certificate(disjoint_traj, infeasible_gap=3.0)
    assert cert_gap_ok.min_step_norm == pytest.approx(3.0, abs=1e-12)
    assert cert_gap_ok.infeasible_gap_consistent is True
    cert_gap_hi = pocs_convergence_certificate(disjoint_traj, infeasible_gap=3.5)
    assert cert_gap_hi.infeasible_gap_consistent is False

    # 4. Firm non-expansiveness across paired trajectories
    y_state = np.array([-4.0, 0.0], dtype=np.float64)
    traj_f2 = [y_state]
    for _ in range(10):
        y_state = _proj_a(_proj_b(y_state))
        traj_f2.append(y_state)
    cert_pair = pocs_convergence_certificate(traj_f, second_trajectory=traj_f2)
    assert cert_pair.non_expansive is True
    assert cert_pair.empirical_lipschitz is not None
    assert cert_pair.empirical_lipschitz <= 1.0 + 1e-9

    # Stationary-then-jump trajectory yields empirical_lipschitz=None (no inf in JSON)
    cert_jump = pocs_convergence_certificate([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    assert cert_jump.non_expansive is False
    assert cert_jump.empirical_lipschitz is None
    json.dumps(cert_jump.to_json(), allow_nan=False)

    # 5. Optimal relaxed POCS rate: omega * (2 - omega) == 1 - (omega - 1)^2 <= 1
    best_factor = 0.0
    for omega in (0.25, 0.5, 1.0, 1.5, 1.75):
        rep_w = pocs_convergence_certificate(traj_half, relaxation_omega=omega)
        expected = omega * (2.0 - omega)
        assert rep_w.relaxation_descent_factor == pytest.approx(expected, abs=1e-15)
        assert rep_w.relaxation_descent_factor == pytest.approx(1.0 - (omega - 1.0) ** 2, abs=1e-15)
        assert rep_w.relaxation_descent_factor <= 1.0
        assert rep_w.relaxation_identity_residual < 1e-15
        if omega == 1.0:
            best_factor = rep_w.relaxation_descent_factor
    assert best_factor == 1.0


def test_pocs_certificate_scale_invariance_and_validation() -> None:
    base_traj = [
        np.array([10.0, 0.0], dtype=np.float64),
        np.array([7.5, 0.0], dtype=np.float64),
        np.array([5.625, 0.0], dtype=np.float64),
    ]
    ref = np.array([0.0, 0.0], dtype=np.float64)
    c = math.sqrt(0.75)

    base_rep = pocs_convergence_certificate(
        base_traj,
        reference_point=ref,
        friedrichs_cosine=c,
        infeasible_gap=1.0,
    )
    for scale in (1e-200, 1e200):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            scaled_rep = pocs_convergence_certificate(
                [v * scale for v in base_traj],
                reference_point=ref * scale,
                friedrichs_cosine=c,
                infeasible_gap=1.0 * scale,
            )
        assert scaled_rep.fejer_monotone is True
        assert scaled_rep.variational_contraction_holds is True
        assert scaled_rep.friedrichs_bound_holds is True
        assert scaled_rep.infeasible_gap_consistent is True
        assert scaled_rep.non_expansive is True
        assert scaled_rep.step_contraction_surplus == pytest.approx(
            base_rep.step_contraction_surplus, rel=1e-12
        )
        assert scaled_rep.empirical_lipschitz == pytest.approx(
            base_rep.empirical_lipschitz, rel=1e-12
        )
        json.dumps(scaled_rep.to_json(), allow_nan=False)

    # Reject invalid inputs (bool, complex, NaN, Inf, short trajectory, invalid omega/cosine)
    with pytest.raises(SourceError):
        pocs_convergence_certificate([[1.0, 0.0]])  # < 2 states
    with pytest.raises(SourceError):
        pocs_convergence_certificate([[True, False], [False, True]])
    with pytest.raises(SourceError):
        pocs_convergence_certificate([[1.0 + 2j], [0.0 + 0j]])
    with pytest.raises(SourceError):
        pocs_convergence_certificate([[float("nan")], [0.0]])
    with pytest.raises(SourceError):
        pocs_convergence_certificate([[1.0, 0.0], [0.0, 0.0]], friedrichs_cosine=1.0)
    with pytest.raises(SourceError):
        pocs_convergence_certificate([[1.0, 0.0], [0.0, 0.0]], friedrichs_cosine=-0.1)
    with pytest.raises(SourceError):
        pocs_convergence_certificate([[1.0, 0.0], [0.0, 0.0]], relaxation_omega=0.0)
    with pytest.raises(SourceError):
        pocs_convergence_certificate([[1.0, 0.0], [0.0, 0.0]], relaxation_omega=2.0)
    with pytest.raises(SourceError):
        pocs_convergence_certificate([[1.0, 0.0], [0.0, 0.0]]).steps_to_eps(1e-3)


def test_pocs_two_stage_scaling_friedrichs_tol_and_single_step_lipschitz() -> None:
    # Two-stage power-of-2 scaling prevents underflow when huge common offset cancels
    traj_offset = [
        np.array([1e200, 1.0], dtype=np.float64),
        np.array([1e200, 100.0], dtype=np.float64),
        np.array([1e200, 10000.0], dtype=np.float64),
    ]
    ref_offset = np.array([1e200, 0.0], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cert = pocs_convergence_certificate(traj_offset, reference_point=ref_offset)
    assert cert.step_norms == pytest.approx((99.0, 9900.0), rel=1e-12)
    assert cert.distances_to_reference == pytest.approx((1.0, 100.0, 10000.0), rel=1e-12)
    assert cert.fejer_monotone is False
    assert cert.variational_contraction_holds is False
    assert cert.non_expansive is False
    assert cert.empirical_lipschitz == pytest.approx(100.0, rel=1e-12)
    json.dumps(cert.to_json(), allow_nan=False)

    # Overflow check: [-1e308, 0] to [1e308, 0] raises SourceError(code="src.overflow")
    with pytest.raises(SourceError) as exc_ovf:
        pocs_convergence_certificate([[-1e308, 0.0], [1e308, 0.0]])
    assert exc_ovf.value.code == "src.overflow"

    # Extreme tiny difference alongside 1e308 common offset
    cert_308 = pocs_convergence_certificate(
        [[1e308, 1e-100], [1e308, 0.5e-100], [1e308, 0.25e-100]],
        reference_point=[1e308, 0.0],
    )
    assert cert_308.distances_to_reference == pytest.approx(
        (1e-100, 0.5e-100, 0.25e-100), rel=1e-12
    )
    assert cert_308.fejer_monotone is True
    assert cert_308.non_expansive is True
    assert cert_308.empirical_lipschitz == pytest.approx(0.5, rel=1e-12)

    # Friedrichs tolerance scales with bk (not e0), catching late-step stalls
    c = 0.5
    # Exact geometric decay for 19 steps, then stalls at 1e-11 > c^(2*20) = 9.09e-13
    stalled_states = [np.array([0.25**k, 0.0], dtype=np.float64) for k in range(20)]
    stalled_states.append(np.array([1e-11, 0.0], dtype=np.float64))
    cert_stall_ref = pocs_convergence_certificate(
        stalled_states,
        reference_point=np.array([0.0, 0.0], dtype=np.float64),
        friedrichs_cosine=c,
    )
    assert cert_stall_ref.friedrichs_bound_holds is False

    # Same late-step stall check without reference_point (step-norm bound tol_s)
    cert_stall_noref = pocs_convergence_certificate(stalled_states, friedrichs_cosine=c)
    assert cert_stall_noref.friedrichs_bound_holds is False

    # Single-step trajectory with neither reference_point nor second_trajectory -> None / None
    for single_traj in ([[0.0, 0.0], [100.0, 0.0]], [[1.0, 0.0], [1.0, 0.0]]):
        cert_single = pocs_convergence_certificate(single_traj)
        assert cert_single.n_steps == 1
        assert cert_single.empirical_lipschitz is None
        assert cert_single.non_expansive is None
        json.dumps(cert_single.to_json(), allow_nan=False)
