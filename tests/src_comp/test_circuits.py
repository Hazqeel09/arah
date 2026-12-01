"""Tests for arah.src_comp.circuits (SE(3), POCS, Fourier mod-add, neural & general decompiler)."""

from __future__ import annotations

import json
import math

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
    POCSProjectionLayer,
    SE3FrameCircuit,
    decompile_mod_add_circuit,
    decompile_to_symbolic_ir,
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
        return circuit(x, local_offset=offset)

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
        SE3FrameCircuit(eps=True)  # type: ignore[arg-type]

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
        POCSProjectionLayer([(0, 1, 1.0)], n_iters=True)  # type: ignore[arg-type]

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

    # Recipe spec is genuine rebuildable arah.recipe JSON
    spec = circuit.to_recipe_spec()
    real_rec = Recipe.from_json(spec["recipes"]["dft_real"])
    imag_rec = Recipe.from_json(spec["recipes"]["dft_imag"])
    assert tuple(real_rec.materialize().shape) == (p, p)
    assert tuple(imag_rec.materialize().shape) == (p, p)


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
        FourierModAddCircuit(True)  # type: ignore[arg-type]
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
