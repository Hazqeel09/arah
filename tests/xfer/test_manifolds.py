"""Tests for arah.xfer.manifolds: Concept Manifolds, Projection & Cross-Width Spectral Init."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from arah._canonical import canonical_dumps
from arah.errors import XferError
from arah.xfer.manifolds import (
    ConceptManifold,
    ManifoldProjectionResult,
    SpectralInitResult,
    build_concept_manifold,
    project_to_concept_manifold,
    spectral_initialize_student,
)


def _rand_orth(rng: np.random.Generator, d: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return q


# --------------------------------------------------------------------------- 1. Concept Manifolds


def test_build_concept_manifold_circle_helix_torus_and_simplex_etf() -> None:
    # 1. Circle: exact Z_n on S^1 subset R^d
    circ = build_concept_manifold("circle", n_concepts=12, dim=6, radius=2.5)
    assert isinstance(circ, ConceptManifold)
    assert circ.points.shape == (12, 6)
    assert np.allclose(np.linalg.norm(circ.points, axis=1), 2.5, atol=1e-13)
    assert np.allclose(np.mean(circ.points, axis=0), 0.0, atol=1e-13)
    assert np.allclose(circ.points[:, 2:], 0.0)
    assert circ.effective_rank == pytest.approx(2.0, rel=1e-12)
    assert circ.condition_number == pytest.approx(1.0, rel=1e-12)
    # Pairwise cosine for adjacent concepts = cos(2*pi/12)
    adj_cos = float(np.dot(circ.points[0], circ.points[1]) / (2.5 * 2.5))
    assert adj_cos == pytest.approx(math.cos(2.0 * math.pi / 12.0), abs=1e-13)
    assert json.dumps(circ.to_json(), allow_nan=False)
    assert canonical_dumps(circ.to_json())

    # 2. Helix: exact modular circle + strictly monotonic linear progression
    hlx = build_concept_manifold("helix", n_concepts=20, dim=5, periods=5, radius=1.5, pitch=0.8)
    assert hlx.points.shape == (20, 5)
    assert hlx.periods == (5.0,)
    assert hlx.pitch == 0.8
    # Periodic in first 2 coords with exact period 5
    assert np.allclose(hlx.points[:15, :2], hlx.points[5:, :2], atol=1e-13)
    # Constant positive linear increment along dim 2
    dz = np.diff(hlx.points[:, 2])
    assert np.allclose(dz, 0.8 / 19.0, atol=1e-14)
    # Default period works cleanly
    hlx_def = build_concept_manifold("helix", n_concepts=10, dim=3)
    assert hlx_def.periods == (5.0,)
    assert json.dumps(hlx.to_json(), allow_nan=False)

    # 3. Flat multi-periodic Torus S^1 x S^1 (and 3-torus)
    tor = build_concept_manifold("torus", n_concepts=15, dim=6, periods=(3, 5), radius=1.0)
    assert tor.points.shape == (15, 6)
    assert tor.periods == (3.0, 5.0)
    # Total norm = radius, each 2D circle has equal constant norm radius / sqrt(2)
    assert np.allclose(np.linalg.norm(tor.points, axis=1), 1.0, atol=1e-13)
    assert np.allclose(np.linalg.norm(tor.points[:, 0:2], axis=1), 1.0 / math.sqrt(2.0), atol=1e-13)
    assert np.allclose(np.linalg.norm(tor.points[:, 2:4], axis=1), 1.0 / math.sqrt(2.0), atol=1e-13)
    # Exact per-circle periodicity
    assert np.allclose(tor.points[:12, 0:2], tor.points[3:, 0:2], atol=1e-13)
    assert np.allclose(tor.points[:10, 2:4], tor.points[5:, 2:4], atol=1e-13)
    # Default periods=None produces valid coprime 2-torus
    tor_def = build_concept_manifold("torus", n_concepts=12, dim=4)
    assert tor_def.periods is not None
    assert len(tor_def.periods) == 2
    assert json.dumps(tor.to_json(), allow_nan=False)

    # 4. Welch Regular Simplex ETF: exact pairwise cosine -1 / (K - 1) hitting Welch bound!
    for k_num in (3, 4, 6, 10):
        etf = build_concept_manifold("simplex", n_concepts=k_num, dim=k_num - 1)
        assert etf.points.shape == (k_num, k_num - 1)
        assert np.allclose(np.linalg.norm(etf.points, axis=1), 1.0, atol=1e-13)
        assert np.allclose(np.mean(etf.points, axis=0), 0.0, atol=1e-13)

        gram = etf.points @ etf.points.T
        expected_gram = np.full((k_num, k_num), -1.0 / float(k_num - 1), dtype=np.float64)
        np.fill_diagonal(expected_gram, 1.0)
        assert np.allclose(gram, expected_gram, atol=1e-13)

        expected_mu = 1.0 / float(k_num - 1)
        assert etf.welch_coherence_bound == pytest.approx(expected_mu, abs=1e-14)
        assert etf.empirical_coherence == pytest.approx(expected_mu, abs=1e-14)
        assert etf.condition_number == pytest.approx(1.0, abs=1e-12)
        assert etf.effective_rank == pytest.approx(float(k_num - 1), rel=1e-12)
        assert json.dumps(etf.to_json(), allow_nan=False)

    # Higher-dim embedding of simplex ETF preserves exact pairwise cosine & tight frame
    etf_wide = build_concept_manifold("simplex", n_concepts=5, dim=12, radius=1.0)
    assert etf_wide.empirical_coherence == pytest.approx(0.25, abs=1e-14)
    assert etf_wide.welch_coherence_bound == 0.0  # M=5 <= d=12

    # Writable torch helper emits zero UserWarning and never mutates frozen manifold
    t_pts = circ.to_torch(dtype=torch.float32)
    assert t_pts.dtype == torch.float32
    orig0 = float(circ.points[0, 0])
    t_pts[0, 0] += 10.0
    assert float(circ.points[0, 0]) == orig0


# --------------------------------------------------------------------------- 2. Projection


def test_project_to_concept_manifold_orthogonal_and_ridge() -> None:
    rng = np.random.default_rng(808)

    # 1. Orthogonal alignment recovers rotated + shifted simplex ETF with zero distortion
    etf = build_concept_manifold("simplex", n_concepts=8, dim=7)
    q = _rand_orth(rng, 7)
    shift = rng.normal(size=(7,)) * 3.0
    x_rot = shift + etf.points @ q.T

    res_orth = project_to_concept_manifold(x_rot, etf, mode="orthogonal")
    assert isinstance(res_orth, ManifoldProjectionResult)
    assert res_orth.pre_alignment_mse is not None
    assert res_orth.pre_alignment_mse > 1.0
    assert res_orth.post_alignment_mse is not None
    assert res_orth.post_alignment_mse < 1e-24
    assert res_orth.relative_distortion < 1e-13
    assert res_orth.post_coherence == pytest.approx(1.0 / 7.0, abs=1e-13)
    assert res_orth.welch_gap_after < 1e-13
    assert np.allclose(res_orth.projected_representations, etf.points, atol=1e-12)
    assert np.allclose(
        x_rot @ res_orth.projection_matrix + res_orth.bias[None, :],
        res_orth.projected_representations,
        atol=1e-12,
    )
    assert json.dumps(res_orth.to_json(), allow_nan=False)
    assert canonical_dumps(res_orth.to_json())

    # 2. Isometric orthogonal embedding d_in < d_target preserves exact norms & zero distortion
    circ = build_concept_manifold("circle", n_concepts=10, dim=6)
    x_2d = circ.points[:, :2] @ _rand_orth(rng, 2)
    res_iso = project_to_concept_manifold(x_2d, circ, mode="orthogonal")
    assert res_iso.pre_alignment_mse is None  # mismatched dims
    assert res_iso.post_alignment_mse is not None
    assert res_iso.post_alignment_mse < 1e-24
    assert res_iso.relative_distortion < 1e-13

    # 3. Ridge projection handles arbitrary d_in -> d_target and drives coherence toward Welch bound
    etf_small = build_concept_manifold("simplex", n_concepts=6, dim=5)
    # High-coherence collinear-biased representations in R^12 mapped to 6-simplex in R^5
    x_hi = rng.normal(scale=0.3, size=(6, 12)) + 2.0
    res_ridge = project_to_concept_manifold(x_hi, etf_small, mode="ridge", ridge_lam=1e-4)
    assert res_ridge.projection_matrix.shape == (12, 5)
    assert res_ridge.post_alignment_mse is not None
    assert res_ridge.post_alignment_mse < 1e-4
    assert res_ridge.post_coherence < res_ridge.pre_coherence
    assert res_ridge.welch_gap_after < 0.05
    assert json.dumps(res_ridge.to_json(), allow_nan=False)

    # 4. concept_indices mapping repeated samples onto manifold concepts
    idx = [0, 1, 2, 3, 4, 5, 0, 2, 4, 5]
    x_rep = etf_small.points[idx] @ _rand_orth(rng, 5)
    res_idx = project_to_concept_manifold(x_rep, etf_small, concept_indices=idx, mode="orthogonal")
    assert res_idx.post_alignment_mse is not None
    assert res_idx.post_alignment_mse < 1e-24
    assert res_idx.relative_distortion < 1e-13

    # 5. Writable torch helper
    t_dict = res_orth.to_torch(dtype=torch.float32)
    assert t_dict["projection_matrix"].dtype == torch.float32
    t_dict["projection_matrix"][0, 0] += 1.0


# --------------------------------------------------------------------------- 3. Spectral Init


def test_spectral_initialize_student_widening_narrowing_and_invariance() -> None:
    rng = np.random.default_rng(4242)
    n, d_t = 40, 8
    u, _ = np.linalg.qr(rng.normal(size=(n, d_t)))
    v, _ = np.linalg.qr(rng.normal(size=(d_t, d_t)))
    sig = np.array([12.0, 7.0, 4.5, 3.0, 2.0, 1.4, 1.0, 0.7], dtype=np.float64)
    teacher = (u * sig[None, :]) @ v.T

    # 1. Widening (d_t=8 -> target_dim=16) with smooth eigen_spectrum tail continuation
    res_wide = spectral_initialize_student(
        teacher, target_dim=16, mode="eigen_spectrum", preserve_subspace=True, seed=0
    )
    assert isinstance(res_wide, SpectralInitResult)
    assert res_wide.student_matrix.shape == (n, 16)
    assert res_wide.teacher_dim == 8
    assert res_wide.target_dim == 16
    assert res_wide.explained_energy_ratio == pytest.approx(1.0, abs=1e-12)
    assert res_wide.frobenius_energy_ratio == pytest.approx(1.0, abs=1e-12)
    # Frobenius norm preserved identically at step 0
    assert np.linalg.norm(res_wide.student_matrix, ord="fro") == pytest.approx(
        np.linalg.norm(teacher, ord="fro"), rel=1e-12
    )
    # Actual SVD of student_matrix matches reported student_singular_values and is full-rank
    s_actual = np.linalg.svd(res_wide.student_matrix, compute_uv=False)
    assert np.allclose(s_actual, res_wide.student_singular_values, rtol=1e-11, atol=1e-12)
    assert float(s_actual[-1]) > 0.0  # smooth non-dead tail!
    # Top-d_t singular subspace matches teacher U exactly
    u_s, _, _ = np.linalg.svd(res_wide.student_matrix, full_matrices=False)
    proj_overlap = np.linalg.svd(u.T @ u_s[:, :d_t], compute_uv=False)
    assert np.allclose(proj_overlap, 1.0, atol=1e-12)
    assert json.dumps(res_wide.to_json(), allow_nan=False)
    assert canonical_dumps(res_wide.to_json())

    # 2. Widening with mode="isometric_pad": exact Gram preservation S S^T == T T^T
    res_iso = spectral_initialize_student(
        teacher, target_dim=16, mode="isometric_pad", preserve_subspace=False, seed=3
    )
    assert res_iso.spectral_l2_distance == pytest.approx(0.0, abs=1e-13)
    assert np.allclose(
        res_iso.student_matrix @ res_iso.student_matrix.T,
        teacher @ teacher.T,
        atol=1e-11,
    )

    # 3. Narrowing (d_t=8 -> target_dim=4): exact Eckart-Young optimal truncation
    res_narrow = spectral_initialize_student(teacher, target_dim=4, preserve_subspace=True, seed=0)
    assert res_narrow.student_matrix.shape == (n, 4)
    expected_explained = float(np.sum(sig[:4] ** 2) / np.sum(sig**2))
    expected_spec_l2 = float(np.sqrt(np.sum(sig[4:] ** 2)))
    assert res_narrow.explained_energy_ratio == pytest.approx(expected_explained, rel=1e-12)
    assert res_narrow.spectral_l2_distance == pytest.approx(expected_spec_l2, rel=1e-12)
    assert np.allclose(res_narrow.student_singular_values, sig[:4], rtol=1e-12)
    assert json.dumps(res_narrow.to_json(), allow_nan=False)

    # 4. Equal width (d_t=8 -> target_dim=8)
    res_eq = spectral_initialize_student(teacher, target_dim=8, preserve_subspace=True)
    assert res_eq.spectral_l2_distance == 0.0
    assert res_eq.explained_energy_ratio == 1.0
    assert np.allclose(res_eq.student_matrix, teacher, atol=1e-12)

    # 5. Coordinate invariance under orthogonal basis change T -> T @ Q
    q_coord = _rand_orth(rng, d_t)
    res_rot_wide = spectral_initialize_student(
        teacher @ q_coord, target_dim=16, mode="eigen_spectrum", seed=0
    )
    assert np.allclose(
        res_rot_wide.student_singular_values, res_wide.student_singular_values, rtol=1e-12
    )
    assert res_rot_wide.spectral_l2_distance == pytest.approx(
        res_wide.spectral_l2_distance, rel=1e-12
    )
    assert res_rot_wide.explained_energy_ratio == pytest.approx(
        res_wide.explained_energy_ratio, rel=1e-12
    )

    # 6. Wide weight matrix (d_out=6 < d_t=12 -> target_dim=20) where r_extra == 0
    w_teacher = rng.normal(size=(6, 12))
    res_w = spectral_initialize_student(w_teacher, target_dim=20, preserve_subspace=True)
    assert res_w.student_matrix.shape == (6, 20)
    assert res_w.spectral_l2_distance == 0.0
    assert np.allclose(res_w.student_matrix[:, :12], w_teacher, atol=1e-12)

    # 7. Writable torch helper
    s_t = res_wide.to_torch(dtype=torch.float32, device="cpu")
    assert s_t.shape == (n, 16)
    assert s_t.dtype == torch.float32
    s_t[0, 0] += 1.0


@pytest.mark.parametrize("scale", [1e-100, 1e100, 1e-200, 1e200])
def test_spectral_initialize_student_extreme_scales_and_degenerate(scale: float) -> None:
    rng = np.random.default_rng(515)
    t_base = rng.normal(size=(16, 6))
    ref = spectral_initialize_student(t_base, target_dim=10, mode="eigen_spectrum", seed=4)
    scaled = spectral_initialize_student(
        t_base * scale, target_dim=10, mode="eigen_spectrum", seed=4
    )
    assert np.allclose(
        scaled.student_singular_values / scale, ref.student_singular_values, rtol=1e-11
    )
    assert scaled.explained_energy_ratio == pytest.approx(ref.explained_energy_ratio, rel=1e-11)
    assert scaled.frobenius_energy_ratio == pytest.approx(ref.frobenius_energy_ratio, rel=1e-11)
    assert json.dumps(scaled.to_json(), allow_nan=False)

    # Zero matrix and rank-1 matrix stay finite and JSON-safe
    res_zero = spectral_initialize_student(np.zeros((8, 4)), target_dim=8)
    assert res_zero.spectral_l2_distance == 0.0
    assert res_zero.explained_energy_ratio == 1.0
    assert json.dumps(res_zero.to_json(), allow_nan=False)

    t_r1 = np.outer(rng.normal(size=10), rng.normal(size=4))
    res_r1 = spectral_initialize_student(t_r1, target_dim=8)
    assert np.all(np.isfinite(res_r1.student_matrix))
    assert json.dumps(res_r1.to_json(), allow_nan=False)


# --------------------------------------------------------------------------- 4. Validation


def test_manifolds_strict_validation() -> None:
    with pytest.raises(XferError):
        build_concept_manifold("sphere", 8, 4)  # type: ignore[arg-type]
    with pytest.raises(XferError):
        build_concept_manifold("circle", 8, 1)  # dim < 2
    with pytest.raises(XferError):
        build_concept_manifold("helix", 8, 2)  # dim < 3
    with pytest.raises(XferError):
        build_concept_manifold("torus", 8, 3, periods=(2, 4))  # dim < 4
    with pytest.raises(XferError):
        build_concept_manifold("simplex", 6, 4)  # dim < K - 1
    with pytest.raises(XferError):
        build_concept_manifold("circle", True, 4)  # type: ignore[arg-type]

    etf = build_concept_manifold("simplex", 4, 3)
    with pytest.raises(XferError):
        project_to_concept_manifold(np.ones((4, 3)) * math.nan, etf)
    with pytest.raises(XferError):
        project_to_concept_manifold([[True, False, True], [False, True, False]], etf)
    with pytest.raises(XferError):
        project_to_concept_manifold(np.ones((5, 3)), etf)  # row mismatch
    with pytest.raises(XferError):
        project_to_concept_manifold(np.ones((4, 3)), etf, concept_indices=[0, 1, 2, 9])
    with pytest.raises(XferError):
        project_to_concept_manifold(np.ones((4, 3)), etf, mode="bad")  # type: ignore[arg-type]

    with pytest.raises(XferError):
        spectral_initialize_student([[1.0 + 2.0j, 0.0]], target_dim=4)
    with pytest.raises(XferError):
        spectral_initialize_student([[True, False]], target_dim=4)
    with pytest.raises(XferError):
        spectral_initialize_student(np.eye(3), target_dim=0)
    with pytest.raises(XferError):
        spectral_initialize_student(np.eye(3), target_dim=4, mode="bad")  # type: ignore[arg-type]


def test_manifolds_off_posix_and_zero_eager_torch() -> None:
    """AST and subprocess verification that manifolds.py never eagerly loads torch/store/fcntl."""
    manifolds_path = Path(__file__).resolve().parents[2] / "src" / "arah" / "xfer" / "manifolds.py"
    tree = ast.parse(manifolds_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in ("fcntl", "torch", "arah.store")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod not in ("fcntl", "torch", "arah.store")
            assert not mod.startswith(("torch.", "arah.store."))

    src_path = str(Path(__file__).resolve().parents[2] / "src")
    code = f"""
import sys, types
from pathlib import Path
src_root = Path({src_path!r})
sys.path.insert(0, str(src_root))
sys.modules["fcntl"] = None
sys.modules["torch"] = None
arah_pkg = types.ModuleType("arah")
arah_pkg.__path__ = [str(src_root / "arah")]
sys.modules["arah"] = arah_pkg

import json, numpy as np
from arah.xfer.manifolds import (
    build_concept_manifold,
    project_to_concept_manifold,
    spectral_initialize_student,
)
etf = build_concept_manifold("simplex", 5, 4)
proj = project_to_concept_manifold(etf.points, etf, mode="orthogonal")
init = spectral_initialize_student(etf.points, target_dim=8)
assert json.dumps(etf.to_json(), allow_nan=False)
assert json.dumps(proj.to_json(), allow_nan=False)
assert json.dumps(init.to_json(), allow_nan=False)
assert sys.modules.get("torch") is None
assert sys.modules.get("fcntl") is None
assert "arah.store" not in sys.modules
print("OK_PURE_MANIFOLDS")
"""
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK_PURE_MANIFOLDS"
