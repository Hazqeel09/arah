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
    assert res_orth.relative_distortion is not None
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
    assert res_iso.relative_distortion is not None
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
    assert res_idx.relative_distortion is not None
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


def test_project_to_concept_manifold_ridge_log_space_extreme_opposite_scales() -> None:
    """M3 regression: ridge log-space filter recovers exact O(1) P on 1e-200 -> 1e200."""
    rng = np.random.default_rng(3001)
    mf = build_concept_manifold("simplex", n_concepts=6, dim=5)
    x = rng.normal(size=(6, 5))

    # For X_c ~ 1e-200, T_c ~ 1e200, lam = 1.0:
    # P = (X_c^T X_c + I)^{-1} X_c^T T_c == X_c^T T_c (up to 1e-400) == x_c^T @ mf_c ~ O(1)!
    res = project_to_concept_manifold(x * 1e-200, mf.points * 1e200, mode="ridge", ridge_lam=1.0)
    x_c = x - np.mean(x, axis=0)
    t_c = mf.points - np.mean(mf.points, axis=0)
    expected_p = x_c.T @ t_c
    assert float(np.max(np.abs(res.projection_matrix))) > 1.0
    assert np.allclose(res.projection_matrix, expected_p, rtol=1e-12, atol=1e-12)
    assert np.all(np.isfinite(res.projected_representations))
    assert float(np.max(np.abs(res.projected_representations))) > 0.0
    assert np.allclose(
        res.projected_representations / 1e-200,
        x_c @ expected_p,
        rtol=1e-11,
        atol=1e-12,
    )
    assert json.dumps(res.to_json(), allow_nan=False)

    # Reverse extreme: X_c ~ 1e200, T_c ~ 1e-200 -> P underflows to 0 cleanly, projected recovers T!
    res_rev = project_to_concept_manifold(
        x * 1e200, mf.points * 1e-200, mode="ridge", ridge_lam=1.0
    )
    assert np.all(np.isfinite(res_rev.projection_matrix))
    assert np.allclose(res_rev.projected_representations / 1e-200, mf.points, rtol=1e-11)

    # Genuine overflow when ridge_lam=0.0 on 1e-200 -> 1e200 raises clean xfer.overflow
    with pytest.raises(XferError) as exc_ovf:
        project_to_concept_manifold(x * 1e-200, mf.points * 1e200, mode="ridge", ridge_lam=0.0)
    assert exc_ovf.value.code == "xfer.overflow"


def test_manifolds_to_torch_dtype_validation_and_meta_device() -> None:
    """M4 regression: reject non-floating dtypes and handle device='meta' cleanly."""
    mf = build_concept_manifold("simplex", n_concepts=5, dim=4)
    proj = project_to_concept_manifold(mf.points, mf, mode="orthogonal")
    init = spectral_initialize_student(mf.points, target_dim=6)

    for bad_dt in (torch.int32, torch.int64, torch.bool, torch.complex64, torch.complex128, "f32"):
        with pytest.raises(XferError) as e1:
            mf.to_torch(dtype=bad_dt)
        assert e1.value.code == "xfer.invalid"
        with pytest.raises(XferError) as e2:
            proj.to_torch(dtype=bad_dt)
        assert e2.value.code == "xfer.invalid"
        with pytest.raises(XferError) as e3:
            init.to_torch(dtype=bad_dt)
        assert e3.value.code == "xfer.invalid"

    # device="meta" succeeds cleanly (finiteness verified on CPU before meta transfer)
    t_mf_meta = mf.to_torch(dtype=torch.float32, device="meta")
    assert t_mf_meta.device.type == "meta"
    assert t_mf_meta.dtype == torch.float32
    assert tuple(t_mf_meta.shape) == (5, 4)

    t_proj_meta = proj.to_torch(dtype=torch.float32, device="meta")
    assert t_proj_meta["projection_matrix"].device.type == "meta"
    assert t_proj_meta["projection_matrix"].dtype == torch.float32

    t_init_meta = init.to_torch(device="meta")
    assert t_init_meta.device.type == "meta"
    assert t_init_meta.dtype == torch.float64

    # Cast overflow is caught on CPU even when target device="meta"
    mf_big = build_concept_manifold("circle", n_concepts=4, dim=2, radius=1e50)
    with pytest.raises(XferError) as e_meta_ovf:
        mf_big.to_torch(dtype=torch.float16, device="meta")
    assert e_meta_ovf.value.code == "xfer.overflow"

    # Invalid device raises clean XferError(code="xfer.invalid")
    with pytest.raises(XferError) as e_dev:
        mf.to_torch(device="notadevice")
    assert e_dev.value.code == "xfer.invalid"


def test_build_concept_manifold_extreme_overflow_zero_warnings() -> None:
    """L2 regression: extreme periods=1e-308 and radius=1.5e308 raise xfer.overflow, zero warns."""
    with pytest.raises(XferError) as e_hlx:
        build_concept_manifold("helix", n_concepts=6, dim=4, periods=1e-308)
    assert e_hlx.value.code == "xfer.overflow"

    with pytest.raises(XferError) as e_hlx2:
        build_concept_manifold("helix", n_concepts=100, dim=4, periods=1e-307)
    assert e_hlx2.value.code == "xfer.overflow"

    with pytest.raises(XferError) as e_tor:
        build_concept_manifold("torus", n_concepts=6, dim=4, periods=(1e-308, 3.0))
    assert e_tor.value.code == "xfer.overflow"

    with pytest.raises(XferError) as e_etf3:
        build_concept_manifold("simplex", n_concepts=3, dim=2, radius=1.5e308)
    assert e_etf3.value.code == "xfer.overflow"

    with pytest.raises(XferError) as e_etf4:
        build_concept_manifold("simplex", n_concepts=4, dim=3, radius=1.6e308)
    assert e_etf4.value.code == "xfer.overflow"

    # Finite simplex just under float64 max succeeds cleanly with zero warnings
    etf_ok = build_concept_manifold("simplex", n_concepts=4, dim=3, radius=1.5e308)
    assert np.all(np.isfinite(etf_ok.points))


def test_relative_gram_distortion_large_n_qr_machine_precision() -> None:
    """L3 regression: reduced QR gives ~1e-15 accuracy for N > 1024 exact orthogonal isometries."""
    from arah.xfer.geometry import _center_scaled
    from arah.xfer.manifolds import _relative_gram_distortion

    rng = np.random.default_rng(3002)
    n, d = 1500, 16
    x = rng.normal(size=(n, d)) + 2.0
    q = _rand_orth(rng, d)
    p = (x - np.mean(x, axis=0)) @ q - 1.5

    res_orth = project_to_concept_manifold(x, p, mode="orthogonal")
    assert res_orth.relative_distortion is not None
    assert res_orth.relative_distortion < 1e-13

    # Rectangular exact isometry d_x=12 -> d_p=20 for N=1500
    x12 = rng.normal(size=(n, 12))
    q_rect, _ = np.linalg.qr(rng.normal(size=(20, 12)))
    p20 = x12 @ q_rect.T
    xu, _, xs = _center_scaled(x12)
    pu, _, ps = _center_scaled(p20)
    dist_iso = _relative_gram_distortion(xu, xs, pu, ps)
    assert dist_iso is not None
    assert dist_iso < 1e-13

    # Non-isometric perturbation matches explicit Gram norm to machine precision
    p_pert = p20 + 0.05 * rng.normal(size=(n, 20))
    pu_p, _, ps_p = _center_scaled(p_pert)
    dist_qr = _relative_gram_distortion(xu, xs, pu_p, ps_p)
    assert dist_qr is not None
    xc = x12 - np.mean(x12, axis=0)
    pc = p_pert - np.mean(p_pert, axis=0)
    gx = xc @ xc.T
    gp = pc @ pc.T
    expected = float(np.linalg.norm(gp - gx, ord="fro") / np.linalg.norm(gx, ord="fro"))
    assert dist_qr == pytest.approx(expected, rel=1e-12, abs=1e-13)


def test_materialize_and_ridge_projection_subnormal_large_log_rest() -> None:
    """Round 2 regression: subnormal arr with log_rest > +700 succeeds without OverflowError."""
    from arah.xfer.manifolds import _materialize_from_log_scale

    # 1. Direct _materialize_from_log_scale: subnormal 2**-1068 scaled by 2**2085 -> exact 2**1017
    sub_arr = np.array([[0.0, 0.0], [0.0, math.ldexp(1.0, -1068)]], dtype=np.float64)
    mat = _materialize_from_log_scale(
        sub_arr,
        2085.0 * math.log(2.0),
        "ridge projection_matrix",
    )
    expected_p = math.ldexp(1.0, 1017)
    assert mat.shape == (2, 2)
    assert np.all(np.isfinite(mat))
    assert float(mat[1, 1]) == pytest.approx(expected_p, rel=1e-13)
    assert float(mat[0, 0]) == 0.0

    # 2. Full end-to-end project_to_concept_manifold(X2, T2, mode="ridge", ridge_lam=0.0):
    # subnormal s1 = 2**-1062, s0 = 2**-1022 with large t0 = 2**1023, a1 = 2**-45
    # -> p_unit_mat is subnormal (~2**-1067.5), log_rest ~ 736.5 > _LOG_MAX_F64,
    #    exact finite projection_matrix[1, 1] ~ a1 / s1 = 2**1017, relative_distortion=None.
    s0 = math.ldexp(1.0, -1022)
    s1 = math.ldexp(1.0, -1062)
    t0 = math.ldexp(1.0, 1023)
    a1 = math.ldexp(1.0, -45)
    x2 = np.array(
        [
            [s0, 0.0],
            [-s0, 0.0],
            [0.0, s1],
            [0.0, -s1],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    t2 = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, a1],
            [0.0, -a1],
            [t0, 0.0],
            [-t0, 0.0],
        ],
        dtype=np.float64,
    )

    res = project_to_concept_manifold(x2, t2, mode="ridge", ridge_lam=0.0)
    assert res.projection_matrix.shape == (2, 2)
    assert np.all(np.isfinite(res.projection_matrix))
    assert float(res.projection_matrix[0, 0]) == 0.0
    assert float(res.projection_matrix[0, 1]) == 0.0
    assert float(res.projection_matrix[1, 0]) == 0.0
    # Subnormal a1 / t0 = 2**-1068 retains ~6 bits of significand precision -> ~0.6% rel tol
    assert float(res.projection_matrix[1, 1]) == pytest.approx(expected_p, rel=1e-2)
    assert np.all(np.isfinite(res.projected_representations))
    expected_proj = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, a1],
            [0.0, -a1],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(res.projected_representations, expected_proj, rtol=1e-2, atol=0.0)
    assert np.all(np.isfinite(res.bias))
    assert np.all(res.bias == 0.0)
    assert res.pre_alignment_mse is None
    assert res.post_alignment_mse is None
    assert res.relative_distortion is None

    payload = res.to_json()
    assert payload["relative_distortion"] is None
    assert payload["pre_alignment_mse"] is None
    assert payload["post_alignment_mse"] is None
    assert json.dumps(payload, allow_nan=False)
    assert canonical_dumps(payload)
