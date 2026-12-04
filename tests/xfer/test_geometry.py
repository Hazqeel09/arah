"""Tests for arah.xfer.geometry and off-POSIX lazy exports of arah.xfer."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import arah.xfer as xfer
from arah._canonical import canonical_dumps
from arah.errors import XferError
from arah.xfer.geometry import GeometricCleanlinessReport, audit_geometric_cleanliness


def test_xfer_off_posix_lazy_import_and_exports() -> None:
    """Importing arah.xfer with fcntl blocked must not eagerly load store or xfer submodules."""
    src_path = str(Path(__file__).resolve().parents[2] / "src")
    code = (
        "import sys\n"
        f"sys.path.insert(0, {src_path!r})\n"
        "sys.modules['fcntl'] = None\n"
        "import arah.xfer as xfer\n"
        "forbidden = [\n"
        "    'arah.store', 'arah.store.repo',\n"
        "    'arah.xfer.geometry', 'arah.xfer.procrustes',\n"
        "    'arah.xfer.imprint', 'arah.xfer.rotate',\n"
        "]\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'eagerly loaded forbidden modules: {loaded}'\n"
        "assert xfer.__dir__() == list(xfer.__all__)\n"
        "assert set(dir(xfer)) == set(xfer.__all__)\n"
        "assert hasattr(xfer, 'audit_geometric_cleanliness')\n"
        "assert 'arah.xfer.geometry' in sys.modules\n"
        "assert 'arah.store' not in sys.modules\n"
        "assert sys.modules.get('fcntl') is None\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"


def test_xfer_ast_no_eager_store_fcntl_or_torch_in_pure_modules() -> None:
    """Verify AST-level off-POSIX and zero-torch hygiene across arah.xfer."""
    import ast

    xfer_dir = Path(__file__).resolve().parents[2] / "src" / "arah" / "xfer"
    pure_numpy_files = (
        "__init__.py",
        "dark_fold.py",
        "geometry.py",
        "manifolds.py",
        "procrustes.py",
        "rotate.py",
    )
    for filename in pure_numpy_files:
        tree = ast.parse((xfer_dir / filename).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("fcntl", "torch", "arah.store"), (
                        f"{filename} eagerly imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                forbidden = mod in ("fcntl", "torch", "arah.store") or mod.startswith(
                    ("torch.", "arah.store.")
                )
                assert not forbidden, f"{filename} eagerly imports from {mod}"

    # imprint.py must also never import fcntl or arah.store
    tree_imp = ast.parse((xfer_dir / "imprint.py").read_text(encoding="utf-8"))
    for node in tree_imp.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in ("fcntl", "arah.store")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod not in ("fcntl", "arah.store")
            assert not (mod.startswith("arah.store."))


def test_xfer_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError):
        _ = xfer.nonexistent_symbol_xyz


def test_xfer_all_lazy_exports_resolve_cleanly() -> None:
    assert xfer.__dir__() == list(xfer.__all__)
    assert xfer.__all__ == sorted(xfer.__all__, key=lambda s: (s[0].islower(), s))
    for name in xfer.__all__:
        obj = getattr(xfer, name)
        assert obj is not None


def test_participation_ratio_isotropic_vs_sink_collapse() -> None:
    rng = np.random.default_rng(101)
    # Construct exact isotropic centered cloud with 8 equal singular values -> PR == 8.0
    q, _ = np.linalg.qr(rng.normal(size=(32, 8)))
    q = q - np.mean(q, axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(q, full_matrices=False)
    x_iso = u @ vt  # all 8 singular values == 1.0
    rep_iso = audit_geometric_cleanliness(x_iso)
    assert isinstance(rep_iso, GeometricCleanlinessReport)
    assert rep_iso.participation_ratio == pytest.approx(8.0, rel=1e-10)
    assert rep_iso.donor_top1_variance_share == pytest.approx(1.0 / 8.0, rel=1e-10)
    assert rep_iso.sink_collapse_detected is False
    assert rep_iso.recommendation == "geometry_clean_for_procrustes_transfer"

    # Collapsed 1-D attention-sink needle: sigma_1 = 500, sigma_2..8 = 1
    sink_scales = np.array([500.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    x_sink = (u * sink_scales[None, :]) @ vt
    rep_sink = audit_geometric_cleanliness(x_sink)
    assert rep_sink.participation_ratio < 1.05
    assert rep_sink.donor_top1_variance_share > 0.999
    assert rep_sink.sink_collapse_detected is True
    assert rep_sink.recommendation == "use_whitened_procrustes_or_neutral_sink_prefix"

    # Recipient-side sink collapse also triggers sink_collapse_detected
    rep_rec_sink = audit_geometric_cleanliness(x_iso, x_sink)
    assert rep_rec_sink.sink_collapse_detected is True
    assert rep_rec_sink.recipient_participation_ratio is not None
    assert rep_rec_sink.recipient_participation_ratio < 1.05
    assert rep_rec_sink.recommendation == "use_whitened_procrustes_or_neutral_sink_prefix"


def test_entity_interference_orthogonal_and_collinear() -> None:
    # 4 centered rows forming 2 opposite pairs along orthogonal axes:
    # e1, -e1, e2, -e2 -> 4 off-diagonal entries of 1.0 and 8 zeros -> 4/12 = 1/3
    x_axes = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    rep_axes = audit_geometric_cleanliness(x_axes)
    assert rep_axes.entity_interference == pytest.approx(4.0 / 12.0, abs=1e-12)

    # Purely collinear centered entities -> |cos| = 1.0 for every i != j
    x_col = np.array([[1.0, 2.0], [2.0, 4.0], [-1.0, -2.0], [-2.0, -4.0]], dtype=np.float64)
    rep_col = audit_geometric_cleanliness(x_col)
    assert rep_col.entity_interference == pytest.approx(1.0, abs=1e-12)
    assert rep_col.sink_collapse_detected is True


def test_debiased_linear_cka_and_direct_transfer_decoupling() -> None:
    rng = np.random.default_rng(202)
    x = rng.normal(size=(24, 6))
    # 1. Exact identity -> CKA = 1.0, direct MSE = 0.0, NOT decoupled
    rep_same = audit_geometric_cleanliness(x, x.copy())
    assert rep_same.debiased_linear_cka == pytest.approx(1.0, abs=1e-12)
    assert rep_same.direct_unaligned_mse == pytest.approx(0.0, abs=1e-12)
    assert rep_same.cka_transfer_decoupled is False
    assert rep_same.recommendation == "geometry_clean_for_procrustes_transfer"

    # 2. Orthogonal negation Y = -X -> CKA = 1.0, direct unaligned MSE = 4.0 -> DECOUPLED!
    rep_neg = audit_geometric_cleanliness(x, -x)
    assert rep_neg.debiased_linear_cka == pytest.approx(1.0, abs=1e-12)
    assert rep_neg.direct_unaligned_mse == pytest.approx(4.0, abs=1e-12)
    assert rep_neg.cka_transfer_decoupled is True
    assert rep_neg.recommendation == "fit_orthogonal_procrustes_before_transfer"

    # 3. Cross-dimensional orthogonal embedding (d_donor=6 -> d_recipient=10)
    q_rect, _ = np.linalg.qr(rng.normal(size=(10, 6)))
    y_rect = x @ q_rect.T
    rep_rect = audit_geometric_cleanliness(x, y_rect)
    assert rep_rect.debiased_linear_cka == pytest.approx(1.0, abs=1e-12)
    assert rep_rect.direct_unaligned_mse is None
    assert rep_rect.cka_transfer_decoupled is True

    # 4. High-dimensional independent clouds (d >> N): debiased CKA near 0 (unlike biased CKA)
    x_hi = rng.normal(size=(20, 200))
    y_hi = rng.normal(size=(20, 200))
    rep_indep = audit_geometric_cleanliness(x_hi, y_hi)
    assert rep_indep.debiased_linear_cka is not None
    assert abs(rep_indep.debiased_linear_cka) < 0.25
    assert rep_indep.cka_transfer_decoupled is False

    # 5. Small N=3 fallback
    rep_n3 = audit_geometric_cleanliness(x[:3], -x[:3])
    assert rep_n3.debiased_linear_cka == pytest.approx(1.0, abs=1e-12)
    assert rep_n3.cka_transfer_decoupled is True


def test_mlp_neuron_selectivity_sparse_vs_dense() -> None:
    rng = np.random.default_rng(303)
    n, d, d_ff = 40, 8, 12
    x = rng.normal(size=(n, d))

    # Sparse selective MLP keys: each neuron spikes on 1 distinct sample
    k_sparse = np.zeros((n, d_ff), dtype=np.float64)
    for j in range(d_ff):
        k_sparse[j, j] = 10.0

    # Dense uniform-like Gaussian MLP keys
    k_dense = rng.normal(size=(n, d_ff))

    rep_sparse = audit_geometric_cleanliness(x, mlp_keys=k_sparse)
    rep_dense = audit_geometric_cleanliness(x, mlp_keys=k_dense)

    assert rep_sparse.mlp_neuron_peak_to_rms_mean is not None
    assert rep_dense.mlp_neuron_peak_to_rms_mean is not None
    assert rep_sparse.mlp_top5pct_energy_concentration is not None
    assert rep_dense.mlp_top5pct_energy_concentration is not None
    assert rep_sparse.mlp_neuron_peak_to_rms_mean > rep_dense.mlp_neuron_peak_to_rms_mean * 2.0
    assert rep_sparse.mlp_top5pct_energy_concentration > 0.95
    assert rep_dense.mlp_top5pct_energy_concentration < 0.50

    # Zero MLP keys return exact 0.0 without NaN
    rep_zero_k = audit_geometric_cleanliness(x, mlp_keys=np.zeros((n, d_ff)))
    assert rep_zero_k.mlp_neuron_peak_to_rms_mean == 0.0
    assert rep_zero_k.mlp_top5pct_energy_concentration == 0.0


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e308])
def test_geometry_extreme_scales_and_json_roundtrip(scale: float) -> None:
    rng = np.random.default_rng(404)
    # Keep unit-scale coordinates inside [-0.5, 0.5] so x * 1e308 stays finite (< 1.797e308)
    x = np.clip(rng.normal(scale=0.15, size=(16, 6)), -0.5, 0.5)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    y = x @ q
    k = np.clip(rng.normal(scale=0.15, size=(16, 10)), -0.5, 0.5)

    ref = audit_geometric_cleanliness(x, y, mlp_keys=k)
    scaled = audit_geometric_cleanliness(x * scale, y * scale, mlp_keys=k * scale)

    assert scaled.participation_ratio == pytest.approx(ref.participation_ratio, rel=1e-11)
    assert scaled.entity_interference == pytest.approx(ref.entity_interference, rel=1e-11)
    assert scaled.debiased_linear_cka == pytest.approx(ref.debiased_linear_cka, rel=1e-11)
    assert scaled.direct_unaligned_mse == pytest.approx(ref.direct_unaligned_mse, rel=1e-11)
    assert scaled.mlp_neuron_peak_to_rms_mean == pytest.approx(
        ref.mlp_neuron_peak_to_rms_mean, rel=1e-11
    )
    assert scaled.mlp_top5pct_energy_concentration == pytest.approx(
        ref.mlp_top5pct_energy_concentration, rel=1e-11
    )

    payload = scaled.to_json()
    text = json.dumps(payload, allow_nan=False)
    assert text
    assert canonical_dumps(payload)


def test_geometry_accepts_torch_tensors_without_mutation() -> None:
    x_t = torch.randn(12, 5, dtype=torch.float64)
    y_t = -x_t.clone()
    x_snap = x_t.clone()
    rep = audit_geometric_cleanliness(x_t, y_t)
    assert torch.equal(x_t, x_snap)
    assert rep.debiased_linear_cka == pytest.approx(1.0, abs=1e-12)
    assert rep.cka_transfer_decoupled is True


def test_geometry_strict_validation() -> None:
    valid = np.ones((4, 3), dtype=np.float64)

    # Constant states -> PR = 0.0, sink detected
    rep_const = audit_geometric_cleanliness(valid)
    assert rep_const.participation_ratio == 0.0
    assert rep_const.sink_collapse_detected is True

    bad_inputs: list[object] = [
        True,
        [[True, False], [False, True]],
        np.array([[np.bool_(True), np.bool_(False)], [np.bool_(False), np.bool_(True)]]),
        [[math.nan, 1.0], [2.0, 3.0]],
        [[math.inf, 1.0], [2.0, 3.0]],
        [[1.0 + 2.0j, 0.0], [0.0, 1.0]],
        [[10**400, 1.0], [2.0, 3.0]],
        [],
        np.array(3.0),  # 0-D
        [1.0, 2.0, 3.0],  # 1-D
        [[1.0, 2.0]],  # only 1 sample
        "not-an-array",
    ]
    for bad in bad_inputs:
        with pytest.raises(XferError) as exc_info:
            audit_geometric_cleanliness(bad)
        assert exc_info.value.code is not None
        assert exc_info.value.code.startswith("xfer.")

    # Row mismatch with recipient_states or mlp_keys
    with pytest.raises(XferError) as exc_r:
        audit_geometric_cleanliness(valid, np.ones((5, 3)))
    assert exc_r.value.code == "xfer.shape_mismatch"

    with pytest.raises(XferError) as exc_k:
        audit_geometric_cleanliness(valid, mlp_keys=np.ones((5, 3)))
    assert exc_k.value.code == "xfer.shape_mismatch"

    # Invalid thresholds
    with pytest.raises(XferError):
        audit_geometric_cleanliness(valid, sink_pr_threshold=0.0)
    with pytest.raises(XferError):
        audit_geometric_cleanliness(valid, sink_pr_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(XferError):
        audit_geometric_cleanliness(valid, cka_high_threshold=1.5)


def test_geometry_mixed_scale_row_and_column_no_underflow() -> None:
    # 1. Mixed O(1) and 1e-200 rows: e1, -e1, 1e-200*e2, -1e-200*e2 -> exact interference == 4/12
    x_mixed = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1e-200, 0.0],
            [0.0, -1e-200, 0.0],
        ],
        dtype=np.float64,
    )
    rep_rows = audit_geometric_cleanliness(x_mixed)
    assert rep_rows.entity_interference == pytest.approx(4.0 / 12.0, abs=1e-12)

    # 2. Mixed O(1) uniform column + 1e-200 highly selective spike column
    n = 20
    col_uniform = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n)], dtype=np.float64)
    col_spike = np.zeros(n, dtype=np.float64)
    col_spike[0] = 1.0
    # Centering col_spike leaves peak = (n-1)/n and remaining n-1 entries = -1/n:
    # exact centered peak/rms = sqrt(n - 1)
    k_unit_ref = np.column_stack([col_uniform, col_spike])
    k_mixed = np.column_stack([col_uniform, col_spike * 1e-200])

    x_dummy = np.eye(n, 4, dtype=np.float64)
    rep_ref = audit_geometric_cleanliness(x_dummy, mlp_keys=k_unit_ref)
    rep_mix = audit_geometric_cleanliness(x_dummy, mlp_keys=k_mixed)

    assert rep_ref.mlp_neuron_peak_to_rms_max == pytest.approx(math.sqrt(n - 1), rel=1e-12)
    assert rep_mix.mlp_neuron_peak_to_rms_max == pytest.approx(
        rep_ref.mlp_neuron_peak_to_rms_max, rel=1e-12
    )
    assert rep_mix.mlp_neuron_peak_to_rms_mean == pytest.approx(
        rep_ref.mlp_neuron_peak_to_rms_mean, rel=1e-12
    )
    assert rep_mix.mlp_top5pct_energy_concentration == pytest.approx(
        rep_ref.mlp_top5pct_energy_concentration, rel=1e-12
    )


def test_welch_coherence_bound_and_donoho_elad_wall() -> None:
    # 1. Orthogonal dictionary (M == d): mu_W == 0, mu == 0, Donoho-Elad ceiling is None (no wall)
    rep_orth = audit_geometric_cleanliness(np.eye(8, dtype=np.float64))
    assert rep_orth.welch_coherence_bound == 0.0
    assert rep_orth.empirical_mutual_coherence == 0.0
    assert rep_orth.welch_excess == 0.0
    assert rep_orth.donoho_elad_max_sparsity is None
    assert rep_orth.overcomplete_ratio == pytest.approx(1.0)
    payload_orth = rep_orth.to_json()
    assert payload_orth["donoho_elad_max_sparsity"] is None
    assert json.dumps(payload_orth, allow_nan=False)

    # 2. Exact Welch regular simplex ETF (M = 6 vectors in R^5 -> mu_W = mu = 1/5 = 0.2)
    from arah.xfer.manifolds import build_concept_manifold

    etf = build_concept_manifold("simplex", n_concepts=6, dim=5)
    rep_etf = audit_geometric_cleanliness(etf.points)
    expected_welch = math.sqrt((6 - 5) / (5 * 5))  # 0.2
    assert rep_etf.welch_coherence_bound == pytest.approx(expected_welch, abs=1e-14)
    assert rep_etf.empirical_mutual_coherence == pytest.approx(expected_welch, abs=1e-14)
    assert rep_etf.welch_excess < 1e-14
    # 0.5 * (1 + 1 / 0.2) = 3.0 -> ceiling 3
    assert rep_etf.donoho_elad_max_sparsity == 3
    assert rep_etf.overcomplete_ratio == pytest.approx(6.0 / 5.0)
    assert json.dumps(rep_etf.to_json(), allow_nan=False)

    # 3. Collinear dictionary -> mu = 1.0, Donoho-Elad = 1
    x_col = np.array([[1.0, 2.0], [2.0, 4.0], [-3.0, -6.0]], dtype=np.float64)
    rep_col = audit_geometric_cleanliness(x_col)
    assert rep_col.empirical_mutual_coherence == pytest.approx(1.0, abs=1e-14)
    assert rep_col.donoho_elad_max_sparsity == 1
    assert rep_col.welch_coherence_bound == pytest.approx(math.sqrt(1.0 / 4.0), abs=1e-14)
    assert rep_col.welch_excess == pytest.approx(0.5, abs=1e-14)

    # 4. Zero vectors handled gracefully (all-zero & partial-zero)
    rep_zero = audit_geometric_cleanliness(np.zeros((5, 3), dtype=np.float64))
    assert rep_zero.empirical_mutual_coherence == 0.0
    assert rep_zero.donoho_elad_max_sparsity is None
    assert rep_zero.welch_excess == 0.0
    assert json.dumps(rep_zero.to_json(), allow_nan=False)

    x_partial_zero = np.array(
        [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
        dtype=np.float64,
    )
    rep_pz = audit_geometric_cleanliness(x_partial_zero)
    assert rep_pz.empirical_mutual_coherence == 0.0
    assert rep_pz.donoho_elad_max_sparsity is None

    # 5. Large M > 1024 block-computed coherence matches exact value and obeys Welch bound
    rng = np.random.default_rng(707)
    x_large = rng.normal(size=(1100, 16))
    rep_large = audit_geometric_cleanliness(x_large)
    expected_w_large = math.sqrt((1100 - 16) / (16 * 1099))
    assert rep_large.welch_coherence_bound == pytest.approx(expected_w_large, abs=1e-14)
    assert rep_large.empirical_mutual_coherence >= rep_large.welch_coherence_bound - 1e-12
    assert rep_large.welch_excess == pytest.approx(
        max(0.0, rep_large.empirical_mutual_coherence - rep_large.welch_coherence_bound),
        abs=1e-14,
    )
    assert rep_large.donoho_elad_max_sparsity is not None
    assert rep_large.donoho_elad_max_sparsity == math.floor(
        0.5 * (1.0 + 1.0 / rep_large.empirical_mutual_coherence)
    )
    assert rep_large.overcomplete_ratio == pytest.approx(1100.0 / 16.0)

    # 6. Scale invariance across 1e-200 and 1e200
    for sc in (1e-200, 1e200):
        rep_sc = audit_geometric_cleanliness(etf.points * sc)
        assert rep_sc.empirical_mutual_coherence == pytest.approx(
            rep_etf.empirical_mutual_coherence, rel=1e-12
        )
        assert rep_sc.welch_coherence_bound == pytest.approx(
            rep_etf.welch_coherence_bound, rel=1e-12
        )
        assert rep_sc.donoho_elad_max_sparsity == rep_etf.donoho_elad_max_sparsity
        assert json.dumps(rep_sc.to_json(), allow_nan=False)


def test_donoho_elad_tight_ulp_guard_boundaries() -> None:
    """M2 regression: tight few-ULP guard below 1e10 prevents false ceil rounding."""
    from arah.xfer.geometry import _F64_EPS, _donoho_elad_max_sparsity

    # 1. Above 1e10: strictly exact floor (no false rounding from 1e-12 relative tol)
    mu_huge = 1.0 / (2.0 * (10**12) + 0.4)
    assert _donoho_elad_max_sparsity(mu_huge) == 10**12

    # 2. Strictly above 1/3 by 1e-13 (> few ULPs): ceiling < 2 -> floor is 1, NOT 2
    assert _donoho_elad_max_sparsity(1.0 / 3.0 + 1e-13) == 1

    # 3. Exact simplex ETF mu = 1 / (2k - 1) with few-ULP noise still rounds cleanly to k
    for k in (2, 3, 5, 10, 50):
        mu_exact = 1.0 / float(2 * k - 1)
        assert _donoho_elad_max_sparsity(mu_exact) == k
        assert _donoho_elad_max_sparsity(mu_exact * (1.0 + 2.0 * _F64_EPS)) == k
        assert _donoho_elad_max_sparsity(mu_exact * (1.0 - 2.0 * _F64_EPS)) == k


def test_debiased_linear_cka_small_n_high_dim_gram_path() -> None:
    """L1 regression: N < 4 with N < d uses n x n Gram path without allocating d x d matrices."""
    from arah.xfer.procrustes import fit_trajectory_maps

    rng = np.random.default_rng(1111)
    for n in (2, 3):
        x = rng.normal(size=(n, 2048))
        rep_neg = audit_geometric_cleanliness(x, -x)
        assert rep_neg.debiased_linear_cka == pytest.approx(1.0, abs=1e-12)
        assert rep_neg.cka_transfer_decoupled is True

        # Rectangular high-dim pair (N=n, d_x=2) vs (N=n, d_y=2048)
        x_low = rng.normal(size=(n, 2))
        q_emb, _ = np.linalg.qr(rng.normal(size=(2048, 2)))
        y_hi = x_low @ q_emb.T
        rep_rect = audit_geometric_cleanliness(x_low, y_hi)
        assert rep_rect.debiased_linear_cka == pytest.approx(1.0, abs=1e-12)

    # End-to-end subspace trajectory map with N=3, d=2048, subspace_dim=2 stays fast & exact
    x3 = rng.normal(size=(3, 2048))
    traj = fit_trajectory_maps([x3], [-x3], subspace_dim=2, auto_whiten_on_sink=False)
    assert traj.entries[0].geometry_report.debiased_linear_cka == pytest.approx(1.0, abs=1e-12)
    assert traj.entries[0].procrustes_map.fit_r2 == pytest.approx(1.0, abs=1e-12)


def test_safe_matmul_and_canonical_probe_subnormal_large_log_rest() -> None:
    """Round 2 regression: subnormal product with log_rest > +700 avoids math.exp overflow."""
    from arah.xfer.geometry import _safe_matmul
    from arah.xfer.procrustes import SharedCanonicalProbe, fit_procrustes_map

    s = math.ldexp(1.0, 1023)
    t = math.ldexp(1.0, 508)
    a = np.array([[s, 0.0, t]], dtype=np.float64)
    b = np.array([[0.0, 0.0], [s, 0.0], [t, 0.0]], dtype=np.float64)
    expected = np.array([[math.ldexp(1.0, 1016), 0.0]], dtype=np.float64)

    # (a / sa) @ (b / sb) has subnormal max 2**-1030, so sp clamps at 2**-1022
    # and log_rest = log(2**1024) > _LOG_MAX_F64 even though exact product is finite 2**1016.
    out = _safe_matmul(a, b)
    assert out.shape == (1, 2)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, expected, rtol=1e-12, atol=0.0)
    assert float(out[0, 1]) == 0.0

    # End-to-end SharedCanonicalProbe.predict_logits_canonical exercises _safe_matmul cleanly.
    pm = fit_procrustes_map(np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64))
    probe = SharedCanonicalProbe(
        source_name="src",
        method="rlda",
        canonical_dim=3,
        classes=(0, 1),
        weights=b,
        bias=np.zeros(2, dtype=np.float64),
        source_train_accuracy=1.0,
        source_train_auroc=1.0,
        n_source_samples=3,
        canonical_maps={"src": pm},
    )
    logits = probe.predict_logits_canonical(a)
    assert logits.shape == (1, 2)
    assert np.all(np.isfinite(logits))
    assert np.allclose(logits, expected, rtol=1e-12, atol=0.0)
    assert float(logits[0, 1]) == 0.0
    assert int(probe.predict_canonical(a)[0]) == 0
    assert json.dumps(probe.to_json(), allow_nan=False)


def test_audit_compressed_sensing_nsp_orthogonal_etf_and_boundaries() -> None:
    """Verify exact Welch bound, Donoho-Elad NSP sufficiency, and tight boundaries."""
    from arah.xfer.geometry import NSPCertificate, audit_compressed_sensing_nsp

    # 1. Orthogonal dictionary I_6: mu == 0, welch == 0, NSP certified for every k=1..6
    eye = np.eye(6, dtype=np.float64)
    cert_orth = audit_compressed_sensing_nsp(eye, sparsity_k=6)
    assert isinstance(cert_orth, NSPCertificate)
    assert cert_orth.mutual_coherence == 0.0
    assert cert_orth.welch_bound == 0.0
    assert cert_orth.welch_bound_holds is True
    assert cert_orth.welch_ratio is None
    assert cert_orth.nsp_lhs == 0.0
    assert cert_orth.nsp_margin == 1.0
    assert cert_orth.nsp_certified is True
    assert cert_orth.max_certified_sparsity_k == 6
    assert cert_orth.zero_column_count == 0
    assert cert_orth.theoretical_tail_contraction == 0.0
    assert json.dumps(cert_orth.to_json(), allow_nan=False)
    assert cert_orth.digest == cert_orth.canonical_digest()

    # 2. Exact Mercedes-Benz 2x3 Welch ETF: mu == 0.5 == sqrt((3-2)/(2*2))
    angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0])
    etf_2x3 = np.vstack([np.cos(angles), np.sin(angles)])
    c1 = audit_compressed_sensing_nsp(etf_2x3, sparsity_k=1)
    assert c1.mutual_coherence == pytest.approx(0.5, abs=1e-12)
    assert c1.welch_bound == pytest.approx(0.5, abs=1e-12)
    assert c1.welch_bound_holds is True
    assert c1.welch_ratio == pytest.approx(1.0, abs=1e-12)
    assert c1.nsp_certified is True
    assert c1.max_certified_sparsity_k == 1

    c2 = audit_compressed_sensing_nsp(etf_2x3, sparsity_k=2)
    assert c2.nsp_lhs == pytest.approx(1.5, abs=1e-12)
    assert c2.nsp_certified is False
    assert c2.max_certified_sparsity_k == 1

    # 3. Exact 3x4 regular simplex ETF: mu == 1/3 == sqrt((4-3)/(3*3))
    # At k = 2, mu * (2k - 1) = (1/3) * 3 = 1.0 (tight boundary: NOT strictly < 1!)
    etf_3x4 = np.array(
        [
            [1.0, -1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    )
    c_etf_k1 = audit_compressed_sensing_nsp(etf_3x4, sparsity_k=1)
    c_etf_k2 = audit_compressed_sensing_nsp(etf_3x4, sparsity_k=2)
    assert c_etf_k1.mutual_coherence == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert c_etf_k1.welch_bound == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert c_etf_k1.welch_ratio == pytest.approx(1.0, abs=1e-12)
    assert c_etf_k1.nsp_certified is True
    assert c_etf_k2.nsp_certified is False
    assert c_etf_k2.max_certified_sparsity_k == 1

    # 4. Tight NSP boundary: two vectors in R^2 with inner product 1/3 - 1e-6 vs 1/3 + 1e-6
    for eps_sign, expect_cert, expect_max_k in ((-1e-6, True, 2), (1e-6, False, 1)):
        mu_t = 1.0 / 3.0 + eps_sign
        d_mat = np.array([[1.0, mu_t], [0.0, math.sqrt(1.0 - mu_t * mu_t)]], dtype=np.float64)
        c_b = audit_compressed_sensing_nsp(d_mat, sparsity_k=2)
        assert c_b.nsp_certified is expect_cert
        assert c_b.max_certified_sparsity_k == expect_max_k

    # 5. Near-threshold coherence consistency: nsp_certified == (zero_cols == 0 and k <= max_k)
    # 3-column dictionary with exact mutual coherence mu_t forces the max_k floor/decrement path
    for mu_t, k_check, expect_max_k, expect_cert in (
        (1.0 / 3.0 - 1e-13, 2, 2, True),
        (1.0 / 3.0 - 1e-13, 3, 2, False),
        (1.0 - 1e-13, 1, 1, True),
        (1.0 - 1e-13, 2, 1, False),
        (1.0 / 3.0, 2, 1, False),
        (1.0 / 3.0, 1, 1, True),
    ):
        d3 = np.array(
            [
                [1.0, mu_t, 0.0],
                [0.0, math.sqrt(1.0 - mu_t * mu_t), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        c_near = audit_compressed_sensing_nsp(d3, sparsity_k=k_check)
        assert c_near.max_certified_sparsity_k == expect_max_k
        assert c_near.nsp_certified is expect_cert
        assert c_near.nsp_certified == (
            c_near.zero_column_count == 0 and k_check <= c_near.max_certified_sparsity_k
        )


def test_audit_compressed_sensing_nsp_scales_zero_cols_tail_and_errors() -> None:
    """Verify extreme scales, zero columns, non-dyadic 0.1, tail contraction, and errors."""
    from arah.xfer.geometry import audit_compressed_sensing_nsp

    # Extreme mixed column scales including subnormals and 1e250 (zero RuntimeWarnings)
    etf_3x4 = np.array(
        [
            [1.0, -1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    )
    scales = np.array([1e-250, 1e250, 5e-324, 1e200], dtype=np.float64)
    # Use a normal scale for column 2 alongside 1e-250 and 1e250 so direction is preserved
    scales[2] = 1e-300
    scaled_etf = etf_3x4 * scales[None, :]
    c_sc = audit_compressed_sensing_nsp(scaled_etf, sparsity_k=1)
    assert c_sc.mutual_coherence == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert c_sc.nsp_certified is True
    assert c_sc.zero_column_count == 0
    assert json.dumps(c_sc.to_json(), allow_nan=False)

    # Subnormal-only orthogonal columns (smallest float64 subnormal 5e-324)
    sub_eye = np.eye(3, dtype=np.float64) * 5e-324
    c_sub = audit_compressed_sensing_nsp(sub_eye, sparsity_k=2)
    assert c_sub.mutual_coherence == 0.0
    assert c_sub.nsp_certified is True
    assert c_sub.max_certified_sparsity_k == 3

    # Zero column -> nsp_certified=False, welch_bound_holds=False, max_certified_sparsity_k=0
    with_zero = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    c_z = audit_compressed_sensing_nsp(with_zero, sparsity_k=1)
    assert c_z.zero_column_count == 1
    assert c_z.nsp_certified is False
    assert c_z.welch_bound_holds is False
    assert c_z.max_certified_sparsity_k == 0

    # Constant non-dyadic 0.1 matrix -> identical columns -> mu == 1.0, not certified
    const_01 = np.full((4, 5), 0.1, dtype=np.float64)
    c_const = audit_compressed_sensing_nsp(const_01, sparsity_k=1)
    assert c_const.mutual_coherence == pytest.approx(1.0, abs=1e-12)
    assert c_const.nsp_certified is False
    assert c_const.max_certified_sparsity_k == 0

    # Top-k discarded tail contraction (1 - k/n) on uniform, sparse, zero, and extreme-scale batches
    eye8 = np.eye(8, dtype=np.float64)
    # Uniform energy achieves exact upper bound 1 - 2/8 = 0.75
    c_unif = audit_compressed_sensing_nsp(eye8, sparsity_k=2, signal=np.ones(8) * 1e200)
    assert c_unif.theoretical_tail_contraction == pytest.approx(0.75, abs=1e-12)
    assert c_unif.empirical_tail_ratio == pytest.approx(0.75, abs=1e-12)
    assert c_unif.tail_contraction_verified is True

    # 2-sparse signal has 0 discarded tail energy
    sparse_sig = np.array([1e-200, 0.0, -3e-200, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c_sp = audit_compressed_sensing_nsp(eye8, sparsity_k=2, signal=sparse_sig)
    assert c_sp.empirical_tail_ratio == 0.0
    assert c_sp.tail_contraction_verified is True

    # Batch 2-D signal + zero row
    rng = np.random.default_rng(7)
    batch = np.vstack([np.zeros((1, 8)), rng.normal(size=(16, 8)) * 1e-200])
    c_batch = audit_compressed_sensing_nsp(eye8, sparsity_k=3, signal=batch)
    assert c_batch.theoretical_tail_contraction == pytest.approx(5.0 / 8.0, abs=1e-12)
    assert c_batch.empirical_tail_ratio is not None
    assert c_batch.empirical_tail_ratio <= 5.0 / 8.0 + 1e-12
    assert c_batch.tail_contraction_verified is True

    # Blockwise coherence path (n > 1024) matches exact direct coherence & Welch bound
    rng_blk = np.random.default_rng(19)
    wide = rng_blk.normal(size=(4, 1050))
    wide[:, 777] = wide[:, 13] * 1e200  # planted exact duplicate pair (13, 777) at huge scale
    c_wide = audit_compressed_sensing_nsp(wide, sparsity_k=1)
    assert c_wide.mutual_coherence == pytest.approx(1.0, abs=1e-12)
    assert c_wide.max_coherence_pair == (13, 777)
    assert c_wide.welch_bound_holds is True
    assert c_wide.nsp_certified is False

    # Invalid inputs rejected with XferError
    with pytest.raises(XferError):
        audit_compressed_sensing_nsp(np.ones((3, 1)), sparsity_k=1)
    with pytest.raises(XferError):
        audit_compressed_sensing_nsp(eye8, sparsity_k=0)
    with pytest.raises(XferError):
        audit_compressed_sensing_nsp(eye8, sparsity_k=9)
    with pytest.raises(XferError):
        audit_compressed_sensing_nsp(np.array([[1.0, float("nan")], [0.0, 1.0]]), sparsity_k=1)
    with pytest.raises(XferError) as exc_sm:
        audit_compressed_sensing_nsp(eye8, sparsity_k=2, signal=np.ones(5))
    assert exc_sm.value.code == "xfer.shape_mismatch"
