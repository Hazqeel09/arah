"""Tests for arah.xfer.rotate: Exact RMSNorm Orthogonal Gauge Rotation (XFER.3)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from arah._canonical import canonical_dumps
from arah.errors import XferError
from arah.xfer.rotate import ResidualRotationResult, rotate_residual_block


def _rand_orth(rng: np.random.Generator, d: int, *, det_sign: int = 1) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    if np.linalg.det(q) * det_sign < 0:
        q[:, 0] = -q[:, 0]
    return q


@pytest.mark.parametrize("activation", ["silu", "relu", "tanh", "identity"])
@pytest.mark.parametrize("det_sign", [1, -1])
def test_rotate_residual_block_exact_equivalence(activation: str, det_sign: int) -> None:
    rng = np.random.default_rng(700)
    d_model, d_hid = 8, 16
    w_in = rng.normal(scale=0.5, size=(d_hid, d_model))
    w_out = rng.normal(scale=0.5, size=(d_model, d_hid))
    q = _rand_orth(rng, d_model, det_sign=det_sign)
    probes = rng.normal(size=(12, d_model))

    w_in_orig = w_in.copy()
    w_out_orig = w_out.copy()
    q_orig = q.copy()

    res = rotate_residual_block(
        w_in,
        w_out,
        q,
        eps=1e-6,
        verify_probes=probes,
        activation=activation,  # type: ignore[arg-type]
    )

    assert isinstance(res, ResidualRotationResult)
    assert np.array_equal(w_in, w_in_orig)
    assert np.array_equal(w_out, w_out_orig)
    assert np.array_equal(q, q_orig)
    assert res.orthogonality_defect < 1e-13
    assert res.probes_verified is True
    assert res.n_probes == 12
    assert res.max_probe_abs_error is not None
    assert res.max_probe_abs_error < 1e-12
    assert res.max_probe_rel_error is not None
    assert res.max_probe_rel_error < 1e-12
    expected_note = (
        "baked-tensor-is-model-local; export recipe-with-refittable-slots for cross-model transfer"
    )
    assert res.portability_note == expected_note
    assert np.allclose(res.w_in_rotated, w_in @ q.T, atol=1e-13)
    assert np.allclose(res.w_out_rotated, q @ w_out, atol=1e-13)

    # Read-only rotated outputs
    with pytest.raises(ValueError, match="read-only"):
        res.w_in_rotated[0, 0] = 0.0

    payload = res.to_json()
    assert json.dumps(payload, allow_nan=False)
    assert canonical_dumps(payload)


def test_rotate_residual_block_with_rmsnorm_weight_and_custom_activation() -> None:
    rng = np.random.default_rng(701)
    d_model, d_hid = 6, 10
    w_in = rng.normal(size=(d_hid, d_model))
    w_out = rng.normal(size=(d_model, d_hid))
    q = _rand_orth(rng, d_model)
    gain = rng.uniform(0.5, 2.0, size=(d_model,))
    probes = rng.normal(size=(8, d_model))

    res = rotate_residual_block(
        w_in,
        w_out,
        q,
        eps=1e-6,
        verify_probes=probes,
        rmsnorm_weight=gain,
        activation=lambda z: np.sin(z) + 0.5 * z,
    )
    assert res.probes_verified is True
    assert res.max_probe_abs_error is not None
    assert res.max_probe_abs_error < 1e-12


def test_rotate_residual_block_refuses_non_orthogonal_q() -> None:
    rng = np.random.default_rng(702)
    w_in = rng.normal(size=(6, 4))
    w_out = rng.normal(size=(4, 6))

    bad_qs = [
        2.0 * np.eye(4),  # scaled
        np.eye(4) + 1e-2 * np.ones((4, 4)),  # shear/perturbation > 1e-4
        np.zeros((4, 4)),  # zero matrix
        np.diag([1.0, 1.0, 1.0, 0.0]),  # rank-deficient
    ]
    for q_bad in bad_qs:
        with pytest.raises(XferError) as exc_info:
            rotate_residual_block(w_in, w_out, q_bad)
        assert exc_info.value.code == "xfer.non_orthogonal"


@pytest.mark.parametrize("probe_scale", [1e200, 1e-200, 1e308])
def test_rotate_residual_block_extreme_probe_scales(probe_scale: float) -> None:
    rng = np.random.default_rng(703)
    d_model, d_hid = 5, 7
    w_in = rng.normal(scale=0.3, size=(d_hid, d_model))
    w_out = rng.normal(scale=0.3, size=(d_model, d_hid))
    q = _rand_orth(rng, d_model)
    probes = np.clip(rng.normal(scale=0.15, size=(6, d_model)), -0.5, 0.5) * probe_scale

    res = rotate_residual_block(w_in, w_out, q, eps=1e-6, verify_probes=probes, activation="silu")
    assert res.probes_verified is True
    assert res.max_probe_rel_error is not None
    assert res.max_probe_rel_error < 1e-12
    assert json.dumps(res.to_json(), allow_nan=False)

    # verify_probes=None path also succeeds cleanly
    res_no_probes = rotate_residual_block(w_in, w_out, q, verify_probes=None)
    assert res_no_probes.probes_verified is None
    assert res_no_probes.n_probes == 0
    assert json.dumps(res_no_probes.to_json(), allow_nan=False)


def test_rotate_residual_block_torch_inputs_and_strict_validation() -> None:
    w_in = torch.randn(6, 4, dtype=torch.float64)
    w_out = torch.randn(4, 6, dtype=torch.float64)
    q = torch.eye(4, dtype=torch.float64)
    probe_1d = torch.randn(4, dtype=torch.float64)

    res = rotate_residual_block(w_in, w_out, q, verify_probes=probe_1d)
    assert res.n_probes == 1
    assert res.probes_verified is True
    assert res.max_probe_abs_error == 0.0

    # Shape mismatches & bad scalars
    with pytest.raises(XferError) as exc_s1:
        rotate_residual_block(w_in, torch.randn(5, 6), q)
    assert exc_s1.value.code == "xfer.shape_mismatch"

    with pytest.raises(XferError) as exc_s2:
        rotate_residual_block(w_in, w_out, np.eye(3))
    assert exc_s2.value.code == "xfer.shape_mismatch"

    with pytest.raises(XferError) as exc_eps0:
        rotate_residual_block(w_in, w_out, q, eps=0.0)
    assert exc_eps0.value.code == "xfer.invalid"
    with pytest.raises(XferError):
        rotate_residual_block(w_in, w_out, q, eps=-1e-6)
    with pytest.raises(XferError):
        rotate_residual_block(w_in, w_out, q, eps=math.nan)
    with pytest.raises(XferError):
        rotate_residual_block(w_in, w_out, q, eps=True)  # type: ignore[arg-type]
    with pytest.raises(XferError):
        rotate_residual_block([[10**400, 0.0]], [[1.0], [0.0]], np.eye(2))
    with pytest.raises(XferError):
        rotate_residual_block(w_in, w_out, q, verify_probes=probe_1d, activation="bogus")  # type: ignore[arg-type]
