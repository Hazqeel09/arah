"""Centered and spectrally whitened trajectory Procrustes alignment, N-model cycle
consistency, and reusable intervention-verified causal interfaces (XFER.2).

Implements:

* :func:`fit_procrustes_map` and :func:`apply_procrustes_map`: centered Orthogonal Procrustes
  with Pythagorean-optimal or Frobenius scalar scaling, plus spectrally whitened Procrustes
  with scale-invariant Tikhonov damping for attention-sink regimes;
* :func:`fit_trajectory_maps`: proportional multi-layer band alignment with automatic
  attention-sink preflight detection (activating spectral whitening when ``PR < 2.0``);
* :func:`check_n_model_cycle_consistency`: exact verification of self-consistency
  ``T_{m->m} = I``, triple composition ``T_{a->b} T_{b->c} = T_{a->c}``, and chained
  spectral-Frobenius triangle bounds across ``N`` models mapped to a canonical space;
* :class:`CausalInterface` (alias :class:`CausalABI`), :class:`CausalCapabilityModule`,
  :func:`fit_causal_interface`, and :func:`compose_via_causal_interface`: typed,
  intervention-verified canonical contracts fitted once per recipient so independently built
  capabilities compose end-to-end.

Off-POSIX safe (zero eager imports of ``arah.store``, ``fcntl``, or ``torch``).
"""

from __future__ import annotations

import hashlib
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah.errors import FeedbackError, XferError
from arah.xfer.geometry import (
    _LOG_MAX_F64,
    GeometricCleanlinessReport,
    _as_2d_matrix,
    _canonical_zero,
    _center_scaled,
    _check_bool,
    _check_finite_float,
    _check_int,
    _check_nonneg_float,
    _check_pos_float,
    _check_str,
    _check_unit_float,
    _exact_mann_whitney_auroc_arrays,
    _freeze_array,
    _pow2_scale,
    _safe_fro_norm,
    _safe_fro_norm_log,
    _safe_matmul,
    _safe_scale,
    _to_f64_array,
    audit_geometric_cleanliness,
)

__all__ = [
    "CausalABI",
    "CausalCapabilityModule",
    "CausalCompositionReport",
    "CausalInterface",
    "ContrastiveAlignmentReport",
    "CycleConsistencyReport",
    "LayerAlignmentEntry",
    "ProcrustesMap",
    "SharedCanonicalProbe",
    "SharedProbeTransferResult",
    "TrajectoryAlignment",
    "apply_procrustes_map",
    "audit_contrastive_alignment_uniformity",
    "check_n_model_cycle_consistency",
    "compose_via_causal_interface",
    "fit_causal_interface",
    "fit_procrustes_map",
    "fit_shared_canonical_probe",
    "fit_trajectory_maps",
]

_PORTABILITY_SCOPE = "recipe-slot-refittable-not-baked-universal"
_SCALE_MODES = frozenset({"pythagorean", "frobenius", "unit"})
_PROBE_METHODS = frozenset({"rlda", "logistic", "ridge"})
_LOG_MIN_F64 = math.log(sys.float_info.min)
_LOG_GAMMA_INF_RATIO = math.log(1e30)


def _array_sha256(arr: NDArray[np.float64]) -> str:
    """Platform-independent SHA-256 digest of a canonical-zero little-endian float64 array."""
    buf = np.ascontiguousarray(np.where(arr == 0.0, 0.0, arr), dtype="<f8")
    return hashlib.sha256(buf.tobytes()).hexdigest()


def _kabsch_rotation_and_gap(
    u_c: NDArray[np.float64],
    s_c: NDArray[np.float64],
    vt_c: NDArray[np.float64],
    *,
    proper_rotation: bool,
    log_sigma_scale: float | None,
) -> tuple[NDArray[np.float64], float | None, float | None]:
    """Build orthogonal or proper SO(d) Kabsch rotation, determinant, and exact 4*sigma_min gap."""
    is_square = int(u_c.shape[0]) == int(vt_c.shape[1]) and int(u_c.shape[0]) == int(u_c.shape[1])
    if not is_square:
        return u_c @ vt_c, None, None

    sign_u, _ = np.linalg.slogdet(u_c)
    sign_vt, _ = np.linalg.slogdet(vt_c)
    det_uv = float(sign_u * sign_vt)
    if det_uv == 0.0:
        r_raw = u_c @ vt_c
        s_raw, _ = np.linalg.slogdet(r_raw)
        det_uv = float(s_raw)

    if proper_rotation:
        if det_uv < 0.0:
            u_fix = u_c.copy()
            u_fix[:, -1] *= -1.0
            r_mat = u_fix @ vt_c
            sigma_min_u = float(s_c[-1]) if s_c.size > 0 else 0.0
            if sigma_min_u <= 0.0:
                chiral_gap: float | None = 0.0
            elif log_sigma_scale is None:
                chiral_gap = None
            else:
                log_gap = math.log(4.0) + log_sigma_scale + math.log(sigma_min_u)
                if log_gap > _LOG_MAX_F64:
                    chiral_gap = None
                elif log_gap < -745.0:
                    chiral_gap = 0.0
                else:
                    chiral_gap = _canonical_zero(math.exp(log_gap))
        else:
            r_mat = u_c @ vt_c
            chiral_gap = 0.0
    else:
        r_mat = u_c @ vt_c
        chiral_gap = None

    s_det, log_det = np.linalg.slogdet(r_mat)
    det_r = _canonical_zero(float(s_det) * math.exp(float(log_det)))
    return r_mat, det_r, chiral_gap


def _haar_random_orthogonal(rng: np.random.Generator, dim: int) -> NDArray[np.float64]:
    """Exact Mezzadri (2007) Haar-random orthogonal matrix in O(dim)."""
    g = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(g)
    diag_r = np.diag(r)
    signs = np.where(diag_r >= 0.0, 1.0, -1.0)
    return np.ascontiguousarray(q * signs[None, :], dtype=np.float64)


def _compute_top_k_right_basis(
    a_unit: NDArray[np.float64],
    k: int,
    *,
    oversample: int,
    seed: int,
) -> NDArray[np.float64]:
    """Compute top-``k`` right singular orthonormal basis ``V_k`` of shape ``(d, k)``.

    Never forms a ``d x d`` dense matrix: uses Halko--Martinsson--Tropp (2011) randomized
    range finding with 1 orthogonalized power iteration whenever ``k + oversample < min(n, d)``,
    and exact thin SVD otherwise.
    """
    n, d = int(a_unit.shape[0]), int(a_unit.shape[1])
    if float(np.max(np.abs(a_unit))) == 0.0:
        return np.eye(d, k, dtype=np.float64)

    min_nd = min(n, d)
    sketch_dim = min(k + oversample, min_nd)
    try:
        if sketch_dim < min_nd:
            rng = np.random.default_rng(seed)
            omega = rng.standard_normal((n, sketch_dim))
            y_sk = a_unit.T @ omega  # (d, sketch_dim)
            q_mat, _ = np.linalg.qr(y_sk, mode="reduced")
            # One orthogonalized subspace power iteration for near-exact spectral accuracy
            z_sk = a_unit @ q_mat  # (n, sketch_dim)
            qz_mat, _ = np.linalg.qr(z_sk, mode="reduced")
            y_sk2 = a_unit.T @ qz_mat  # (d, sketch_dim)
            q_mat, _ = np.linalg.qr(y_sk2, mode="reduced")
            b_small = a_unit @ q_mat  # (n, sketch_dim)
            _, _, vt_small = np.linalg.svd(b_small, full_matrices=False)
            v_k = q_mat @ vt_small[:k, :].T
            return np.ascontiguousarray(v_k, dtype=np.float64)

        _, _, vt_full = np.linalg.svd(a_unit, full_matrices=False)
        return np.ascontiguousarray(vt_full[:k, :].T, dtype=np.float64)
    except np.linalg.LinAlgError as exc:
        raise XferError(
            f"subspace basis decomposition failed: {exc}",
            code="xfer.linalg",
        ) from exc


def _log_damped_s2(s_arr: NDArray[np.float64], log_gamma_eff: float) -> NDArray[np.float64]:
    """Compute ``log(s^2 + exp(log_gamma_eff))`` stably in log-space without underflow/overflow."""
    out = np.full(s_arr.shape, log_gamma_eff, dtype=np.float64)
    pos = s_arr > 0.0
    if bool(np.any(pos)):
        out[pos] = np.logaddexp(2.0 * np.log(s_arr[pos]), log_gamma_eff)
    return out


def _safe_diff_fro_norm_log(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
) -> tuple[float, float]:
    """Return ``(norm_unit, log_scale)`` with ``||a - b||_F = norm_unit * exp(log_scale)``."""
    if a.size == 0:
        return 0.0, 0.0
    a_max = float(np.max(np.abs(a)))
    b_max = float(np.max(np.abs(b)))
    m_max = max(a_max, b_max)
    if m_max == 0.0:
        return 0.0, 0.0
    sc = _pow2_scale(m_max)
    diff_s = (a / sc) - (b / sc)
    norm_u, log_u = _safe_fro_norm_log(diff_s)
    if norm_u == 0.0:
        return 0.0, 0.0
    return norm_u, log_u + math.log(sc)


def _log_norm_to_float(norm_u: float, log_s: float, what: str) -> float:
    """Materialize ``norm_u * exp(log_s)`` or raise ``XferError(code='xfer.overflow')``."""
    if norm_u == 0.0:
        return 0.0
    log_val = math.log(norm_u) + log_s
    if log_val > _LOG_MAX_F64:
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    if log_val < -745.0:
        return 0.0
    val = math.exp(log_val)
    if not math.isfinite(val):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return _canonical_zero(val)


def _log_norm_ratio(
    num_u: float,
    num_log: float,
    den_u: float,
    den_log: float,
    what: str,
) -> float:
    """Compute ``(num_u * exp(num_log)) / (den_u * exp(den_log))`` cleanly in log-space."""
    if num_u == 0.0:
        return 0.0
    log_r = (math.log(num_u) + num_log) - (math.log(den_u) + den_log)
    if log_r > _LOG_MAX_F64:
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    if log_r < -745.0:
        return 0.0
    val = math.exp(log_r)
    if not math.isfinite(val):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return _canonical_zero(val)


def _deep_freeze_metadata(obj: object) -> Any:
    """Recursively freeze metadata mappings/sequences and validate UTF-8 / finite values."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return _check_finite_float(obj, "metadata value")
    if isinstance(obj, str):
        return _check_str(obj, "metadata string", allow_empty=True)
    if isinstance(obj, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in obj.items():
            key_s = _check_str(k, "metadata key", allow_empty=False)
            frozen[key_s] = _deep_freeze_metadata(v)
        return MappingProxyType(frozen)
    if isinstance(obj, list | tuple):
        return tuple(_deep_freeze_metadata(v) for v in obj)
    raise XferError(
        f"unsupported metadata value type {type(obj).__name__}",
        code="xfer.invalid",
    )


def _unfreeze_metadata(obj: object) -> Any:
    if isinstance(obj, Mapping):
        return {k: _unfreeze_metadata(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return [_unfreeze_metadata(v) for v in obj]
    return obj


def _orthogonality_defect(r_mat: NDArray[np.float64]) -> float:
    """Exact Frobenius orthogonality defect ``||R^T R - I||_F`` (or ``||R R^T - I||_F``)."""
    m, n = int(r_mat.shape[0]), int(r_mat.shape[1])
    if m == 0 or n == 0:
        return 0.0
    if m >= n:
        gram = _safe_matmul(r_mat.T, r_mat)
        eye = np.eye(n, dtype=np.float64)
    else:
        gram = _safe_matmul(r_mat, r_mat.T)
        eye = np.eye(m, dtype=np.float64)
    return _canonical_zero(_safe_fro_norm(gram - eye))


# --------------------------------------------------------------------------- 1. ProcrustesMap


@dataclass(frozen=True)
class ProcrustesMap:
    """Fitted centered, spectrally whitened, proper SO(d), or subspace-factored Procrustes map."""

    mu_source: NDArray[np.float64]
    mu_target: NDArray[np.float64]
    matrix_m: NDArray[np.float64]
    scale_s: float
    whitening_alpha: float
    damping_gamma: float
    orthogonality_defect: float
    fit_mse: float | None
    fit_rmse: float
    fit_relative_mse: float
    fit_r2: float
    rank: int
    optimal_scale_mode: Literal["pythagorean", "frobenius", "unit"]
    source_dim: int
    target_dim: int
    n_samples: int
    portability_scope: str = _PORTABILITY_SCOPE
    map_digest: str = ""
    proper_rotation: bool = False
    det_r: float | None = None
    chiral_reflection_gap: float | None = None
    source_basis: NDArray[np.float64] | None = None
    target_basis: NDArray[np.float64] | None = None
    subspace_dim: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mu_source", _freeze_array(self.mu_source))
        object.__setattr__(self, "mu_target", _freeze_array(self.mu_target))
        object.__setattr__(self, "matrix_m", _freeze_array(self.matrix_m))
        if self.source_basis is not None:
            object.__setattr__(self, "source_basis", _freeze_array(self.source_basis))
        if self.target_basis is not None:
            object.__setattr__(self, "target_basis", _freeze_array(self.target_basis))
        if (self.source_basis is None) != (self.target_basis is None):
            raise XferError(
                "ProcrustesMap source_basis and target_basis must both be set or both be None",
                code="xfer.invalid",
            )
        if not self.map_digest:
            digest = canonical_digest(self._digest_payload())
            object.__setattr__(self, "map_digest", digest)

    @property
    def is_subspace_factored(self) -> bool:
        """True when map is stored factored as ``source_basis @ matrix_m @ target_basis^T``."""
        return self.source_basis is not None and self.target_basis is not None

    def dense_matrix(self) -> NDArray[np.float64]:
        """Materialize the ``(source_dim, target_dim)`` linear map matrix."""
        if self.source_basis is not None and self.target_basis is not None:
            return _safe_matmul(
                _safe_matmul(self.source_basis, self.matrix_m),
                self.target_basis.T,
            )
        return self.matrix_m.copy()

    def _digest_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "damping_gamma": self.damping_gamma,
            "fit_mse": self.fit_mse,
            "fit_r2": self.fit_r2,
            "fit_relative_mse": self.fit_relative_mse,
            "fit_rmse": self.fit_rmse,
            "matrix_m": self.matrix_m.tolist(),
            "mu_source": self.mu_source.tolist(),
            "mu_target": self.mu_target.tolist(),
            "n_samples": self.n_samples,
            "optimal_scale_mode": self.optimal_scale_mode,
            "orthogonality_defect": self.orthogonality_defect,
            "portability_scope": self.portability_scope,
            "rank": self.rank,
            "scale_s": self.scale_s,
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
            "whitening_alpha": self.whitening_alpha,
        }
        if self.proper_rotation:
            payload["chiral_reflection_gap"] = self.chiral_reflection_gap
            payload["det_r"] = self.det_r
            payload["proper_rotation"] = self.proper_rotation
        if self.source_basis is not None and self.target_basis is not None:
            payload["source_basis_sha256"] = _array_sha256(self.source_basis)
            payload["subspace_dim"] = self.subspace_dim
            payload["target_basis_sha256"] = _array_sha256(self.target_basis)
        return payload

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "damping_gamma": self.damping_gamma,
            "fit_mse": self.fit_mse,
            "fit_r2": self.fit_r2,
            "fit_relative_mse": self.fit_relative_mse,
            "fit_rmse": self.fit_rmse,
            "map_digest": self.map_digest,
            "matrix_m": self.matrix_m.tolist(),
            "mu_source": self.mu_source.tolist(),
            "mu_target": self.mu_target.tolist(),
            "n_samples": self.n_samples,
            "optimal_scale_mode": self.optimal_scale_mode,
            "orthogonality_defect": self.orthogonality_defect,
            "portability_scope": self.portability_scope,
            "rank": self.rank,
            "scale_s": self.scale_s,
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
            "whitening_alpha": self.whitening_alpha,
        }
        if self.proper_rotation:
            out["chiral_reflection_gap"] = self.chiral_reflection_gap
            out["det_r"] = self.det_r
            out["proper_rotation"] = self.proper_rotation
        if self.source_basis is not None and self.target_basis is not None:
            out["source_basis"] = self.source_basis.tolist()
            out["subspace_dim"] = self.subspace_dim
            out["target_basis"] = self.target_basis.tolist()
        return out


def fit_procrustes_map(
    X_source: Any,
    Y_target: Any,
    *,
    whitening_alpha: float = 0.0,
    damping_gamma: float = 1e-3,
    rank: int | None = None,
    optimal_scale_mode: Literal["pythagorean", "frobenius", "unit"] = "pythagorean",
    proper_rotation: bool = False,
) -> ProcrustesMap:
    """Fit a centered Orthogonal, proper SO(d) Kabsch--Umeyama, or Spectrally Whitened Procrustes
    alignment map.

    When ``whitening_alpha == 0.0``, reduces identically to centered Orthogonal Procrustes
    (``R = U V^T``) with scalar scaling chosen by ``optimal_scale_mode``:

    * ``"pythagorean"``: exact Pythagorean-optimal scalar
      ``s* = <X_c R, Y_c> / ||X_c R||_F^2``;
    * ``"frobenius"``: Frobenius radius ratio ``||Y_c||_F / ||X_c||_F``;
    * ``"unit"``: ``s = 1.0``.

    When ``proper_rotation=True`` (requires square ``d_src == d_tgt``), enforces exact
    ``det(R_+) = +1`` via Kabsch--Umeyama sign correction on the smallest singular mode and
    records the exact chiral reflection gap ``4 * sigma_min(X_c^T Y_c)`` when ``det(U V^T) < 0``
    (equal to ``||X_c R_+ - Y_c||_F^2 - ||X_c R_+- - Y_c||_F^2``) or ``0.0`` otherwise.

    When ``whitening_alpha in (0, 1]``, computes rank-``r`` thin SVDs with scale-invariant
    damping ``gamma_A = gamma * mean(Sigma_A^2)``, solves ``R = U V^T`` on whitened
    cross-covariance ``X_tilde^T Y_tilde``, and builds
    ``M = s * V_A (Sigma_A^2 + gamma_A I)^{-alpha/2} R (Sigma_B^2 + gamma_B I)^{+alpha/2} V_B^T``.
    """
    x_arr = _as_2d_matrix(X_source, "X_source", min_rows=2, min_cols=1)
    y_arr = _as_2d_matrix(Y_target, "Y_target", min_rows=2, min_cols=1)
    n, d_src = int(x_arr.shape[0]), int(x_arr.shape[1])
    n_y, d_tgt = int(y_arr.shape[0]), int(y_arr.shape[1])
    if n_y != n:
        raise XferError(
            f"Y_target rows ({n_y}) must match X_source rows ({n})",
            code="xfer.shape_mismatch",
        )

    alpha = _check_unit_float(whitening_alpha, "whitening_alpha")
    gamma = _check_nonneg_float(damping_gamma, "damping_gamma")
    if alpha > 0.0 and gamma <= 0.0:
        raise XferError(
            f"damping_gamma must be > 0 when whitening_alpha > 0, got {gamma!r}",
            code="xfer.invalid",
        )
    proper_rot = _check_bool(proper_rotation, "proper_rotation")
    if proper_rot and d_src != d_tgt:
        raise XferError(
            f"proper_rotation=True requires square dimensions "
            f"(source_dim={d_src} != target_dim={d_tgt})",
            code="xfer.invalid",
        )
    if type(optimal_scale_mode) is not str or optimal_scale_mode not in _SCALE_MODES:
        raise XferError(
            f"optimal_scale_mode must be one of {sorted(_SCALE_MODES)}, got {optimal_scale_mode!r}",
            code="xfer.invalid",
        )
    max_possible_rank = min(n, d_src, d_tgt)
    eff_rank_req: int | None = None
    if rank is not None:
        eff_rank_req = _check_int(rank, "rank", min_value=1, max_value=max_possible_rank)
    if proper_rot:
        if eff_rank_req is not None and eff_rank_req < d_src:
            raise XferError(
                f"proper_rotation=True requires full rank (rank={eff_rank_req} < dim={d_src})",
                code="xfer.invalid",
            )
        if alpha > 0.0 and n < d_src:
            raise XferError(
                f"proper_rotation=True with whitening_alpha > 0 requires n_samples >= dim "
                f"(n={n} < dim={d_src})",
                code="xfer.invalid",
            )

    x_unit, mu_src, x_scale = _center_scaled(x_arr)
    y_unit, mu_tgt, y_scale = _center_scaled(y_arr)

    # Degenerate zero-variance cases
    if x_scale == 0.0 or y_scale == 0.0:
        m_zero = np.zeros((d_src, d_tgt), dtype=np.float64)
        used_rank = eff_rank_req if eff_rank_req is not None else min(d_src, d_tgt)
        if y_scale == 0.0:
            fit_mse: float | None = 0.0
            fit_rmse = 0.0
            fit_rel_mse = 0.0
            fit_r2 = 1.0
        else:
            y_norm_u = _safe_fro_norm(y_unit)
            rmse_log = math.log(y_scale) + math.log(y_norm_u) - 0.5 * math.log(float(n * d_tgt))
            fit_rmse = _canonical_zero(math.exp(rmse_log)) if rmse_log <= _LOG_MAX_F64 else math.inf
            if not math.isfinite(fit_rmse):
                raise XferError("Procrustes fit RMSE overflowed float64", code="xfer.overflow")
            mse_log = 2.0 * rmse_log
            fit_mse = _canonical_zero(math.exp(mse_log)) if mse_log <= _LOG_MAX_F64 else None
            fit_rel_mse = 1.0
            fit_r2 = 0.0
        return ProcrustesMap(
            mu_source=mu_src,
            mu_target=mu_tgt,
            matrix_m=m_zero,
            scale_s=0.0,
            whitening_alpha=alpha,
            damping_gamma=gamma,
            orthogonality_defect=0.0,
            fit_mse=fit_mse,
            fit_rmse=fit_rmse,
            fit_relative_mse=fit_rel_mse,
            fit_r2=fit_r2,
            rank=used_rank,
            optimal_scale_mode=optimal_scale_mode,
            source_dim=d_src,
            target_dim=d_tgt,
            n_samples=n,
            proper_rotation=proper_rot,
            det_r=None,
            chiral_reflection_gap=0.0 if proper_rot else None,
        )

    log_ratio = math.log(y_scale) - math.log(x_scale)
    log_xy_scale = math.log(x_scale) + math.log(y_scale)
    det_r: float | None = None
    chiral_gap: float | None = None

    try:
        if alpha == 0.0 and eff_rank_req is None:
            cross = x_unit.T @ y_unit
            u_c, s_c, vt_c = np.linalg.svd(cross, full_matrices=False)
            r_mat, det_r, chiral_gap = _kabsch_rotation_and_gap(
                u_c,
                s_c,
                vt_c,
                proper_rotation=proper_rot,
                log_sigma_scale=log_xy_scale,
            )
            orth_defect = _orthogonality_defect(r_mat)
            used_rank = min(d_src, d_tgt)
            m_unit = r_mat
            z_unit = x_unit @ m_unit
        else:
            u_a, s_a_all, vt_a = np.linalg.svd(x_unit, full_matrices=False)
            u_b, s_b_all, vt_b = np.linalg.svd(y_unit, full_matrices=False)
            r_avail = min(int(s_a_all.size), int(s_b_all.size))
            used_rank = r_avail if eff_rank_req is None else min(eff_rank_req, r_avail)
            if proper_rot and used_rank < d_src:
                raise XferError(
                    f"proper_rotation=True requires full rank "
                    f"(used_rank={used_rank} < dim={d_src})",
                    code="xfer.invalid",
                )

            u_a_r = u_a[:, :used_rank]
            s_a = s_a_all[:used_rank]
            v_a = vt_a[:used_rank, :].T  # (d_src, r)

            u_b_r = u_b[:, :used_rank]
            s_b = s_b_all[:used_rank]
            v_b = vt_b[:used_rank, :].T  # (d_tgt, r)

            if proper_rot:
                # Orient both square bases into SO(d) before forming c_tilde so
                # det(V_A) = det(V_B) = +1 and det(M_unit) > 0 <=> det(R_inner) = +1.
                if float(np.linalg.slogdet(v_a)[0]) < 0.0:
                    v_a = v_a.copy()
                    u_a_r = u_a_r.copy()
                    v_a[:, 0] *= -1.0
                    u_a_r[:, 0] *= -1.0
                if float(np.linalg.slogdet(v_b)[0]) < 0.0:
                    v_b = v_b.copy()
                    u_b_r = u_b_r.copy()
                    v_b[:, 0] *= -1.0
                    u_b_r[:, 0] *= -1.0

            if alpha == 0.0:
                x_tilde = u_a_r * s_a[None, :]
                y_tilde = u_b_r * s_b[None, :]
                c_tilde = _safe_matmul(x_tilde.T, y_tilde)
                u_r, s_r, vt_r = np.linalg.svd(c_tilde, full_matrices=False)
                r_mat, det_r, chiral_gap = _kabsch_rotation_and_gap(
                    u_r,
                    s_r,
                    vt_r,
                    proper_rotation=proper_rot,
                    log_sigma_scale=log_xy_scale,
                )
                orth_defect = _orthogonality_defect(r_mat)
                m_unit = v_a @ r_mat @ v_b.T
            else:
                s_a2 = s_a * s_a
                s_b2 = s_b * s_b
                mean_sa2 = math.fsum(s_a2.tolist()) / float(used_rank)
                mean_sb2 = math.fsum(s_b2.tolist()) / float(used_rank)
                s_a_max = float(s_a[0]) if s_a.size > 0 else 0.0
                s_b_max = float(s_b[0]) if s_b.size > 0 else 0.0
                log_gamma = math.log(gamma)
                log_ga = log_gamma + math.log(mean_sa2) if mean_sa2 > 0.0 else log_gamma
                log_gb = log_gamma + math.log(mean_sb2) if mean_sb2 > 0.0 else log_gamma
                log_ratio_a = log_ga - 2.0 * math.log(s_a_max) if s_a_max > 0.0 else math.inf
                log_ratio_b = log_gb - 2.0 * math.log(s_b_max) if s_b_max > 0.0 else math.inf

                if (
                    log_ga > _LOG_MAX_F64
                    or log_gb > _LOG_MAX_F64
                    or (log_ratio_a > _LOG_GAMMA_INF_RATIO and log_ratio_b > _LOG_GAMMA_INF_RATIO)
                ):
                    # Exact gamma -> inf unwhitened limit: avoids 0 * inf = NaN and overflow
                    x_tilde = u_a_r * s_a[None, :]
                    y_tilde = u_b_r * s_b[None, :]
                    c_tilde = _safe_matmul(x_tilde.T, y_tilde)
                    u_r, s_r, vt_r = np.linalg.svd(c_tilde, full_matrices=False)
                    r_mat, det_r, chiral_gap = _kabsch_rotation_and_gap(
                        u_r,
                        s_r,
                        vt_r,
                        proper_rotation=proper_rot,
                        log_sigma_scale=log_xy_scale,
                    )
                    orth_defect = _orthogonality_defect(r_mat)
                    m_unit = v_a @ r_mat @ v_b.T
                else:
                    # Floor underflowing gamma_a/gamma_b to sys.float_info.min in log-space
                    log_ga_eff = max(log_ga, _LOG_MIN_F64)
                    log_gb_eff = max(log_gb, _LOG_MIN_F64)
                    log_da = _log_damped_s2(s_a, log_ga_eff)
                    log_db = _log_damped_s2(s_b, log_gb_eff)

                    w_a_inv = np.exp(-0.5 * alpha * log_da)
                    w_b_pos = np.exp(0.5 * alpha * log_db)

                    s_w_a = np.zeros_like(s_a)
                    pos_a = s_a > 0.0
                    if bool(np.any(pos_a)):
                        s_w_a[pos_a] = np.exp(np.log(s_a[pos_a]) - 0.5 * alpha * log_da[pos_a])

                    s_w_b = np.zeros_like(s_b)
                    pos_b = s_b > 0.0
                    if bool(np.any(pos_b)):
                        s_w_b[pos_b] = np.exp(np.log(s_b[pos_b]) - 0.5 * alpha * log_db[pos_b])

                    x_tilde = u_a_r * s_w_a[None, :]
                    y_tilde = u_b_r * s_w_b[None, :]
                    c_tilde = _safe_matmul(x_tilde.T, y_tilde)
                    u_r, s_r, vt_r = np.linalg.svd(c_tilde, full_matrices=False)
                    r_mat, det_r, chiral_gap = _kabsch_rotation_and_gap(
                        u_r,
                        s_r,
                        vt_r,
                        proper_rotation=proper_rot,
                        log_sigma_scale=(1.0 - alpha) * log_xy_scale,
                    )
                    orth_defect = _orthogonality_defect(r_mat)

                    m_unit = _safe_matmul(
                        _safe_matmul(v_a * w_a_inv[None, :], r_mat),
                        w_b_pos[:, None] * v_b.T,
                    )
            z_unit = _safe_matmul(x_unit, m_unit)
    except np.linalg.LinAlgError as exc:
        raise XferError(f"Procrustes SVD failed: {exc}", code="xfer.linalg") from exc

    # Solve optimal scalar s in unit coordinates then lift by exact log_ratio
    y_norm_sq = math.fsum((y_unit * y_unit).ravel().tolist())
    x_norm_sq = math.fsum((x_unit * x_unit).ravel().tolist())
    y_norm_u = math.sqrt(y_norm_sq)
    z_max = float(np.max(np.abs(z_unit))) if z_unit.size > 0 else 0.0
    if z_max == 0.0:
        sz = 1.0
        z_s = z_unit
        z_norm_s_sq = 0.0
    else:
        sz = _pow2_scale(z_max)
        z_s = z_unit / sz
        z_norm_s_sq = math.fsum((z_s * z_s).ravel().tolist())

    if optimal_scale_mode == "unit":
        # M = (y_scale / x_scale)^alpha * M_unit, scale_s = 1.0
        scale_s = 1.0
        log_m_factor = alpha * log_ratio
        sgn_m = 1.0
        # For prediction in y_unit space: pred_y_unit = (x_scale / y_scale)^(1 - alpha) * z_unit
        log_pred_factor = -(1.0 - alpha) * log_ratio
        sgn_pred = 1.0
    elif optimal_scale_mode == "frobenius":
        sgn_m = 1.0
        sgn_pred = 1.0
        if alpha == 0.0 and eff_rank_req is None:
            has_s = x_norm_sq > 0.0 and y_norm_sq > 0.0
            log_su = 0.5 * (math.log(y_norm_sq) - math.log(x_norm_sq)) if has_s else -math.inf
        else:
            has_s = z_norm_s_sq > 0.0 and y_norm_sq > 0.0
            log_su = (
                0.5 * (math.log(y_norm_sq) - math.log(z_norm_s_sq)) - math.log(sz)
                if has_s
                else -math.inf
            )
        if not math.isfinite(log_su):
            scale_s = 0.0
            log_m_factor = -math.inf
            log_pred_factor = -math.inf
        else:
            log_scale_s = (1.0 - alpha) * log_ratio + log_su
            if log_scale_s > _LOG_MAX_F64:
                raise XferError("Procrustes scale_s overflowed float64", code="xfer.overflow")
            scale_s = 0.0 if log_scale_s < -745.0 else _canonical_zero(math.exp(log_scale_s))
            log_m_factor = log_ratio + log_su
            log_pred_factor = log_su
    else:
        # "pythagorean": exact global minimizer s* = <X_c M_raw, Y_c> / ||X_c M_raw||_F^2
        inner_s = math.fsum((z_s * y_unit).ravel().tolist()) if z_norm_s_sq > 0.0 else 0.0
        s_u_scaled = (inner_s / z_norm_s_sq) if z_norm_s_sq > 0.0 else 0.0
        if proper_rot and (d_src % 2 == 1) and s_u_scaled < 0.0:
            s_u_scaled = 0.0
        sgn_m = 1.0 if s_u_scaled >= 0.0 else -1.0
        sgn_pred = sgn_m
        abs_su_scaled = abs(s_u_scaled)
        if abs_su_scaled == 0.0:
            scale_s = 0.0
            log_m_factor = -math.inf
            log_pred_factor = -math.inf
        else:
            log_su = math.log(abs_su_scaled) - math.log(sz)
            log_scale_s = (1.0 - alpha) * log_ratio + log_su
            if log_scale_s > _LOG_MAX_F64:
                raise XferError("Procrustes scale_s overflowed float64", code="xfer.overflow")
            scale_s = (
                0.0
                if log_scale_s < -745.0
                else _canonical_zero(math.copysign(math.exp(log_scale_s), sgn_m))
            )
            log_m_factor = log_ratio + log_su
            log_pred_factor = log_su

    # Materialize matrix_m stably
    if not math.isfinite(log_m_factor):
        m_mat = np.zeros((d_src, d_tgt), dtype=np.float64)
    else:
        m_u_max = float(np.max(np.abs(m_unit)))
        if m_u_max == 0.0:
            m_mat = np.zeros((d_src, d_tgt), dtype=np.float64)
        else:
            log_m_max = log_m_factor + math.log(m_u_max)
            if log_m_max > _LOG_MAX_F64:
                raise XferError("Procrustes matrix_m overflowed float64", code="xfer.overflow")
            if log_m_max < -745.0:
                m_mat = np.zeros((d_src, d_tgt), dtype=np.float64)
            else:
                sm = _pow2_scale(m_u_max)
                m_mat = (m_unit / sm) * math.copysign(math.exp(log_m_factor + math.log(sm)), sgn_m)

    # Compute fit residual metrics strictly in unit-scaled target coordinates (zero 1e200 overflow!)
    if not math.isfinite(log_pred_factor) or z_norm_s_sq == 0.0:
        diff_norm_u = y_norm_u
        rel_mse = 1.0
    else:
        log_pred_s = log_pred_factor + math.log(sz)
        if log_pred_s > 350.0:
            z_norm_s = math.sqrt(z_norm_s_sq)
            log_rel = 2.0 * (log_pred_s + math.log(z_norm_s) - math.log(y_norm_u))
            if log_rel > _LOG_MAX_F64:
                raise XferError("Procrustes relative MSE overflowed float64", code="xfer.overflow")
            rel_mse = math.exp(log_rel)
            diff_norm_u = math.sqrt(rel_mse * y_norm_sq)
        elif log_pred_s < -350.0:
            diff_norm_u = y_norm_u
            rel_mse = 1.0
        else:
            pred_s = math.copysign(math.exp(log_pred_s), sgn_pred)
            common = max(1.0, abs(pred_s))
            diff_scaled = z_s * (pred_s / common) - y_unit / common
            diff_norm_scaled = _safe_fro_norm(diff_scaled)
            diff_norm_u = diff_norm_scaled * common
            rel_mse = (diff_norm_u / y_norm_u) ** 2 if y_norm_u > 0.0 else 0.0

    fit_rel_mse = _canonical_zero(rel_mse)
    fit_r2 = _canonical_zero(1.0 - fit_rel_mse)

    if diff_norm_u == 0.0:
        fit_rmse = 0.0
        fit_mse_out: float | None = 0.0
    else:
        log_rmse = math.log(y_scale) + math.log(diff_norm_u) - 0.5 * math.log(float(n * d_tgt))
        if log_rmse > _LOG_MAX_F64:
            raise XferError("Procrustes fit RMSE overflowed float64", code="xfer.overflow")
        fit_rmse = 0.0 if log_rmse < -745.0 else _canonical_zero(math.exp(log_rmse))
        log_mse = 2.0 * log_rmse
        if log_mse > _LOG_MAX_F64:
            fit_mse_out = None
        elif log_mse < -745.0:
            fit_mse_out = 0.0
        else:
            fit_mse_out = _canonical_zero(math.exp(log_mse))

    return ProcrustesMap(
        mu_source=mu_src,
        mu_target=mu_tgt,
        matrix_m=m_mat,
        scale_s=_canonical_zero(scale_s),
        whitening_alpha=alpha,
        damping_gamma=gamma,
        orthogonality_defect=orth_defect,
        fit_mse=fit_mse_out,
        fit_rmse=fit_rmse,
        fit_relative_mse=fit_rel_mse,
        fit_r2=fit_r2,
        rank=used_rank,
        optimal_scale_mode=optimal_scale_mode,
        source_dim=d_src,
        target_dim=d_tgt,
        n_samples=n,
        proper_rotation=proper_rot,
        det_r=det_r,
        chiral_reflection_gap=chiral_gap,
    )


def _fit_subspace_procrustes_map(
    x_arr: NDArray[np.float64],
    y_arr: NDArray[np.float64],
    *,
    subspace_dim: int,
    subspace_oversample: int,
    subspace_seed: int,
    whitening_alpha: float,
    damping_gamma: float,
    rank: int | None,
    optimal_scale_mode: Literal["pythagorean", "frobenius", "unit"],
    proper_rotation: bool,
) -> ProcrustesMap:
    """Fast subspace Procrustes map in top-k orthonormal bases without dense d x d matrices."""
    n, d_src = int(x_arr.shape[0]), int(x_arr.shape[1])
    d_tgt = int(y_arr.shape[1])
    alpha = _check_unit_float(whitening_alpha, "whitening_alpha")
    gamma = _check_nonneg_float(damping_gamma, "damping_gamma")
    if alpha > 0.0 and gamma <= 0.0:
        raise XferError(
            f"damping_gamma must be > 0 when whitening_alpha > 0, got {gamma!r}",
            code="xfer.invalid",
        )
    proper_rot = _check_bool(proper_rotation, "proper_rotation")
    if proper_rot and d_src != d_tgt:
        raise XferError(
            f"proper_rotation=True requires square dimensions "
            f"(source_dim={d_src} != target_dim={d_tgt})",
            code="xfer.invalid",
        )
    if type(optimal_scale_mode) is not str or optimal_scale_mode not in _SCALE_MODES:
        raise XferError(
            f"optimal_scale_mode must be one of {sorted(_SCALE_MODES)}, got {optimal_scale_mode!r}",
            code="xfer.invalid",
        )

    eff_k = min(subspace_dim, n, d_src, d_tgt)
    eff_rank_req: int | None = None
    if rank is not None:
        eff_rank_req = _check_int(rank, "rank", min_value=1, max_value=eff_k)
    if proper_rot:
        if eff_k < d_src:
            raise XferError(
                f"proper_rotation=True requires full-dimension subspace "
                f"(effective subspace_dim={eff_k} < dim={d_src})",
                code="xfer.invalid",
            )
        if eff_rank_req is not None and eff_rank_req < d_src:
            raise XferError(
                f"proper_rotation=True requires full rank (rank={eff_rank_req} < dim={d_src})",
                code="xfer.invalid",
            )

    x_unit, mu_src, x_scale = _center_scaled(x_arr)
    y_unit, mu_tgt, y_scale = _center_scaled(y_arr)

    if x_scale == 0.0 or y_scale == 0.0:
        v_a = np.eye(d_src, eff_k, dtype=np.float64)
        v_b = np.eye(d_tgt, eff_k, dtype=np.float64)
        m_zero = np.zeros((eff_k, eff_k), dtype=np.float64)
        used_rank = eff_rank_req if eff_rank_req is not None else eff_k
        if y_scale == 0.0:
            fit_mse: float | None = 0.0
            fit_rmse = 0.0
            fit_rel_mse = 0.0
            fit_r2 = 1.0
        else:
            y_norm_u = _safe_fro_norm(y_unit)
            rmse_log = math.log(y_scale) + math.log(y_norm_u) - 0.5 * math.log(float(n * d_tgt))
            fit_rmse = _canonical_zero(math.exp(rmse_log)) if rmse_log <= _LOG_MAX_F64 else math.inf
            if not math.isfinite(fit_rmse):
                raise XferError("Procrustes fit RMSE overflowed float64", code="xfer.overflow")
            mse_log = 2.0 * rmse_log
            fit_mse = _canonical_zero(math.exp(mse_log)) if mse_log <= _LOG_MAX_F64 else None
            fit_rel_mse = 1.0
            fit_r2 = 0.0
        return ProcrustesMap(
            mu_source=mu_src,
            mu_target=mu_tgt,
            matrix_m=m_zero,
            scale_s=0.0,
            whitening_alpha=alpha,
            damping_gamma=gamma,
            orthogonality_defect=0.0,
            fit_mse=fit_mse,
            fit_rmse=fit_rmse,
            fit_relative_mse=fit_rel_mse,
            fit_r2=fit_r2,
            rank=used_rank,
            optimal_scale_mode=optimal_scale_mode,
            source_dim=d_src,
            target_dim=d_tgt,
            n_samples=n,
            proper_rotation=proper_rot,
            det_r=None,
            chiral_reflection_gap=0.0 if proper_rot else None,
            source_basis=v_a,
            target_basis=v_b,
            subspace_dim=eff_k,
        )

    v_a = _compute_top_k_right_basis(
        x_unit,
        eff_k,
        oversample=subspace_oversample,
        seed=subspace_seed,
    )
    v_b = _compute_top_k_right_basis(
        y_unit,
        eff_k,
        oversample=subspace_oversample,
        seed=subspace_seed + 1,
    )

    if proper_rot:
        # Orient square full-dimension subspace bases into SO(d) before projecting
        if float(np.linalg.slogdet(v_a)[0]) < 0.0:
            v_a = v_a.copy()
            v_a[:, 0] *= -1.0
        if float(np.linalg.slogdet(v_b)[0]) < 0.0:
            v_b = v_b.copy()
            v_b[:, 0] *= -1.0

    x_sub_u = x_unit @ v_a  # (n, eff_k)
    y_sub_u = y_unit @ v_b  # (n, eff_k)

    log_ratio = math.log(y_scale) - math.log(x_scale)
    log_xy_scale = math.log(x_scale) + math.log(y_scale)
    det_r: float | None = None
    chiral_gap: float | None = None

    try:
        if alpha == 0.0 and eff_rank_req is None:
            cross_k = x_sub_u.T @ y_sub_u  # (eff_k, eff_k)
            u_c, s_c, vt_c = np.linalg.svd(cross_k, full_matrices=False)
            r_mat, det_r, chiral_gap = _kabsch_rotation_and_gap(
                u_c,
                s_c,
                vt_c,
                proper_rotation=proper_rot,
                log_sigma_scale=log_xy_scale,
            )
            orth_defect = _orthogonality_defect(r_mat)
            used_rank = eff_k
            m_k_unit = r_mat
            z_k_unit = x_sub_u @ m_k_unit
        else:
            u_a, s_a_all, vt_a = np.linalg.svd(x_sub_u, full_matrices=False)
            u_b, s_b_all, vt_b = np.linalg.svd(y_sub_u, full_matrices=False)
            r_avail = min(int(s_a_all.size), int(s_b_all.size))
            used_rank = r_avail if eff_rank_req is None else min(eff_rank_req, r_avail)
            if proper_rot and used_rank < d_src:
                raise XferError(
                    f"proper_rotation=True requires full rank "
                    f"(used_rank={used_rank} < dim={d_src})",
                    code="xfer.invalid",
                )

            u_a_r = u_a[:, :used_rank]
            s_a = s_a_all[:used_rank]
            va_k = vt_a[:used_rank, :].T

            u_b_r = u_b[:, :used_rank]
            s_b = s_b_all[:used_rank]
            vb_k = vt_b[:used_rank, :].T

            if proper_rot:
                if float(np.linalg.slogdet(va_k)[0]) < 0.0:
                    va_k = va_k.copy()
                    u_a_r = u_a_r.copy()
                    va_k[:, 0] *= -1.0
                    u_a_r[:, 0] *= -1.0
                if float(np.linalg.slogdet(vb_k)[0]) < 0.0:
                    vb_k = vb_k.copy()
                    u_b_r = u_b_r.copy()
                    vb_k[:, 0] *= -1.0
                    u_b_r[:, 0] *= -1.0

            if alpha == 0.0:
                x_tilde = u_a_r * s_a[None, :]
                y_tilde = u_b_r * s_b[None, :]
                c_tilde = _safe_matmul(x_tilde.T, y_tilde)
                u_r, s_r, vt_r = np.linalg.svd(c_tilde, full_matrices=False)
                r_mat, det_r, chiral_gap = _kabsch_rotation_and_gap(
                    u_r,
                    s_r,
                    vt_r,
                    proper_rotation=proper_rot,
                    log_sigma_scale=log_xy_scale,
                )
                orth_defect = _orthogonality_defect(r_mat)
                m_k_unit = va_k @ r_mat @ vb_k.T
            else:
                s_a2 = s_a * s_a
                s_b2 = s_b * s_b
                mean_sa2 = math.fsum(s_a2.tolist()) / float(used_rank)
                mean_sb2 = math.fsum(s_b2.tolist()) / float(used_rank)
                s_a_max = float(s_a[0]) if s_a.size > 0 else 0.0
                s_b_max = float(s_b[0]) if s_b.size > 0 else 0.0
                log_gamma = math.log(gamma)
                log_ga = log_gamma + math.log(mean_sa2) if mean_sa2 > 0.0 else log_gamma
                log_gb = log_gamma + math.log(mean_sb2) if mean_sb2 > 0.0 else log_gamma
                log_ratio_a = log_ga - 2.0 * math.log(s_a_max) if s_a_max > 0.0 else math.inf
                log_ratio_b = log_gb - 2.0 * math.log(s_b_max) if s_b_max > 0.0 else math.inf

                if (
                    log_ga > _LOG_MAX_F64
                    or log_gb > _LOG_MAX_F64
                    or (log_ratio_a > _LOG_GAMMA_INF_RATIO and log_ratio_b > _LOG_GAMMA_INF_RATIO)
                ):
                    x_tilde = u_a_r * s_a[None, :]
                    y_tilde = u_b_r * s_b[None, :]
                    c_tilde = _safe_matmul(x_tilde.T, y_tilde)
                    u_r, s_r, vt_r = np.linalg.svd(c_tilde, full_matrices=False)
                    r_mat, det_r, chiral_gap = _kabsch_rotation_and_gap(
                        u_r,
                        s_r,
                        vt_r,
                        proper_rotation=proper_rot,
                        log_sigma_scale=log_xy_scale,
                    )
                    orth_defect = _orthogonality_defect(r_mat)
                    m_k_unit = va_k @ r_mat @ vb_k.T
                else:
                    log_ga_eff = max(log_ga, _LOG_MIN_F64)
                    log_gb_eff = max(log_gb, _LOG_MIN_F64)
                    log_da = _log_damped_s2(s_a, log_ga_eff)
                    log_db = _log_damped_s2(s_b, log_gb_eff)

                    w_a_inv = np.exp(-0.5 * alpha * log_da)
                    w_b_pos = np.exp(0.5 * alpha * log_db)

                    s_w_a = np.zeros_like(s_a)
                    pos_a = s_a > 0.0
                    if bool(np.any(pos_a)):
                        s_w_a[pos_a] = np.exp(np.log(s_a[pos_a]) - 0.5 * alpha * log_da[pos_a])

                    s_w_b = np.zeros_like(s_b)
                    pos_b = s_b > 0.0
                    if bool(np.any(pos_b)):
                        s_w_b[pos_b] = np.exp(np.log(s_b[pos_b]) - 0.5 * alpha * log_db[pos_b])

                    x_tilde = u_a_r * s_w_a[None, :]
                    y_tilde = u_b_r * s_w_b[None, :]
                    c_tilde = _safe_matmul(x_tilde.T, y_tilde)
                    u_r, s_r, vt_r = np.linalg.svd(c_tilde, full_matrices=False)
                    r_mat, det_r, chiral_gap = _kabsch_rotation_and_gap(
                        u_r,
                        s_r,
                        vt_r,
                        proper_rotation=proper_rot,
                        log_sigma_scale=(1.0 - alpha) * log_xy_scale,
                    )
                    orth_defect = _orthogonality_defect(r_mat)
                    m_k_unit = _safe_matmul(
                        _safe_matmul(va_k * w_a_inv[None, :], r_mat),
                        w_b_pos[:, None] * vb_k.T,
                    )
            z_k_unit = _safe_matmul(x_sub_u, m_k_unit)
    except np.linalg.LinAlgError as exc:
        raise XferError(f"Subspace Procrustes SVD failed: {exc}", code="xfer.linalg") from exc

    # Solve optimal scalar s in subspace (identical to full space since V_b^T V_b = I_k!)
    y_norm_sq = float(np.sum(y_unit * y_unit))
    y_norm_u = math.sqrt(y_norm_sq)
    z_max = float(np.max(np.abs(z_k_unit))) if z_k_unit.size > 0 else 0.0
    if z_max == 0.0:
        sz = 1.0
        z_s = z_k_unit
        z_norm_s_sq = 0.0
    else:
        sz = _pow2_scale(z_max)
        z_s = z_k_unit / sz
        z_norm_s_sq = float(np.sum(z_s * z_s))

    if optimal_scale_mode == "unit":
        scale_s = 1.0
        log_m_factor = alpha * log_ratio
        sgn_m = 1.0
        log_pred_factor = -(1.0 - alpha) * log_ratio
        sgn_pred = 1.0
    elif optimal_scale_mode == "frobenius":
        sgn_m = 1.0
        sgn_pred = 1.0
        has_s = z_norm_s_sq > 0.0 and y_norm_sq > 0.0
        log_su = (
            0.5 * (math.log(y_norm_sq) - math.log(z_norm_s_sq)) - math.log(sz)
            if has_s
            else -math.inf
        )
        if not math.isfinite(log_su):
            scale_s = 0.0
            log_m_factor = -math.inf
            log_pred_factor = -math.inf
        else:
            log_scale_s = (1.0 - alpha) * log_ratio + log_su
            if log_scale_s > _LOG_MAX_F64:
                raise XferError("Procrustes scale_s overflowed float64", code="xfer.overflow")
            scale_s = 0.0 if log_scale_s < -745.0 else _canonical_zero(math.exp(log_scale_s))
            log_m_factor = log_ratio + log_su
            log_pred_factor = log_su
    else:
        inner_s = float(np.sum(z_s * y_sub_u)) if z_norm_s_sq > 0.0 else 0.0
        s_u_scaled = (inner_s / z_norm_s_sq) if z_norm_s_sq > 0.0 else 0.0
        if proper_rot and (eff_k % 2 == 1) and s_u_scaled < 0.0:
            s_u_scaled = 0.0
        sgn_m = 1.0 if s_u_scaled >= 0.0 else -1.0
        sgn_pred = sgn_m
        abs_su_scaled = abs(s_u_scaled)
        if abs_su_scaled == 0.0:
            scale_s = 0.0
            log_m_factor = -math.inf
            log_pred_factor = -math.inf
        else:
            log_su = math.log(abs_su_scaled) - math.log(sz)
            log_scale_s = (1.0 - alpha) * log_ratio + log_su
            if log_scale_s > _LOG_MAX_F64:
                raise XferError("Procrustes scale_s overflowed float64", code="xfer.overflow")
            scale_s = (
                0.0
                if log_scale_s < -745.0
                else _canonical_zero(math.copysign(math.exp(log_scale_s), sgn_m))
            )
            log_m_factor = log_ratio + log_su
            log_pred_factor = log_su

    # Materialize compact (eff_k, eff_k) core matrix stably (NEVER forming d x d!)
    if not math.isfinite(log_m_factor):
        m_k_mat = np.zeros((eff_k, eff_k), dtype=np.float64)
    else:
        m_u_max = float(np.max(np.abs(m_k_unit)))
        if m_u_max == 0.0:
            m_k_mat = np.zeros((eff_k, eff_k), dtype=np.float64)
        else:
            log_m_max = log_m_factor + math.log(m_u_max)
            if log_m_max > _LOG_MAX_F64:
                raise XferError("Procrustes matrix_m overflowed float64", code="xfer.overflow")
            if log_m_max < -745.0:
                m_k_mat = np.zeros((eff_k, eff_k), dtype=np.float64)
            else:
                sm = _pow2_scale(m_u_max)
                m_k_mat = (m_k_unit / sm) * math.copysign(
                    math.exp(log_m_factor + math.log(sm)), sgn_m
                )

    # Exact full-space reconstruction error via (n, eff_k) @ (eff_k, d_tgt) = (n, d_tgt)
    if not math.isfinite(log_pred_factor) or z_norm_s_sq == 0.0:
        diff_norm_u = y_norm_u
        rel_mse = 1.0
    else:
        log_pred_s = log_pred_factor + math.log(sz)
        if log_pred_s > 350.0:
            z_norm_s = math.sqrt(z_norm_s_sq)
            log_rel = 2.0 * (log_pred_s + math.log(z_norm_s) - math.log(y_norm_u))
            if log_rel > _LOG_MAX_F64:
                raise XferError("Procrustes relative MSE overflowed float64", code="xfer.overflow")
            rel_mse = math.exp(log_rel)
            diff_norm_u = math.sqrt(rel_mse * y_norm_sq)
        elif log_pred_s < -350.0:
            diff_norm_u = y_norm_u
            rel_mse = 1.0
        else:
            pred_s = math.copysign(math.exp(log_pred_s), sgn_pred)
            common = max(1.0, abs(pred_s))
            pred_full = (z_s * (pred_s / common)) @ v_b.T
            diff_scaled = pred_full - (y_unit / common)
            diff_norm_scaled = float(np.linalg.norm(diff_scaled, ord="fro"))
            diff_norm_u = diff_norm_scaled * common
            rel_mse = (diff_norm_u / y_norm_u) ** 2 if y_norm_u > 0.0 else 0.0

    fit_rel_mse = _canonical_zero(rel_mse)
    fit_r2 = _canonical_zero(1.0 - fit_rel_mse)

    if diff_norm_u == 0.0:
        fit_rmse = 0.0
        fit_mse_out: float | None = 0.0
    else:
        log_rmse = math.log(y_scale) + math.log(diff_norm_u) - 0.5 * math.log(float(n * d_tgt))
        if log_rmse > _LOG_MAX_F64:
            raise XferError("Procrustes fit RMSE overflowed float64", code="xfer.overflow")
        fit_rmse = 0.0 if log_rmse < -745.0 else _canonical_zero(math.exp(log_rmse))
        log_mse = 2.0 * log_rmse
        if log_mse > _LOG_MAX_F64:
            fit_mse_out = None
        elif log_mse < -745.0:
            fit_mse_out = 0.0
        else:
            fit_mse_out = _canonical_zero(math.exp(log_mse))

    return ProcrustesMap(
        mu_source=mu_src,
        mu_target=mu_tgt,
        matrix_m=m_k_mat,
        scale_s=_canonical_zero(scale_s),
        whitening_alpha=alpha,
        damping_gamma=gamma,
        orthogonality_defect=orth_defect,
        fit_mse=fit_mse_out,
        fit_rmse=fit_rmse,
        fit_relative_mse=fit_rel_mse,
        fit_r2=fit_r2,
        rank=used_rank,
        optimal_scale_mode=optimal_scale_mode,
        source_dim=d_src,
        target_dim=d_tgt,
        n_samples=n,
        proper_rotation=proper_rot,
        det_r=det_r,
        chiral_reflection_gap=chiral_gap,
        source_basis=v_a,
        target_basis=v_b,
        subspace_dim=eff_k,
    )


def _apply_linear_operator(
    diff: NDArray[np.float64],
    pmap: ProcrustesMap,
) -> NDArray[np.float64]:
    """Compute ``diff @ M`` supporting both dense and subspace-factored ProcrustesMap."""
    if pmap.source_basis is not None and pmap.target_basis is not None:
        proj = _safe_matmul(diff, pmap.source_basis)
        core = _safe_matmul(proj, pmap.matrix_m)
        return _safe_matmul(core, pmap.target_basis.T)
    return _safe_matmul(diff, pmap.matrix_m)


def apply_procrustes_map(h_source: Any, pmap: ProcrustesMap) -> NDArray[np.float64]:
    """Apply a fitted :class:`ProcrustesMap`: ``mu_target + (h_source - mu_source) @ M``."""
    if not isinstance(pmap, ProcrustesMap):
        raise XferError(
            f"pmap must be a ProcrustesMap, got {type(pmap).__name__}",
            code="xfer.invalid",
        )
    arr = _to_f64_array(h_source, "h_source")
    was_1d = arr.ndim == 1
    if was_1d:
        h2 = arr.reshape(1, -1)
    elif arr.ndim == 2:
        h2 = arr
    else:
        raise XferError(
            f"h_source must be 1-D or 2-D, got shape {arr.shape}",
            code="xfer.invalid",
        )
    if int(h2.shape[1]) != pmap.source_dim:
        raise XferError(
            f"h_source trailing dimension ({h2.shape[1]}) must match "
            f"pmap.source_dim ({pmap.source_dim})",
            code="xfer.shape_mismatch",
        )

    # Subtract mu_source safely at extreme scales
    h_max = float(np.max(np.abs(h2)))
    mu_s_max = float(np.max(np.abs(pmap.mu_source)))
    common_max = max(h_max, mu_s_max)
    if common_max == 0.0:
        mapped = np.zeros((h2.shape[0], pmap.target_dim), dtype=np.float64)
    elif common_max > 1e100 or common_max < 1e-100:
        s_in = _pow2_scale(common_max)
        diff_u = (h2 / s_in) - (pmap.mu_source / s_in)[None, :]
        prod_u = _apply_linear_operator(diff_u, pmap)
        mapped = _safe_scale(prod_u, s_in)
    else:
        diff = h2 - pmap.mu_source[None, :]
        mapped = _apply_linear_operator(diff, pmap)

    # Add mu_target safely
    m_max = float(np.max(np.abs(mapped)))
    mu_t_max = float(np.max(np.abs(pmap.mu_target)))
    out_max = max(m_max, mu_t_max)
    if out_max > 1e100:
        s_out = _pow2_scale(out_max)
        sum_u = (mapped / s_out) + (pmap.mu_target / s_out)[None, :]
        out = _safe_scale(sum_u, s_out)
    else:
        out = mapped + pmap.mu_target[None, :]
        if not bool(np.all(np.isfinite(out))):
            raise XferError("apply_procrustes_map output overflowed float64", code="xfer.overflow")

    out = np.where(out == 0.0, 0.0, out)
    if was_1d:
        return np.ascontiguousarray(out.reshape(pmap.target_dim), dtype=np.float64)
    return np.ascontiguousarray(out, dtype=np.float64)


# --------------------------------------------------------------------------- 2. Trajectory maps


@dataclass(frozen=True)
class LayerAlignmentEntry:
    """Single paired layer alignment entry within a :class:`TrajectoryAlignment`."""

    recipient_layer: int
    donor_layer: int
    procrustes_map: ProcrustesMap
    geometry_report: GeometricCleanlinessReport
    auto_whitened: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "auto_whitened": self.auto_whitened,
            "donor_layer": self.donor_layer,
            "geometry_report": self.geometry_report.to_json(),
            "procrustes_map": self.procrustes_map.to_json(),
            "recipient_layer": self.recipient_layer,
        }


@dataclass(frozen=True)
class TrajectoryAlignment:
    """Multi-layer contiguous trajectory alignment with preflight sink-collapse handling."""

    entries: tuple[LayerAlignmentEntry, ...]
    layer_mapping: tuple[tuple[int, int], ...]
    donor_num_layers: int
    recipient_num_layers: int
    effective_whitening_alphas: tuple[float, ...]
    any_sink_collapse_detected: bool
    mean_fit_r2: float
    max_orthogonality_defect: float
    alignment_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "alignment_digest": self.alignment_digest,
            "any_sink_collapse_detected": self.any_sink_collapse_detected,
            "donor_num_layers": self.donor_num_layers,
            "effective_whitening_alphas": list(self.effective_whitening_alphas),
            "entries": [e.to_json() for e in self.entries],
            "layer_mapping": [list(pair) for pair in self.layer_mapping],
            "max_orthogonality_defect": self.max_orthogonality_defect,
            "mean_fit_r2": self.mean_fit_r2,
            "recipient_num_layers": self.recipient_num_layers,
        }


def fit_trajectory_maps(
    donor_layer_states: Sequence[Any],
    recipient_layer_states: Sequence[Any],
    *,
    whitening_alpha: float = 0.0,
    damping_gamma: float = 1e-3,
    rank: int | None = None,
    optimal_scale_mode: Literal["pythagorean", "frobenius", "unit"] = "pythagorean",
    auto_whiten_on_sink: bool = True,
    sink_pr_threshold: float = 2.0,
    recipient_layer_indices: Sequence[int] | None = None,
    subspace_dim: int | None = None,
    subspace_oversample: int = 8,
    subspace_seed: int = 0,
    proper_rotation: bool = False,
) -> TrajectoryAlignment:
    """Proportionally align a contiguous band of layers from donor to recipient.

    Maps each recipient layer ``l_B`` to donor layer
    ``l_A = round(l_B * (L_A - 1) / (L_B - 1))`` (or ``0`` when ``L_B == 1``). When
    ``auto_whiten_on_sink=True`` and :func:`audit_geometric_cleanliness` detects attention-sink
    collapse (``PR < sink_pr_threshold``), automatically activates ``whitening_alpha=0.5``.

    When ``subspace_dim`` is provided, projects each paired donor/recipient layer into its
    top-``k`` principal orthonormal basis via fast thin SVD / randomized range finding
    (never forming a dense ``d x d`` matrix) and solves Procrustes inside the ``k``-dim subspace.
    """
    if isinstance(donor_layer_states, str | bytes) or not isinstance(donor_layer_states, Sequence):
        raise XferError(
            "donor_layer_states must be a non-empty sequence of 2-D arrays",
            code="xfer.invalid",
        )
    if isinstance(recipient_layer_states, str | bytes) or not isinstance(
        recipient_layer_states, Sequence
    ):
        raise XferError(
            "recipient_layer_states must be a non-empty sequence of 2-D arrays",
            code="xfer.invalid",
        )
    l_a = len(donor_layer_states)
    l_b = len(recipient_layer_states)
    if l_a < 1 or l_b < 1:
        raise XferError(
            "donor_layer_states and recipient_layer_states must each contain >= 1 layer",
            code="xfer.invalid",
        )

    base_alpha = _check_unit_float(whitening_alpha, "whitening_alpha")
    gamma = _check_nonneg_float(damping_gamma, "damping_gamma")
    if base_alpha > 0.0 and gamma <= 0.0:
        raise XferError(
            f"damping_gamma must be > 0 when whitening_alpha > 0, got {gamma!r}",
            code="xfer.invalid",
        )
    _check_bool(auto_whiten_on_sink, "auto_whiten_on_sink")
    proper_rot = _check_bool(proper_rotation, "proper_rotation")
    pr_thresh = _check_pos_float(sink_pr_threshold, "sink_pr_threshold")

    sub_dim_req: int | None = None
    sub_oversample = _check_int(subspace_oversample, "subspace_oversample", min_value=0)
    sub_seed = _check_int(subspace_seed, "subspace_seed", min_value=0)
    if subspace_dim is not None:
        sub_dim_req = _check_int(subspace_dim, "subspace_dim", min_value=1)

    donor_mats = [
        _as_2d_matrix(st, f"donor_layer_states[{i}]", min_rows=2, min_cols=1)
        for i, st in enumerate(donor_layer_states)
    ]
    recip_mats = [
        _as_2d_matrix(st, f"recipient_layer_states[{i}]", min_rows=2, min_cols=1)
        for i, st in enumerate(recipient_layer_states)
    ]

    n_ref = int(donor_mats[0].shape[0])
    for i, m in enumerate(donor_mats):
        if int(m.shape[0]) != n_ref:
            raise XferError(
                f"donor_layer_states[{i}] rows ({m.shape[0]}) != {n_ref}",
                code="xfer.shape_mismatch",
            )
    for i, m in enumerate(recip_mats):
        if int(m.shape[0]) != n_ref:
            raise XferError(
                f"recipient_layer_states[{i}] rows ({m.shape[0]}) != {n_ref}",
                code="xfer.shape_mismatch",
            )

    if recipient_layer_indices is None:
        target_indices = list(range(l_b))
    else:
        if isinstance(recipient_layer_indices, str | bytes) or not isinstance(
            recipient_layer_indices, Sequence
        ):
            raise XferError(
                "recipient_layer_indices must be a non-empty sequence of ints",
                code="xfer.invalid",
            )
        target_indices = [
            _check_int(idx, f"recipient_layer_indices[{i}]", min_value=0, max_value=l_b - 1)
            for i, idx in enumerate(recipient_layer_indices)
        ]
        if not target_indices:
            raise XferError("recipient_layer_indices must be non-empty", code="xfer.invalid")

    entries: list[LayerAlignmentEntry] = []
    mapping_pairs: list[tuple[int, int]] = []
    eff_alphas: list[float] = []

    for step_idx, idx_b in enumerate(target_indices):
        idx_a = 0 if l_b == 1 else round(idx_b * (l_a - 1) / (l_b - 1))
        d_src = int(donor_mats[idx_a].shape[1])
        d_tgt = int(recip_mats[idx_b].shape[1])
        if proper_rot:
            if d_src != d_tgt:
                raise XferError(
                    f"proper_rotation=True requires square dimensions for layer pair "
                    f"({idx_a}, {idx_b}) (source_dim={d_src} != target_dim={d_tgt})",
                    code="xfer.invalid",
                )
            if sub_dim_req is not None and min(sub_dim_req, n_ref, d_src, d_tgt) < d_src:
                raise XferError(
                    f"proper_rotation=True requires full-dimension subspace for layer pair "
                    f"({idx_a}, {idx_b}) (effective subspace_dim="
                    f"{min(sub_dim_req, n_ref, d_src, d_tgt)} < dim={d_src})",
                    code="xfer.invalid",
                )
        if sub_dim_req is not None and sub_dim_req > min(d_src, d_tgt):
            raise XferError(
                f"subspace_dim ({sub_dim_req}) exceeds min(d_src={d_src}, d_tgt={d_tgt}) "
                f"for layer pair ({idx_a}, {idx_b})",
                code="xfer.invalid",
            )
        geom = audit_geometric_cleanliness(
            donor_mats[idx_a],
            recip_mats[idx_b],
            sink_pr_threshold=pr_thresh,
        )
        auto_whitened = auto_whiten_on_sink and geom.sink_collapse_detected and base_alpha == 0.0
        eff_alpha = 0.5 if auto_whitened else base_alpha
        eff_gamma = 1e-3 if (auto_whitened and gamma == 0.0) else gamma
        if sub_dim_req is not None:
            pmap = _fit_subspace_procrustes_map(
                donor_mats[idx_a],
                recip_mats[idx_b],
                subspace_dim=sub_dim_req,
                subspace_oversample=sub_oversample,
                subspace_seed=sub_seed + 2 * step_idx,
                whitening_alpha=eff_alpha,
                damping_gamma=eff_gamma,
                rank=rank,
                optimal_scale_mode=optimal_scale_mode,
                proper_rotation=proper_rot,
            )
        else:
            pmap = fit_procrustes_map(
                donor_mats[idx_a],
                recip_mats[idx_b],
                whitening_alpha=eff_alpha,
                damping_gamma=eff_gamma,
                rank=rank,
                optimal_scale_mode=optimal_scale_mode,
                proper_rotation=proper_rot,
            )
        entries.append(
            LayerAlignmentEntry(
                recipient_layer=idx_b,
                donor_layer=idx_a,
                procrustes_map=pmap,
                geometry_report=geom,
                auto_whitened=auto_whitened,
            )
        )
        mapping_pairs.append((idx_b, idx_a))
        eff_alphas.append(eff_alpha)

    any_sink = any(e.geometry_report.sink_collapse_detected for e in entries)
    mean_r2 = _canonical_zero(
        math.fsum(e.procrustes_map.fit_r2 for e in entries) / float(len(entries))
    )
    max_orth = _canonical_zero(max(e.procrustes_map.orthogonality_defect for e in entries))

    digest = canonical_digest(
        {
            "any_sink_collapse_detected": any_sink,
            "donor_num_layers": l_a,
            "effective_whitening_alphas": eff_alphas,
            "entry_digests": [e.procrustes_map.map_digest for e in entries],
            "layer_mapping": [list(p) for p in mapping_pairs],
            "max_orthogonality_defect": max_orth,
            "mean_fit_r2": mean_r2,
            "recipient_num_layers": l_b,
        }
    )

    return TrajectoryAlignment(
        entries=tuple(entries),
        layer_mapping=tuple(mapping_pairs),
        donor_num_layers=l_a,
        recipient_num_layers=l_b,
        effective_whitening_alphas=tuple(eff_alphas),
        any_sink_collapse_detected=any_sink,
        mean_fit_r2=mean_r2,
        max_orthogonality_defect=max_orth,
        alignment_digest=digest,
    )


# --------------------------------------------------------------------------- 3. N-Model Cycle Check


@dataclass(frozen=True)
class CycleConsistencyReport:
    """Exact N-model canonical-space cycle consistency and chained triangle-bound report."""

    model_names: tuple[str, ...]
    dim: int
    n_models: int
    n_triples_checked: int
    self_defects: Mapping[str, float]
    max_self_defect: float
    max_orthogonality_defect: float
    max_cycle_defect: float
    worst_triple: tuple[str, str, str] | None
    chained_triangle_bound: float
    tolerance: float
    consistent: bool
    report_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "chained_triangle_bound": self.chained_triangle_bound,
            "consistent": self.consistent,
            "dim": self.dim,
            "max_cycle_defect": self.max_cycle_defect,
            "max_orthogonality_defect": self.max_orthogonality_defect,
            "max_self_defect": self.max_self_defect,
            "model_names": list(self.model_names),
            "n_models": self.n_models,
            "n_triples_checked": self.n_triples_checked,
            "report_digest": self.report_digest,
            "self_defects": dict(self.self_defects),
            "tolerance": self.tolerance,
            "worst_triple": None if self.worst_triple is None else list(self.worst_triple),
        }


def check_n_model_cycle_consistency(
    canonical_maps: Mapping[str, Any],
    *,
    tol: float = 1e-6,
) -> CycleConsistencyReport:
    """Verify exact N-model cycle consistency across orthogonal canonical maps ``Omega_m``.

    Given square maps ``Omega_m`` (each mapping model ``m`` to a shared canonical space),
    defines pairwise transfer ``T_{a->b} = Omega_a @ Omega_b^T`` and verifies:

    * Self-consistency: ``||T_{m->m} - I||_F`` for every model ``m``;
    * Triple composition: ``||T_{a->b} T_{b->c} - T_{a->c}||_F`` for every ordered triple
      ``(a, b, c)``;
    * Exact chained spectral-Frobenius bound:
      ``||T_{a->b} T_{b->c} - T_{a->c}||_F <=
      ||Omega_a||_2 ||Omega_b^T Omega_b - I||_F ||Omega_c||_2``.
    """
    if not isinstance(canonical_maps, Mapping) or len(canonical_maps) < 2:
        raise XferError(
            "canonical_maps must be a mapping of at least 2 model_name -> square matrix entries",
            code="xfer.invalid",
        )
    tol_f = _check_pos_float(tol, "tol")

    names = sorted(_check_str(k, "canonical_maps key") for k in canonical_maps)
    mats: dict[str, NDArray[np.float64]] = {}
    dim: int | None = None
    for name in names:
        raw_entry = canonical_maps[name]
        if isinstance(raw_entry, ProcrustesMap):
            mat = raw_entry.dense_matrix()
        else:
            mat = _as_2d_matrix(raw_entry, f"canonical_maps[{name!r}]", min_rows=1)
        if mat.shape[0] != mat.shape[1]:
            raise XferError(
                f"canonical_maps[{name!r}] must be square, got shape {mat.shape}",
                code="xfer.shape_mismatch",
            )
        if dim is None:
            dim = int(mat.shape[0])
        elif int(mat.shape[0]) != dim:
            raise XferError(
                f"canonical_maps[{name!r}] dim ({mat.shape[0]}) != expected dim ({dim})",
                code="xfer.shape_mismatch",
            )
        mats[name] = mat

    assert dim is not None
    eye = np.eye(dim, dtype=np.float64)

    self_defects: dict[str, float] = {}
    orth_defects: dict[str, float] = {}
    spec_norms: dict[str, float] = {}
    for name in names:
        om = mats[name]
        t_mm = _safe_matmul(om, om.T)
        self_defects[name] = _canonical_zero(_safe_fro_norm(t_mm - eye))
        orth_defects[name] = _canonical_zero(_safe_fro_norm(_safe_matmul(om.T, om) - eye))
        s_om = float(np.max(np.abs(om)))
        if s_om == 0.0:
            spec_norms[name] = 0.0
        else:
            sc = _pow2_scale(s_om)
            sv = np.linalg.svd(om / sc, compute_uv=False)
            spec_norms[name] = _canonical_zero(sc * float(sv[0]))

    # Precompute pairwise T_{a->b} = Omega_a @ Omega_b^T
    pair_t: dict[tuple[str, str], NDArray[np.float64]] = {}
    for a in names:
        for b in names:
            pair_t[(a, b)] = _safe_matmul(mats[a], mats[b].T)

    max_cycle = 0.0
    worst_triple: tuple[str, str, str] | None = None
    chained_bound = 0.0
    n_triples = 0

    for a in names:
        for b in names:
            for c in names:
                n_triples += 1
                composed = _safe_matmul(pair_t[(a, b)], pair_t[(b, c)])
                direct = pair_t[(a, c)]
                defect = _canonical_zero(_safe_fro_norm(composed - direct))
                bound_abc = _canonical_zero(spec_norms[a] * orth_defects[b] * spec_norms[c])
                if not (math.isfinite(defect) and math.isfinite(bound_abc)):
                    raise XferError(
                        "cycle consistency defect overflowed float64", code="xfer.overflow"
                    )
                if bound_abc > chained_bound:
                    chained_bound = bound_abc
                if worst_triple is None or defect > max_cycle:
                    max_cycle = defect
                    worst_triple = (a, b, c)

    max_self = _canonical_zero(max(self_defects.values()))
    max_orth = _canonical_zero(max(orth_defects.values()))
    consistent = max_self <= tol_f and max_cycle <= tol_f

    payload: dict[str, Any] = {
        "chained_triangle_bound": chained_bound,
        "consistent": consistent,
        "dim": dim,
        "max_cycle_defect": max_cycle,
        "max_orthogonality_defect": max_orth,
        "max_self_defect": max_self,
        "model_names": names,
        "n_models": len(names),
        "n_triples_checked": n_triples,
        "self_defects": self_defects,
        "tolerance": tol_f,
        "worst_triple": None if worst_triple is None else list(worst_triple),
    }
    digest = canonical_digest(payload)

    return CycleConsistencyReport(
        model_names=tuple(names),
        dim=dim,
        n_models=len(names),
        n_triples_checked=n_triples,
        self_defects=MappingProxyType(self_defects),
        max_self_defect=max_self,
        max_orthogonality_defect=max_orth,
        max_cycle_defect=max_cycle,
        worst_triple=worst_triple,
        chained_triangle_bound=chained_bound,
        tolerance=tol_f,
        consistent=consistent,
        report_digest=digest,
    )


# --------------------------------------------------------------------------- 4. Causal Interface


@dataclass(frozen=True)
class CausalInterface:
    """Typed, intervention-verified reusable causal contract fitted once per recipient.

    Allows multiple independently built :class:`CausalCapabilityModule` instances to plug into
    the same canonical interface and compose end-to-end without refitting per capability.
    """

    interface_id: str
    canonical_dim: int
    recipient_dim: int
    recipient_to_canonical: ProcrustesMap
    canonical_to_recipient: ProcrustesMap
    roundtrip_mse: float | None
    roundtrip_r2: float
    intervention_sensitivity_score: float
    invariance_defect: float
    verified_capabilities: tuple[str, ...] = ()
    interface_digest: str = ""

    def __post_init__(self) -> None:
        _check_str(self.interface_id, "interface_id")
        if not isinstance(self.recipient_to_canonical, ProcrustesMap) or not isinstance(
            self.canonical_to_recipient, ProcrustesMap
        ):
            raise XferError(
                "CausalInterface maps must be ProcrustesMap instances",
                code="xfer.invalid",
            )
        if (
            self.recipient_to_canonical.source_dim != self.recipient_dim
            or self.recipient_to_canonical.target_dim != self.canonical_dim
            or self.canonical_to_recipient.source_dim != self.canonical_dim
            or self.canonical_to_recipient.target_dim != self.recipient_dim
        ):
            raise XferError(
                "CausalInterface map dimensions are inconsistent with recipient_dim/canonical_dim",
                code="xfer.shape_mismatch",
            )
        checked_caps = tuple(
            _check_str(c, "verified_capability") for c in self.verified_capabilities
        )
        object.__setattr__(self, "verified_capabilities", checked_caps)
        if not self.interface_digest:
            digest = canonical_digest(self._digest_payload())
            object.__setattr__(self, "interface_digest", digest)

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "canonical_dim": self.canonical_dim,
            "canonical_to_recipient_digest": self.canonical_to_recipient.map_digest,
            "interface_id": self.interface_id,
            "intervention_sensitivity_score": self.intervention_sensitivity_score,
            "invariance_defect": self.invariance_defect,
            "recipient_dim": self.recipient_dim,
            "recipient_to_canonical_digest": self.recipient_to_canonical.map_digest,
            "roundtrip_mse": self.roundtrip_mse,
            "roundtrip_r2": self.roundtrip_r2,
            "verified_capabilities": list(self.verified_capabilities),
        }

    def with_verified_capabilities(self, capability_names: Sequence[str]) -> CausalInterface:
        """Return a new frozen :class:`CausalInterface` recording verified capability names."""
        if isinstance(capability_names, str | bytes) or not isinstance(capability_names, Sequence):
            raise XferError("capability_names must be a sequence of str", code="xfer.invalid")
        merged = sorted(
            set(self.verified_capabilities)
            | {_check_str(n, "capability_name") for n in capability_names}
        )
        return CausalInterface(
            interface_id=self.interface_id,
            canonical_dim=self.canonical_dim,
            recipient_dim=self.recipient_dim,
            recipient_to_canonical=self.recipient_to_canonical,
            canonical_to_recipient=self.canonical_to_recipient,
            roundtrip_mse=self.roundtrip_mse,
            roundtrip_r2=self.roundtrip_r2,
            intervention_sensitivity_score=self.intervention_sensitivity_score,
            invariance_defect=self.invariance_defect,
            verified_capabilities=tuple(merged),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "canonical_dim": self.canonical_dim,
            "canonical_to_recipient": self.canonical_to_recipient.to_json(),
            "interface_digest": self.interface_digest,
            "interface_id": self.interface_id,
            "intervention_sensitivity_score": self.intervention_sensitivity_score,
            "invariance_defect": self.invariance_defect,
            "recipient_dim": self.recipient_dim,
            "recipient_to_canonical": self.recipient_to_canonical.to_json(),
            "roundtrip_mse": self.roundtrip_mse,
            "roundtrip_r2": self.roundtrip_r2,
            "verified_capabilities": list(self.verified_capabilities),
        }


CausalABI = CausalInterface


@dataclass(frozen=True)
class CausalCapabilityModule:
    """Independently built capability operating strictly inside a canonical interface space."""

    name: str
    canonical_dim: int
    transform: Callable[[NDArray[np.float64]], Any]
    donor_id: str = "independent"
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _check_str(self.name, "CausalCapabilityModule.name")
        _check_int(self.canonical_dim, "CausalCapabilityModule.canonical_dim", min_value=1)
        if not callable(self.transform):
            raise XferError(
                "CausalCapabilityModule.transform must be callable",
                code="xfer.invalid",
            )
        _check_str(self.donor_id, "CausalCapabilityModule.donor_id")
        _check_str(self.description, "CausalCapabilityModule.description", allow_empty=True)
        if not isinstance(self.metadata, Mapping):
            raise XferError(
                "CausalCapabilityModule.metadata must be a mapping",
                code="xfer.invalid",
            )
        object.__setattr__(self, "metadata", _deep_freeze_metadata(self.metadata))

    def to_json(self) -> dict[str, Any]:
        return {
            "canonical_dim": self.canonical_dim,
            "description": self.description,
            "donor_id": self.donor_id,
            "metadata": _unfreeze_metadata(self.metadata),
            "name": self.name,
        }


@dataclass(frozen=True)
class CausalCompositionReport:
    """End-to-end composition report for multiple capabilities plugged into one CausalInterface."""

    interface_id: str
    capability_names: tuple[str, ...]
    n_samples: int
    canonical_dim: int
    recipient_dim: int
    composed_canonical_states: NDArray[np.float64]
    composed_recipient_states: NDArray[np.float64]
    composed_outputs: NDArray[np.float64] | None
    per_step_canonical_deltas: tuple[float, ...]
    intervention_propagation_score: float
    single_capability_errors: Mapping[str, float]
    composed_error: float | None
    composition_gain_over_singles: float | None
    composition_beats_all_singles: bool | None
    report_digest: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "composed_canonical_states", _freeze_array(self.composed_canonical_states)
        )
        object.__setattr__(
            self, "composed_recipient_states", _freeze_array(self.composed_recipient_states)
        )
        if self.composed_outputs is not None:
            object.__setattr__(self, "composed_outputs", _freeze_array(self.composed_outputs))

    def to_json(self) -> dict[str, Any]:
        return {
            "canonical_dim": self.canonical_dim,
            "capability_names": list(self.capability_names),
            "composed_canonical_states": self.composed_canonical_states.tolist(),
            "composed_error": self.composed_error,
            "composed_outputs": (
                None if self.composed_outputs is None else self.composed_outputs.tolist()
            ),
            "composed_recipient_states": self.composed_recipient_states.tolist(),
            "composition_beats_all_singles": self.composition_beats_all_singles,
            "composition_gain_over_singles": self.composition_gain_over_singles,
            "interface_id": self.interface_id,
            "intervention_propagation_score": self.intervention_propagation_score,
            "n_samples": self.n_samples,
            "per_step_canonical_deltas": list(self.per_step_canonical_deltas),
            "recipient_dim": self.recipient_dim,
            "report_digest": self.report_digest,
            "single_capability_errors": dict(self.single_capability_errors),
        }


def _evaluate_intervention_propagation(
    z_base: NDArray[np.float64],
    interface: CausalInterface,
    *,
    recipient_readout: Callable[[NDArray[np.float64]], Any] | None,
    intervention_scale: float,
) -> tuple[float, float]:
    """Perturb canonical coordinates and measure ``(invariance_defect, sensitivity_score)``."""
    n, d_canon = int(z_base.shape[0]), int(z_base.shape[1])
    z_max = float(np.max(np.abs(z_base))) if z_base.size > 0 else 0.0
    z_unit, _, z_scale = _center_scaled(z_base)
    max_safe_step = 0.25 * sys.float_info.max
    if z_scale > 0.0:
        rms_u = math.sqrt(math.fsum((z_unit * z_unit).ravel().tolist()) / float(n * d_canon))
        log_step = math.log(intervention_scale) + math.log(z_scale) + math.log(max(rms_u, 1e-6))
        if log_step > math.log(max_safe_step):
            step = max_safe_step
        elif log_step < math.log(1e-12):
            step = 1e-12
        else:
            step = math.exp(log_step)
    else:
        step = min(intervention_scale, max_safe_step)
    # Keep z_base + delta_z strictly inside float64 range even when z_base is at 1e308
    use_inward_sign = z_max > 0.5 * sys.float_info.max or (z_max + step) > 0.9 * sys.float_info.max
    if use_inward_sign and z_max > 0.0:
        step = min(step, 0.25 * z_max)

    h_base = apply_procrustes_map(z_base, interface.canonical_to_recipient)
    z_rt_base = apply_procrustes_map(h_base, interface.recipient_to_canonical)

    y_base: NDArray[np.float64] | None = None
    y_base_u, y_base_log = 0.0, 0.0
    if recipient_readout is not None:
        y_base = _to_f64_array(recipient_readout(h_base.copy()), "recipient_readout(h_base)")
        y_base_u, y_base_log = _safe_fro_norm_log(y_base)

    # Probe every canonical coordinate (cap at 32 evenly spaced directions for huge dims)
    n_dirs = min(d_canon, 32)
    dir_indices = (
        list(range(d_canon))
        if d_canon <= 32
        else [round(i * (d_canon - 1) / (n_dirs - 1)) for i in range(n_dirs)]
    )

    max_defect = 0.0
    sens_scores: list[float] = []
    log_expected_delta = math.log(step) + 0.5 * math.log(float(n)) if step > 0.0 else -math.inf
    log_base_ref = 0.0 if y_base_u == 0.0 else max(0.0, math.log(y_base_u) + y_base_log)
    log_active_tol = math.log(1e-12) + log_base_ref

    for k in dir_indices:
        delta_z = np.zeros_like(z_base)
        if use_inward_sign:
            delta_z[:, k] = np.where(z_base[:, k] >= 0.0, -step, step)
        else:
            delta_z[:, k] = step
        z_pert = z_base + delta_z
        h_pert = apply_procrustes_map(z_pert, interface.canonical_to_recipient)
        z_rt_pert = apply_procrustes_map(h_pert, interface.recipient_to_canonical)

        m_scale = max(
            float(np.max(np.abs(z_rt_pert))),
            float(np.max(np.abs(z_rt_base))),
            float(np.max(np.abs(delta_z))),
        )
        if m_scale == 0.0:
            err_u, err_log = 0.0, 0.0
        else:
            sc_m = _pow2_scale(m_scale)
            err_s = ((z_rt_pert / sc_m) - (z_rt_base / sc_m)) - (delta_z / sc_m)
            eu, el = _safe_fro_norm_log(err_s)
            err_u, err_log = (0.0, 0.0) if eu == 0.0 else (eu, el + math.log(sc_m))

        if err_u == 0.0 or not math.isfinite(log_expected_delta):
            defect_k = 0.0
        else:
            log_defect_k = (math.log(err_u) + err_log) - log_expected_delta
            if log_defect_k > _LOG_MAX_F64:
                raise XferError(
                    "CausalInterface invariance_defect overflowed float64",
                    code="xfer.overflow",
                )
            defect_k = 0.0 if log_defect_k < -745.0 else math.exp(log_defect_k)
        if defect_k > max_defect:
            max_defect = defect_k
        fidelity_k = max(0.0, 1.0 - min(1.0, defect_k))

        if recipient_readout is not None and y_base is not None:
            y_pert = _to_f64_array(recipient_readout(h_pert.copy()), "recipient_readout(h_pert)")
            if y_pert.shape != y_base.shape:
                raise XferError(
                    f"recipient_readout output shape {y_pert.shape} != baseline {y_base.shape}",
                    code="xfer.shape_mismatch",
                )
            y_shift_u, y_shift_log = _safe_diff_fro_norm_log(y_pert, y_base)
            is_active = y_shift_u > 0.0 and (math.log(y_shift_u) + y_shift_log) > log_active_tol
            sens_scores.append(fidelity_k if is_active else 0.0)
        else:
            sens_scores.append(fidelity_k)

    sensitivity = _canonical_zero(math.fsum(sens_scores) / float(len(sens_scores)))
    return _canonical_zero(max_defect), min(1.0, max(0.0, sensitivity))


def fit_causal_interface(
    recipient_states: Any,
    canonical_states: Any,
    *,
    interface_id: str = "causal-abi-v1",
    whitening_alpha: float = 0.0,
    damping_gamma: float = 1e-3,
    rank: int | None = None,
    optimal_scale_mode: Literal["pythagorean", "frobenius", "unit"] = "pythagorean",
    recipient_readout: Callable[[NDArray[np.float64]], Any] | None = None,
    intervention_scale: float = 0.1,
) -> CausalInterface:
    """Fit and intervention-verify a reusable :class:`CausalInterface` once per recipient."""
    iface_id = _check_str(interface_id, "interface_id")
    int_scale = _check_pos_float(intervention_scale, "intervention_scale")
    if recipient_readout is not None and not callable(recipient_readout):
        raise XferError("recipient_readout must be callable or None", code="xfer.invalid")

    h_rec = _as_2d_matrix(recipient_states, "recipient_states", min_rows=2, min_cols=1)
    h_can = _as_2d_matrix(canonical_states, "canonical_states", min_rows=2, min_cols=1)
    if h_rec.shape[0] != h_can.shape[0]:
        raise XferError(
            f"canonical_states rows ({h_can.shape[0]}) must match "
            f"recipient_states rows ({h_rec.shape[0]})",
            code="xfer.shape_mismatch",
        )

    r2c = fit_procrustes_map(
        h_rec,
        h_can,
        whitening_alpha=whitening_alpha,
        damping_gamma=damping_gamma,
        rank=rank,
        optimal_scale_mode=optimal_scale_mode,
    )
    c2r = fit_procrustes_map(
        h_can,
        h_rec,
        whitening_alpha=whitening_alpha,
        damping_gamma=damping_gamma,
        rank=rank,
        optimal_scale_mode=optimal_scale_mode,
    )

    z_mapped = apply_procrustes_map(h_rec, r2c)
    h_rt = apply_procrustes_map(z_mapped, c2r)

    # Round-trip MSE & R^2 in scale-safe log coordinates
    h_unit, _, h_scale = _center_scaled(h_rec)
    if h_scale == 0.0:
        rt_mse: float | None = 0.0
        rt_r2 = 1.0
    else:
        d_u, d_log = _safe_diff_fro_norm_log(h_rt, h_rec)
        hc_u, hc_log_u = _safe_fro_norm_log(h_unit)
        hc_log = hc_log_u + math.log(h_scale)
        if d_u == 0.0:
            rt_rel = 0.0
            rt_mse = 0.0
        else:
            log_d = math.log(d_u) + d_log
            if hc_u > 0.0:
                log_hc = math.log(hc_u) + hc_log
                log_rt_rel = 2.0 * (log_d - log_hc)
                if log_rt_rel > _LOG_MAX_F64:
                    raise XferError(
                        "CausalInterface roundtrip_r2 overflowed float64",
                        code="xfer.overflow",
                    )
                rt_rel = 0.0 if log_rt_rel < -745.0 else math.exp(log_rt_rel)
            else:
                rt_rel = 0.0
            log_mse = 2.0 * log_d - math.log(float(h_rec.size))
            if log_mse > _LOG_MAX_F64:
                rt_mse = None
            elif log_mse < -745.0:
                rt_mse = 0.0
            else:
                rt_mse = _canonical_zero(math.exp(log_mse))
        rt_r2 = _canonical_zero(1.0 - rt_rel)

    provisional = CausalInterface(
        interface_id=iface_id,
        canonical_dim=int(h_can.shape[1]),
        recipient_dim=int(h_rec.shape[1]),
        recipient_to_canonical=r2c,
        canonical_to_recipient=c2r,
        roundtrip_mse=rt_mse,
        roundtrip_r2=rt_r2,
        intervention_sensitivity_score=0.0,
        invariance_defect=0.0,
    )
    inv_defect, sens_score = _evaluate_intervention_propagation(
        z_mapped,
        provisional,
        recipient_readout=recipient_readout,
        intervention_scale=int_scale,
    )

    return CausalInterface(
        interface_id=iface_id,
        canonical_dim=int(h_can.shape[1]),
        recipient_dim=int(h_rec.shape[1]),
        recipient_to_canonical=r2c,
        canonical_to_recipient=c2r,
        roundtrip_mse=rt_mse,
        roundtrip_r2=rt_r2,
        intervention_sensitivity_score=sens_score,
        invariance_defect=inv_defect,
    )


def _normalized_error(pred: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    if pred.shape != target.shape:
        raise XferError(
            f"prediction shape {pred.shape} does not match target shape {target.shape}",
            code="xfer.shape_mismatch",
        )
    t_u, t_log = _safe_fro_norm_log(target)
    d_u, d_log = _safe_diff_fro_norm_log(pred, target)
    if t_u == 0.0:
        return _log_norm_to_float(d_u, d_log, "normalized error")
    return _log_norm_ratio(d_u, d_log, t_u, t_log, "normalized error")


def compose_via_causal_interface(
    interface: CausalInterface,
    recipient_states: Any,
    capabilities: Sequence[CausalCapabilityModule],
    *,
    recipient_readout: Callable[[NDArray[np.float64]], Any] | None = None,
    target_states: Any | None = None,
    target_outputs: Any | None = None,
    intervention_scale: float = 0.1,
) -> CausalCompositionReport:
    """Plug multiple independently built capabilities into ONE :class:`CausalInterface`
    and compose them end-to-end, verifying canonical-space causal intervention propagation.
    """
    if not isinstance(interface, CausalInterface):
        raise XferError(
            f"interface must be a CausalInterface, got {type(interface).__name__}",
            code="xfer.invalid",
        )
    if isinstance(capabilities, str | bytes) or not isinstance(capabilities, Sequence):
        raise XferError(
            "capabilities must be a non-empty sequence of CausalCapabilityModule",
            code="xfer.invalid",
        )
    if len(capabilities) == 0:
        raise XferError("capabilities must be non-empty", code="xfer.invalid")
    if recipient_readout is not None and not callable(recipient_readout):
        raise XferError("recipient_readout must be callable or None", code="xfer.invalid")
    if target_outputs is not None and recipient_readout is None:
        raise XferError(
            "target_outputs requires recipient_readout to be provided",
            code="xfer.invalid",
        )
    int_scale = _check_pos_float(intervention_scale, "intervention_scale")

    seen_names: set[str] = set()
    cap_names: list[str] = []
    for idx, cap in enumerate(capabilities):
        if not isinstance(cap, CausalCapabilityModule):
            raise XferError(
                f"capabilities[{idx}] must be a CausalCapabilityModule, got {type(cap).__name__}",
                code="xfer.invalid",
            )
        if cap.canonical_dim != interface.canonical_dim:
            raise XferError(
                f"capability {cap.name!r} canonical_dim ({cap.canonical_dim}) != "
                f"interface.canonical_dim ({interface.canonical_dim})",
                code="xfer.shape_mismatch",
            )
        if cap.name in seen_names:
            raise XferError(
                f"duplicate capability name {cap.name!r} in composition",
                code="xfer.invalid",
            )
        seen_names.add(cap.name)
        cap_names.append(cap.name)

    h_rec = _as_2d_matrix(recipient_states, "recipient_states", min_rows=1, min_cols=1)
    if int(h_rec.shape[1]) != interface.recipient_dim:
        raise XferError(
            f"recipient_states dim ({h_rec.shape[1]}) != interface.recipient_dim "
            f"({interface.recipient_dim})",
            code="xfer.shape_mismatch",
        )
    n = int(h_rec.shape[0])

    z_initial = apply_procrustes_map(h_rec, interface.recipient_to_canonical)
    z_curr = z_initial.copy()
    step_deltas: list[float] = []

    for cap in capabilities:
        z_next = _to_f64_array(cap.transform(z_curr.copy()), f"capability[{cap.name!r}] output")
        if z_next.shape != z_curr.shape:
            raise XferError(
                f"capability {cap.name!r} returned shape {z_next.shape}, expected {z_curr.shape}",
                code="xfer.shape_mismatch",
            )
        d_u, d_log = _safe_diff_fro_norm_log(z_next, z_curr)
        step_deltas.append(
            _log_norm_to_float(d_u, d_log, f"step delta for capability {cap.name!r}")
        )
        z_curr = z_next

    h_composed = apply_procrustes_map(z_curr, interface.canonical_to_recipient)
    composed_outputs: NDArray[np.float64] | None = None
    if recipient_readout is not None:
        composed_outputs = _to_f64_array(
            recipient_readout(h_composed.copy()), "recipient_readout(h_composed)"
        )

    # Verify causal intervention propagation on the composed canonical states
    _, prop_score = _evaluate_intervention_propagation(
        z_curr,
        interface,
        recipient_readout=recipient_readout,
        intervention_scale=int_scale,
    )

    # Optional comparison against every single capability run alone
    single_errors: dict[str, float] = {}
    composed_error: float | None = None
    gain_over_singles: float | None = None
    beats_all: bool | None = None

    if (
        target_outputs is not None
        and recipient_readout is not None
        and composed_outputs is not None
    ):
        tgt_out = _to_f64_array(target_outputs, "target_outputs")
        composed_error = _normalized_error(composed_outputs, tgt_out)
        for cap in capabilities:
            z_one = _to_f64_array(
                cap.transform(z_initial.copy()), f"capability[{cap.name!r}] single output"
            )
            if z_one.shape != z_initial.shape:
                raise XferError(
                    f"capability {cap.name!r} returned shape {z_one.shape}, "
                    f"expected {z_initial.shape}",
                    code="xfer.shape_mismatch",
                )
            h_one = apply_procrustes_map(z_one, interface.canonical_to_recipient)
            y_one = _to_f64_array(
                recipient_readout(h_one.copy()), f"recipient_readout({cap.name!r})"
            )
            single_errors[cap.name] = _normalized_error(y_one, tgt_out)
        best_single = min(single_errors.values())
        gain_over_singles = _canonical_zero(best_single - composed_error)
        beats_all = composed_error < best_single
    elif target_states is not None:
        tgt_st = _as_2d_matrix(target_states, "target_states", min_rows=1, min_cols=1)
        composed_error = _normalized_error(h_composed, tgt_st)
        for cap in capabilities:
            z_one = _to_f64_array(
                cap.transform(z_initial.copy()), f"capability[{cap.name!r}] single output"
            )
            if z_one.shape != z_initial.shape:
                raise XferError(
                    f"capability {cap.name!r} returned shape {z_one.shape}, "
                    f"expected {z_initial.shape}",
                    code="xfer.shape_mismatch",
                )
            h_one = apply_procrustes_map(z_one, interface.canonical_to_recipient)
            single_errors[cap.name] = _normalized_error(h_one, tgt_st)
        best_single = min(single_errors.values())
        gain_over_singles = _canonical_zero(best_single - composed_error)
        beats_all = composed_error < best_single

    digest = canonical_digest(
        {
            "canonical_dim": interface.canonical_dim,
            "capability_names": cap_names,
            "composed_error": composed_error,
            "composition_beats_all_singles": beats_all,
            "composition_gain_over_singles": gain_over_singles,
            "interface_digest": interface.interface_digest,
            "interface_id": interface.interface_id,
            "intervention_propagation_score": prop_score,
            "n_samples": n,
            "per_step_canonical_deltas": step_deltas,
            "recipient_dim": interface.recipient_dim,
            "single_capability_errors": single_errors,
        }
    )

    return CausalCompositionReport(
        interface_id=interface.interface_id,
        capability_names=tuple(cap_names),
        n_samples=n,
        canonical_dim=interface.canonical_dim,
        recipient_dim=interface.recipient_dim,
        composed_canonical_states=z_curr,
        composed_recipient_states=h_composed,
        composed_outputs=composed_outputs,
        per_step_canonical_deltas=tuple(step_deltas),
        intervention_propagation_score=prop_score,
        single_capability_errors=MappingProxyType(single_errors),
        composed_error=composed_error,
        composition_gain_over_singles=gain_over_singles,
        composition_beats_all_singles=beats_all,
        report_digest=digest,
    )


# --------------------------------------------------------------------------- 5. Shared Probe


def _parse_class_labels(labels: object, name: str, expected_len: int) -> NDArray[np.int64]:
    """Validate 1-D integer/bool class labels of exact length ``expected_len``."""
    if isinstance(labels, str | bytes):
        raise XferError(
            f"{name} must be a 1-D integer/bool sequence/array/tensor, got {type(labels).__name__}",
            code="xfer.invalid",
        )
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(labels, torch_mod.Tensor):
        t = labels.detach().cpu()
        if t.is_complex() or t.is_floating_point():
            raise XferError(
                f"{name} must contain integer or bool class labels, got {t.dtype}",
                code="xfer.invalid",
            )
        if t.ndim != 1 or t.numel() == 0:
            raise XferError(
                f"{name} must be a non-empty 1-D vector, got shape {tuple(t.shape)}",
                code="xfer.invalid",
            )
        raw_items: Sequence[object] = t.tolist()
    elif isinstance(labels, np.ndarray):
        if labels.ndim != 1 or labels.size == 0:
            raise XferError(
                f"{name} must be a non-empty 1-D vector, got shape {labels.shape}",
                code="xfer.invalid",
            )
        if labels.dtype.kind not in {"i", "u", "b"}:
            raise XferError(
                f"{name} must contain integer or bool class labels, got dtype {labels.dtype}",
                code="xfer.invalid",
            )
        raw_items = labels.tolist()
    elif isinstance(labels, Sequence):
        if len(labels) == 0:
            raise XferError(f"{name} must be non-empty", code="xfer.invalid")
        raw_items = labels
    else:
        raise XferError(
            f"{name} must be a 1-D integer/bool sequence/array/tensor, got {type(labels).__name__}",
            code="xfer.invalid",
        )

    if len(raw_items) != expected_len:
        raise XferError(
            f"{name} length ({len(raw_items)}) must match sample count ({expected_len})",
            code="xfer.shape_mismatch",
        )

    parsed = np.empty(expected_len, dtype=np.int64)
    for idx, val in enumerate(raw_items):
        if isinstance(val, bool | np.bool_):
            parsed[idx] = 1 if bool(val) else 0
        elif isinstance(val, int | np.integer):
            try:
                parsed[idx] = int(val)
            except OverflowError as exc:
                raise XferError(
                    f"{name}[{idx}] overflows int64: {val!r}",
                    code="xfer.overflow",
                ) from exc
        else:
            raise XferError(
                f"{name}[{idx}] must be an integer or bool class label, got {type(val).__name__}",
                code="xfer.invalid",
            )
    return parsed


def _resolve_procrustes_map(obj: object, name: str) -> ProcrustesMap:
    if isinstance(obj, ProcrustesMap):
        return obj
    if isinstance(obj, CausalInterface):
        return obj.recipient_to_canonical
    raise XferError(
        f"{name} must be a ProcrustesMap or CausalInterface, got {type(obj).__name__}",
        code="xfer.invalid",
    )


def _translate_fb_error(exc: FeedbackError) -> XferError:
    code_map = {
        "fb.overflow": "xfer.overflow",
        "fb.nonfinite": "xfer.nonfinite",
        "fb.singular": "xfer.singular",
    }
    return XferError(str(exc), code=code_map.get(exc.code or "", "xfer.invalid"), hint=exc.hint)


def _safe_add_bias(
    mat: NDArray[np.float64],
    bias: NDArray[np.float64],
    what: str,
) -> NDArray[np.float64]:
    """Compute ``mat + bias[None, :]`` with power-of-2 scaling and zero RuntimeWarnings."""
    m_max = max(
        float(np.max(np.abs(mat))) if mat.size > 0 else 0.0,
        float(np.max(np.abs(bias))) if bias.size > 0 else 0.0,
    )
    if m_max == 0.0:
        return np.zeros_like(mat)
    if m_max <= 1e150:
        out = mat + bias[None, :]
        if not bool(np.all(np.isfinite(out))):
            raise XferError(f"{what} overflowed float64", code="xfer.overflow")
        return out
    sc = _pow2_scale(m_max)
    sum_u = (mat / sc) + (bias / sc)[None, :]
    u_max = float(np.max(np.abs(sum_u)))
    if u_max == 0.0:
        return np.zeros_like(mat)
    if u_max > sys.float_info.max / sc:
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    out = sum_u * sc
    if not bool(np.all(np.isfinite(out))):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return out


def _score_canonical_probe(
    z_mat: NDArray[np.float64],
    weights: NDArray[np.float64],
    bias: NDArray[np.float64],
    classes: tuple[int, ...],
    y_true: NDArray[np.int64],
) -> tuple[float, float | None]:
    """Compute ``(accuracy, binary_auroc_or_none)`` inside the canonical space."""
    logits = _safe_add_bias(
        _safe_matmul(z_mat, weights),
        bias,
        "SharedCanonicalProbe logits",
    )
    pred_idx = np.argmax(logits, axis=1)
    cls_arr = np.asarray(classes, dtype=np.int64)
    preds = cls_arr[pred_idx]
    acc = _canonical_zero(float(np.mean(preds == y_true)))

    auroc: float | None = None
    if len(classes) == 2:
        y_bin = (y_true == classes[1]).astype(np.int8)
        n_pos = int(np.sum(y_bin == 1))
        if 0 < n_pos < int(y_bin.shape[0]):
            margin = (0.5 * logits[:, 1]) - (0.5 * logits[:, 0])
            auroc = _exact_mann_whitney_auroc_arrays(margin, y_bin)
    return acc, auroc


@dataclass(frozen=True)
class SharedProbeTransferResult:
    """Zero-retrain cross-family probe report with matched Haar-random rotation control."""

    source_name: str
    target_name: str
    method: Literal["rlda", "logistic", "ridge"]
    n_samples: int
    n_classes: int
    canonical_dim: int
    target_accuracy: float
    target_auroc: float | None
    random_control_accuracy_mean: float
    random_control_accuracy_std: float
    random_control_auroc_mean: float | None
    gain_over_random_control: float
    auroc_gain_over_random_control: float | None
    beats_random_control: bool
    n_random_rotations: int
    seed: int
    probe_digest: str
    target_map_digest: str
    result_digest: str = ""

    def __post_init__(self) -> None:
        if not self.result_digest:
            object.__setattr__(
                self,
                "result_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "auroc_gain_over_random_control": self.auroc_gain_over_random_control,
            "beats_random_control": self.beats_random_control,
            "canonical_dim": self.canonical_dim,
            "gain_over_random_control": self.gain_over_random_control,
            "method": self.method,
            "n_classes": self.n_classes,
            "n_random_rotations": self.n_random_rotations,
            "n_samples": self.n_samples,
            "probe_digest": self.probe_digest,
            "random_control_accuracy_mean": self.random_control_accuracy_mean,
            "random_control_accuracy_std": self.random_control_accuracy_std,
            "random_control_auroc_mean": self.random_control_auroc_mean,
            "seed": self.seed,
            "source_name": self.source_name,
            "target_accuracy": self.target_accuracy,
            "target_auroc": self.target_auroc,
            "target_map_digest": self.target_map_digest,
            "target_name": self.target_name,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["result_digest"] = self.result_digest
        return out


@dataclass(frozen=True)
class SharedCanonicalProbe:
    """Single linear probe in a shared canonical space for zero-retrain cross-family transfer."""

    source_name: str
    method: Literal["rlda", "logistic", "ridge"]
    canonical_dim: int
    classes: tuple[int, ...]
    weights: NDArray[np.float64]
    bias: NDArray[np.float64]
    source_train_accuracy: float
    source_train_auroc: float | None
    n_source_samples: int
    canonical_maps: Mapping[str, ProcrustesMap]
    probe_digest: str = ""

    def __post_init__(self) -> None:
        _check_str(self.source_name, "source_name")
        object.__setattr__(self, "weights", _freeze_array(self.weights))
        object.__setattr__(self, "bias", _freeze_array(self.bias))
        object.__setattr__(self, "canonical_maps", MappingProxyType(dict(self.canonical_maps)))
        if not self.probe_digest:
            object.__setattr__(
                self,
                "probe_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "bias": self.bias.tolist(),
            "canonical_dim": self.canonical_dim,
            "canonical_map_digests": {
                k: v.map_digest for k, v in sorted(self.canonical_maps.items())
            },
            "classes": list(self.classes),
            "method": self.method,
            "n_source_samples": self.n_source_samples,
            "source_name": self.source_name,
            "source_train_accuracy": self.source_train_accuracy,
            "source_train_auroc": self.source_train_auroc,
            "weights": self.weights.tolist(),
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["probe_digest"] = self.probe_digest
        return out

    def predict_logits_canonical(self, Z_canonical: Any) -> NDArray[np.float64]:
        """Compute class logits ``Z @ W + b`` for canonical-space representations ``(N, d_c)``."""
        z_arr = _as_2d_matrix(Z_canonical, "Z_canonical", min_rows=1, min_cols=1)
        if int(z_arr.shape[1]) != self.canonical_dim:
            raise XferError(
                f"Z_canonical dim ({z_arr.shape[1]}) != probe canonical_dim ({self.canonical_dim})",
                code="xfer.shape_mismatch",
            )
        logits = _safe_add_bias(
            _safe_matmul(z_arr, self.weights),
            self.bias,
            "SharedCanonicalProbe logits",
        )
        return np.ascontiguousarray(np.where(logits == 0.0, 0.0, logits), dtype=np.float64)

    def predict_canonical(self, Z_canonical: Any) -> NDArray[np.int64]:
        """Predict class labels for canonical-space representations ``(N, d_c)``."""
        logits = self.predict_logits_canonical(Z_canonical)
        cls_arr = np.asarray(self.classes, dtype=np.int64)
        return np.ascontiguousarray(cls_arr[np.argmax(logits, axis=1)], dtype=np.int64)

    def evaluate_on_target(
        self,
        target_name: str,
        X_tgt: Any,
        y_tgt: Any,
        *,
        target_map: ProcrustesMap | CausalInterface | None = None,
        n_random_rotations: int = 16,
        seed: int = 0,
    ) -> SharedProbeTransferResult:
        """Evaluate this canonical probe zero-retrain on a target model family with a mandatory
        matched Haar-random orthogonal rotation control in canonical space.
        """
        t_name = _check_str(target_name, "target_name")
        n_rot = _check_int(n_random_rotations, "n_random_rotations", min_value=1)
        seed_i = _check_int(seed, "seed", min_value=0)

        if target_map is not None:
            pmap = _resolve_procrustes_map(target_map, "target_map")
        elif t_name in self.canonical_maps:
            pmap = self.canonical_maps[t_name]
        else:
            raise XferError(
                f"target_name {t_name!r} not found in canonical_maps and target_map was not given",
                code="xfer.invalid",
            )
        if pmap.target_dim != self.canonical_dim:
            raise XferError(
                f"target_map.target_dim ({pmap.target_dim}) != probe canonical_dim "
                f"({self.canonical_dim})",
                code="xfer.shape_mismatch",
            )

        x_arr = _as_2d_matrix(X_tgt, "X_tgt", min_rows=1, min_cols=1)
        if int(x_arr.shape[1]) != pmap.source_dim:
            raise XferError(
                f"X_tgt dim ({x_arr.shape[1]}) != target_map.source_dim ({pmap.source_dim})",
                code="xfer.shape_mismatch",
            )
        n_samples = int(x_arr.shape[0])
        y_arr = _parse_class_labels(y_tgt, "y_tgt", n_samples)

        known = set(self.classes)
        unknown = sorted({int(v) for v in y_arr.tolist()} - known)
        if unknown:
            raise XferError(
                f"y_tgt has unknown class label(s) {unknown}; probe classes are {self.classes}",
                code="xfer.invalid",
            )

        z_tgt = apply_procrustes_map(x_arr, pmap)
        tgt_acc, tgt_auroc = _score_canonical_probe(
            z_tgt, self.weights, self.bias, self.classes, y_arr
        )

        # Matched Haar-random orthogonal rotation control around the canonical center mu_target:
        # preserves exact mean, norms, spectrum, and pairwise distances while randomizing alignment.
        mu_c = pmap.mu_target
        z_max = max(float(np.max(np.abs(z_tgt))), float(np.max(np.abs(mu_c))))
        if z_max == 0.0:
            z_centered_u = np.zeros_like(z_tgt)
            z_c_scale = 0.0
        elif z_max > 1e100 or z_max < 1e-100:
            z_c_scale = _pow2_scale(z_max)
            z_centered_u = (z_tgt / z_c_scale) - (mu_c / z_c_scale)[None, :]
        else:
            z_c_scale = 1.0
            z_centered_u = z_tgt - mu_c[None, :]

        rng = np.random.default_rng(seed_i)
        ctrl_accs: list[float] = []
        ctrl_aurocs: list[float] = []
        for _ in range(n_rot):
            q_rand = _haar_random_orthogonal(rng, self.canonical_dim)
            if z_c_scale == 0.0:
                z_rand = np.zeros_like(z_tgt)
            elif z_c_scale == 1.0:
                z_rand = _safe_matmul(z_centered_u, q_rand) + mu_c[None, :]
            else:
                rot_u = _safe_matmul(z_centered_u, q_rand)
                z_rand = _safe_scale(rot_u + (mu_c / z_c_scale)[None, :], z_c_scale)
            acc_r, auc_r = _score_canonical_probe(
                z_rand, self.weights, self.bias, self.classes, y_arr
            )
            ctrl_accs.append(acc_r)
            if auc_r is not None:
                ctrl_aurocs.append(auc_r)

        ctrl_acc_mean = _canonical_zero(math.fsum(ctrl_accs) / float(len(ctrl_accs)))
        ctrl_var = math.fsum((a - ctrl_acc_mean) ** 2 for a in ctrl_accs) / float(len(ctrl_accs))
        ctrl_acc_std = _canonical_zero(math.sqrt(max(0.0, ctrl_var)))
        ctrl_auroc_mean: float | None = (
            None
            if not ctrl_aurocs or tgt_auroc is None
            else _canonical_zero(math.fsum(ctrl_aurocs) / float(len(ctrl_aurocs)))
        )

        acc_gain = _canonical_zero(tgt_acc - ctrl_acc_mean)
        auroc_gain: float | None = (
            None
            if tgt_auroc is None or ctrl_auroc_mean is None
            else _canonical_zero(tgt_auroc - ctrl_auroc_mean)
        )
        beats = bool(acc_gain > 0.0 and (auroc_gain is None or auroc_gain > 0.0))

        return SharedProbeTransferResult(
            source_name=self.source_name,
            target_name=t_name,
            method=self.method,
            n_samples=n_samples,
            n_classes=len(self.classes),
            canonical_dim=self.canonical_dim,
            target_accuracy=tgt_acc,
            target_auroc=tgt_auroc,
            random_control_accuracy_mean=ctrl_acc_mean,
            random_control_accuracy_std=ctrl_acc_std,
            random_control_auroc_mean=ctrl_auroc_mean,
            gain_over_random_control=acc_gain,
            auroc_gain_over_random_control=auroc_gain,
            beats_random_control=beats,
            n_random_rotations=n_rot,
            seed=seed_i,
            probe_digest=self.probe_digest,
            target_map_digest=pmap.map_digest,
        )


def fit_shared_canonical_probe(
    canonical_maps: CausalInterface | ProcrustesMap | Mapping[str, ProcrustesMap | CausalInterface],
    X_src: Any,
    y_src: Any,
    *,
    source_name: str | None = None,
    method: Literal["rlda", "logistic", "ridge"] = "rlda",
    lam: float | None = None,
    auto_loo: bool = True,
    max_iter: int = 25,
    tol: float = 1e-6,
) -> SharedCanonicalProbe:
    """Fit ONE linear probe inside a shared canonical space for zero-retrain cross-family transfer.

    Accepts a :class:`CausalInterface`, a single :class:`ProcrustesMap`, or a mapping
    ``{model_name: ProcrustesMap | CausalInterface}`` into a shared canonical space, maps
    ``X_src`` into canonical space, fits the probe via ``"rlda"``
    (:func:`arah.fb.solvers.rlda_fit`), ``"logistic"``
    (:func:`arah.fb.solvers.multinomial_irls_fit`), or ``"ridge"``
    (:func:`arah.fb.solvers.ridge_fit`), and returns a frozen :class:`SharedCanonicalProbe`
    capable of zero-retrain evaluation on any target model family.
    """
    if type(method) is not str or method not in _PROBE_METHODS:
        raise XferError(
            f"method must be one of {sorted(_PROBE_METHODS)}, got {method!r}",
            code="xfer.invalid",
        )
    _check_bool(auto_loo, "auto_loo")
    max_iter_i = _check_int(max_iter, "max_iter", min_value=1)
    tol_f = _check_pos_float(tol, "tol")
    lam_f: float | None = None
    if lam is not None:
        lam_f = _check_nonneg_float(lam, "lam")

    resolved_maps: dict[str, ProcrustesMap] = {}
    if isinstance(canonical_maps, CausalInterface):
        src_name = (
            canonical_maps.interface_id
            if source_name is None
            else _check_str(source_name, "source_name")
        )
        src_map = canonical_maps.recipient_to_canonical
        resolved_maps[src_name] = src_map
    elif isinstance(canonical_maps, ProcrustesMap):
        src_name = "source" if source_name is None else _check_str(source_name, "source_name")
        src_map = canonical_maps
        resolved_maps[src_name] = src_map
    elif isinstance(canonical_maps, Mapping):
        if len(canonical_maps) == 0:
            raise XferError("canonical_maps must be non-empty", code="xfer.invalid")
        canon_dim_ref: int | None = None
        for k, v in canonical_maps.items():
            k_str = _check_str(k, "canonical_maps key")
            pm = _resolve_procrustes_map(v, f"canonical_maps[{k_str!r}]")
            if canon_dim_ref is None:
                canon_dim_ref = pm.target_dim
            elif pm.target_dim != canon_dim_ref:
                raise XferError(
                    f"canonical_maps[{k_str!r}].target_dim ({pm.target_dim}) != "
                    f"expected canonical_dim ({canon_dim_ref})",
                    code="xfer.shape_mismatch",
                )
            resolved_maps[k_str] = pm
        if source_name is None:
            if len(resolved_maps) == 1:
                src_name = next(iter(resolved_maps))
            else:
                raise XferError(
                    "source_name is required when canonical_maps contains multiple entries",
                    code="xfer.invalid",
                )
        else:
            src_name = _check_str(source_name, "source_name")
            if src_name not in resolved_maps:
                raise XferError(
                    f"source_name {src_name!r} not found in canonical_maps",
                    code="xfer.invalid",
                )
        src_map = resolved_maps[src_name]
    else:
        raise XferError(
            "canonical_maps must be a CausalInterface, ProcrustesMap, or mapping of them",
            code="xfer.invalid",
        )

    x_arr = _as_2d_matrix(X_src, "X_src", min_rows=2, min_cols=1)
    if int(x_arr.shape[1]) != src_map.source_dim:
        raise XferError(
            f"X_src dim ({x_arr.shape[1]}) != source map source_dim ({src_map.source_dim})",
            code="xfer.shape_mismatch",
        )
    n_samples = int(x_arr.shape[0])
    y_arr = _parse_class_labels(y_src, "y_src", n_samples)
    classes = tuple(sorted({int(v) for v in y_arr.tolist()}))
    if len(classes) < 2:
        raise XferError(
            f"y_src must contain at least 2 distinct classes, got {classes}",
            code="xfer.invalid",
        )

    z_src = apply_procrustes_map(x_arr, src_map)
    canon_dim = src_map.target_dim

    # Lazy import of arah.fb.solvers to preserve zero-eager-torch hygiene of arah.xfer.procrustes
    from arah.fb.solvers import multinomial_irls_fit, ridge_fit, rlda_fit

    try:
        if method == "rlda":
            rlda_res = rlda_fit(z_src, y_arr, lambdas=lam_f, auto_loo=auto_loo)
            w_np = np.ascontiguousarray(
                rlda_res.weights.detach().cpu().numpy(),
                dtype=np.float64,
            )
            b_np = np.ascontiguousarray(
                rlda_res.bias.detach().cpu().numpy(),
                dtype=np.float64,
            )
            fit_classes = rlda_res.classes
        elif method == "logistic":
            irls_res = multinomial_irls_fit(
                z_src,
                y_arr,
                lam=1.0 if lam_f is None else lam_f,
                max_iter=max_iter_i,
                tol=tol_f,
                fit_intercept=True,
            )
            w_np = np.ascontiguousarray(
                irls_res.weights.detach().cpu().numpy(),
                dtype=np.float64,
            )
            if irls_res.bias is None:
                b_np = np.zeros(len(irls_res.classes), dtype=np.float64)
            else:
                b_np = np.ascontiguousarray(
                    irls_res.bias.detach().cpu().numpy(),
                    dtype=np.float64,
                )
            fit_classes = irls_res.classes
        else:
            k_cls = len(classes)
            cls_to_idx = {c: i for i, c in enumerate(classes)}
            y_oh = np.zeros((n_samples, k_cls), dtype=np.float64)
            for row_i, lbl in enumerate(y_arr.tolist()):
                y_oh[row_i, cls_to_idx[int(lbl)]] = 1.0
            ridge_res = ridge_fit(
                z_src,
                y_oh,
                lambdas=lam_f,
                auto_loo=auto_loo,
                fit_intercept=True,
            )
            w_np = np.ascontiguousarray(
                ridge_res.weights.detach().cpu().numpy(),
                dtype=np.float64,
            )
            if ridge_res.intercept is None:
                b_np = np.zeros(k_cls, dtype=np.float64)
            else:
                b_np = np.ascontiguousarray(
                    ridge_res.intercept.detach().cpu().numpy().reshape(k_cls),
                    dtype=np.float64,
                )
            fit_classes = classes
    except FeedbackError as exc:
        raise _translate_fb_error(exc) from None

    train_acc, train_auroc = _score_canonical_probe(z_src, w_np, b_np, fit_classes, y_arr)

    return SharedCanonicalProbe(
        source_name=src_name,
        method=method,
        canonical_dim=canon_dim,
        classes=fit_classes,
        weights=w_np,
        bias=b_np,
        source_train_accuracy=train_acc,
        source_train_auroc=train_auroc,
        n_source_samples=n_samples,
        canonical_maps=resolved_maps,
    )


# --------------------------------------------------------------------------- 6. Contrastive & EWC


def _row_normalize_unit_sphere(
    arr: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Scale-invariantly normalize rows onto ``S^{d-1}`` across ``1e-308..1e308``.

    Zero rows remain zero and are flagged ``False`` in the returned ``nonzero_mask``.
    """
    n = int(arr.shape[0])
    out = np.zeros_like(arr, dtype=np.float64)
    row_max = np.max(np.abs(arr), axis=1)
    nz = row_max > 0.0
    if bool(np.any(nz)):
        with np.errstate(under="ignore"):
            scaled = arr[nz] / row_max[nz, None]
            norms = np.sqrt(np.sum(scaled * scaled, axis=1))
            valid = norms > 0.0
            nz_indices = np.flatnonzero(nz)
            valid_indices = nz_indices[valid]
            out[valid_indices] = scaled[valid] / norms[valid, None]
        mask = np.zeros(n, dtype=np.bool_)
        mask[valid_indices] = True
        return out, mask
    return out, np.zeros(n, dtype=np.bool_)


def _sphere_uniformity_loss(
    unit_rows: NDArray[np.float64],
    *,
    t_scale: float = 2.0,
    block_size: int = 512,
) -> float:
    """Compute Wang--Isola uniformity ``log(mean_{i != j} exp(-t * ||u_i - u_j||_2^2))``."""
    n = int(unit_rows.shape[0])
    if n < 2:
        return 0.0
    sq_norms = np.sum(unit_rows * unit_rows, axis=1)
    log_denom = math.log(float(n * (n - 1)))

    if n <= 1024:
        gram = unit_rows @ unit_rows.T
        sq_dist = np.maximum(0.0, sq_norms[:, None] + sq_norms[None, :] - 2.0 * gram)
        exponents = -t_scale * sq_dist
        np.fill_diagonal(exponents, -math.inf)
        m_max = float(np.max(exponents))
        if not math.isfinite(m_max):
            return 0.0
        with np.errstate(under="ignore"):
            sum_exp = math.fsum(np.exp(exponents - m_max).ravel().tolist())
        return _canonical_zero(m_max + math.log(sum_exp) - log_denom)

    # Memory-bounded two-pass streaming log-sum-exp for large N
    m_max = -math.inf
    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        ui = unit_rows[i0:i1]
        ni = sq_norms[i0:i1]
        for j0 in range(0, n, block_size):
            j1 = min(j0 + block_size, n)
            uj = unit_rows[j0:j1]
            nj = sq_norms[j0:j1]
            sq_d = np.maximum(0.0, ni[:, None] + nj[None, :] - 2.0 * (ui @ uj.T))
            exps = -t_scale * sq_d
            if i0 == j0:
                np.fill_diagonal(exps, -math.inf)
            b_max = float(np.max(exps))
            if b_max > m_max:
                m_max = b_max
    if not math.isfinite(m_max):
        return 0.0
    total_exp = 0.0
    for i0 in range(0, n, block_size):
        i1 = min(i0 + block_size, n)
        ui = unit_rows[i0:i1]
        ni = sq_norms[i0:i1]
        for j0 in range(0, n, block_size):
            j1 = min(j0 + block_size, n)
            uj = unit_rows[j0:j1]
            nj = sq_norms[j0:j1]
            sq_d = np.maximum(0.0, ni[:, None] + nj[None, :] - 2.0 * (ui @ uj.T))
            exps = -t_scale * sq_d
            if i0 == j0:
                np.fill_diagonal(exps, -math.inf)
            with np.errstate(under="ignore"):
                total_exp += float(np.sum(np.exp(exps - m_max)))
    return _canonical_zero(m_max + math.log(total_exp) - log_denom)


def _compute_ewc_quadratic_penalty(
    fisher_diag: NDArray[np.float64],
    param_delta: NDArray[np.float64],
) -> tuple[float, float, int]:
    """Compute exact scale-safe EWC penalty ``0.5 * sum_i F_i * Delta_i^2``.

    Returns ``(total_penalty, max_single_term, active_param_count)``.
    """
    if fisher_diag.shape != param_delta.shape:
        raise XferError(
            f"ewc_fisher_diag shape {fisher_diag.shape} must match "
            f"param_delta shape {param_delta.shape}",
            code="xfer.shape_mismatch",
        )
    if bool(np.any(fisher_diag < 0.0)):
        raise XferError("ewc_fisher_diag must be non-negative", code="xfer.invalid")

    active_mask = (fisher_diag > 0.0) & (param_delta != 0.0)
    active_count = int(np.sum(active_mask))
    if active_count == 0:
        return 0.0, 0.0, 0

    f_act = fisher_diag[active_mask]
    d_act = param_delta[active_mask]
    log_terms = math.log(0.5) + np.log(f_act) + 2.0 * np.log(np.abs(d_act))
    log_max = float(np.max(log_terms))
    if log_max > _LOG_MAX_F64:
        raise XferError("EWC max quadratic term overflowed float64", code="xfer.overflow")
    with np.errstate(under="ignore"):
        shifted = np.exp(log_terms - log_max)
    sum_exp = (
        math.fsum(shifted.tolist())
        if shifted.size <= 65536
        else float(np.sum(shifted, dtype=np.float64))
    )
    log_total = log_max + math.log(sum_exp)
    if log_total > _LOG_MAX_F64:
        raise XferError("EWC quadratic penalty overflowed float64", code="xfer.overflow")
    try:
        total_pen = 0.0 if log_total < -745.0 else _canonical_zero(math.exp(log_total))
        max_term = 0.0 if log_max < -745.0 else _canonical_zero(math.exp(log_max))
    except OverflowError as exc:
        raise XferError("EWC quadratic penalty overflowed float64", code="xfer.overflow") from exc
    if not (math.isfinite(total_pen) and math.isfinite(max_term)):
        raise XferError("EWC quadratic penalty overflowed float64", code="xfer.overflow")
    return total_pen, max_term, active_count


@dataclass(frozen=True)
class ContrastiveAlignmentReport:
    """Exact unit-sphere contrastive alignment--uniformity, InfoNCE, and EWC preservation report."""

    n_pairs: int
    embedding_dim: int
    temperature: float
    alignment_loss: float
    mean_positive_cosine: float
    sphere_identity_error: float
    anchor_uniformity_loss: float
    positive_uniformity_loss: float
    uniformity_loss: float
    mean_negative_cosine: float
    infonce_loss: float
    log_k_cap: float
    mutual_info_lower_bound: float
    top1_retrieval_accuracy: float
    tied_logit_collapsed: bool
    n_zero_norm_anchors: int
    n_zero_norm_positives: int
    ewc_penalty: float | None
    ewc_max_term: float | None
    ewc_active_param_count: int | None
    report_digest: str = ""

    def __post_init__(self) -> None:
        if not self.report_digest:
            object.__setattr__(
                self,
                "report_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "alignment_loss": self.alignment_loss,
            "anchor_uniformity_loss": self.anchor_uniformity_loss,
            "embedding_dim": self.embedding_dim,
            "ewc_active_param_count": self.ewc_active_param_count,
            "ewc_max_term": self.ewc_max_term,
            "ewc_penalty": self.ewc_penalty,
            "infonce_loss": self.infonce_loss,
            "log_k_cap": self.log_k_cap,
            "mean_negative_cosine": self.mean_negative_cosine,
            "mean_positive_cosine": self.mean_positive_cosine,
            "mutual_info_lower_bound": self.mutual_info_lower_bound,
            "n_pairs": self.n_pairs,
            "n_zero_norm_anchors": self.n_zero_norm_anchors,
            "n_zero_norm_positives": self.n_zero_norm_positives,
            "positive_uniformity_loss": self.positive_uniformity_loss,
            "sphere_identity_error": self.sphere_identity_error,
            "temperature": self.temperature,
            "tied_logit_collapsed": self.tied_logit_collapsed,
            "top1_retrieval_accuracy": self.top1_retrieval_accuracy,
            "uniformity_loss": self.uniformity_loss,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["report_digest"] = self.report_digest
        return out


def audit_contrastive_alignment_uniformity(
    anchors: Any,
    positives: Any,
    *,
    temperature: float = 0.1,
    ewc_fisher_diag: Any | None = None,
    param_delta: Any | None = None,
) -> ContrastiveAlignmentReport:
    """Audit unit-sphere alignment--uniformity, InfoNCE ``ln K`` bound, and optional EWC penalty.

    Certifies:

    * Exact unit-sphere alignment identity ``||u - v||_2^2 = 2 - 2 <u, v>``;
    * Wang--Isola hyperspherical uniformity loss ``log E[exp(-2 ||u_i - u_j||_2^2)]``;
    * Exact InfoNCE loss ``L_InfoNCE``, tied-logit ceiling ``log_k_cap = ln(N)``, and mutual
      information lower bound ``max(0, ln(N) - L_InfoNCE)``;
    * Optional exact EWC quadratic preservation penalty ``0.5 * sum_i F_i * Delta_i^2``.
    """
    a_arr = _as_2d_matrix(anchors, "anchors", min_rows=2, min_cols=1)
    p_arr = _as_2d_matrix(positives, "positives", min_rows=2, min_cols=1)
    if a_arr.shape != p_arr.shape:
        raise XferError(
            f"positives shape {p_arr.shape} must match anchors shape {a_arr.shape}",
            code="xfer.shape_mismatch",
        )
    tau = _check_pos_float(temperature, "temperature")

    if (ewc_fisher_diag is None) != (param_delta is None):
        raise XferError(
            "ewc_fisher_diag and param_delta must either both be provided or both be None",
            code="xfer.invalid",
        )

    ewc_pen: float | None = None
    ewc_max: float | None = None
    ewc_cnt: int | None = None
    if ewc_fisher_diag is not None and param_delta is not None:
        f_arr = _to_f64_array(ewc_fisher_diag, "ewc_fisher_diag")
        d_arr = _to_f64_array(param_delta, "param_delta")
        ewc_pen, ewc_max, ewc_cnt = _compute_ewc_quadratic_penalty(f_arr, d_arr)

    n, d = int(a_arr.shape[0]), int(a_arr.shape[1])
    u_rows, u_nz = _row_normalize_unit_sphere(a_arr)
    v_rows, v_nz = _row_normalize_unit_sphere(p_arr)
    n_zero_a = int(n - np.sum(u_nz))
    n_zero_p = int(n - np.sum(v_nz))

    diff = u_rows - v_rows
    sq_dists = np.sum(diff * diff, axis=1)
    pos_cos = np.clip(np.sum(u_rows * v_rows, axis=1), -1.0, 1.0)
    alignment_loss = _canonical_zero(math.fsum(sq_dists.tolist()) / float(n))
    mean_pos_cos = _canonical_zero(math.fsum(pos_cos.tolist()) / float(n))

    both_nz = u_nz & v_nz
    if bool(np.any(both_nz)):
        n_both = int(np.sum(both_nz))
        lhs_align = math.fsum(sq_dists[both_nz].tolist()) / float(n_both)
        rhs_align = 2.0 - 2.0 * (math.fsum(pos_cos[both_nz].tolist()) / float(n_both))
        sphere_id_err = _canonical_zero(abs(lhs_align - rhs_align))
    else:
        sphere_id_err = 0.0

    anc_unif = _sphere_uniformity_loss(u_rows, t_scale=2.0)
    pos_unif = _sphere_uniformity_loss(v_rows, t_scale=2.0)
    unif_loss = _canonical_zero(0.5 * (anc_unif + pos_unif))

    # Exact InfoNCE over batch similarity matrix S = U @ V^T
    sim_mat = np.clip(u_rows @ v_rows.T, -1.0, 1.0)
    off_mask = ~np.eye(n, dtype=np.bool_)
    neg_sum = math.fsum(sim_mat[off_mask].tolist())
    mean_neg_cos = _canonical_zero(neg_sum / float(n * (n - 1)))

    s_max = float(np.max(np.abs(sim_mat)))
    if s_max > 0.0 and (math.log(s_max) - math.log(tau)) > (_LOG_MAX_F64 - 10.0):
        raise XferError(
            "InfoNCE scaled logits overflowed float64 (temperature too small)",
            code="xfer.overflow",
        )
    logits = sim_mat / tau
    row_max = np.max(logits, axis=1)
    row_min = np.min(logits, axis=1)
    max_logit_spread = float(np.max(row_max - row_min))

    losses: list[float] = []
    hits: list[float] = []
    for i in range(n):
        mi = float(row_max[i])
        shifted = logits[i] - mi
        with np.errstate(under="ignore"):
            log_sum = math.log(math.fsum(np.exp(shifted).tolist()))
        losses.append(max(0.0, (mi - float(logits[i, i])) + log_sum))
        n_tied_max = int(np.sum(logits[i] == mi))
        if float(logits[i, i]) == mi and n_tied_max > 0:
            hits.append(1.0 / float(n_tied_max))
        else:
            hits.append(0.0)

    infonce_loss = _canonical_zero(math.fsum(losses) / float(n))
    log_k_cap = _canonical_zero(math.log(float(n)))
    mi_lb = _canonical_zero(max(0.0, log_k_cap - infonce_loss))
    top1_acc = _canonical_zero(math.fsum(hits) / float(n))
    tied_collapsed = bool(max_logit_spread <= 1e-9)

    return ContrastiveAlignmentReport(
        n_pairs=n,
        embedding_dim=d,
        temperature=tau,
        alignment_loss=alignment_loss,
        mean_positive_cosine=mean_pos_cos,
        sphere_identity_error=sphere_id_err,
        anchor_uniformity_loss=anc_unif,
        positive_uniformity_loss=pos_unif,
        uniformity_loss=unif_loss,
        mean_negative_cosine=mean_neg_cos,
        infonce_loss=infonce_loss,
        log_k_cap=log_k_cap,
        mutual_info_lower_bound=mi_lb,
        top1_retrieval_accuracy=top1_acc,
        tied_logit_collapsed=tied_collapsed,
        n_zero_norm_anchors=n_zero_a,
        n_zero_norm_positives=n_zero_p,
        ewc_penalty=ewc_pen,
        ewc_max_term=ewc_max,
        ewc_active_param_count=ewc_cnt,
    )
