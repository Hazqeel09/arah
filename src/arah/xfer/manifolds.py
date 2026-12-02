"""Concept manifold engineering and coordinate-invariant cross-width spectral initialization.

Provides:

* :class:`ConceptManifold` and :func:`build_concept_manifold`: exact closed-form geometric
  concept manifolds in ``R^d`` (cyclic ``"circle"``, modular + linear progression ``"helix"``,
  multi-periodic flat Clifford ``"torus"``, and exact Welch regular ``"simplex"`` Equiangular
  Tight Frame via the Helmert orthogonal construction);
* :class:`ManifoldProjectionResult` and :func:`project_to_concept_manifold`: exact orthogonal
  Procrustes (isometric, zero norm distortion for ``d_in <= d_target``) and scale-safe SVD
  regularized ridge alignment of representations onto a target concept manifold, reporting
  pre/post MSE, relative geometric distortion, mutual coherence, and Welch gap;
* :class:`SpectralInitResult` and :func:`spectral_initialize_student`: coordinate-invariant
  cross-width spectral initialization at step 0 supporting widening (``target_dim > d_t`` via
  isometric/Haar-completed orthogonal frame + smooth spectral tail continuation preserving
  Frobenius energy and top principal subspace), equal-width, and narrowing
  (``target_dim < d_t`` via Eckart--Young optimal truncated spectral projection).

Pure NumPy/stdlib (off-POSIX safe; zero eager imports of ``torch``, ``arah.store``, or ``fcntl``).
PyTorch tensor conversion helpers import ``torch`` strictly lazily.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah.errors import XferError
from arah.xfer.geometry import (
    _LOG_MAX_F64,
    _as_2d_matrix,
    _canonical_zero,
    _center_scaled,
    _check_bool,
    _check_int,
    _check_nonneg_float,
    _check_pos_float,
    _empirical_mutual_coherence,
    _freeze_array,
    _participation_ratio_from_unit,
    _pow2_scale,
    _safe_fro_norm,
    _safe_fro_norm_log,
    _safe_matmul,
    _safe_scale,
    _welch_coherence_bound,
)

if TYPE_CHECKING:
    import torch

__all__ = [
    "ConceptManifold",
    "ManifoldProjectionResult",
    "SpectralInitResult",
    "build_concept_manifold",
    "project_to_concept_manifold",
    "spectral_initialize_student",
]

_MANIFOLD_KINDS = frozenset({"circle", "helix", "torus", "simplex"})
_PROJECTION_MODES = frozenset({"orthogonal", "ridge"})
_SPECTRAL_INIT_MODES = frozenset({"eigen_spectrum", "isometric_pad"})
_F64_EPS = 2.220446049250313e-16


# --------------------------------------------------------------------------- Helpers


def _to_writable_torch(
    arr: NDArray[np.float64],
    *,
    dtype: Any,
    device: Any,
    what: str,
) -> torch.Tensor:
    """Lazily convert a read-only float64 NumPy array to a writable PyTorch tensor."""
    import torch

    if dtype is not None and (not isinstance(dtype, torch.dtype) or not dtype.is_floating_point):
        raise XferError(
            f"dtype must be a real floating torch.dtype or None, got {dtype!r}",
            code="xfer.invalid",
        )
    target_dev: torch.device | None = None
    if device is not None:
        try:
            target_dev = torch.device(device)
        except (TypeError, RuntimeError, ValueError) as exc:
            raise XferError(
                f"invalid target device {device!r} for {what}: {exc}",
                code="xfer.invalid",
            ) from exc

    t = torch.from_numpy(np.array(arr, copy=True))
    try:
        if target_dev is not None and target_dev.type == "meta":
            if dtype is not None:
                t = t.to(dtype=dtype)
            if (
                t.device.type != "meta"
                and t.is_floating_point()
                and not bool(torch.isfinite(t).all().item())
            ):
                raise XferError(f"{what} overflowed target dtype {dtype!r}", code="xfer.overflow")
            t = t.to(device=target_dev)
        else:
            if dtype is not None and target_dev is not None:
                t = t.to(dtype=dtype, device=target_dev)
            elif dtype is not None:
                t = t.to(dtype=dtype)
            elif target_dev is not None:
                t = t.to(device=target_dev)
            if (
                t.device.type != "meta"
                and t.is_floating_point()
                and not bool(torch.isfinite(t).all().item())
            ):
                raise XferError(f"{what} overflowed target dtype {dtype!r}", code="xfer.overflow")
    except XferError:
        raise
    except (TypeError, RuntimeError, ValueError, NotImplementedError) as exc:
        raise XferError(
            f"failed to convert {what} to dtype={dtype!r}, device={device!r}: {exc}",
            code="xfer.invalid",
        ) from exc
    return t


def _haar_orthonormal_frame(
    rng: np.random.Generator,
    rows: int,
    cols: int,
) -> NDArray[np.float64]:
    """Sample an exact Haar orthonormal frame of shape ``(rows, cols)`` (``rows >= cols``)."""
    g = rng.standard_normal((rows, cols))
    q, r = np.linalg.qr(g, mode="reduced")
    diag_r = np.diag(r)
    signs = np.where(diag_r >= 0.0, 1.0, -1.0)
    return np.ascontiguousarray(q * signs[None, :], dtype=np.float64)


def _complete_orthonormal_columns(
    u_base: NDArray[np.float64],
    n_extra: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Return ``Q_perp`` of shape ``(m, n_extra)`` orthonormal and orthogonal to ``u_base``."""
    m = int(u_base.shape[0])
    g = rng.standard_normal((m, n_extra))
    # Two-pass Classical Gram-Schmidt projection out of span(u_base)
    for _ in range(2):
        g = g - u_base @ (u_base.T @ g)
    q, r = np.linalg.qr(g, mode="reduced")
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    # One final re-orthogonalization pass guarantees ||u_base^T q||_F < 1e-14
    q = q - u_base @ (u_base.T @ q)
    q, r2 = np.linalg.qr(q, mode="reduced")
    signs2 = np.where(np.diag(r2) >= 0.0, 1.0, -1.0)
    return np.ascontiguousarray(q * signs2[None, :], dtype=np.float64)


def _intrinsic_condition_number(arr: NDArray[np.float64]) -> float:
    """Intrinsic condition number ``sigma_max / sigma_min_nz`` over nonzero singular modes."""
    if arr.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0:
        return 0.0
    sc = _pow2_scale(max_abs)
    try:
        svals = np.linalg.svd(arr / sc, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise XferError(
            f"SVD failed in condition number computation: {exc}", code="xfer.linalg"
        ) from exc
    if svals.size == 0 or float(svals[0]) == 0.0:
        return 0.0
    s_max = float(svals[0])
    tol = 1e-12 * s_max
    nz = svals[svals > tol]
    if nz.size == 0:
        return 0.0
    cond = s_max / float(nz[-1])
    if not math.isfinite(cond):
        return 0.0
    return _canonical_zero(cond)


def _parse_periods(periods: object, name: str) -> tuple[float, ...]:
    """Parse a positive period scalar or non-empty sequence of positive periods."""
    if isinstance(periods, int | float | np.integer | np.floating) and not isinstance(
        periods, bool | np.bool_
    ):
        return (_check_pos_float(periods, name),)
    if isinstance(periods, str | bytes) or not isinstance(periods, Sequence):
        raise XferError(
            f"{name} must be a positive number or non-empty sequence of positive numbers",
            code="xfer.invalid",
        )
    if len(periods) == 0:
        raise XferError(f"{name} must be non-empty", code="xfer.invalid")
    return tuple(_check_pos_float(p, f"{name}[{i}]") for i, p in enumerate(periods))


def _parse_concept_indices(
    indices: object,
    n_samples: int,
    n_concepts: int,
) -> NDArray[np.int64]:
    """Validate 1-D non-bool integer concept indices in ``[0, n_concepts - 1]``."""
    if isinstance(indices, str | bytes):
        raise XferError(
            f"concept_indices must be a 1-D integer sequence/array, got {type(indices).__name__}",
            code="xfer.invalid",
        )
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(indices, torch_mod.Tensor):
        t = indices.detach().cpu()
        if t.dtype == torch_mod.bool or t.is_complex() or t.is_floating_point():
            raise XferError(
                f"concept_indices must contain integers (not bool/float/complex), got {t.dtype}",
                code="xfer.invalid",
            )
        if t.ndim != 1:
            raise XferError(
                f"concept_indices must be 1-D, got shape {tuple(t.shape)}",
                code="xfer.invalid",
            )
        raw_items: Sequence[object] = t.tolist()
    elif isinstance(indices, np.ndarray):
        if indices.ndim != 1:
            raise XferError(
                f"concept_indices must be 1-D, got shape {indices.shape}",
                code="xfer.invalid",
            )
        if indices.dtype.kind not in {"i", "u"}:
            raise XferError(
                f"concept_indices must contain integer values, got dtype {indices.dtype}",
                code="xfer.invalid",
            )
        raw_items = indices.tolist()
    elif isinstance(indices, Sequence):
        raw_items = indices
    else:
        raise XferError(
            f"concept_indices must be a 1-D integer sequence/array, got {type(indices).__name__}",
            code="xfer.invalid",
        )

    if len(raw_items) != n_samples:
        raise XferError(
            f"concept_indices length ({len(raw_items)}) != representations rows ({n_samples})",
            code="xfer.shape_mismatch",
        )
    out = np.empty(n_samples, dtype=np.int64)
    for i, val in enumerate(raw_items):
        out[i] = _check_int(val, f"concept_indices[{i}]", min_value=0, max_value=n_concepts - 1)
    return out


def _safe_mse_between(a: NDArray[np.float64], b: NDArray[np.float64]) -> float | None:
    """Scale-safe MSE ``||a - b||_F^2 / a.size``, returning ``None`` only on float64 overflow."""
    if a.shape != b.shape or a.size == 0:
        return None
    m_max = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    if m_max == 0.0:
        return 0.0
    sc = _pow2_scale(m_max)
    diff_u = (a / sc) - (b / sc)
    dn_u, dn_log = _safe_fro_norm_log(diff_u)
    if dn_u == 0.0:
        return 0.0
    log_mse = 2.0 * (math.log(dn_u) + dn_log + math.log(sc)) - math.log(float(a.size))
    if log_mse > _LOG_MAX_F64:
        return None
    if log_mse < -745.0:
        return 0.0
    return _canonical_zero(math.exp(log_mse))


def _relative_gram_distortion(
    x_unit: NDArray[np.float64],
    x_scale: float,
    p_unit: NDArray[np.float64],
    p_scale: float,
) -> float:
    """Scale-safe relative Gram distortion ``||P_c P_c^T - X_c X_c^T||_F / ||X_c X_c^T||_F``.

    Works across arbitrary ``d_in != d_target`` and equals ``0.0`` to machine precision
    whenever ``P_c`` is an exact orthogonal isometry of ``X_c``.
    """
    if x_scale == 0.0:
        return 0.0 if p_scale == 0.0 else 1.0
    if p_scale == 0.0:
        return 1.0

    log_r = math.log(p_scale) - math.log(x_scale)
    x_fro = _safe_fro_norm(x_unit)
    p_fro = _safe_fro_norm(p_unit)
    if x_fro == 0.0:
        return 0.0 if p_fro == 0.0 else 1.0

    # Normalize X_c to unit Frobenius norm and scale P_c by relative ratio ||P_c|| / ||X_c||
    xn = x_unit / x_fro
    n = int(x_unit.shape[0])
    d_x = int(x_unit.shape[1])
    d_p = int(p_unit.shape[1])

    if log_r > 150.0:
        # ||P_c|| >> ||X_c|| -> ratio ~ (||P_c|| / ||X_c||)^2, may overflow
        pn = p_unit / p_fro
        gx_norm = _gram_fro_norm(xn)
        gp_norm = _gram_fro_norm(pn)
        if gx_norm == 0.0:
            return 0.0
        log_val = (
            2.0 * (log_r + math.log(p_fro) - math.log(x_fro))
            + math.log(gp_norm)
            - math.log(gx_norm)
        )
        if log_val > _LOG_MAX_F64:
            raise XferError(
                "relative geometric distortion overflowed float64", code="xfer.overflow"
            )
        return _canonical_zero(math.exp(log_val))
    if log_r < -150.0:
        return 1.0

    rel_scale = math.exp(log_r) / x_fro
    pn_rel = p_unit * rel_scale  # exact P_c / ||X_c||_F

    if n <= 1024 or (d_x + d_p) >= n:
        gx = xn @ xn.T
        gp = pn_rel @ pn_rel.T
        denom = _safe_fro_norm(gx)
        if denom == 0.0:
            return 0.0
        num = _safe_fro_norm(gp - gx)
        val = num / denom
    else:
        # Exact O(n d^2) / O(n d) memory reduced QR: [xn, pn_rel] = Q [R_A, R_B]
        # gives ||xn xn^T - pn_rel pn_rel^T||_F == ||R_A R_A^T - R_B R_B^T||_F.
        try:
            _, r_cat = np.linalg.qr(np.hstack([xn, pn_rel]), mode="reduced")
        except np.linalg.LinAlgError as exc:
            raise XferError(
                f"QR failed in relative geometric distortion: {exc}",
                code="xfer.linalg",
            ) from exc
        r_a = r_cat[:, :d_x]
        r_b = r_cat[:, d_x:]
        ga = r_a @ r_a.T
        gb = r_b @ r_b.T
        denom = _safe_fro_norm(ga)
        if denom == 0.0:
            return 0.0
        num = _safe_fro_norm(gb - ga)
        val = num / denom

    if not math.isfinite(val):
        raise XferError("relative geometric distortion overflowed float64", code="xfer.overflow")
    return _canonical_zero(val)


def _gram_fro_norm(a: NDArray[np.float64]) -> float:
    """Compute ``||A A^T||_F`` using the smaller of ``(n, n)`` or ``(d, d)`` Gram matrices."""
    n, d = int(a.shape[0]), int(a.shape[1])
    g = (a @ a.T) if n <= d else (a.T @ a)
    return _safe_fro_norm(g)


# --------------------------------------------------------------------------- 1. Concept Manifolds


@dataclass(frozen=True)
class ConceptManifold:
    """Constructed target concept manifold geometry in ``R^dim`` with exact spectral diagnostics."""

    kind: Literal["circle", "helix", "torus", "simplex"]
    n_concepts: int
    dim: int
    points: NDArray[np.float64]
    periods: tuple[float, ...] | None
    radius: float
    pitch: float | None
    welch_coherence_bound: float
    empirical_coherence: float
    condition_number: float
    effective_rank: float
    manifold_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", _freeze_array(self.points))
        if not self.manifold_digest:
            object.__setattr__(
                self,
                "manifold_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "condition_number": self.condition_number,
            "dim": self.dim,
            "effective_rank": self.effective_rank,
            "empirical_coherence": self.empirical_coherence,
            "kind": self.kind,
            "n_concepts": self.n_concepts,
            "periods": None if self.periods is None else list(self.periods),
            "pitch": self.pitch,
            "points": self.points.tolist(),
            "radius": self.radius,
            "welch_coherence_bound": self.welch_coherence_bound,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["manifold_digest"] = self.manifold_digest
        return out

    def to_torch(self, dtype: Any = None, device: Any = None) -> torch.Tensor:
        """Return a writable PyTorch tensor copy of ``points``."""
        return _to_writable_torch(self.points, dtype=dtype, device=device, what="manifold points")


def build_concept_manifold(
    kind: Literal["circle", "helix", "torus", "simplex"],
    n_concepts: int,
    dim: int,
    *,
    periods: float | Sequence[float] | None = None,
    radius: float = 1.0,
    pitch: float = 0.25,
    seed: int = 0,
) -> ConceptManifold:
    """Construct an exact closed-form target concept manifold in ``R^dim``.

    Supported geometries:

    * ``"circle"``: exact cyclic ``Z_n`` embedding on ``S^1`` in ``R^dim`` (``dim >= 2``);
    * ``"helix"``: exact modular + linear progression helix
      ``(r cos(2 pi k / p), r sin(2 pi k / p), pitch * k_norm)`` in ``R^dim`` (``dim >= 3``);
    * ``"torus"``: exact flat multi-periodic Clifford torus ``S^1 x ... x S^1`` in ``R^dim``
      for ``periods = (p_1, ..., p_m)`` (``dim >= 2m``, equal-radius circles with total norm ``r``);
    * ``"simplex"``: exact Welch regular simplex Equiangular Tight Frame (ETF) of ``K`` concepts
      in ``R^dim`` (``dim >= K - 1``) achieving exact pairwise cosine ``-1 / (K - 1)``.
    """
    if type(kind) is not str or kind not in _MANIFOLD_KINDS:
        raise XferError(
            f"kind must be one of {sorted(_MANIFOLD_KINDS)}, got {kind!r}",
            code="xfer.invalid",
        )
    k_num = _check_int(n_concepts, "n_concepts", min_value=2)
    d = _check_int(dim, "dim", min_value=1)
    rad = _check_pos_float(radius, "radius")
    pitch_f = _check_nonneg_float(pitch, "pitch")
    _check_int(seed, "seed", min_value=0)

    pts = np.zeros((k_num, d), dtype=np.float64)
    used_periods: tuple[float, ...] | None = None
    used_pitch: float | None = None

    if kind == "circle":
        if d < 2:
            raise XferError(f"circle manifold requires dim >= 2, got {d}", code="xfer.invalid")
        angles = (2.0 * math.pi / float(k_num)) * np.arange(k_num, dtype=np.float64)
        pts[:, 0] = rad * np.cos(angles)
        pts[:, 1] = rad * np.sin(angles)
        used_periods = (float(k_num),)

    elif kind == "helix":
        if periods is None:
            parsed_p: tuple[float, ...] = (float(max(2, k_num // 2)),)
        else:
            parsed_p = _parse_periods(periods, "periods")
        n_harm = len(parsed_p)
        min_d = 2 * n_harm + 1
        if d < min_d:
            raise XferError(
                f"helix manifold with {n_harm} period(s) requires dim >= {min_d}, got {d}",
                code="xfer.invalid",
            )
        ks = np.arange(k_num, dtype=np.float64)
        circ_r = rad / math.sqrt(float(n_harm))
        for j, p_val in enumerate(parsed_p):
            freq = 2.0 * math.pi / p_val
            if not math.isfinite(freq) or not math.isfinite(freq * float(k_num - 1)):
                raise XferError(
                    f"helix angular frequency for periods[{j}] overflowed float64",
                    code="xfer.overflow",
                )
            ang = freq * ks
            pts[:, 2 * j] = circ_r * np.cos(ang)
            pts[:, 2 * j + 1] = circ_r * np.sin(ang)
        # Centered linear progression in [-0.5, 0.5] with constant step pitch / (K - 1)
        k_norm = (ks / float(k_num - 1)) - 0.5
        pts[:, 2 * n_harm] = pitch_f * k_norm
        used_periods = parsed_p
        used_pitch = pitch_f

    elif kind == "torus":
        if periods is None:
            p1 = max(2, math.isqrt(k_num))
            p2 = max(p1 + 1, math.ceil(k_num / p1))
            while math.gcd(p1, p2) != 1:
                p2 += 1
            parsed_t: tuple[float, ...] = (float(p1), float(p2))
        else:
            parsed_t = _parse_periods(periods, "periods")
        m_circles = len(parsed_t)
        min_d_t = 2 * m_circles
        if d < min_d_t:
            raise XferError(
                f"torus manifold with {m_circles} period(s) requires dim >= {min_d_t}, got {d}",
                code="xfer.invalid",
            )
        ks = np.arange(k_num, dtype=np.float64)
        circ_scale = rad / math.sqrt(float(m_circles))
        for j, p_val in enumerate(parsed_t):
            freq = 2.0 * math.pi / p_val
            if not math.isfinite(freq) or not math.isfinite(freq * float(k_num - 1)):
                raise XferError(
                    f"torus angular frequency for periods[{j}] overflowed float64",
                    code="xfer.overflow",
                )
            ang = freq * ks
            pts[:, 2 * j] = circ_scale * np.cos(ang)
            pts[:, 2 * j + 1] = circ_scale * np.sin(ang)
        used_periods = parsed_t

    else:
        # Exact Welch Regular Simplex ETF via Helmert orthogonal matrix H (K x (K - 1)):
        # H^T H = I_{K-1}, 1^T H = 0 => H H^T = I_K - (1/K) 1 1^T.
        # V = sqrt(K / (K - 1)) * H has unit rows and exact off-diagonal inner product -1 / (K - 1).
        if d < k_num - 1:
            raise XferError(
                f"simplex ETF manifold of {k_num} concepts requires dim >= {k_num - 1}, got {d}",
                code="xfer.invalid",
            )
        etf_scale = rad * math.sqrt(float(k_num) / float(k_num - 1))
        if not math.isfinite(etf_scale):
            raise XferError(
                "simplex ETF scale radius * sqrt(K / (K - 1)) overflowed float64",
                code="xfer.overflow",
            )
        helmert = np.zeros((k_num, k_num - 1), dtype=np.float64)
        for j in range(k_num - 1):
            denom = math.sqrt(float((j + 1) * (j + 2)))
            helmert[: j + 1, j] = 1.0 / denom
            helmert[j + 1, j] = -float(j + 1) / denom
        pts[:, : k_num - 1] = etf_scale * helmert

    if not bool(np.all(np.isfinite(pts))):
        raise XferError("concept manifold coordinates overflowed float64", code="xfer.overflow")
    pts = np.where(pts == 0.0, 0.0, pts)

    welch_b = _welch_coherence_bound(k_num, d)
    emp_coh = _empirical_mutual_coherence(pts)
    cond = _intrinsic_condition_number(pts)
    p_unit, _, _ = _center_scaled(pts)
    eff_rank, _ = _participation_ratio_from_unit(p_unit)

    return ConceptManifold(
        kind=kind,
        n_concepts=k_num,
        dim=d,
        points=pts,
        periods=used_periods,
        radius=rad,
        pitch=used_pitch,
        welch_coherence_bound=welch_b,
        empirical_coherence=emp_coh,
        condition_number=cond,
        effective_rank=eff_rank,
    )


# --------------------------------------------------------------------------- 2. Manifold Projection


@dataclass(frozen=True)
class ManifoldProjectionResult:
    """Result of aligning representations onto a target :class:`ConceptManifold`."""

    mode: Literal["orthogonal", "ridge"]
    projection_matrix: NDArray[np.float64]
    bias: NDArray[np.float64]
    projected_representations: NDArray[np.float64]
    pre_alignment_mse: float | None
    post_alignment_mse: float | None
    relative_distortion: float
    pre_coherence: float
    post_coherence: float
    welch_bound_target: float
    welch_gap_after: float
    source_dim: int
    target_dim: int
    n_samples: int
    ridge_lam: float | None
    manifold_kind: str
    projection_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "projection_matrix", _freeze_array(self.projection_matrix))
        object.__setattr__(self, "bias", _freeze_array(self.bias))
        object.__setattr__(
            self, "projected_representations", _freeze_array(self.projected_representations)
        )
        if not self.projection_digest:
            object.__setattr__(
                self,
                "projection_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "bias": self.bias.tolist(),
            "manifold_kind": self.manifold_kind,
            "mode": self.mode,
            "n_samples": self.n_samples,
            "post_alignment_mse": self.post_alignment_mse,
            "post_coherence": self.post_coherence,
            "pre_alignment_mse": self.pre_alignment_mse,
            "pre_coherence": self.pre_coherence,
            "projected_representations": self.projected_representations.tolist(),
            "projection_matrix": self.projection_matrix.tolist(),
            "relative_distortion": self.relative_distortion,
            "ridge_lam": self.ridge_lam,
            "source_dim": self.source_dim,
            "target_dim": self.target_dim,
            "welch_bound_target": self.welch_bound_target,
            "welch_gap_after": self.welch_gap_after,
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["projection_digest"] = self.projection_digest
        return out

    def to_torch(
        self,
        dtype: Any = None,
        device: Any = None,
    ) -> dict[str, torch.Tensor]:
        """Return writable PyTorch tensors for ``projection_matrix``, ``bias``, and projections."""
        return {
            "bias": _to_writable_torch(self.bias, dtype=dtype, device=device, what="bias"),
            "projected_representations": _to_writable_torch(
                self.projected_representations,
                dtype=dtype,
                device=device,
                what="projected_representations",
            ),
            "projection_matrix": _to_writable_torch(
                self.projection_matrix,
                dtype=dtype,
                device=device,
                what="projection_matrix",
            ),
        }


def project_to_concept_manifold(
    representations: Any,
    target_manifold: ConceptManifold | Any,
    *,
    concept_indices: Any | None = None,
    mode: Literal["orthogonal", "ridge"] = "orthogonal",
    ridge_lam: float = 1e-4,
) -> ManifoldProjectionResult:
    """Align representations ``(N, d_in)`` onto a target concept manifold ``(K, d_target)``.

    * ``mode="orthogonal"``: exact centered Orthogonal Procrustes (unit scale, zero norm/distance
      distortion when ``d_in <= d_target``; partial orthogonal isometry when ``d_in > d_target``);
    * ``mode="ridge"``: scale-safe SVD regularized ridge projection handling arbitrary
      ``d_in -> d_target``.
    """
    if type(mode) is not str or mode not in _PROJECTION_MODES:
        raise XferError(
            f"mode must be one of {sorted(_PROJECTION_MODES)}, got {mode!r}",
            code="xfer.invalid",
        )
    lam_f = _check_nonneg_float(ridge_lam, "ridge_lam")

    x_arr = _as_2d_matrix(representations, "representations", min_rows=2, min_cols=1)
    n, d_in = int(x_arr.shape[0]), int(x_arr.shape[1])

    if isinstance(target_manifold, ConceptManifold):
        m_pts = target_manifold.points
        m_kind = target_manifold.kind
    else:
        m_pts = _as_2d_matrix(target_manifold, "target_manifold", min_rows=2, min_cols=1)
        m_kind = "custom"
    k_concepts, d_tgt = int(m_pts.shape[0]), int(m_pts.shape[1])

    if concept_indices is None:
        if n != k_concepts:
            raise XferError(
                f"representations rows ({n}) must match target_manifold rows ({k_concepts}) "
                f"when concept_indices is None",
                code="xfer.shape_mismatch",
            )
        targets = m_pts
    else:
        idx_arr = _parse_concept_indices(concept_indices, n, k_concepts)
        targets = np.ascontiguousarray(m_pts[idx_arr], dtype=np.float64)

    x_unit, mu_x, x_scale = _center_scaled(x_arr)
    t_unit, mu_t, t_scale = _center_scaled(targets)

    if x_scale == 0.0 or t_scale == 0.0:
        proj_mat = np.zeros((d_in, d_tgt), dtype=np.float64)
        bias = mu_t.copy()
        projected = np.broadcast_to(mu_t[None, :], (n, d_tgt)).copy()
    elif mode == "orthogonal":
        try:
            cross = x_unit.T @ t_unit
            u_c, _, vt_c = np.linalg.svd(cross, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise XferError(
                f"orthogonal manifold projection SVD failed: {exc}",
                code="xfer.linalg",
            ) from exc
        proj_mat = np.ascontiguousarray(u_c @ vt_c, dtype=np.float64)
        # Apply centered isometry safely at extreme scales: (X - mu_x) @ P + mu_t
        mapped_c = _safe_scale(_safe_matmul(x_unit, proj_mat), x_scale)
        projected = _safe_add_broadcast(mapped_c, mu_t, "projected_representations")
        bias = _safe_sub_vec(mu_t, _safe_matmul(mu_x.reshape(1, -1), proj_mat).reshape(d_tgt))
    else:
        # Scale-safe log-space SVD ridge projection:
        # P = (t_scale / x_scale) V diag(s / (s^2 + lam_s)) U^T T_u
        # Keep log_filt_p = log_tx + log_f and log_sf = log_si + log_f in log-space,
        # shifting each by its max entry before exp() and flushing only after combining scales.
        try:
            u_x, s_x, vt_x = np.linalg.svd(x_unit, full_matrices=False)
        except np.linalg.LinAlgError as exc:
            raise XferError(
                f"ridge manifold projection SVD failed: {exc}",
                code="xfer.linalg",
            ) from exc
        s_max = float(s_x[0]) if s_x.size > 0 else 0.0
        log_tx = math.log(t_scale) - math.log(x_scale)
        log_t = math.log(t_scale)
        log_f = np.full(s_x.shape, -math.inf, dtype=np.float64)
        log_sf = np.full(s_x.shape, -math.inf, dtype=np.float64)
        if s_max > 0.0:
            if lam_f == 0.0:
                tol_s = max(n, d_in) * _F64_EPS * s_max
                for i in range(s_x.size):
                    si = float(s_x[i])
                    if si > tol_s:
                        log_f[i] = -math.log(si)
                        log_sf[i] = 0.0
            else:
                log_lam_s = math.log(lam_f) - 2.0 * math.log(x_scale)
                for i in range(s_x.size):
                    si = float(s_x[i])
                    if si <= 0.0:
                        continue
                    log_si = math.log(si)
                    log_denom = float(np.logaddexp(2.0 * log_si, log_lam_s))
                    log_fi = log_si - log_denom
                    log_f[i] = log_fi
                    log_sf[i] = log_si + log_fi

        active = np.isfinite(log_f)
        if not bool(np.any(active)):
            proj_mat = np.zeros((d_in, d_tgt), dtype=np.float64)
            projected = np.broadcast_to(mu_t[None, :], (n, d_tgt)).copy()
            bias = mu_t.copy()
        else:
            ut_t = _safe_matmul(u_x.T, t_unit)

            # 1. Materialize proj_mat using shifted log_filt_p = log_tx + log_f
            log_filt_p = np.where(active, log_tx + log_f, -math.inf)
            max_log_p = float(np.max(log_filt_p))
            delta_p = log_filt_p - max_log_p
            keep_p = active & (delta_p >= -745.0)
            with np.errstate(under="ignore"):
                filt_p_shifted = np.where(keep_p, np.exp(np.where(keep_p, delta_p, -745.0)), 0.0)
            p_unit_mat = _safe_matmul(vt_x.T * filt_p_shifted[None, :], ut_t)
            proj_mat = _materialize_from_log_scale(
                p_unit_mat,
                max_log_p,
                "ridge projection_matrix",
            )

            # 2. Materialize mapped_c using shifted log_mapped_sf = log(t_scale) + log_sf
            log_mapped_sf = np.where(active, log_t + log_sf, -math.inf)
            max_log_sf = float(np.max(log_mapped_sf))
            delta_sf = log_mapped_sf - max_log_sf
            keep_sf = active & (delta_sf >= -745.0)
            with np.errstate(under="ignore"):
                sf_shifted = np.where(keep_sf, np.exp(np.where(keep_sf, delta_sf, -745.0)), 0.0)
            mapped_u = _safe_matmul(u_x * sf_shifted[None, :], ut_t)
            mapped_c = _materialize_from_log_scale(
                mapped_u,
                max_log_sf,
                "projected_representations",
            )
            projected = _safe_add_broadcast(mapped_c, mu_t, "projected_representations")
            bias = _safe_sub_vec(mu_t, _safe_matmul(mu_x.reshape(1, -1), proj_mat).reshape(d_tgt))

    pre_mse = _safe_mse_between(x_arr, targets) if d_in == d_tgt else None
    post_mse = _safe_mse_between(projected, targets)

    p_unit, _, p_scale = _center_scaled(projected)
    rel_dist = _relative_gram_distortion(x_unit, x_scale, p_unit, p_scale)

    pre_coh = _empirical_mutual_coherence(x_arr)
    post_coh = _empirical_mutual_coherence(projected)
    welch_tgt = _welch_coherence_bound(n, d_tgt)
    welch_gap = _canonical_zero(max(0.0, post_coh - welch_tgt))

    return ManifoldProjectionResult(
        mode=mode,
        projection_matrix=proj_mat,
        bias=bias,
        projected_representations=projected,
        pre_alignment_mse=pre_mse,
        post_alignment_mse=post_mse,
        relative_distortion=rel_dist,
        pre_coherence=pre_coh,
        post_coherence=post_coh,
        welch_bound_target=welch_tgt,
        welch_gap_after=welch_gap,
        source_dim=d_in,
        target_dim=d_tgt,
        n_samples=n,
        ridge_lam=lam_f if mode == "ridge" else None,
        manifold_kind=m_kind,
    )


def _materialize_from_log_scale(
    arr: NDArray[np.float64],
    log_scale: float,
    what: str,
) -> NDArray[np.float64]:
    """Scale ``arr * exp(log_scale)`` stably with overflow check and late underflow flush."""
    if arr.size == 0:
        return np.zeros_like(arr)
    a_max = float(np.max(np.abs(arr)))
    if a_max == 0.0:
        return np.zeros_like(arr)
    log_total = log_scale + math.log(a_max)
    if log_total > _LOG_MAX_F64:
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    if log_total < -745.0:
        return np.zeros_like(arr)
    sa = _pow2_scale(a_max)
    arr_u = arr / sa
    log_rest = log_scale + math.log(sa)
    with np.errstate(over="ignore", under="ignore"):
        if log_rest < -700.0:
            half = 0.5 * log_rest
            out = (arr_u * math.exp(half)) * math.exp(log_rest - half)
        else:
            out = arr_u * math.exp(log_rest)
    if not bool(np.all(np.isfinite(out))):
        raise XferError(f"{what} overflowed float64", code="xfer.overflow")
    return out


def _safe_add_broadcast(
    mat: NDArray[np.float64],
    vec: NDArray[np.float64],
    what: str,
) -> NDArray[np.float64]:
    m_max = max(float(np.max(np.abs(mat))), float(np.max(np.abs(vec))))
    if m_max == 0.0:
        return np.zeros_like(mat)
    if m_max <= 1e150:
        out = mat + vec[None, :]
        if not bool(np.all(np.isfinite(out))):
            raise XferError(f"{what} overflowed float64", code="xfer.overflow")
        return np.where(out == 0.0, 0.0, out)
    sc = _pow2_scale(m_max)
    sum_u = (mat / sc) + (vec / sc)[None, :]
    return _safe_scale(sum_u, sc)


def _safe_sub_vec(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    m_max = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    if m_max == 0.0:
        return np.zeros_like(a)
    if m_max <= 1e150:
        out = a - b
        if not bool(np.all(np.isfinite(out))):
            raise XferError("projection bias overflowed float64", code="xfer.overflow")
        return np.where(out == 0.0, 0.0, out)
    sc = _pow2_scale(m_max)
    diff_u = (a / sc) - (b / sc)
    return _safe_scale(diff_u, sc)


# --------------------------------------------------------------------------- 3. Spectral Init


@dataclass(frozen=True)
class SpectralInitResult:
    """Coordinate-invariant cross-width spectral initialization result at step 0."""

    student_matrix: NDArray[np.float64]
    teacher_dim: int
    target_dim: int
    n_rows: int
    mode: Literal["eigen_spectrum", "isometric_pad"]
    preserve_subspace: bool
    seed: int
    teacher_singular_values: NDArray[np.float64]
    student_singular_values: NDArray[np.float64]
    spectral_l2_distance: float
    normalized_spectral_l2_distance: float
    explained_energy_ratio: float
    frobenius_energy_ratio: float
    init_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "student_matrix", _freeze_array(self.student_matrix))
        object.__setattr__(
            self, "teacher_singular_values", _freeze_array(self.teacher_singular_values)
        )
        object.__setattr__(
            self, "student_singular_values", _freeze_array(self.student_singular_values)
        )
        if not self.init_digest:
            object.__setattr__(
                self,
                "init_digest",
                canonical_digest(self._digest_payload()),
            )

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "explained_energy_ratio": self.explained_energy_ratio,
            "frobenius_energy_ratio": self.frobenius_energy_ratio,
            "mode": self.mode,
            "n_rows": self.n_rows,
            "normalized_spectral_l2_distance": self.normalized_spectral_l2_distance,
            "preserve_subspace": self.preserve_subspace,
            "seed": self.seed,
            "spectral_l2_distance": self.spectral_l2_distance,
            "student_matrix": self.student_matrix.tolist(),
            "student_singular_values": self.student_singular_values.tolist(),
            "target_dim": self.target_dim,
            "teacher_dim": self.teacher_dim,
            "teacher_singular_values": self.teacher_singular_values.tolist(),
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["init_digest"] = self.init_digest
        return out

    def to_torch(self, dtype: Any = None, device: Any = None) -> torch.Tensor:
        """Return a writable PyTorch tensor copy of ``student_matrix``."""
        return _to_writable_torch(
            self.student_matrix,
            dtype=dtype,
            device=device,
            what="student_matrix",
        )


def spectral_initialize_student(
    teacher_matrix: Any,
    target_dim: int,
    *,
    mode: Literal["eigen_spectrum", "isometric_pad"] = "eigen_spectrum",
    preserve_subspace: bool = True,
    seed: int = 0,
) -> SpectralInitResult:
    """Coordinate-invariant cross-width spectral initialization at step 0.

    Accepts a teacher representation matrix ``(N, d_t)`` or weight matrix ``(d_out, d_t)`` and
    constructs a student matrix of shape ``(m, target_dim)`` cleanly scaled on ``1e-100..1e100``:

    * **Widening** (``target_dim > d_t``): embeds the teacher's singular spectrum and top principal
      subspace via an isometric/Haar-completed orthogonal frame. In ``mode="eigen_spectrum"``,
      adds a smooth full-rank spectral tail continuation while preserving exact Frobenius energy
      ``||S||_F == ||T||_F`` and top-``r_t`` singular subspaces. In ``mode="isometric_pad"``,
      performs a zero-tail isometric embedding (``S S^T == T T^T``, ``spectral_l2_distance == 0``).
    * **Narrowing** (``target_dim < d_t``): optimal Eckart--Young truncated spectral projection
      retaining maximum spectral energy ``explained_energy_ratio``.
    * **Equal width** (``target_dim == d_t``): exact spectrum preservation (identity copy when
      ``preserve_subspace=True``, or Haar-rotated isometry when ``preserve_subspace=False``).
    """
    if type(mode) is not str or mode not in _SPECTRAL_INIT_MODES:
        raise XferError(
            f"mode must be one of {sorted(_SPECTRAL_INIT_MODES)}, got {mode!r}",
            code="xfer.invalid",
        )
    d_s = _check_int(target_dim, "target_dim", min_value=1)
    keep_sub = _check_bool(preserve_subspace, "preserve_subspace")
    seed_i = _check_int(seed, "seed", min_value=0)

    t_arr = _as_2d_matrix(teacher_matrix, "teacher_matrix", min_rows=1, min_cols=1)
    m, d_t = int(t_arr.shape[0]), int(t_arr.shape[1])
    r_t = min(m, d_t)
    r_s = min(m, d_s)

    t_max = float(np.max(np.abs(t_arr)))
    if t_max == 0.0:
        return SpectralInitResult(
            student_matrix=np.zeros((m, d_s), dtype=np.float64),
            teacher_dim=d_t,
            target_dim=d_s,
            n_rows=m,
            mode=mode,
            preserve_subspace=keep_sub,
            seed=seed_i,
            teacher_singular_values=np.zeros(r_t, dtype=np.float64),
            student_singular_values=np.zeros(r_s, dtype=np.float64),
            spectral_l2_distance=0.0,
            normalized_spectral_l2_distance=0.0,
            explained_energy_ratio=1.0,
            frobenius_energy_ratio=1.0,
        )

    sc = _pow2_scale(t_max)
    t_unit = t_arr / sc
    try:
        u_t, s_t_u, vt_t = np.linalg.svd(t_unit, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise XferError(
            f"spectral_initialize_student SVD failed: {exc}",
            code="xfer.linalg",
        ) from exc

    rng = np.random.default_rng(seed_i)
    e_t_u = math.fsum((s_t_u * s_t_u).tolist())

    if d_s == d_t:
        s_s_u = s_t_u.copy()
        if keep_sub:
            s_unit = t_unit.copy()
        else:
            q_rot = _haar_orthonormal_frame(rng, d_t, d_t)
            s_unit = t_unit @ q_rot
    elif d_s < d_t:
        # Optimal Eckart-Young truncated spectral projection
        s_s_u = s_t_u[:r_s].copy()
        u_s = u_t[:, :r_s]
        core = u_s * s_s_u[None, :]  # (m, r_s)
        if keep_sub:
            if r_s == d_s:
                s_unit = core
            else:
                s_unit = np.zeros((m, d_s), dtype=np.float64)
                s_unit[:, :r_s] = core
        else:
            v_s = _haar_orthonormal_frame(rng, d_s, r_s)
            s_unit = core @ v_s.T
    else:
        # Widening: d_s > d_t
        r_extra = r_s - r_t
        v_t = vt_t.T  # (d_t, r_t)
        if r_extra == 0:
            s_s_u = s_t_u.copy()
            u_s = u_t
            if keep_sub:
                v_s = np.zeros((d_s, r_t), dtype=np.float64)
                v_s[:d_t, :] = v_t
            else:
                v_s = _haar_orthonormal_frame(rng, d_s, r_t)
            s_unit = (u_s * s_s_u[None, :]) @ v_s.T
        else:
            u_perp = _complete_orthonormal_columns(u_t, r_extra, rng)
            u_s = np.concatenate([u_t, u_perp], axis=1)  # (m, r_s)
            if keep_sub:
                q_extra = _haar_orthonormal_frame(rng, d_s - d_t, r_extra)
                v_s = np.zeros((d_s, r_s), dtype=np.float64)
                v_s[:d_t, :r_t] = v_t
                v_s[d_t:, r_t:] = q_extra
            else:
                v_s = _haar_orthonormal_frame(rng, d_s, r_s)

            if mode == "isometric_pad":
                s_s_u = np.concatenate([s_t_u, np.zeros(r_extra, dtype=np.float64)])
            else:
                # Smooth spectral tail continuation preserving Frobenius energy & top-r_t order
                s_max_u = float(s_t_u[0])
                s_last_u = float(s_t_u[-1])
                if s_max_u <= 0.0 or s_last_u <= 1e-12 * s_max_u:
                    s_s_u = np.concatenate([s_t_u, np.zeros(r_extra, dtype=np.float64)])
                else:
                    if r_t >= 2 and float(s_t_u[-2]) > 0.0:
                        rho = min(0.85, max(0.25, s_last_u / float(s_t_u[-2])))
                    else:
                        rho = 0.5
                    powers = rho ** np.arange(1, r_extra + 1, dtype=np.float64)
                    tail = s_last_u * powers
                    e_tail = math.fsum((tail * tail).tolist())
                    max_tail_energy = 0.05 * e_t_u
                    if e_tail > max_tail_energy and e_tail > 0.0:
                        tail = tail * math.sqrt(max_tail_energy / e_tail)
                        e_tail = math.fsum((tail * tail).tolist())
                    beta = math.sqrt(e_t_u / (e_t_u + e_tail)) if e_t_u > 0.0 else 1.0
                    s_s_u = np.concatenate([s_t_u * beta, tail * beta])
            s_unit = (u_s * s_s_u[None, :]) @ v_s.T

    # Lift student matrix and singular values back to original scale safely
    student_mat = _safe_scale(s_unit, sc)
    teacher_sv = _safe_scale(s_t_u, sc)
    student_sv = _safe_scale(s_s_u, sc)

    # Exact spectral L2 distance on zero-padded spectra
    l_max = max(r_t, r_s)
    st_pad = np.zeros(l_max, dtype=np.float64)
    ss_pad = np.zeros(l_max, dtype=np.float64)
    st_pad[:r_t] = s_t_u
    ss_pad[:r_s] = s_s_u
    spec_diff_u = math.sqrt(math.fsum(((st_pad - ss_pad) ** 2).tolist()))
    t_spec_norm_u = math.sqrt(e_t_u)

    if spec_diff_u == 0.0:
        spec_l2 = 0.0
        norm_spec_l2 = 0.0
    else:
        log_spec_l2 = math.log(sc) + math.log(spec_diff_u)
        if log_spec_l2 > _LOG_MAX_F64:
            raise XferError("spectral_l2_distance overflowed float64", code="xfer.overflow")
        spec_l2 = 0.0 if log_spec_l2 < -745.0 else _canonical_zero(math.exp(log_spec_l2))
        norm_spec_l2 = _canonical_zero(spec_diff_u / t_spec_norm_u) if t_spec_norm_u > 0.0 else 0.0

    r_common = min(r_t, r_s)
    e_kept_u = math.fsum((s_t_u[:r_common] ** 2).tolist())
    e_s_u = math.fsum((s_s_u * s_s_u).tolist())
    explained = _canonical_zero(min(1.0, max(0.0, e_kept_u / e_t_u))) if e_t_u > 0.0 else 1.0
    frob_ratio = _canonical_zero(e_s_u / e_t_u) if e_t_u > 0.0 else 1.0

    return SpectralInitResult(
        student_matrix=student_mat,
        teacher_dim=d_t,
        target_dim=d_s,
        n_rows=m,
        mode=mode,
        preserve_subspace=keep_sub,
        seed=seed_i,
        teacher_singular_values=teacher_sv,
        student_singular_values=student_sv,
        spectral_l2_distance=spec_l2,
        normalized_spectral_l2_distance=norm_spec_l2,
        explained_energy_ratio=explained,
        frobenius_energy_ratio=frob_ratio,
    )
