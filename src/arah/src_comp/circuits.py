"""Zero-parameter exact compiled circuits, neural Fourier decompiler, and general inverse compiler.

Implements:

* :class:`SE3FrameCircuit` and :func:`verify_se3_equivariance` — zero-parameter right-handed
  Gram-Schmidt orthonormal ``SO(3)`` frame construction and exact ``SE(3)``-equivariant coordinate
  transforms.
* :class:`POCSProjectionLayer`, :class:`POCSConvergenceReport`, and
  :func:`pocs_convergence_certificate` — zero-parameter alternating-projection (POCS /
  Shake-Rattle) constraint solver combining ``SO(3)``-equivariant soft clearance repulsion with
  inner exact rigid pairwise-distance projections, plus exact Fejér, Friedrichs, infeasible-gap,
  non-expansiveness, and relaxed-POCS convergence certificates.
* :class:`FourierModAddCircuit` and :func:`decompile_mod_add_circuit` — exact compiled DFT/Givens
  modular-addition circuit and 2D-DFT neural decompiler with exhaustive ``p^2`` round-trip
  verification via :func:`arah.eval.contracts.check_contract`.
* :class:`SymbolicProgramIR`, :class:`InverseCompileResult`, :func:`decompile_to_symbolic_ir`,
  and :func:`recompile_portable` — general inverse compiler recovering compact symbolic programs
  (``"mod_add_fourier"``, ``"linear_threshold"``, ``"finite_state_transition"``) and recompiling
  them to pure portable Python or compact zero-donor PyTorch modules with rebuildable
  ``arah.recipe`` specifications.
* :class:`LQRCircuit`, :class:`LQRCompileResult`, and :func:`compile_lqr_circuit` — exact
  zero-training discrete-time Linear Quadratic Regulator (LQR) feedback controller compiled
  directly from linear dynamics ``(A, B)`` and quadratic cost matrices ``(Q >= 0, R > 0)`` via
  pure-NumPy structure-preserving doubling (SDA) for the Discrete Algebraic Riccati Equation.

Off-POSIX safe: zero eager ``arah.store`` or ``fcntl`` imports.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, overload

import numpy as np
import torch
from torch import nn

from arah._canonical import canonical_digest, canonical_dumps
from arah.arch.spec import _pow2_scale
from arah.errors import ArahError, SourceError
from arah.eval.contracts import (
    ContractVerdict,
    EquivarianceContract,
    EvidenceKind,
    FiniteDomain,
    IdentityContract,
    check_contract,
)
from arah.recipe._crtrig import cr_cos_sin_turns
from arah.recipe.base import Neg
from arah.recipe.base import to_json as construction_to_json
from arah.recipe.composite import dft
from arah.recipe.elementary import literal
from arah.recipe.recipe import Recipe
from arah.tensor_id import TensorSpec, dtype_name

__all__ = [
    "DecompiledCircuitResult",
    "FiniteStateTransitionCircuit",
    "FourierModAddCircuit",
    "IRKind",
    "InverseCompileResult",
    "LQRCircuit",
    "LQRCompileResult",
    "LinearThresholdCircuit",
    "POCSConvergenceReport",
    "POCSProjectionLayer",
    "RecompileTarget",
    "SE3EquivarianceReport",
    "SE3FrameCircuit",
    "SymbolicProgramIR",
    "compile_lqr_circuit",
    "decompile_mod_add_circuit",
    "decompile_to_symbolic_ir",
    "pocs_convergence_certificate",
    "recompile_portable",
    "verify_se3_equivariance",
]

IRKind = Literal["mod_add_fourier", "linear_threshold", "finite_state_transition"]
RecompileTarget = Literal["python", "torch_exact_recipe"]

_FLOAT_DTYPES = frozenset({torch.float32, torch.float64})
_VALID_IR_KINDS = frozenset({"mod_add_fourier", "linear_threshold", "finite_state_transition"})
_VALID_TARGETS = frozenset({"python", "torch_exact_recipe"})


# --------------------------------------------------------------------------- Validation helpers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_utf8_str(value: object, name: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise SourceError(
            f"{name} must be a str, got {type(value).__name__}",
            code="src.invalid",
        )
    if not allow_empty and not value.strip():
        raise SourceError(f"{name} must be a non-empty str", code="src.invalid")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SourceError(
            f"{name} contains a lone UTF-16 surrogate and cannot be UTF-8 encoded",
            code="src.invalid",
        ) from exc
    return value


def _check_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise SourceError(
            f"{name} must be an int (not bool), got {type(value).__name__}",
            code="src.invalid",
        )
    out = int(value)
    if min_value is not None and out < min_value:
        raise SourceError(f"{name} must be >= {min_value}, got {out}", code="src.invalid")
    if max_value is not None and out > max_value:
        raise SourceError(f"{name} must be <= {max_value}, got {out}", code="src.invalid")
    return out


def _check_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise SourceError(
            f"{name} must be a finite real number (not bool/complex), got {type(value).__name__}",
            code="src.invalid",
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise SourceError(f"{name} overflows float64, got {value!r}", code="src.overflow") from exc
    if not math.isfinite(out):
        raise SourceError(f"{name} must be finite (no NaN/Inf), got {value!r}", code="src.invalid")
    if min_value is not None:
        if strict_min and out <= min_value:
            raise SourceError(f"{name} must be > {min_value}, got {out!r}", code="src.invalid")
        if not strict_min and out < min_value:
            raise SourceError(f"{name} must be >= {min_value}, got {out!r}", code="src.invalid")
    if max_value is not None and out > max_value:
        raise SourceError(f"{name} must be <= {max_value}, got {out!r}", code="src.invalid")
    return _canon_zero(out)


def _check_float_tensor(
    t: object,
    name: str,
    *,
    min_ndim: int = 1,
    last_dim: int | None = None,
) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise SourceError(
            f"{name} must be a torch.Tensor, got {type(t).__name__}",
            code="src.invalid",
        )
    if t.dtype == torch.bool or t.is_complex() or not t.is_floating_point():
        raise SourceError(
            f"{name} must be a real floating-point tensor, got dtype={t.dtype}",
            code="src.invalid",
        )
    if t.ndim < min_ndim:
        raise SourceError(
            f"{name} must have ndim >= {min_ndim}, got shape {tuple(t.shape)}",
            code="src.invalid",
        )
    if t.numel() == 0:
        raise SourceError(f"{name} must be non-empty", code="src.invalid")
    if last_dim is not None and t.shape[-1] != last_dim:
        raise SourceError(
            f"{name} must have last dim == {last_dim}, got shape {tuple(t.shape)}",
            code="src.invalid",
        )
    if not bool(torch.isfinite(t.detach()).all().item()):
        raise SourceError(f"{name} contains non-finite values (NaN or Inf)", code="src.nonfinite")
    return t


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_json(v) for k, v in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze_json(v) for v in value)
    return value


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw_json(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(v) for v in value]
    return value


# --------------------------------------------------------------------------- 1. SE(3) Frame Circuit


class SE3FrameCircuit(nn.Module):
    """Zero-parameter exact right-handed ``SO(3)`` frame builder and ``SE(3)``-equivariant layer.

    Given three non-collinear 3D anchor points ``(p0, p1, p2)``, builds the exact right-handed
    Gram-Schmidt orthonormal frame ``R in SO(3)`` (``det(R) = +1``, ``R^T R = I``) with origin
    ``t = p0``:

    * ``e1 = (p1 - p0) / ||p1 - p0||_2``
    * ``u2 = (p2 - p0) - <(p2 - p0), e1> e1``
    * ``e2 = u2 / ||u2||_2``
    * ``e3 = e1 x e2``
    * ``R = [e1, e2, e3]``

    Under any rigid motion ``x -> Q x + b`` with ``Q in SO(3)`` and ``b in R^3``, the frame
    transforms as ``R' = Q R`` and ``t' = Q t + b``, so local coordinates ``R^T (x - t)`` are
    strictly ``SE(3)``-invariant and world reconstructions ``R x_local + t`` are strictly
    ``SE(3)``-equivariant. Has strictly zero learned parameters.
    """

    def __init__(self, *, eps: float = 1e-12, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        self._eps = _check_finite_float(eps, "eps", min_value=0.0, strict_min=True)
        if not isinstance(dtype, torch.dtype) or dtype not in _FLOAT_DTYPES:
            raise SourceError(
                f"dtype must be torch.float32 or torch.float64, got {dtype!r}",
                code="src.invalid",
            )
        self._dtype = dtype

    @property
    def eps(self) -> float:
        return self._eps

    @property
    def frame_dtype(self) -> torch.dtype:
        return self._dtype

    def build_frame(
        self,
        p0: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Construct right-handed orthonormal frame ``(R, t)`` from 3 non-collinear 3D anchors."""
        a0 = _check_float_tensor(p0, "p0", min_ndim=1, last_dim=3)
        a1 = _check_float_tensor(p1, "p1", min_ndim=1, last_dim=3)
        a2 = _check_float_tensor(p2, "p2", min_ndim=1, last_dim=3)
        if a0.shape != a1.shape or a0.shape != a2.shape:
            raise SourceError(
                f"anchor shapes must match: got p0={tuple(a0.shape)}, "
                f"p1={tuple(a1.shape)}, p2={tuple(a2.shape)}",
                code="src.invalid",
            )
        out_dtype = a0.dtype
        work_dtype = torch.float64 if self._dtype == torch.float64 else out_dtype
        w0 = a0.to(work_dtype)
        w1 = a1.to(work_dtype)
        w2 = a2.to(work_dtype)

        v1 = w1 - w0
        v2 = w2 - w0
        if not bool(torch.isfinite(v1).all().item()) or not bool(torch.isfinite(v2).all().item()):
            raise SourceError(
                "anchor differences overflowed to non-finite values",
                code="src.nonfinite",
            )

        anchor_scale1 = torch.maximum(
            w0.abs().amax(dim=-1, keepdim=True),
            w1.abs().amax(dim=-1, keepdim=True),
        )
        scale1 = v1.abs().amax(dim=-1, keepdim=True)
        if bool(((scale1 <= 0.0) | (scale1 <= self._eps * anchor_scale1)).any().item()):
            raise SourceError(
                "degenerate 3D anchors: p0 and p1 are coincident (||p1 - p0|| <= eps * scale)",
                code="src.degenerate_frame",
                hint="provide three distinct, non-collinear 3D anchor points",
            )
        v1_scaled = v1 / scale1
        n1_scaled = torch.linalg.vector_norm(v1_scaled, ord=2, dim=-1, keepdim=True)
        e1 = v1_scaled / n1_scaled

        anchor_scale2 = torch.maximum(
            w0.abs().amax(dim=-1, keepdim=True),
            w2.abs().amax(dim=-1, keepdim=True),
        )
        scale2 = v2.abs().amax(dim=-1, keepdim=True)
        if bool(((scale2 <= 0.0) | (scale2 <= self._eps * anchor_scale2)).any().item()):
            raise SourceError(
                "degenerate 3D anchors: p0 and p2 are coincident (||p2 - p0|| <= eps * scale)",
                code="src.degenerate_frame",
                hint="provide three distinct, non-collinear 3D anchor points",
            )
        v2_scaled = v2 / scale2
        n2_scaled = torch.linalg.vector_norm(v2_scaled, ord=2, dim=-1, keepdim=True)
        v2_unit = v2_scaled / n2_scaled

        proj = torch.sum(v2_unit * e1, dim=-1, keepdim=True)
        u2 = v2_unit - proj * e1
        u2_scale = u2.abs().amax(dim=-1, keepdim=True)
        if bool((u2_scale <= 0.0).any().item()):
            raise SourceError(
                "degenerate 3D anchors: p0, p1, p2 are collinear (|sin(theta)| <= eps)",
                code="src.degenerate_frame",
                hint="provide three non-collinear 3D anchor points spanning a 2D plane",
            )
        u2_scaled = u2 / u2_scale
        u2_norm_scaled = torch.linalg.vector_norm(u2_scaled, ord=2, dim=-1, keepdim=True)
        sin_theta = u2_scale * u2_norm_scaled
        if bool((sin_theta <= self._eps).any().item()):
            raise SourceError(
                "degenerate 3D anchors: p0, p1, p2 are collinear (|sin(theta)| <= eps)",
                code="src.degenerate_frame",
                hint="provide three non-collinear 3D anchor points spanning a 2D plane",
            )
        e2 = u2_scaled / u2_norm_scaled
        e3 = torch.linalg.cross(e1, e2, dim=-1)

        r_mat = torch.stack((e1, e2, e3), dim=-1)
        if not bool(torch.isfinite(r_mat).all().item()):
            raise SourceError(
                "SE(3) frame construction produced non-finite rotation matrix",
                code="src.nonfinite",
            )
        return r_mat.to(out_dtype), a0

    def _align_frame_for_points(
        self,
        points: torch.Tensor,
        r_mat: torch.Tensor,
        origin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Broadcast frame ``(..., 3, 3)`` and origin ``(..., 3)`` to points or point clouds."""
        if points.shape == origin.shape:
            return r_mat, origin, False
        if points.ndim == origin.ndim + 1 and points.shape[:-2] == origin.shape[:-1]:
            return r_mat, origin.unsqueeze(-2), True
        raise SourceError(
            f"points shape {tuple(points.shape)} is incompatible with anchor shape "
            f"{tuple(origin.shape)}",
            code="src.invalid",
        )

    def to_local(
        self,
        x_world: torch.Tensor,
        p0: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
    ) -> torch.Tensor:
        """Transform world 3D coordinates into the canonical ``SE(3)``-invariant local frame."""
        xw = _check_float_tensor(x_world, "x_world", min_ndim=1, last_dim=3)
        r_mat, origin = self.build_frame(p0, p1, p2)
        r_b, t_b, is_cloud = self._align_frame_for_points(xw, r_mat, origin)
        shifted = (xw - t_b).to(r_b.dtype)
        if is_cloud:
            out = torch.matmul(shifted, r_b)
        else:
            out = torch.matmul(shifted.unsqueeze(-2), r_b).squeeze(-2)
        out = out.to(xw.dtype)
        if not bool(torch.isfinite(out).all().item()):
            raise SourceError(
                "to_local produced non-finite coordinates (numerical overflow)",
                code="src.nonfinite",
            )
        return out

    def to_world(
        self,
        x_local: torch.Tensor,
        p0: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
    ) -> torch.Tensor:
        """Transform local 3D coordinates back to world coordinates (``SE(3)``-equivariant)."""
        xl = _check_float_tensor(x_local, "x_local", min_ndim=1, last_dim=3)
        r_mat, origin = self.build_frame(p0, p1, p2)
        r_b, t_b, is_cloud = self._align_frame_for_points(xl, r_mat, origin)
        xl_w = xl.to(r_b.dtype)
        rt = r_b.transpose(-1, -2)
        if is_cloud:
            out = torch.matmul(xl_w, rt) + t_b.to(r_b.dtype)
        else:
            out = torch.matmul(xl_w.unsqueeze(-2), rt).squeeze(-2) + t_b.to(r_b.dtype)
        out = out.to(xl.dtype)
        if not bool(torch.isfinite(out).all().item()):
            raise SourceError(
                "to_world produced non-finite coordinates (numerical overflow)",
                code="src.nonfinite",
            )
        return out

    def forward(
        self,
        x: torch.Tensor,
        anchors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | torch.Tensor | None = None,
        *,
        mode: Literal["round_trip", "to_local", "to_world"] = "round_trip",
        local_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply ``SE(3)`` frame transform to ``x``.

        When ``anchors is None``, uses ``x[..., 0, :]``, ``x[..., 1, :]``, ``x[..., 2, :]`` as the
        three frame anchors (requiring ``x.shape[-2] >= 3``).
        """
        if mode not in ("round_trip", "to_local", "to_world"):
            raise SourceError(
                f"mode must be 'round_trip', 'to_local', or 'to_world', got {mode!r}",
                code="src.invalid",
            )
        xt = _check_float_tensor(x, "x", min_ndim=1, last_dim=3)
        if anchors is None:
            if xt.ndim < 2 or xt.shape[-2] < 3:
                raise SourceError(
                    "anchors=None requires x with shape (..., N, 3) and N >= 3",
                    code="src.invalid",
                )
            p0, p1, p2 = xt[..., 0, :], xt[..., 1, :], xt[..., 2, :]
        elif isinstance(anchors, torch.Tensor):
            anc = _check_float_tensor(anchors, "anchors", min_ndim=2, last_dim=3)
            if anc.shape[-2] != 3:
                raise SourceError(
                    f"tensor anchors must have shape (..., 3, 3), got {tuple(anc.shape)}",
                    code="src.invalid",
                )
            p0, p1, p2 = anc[..., 0, :], anc[..., 1, :], anc[..., 2, :]
        elif isinstance(anchors, tuple) and len(anchors) == 3:
            p0, p1, p2 = anchors
        else:
            raise SourceError(
                "anchors must be a 3-tuple of tensors, a (..., 3, 3) tensor, or None",
                code="src.invalid",
            )

        if mode == "to_local":
            return self.to_local(xt, p0, p1, p2)
        if mode == "to_world":
            return self.to_world(xt, p0, p1, p2)

        local = self.to_local(xt, p0, p1, p2)
        if local_offset is not None:
            off = _check_float_tensor(local_offset, "local_offset", min_ndim=1, last_dim=3)
            try:
                local = local + off.to(dtype=local.dtype, device=local.device)
            except RuntimeError as exc:
                raise SourceError(
                    f"local_offset shape {tuple(off.shape)} cannot broadcast to "
                    f"{tuple(local.shape)}",
                    code="src.invalid",
                ) from exc
        return self.to_world(local, p0, p1, p2)


@dataclass(frozen=True)
class SE3EquivarianceReport:
    """Verification report from :func:`verify_se3_equivariance`."""

    passed: bool
    max_abs_err: float
    max_orthogonality_err: float
    max_det_err: float
    n_probes: int
    n_transforms: int
    verdict: ContractVerdict

    def to_json(self) -> dict[str, Any]:
        return {
            "max_abs_err": self.max_abs_err,
            "max_det_err": self.max_det_err,
            "max_orthogonality_err": self.max_orthogonality_err,
            "n_probes": self.n_probes,
            "n_transforms": self.n_transforms,
            "passed": self.passed,
            "verdict": self.verdict.to_json(),
        }


def _random_so3_and_translation(
    gen: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    mat = torch.randn((3, 3), generator=gen, dtype=torch.float64)
    q_mat, r_mat = torch.linalg.qr(mat)
    diag_sign = torch.sign(torch.diagonal(r_mat))
    diag_sign = torch.where(diag_sign == 0.0, torch.ones_like(diag_sign), diag_sign)
    q_mat = q_mat * diag_sign.unsqueeze(0)
    if float(torch.linalg.det(q_mat).item()) < 0.0:
        q_mat[:, 2] = -q_mat[:, 2]
    b_vec = torch.randn((3,), generator=gen, dtype=torch.float64) * 3.0
    return q_mat.to(dtype=dtype, device=device), b_vec.to(dtype=dtype, device=device)


def verify_se3_equivariance(
    circuit: Callable[[torch.Tensor], torch.Tensor],
    probes: Sequence[torch.Tensor],
    *,
    seed: int = 0,
    n_transforms: int = 4,
    atol: float | None = None,
    rtol: float | None = None,
) -> SE3EquivarianceReport:
    """Verify exact ``SE(3)`` equivariance ``f(Q x + b) = Q f(x) + b`` over random ``SO(3) x R^3``.

    Reuses :class:`~arah.eval.contracts.EquivarianceContract` and
    :func:`~arah.eval.contracts.check_contract` directly.
    """
    if not callable(circuit):
        raise SourceError(
            f"circuit must be callable, got {type(circuit).__name__}",
            code="src.invalid",
        )
    if isinstance(probes, str | bytes | torch.Tensor) or not isinstance(probes, Sequence):
        raise SourceError(
            "probes must be a non-empty sequence of 3D coordinate tensors",
            code="src.invalid",
        )
    probe_list = [
        _check_float_tensor(p, f"probes[{i}]", min_ndim=2, last_dim=3) for i, p in enumerate(probes)
    ]
    if not probe_list:
        raise SourceError("probes must be non-empty", code="src.invalid")
    seed_i = _check_int(seed, "seed")
    n_t = _check_int(n_transforms, "n_transforms", min_value=1)
    atol_f = None if atol is None else _check_finite_float(atol, "atol", min_value=0.0)
    rtol_f = None if rtol is None else _check_finite_float(rtol, "rtol", min_value=0.0)

    gen = torch.Generator(device="cpu").manual_seed(seed_i & ((1 << 63) - 1))
    max_ortho_err = 0.0
    max_det_err = 0.0

    with torch.no_grad():
        if isinstance(circuit, SE3FrameCircuit):
            eye3 = torch.eye(3, dtype=torch.float64)
            for p in probe_list:
                if p.shape[-2] >= 3:
                    r_mat, _ = circuit.build_frame(p[..., 0, :], p[..., 1, :], p[..., 2, :])
                    r64 = r_mat.to(torch.float64).cpu()
                    rtr = torch.matmul(r64.transpose(-1, -2), r64)
                    ortho = float((rtr - eye3).abs().max().item())
                    det_err = float((torch.linalg.det(r64) - 1.0).abs().max().item())
                    max_ortho_err = max(max_ortho_err, ortho)
                    max_det_err = max(max_det_err, det_err)

    worst_verdict: ContractVerdict | None = None
    overall_passed = True
    max_abs = 0.0

    for t_idx in range(n_t):
        ref_t = probe_list[0]
        q_mat, b_vec = _random_so3_and_translation(gen, ref_t.dtype, ref_t.device)

        def _rigid_transform(
            x: torch.Tensor,
            q: torch.Tensor = q_mat,
            b: torch.Tensor = b_vec,
        ) -> torch.Tensor:
            q_x = q.to(dtype=x.dtype, device=x.device)
            b_x = b.to(dtype=x.dtype, device=x.device)
            return torch.matmul(x, q_x.transpose(-1, -2)) + b_x

        contract = EquivarianceContract(
            name=f"se3_equivariance_{t_idx}",
            input_transform=_rigid_transform,
            output_transform=_rigid_transform,
            atol=atol_f,
            rtol=rtol_f,
            cond=64.0,
        )
        verdict = check_contract(circuit, contract, probe_list)
        if not verdict.passed:
            overall_passed = False
            if worst_verdict is None or worst_verdict.passed:
                worst_verdict = verdict
        elif worst_verdict is None or (
            worst_verdict.passed and verdict.max_abs_err > worst_verdict.max_abs_err
        ):
            worst_verdict = verdict
        if math.isfinite(verdict.max_abs_err):
            max_abs = max(max_abs, verdict.max_abs_err)
        else:
            max_abs = verdict.max_abs_err

    assert worst_verdict is not None
    return SE3EquivarianceReport(
        passed=overall_passed,
        max_abs_err=max_abs,
        max_orthogonality_err=_canon_zero(max_ortho_err),
        max_det_err=_canon_zero(max_det_err),
        n_probes=len(probe_list),
        n_transforms=n_t,
        verdict=worst_verdict,
    )


# ------------------------------------------------------------------ 2. POCS Projection Layer


class POCSProjectionLayer(nn.Module):
    """Zero-parameter alternating-projection (POCS / Shake-Rattle) geometric constraint solver.

    Alternates two strictly ``SE(3)``-equivariant sub-steps for ``n_iters`` outer iterations:

    1. **Sub-step A (soft clearance repulsion):** pushes any clearance-checked pair with pairwise
       distance ``d < min_clearance`` apart along the unit displacement vector, applying a
       per-point Euclidean step norm cap ``max_clearance_step`` (preserving exact ``SO(3)``
       equivariance).
    2. **Sub-step B (inner exact rigid-distance projections):** runs ``inner_rigid_iters``
       Shake/Rattle passes projecting every constrained pair ``(i, j, target_dist)`` onto exact
       distance ``target_dist``.

    Because Sub-step B runs last on every iteration, soft clearance pushes never corrupt exact
    rigid link lengths on the final output. Has strictly zero learned parameters.
    """

    def __init__(
        self,
        distance_constraints: Sequence[tuple[int, int, float]] = (),
        *,
        min_clearance: float | None = None,
        n_iters: int = 10,
        inner_rigid_iters: int = 5,
        max_clearance_step: float = 0.25,
        clearance_pairs: Sequence[tuple[int, int]] | None = None,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        if isinstance(distance_constraints, str | bytes) or not isinstance(
            distance_constraints, Sequence
        ):
            raise SourceError(
                "distance_constraints must be a sequence of (i, j, target_dist) triples",
                code="src.invalid",
            )
        parsed_constraints: list[tuple[int, int, float]] = []
        seen_pairs: dict[tuple[int, int], float] = {}
        for idx, item in enumerate(distance_constraints):
            if not isinstance(item, tuple | list) or len(item) != 3:
                raise SourceError(
                    f"distance_constraints[{idx}] must be a 3-tuple (i, j, target_dist)",
                    code="src.invalid",
                )
            i = _check_int(item[0], f"distance_constraints[{idx}][0]", min_value=0)
            j = _check_int(item[1], f"distance_constraints[{idx}][1]", min_value=0)
            if i == j:
                raise SourceError(
                    f"distance_constraints[{idx}] cannot constrain point {i} to itself",
                    code="src.invalid",
                )
            target = _check_finite_float(
                item[2],
                f"distance_constraints[{idx}][2]",
                min_value=0.0,
                strict_min=True,
            )
            key = (min(i, j), max(i, j))
            if key in seen_pairs and abs(seen_pairs[key] - target) > 0.0:
                raise SourceError(
                    f"conflicting distance constraints for pair {key}: "
                    f"{seen_pairs[key]} vs {target}",
                    code="src.invalid",
                )
            seen_pairs[key] = target
            parsed_constraints.append((i, j, target))

        min_clr = (
            None
            if min_clearance is None
            else _check_finite_float(min_clearance, "min_clearance", min_value=0.0, strict_min=True)
        )
        if not parsed_constraints and min_clr is None:
            raise SourceError(
                "POCSProjectionLayer requires at least one distance constraint or min_clearance",
                code="src.invalid",
            )

        parsed_clr_pairs: tuple[tuple[int, int], ...] | None = None
        if clearance_pairs is not None:
            if isinstance(clearance_pairs, str | bytes) or not isinstance(
                clearance_pairs, Sequence
            ):
                raise SourceError(
                    "clearance_pairs must be a sequence of (i, j) pairs or None",
                    code="src.invalid",
                )
            clr_list: list[tuple[int, int]] = []
            for idx, pair in enumerate(clearance_pairs):
                if not isinstance(pair, tuple | list) or len(pair) != 2:
                    raise SourceError(
                        f"clearance_pairs[{idx}] must be a 2-tuple (i, j)",
                        code="src.invalid",
                    )
                ci = _check_int(pair[0], f"clearance_pairs[{idx}][0]", min_value=0)
                cj = _check_int(pair[1], f"clearance_pairs[{idx}][1]", min_value=0)
                if ci == cj:
                    raise SourceError(
                        f"clearance_pairs[{idx}] cannot pair point {ci} with itself",
                        code="src.invalid",
                    )
                clr_list.append((ci, cj))
            parsed_clr_pairs = tuple(clr_list)

        self._distance_constraints: tuple[tuple[int, int, float], ...] = tuple(parsed_constraints)
        self._constrained_pair_set: frozenset[tuple[int, int]] = frozenset(seen_pairs)
        self._min_clearance = min_clr
        self._n_iters = _check_int(n_iters, "n_iters", min_value=1)
        self._inner_rigid_iters = _check_int(inner_rigid_iters, "inner_rigid_iters", min_value=1)
        self._max_clearance_step = _check_finite_float(
            max_clearance_step, "max_clearance_step", min_value=0.0, strict_min=True
        )
        self._clearance_pairs = parsed_clr_pairs
        self._eps = _check_finite_float(eps, "eps", min_value=0.0, strict_min=True)

    @property
    def distance_constraints(self) -> tuple[tuple[int, int, float], ...]:
        return self._distance_constraints

    @property
    def min_clearance(self) -> float | None:
        return self._min_clearance

    @property
    def n_iters(self) -> int:
        return self._n_iters

    @property
    def inner_rigid_iters(self) -> int:
        return self._inner_rigid_iters

    def _active_clearance_pairs(self, n_points: int) -> tuple[tuple[int, int], ...]:
        if self._clearance_pairs is not None:
            for ci, cj in self._clearance_pairs:
                if ci >= n_points or cj >= n_points:
                    raise SourceError(
                        f"clearance pair ({ci}, {cj}) out of range for n_points={n_points}",
                        code="src.invalid",
                    )
            return self._clearance_pairs
        pairs: list[tuple[int, int]] = []
        for i in range(n_points):
            for j in range(i + 1, n_points):
                if (i, j) not in self._constrained_pair_set:
                    pairs.append((i, j))
        return tuple(pairs)

    def _validate_coords(self, coords: torch.Tensor) -> torch.Tensor:
        xt = _check_float_tensor(coords, "coords", min_ndim=2)
        if xt.shape[-1] < 2:
            raise SourceError(
                f"coords spatial dimension must be >= 2, got shape {tuple(xt.shape)}",
                code="src.invalid",
            )
        n_points = int(xt.shape[-2])
        for i, j, _ in self._distance_constraints:
            if i >= n_points or j >= n_points:
                raise SourceError(
                    f"distance constraint ({i}, {j}) out of range for n_points={n_points}",
                    code="src.invalid",
                )
        return xt

    @staticmethod
    def _safe_diff_dist_unit(
        diff: torch.Tensor,
        eps: float,
        degenerate_msg: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not bool(torch.isfinite(diff).all().item()):
            raise SourceError(
                "pairwise coordinate difference overflowed to non-finite values",
                code="src.nonfinite",
            )
        scale = diff.abs().amax(dim=-1, keepdim=True)
        if bool((scale <= 0.0).any().item()):
            raise SourceError(degenerate_msg, code="src.degenerate_coords")
        diff_scaled = diff / scale
        norm_scaled = torch.linalg.vector_norm(diff_scaled, ord=2, dim=-1, keepdim=True)
        unit = diff_scaled / norm_scaled
        dist = scale * norm_scaled
        if not bool(torch.isfinite(dist).all().item()) or not bool(
            torch.isfinite(unit).all().item()
        ):
            raise SourceError(
                "pairwise distance computation overflowed to non-finite values",
                code="src.nonfinite",
            )
        if bool((dist <= eps).any().item()):
            raise SourceError(degenerate_msg, code="src.degenerate_coords")
        return dist, unit

    def _run_iterations(
        self,
        coords: torch.Tensor,
        *,
        collect_trajectory: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        xt = self._validate_coords(coords)
        n_points = int(xt.shape[-2])
        clr_pairs = (
            self._active_clearance_pairs(n_points) if self._min_clearance is not None else ()
        )

        x = xt.to(torch.float64).clone()
        traj: list[torch.Tensor] = [xt.detach().clone()] if collect_trajectory else []
        for _ in range(self._n_iters):
            # Sub-step A: SO(3)-equivariant soft clearance repulsion with norm cap
            if self._min_clearance is not None and clr_pairs:
                disp = torch.zeros_like(x)
                for i, j in clr_pairs:
                    diff = x[..., j, :] - x[..., i, :]
                    dist, unit = self._safe_diff_dist_unit(
                        diff,
                        self._eps,
                        f"coincident points at clearance pair ({i}, {j}) (dist <= eps)",
                    )
                    deficit = torch.clamp(self._min_clearance - dist, min=0.0)
                    push = 0.5 * deficit * unit
                    disp[..., i, :] = disp[..., i, :] - push
                    disp[..., j, :] = disp[..., j, :] + push
                if not bool(torch.isfinite(disp).all().item()):
                    raise SourceError(
                        "clearance displacement overflowed to non-finite values",
                        code="src.nonfinite",
                    )
                disp_scale = disp.abs().amax(dim=-1, keepdim=True)
                disp_safe = torch.where(disp_scale > 0.0, disp_scale, torch.ones_like(disp_scale))
                disp_norm = disp_scale * torch.linalg.vector_norm(
                    disp / disp_safe, ord=2, dim=-1, keepdim=True
                )
                if not bool(torch.isfinite(disp_norm).all().item()):
                    raise SourceError(
                        "clearance displacement norm overflowed to non-finite values",
                        code="src.nonfinite",
                    )
                scale = torch.where(
                    disp_norm > self._max_clearance_step,
                    self._max_clearance_step / torch.clamp(disp_norm, min=self._eps),
                    torch.ones_like(disp_norm),
                )
                x = x + disp * scale
                if not bool(torch.isfinite(x).all().item()):
                    raise SourceError(
                        "POCS clearance step produced non-finite coordinates",
                        code="src.nonfinite",
                    )

            # Sub-step B: inner exact rigid pairwise-distance projections (runs last!)
            if self._distance_constraints:
                for _inner in range(self._inner_rigid_iters):
                    for i, j, target_dist in self._distance_constraints:
                        diff = x[..., j, :] - x[..., i, :]
                        dist, unit = self._safe_diff_dist_unit(
                            diff,
                            self._eps,
                            f"coincident points at distance constraint ({i}, {j}) (dist <= eps)",
                        )
                        corr = 0.5 * (dist - target_dist) * unit
                        x[..., i, :] = x[..., i, :] + corr
                        x[..., j, :] = x[..., j, :] - corr
                        if not bool(torch.isfinite(x).all().item()):
                            raise SourceError(
                                "POCS rigid-distance step produced non-finite coordinates",
                                code="src.nonfinite",
                            )

            if collect_trajectory:
                step_out = x.detach().to(xt.dtype).clone()
                if not bool(torch.isfinite(step_out).all().item()):
                    raise SourceError(
                        "POCS projection overflowed output dtype to non-finite values",
                        code="src.nonfinite",
                    )
                traj.append(step_out)

        out = x.to(xt.dtype)
        if not bool(torch.isfinite(out.detach()).all().item()):
            raise SourceError(
                "POCS projection overflowed output dtype to non-finite values",
                code="src.nonfinite",
            )
        return out, tuple(traj)

    def forward_with_trajectory(
        self,
        coords: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Project ``coords`` and return ``(projected_coords, (x_0, x_1, ..., x_K))``."""
        return self._run_iterations(coords, collect_trajectory=True)

    @overload
    def forward(
        self,
        coords: torch.Tensor,
        *,
        return_trajectory: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        coords: torch.Tensor,
        *,
        return_trajectory: Literal[True],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]: ...

    def forward(
        self,
        coords: torch.Tensor,
        *,
        return_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Project ``coords`` of shape ``(..., N, D)`` onto clearance and rigid-distance sets."""
        if type(return_trajectory) is not bool:
            raise SourceError(
                f"return_trajectory must be a bool, got {type(return_trajectory).__name__}",
                code="src.invalid",
            )
        if return_trajectory:
            return self.forward_with_trajectory(coords)
        out, _ = self._run_iterations(coords, collect_trajectory=False)
        return out

    def constraint_violations(self, coords: torch.Tensor) -> dict[str, float]:
        """Measure maximum rigid-distance error and clearance violation on ``coords``."""
        xt = self._validate_coords(coords).detach().to(torch.float64)

        def _safe_dist(diff: torch.Tensor) -> torch.Tensor:
            if not bool(torch.isfinite(diff).all().item()):
                raise SourceError(
                    "pairwise coordinate difference overflowed to non-finite values",
                    code="src.nonfinite",
                )
            sc = diff.abs().amax(dim=-1, keepdim=True)
            sc_safe = torch.where(sc > 0.0, sc, torch.ones_like(sc))
            norm_s: torch.Tensor = torch.linalg.vector_norm(
                diff / sc_safe, ord=2, dim=-1, keepdim=True
            )
            d: torch.Tensor = (sc * norm_s).squeeze(-1)
            if not bool(torch.isfinite(d).all().item()):
                raise SourceError(
                    "pairwise distance overflowed to non-finite values",
                    code="src.nonfinite",
                )
            return d

        max_dist_err = 0.0
        for i, j, target in self._distance_constraints:
            d = _safe_dist(xt[..., j, :] - xt[..., i, :])
            err = float((d - target).abs().max().item())
            max_dist_err = max(max_dist_err, err)
        max_clr_viol = 0.0
        if self._min_clearance is not None:
            for i, j in self._active_clearance_pairs(int(xt.shape[-2])):
                d = _safe_dist(xt[..., j, :] - xt[..., i, :])
                viol = float(torch.clamp(self._min_clearance - d, min=0.0).max().item())
                max_clr_viol = max(max_clr_viol, viol)
        return {
            "max_clearance_violation": _canon_zero(max_clr_viol),
            "max_distance_err": _canon_zero(max_dist_err),
        }


@dataclass(frozen=True)
class POCSConvergenceReport:
    """Alternating-projection (POCS) convergence, Fejér, Friedrichs, and relaxation certificate."""

    n_steps: int
    step_norms: tuple[float, ...]
    initial_step_norm: float
    final_step_norm: float
    min_step_norm: float
    distances_to_reference: tuple[float, ...] | None
    fejer_monotone: bool | None
    variational_contraction_holds: bool | None
    step_contraction_surplus: tuple[float, ...] | None
    min_contraction_surplus: float | None
    friedrichs_cosine: float | None
    friedrichs_rate_bound: float | None
    friedrichs_error_bounds: tuple[float, ...] | None
    friedrichs_bound_holds: bool | None
    infeasible_gap: float | None
    infeasible_gap_consistent: bool | None
    empirical_lipschitz: float | None
    non_expansive: bool | None
    relaxation_omega: float
    relaxation_descent_factor: float
    relaxation_identity_residual: float

    def steps_to_eps(
        self,
        eps: float,
        *,
        initial_error: float | None = None,
    ) -> int:
        """Exact iteration ceiling ``K`` certifying ``c^(2K) * e_0 <= eps``."""
        eps_f = _check_finite_float(eps, "eps", min_value=0.0, strict_min=True)
        if self.friedrichs_cosine is None:
            raise SourceError(
                "steps_to_eps requires friedrichs_cosine to be set on POCSConvergenceReport",
                code="src.invalid",
            )
        c = self.friedrichs_cosine
        if initial_error is not None:
            e0 = _check_finite_float(initial_error, "initial_error", min_value=0.0)
        elif self.distances_to_reference is not None:
            e0 = self.distances_to_reference[0]
        else:
            e0 = 1.0

        if e0 <= eps_f:
            return 0
        if c == 0.0:
            return 1
        neg_log_c = -math.log1p(c - 1.0) if c > 0.5 else -math.log(c)
        rhs = math.log(e0) - math.log(eps_f)
        k = max(1, math.ceil(rhs / (2.0 * neg_log_c)))
        if 2.0 * k * neg_log_c < rhs:
            k += 1
        return k

    def to_json(self) -> dict[str, Any]:
        return {
            "n_steps": self.n_steps,
            "step_norms": list(self.step_norms),
            "initial_step_norm": self.initial_step_norm,
            "final_step_norm": self.final_step_norm,
            "min_step_norm": self.min_step_norm,
            "distances_to_reference": (
                None if self.distances_to_reference is None else list(self.distances_to_reference)
            ),
            "fejer_monotone": self.fejer_monotone,
            "variational_contraction_holds": self.variational_contraction_holds,
            "step_contraction_surplus": (
                None
                if self.step_contraction_surplus is None
                else list(self.step_contraction_surplus)
            ),
            "min_contraction_surplus": self.min_contraction_surplus,
            "friedrichs_cosine": self.friedrichs_cosine,
            "friedrichs_rate_bound": self.friedrichs_rate_bound,
            "friedrichs_error_bounds": (
                None if self.friedrichs_error_bounds is None else list(self.friedrichs_error_bounds)
            ),
            "friedrichs_bound_holds": self.friedrichs_bound_holds,
            "infeasible_gap": self.infeasible_gap,
            "infeasible_gap_consistent": self.infeasible_gap_consistent,
            "empirical_lipschitz": self.empirical_lipschitz,
            "non_expansive": self.non_expansive,
            "relaxation_omega": self.relaxation_omega,
            "relaxation_descent_factor": self.relaxation_descent_factor,
            "relaxation_identity_residual": self.relaxation_identity_residual,
        }


def _pocs_to_f64_state(value: object, name: str) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Validate and convert a trajectory state (tensor, ndarray, or sequence) to finite float64."""
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_complex():
            raise SourceError(
                f"{name} must be real numeric (not bool/complex), got dtype={value.dtype}",
                code="src.invalid",
            )
        if value.numel() == 0:
            raise SourceError(f"{name} must not be empty", code="src.invalid")
        arr = value.detach().cpu().to(torch.float64).numpy()
        if not bool(np.isfinite(arr).all()):
            raise SourceError(f"{name} contains non-finite values", code="src.nonfinite")
        return np.asarray(arr, dtype=np.float64)

    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or np.iscomplexobj(value) or value.dtype.kind not in "iuf":
            raise SourceError(
                f"{name} must be real numeric (not bool/complex), got dtype={value.dtype}",
                code="src.invalid",
            )
        if value.size == 0:
            raise SourceError(f"{name} must not be empty", code="src.invalid")
        try:
            arr = np.asarray(value, dtype=np.float64)
        except (OverflowError, ValueError, TypeError) as exc:
            raise SourceError(
                f"{name} cannot be converted to float64: {exc}",
                code="src.invalid",
            ) from exc
        if not bool(np.isfinite(arr).all()):
            raise SourceError(f"{name} contains non-finite values", code="src.nonfinite")
        return arr

    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise SourceError(
            f"{name} must be a tensor, ndarray, or numeric sequence, got {type(value).__name__}",
            code="src.invalid",
        )
    if len(value) == 0:
        raise SourceError(f"{name} must not be empty", code="src.invalid")

    def _parse(seq: Sequence[Any]) -> tuple[Any, tuple[int, ...]]:
        if len(seq) == 0:
            raise SourceError(f"{name} must not contain empty dimensions", code="src.invalid")
        first = seq[0]
        is_nested = (
            isinstance(first, Sequence) and not isinstance(first, str | bytes)
        ) or isinstance(first, np.ndarray | torch.Tensor)
        if is_nested:
            rows: list[Any] = []
            sub_shape: tuple[int, ...] | None = None
            for idx, item in enumerate(seq):
                if isinstance(item, np.ndarray | torch.Tensor):
                    sub_arr = _pocs_to_f64_state(item, f"{name}[{idx}]")
                    cur_shape = tuple(sub_arr.shape)
                    cur_val: Any = sub_arr.tolist()
                elif isinstance(item, Sequence) and not isinstance(item, str | bytes):
                    cur_val, cur_shape = _parse(item)
                else:
                    raise SourceError(
                        f"{name} has ragged/mixed element at index {idx}",
                        code="src.invalid",
                    )
                if sub_shape is None:
                    sub_shape = cur_shape
                elif cur_shape != sub_shape:
                    raise SourceError(
                        f"{name} is ragged: expected subshape {sub_shape}, got {cur_shape}",
                        code="src.invalid",
                    )
                rows.append(cur_val)
            assert sub_shape is not None
            return rows, (len(seq), *sub_shape)
        vals = [_check_finite_float(item, f"{name}[{i}]") for i, item in enumerate(seq)]
        return vals, (len(vals),)

    parsed, _ = _parse(value)
    arr = np.asarray(parsed, dtype=np.float64)
    if not bool(np.isfinite(arr).all()):
        raise SourceError(f"{name} contains non-finite values", code="src.nonfinite")
    return arr


def _pocs_parse_trajectory(
    trajectory: Any,
    name: str,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], ...]:
    """Parse a POCS trajectory into a tuple of >= 2 equal-shape flat float64 vectors."""
    if isinstance(trajectory, torch.Tensor | np.ndarray):
        full = _pocs_to_f64_state(trajectory, name)
        if full.ndim < 2 or int(full.shape[0]) < 2:
            raise SourceError(
                f"{name} array must have ndim >= 2 and at least 2 steps along axis 0, "
                f"got shape {tuple(full.shape)}",
                code="src.invalid",
            )
        return tuple(full[k].reshape(-1) for k in range(int(full.shape[0])))

    if isinstance(trajectory, str | bytes) or not isinstance(trajectory, Sequence):
        raise SourceError(
            f"{name} must be a sequence of at least 2 states or a 2D+ array/tensor",
            code="src.invalid",
        )
    if len(trajectory) < 2:
        raise SourceError(
            f"{name} requires at least 2 states [x_0, x_1, ...], got {len(trajectory)}",
            code="src.invalid",
        )
    states: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    expected_shape: tuple[int, ...] | None = None
    for idx, item in enumerate(trajectory):
        arr = _pocs_to_f64_state(item, f"{name}[{idx}]")
        cur_shape = tuple(arr.shape)
        if expected_shape is None:
            expected_shape = cur_shape
        elif cur_shape != expected_shape:
            raise SourceError(
                f"{name}[{idx}] shape {cur_shape} does not match {name}[0] shape {expected_shape}",
                code="src.invalid",
            )
        states.append(arr.reshape(-1))
    return tuple(states)


def _pocs_safe_pair_dist(
    a: np.ndarray[Any, np.dtype[np.float64]],
    b: np.ndarray[Any, np.dtype[np.float64]],
    label: str,
) -> float:
    """Overflow- and underflow-safe Euclidean distance ``||a - b||_2`` via 2-stage pow2 scaling."""
    max_abs = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    if max_abs == 0.0:
        return 0.0
    if max_abs > 1e307:
        scale = 4.0
        exp_scale = 2
        diff_s = (a / scale) - (b / scale)
    else:
        exp_scale = 0
        diff_s = a - b
    d_max = float(np.max(np.abs(diff_s)))
    if d_max == 0.0:
        return 0.0
    d_scale = _pow2_scale(d_max)
    _, raw_dexp = math.frexp(d_scale)
    exp_dscale = raw_dexp - 1
    diff_ss = diff_s / d_scale
    sum_sq = math.fsum(float(v * v) for v in diff_ss.tolist())
    try:
        dist = math.ldexp(math.sqrt(sum_sq), exp_scale + exp_dscale)
    except OverflowError as exc:
        raise SourceError(f"{label} overflowed float64", code="src.overflow") from exc
    if not math.isfinite(dist):
        raise SourceError(f"{label} overflowed float64", code="src.overflow")
    return _canon_zero(dist)


def pocs_convergence_certificate(
    trajectory: Any,
    *,
    reference_point: Any = None,
    friedrichs_cosine: float | None = None,
    infeasible_gap: float | None = None,
    relaxation_omega: float = 1.0,
    second_trajectory: Any = None,
) -> POCSConvergenceReport:
    """Certify alternating-projection (POCS) convergence theorems on a state trajectory.

    Verifies:

    1. **Fejér monotonicity & exact variational contraction**:
       ``||x_{k+1} - y||^2 + ||x_{k+1} - x_k||^2 <= ||x_k - y||^2`` against feasible ``y``;
    2. **Friedrichs geometric convergence rate**: ``e_k <= c^(2k) * e_0`` for ``c in [0, 1)``,
       providing ``friedrichs_rate_bound = c^2`` and :meth:`POCSConvergenceReport.steps_to_eps`;
    3. **Infeasible gap floor**: ``||x_{k+1} - x_k|| >= delta`` for disjoint sets (gap ``delta``);
    4. **Firm non-expansiveness / 1-Lipschitz check** across paired trajectories or consecutive
       steps (``empirical_lipschitz <= 1.0 + 1e-9``);
    5. **Optimal relaxed POCS rate**: ``omega * (2 - omega) = 1 - (omega - 1)^2 <= 1`` for
       ``0 < omega < 2``.
    """
    states = _pocs_parse_trajectory(trajectory, "trajectory")
    n_states = len(states)
    n_steps = n_states - 1
    state_size = int(states[0].size)

    ref_vec: np.ndarray[Any, np.dtype[np.float64]] | None = None
    if reference_point is not None:
        ref_arr = _pocs_to_f64_state(reference_point, "reference_point").reshape(-1)
        if int(ref_arr.size) != state_size:
            raise SourceError(
                f"reference_point element count {int(ref_arr.size)} != trajectory state size "
                f"{state_size}",
                code="src.invalid",
            )
        ref_vec = ref_arr

    c_val: float | None = None
    if friedrichs_cosine is not None:
        c_val = _check_finite_float(friedrichs_cosine, "friedrichs_cosine", min_value=0.0)
        if c_val >= 1.0:
            raise SourceError(
                f"friedrichs_cosine must lie in [0, 1), got {c_val!r}",
                code="src.invalid",
            )

    gap_val: float | None = None
    if infeasible_gap is not None:
        gap_val = _check_finite_float(infeasible_gap, "infeasible_gap", min_value=0.0)

    omega = _check_finite_float(
        relaxation_omega,
        "relaxation_omega",
        min_value=0.0,
        strict_min=True,
    )
    if omega >= 2.0:
        raise SourceError(
            f"relaxation_omega must lie strictly in (0, 2), got {omega!r}",
            code="src.invalid",
        )

    other_states: tuple[np.ndarray[Any, np.dtype[np.float64]], ...] | None = None
    if second_trajectory is not None:
        other_states = _pocs_parse_trajectory(second_trajectory, "second_trajectory")
        if len(other_states) != n_states or int(other_states[0].size) != state_size:
            raise SourceError(
                f"second_trajectory length/size ({len(other_states)}, {int(other_states[0].size)}) "
                f"must match trajectory ({n_states}, {state_size})",
                code="src.invalid",
            )

    # Step norms ||x_{k+1} - x_k||_2
    step_norms = tuple(
        _pocs_safe_pair_dist(states[k + 1], states[k], f"step_norm[{k}]") for k in range(n_steps)
    )
    min_step = min(step_norms)

    # 1. Fejér monotonicity & exact variational contraction (scale-invariant)
    dists_ref: tuple[float, ...] | None = None
    fejer_ok: bool | None = None
    var_ok: bool | None = None
    surpluses: tuple[float, ...] | None = None
    min_surplus: float | None = None

    if ref_vec is not None:
        dists_ref = tuple(
            _pocs_safe_pair_dist(states[k], ref_vec, f"distance_to_reference[{k}]")
            for k in range(n_states)
        )
        fejer_all = True
        var_all = True
        surplus_list: list[float] = []
        for k in range(n_steps):
            xk = states[k]
            pk = states[k + 1]
            max_xyz = max(
                float(np.max(np.abs(xk))),
                float(np.max(np.abs(pk))),
                float(np.max(np.abs(ref_vec))),
            )
            if max_xyz == 0.0:
                surplus_list.append(0.0)
                continue
            if max_xyz > 1e307:
                sc = 4.0
                xk_s = xk / sc
                pk_s = pk / sc
                y_s = ref_vec / sc
            else:
                xk_s = xk
                pk_s = pk
                y_s = ref_vec
            d_xy = xk_s - y_s
            d_py = pk_s - y_s
            d_xp = xk_s - pk_s
            d_max = max(
                float(np.max(np.abs(d_xy))),
                float(np.max(np.abs(d_py))),
                float(np.max(np.abs(d_xp))),
            )
            if d_max == 0.0:
                surplus_list.append(0.0)
                continue
            d_sc = _pow2_scale(d_max)
            d_xy_ss = d_xy / d_sc
            d_py_ss = d_py / d_sc
            d_xp_ss = d_xp / d_sc
            sq_xy = math.fsum(float(v * v) for v in d_xy_ss.tolist())
            sq_py = math.fsum(float(v * v) for v in d_py_ss.tolist())
            sq_xp = math.fsum(float(v * v) for v in d_xp_ss.tolist())
            ref_scale = max(sq_xy, sq_py, sq_xp)
            tol = 1e-11 * ref_scale
            if sq_py > sq_xy + tol:
                fejer_all = False
            if sq_py + sq_xp > sq_xy + tol:
                var_all = False
            if sq_xy == 0.0:
                rel_surp = 0.0 if (sq_py + sq_xp) == 0.0 else -1.0
            else:
                rel_surp = (sq_xy - (sq_py + sq_xp)) / sq_xy
                if not math.isfinite(rel_surp):
                    rel_surp = -1.0
            surplus_list.append(_canon_zero(rel_surp))

        fejer_ok = fejer_all
        var_ok = var_all
        surpluses = tuple(surplus_list)
        min_surplus = min(surpluses)

    # 2. Friedrichs alternating-projection geometric rate: e_k <= c^(2k) * e_0
    f_rate: float | None = None
    f_bounds: tuple[float, ...] | None = None
    f_holds: bool | None = None
    if c_val is not None:
        f_rate = _canon_zero(c_val * c_val)
        if dists_ref is not None:
            e0 = dists_ref[0]
            bounds_list: list[float] = []
            holds_all = True
            for k in range(n_states):
                if k == 0:
                    bk = e0
                elif c_val == 0.0 or e0 == 0.0:
                    bk = 0.0
                else:
                    log_bk = math.log(e0) + 2.0 * k * math.log(c_val)
                    bk = 0.0 if log_bk < -745.0 else math.exp(log_bk)
                bk = _canon_zero(bk)
                bounds_list.append(bk)
                tol_b = 1e-11 * bk + 1e-15 * e0 if e0 > 0.0 else 0.0
                if dists_ref[k] > bk + tol_b:
                    holds_all = False
            f_bounds = tuple(bounds_list)
            f_holds = holds_all
        else:
            # Normalized geometric factor sequence c^(2k) for k = 0..n_steps
            norm_bounds: list[float] = []
            for k in range(n_states):
                if k == 0:
                    bk = 1.0
                elif c_val == 0.0:
                    bk = 0.0
                else:
                    log_bk = 2.0 * k * math.log(c_val)
                    bk = 0.0 if log_bk < -745.0 else math.exp(log_bk)
                norm_bounds.append(_canon_zero(bk))
            f_bounds = tuple(norm_bounds)
            # Check step-norm geometric decay d_k <= c^(2k) * d_0 when no reference point supplied
            d0 = step_norms[0]
            holds_steps = True
            for k in range(n_steps):
                target_k = d0 * norm_bounds[k]
                tol_s = 1e-11 * target_k + 1e-15 * d0 if d0 > 0.0 else 0.0
                if step_norms[k] > target_k + tol_s:
                    holds_steps = False
                    break
            f_holds = holds_steps

    # 3. Infeasible gap floor: ||x_{k+1} - x_k|| >= delta
    gap_consistent: bool | None = None
    if gap_val is not None:
        gap_tol = 1e-11 * max(gap_val, min_step)
        gap_consistent = min_step >= gap_val - gap_tol

    # 4. Firm non-expansiveness / empirical Lipschitz check
    emp_lip: float | None
    non_exp: bool | None
    if other_states is not None:
        pair_dists = [
            _pocs_safe_pair_dist(states[k], other_states[k], f"pair_dist[{k}]")
            for k in range(n_states)
        ]
        max_ratio: float | None = 0.0
        for k in range(n_steps):
            dk = pair_dists[k]
            dk1 = pair_dists[k + 1]
            if dk == 0.0:
                if dk1 > 0.0:
                    max_ratio = None
                    break
            else:
                ratio = dk1 / dk
                if not math.isfinite(ratio):
                    max_ratio = None
                    break
                if max_ratio is not None and ratio > max_ratio:
                    max_ratio = ratio
        if max_ratio is None:
            emp_lip = None
            non_exp = False
        else:
            emp_lip = _canon_zero(max_ratio)
            non_exp = emp_lip <= 1.0 + 1e-9
    elif n_steps >= 2:
        max_ratio = 0.0
        for k in range(1, n_steps):
            d_prev = step_norms[k - 1]
            d_cur = step_norms[k]
            if d_prev == 0.0:
                if d_cur > 0.0:
                    max_ratio = None
                    break
            else:
                ratio = d_cur / d_prev
                if not math.isfinite(ratio):
                    max_ratio = None
                    break
                if max_ratio is not None and ratio > max_ratio:
                    max_ratio = ratio
        if max_ratio is None:
            emp_lip = None
            non_exp = False
        else:
            emp_lip = _canon_zero(max_ratio)
            non_exp = emp_lip <= 1.0 + 1e-9
    elif dists_ref is not None:
        d0_ref, d1_ref = dists_ref[0], dists_ref[1]
        if d0_ref == 0.0:
            emp_lip = 0.0 if d1_ref == 0.0 else None
            non_exp = d1_ref == 0.0
        else:
            ratio = d1_ref / d0_ref
            emp_lip = _canon_zero(ratio) if math.isfinite(ratio) else None
            non_exp = emp_lip is not None and emp_lip <= 1.0 + 1e-9
    else:
        # Single-step trajectory with neither reference_point nor second_trajectory cannot
        # empirically identify a Lipschitz constant or certify non-expansiveness.
        emp_lip = None
        non_exp = None

    # 5. Optimal relaxed POCS descent factor: omega * (2 - omega) = 1 - (omega - 1)^2 <= 1
    relax_factor = _canon_zero(omega * (2.0 - omega))
    relax_alt = 1.0 - (omega - 1.0) * (omega - 1.0)
    relax_resid = _canon_zero(abs(relax_factor - relax_alt))

    return POCSConvergenceReport(
        n_steps=n_steps,
        step_norms=step_norms,
        initial_step_norm=step_norms[0],
        final_step_norm=step_norms[-1],
        min_step_norm=min_step,
        distances_to_reference=dists_ref,
        fejer_monotone=fejer_ok,
        variational_contraction_holds=var_ok,
        step_contraction_surplus=surpluses,
        min_contraction_surplus=min_surplus,
        friedrichs_cosine=c_val,
        friedrichs_rate_bound=f_rate,
        friedrichs_error_bounds=f_bounds,
        friedrichs_bound_holds=f_holds,
        infeasible_gap=gap_val,
        infeasible_gap_consistent=gap_consistent,
        empirical_lipschitz=emp_lip,
        non_expansive=non_exp,
        relaxation_omega=omega,
        relaxation_descent_factor=relax_factor,
        relaxation_identity_residual=relax_resid,
    )


# --------------------------------------------------------------------------- 3. Fourier Mod-Add


def _build_cr_trig_tables(
    modulus_p: int,
    active_freqs: tuple[int, ...],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build machine-identical ``(p, |K|)`` cos/sin tables using ``arah.recipe._crtrig``."""
    pairs = [cr_cos_sin_turns(r, modulus_p) for r in range(modulus_p)]
    cos_rows: list[list[float]] = []
    sin_rows: list[list[float]] = []
    for x in range(modulus_p):
        c_row: list[float] = []
        s_row: list[float] = []
        for k in active_freqs:
            c_val, s_val = pairs[(k * x) % modulus_p]
            c_row.append(c_val)
            s_row.append(s_val)
        cos_rows.append(c_row)
        sin_rows.append(s_row)
    return (
        torch.tensor(cos_rows, dtype=dtype),
        torch.tensor(sin_rows, dtype=dtype),
    )


class FourierModAddCircuit(nn.Module):
    """Exact compiled DFT/Givens modular-addition circuit for ``(a + b) mod p``.

    Uses the exact angle-addition identities:

    * ``cos(w_k (a + b)) = cos(w_k a) cos(w_k b) - sin(w_k a) sin(w_k b)``
    * ``sin(w_k (a + b)) = sin(w_k a) cos(w_k b) + cos(w_k a) sin(w_k b)``
    * ``logit(c) = sum_{k in K} cos(w_k (a + b - c))``

    where ``w_k = 2 * pi * k / p``. All trigonometric weights are computed with pure-Python
    correctly rounded trig (:func:`arah.recipe._crtrig.cr_cos_sin_turns`) for bit-identical
    cross-machine evaluation.
    """

    def __init__(
        self,
        modulus_p: int,
        *,
        active_freqs: Sequence[int] | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        p = _check_int(modulus_p, "modulus_p", min_value=2)
        if not isinstance(dtype, torch.dtype) or dtype not in _FLOAT_DTYPES:
            raise SourceError(
                f"dtype must be torch.float32 or torch.float64, got {dtype!r}",
                code="src.invalid",
            )
        if active_freqs is None:
            freqs = tuple(range(1, p // 2 + 1))
        else:
            if isinstance(active_freqs, str | bytes) or not isinstance(active_freqs, Sequence):
                raise SourceError(
                    "active_freqs must be a non-empty sequence of ints in [1, p - 1]",
                    code="src.invalid",
                )
            parsed = [
                _check_int(k, f"active_freqs[{idx}]", min_value=1, max_value=p - 1)
                for idx, k in enumerate(active_freqs)
            ]
            if not parsed:
                raise SourceError("active_freqs must be non-empty", code="src.invalid")
            if len(set(parsed)) != len(parsed):
                raise SourceError("active_freqs must not contain duplicates", code="src.invalid")
            freqs = tuple(parsed)

        self._modulus_p = p
        self._active_freqs = freqs
        self._dtype = dtype

        cos_t, sin_t = _build_cr_trig_tables(p, freqs, dtype)
        self.cos_table = nn.Parameter(cos_t, requires_grad=False)
        self.sin_table = nn.Parameter(sin_t, requires_grad=False)

    @property
    def modulus_p(self) -> int:
        return self._modulus_p

    @property
    def active_freqs(self) -> tuple[int, ...]:
        return self._active_freqs

    def _unpack_ab(
        self,
        inputs: torch.Tensor,
        b: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(inputs, torch.Tensor):
            raise SourceError(
                f"inputs must be an integer torch.Tensor, got {type(inputs).__name__}",
                code="src.invalid",
            )
        if b is None:
            if inputs.dtype == torch.bool or inputs.is_floating_point() or inputs.is_complex():
                raise SourceError(
                    f"inputs must have integer dtype, got {inputs.dtype}",
                    code="src.invalid",
                )
            if inputs.ndim < 1 or inputs.shape[-1] != 2 or inputs.numel() == 0:
                raise SourceError(
                    f"single-arg inputs must have shape (..., 2), got {tuple(inputs.shape)}",
                    code="src.invalid",
                )
            a_t = inputs[..., 0].to(torch.int64)
            b_t = inputs[..., 1].to(torch.int64)
        else:
            if not isinstance(b, torch.Tensor):
                raise SourceError(
                    f"b must be an integer torch.Tensor, got {type(b).__name__}",
                    code="src.invalid",
                )
            for name, tens in (("a", inputs), ("b", b)):
                if tens.dtype == torch.bool or tens.is_floating_point() or tens.is_complex():
                    raise SourceError(
                        f"{name} must have integer dtype, got {tens.dtype}",
                        code="src.invalid",
                    )
            if inputs.shape != b.shape or inputs.numel() == 0:
                raise SourceError(
                    f"a and b must be non-empty tensors of equal shape, got "
                    f"{tuple(inputs.shape)} and {tuple(b.shape)}",
                    code="src.invalid",
                )
            a_t = inputs.to(torch.int64)
            b_t = b.to(torch.int64)

        p = self._modulus_p
        if bool(((a_t < 0) | (a_t >= p) | (b_t < 0) | (b_t >= p)).any().item()):
            raise SourceError(
                f"modular addition inputs must lie in [0, {p - 1}]",
                code="src.invalid",
            )
        return a_t, b_t

    def forward(self, inputs: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        """Compute exact Fourier logits of shape ``(..., p)`` for ``(a + b) mod p``."""
        a_t, b_t = self._unpack_ab(inputs, b)
        dev = self.cos_table.device
        a_dev = a_t.to(dev)
        b_dev = b_t.to(dev)

        ca = self.cos_table[a_dev]
        sa = self.sin_table[a_dev]
        cb = self.cos_table[b_dev]
        sb = self.sin_table[b_dev]

        cos_sum = ca * cb - sa * sb
        sin_sum = sa * cb + ca * sb
        return torch.matmul(cos_sum, self.cos_table.transpose(-1, -2)) + torch.matmul(
            sin_sum, self.sin_table.transpose(-1, -2)
        )

    def predict(self, inputs: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        """Return exact integer argmax predictions ``(a + b) mod p``."""
        return self.forward(inputs, b).argmax(dim=-1)

    def to_recipe_spec(self) -> dict[str, Any]:
        """Return a canonical, rebuildable ``arah.recipe`` specification for this circuit."""
        p = self._modulus_p
        dt_str = dtype_name(self._dtype)
        spec_mat = TensorSpec((p, p), self._dtype)
        real_recipe = Recipe(
            spec=spec_mat,
            base=dft(p, "real", "backward"),
            why=f"Exact DFT cosine basis for mod-{p} Fourier addition circuit",
            author="arah.src_comp",
        )
        imag_recipe = Recipe(
            spec=spec_mat,
            base=Neg(dft(p, "imag", "backward")),
            why=f"Exact DFT sine basis (+sin(2*pi*j*k/p)) for mod-{p} Fourier addition circuit",
            author="arah.src_comp",
        )
        return {
            "active_freqs": list(self._active_freqs),
            "circuit_kind": "mod_add_fourier",
            "dtype": dt_str,
            "modulus_p": p,
            "recipes": {
                "dft_imag": imag_recipe.to_json(),
                "dft_real": real_recipe.to_json(),
            },
        }

    def verify_exhaustive(self) -> ContractVerdict:
        """Certify 100% exhaustive exactness over all ``p^2`` pairs via ``check_contract``."""
        p = self._modulus_p
        all_inputs = [torch.tensor([a, b], dtype=torch.int64) for a in range(p) for b in range(p)]
        domain = FiniteDomain(
            name=f"Z_{p}xZ_{p}",
            size=p * p,
            description=f"All {p * p} pairs (a, b) in Z_{p} x Z_{p}",
            domain_digest=FiniteDomain.digest_of(all_inputs),
        )
        contract = IdentityContract(
            name=f"fourier_mod_add_p{p}_exact",
            reference=lambda x: (x[0] + x[1]) % p,
            exact=True,
        )
        return check_contract(
            lambda x: self.predict(x),
            contract,
            all_inputs,
            exact_domain=domain,
            exhaustive=True,
        )


@dataclass(frozen=True)
class DecompiledCircuitResult:
    """Result of :func:`decompile_mod_add_circuit` with exhaustive round-trip certification."""

    modulus_p: int
    active_freqs: tuple[int, ...]
    spectral_energy_ratio: float
    frequency_energies: Mapping[int, float]
    circuit: FourierModAddCircuit
    round_trip_exact: bool
    exhaustive_accuracy: float
    evidence_kind: Literal["exhaustive", "sampled"]
    verdict: ContractVerdict
    recipe_spec: Mapping[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {
            "active_freqs": list(self.active_freqs),
            "evidence_kind": self.evidence_kind,
            "exhaustive_accuracy": self.exhaustive_accuracy,
            "frequency_energies": {str(k): v for k, v in self.frequency_energies.items()},
            "modulus_p": self.modulus_p,
            "recipe_spec": _thaw_json(self.recipe_spec),
            "round_trip_exact": self.round_trip_exact,
            "spectral_energy_ratio": self.spectral_energy_ratio,
            "verdict": self.verdict.to_json(),
        }


def _extract_mod_add_logits_table(
    model_or_logits_table: Any,
    modulus_p: int,
) -> np.ndarray:
    p = modulus_p
    if isinstance(model_or_logits_table, torch.Tensor):
        t = _check_float_tensor(model_or_logits_table, "logits_table", min_ndim=3)
        if tuple(t.shape) != (p, p, p):
            raise SourceError(
                f"logits_table must have shape ({p}, {p}, {p}), got {tuple(t.shape)}",
                code="src.invalid",
            )
        return np.ascontiguousarray(t.detach().cpu().to(torch.float64).numpy())
    if isinstance(model_or_logits_table, np.ndarray):
        arr = model_or_logits_table
        if arr.dtype == np.bool_ or np.iscomplexobj(arr) or arr.dtype.kind not in "iuf":
            raise SourceError(
                f"logits_table must be real numeric, got dtype {arr.dtype}",
                code="src.invalid",
            )
        arr64 = np.ascontiguousarray(arr, dtype=np.float64)
        if arr64.shape != (p, p, p):
            raise SourceError(
                f"logits_table must have shape ({p}, {p}, {p}), got {arr64.shape}",
                code="src.invalid",
            )
        if not bool(np.all(np.isfinite(arr64))):
            raise SourceError("logits_table contains non-finite values", code="src.nonfinite")
        return arr64
    if callable(model_or_logits_table):
        grid = torch.tensor(
            [[a, b] for a in range(p) for b in range(p)],
            dtype=torch.int64,
        )
        with torch.no_grad():
            try:
                out = model_or_logits_table(grid)
            except Exception:
                rows = [model_or_logits_table(grid[i]) for i in range(p * p)]
                out = torch.stack(rows, dim=0)
        if not isinstance(out, torch.Tensor):
            raise SourceError(
                f"model must return a torch.Tensor of logits, got {type(out).__name__}",
                code="src.invalid",
            )
        out = _check_float_tensor(out, "model(grid)", min_ndim=2)
        if tuple(out.shape) == (p * p, p):
            out = out.reshape(p, p, p)
        elif tuple(out.shape) != (p, p, p):
            raise SourceError(
                f"model logits must have shape ({p * p}, {p}) or ({p}, {p}, {p}), "
                f"got {tuple(out.shape)}",
                code="src.invalid",
            )
        return np.ascontiguousarray(out.detach().cpu().to(torch.float64).numpy())
    raise SourceError(
        "model_or_logits_table must be a callable/nn.Module, torch.Tensor, or np.ndarray",
        code="src.invalid",
    )


def decompile_mod_add_circuit(
    model_or_logits_table: Any,
    modulus_p: int,
    *,
    energy_threshold: float = 0.95,
) -> DecompiledCircuitResult:
    """Decompile a neural network or ``(p, p, p)`` logit table into a compact exact
    :class:`FourierModAddCircuit` via exact 2D DFT frequency extraction and exhaustive ``p^2``
    round-trip verification.

    Certifies ``round_trip_exact=True``, ``exhaustive_accuracy=1.0``, and
    ``evidence_kind="exhaustive"`` ONLY when all ``p^2`` predictions match.
    """
    p = _check_int(modulus_p, "modulus_p", min_value=2)
    thresh = _check_finite_float(
        energy_threshold,
        "energy_threshold",
        min_value=0.0,
        strict_min=True,
        max_value=1.0,
    )
    logits = _extract_mod_add_logits_table(model_or_logits_table, p)

    # Exact 2D DFT over (a, b) for every output class c
    fft_ab = np.fft.fft2(logits, axes=(0, 1))
    max_k = p // 2
    freq_energies: dict[int, float] = {}
    for k in range(1, max_k + 1):
        diag_e = float(np.sum(np.abs(fft_ab[k, k, :]) ** 2))
        conj_k = (p - k) % p
        if conj_k != k:
            diag_e += float(np.sum(np.abs(fft_ab[conj_k, conj_k, :]) ** 2))
        freq_energies[k] = _canon_zero(diag_e)

    total_diag_energy = math.fsum(freq_energies.values())
    ranked_freqs = sorted(freq_energies, key=lambda k: (-freq_energies[k], k))

    selected: list[int] = []
    if total_diag_energy <= 0.0:
        selected = [1]
        captured_ratio = 0.0
    else:
        cum = 0.0
        for k in ranked_freqs:
            selected.append(k)
            cum += freq_energies[k]
            if cum / total_diag_energy >= thresh:
                break
        # Ensure gcd(selected, p) == 1 when nonzero-energy frequencies can break symmetry
        cur_gcd = math.gcd(*selected, p)
        if cur_gcd > 1:
            for k in ranked_freqs:
                if k not in selected and freq_energies[k] > 0.0:
                    new_gcd = math.gcd(cur_gcd, k)
                    if new_gcd < cur_gcd:
                        selected.append(k)
                        cum += freq_energies[k]
                        cur_gcd = new_gcd
                        if cur_gcd == 1:
                            break
        captured_ratio = min(1.0, max(0.0, cum / total_diag_energy))

    active_freqs = tuple(sorted(selected))
    circuit = FourierModAddCircuit(p, active_freqs=active_freqs, dtype=torch.float64)

    # Exhaustive p^2 round-trip verification against donor argmax predictions
    donor_preds = np.argmax(logits, axis=-1)  # shape (p, p)
    all_inputs = [torch.tensor([a, b], dtype=torch.int64) for a in range(p) for b in range(p)]
    domain = FiniteDomain(
        name=f"Z_{p}xZ_{p}",
        size=p * p,
        description=f"Exhaustive modular addition domain Z_{p} x Z_{p}",
        domain_digest=FiniteDomain.digest_of(all_inputs),
    )

    def _donor_pred_ref(x: torch.Tensor) -> torch.Tensor:
        a_i = int(x[0].item())
        b_i = int(x[1].item())
        return torch.tensor(int(donor_preds[a_i, b_i]), dtype=torch.int64)

    verdict = check_contract(
        lambda x: circuit.predict(x),
        IdentityContract(
            name=f"decompile_mod_add_p{p}_round_trip",
            reference=_donor_pred_ref,
            exact=True,
        ),
        all_inputs,
        exact_domain=domain,
        exhaustive=True,
    )

    with torch.no_grad():
        grid = torch.tensor([[a, b] for a in range(p) for b in range(p)], dtype=torch.int64)
        circ_preds = circuit.predict(grid).reshape(p, p).cpu().numpy()
        n_match = int(np.sum(circ_preds == donor_preds))
        acc = float(n_match) / float(p * p)

    round_trip_exact = bool(verdict.passed and n_match == p * p)
    ev_kind: Literal["exhaustive", "sampled"] = "exhaustive" if round_trip_exact else "sampled"

    return DecompiledCircuitResult(
        modulus_p=p,
        active_freqs=active_freqs,
        spectral_energy_ratio=_canon_zero(captured_ratio),
        frequency_energies=MappingProxyType(freq_energies),
        circuit=circuit,
        round_trip_exact=round_trip_exact,
        exhaustive_accuracy=_canon_zero(acc),
        evidence_kind=ev_kind,
        verdict=verdict,
        recipe_spec=circuit.to_recipe_spec(),
    )


# ------------------------------------------------------------------ 4. General Inverse Compiler


class LinearThresholdCircuit(nn.Module):
    """Compact zero-donor linear threshold circuit ``1[w^T x + b >= 0]``."""

    def __init__(
        self,
        weights: Sequence[float],
        bias: float,
        *,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if isinstance(weights, str | bytes) or not isinstance(weights, Sequence) or not weights:
            raise SourceError(
                "weights must be a non-empty sequence of finite floats", code="src.invalid"
            )
        w_vals = [_check_finite_float(v, f"weights[{i}]") for i, v in enumerate(weights)]
        b_val = _check_finite_float(bias, "bias")
        if not isinstance(dtype, torch.dtype) or dtype not in _FLOAT_DTYPES:
            raise SourceError("dtype must be torch.float32 or torch.float64", code="src.invalid")
        self._dtype = dtype
        self.weight = nn.Parameter(torch.tensor(w_vals, dtype=dtype), requires_grad=False)
        self.bias = nn.Parameter(torch.tensor(b_val, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = _check_float_tensor(x, "x", min_ndim=1, last_dim=int(self.weight.numel()))
        score = torch.matmul(xt.to(self.weight.dtype), self.weight) + self.bias
        return (score >= 0.0).to(torch.int64)

    def to_recipe_spec(self) -> dict[str, Any]:
        d = int(self.weight.numel())
        w_recipe = Recipe(
            spec=TensorSpec((d,), self._dtype),
            base=literal(self.weight.detach().cpu().tolist()),
            why="Decompiled linear threshold weight vector",
            author="arah.src_comp",
        )
        b_recipe = Recipe(
            spec=TensorSpec((1,), self._dtype),
            base=literal([float(self.bias.detach().cpu().item())]),
            why="Decompiled linear threshold bias scalar",
            author="arah.src_comp",
        )
        return {
            "circuit_kind": "linear_threshold",
            "dtype": dtype_name(self._dtype),
            "in_features": d,
            "recipes": {
                "bias": b_recipe.to_json(),
                "weight": w_recipe.to_json(),
            },
        }


class FiniteStateTransitionCircuit(nn.Module):
    """Compact zero-donor exact finite-state transition automaton circuit."""

    def __init__(
        self,
        transitions: Sequence[Sequence[int]],
        state_outputs: Sequence[int],
        *,
        initial_state: int = 0,
    ) -> None:
        super().__init__()
        if (
            isinstance(transitions, str | bytes)
            or not isinstance(transitions, Sequence)
            or not transitions
        ):
            raise SourceError("transitions must be a non-empty 2D int table", code="src.invalid")
        n_states = len(transitions)
        n_symbols: int | None = None
        rows: list[list[int]] = []
        for s_idx, row in enumerate(transitions):
            if isinstance(row, str | bytes) or not isinstance(row, Sequence) or not row:
                raise SourceError(
                    f"transitions[{s_idx}] must be a non-empty int sequence",
                    code="src.invalid",
                )
            if n_symbols is None:
                n_symbols = len(row)
            elif len(row) != n_symbols:
                raise SourceError("transitions table must be rectangular", code="src.invalid")
            rows.append(
                [
                    _check_int(
                        nxt,
                        f"transitions[{s_idx}][{sym}]",
                        min_value=0,
                        max_value=n_states - 1,
                    )
                    for sym, nxt in enumerate(row)
                ]
            )
        assert n_symbols is not None
        if isinstance(state_outputs, str | bytes) or not isinstance(state_outputs, Sequence):
            raise SourceError("state_outputs must be a sequence of ints", code="src.invalid")
        if len(state_outputs) != n_states:
            raise SourceError(
                f"state_outputs length ({len(state_outputs)}) must match n_states ({n_states})",
                code="src.invalid",
            )
        outs = [
            _check_int(v, f"state_outputs[{i}]", min_value=0) for i, v in enumerate(state_outputs)
        ]
        init_s = _check_int(initial_state, "initial_state", min_value=0, max_value=n_states - 1)

        self._n_states = n_states
        self._n_symbols = n_symbols
        self._initial_state = init_s
        self.register_buffer("transition_table", torch.tensor(rows, dtype=torch.int64))
        self.register_buffer("output_table", torch.tensor(outs, dtype=torch.int64))

    @property
    def n_states(self) -> int:
        return self._n_states

    @property
    def n_symbols(self) -> int:
        return self._n_symbols

    @property
    def initial_state(self) -> int:
        return self._initial_state

    def forward(self, symbols: torch.Tensor) -> torch.Tensor:
        """Run the automaton on a 1D ``(L,)`` or 2D ``(B, L)`` sequence of integer symbols."""
        if not isinstance(symbols, torch.Tensor):
            raise SourceError(
                f"symbols must be an integer torch.Tensor, got {type(symbols).__name__}",
                code="src.invalid",
            )
        if symbols.dtype == torch.bool or symbols.is_floating_point() or symbols.is_complex():
            raise SourceError(
                f"symbols must have integer dtype, got {symbols.dtype}",
                code="src.invalid",
            )
        if symbols.ndim not in (1, 2):
            raise SourceError(
                f"symbols must be 1D (L,) or 2D (B, L), got shape {tuple(symbols.shape)}",
                code="src.invalid",
            )
        sym_i = symbols.to(torch.int64)
        if sym_i.numel() > 0 and bool(((sym_i < 0) | (sym_i >= self._n_symbols)).any().item()):
            raise SourceError(
                f"symbol values must lie in [0, {self._n_symbols - 1}]",
                code="src.invalid",
            )
        trans: torch.Tensor = self.transition_table  # type: ignore[assignment]
        outs: torch.Tensor = self.output_table  # type: ignore[assignment]
        if sym_i.ndim == 1:
            state = self._initial_state
            for tok in sym_i.tolist():
                state = int(trans[state, tok].item())
            return outs[state].clone()
        batch = int(sym_i.shape[0])
        state_vec = torch.full(
            (batch,), self._initial_state, dtype=torch.int64, device=trans.device
        )
        for t in range(int(sym_i.shape[1])):
            state_vec = trans[state_vec, sym_i[:, t].to(trans.device)]
        return outs[state_vec]

    def to_recipe_spec(self) -> dict[str, Any]:
        trans: torch.Tensor = self.transition_table  # type: ignore[assignment]
        outs: torch.Tensor = self.output_table  # type: ignore[assignment]
        t_recipe = Recipe(
            spec=TensorSpec((self._n_states, self._n_symbols), torch.int64),
            base=literal(trans.detach().cpu().tolist()),
            why="Decompiled minimal finite-state transition table",
            author="arah.src_comp",
        )
        o_recipe = Recipe(
            spec=TensorSpec((self._n_states,), torch.int64),
            base=literal(outs.detach().cpu().tolist()),
            why="Decompiled finite-state output table",
            author="arah.src_comp",
        )
        return {
            "circuit_kind": "finite_state_transition",
            "initial_state": self._initial_state,
            "n_states": self._n_states,
            "n_symbols": self._n_symbols,
            "recipes": {
                "output_table": o_recipe.to_json(),
                "transition_table": t_recipe.to_json(),
            },
        }


def _validate_ir_params(
    kind: IRKind,
    params: Mapping[str, Any],
    round_trip_exact: bool,
) -> dict[str, Any]:
    """Strictly validate typed schema, bounds, UTF-8 keys, and finiteness of IR ``params``."""
    clean_keys: dict[str, Any] = {}
    for k, v in params.items():
        k_str = _check_utf8_str(k, "SymbolicProgramIR.params key")
        clean_keys[k_str] = v

    if "round_trip_exact" in clean_keys:
        rt_param = clean_keys["round_trip_exact"]
        if type(rt_param) is not bool:
            raise SourceError(
                "SymbolicProgramIR.params['round_trip_exact'] must be a bool",
                code="src.invalid",
            )
        if rt_param is not round_trip_exact:
            raise SourceError(
                "SymbolicProgramIR.params['round_trip_exact'] conflicts with "
                "SymbolicProgramIR.round_trip_exact",
                code="src.invalid",
            )

    if kind == "mod_add_fourier":
        allowed = {"modulus_p", "active_freqs", "round_trip_exact"}
        required = {"modulus_p", "active_freqs"}
        unknown = sorted(set(clean_keys) - allowed)
        missing = sorted(required - set(clean_keys))
        if unknown or missing:
            raise SourceError(
                f"SymbolicProgramIR(kind='mod_add_fourier') invalid params keys: "
                f"missing={missing}, unknown={unknown}",
                code="src.invalid",
            )
        p = _check_int(
            clean_keys["modulus_p"], "SymbolicProgramIR.params['modulus_p']", min_value=2
        )
        raw_freqs = clean_keys["active_freqs"]
        if (
            isinstance(raw_freqs, str | bytes)
            or not isinstance(raw_freqs, list | tuple)
            or len(raw_freqs) == 0
        ):
            raise SourceError(
                "SymbolicProgramIR.params['active_freqs'] must be a non-empty sequence of ints",
                code="src.invalid",
            )
        freqs = [
            _check_int(
                f,
                f"SymbolicProgramIR.params['active_freqs'][{idx}]",
                min_value=1,
                max_value=p - 1,
            )
            for idx, f in enumerate(raw_freqs)
        ]
        if len(set(freqs)) != len(freqs):
            raise SourceError(
                "SymbolicProgramIR.params['active_freqs'] must not contain duplicates",
                code="src.invalid",
            )
        out: dict[str, Any] = {"active_freqs": freqs, "modulus_p": p}
        if "round_trip_exact" in clean_keys:
            out["round_trip_exact"] = round_trip_exact
        return out

    if kind == "linear_threshold":
        allowed = {"weights", "bias", "in_features", "round_trip_exact", "threshold"}
        required = {"weights", "bias", "in_features"}
        unknown = sorted(set(clean_keys) - allowed)
        missing = sorted(required - set(clean_keys))
        if unknown or missing:
            raise SourceError(
                f"SymbolicProgramIR(kind='linear_threshold') invalid params keys: "
                f"missing={missing}, unknown={unknown}",
                code="src.invalid",
            )
        raw_w = clean_keys["weights"]
        if isinstance(raw_w, str | bytes) or not isinstance(raw_w, list | tuple) or len(raw_w) == 0:
            raise SourceError(
                "SymbolicProgramIR.params['weights'] must be a non-empty sequence of finite floats",
                code="src.invalid",
            )
        weights = [
            _check_finite_float(v, f"SymbolicProgramIR.params['weights'][{idx}]")
            for idx, v in enumerate(raw_w)
        ]
        bias = _check_finite_float(clean_keys["bias"], "SymbolicProgramIR.params['bias']")
        in_features = _check_int(
            clean_keys["in_features"], "SymbolicProgramIR.params['in_features']", min_value=1
        )
        if in_features != len(weights):
            raise SourceError(
                f"SymbolicProgramIR.params['in_features'] ({in_features}) must match "
                f"len(weights) ({len(weights)})",
                code="src.invalid",
            )
        out = {"bias": bias, "in_features": in_features, "weights": weights}
        if "round_trip_exact" in clean_keys:
            out["round_trip_exact"] = round_trip_exact
        if "threshold" in clean_keys:
            out["threshold"] = _check_finite_float(
                clean_keys["threshold"], "SymbolicProgramIR.params['threshold']"
            )
        return out

    # finite_state_transition
    allowed = {
        "transitions",
        "state_outputs",
        "initial_state",
        "n_states",
        "n_symbols",
        "round_trip_exact",
    }
    required = {"transitions", "state_outputs", "initial_state", "n_states", "n_symbols"}
    unknown = sorted(set(clean_keys) - allowed)
    missing = sorted(required - set(clean_keys))
    if unknown or missing:
        raise SourceError(
            f"SymbolicProgramIR(kind='finite_state_transition') invalid params keys: "
            f"missing={missing}, unknown={unknown}",
            code="src.invalid",
        )
    n_states = _check_int(
        clean_keys["n_states"], "SymbolicProgramIR.params['n_states']", min_value=1
    )
    n_symbols = _check_int(
        clean_keys["n_symbols"], "SymbolicProgramIR.params['n_symbols']", min_value=1
    )
    init_state = _check_int(
        clean_keys["initial_state"],
        "SymbolicProgramIR.params['initial_state']",
        min_value=0,
        max_value=n_states - 1,
    )
    raw_trans = clean_keys["transitions"]
    if (
        isinstance(raw_trans, str | bytes)
        or not isinstance(raw_trans, list | tuple)
        or len(raw_trans) != n_states
    ):
        raise SourceError(
            f"SymbolicProgramIR.params['transitions'] must be a sequence of {n_states} rows",
            code="src.invalid",
        )
    transitions: list[list[int]] = []
    for s_idx, row in enumerate(raw_trans):
        if (
            isinstance(row, str | bytes)
            or not isinstance(row, list | tuple)
            or len(row) != n_symbols
        ):
            raise SourceError(
                f"SymbolicProgramIR.params['transitions'][{s_idx}] must have length {n_symbols}",
                code="src.invalid",
            )
        transitions.append(
            [
                _check_int(
                    nxt,
                    f"SymbolicProgramIR.params['transitions'][{s_idx}][{sym}]",
                    min_value=0,
                    max_value=n_states - 1,
                )
                for sym, nxt in enumerate(row)
            ]
        )
    raw_outs = clean_keys["state_outputs"]
    if (
        isinstance(raw_outs, str | bytes)
        or not isinstance(raw_outs, list | tuple)
        or len(raw_outs) != n_states
    ):
        raise SourceError(
            f"SymbolicProgramIR.params['state_outputs'] must be a sequence of {n_states} ints",
            code="src.invalid",
        )
    state_outputs = [
        _check_int(v, f"SymbolicProgramIR.params['state_outputs'][{idx}]", min_value=0)
        for idx, v in enumerate(raw_outs)
    ]
    out = {
        "initial_state": init_state,
        "n_states": n_states,
        "n_symbols": n_symbols,
        "state_outputs": state_outputs,
        "transitions": transitions,
    }
    if "round_trip_exact" in clean_keys:
        out["round_trip_exact"] = round_trip_exact
    return out


@dataclass(frozen=True)
class SymbolicProgramIR:
    """Recovered canonical symbolic intermediate representation for inverse compilation."""

    kind: IRKind
    params: Mapping[str, Any]
    expression: str
    input_domain_size: int
    program_description_bits: int
    table_bits: int
    compression_ratio: float
    ir_digest: str
    round_trip_exact: bool = True

    def __post_init__(self) -> None:
        if self.kind not in _VALID_IR_KINDS:
            raise SourceError(
                f"SymbolicProgramIR.kind must be one of {sorted(_VALID_IR_KINDS)}, "
                f"got {self.kind!r}",
                code="src.invalid",
            )
        if not isinstance(self.params, Mapping):
            raise SourceError("SymbolicProgramIR.params must be a mapping", code="src.invalid")
        if type(self.round_trip_exact) is not bool:
            raise SourceError(
                "SymbolicProgramIR.round_trip_exact must be a bool",
                code="src.invalid",
            )
        validated_params = _validate_ir_params(self.kind, self.params, self.round_trip_exact)
        _check_utf8_str(self.expression, "SymbolicProgramIR.expression")
        _check_int(self.input_domain_size, "SymbolicProgramIR.input_domain_size", min_value=1)
        _check_int(
            self.program_description_bits,
            "SymbolicProgramIR.program_description_bits",
            min_value=1,
        )
        _check_int(self.table_bits, "SymbolicProgramIR.table_bits", min_value=1)
        cr = _check_finite_float(
            self.compression_ratio,
            "SymbolicProgramIR.compression_ratio",
            min_value=0.0,
            strict_min=True,
        )
        _check_utf8_str(self.ir_digest, "SymbolicProgramIR.ir_digest")
        object.__setattr__(self, "params", _freeze_json(validated_params))
        object.__setattr__(self, "compression_ratio", cr)

    @property
    def compact(self) -> bool:
        """True iff the symbolic program is strictly more compact than a raw lookup table."""
        return self.program_description_bits < self.table_bits

    def to_json(self) -> dict[str, Any]:
        return {
            "compact": self.compact,
            "compression_ratio": self.compression_ratio,
            "expression": self.expression,
            "input_domain_size": self.input_domain_size,
            "ir_digest": self.ir_digest,
            "kind": self.kind,
            "params": _thaw_json(self.params),
            "program_description_bits": self.program_description_bits,
            "round_trip_exact": self.round_trip_exact,
            "table_bits": self.table_bits,
        }


@dataclass(frozen=True)
class InverseCompileResult:
    """Result of portable recompilation from a :class:`SymbolicProgramIR`."""

    ir: SymbolicProgramIR
    target: RecompileTarget
    callable_program: Callable[..., Any]
    source_expression: str
    recipe_spec: Mapping[str, Any] | None
    exact_on_domain: bool
    held_out_accuracy: float
    compact: bool
    compression_ratio: float
    evidence_kind: Literal["exhaustive", "sampled"]
    verdict: ContractVerdict | None

    def to_json(self) -> dict[str, Any]:
        return {
            "compact": self.compact,
            "compression_ratio": self.compression_ratio,
            "evidence_kind": self.evidence_kind,
            "exact_on_domain": self.exact_on_domain,
            "held_out_accuracy": self.held_out_accuracy,
            "ir": self.ir.to_json(),
            "recipe_spec": None if self.recipe_spec is None else _thaw_json(self.recipe_spec),
            "source_expression": self.source_expression,
            "target": self.target,
            "verdict": None if self.verdict is None else self.verdict.to_json(),
        }


def _extract_binary_raw(donor: Callable[[Any], Any], x_vec: np.ndarray) -> tuple[str, float | int]:
    """Evaluate donor on ``x_vec`` and return ``('float', scalar_float)`` or ``('label', 0|1)``."""
    with torch.no_grad():
        try:
            out = donor(torch.from_numpy(x_vec.copy()))
        except ArahError:
            raise
        except Exception:
            out = donor(x_vec.tolist())
    if isinstance(out, torch.Tensor):
        t = out.detach().cpu()
        if t.is_complex():
            raise SourceError(
                f"linear_threshold donor returned complex tensor dtype={t.dtype}",
                code="src.invalid",
            )
        if t.is_floating_point() and not bool(torch.isfinite(t).all().item()):
            raise SourceError(
                "linear_threshold donor returned non-finite tensor output",
                code="src.nonfinite",
            )
        if t.numel() == 1:
            if t.dtype == torch.bool:
                return ("label", 1 if bool(t.reshape(()).item()) else 0)
            if t.is_floating_point():
                fv = float(t.reshape(()).item())
                if not math.isfinite(fv):
                    raise SourceError(
                        "linear_threshold donor returned non-finite output",
                        code="src.nonfinite",
                    )
                return ("float", fv)
            return ("label", 1 if int(t.reshape(()).item()) > 0 else 0)
        if t.ndim >= 1 and t.shape[-1] == 2 and t.numel() == 2:
            return ("label", int(t.argmax(dim=-1).reshape(-1)[0].item()))
        raise SourceError(
            f"linear_threshold donor returned unsupported tensor shape {tuple(t.shape)}",
            code="src.invalid",
        )
    if isinstance(out, bool | np.bool_):
        return ("label", 1 if bool(out) else 0)
    if isinstance(out, int | np.integer):
        return ("label", 1 if int(out) > 0 else 0)
    if isinstance(out, float | np.floating):
        fv = float(out)
        if not math.isfinite(fv):
            raise SourceError(
                "linear_threshold donor returned non-finite output", code="src.nonfinite"
            )
        return ("float", fv)
    raise SourceError(
        f"linear_threshold donor returned unsupported type {type(out).__name__}",
        code="src.invalid",
    )


def _decompile_linear_threshold(
    donor: Callable[[Any], Any],
    domain_inputs: Sequence[Any],
    *,
    threshold: float | None = None,
) -> SymbolicProgramIR:
    if not callable(donor):
        raise SourceError("donor must be callable for linear_threshold", code="src.invalid")
    explicit_thresh = None if threshold is None else _check_finite_float(threshold, "threshold")
    rows: list[np.ndarray] = []
    for i, item in enumerate(domain_inputs):
        if isinstance(item, torch.Tensor):
            arr = (
                _check_float_tensor(item, f"domain_inputs[{i}]", min_ndim=1)
                .detach()
                .cpu()
                .to(torch.float64)
                .numpy()
                .reshape(-1)
            )
        elif isinstance(item, np.ndarray):
            if item.dtype == np.bool_ or np.iscomplexobj(item) or item.dtype.kind not in "iuf":
                raise SourceError(f"domain_inputs[{i}] must be real numeric", code="src.invalid")
            arr = np.asarray(item, dtype=np.float64).reshape(-1)
            if not bool(np.all(np.isfinite(arr))):
                raise SourceError(
                    f"domain_inputs[{i}] contains non-finite values", code="src.nonfinite"
                )
        elif isinstance(item, Sequence) and not isinstance(item, str | bytes):
            arr = np.asarray(
                [_check_finite_float(v, f"domain_inputs[{i}][{j}]") for j, v in enumerate(item)],
                dtype=np.float64,
            )
        else:
            raise SourceError(
                f"domain_inputs[{i}] must be a numeric vector for linear_threshold",
                code="src.invalid",
            )
        if arr.size == 0:
            raise SourceError(f"domain_inputs[{i}] must be non-empty", code="src.invalid")
        rows.append(arr)

    d = int(rows[0].size)
    if any(r.size != d for r in rows):
        raise SourceError(
            "all domain_inputs must have identical feature dimension", code="src.invalid"
        )
    x_mat = np.vstack(rows)
    n = int(x_mat.shape[0])

    raw_outs = [_extract_binary_raw(donor, x_mat[i]) for i in range(n)]
    float_vals = [float(val) for tag, val in raw_outs if tag == "float"]
    recorded_thresh: float | None = None
    if explicit_thresh is not None:
        eff_thresh = explicit_thresh
        recorded_thresh = _canon_zero(eff_thresh)
    else:
        # Probabilities in [0, 1] use standard 0.5 cutoff; signed logits outside [0, 1] use 0.0
        eff_thresh = 0.0 if any(v < 0.0 or v > 1.0 for v in float_vals) else 0.5
        if float_vals:
            recorded_thresh = _canon_zero(eff_thresh)
    labels = np.array(
        [
            (1 if float(val) >= eff_thresh else 0) if tag == "float" else int(val)
            for tag, val in raw_outs
        ],
        dtype=np.int64,
    )
    y_signed = np.where(labels == 1, 1.0, -1.0)

    # Initial closed-form ridge fit via arah.fb.solvers.ridge_fit
    from arah.fb.solvers import ridge_fit

    rf = ridge_fit(x_mat, y_signed, auto_loo=False, lambdas=[1e-4], fit_intercept=True)
    w = rf.weights.detach().cpu().numpy().astype(np.float64).reshape(d)
    b = float(rf.intercept.detach().cpu().item()) if rf.intercept is not None else 0.0

    # Iterative CEGIS-style perceptron margin refinement until 100% separation on domain
    def _preds(wv: np.ndarray, bv: float) -> np.ndarray:
        return np.asarray(x_mat @ wv + bv >= 0.0, dtype=np.int64)

    if not bool(np.array_equal(_preds(w, b), labels)):
        w_p = w.copy()
        b_p = b
        x_aug_norms = np.sum(x_mat * x_mat, axis=1) + 1.0
        for _step in range(512):
            cur = _preds(w_p, b_p)
            mismatches = np.flatnonzero(cur != labels)
            if mismatches.size == 0:
                w, b = w_p, b_p
                break
            idx = int(mismatches[0])
            sgn = 1.0 if labels[idx] == 1 else -1.0
            margin = sgn * (float(np.dot(w_p, x_mat[idx])) + b_p)
            step = (0.5 - margin) / float(x_aug_norms[idx])
            if step <= 0.0:
                step = 0.25
            w_p = w_p + step * sgn * x_mat[idx]
            b_p = b_p + step * sgn
        if bool(np.array_equal(_preds(w_p, b_p), labels)):
            w, b = w_p, b_p

    # Simplify weights to compact exact integers/dyadics when lossless on domain
    scale_ref = max(float(np.max(np.abs(w))), abs(b), 1e-12)
    w_norm = w / scale_ref
    b_norm = b / scale_ref
    quantized_ints: list[int] | None = None
    for mult in (1, 2, 4, 8, 16, 32, 64):
        w_cand = np.rint(w_norm * mult)
        b_cand = float(np.rint(b_norm * mult))
        if bool(np.array_equal(_preds(w_cand, b_cand), labels)):
            w = w_cand
            b = b_cand
            quantized_ints = [int(v) for v in w_cand.tolist()] + [int(b_cand)]
            break

    donor_exact = bool(np.array_equal(_preds(w, b), labels))
    w_list = [_canon_zero(float(v)) for v in w.tolist()]
    b_clean = _canon_zero(float(b))

    if quantized_ints is not None:
        prog_bits = max(8, sum(max(1, abs(v).bit_length()) + 1 for v in quantized_ints) + 4)
    else:
        prog_bits = 16 * (d + 1)
    table_bits = max(1, n)  # 1 bit per binary output label in lookup table

    terms = [f"({w_list[j]:g})*x[{j}]" for j in range(d)]
    expr = f"1 if ({' + '.join(terms)} + ({b_clean:g})) >= 0 else 0"
    params: dict[str, Any] = {
        "bias": b_clean,
        "in_features": d,
        "round_trip_exact": donor_exact,
        "weights": w_list,
    }
    if recorded_thresh is not None:
        params["threshold"] = recorded_thresh
    digest = canonical_digest({"kind": "linear_threshold", "params": params})
    return SymbolicProgramIR(
        kind="linear_threshold",
        params=params,
        expression=expr,
        input_domain_size=n,
        program_description_bits=prog_bits,
        table_bits=table_bits,
        compression_ratio=float(table_bits) / float(prog_bits),
        ir_digest=digest,
        round_trip_exact=donor_exact,
    )


def _eval_seq_output(donor: Callable[[Any], Any], seq: tuple[int, ...]) -> int:
    with torch.no_grad():
        try:
            out = donor(torch.tensor(seq, dtype=torch.int64))
        except ArahError:
            raise
        except Exception:
            out = donor(seq)
    if isinstance(out, torch.Tensor):
        t = out.detach().cpu()
        if t.is_complex():
            raise SourceError(
                f"finite_state_transition donor returned complex tensor dtype={t.dtype}",
                code="src.invalid",
            )
        if t.is_floating_point() and not bool(torch.isfinite(t).all().item()):
            raise SourceError(
                "finite_state_transition donor returned non-finite tensor output",
                code="src.nonfinite",
            )
        if t.numel() == 0:
            raise SourceError(
                "finite_state_transition donor returned empty tensor",
                code="src.invalid",
            )
        if t.numel() == 1:
            if t.dtype == torch.bool:
                return 1 if bool(t.reshape(()).item()) else 0
            if t.is_floating_point():
                fv = float(t.reshape(()).item())
                if not fv.is_integer():
                    raise SourceError(
                        f"finite_state_transition donor returned non-integer scalar {fv!r}",
                        code="src.invalid",
                    )
                return _check_int(int(fv), "donor(seq)", min_value=0)
            return _check_int(int(t.reshape(()).item()), "donor(seq)", min_value=0)
        return int(t.argmax(dim=-1).reshape(-1)[0].item())
    if isinstance(out, bool | np.bool_):
        return 1 if bool(out) else 0
    if isinstance(out, float | np.floating) and not math.isfinite(float(out)):
        raise SourceError(
            "finite_state_transition donor returned non-finite output",
            code="src.nonfinite",
        )
    return _check_int(out, "donor(seq)", min_value=0)


def _decompile_finite_state(
    donor: Callable[[Any], Any],
    domain_inputs: Sequence[Any],
    *,
    n_symbols: int | None = None,
) -> SymbolicProgramIR:
    if not callable(donor):
        raise SourceError("donor must be callable for finite_state_transition", code="src.invalid")

    seqs: list[tuple[int, ...]] = []
    max_sym = -1
    for i, item in enumerate(domain_inputs):
        if isinstance(item, torch.Tensor):
            if item.dtype == torch.bool or item.is_floating_point() or item.is_complex():
                raise SourceError(
                    f"domain_inputs[{i}] must be integer symbol sequence",
                    code="src.invalid",
                )
            raw_seq = [int(v) for v in item.detach().cpu().reshape(-1).tolist()]
        elif isinstance(item, Sequence) and not isinstance(item, str | bytes):
            raw_seq = [
                _check_int(v, f"domain_inputs[{i}][{j}]", min_value=0) for j, v in enumerate(item)
            ]
        else:
            raise SourceError(
                f"domain_inputs[{i}] must be a sequence of integer symbols",
                code="src.invalid",
            )
        if any(v < 0 for v in raw_seq):
            raise SourceError(f"domain_inputs[{i}] contains negative symbol", code="src.invalid")
        if raw_seq:
            max_sym = max(max_sym, max(raw_seq))
        seqs.append(tuple(raw_seq))

    alphabet_size = (
        _check_int(n_symbols, "n_symbols", min_value=1)
        if n_symbols is not None
        else max(1, max_sym + 1)
    )
    if max_sym >= alphabet_size:
        raise SourceError(
            f"observed symbol {max_sym} >= n_symbols ({alphabet_size})",
            code="src.invalid",
        )

    # Collect all prefixes and suffixes from domain_inputs for Myhill-Nerode state minimization
    prefixes_set: set[tuple[int, ...]] = {()}
    suffixes_set: set[tuple[int, ...]] = {()}
    for seq in seqs:
        for k in range(len(seq) + 1):
            prefixes_set.add(seq[:k])
            suffixes_set.add(seq[k:])

    # Cap suffix basis cleanly while keeping empty suffix and all short suffixes up to max_len
    suffixes = sorted(suffixes_set, key=lambda s: (len(s), s))[:64]
    if () not in suffixes:
        suffixes.insert(0, ())

    cache: dict[tuple[int, ...], int] = {}

    def _query(s: tuple[int, ...]) -> int:
        val = cache.get(s)
        if val is None:
            val = _eval_seq_output(donor, s)
            cache[s] = val
        return val

    # Evaluate domain inputs first to compute lookup table size
    dom_outputs = [_query(s) for s in seqs]
    n_out_classes = max(2, max(dom_outputs) + 1)

    def _signature(pref: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(_query(pref + suf) for suf in suffixes)

    # BFS discovery of reachable Myhill-Nerode equivalence classes from initial prefix ()
    sig_to_state: dict[tuple[int, ...], int] = {}
    state_reps: list[tuple[int, ...]] = []
    init_sig = _signature(())
    sig_to_state[init_sig] = 0
    state_reps.append(())

    queue_idx = 0
    transitions: list[list[int]] = []
    max_states = 256
    while queue_idx < len(state_reps):
        rep = state_reps[queue_idx]
        row: list[int] = []
        for sym in range(alphabet_size):
            nxt_pref = (*rep, sym)
            nxt_sig = _signature(nxt_pref)
            st = sig_to_state.get(nxt_sig)
            if st is None:
                if len(state_reps) >= max_states:
                    raise SourceError(
                        f"finite-state decompilation exceeded {max_states} distinct states",
                        code="src.non_compact",
                    )
                st = len(state_reps)
                sig_to_state[nxt_sig] = st
                state_reps.append(nxt_pref)
            row.append(st)
        transitions.append(row)
        queue_idx += 1

    n_states = len(state_reps)
    state_outputs = [_query(rep) for rep in state_reps]

    state_bits = max(1, math.ceil(math.log2(max(2, n_states))))
    out_bits = max(1, math.ceil(math.log2(n_out_classes)))
    prog_bits = n_states * alphabet_size * state_bits + n_states * out_bits + 8
    table_bits = max(1, len(seqs) * out_bits)

    def _run_dfa(seq: tuple[int, ...]) -> int:
        st = 0
        for sym in seq:
            st = transitions[st][sym]
        return state_outputs[st]

    donor_exact = all(_run_dfa(s) == exp for s, exp in zip(seqs, dom_outputs, strict=True))

    expr = (
        f"DFA(n_states={n_states}, n_symbols={alphabet_size}, "
        f"initial_state=0, transitions={transitions}, state_outputs={state_outputs})"
    )
    params: dict[str, Any] = {
        "initial_state": 0,
        "n_states": n_states,
        "n_symbols": alphabet_size,
        "round_trip_exact": donor_exact,
        "state_outputs": state_outputs,
        "transitions": transitions,
    }
    digest = canonical_digest({"kind": "finite_state_transition", "params": params})
    return SymbolicProgramIR(
        kind="finite_state_transition",
        params=params,
        expression=expr,
        input_domain_size=len(seqs),
        program_description_bits=prog_bits,
        table_bits=table_bits,
        compression_ratio=float(table_bits) / float(prog_bits),
        ir_digest=digest,
        round_trip_exact=donor_exact,
    )


def decompile_to_symbolic_ir(
    donor: Any,
    kind: IRKind,
    domain_inputs: Sequence[Any] = (),
    *,
    modulus_p: int | None = None,
    n_symbols: int | None = None,
    energy_threshold: float = 0.95,
    threshold: float | None = None,
) -> SymbolicProgramIR:
    """Decompile donor weights or behavior into a compact :class:`SymbolicProgramIR`.

    Supports ``kind`` in ``{"mod_add_fourier", "linear_threshold", "finite_state_transition"}``.
    """
    if kind not in _VALID_IR_KINDS:
        raise SourceError(
            f"kind must be one of {sorted(_VALID_IR_KINDS)}, got {kind!r}",
            code="src.invalid",
        )
    if kind == "mod_add_fourier":
        if modulus_p is None:
            raise SourceError(
                "modulus_p is required when kind='mod_add_fourier'",
                code="src.invalid",
            )
        dec = decompile_mod_add_circuit(donor, modulus_p, energy_threshold=energy_threshold)
        p = dec.modulus_p
        bits_p = max(1, math.ceil(math.log2(p)))
        prog_bits = (1 + len(dec.active_freqs)) * max(2, math.ceil(math.log2(p + 1))) + 16
        table_bits = p * p * bits_p
        params: dict[str, Any] = {
            "active_freqs": list(dec.active_freqs),
            "modulus_p": p,
            "round_trip_exact": dec.round_trip_exact,
        }
        expr = f"lambda a, b: (a + b) % {p}  # Fourier active_freqs={list(dec.active_freqs)}"
        digest = canonical_digest({"kind": "mod_add_fourier", "params": params})
        return SymbolicProgramIR(
            kind="mod_add_fourier",
            params=params,
            expression=expr,
            input_domain_size=p * p,
            program_description_bits=prog_bits,
            table_bits=table_bits,
            compression_ratio=float(table_bits) / float(prog_bits),
            ir_digest=digest,
            round_trip_exact=dec.round_trip_exact,
        )

    if (
        isinstance(domain_inputs, str | bytes | torch.Tensor)
        or not isinstance(domain_inputs, Sequence)
        or len(domain_inputs) == 0
    ):
        raise SourceError(
            f"domain_inputs must be a non-empty sequence for kind={kind!r}",
            code="src.invalid",
        )

    if kind == "linear_threshold":
        return _decompile_linear_threshold(donor, domain_inputs, threshold=threshold)

    return _decompile_finite_state(donor, domain_inputs, n_symbols=n_symbols)


def _compile_python_program(ir: SymbolicProgramIR) -> Callable[..., Any]:
    """Build a pure zero-torch Python callable from typed IR parameters (zero eval/exec)."""
    if ir.kind == "mod_add_fourier":
        p = int(ir.params["modulus_p"])

        def _mod_add_py(a: Any, b: Any = None) -> int:
            if b is None:
                if isinstance(a, torch.Tensor):
                    av, bv = int(a[0].item()), int(a[1].item())
                else:
                    av, bv = int(a[0]), int(a[1])
            else:
                av, bv = int(a), int(b)
            return (av + bv) % p

        return _mod_add_py

    if ir.kind == "linear_threshold":
        weights = tuple(float(v) for v in ir.params["weights"])
        bias = float(ir.params["bias"])

        def _lin_thresh_py(x: Any) -> int:
            vals = x.detach().cpu().reshape(-1).tolist() if isinstance(x, torch.Tensor) else list(x)
            if len(vals) != len(weights):
                raise SourceError(
                    f"expected {len(weights)} features, got {len(vals)}",
                    code="src.invalid",
                )
            score = math.fsum(w * float(v) for w, v in zip(weights, vals, strict=True)) + bias
            return 1 if score >= 0.0 else 0

        return _lin_thresh_py

    transitions = tuple(tuple(int(nxt) for nxt in row) for row in ir.params["transitions"])
    state_outputs = tuple(int(v) for v in ir.params["state_outputs"])
    init_state = int(ir.params["initial_state"])
    n_symbols = int(ir.params["n_symbols"])

    def _dfa_py(seq: Any) -> int:
        toks = (
            seq.detach().cpu().reshape(-1).tolist() if isinstance(seq, torch.Tensor) else list(seq)
        )
        st = init_state
        for tok in toks:
            t_i = int(tok)
            if t_i < 0 or t_i >= n_symbols:
                raise SourceError(
                    f"symbol {t_i} out of range [0, {n_symbols - 1}]",
                    code="src.invalid",
                )
            st = transitions[st][t_i]
        return state_outputs[st]

    return _dfa_py


def _compile_torch_module(ir: SymbolicProgramIR) -> tuple[nn.Module, dict[str, Any]]:
    if ir.kind == "mod_add_fourier":
        mod = FourierModAddCircuit(
            int(ir.params["modulus_p"]),
            active_freqs=[int(k) for k in ir.params["active_freqs"]],
            dtype=torch.float64,
        )
        return mod, mod.to_recipe_spec()
    if ir.kind == "linear_threshold":
        mod_lt = LinearThresholdCircuit(
            [float(v) for v in ir.params["weights"]],
            float(ir.params["bias"]),
            dtype=torch.float64,
        )
        return mod_lt, mod_lt.to_recipe_spec()
    mod_dfa = FiniteStateTransitionCircuit(
        [[int(v) for v in row] for row in ir.params["transitions"]],
        [int(v) for v in ir.params["state_outputs"]],
        initial_state=int(ir.params["initial_state"]),
    )
    return mod_dfa, mod_dfa.to_recipe_spec()


def _eval_compiled_scalar(
    program: Callable[..., Any],
    target: RecompileTarget,
    kind: IRKind,
    x: Any,
) -> int:
    if target == "python":
        return int(program(x))
    with torch.no_grad():
        if kind == "mod_add_fourier":
            xt = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.int64)
            assert isinstance(program, FourierModAddCircuit)
            return int(program.predict(xt).reshape(()).item())
        if kind == "linear_threshold":
            xt = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float64)
            return int(program(xt).reshape(()).item())
        xt = x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.int64)
        return int(program(xt).reshape(()).item())


def _extract_ref_scalar(val: Any, kind: IRKind) -> tuple[str, float | int]:
    """Validate and extract a scalar reference output as ``('float', x)`` or ``('label', i)``."""
    if isinstance(val, torch.Tensor):
        t = val.detach().cpu()
        if t.is_complex():
            raise SourceError(
                f"reference_fn returned complex tensor dtype={t.dtype}",
                code="src.invalid",
            )
        if t.is_floating_point() and not bool(torch.isfinite(t).all().item()):
            raise SourceError(
                "reference_fn returned non-finite tensor output",
                code="src.nonfinite",
            )
        if t.numel() == 0:
            raise SourceError("reference_fn returned empty tensor", code="src.invalid")
        if kind == "linear_threshold":
            if t.numel() == 1:
                if t.dtype == torch.bool:
                    return ("label", 1 if bool(t.reshape(()).item()) else 0)
                if t.is_floating_point():
                    return ("float", float(t.reshape(()).item()))
                return ("label", 1 if int(t.reshape(()).item()) > 0 else 0)
            if t.ndim >= 1 and t.shape[-1] == 2 and t.numel() == 2:
                return ("label", int(t.argmax(dim=-1).reshape(-1)[0].item()))
            raise SourceError(
                f"reference_fn returned unsupported tensor shape {tuple(t.shape)}",
                code="src.invalid",
            )
        if t.numel() == 1:
            if t.dtype == torch.bool:
                return ("label", 1 if bool(t.reshape(()).item()) else 0)
            return ("label", int(t.reshape(()).item()))
        return ("label", int(t.argmax(dim=-1).reshape(-1)[0].item()))
    if isinstance(val, complex | np.complexfloating):
        raise SourceError("reference_fn returned complex output", code="src.invalid")
    if isinstance(val, bool | np.bool_):
        return ("label", 1 if bool(val) else 0)
    if isinstance(val, int | np.integer):
        return ("label", (1 if int(val) > 0 else 0) if kind == "linear_threshold" else int(val))
    if isinstance(val, float | np.floating):
        fv = float(val)
        if not math.isfinite(fv):
            raise SourceError("reference_fn returned non-finite output", code="src.nonfinite")
        if kind == "linear_threshold":
            return ("float", fv)
        return ("label", int(fv))
    if kind == "linear_threshold":
        raise SourceError(
            f"reference_fn returned unsupported type {type(val).__name__}",
            code="src.invalid",
        )
    return ("label", int(val))


def recompile_portable(
    ir: SymbolicProgramIR,
    *,
    target: RecompileTarget = "python",
    verify_inputs: Sequence[Any] | None = None,
    reference_fn: Callable[[Any], Any] | None = None,
    held_out_inputs: Sequence[Any] | None = None,
    held_out_reference_fn: Callable[[Any], Any] | None = None,
    exact_domain: FiniteDomain | None = None,
    threshold: float | None = None,
) -> InverseCompileResult:
    """Recompile a :class:`SymbolicProgramIR` into pure portable Python or a compact zero-donor
    PyTorch module with a rebuildable ``arah.recipe`` specification.

    Verifies compactness (``program_description_bits < table_bits``), domain agreement, and
    held-out / length-generalization accuracy when held-out probes are provided.
    """
    if not isinstance(ir, SymbolicProgramIR):
        raise SourceError(
            f"ir must be a SymbolicProgramIR, got {type(ir).__name__}",
            code="src.invalid",
        )
    if target not in _VALID_TARGETS:
        raise SourceError(
            f"target must be one of {sorted(_VALID_TARGETS)}, got {target!r}",
            code="src.invalid",
        )
    if reference_fn is not None and not callable(reference_fn):
        raise SourceError("reference_fn must be callable or None", code="src.invalid")
    if held_out_reference_fn is not None and not callable(held_out_reference_fn):
        raise SourceError("held_out_reference_fn must be callable or None", code="src.invalid")
    if exact_domain is not None and not isinstance(exact_domain, FiniteDomain):
        raise SourceError("exact_domain must be a FiniteDomain or None", code="src.invalid")
    explicit_thresh = None if threshold is None else _check_finite_float(threshold, "threshold")

    recipe_spec: Mapping[str, Any] | None = None
    program: Callable[..., Any]
    if target == "python":
        program = _compile_python_program(ir)
    else:
        mod, raw_spec = _compile_torch_module(ir)
        # Sanity-check canonical JSON serialization of recipe spec
        try:
            canonical_dumps(raw_spec)
        except ArahError as exc:
            raise SourceError(
                f"recipe_spec is not canonical JSON: {exc}", code="src.invalid"
            ) from exc
        program = mod
        recipe_spec = raw_spec

    # Verify on domain inputs, gating exactness & evidence_kind on BOTH donor round-trip exactness
    # and compiled-artifact verification.
    donor_exact = bool(ir.round_trip_exact and ir.params.get("round_trip_exact", True))
    verdict: ContractVerdict | None = None
    exact_on_domain = False
    ev_kind: Literal["exhaustive", "sampled"] = "sampled"

    tensor_inputs: list[torch.Tensor] | None = None
    if verify_inputs is not None:
        if (
            isinstance(verify_inputs, str | bytes | torch.Tensor)
            or not isinstance(verify_inputs, Sequence)
            or len(verify_inputs) == 0
        ):
            raise SourceError("verify_inputs must be a non-empty sequence", code="src.invalid")
        if reference_fn is None:
            raise SourceError(
                "reference_fn is required when verify_inputs is provided",
                code="src.invalid",
            )
        tensor_inputs = []
        for x in verify_inputs:
            if isinstance(x, torch.Tensor):
                tensor_inputs.append(x)
            elif ir.kind == "linear_threshold":
                tensor_inputs.append(torch.tensor(x, dtype=torch.float64))
            else:
                tensor_inputs.append(torch.tensor(x, dtype=torch.int64))

    held_ref: Callable[[Any], Any] | None = None
    if held_out_inputs is not None:
        if (
            isinstance(held_out_inputs, str | bytes | torch.Tensor)
            or not isinstance(held_out_inputs, Sequence)
            or len(held_out_inputs) == 0
        ):
            raise SourceError("held_out_inputs must be a non-empty sequence", code="src.invalid")
        held_ref = held_out_reference_fn if held_out_reference_fn is not None else reference_fn
        if held_ref is None:
            raise SourceError(
                "held_out_reference_fn (or reference_fn) is required when held_out_inputs is set",
                code="src.invalid",
            )

    eff_thresh: float | None = explicit_thresh
    if eff_thresh is None and ir.kind == "linear_threshold" and "threshold" in ir.params:
        eff_thresh = float(ir.params["threshold"])

    raw_verify_outs: list[tuple[str, float | int]] | None = None
    raw_held_outs: list[tuple[str, float | int]] | None = None
    if ir.kind == "linear_threshold" and eff_thresh is None:
        float_vals: list[float] = []
        with torch.no_grad():
            if tensor_inputs is not None and reference_fn is not None:
                raw_verify_outs = [
                    _extract_ref_scalar(reference_fn(x), ir.kind) for x in tensor_inputs
                ]
                float_vals.extend(float(v) for tag, v in raw_verify_outs if tag == "float")
            if held_out_inputs is not None and held_ref is not None:
                raw_held_outs = [_extract_ref_scalar(held_ref(x), ir.kind) for x in held_out_inputs]
                float_vals.extend(float(v) for tag, v in raw_held_outs if tag == "float")
        eff_thresh = 0.0 if any(v < 0.0 or v > 1.0 for v in float_vals) else 0.5

    ref_cutoff = 0.5 if eff_thresh is None else eff_thresh

    def _coerce_ref_int(val: Any) -> int:
        tag, scalar = _extract_ref_scalar(val, ir.kind)
        if tag == "float":
            return 1 if float(scalar) >= ref_cutoff else 0
        return int(scalar)

    if tensor_inputs is not None:
        assert reference_fn is not None
        cached_verify: dict[int, int] | None = None
        if raw_verify_outs is not None:
            cached_verify = {
                id(x): (1 if float(v) >= ref_cutoff else 0) if tag == "float" else int(v)
                for x, (tag, v) in zip(tensor_inputs, raw_verify_outs, strict=True)
            }

        def _model_wrap(x: torch.Tensor) -> torch.Tensor:
            return torch.tensor(
                _eval_compiled_scalar(program, target, ir.kind, x), dtype=torch.int64
            )

        def _ref_wrap(x: torch.Tensor) -> torch.Tensor:
            if cached_verify is not None and id(x) in cached_verify:
                return torch.tensor(cached_verify[id(x)], dtype=torch.int64)
            return torch.tensor(_coerce_ref_int(reference_fn(x)), dtype=torch.int64)

        use_exhaustive = exact_domain is not None
        verdict = check_contract(
            _model_wrap,
            IdentityContract(name=f"recompile_{ir.kind}_{target}", reference=_ref_wrap, exact=True),
            tensor_inputs,
            exact_domain=exact_domain if use_exhaustive else None,
            exhaustive=use_exhaustive,
        )
        exact_on_domain = bool(donor_exact and verdict.passed)
        if use_exhaustive and exact_on_domain and verdict.evidence_kind is EvidenceKind.exhaustive:
            ev_kind = "exhaustive"
    elif ir.kind == "mod_add_fourier":
        p = int(ir.params["modulus_p"])
        all_in = [torch.tensor([a, b], dtype=torch.int64) for a in range(p) for b in range(p)]
        dom = FiniteDomain(
            name=f"Z_{p}xZ_{p}",
            size=p * p,
            domain_digest=FiniteDomain.digest_of(all_in),
        )
        verdict = check_contract(
            lambda x: torch.tensor(
                _eval_compiled_scalar(program, target, ir.kind, x), dtype=torch.int64
            ),
            IdentityContract(
                name=f"recompile_mod_add_p{p}_{target}",
                reference=lambda x: (x[0] + x[1]) % p,
                exact=True,
            ),
            all_in,
            exact_domain=dom,
            exhaustive=True,
        )
        exact_on_domain = bool(donor_exact and verdict.passed)
        if exact_on_domain and verdict.evidence_kind is EvidenceKind.exhaustive:
            ev_kind = "exhaustive"

    # Evaluate held-out / longer-composition accuracy
    held_out_acc = 1.0 if exact_on_domain else 0.0
    if held_out_inputs is not None:
        assert held_ref is not None
        hits = 0
        if raw_held_outs is not None:
            for x, (tag, scalar) in zip(held_out_inputs, raw_held_outs, strict=True):
                pred = _eval_compiled_scalar(program, target, ir.kind, x)
                exp = (1 if float(scalar) >= ref_cutoff else 0) if tag == "float" else int(scalar)
                if pred == exp:
                    hits += 1
        else:
            with torch.no_grad():
                for x in held_out_inputs:
                    pred = _eval_compiled_scalar(program, target, ir.kind, x)
                    exp = _coerce_ref_int(held_ref(x))
                    if pred == exp:
                        hits += 1
        held_out_acc = float(hits) / float(len(held_out_inputs))

    # Ensure construction_to_json import stays referenced for recipe verification utilities
    _ = construction_to_json

    return InverseCompileResult(
        ir=ir,
        target=target,
        callable_program=program,
        source_expression=ir.expression,
        recipe_spec=recipe_spec,
        exact_on_domain=exact_on_domain,
        held_out_accuracy=_canon_zero(held_out_acc),
        compact=ir.compact,
        compression_ratio=ir.compression_ratio,
        evidence_kind=ev_kind,
        verdict=verdict,
    )


# ------------------------------------------------------------------ 5. Exact LQR Control Circuit


def _lqr_scalar_f64(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise SourceError(
            f"{name} must be a finite real number (not bool/complex), got {type(value).__name__}",
            code="src.lqr_invalid",
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise SourceError(
            f"{name} overflows float64, got {value!r}",
            code="src.lqr_invalid",
        ) from exc
    if not math.isfinite(out):
        raise SourceError(
            f"{name} must be finite (no NaN/Inf), got {value!r}",
            code="src.lqr_invalid",
        )
    return _canon_zero(out)


def _lqr_as_2d_f64(value: Any, name: str) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Strictly convert array-like to a finite float64 2D matrix, rejecting bool/complex/NaN."""
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_complex():
            raise SourceError(
                f"{name} must be a real numeric 2D matrix, got dtype={value.dtype}",
                code="src.lqr_invalid",
            )
        if value.ndim != 2 or value.shape[0] == 0 or value.shape[1] == 0:
            raise SourceError(
                f"{name} must be a non-empty 2D matrix, got shape {tuple(value.shape)}",
                code="src.lqr_invalid",
            )
        arr = np.array(value.detach().cpu().to(torch.float64).numpy(), dtype=np.float64, copy=True)
    elif isinstance(value, np.ndarray):
        if (
            value.dtype == np.bool_
            or np.issubdtype(value.dtype, np.complexfloating)
            or not np.issubdtype(value.dtype, np.number)
        ):
            raise SourceError(
                f"{name} must be a real numeric 2D matrix, got dtype={value.dtype}",
                code="src.lqr_invalid",
            )
        if value.ndim != 2 or value.shape[0] == 0 or value.shape[1] == 0:
            raise SourceError(
                f"{name} must be a non-empty 2D matrix, got shape {value.shape}",
                code="src.lqr_invalid",
            )
        arr = np.array(value, dtype=np.float64, copy=True)
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes):
        if len(value) == 0:
            raise SourceError(f"{name} must be a non-empty 2D matrix", code="src.lqr_invalid")
        rows: list[list[float]] = []
        n_cols: int | None = None
        for r_idx, row in enumerate(value):
            if isinstance(row, str | bytes) or not isinstance(row, Sequence):
                raise SourceError(
                    f"{name}[{r_idx}] must be a sequence of finite real numbers",
                    code="src.lqr_invalid",
                )
            if len(row) == 0:
                raise SourceError(f"{name}[{r_idx}] must be non-empty", code="src.lqr_invalid")
            if n_cols is None:
                n_cols = len(row)
            elif len(row) != n_cols:
                raise SourceError(
                    f"{name} must be rectangular: row 0 has len {n_cols}, "
                    f"row {r_idx} has len {len(row)}",
                    code="src.lqr_invalid",
                )
            rows.append(
                [
                    _lqr_scalar_f64(item, f"{name}[{r_idx}][{c_idx}]")
                    for c_idx, item in enumerate(row)
                ]
            )
        arr = np.asarray(rows, dtype=np.float64)
    else:
        raise SourceError(
            f"{name} must be a 2D array-like of finite real numbers, got {type(value).__name__}",
            code="src.lqr_invalid",
        )

    if not bool(np.all(np.isfinite(arr))):
        raise SourceError(
            f"{name} contains non-finite values (NaN or Inf)",
            code="src.lqr_invalid",
        )
    arr = np.where(arr == 0.0, 0.0, arr)
    return arr


def _lqr_as_1d_f64(
    value: Any,
    name: str,
    *,
    expected_len: int | None = None,
    strictly_positive: bool = False,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Strictly convert 1D array-like to a finite float64 vector, rejecting bool/complex/NaN."""
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.is_complex():
            raise SourceError(
                f"{name} must be a real numeric 1D vector, got dtype={value.dtype}",
                code="src.lqr_invalid",
            )
        if value.ndim != 1 or value.shape[0] == 0:
            raise SourceError(
                f"{name} must be a non-empty 1D vector, got shape {tuple(value.shape)}",
                code="src.lqr_invalid",
            )
        arr = np.array(value.detach().cpu().to(torch.float64).numpy(), dtype=np.float64, copy=True)
    elif isinstance(value, np.ndarray):
        if (
            value.dtype == np.bool_
            or np.issubdtype(value.dtype, np.complexfloating)
            or not np.issubdtype(value.dtype, np.number)
        ):
            raise SourceError(
                f"{name} must be a real numeric 1D vector, got dtype={value.dtype}",
                code="src.lqr_invalid",
            )
        if value.ndim != 1 or value.shape[0] == 0:
            raise SourceError(
                f"{name} must be a non-empty 1D vector, got shape {value.shape}",
                code="src.lqr_invalid",
            )
        arr = np.array(value, dtype=np.float64, copy=True)
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes):
        if len(value) == 0:
            raise SourceError(f"{name} must be a non-empty 1D vector", code="src.lqr_invalid")
        arr = np.asarray(
            [_lqr_scalar_f64(item, f"{name}[{i}]") for i, item in enumerate(value)],
            dtype=np.float64,
        )
    else:
        raise SourceError(
            f"{name} must be a 1D sequence/array of finite real numbers, "
            f"got {type(value).__name__}",
            code="src.lqr_invalid",
        )

    if not bool(np.all(np.isfinite(arr))):
        raise SourceError(
            f"{name} contains non-finite values (NaN or Inf)",
            code="src.lqr_invalid",
        )
    if expected_len is not None and int(arr.shape[0]) != expected_len:
        raise SourceError(
            f"{name} must have length {expected_len}, got {int(arr.shape[0])}",
            code="src.lqr_invalid",
        )
    if strictly_positive and bool(np.any(arr <= 0.0)):
        raise SourceError(
            f"{name} entries must be strictly positive (> 0)",
            code="src.lqr_invalid",
        )
    arr = np.where(arr == 0.0, 0.0, arr)
    return arr


def _lqr_parse_u_max(
    u_max: Any, control_dim: int
) -> tuple[np.ndarray[Any, np.dtype[np.float64]] | None, float | tuple[float, ...] | None]:
    if u_max is None:
        return None, None
    if isinstance(u_max, int | float | np.integer | np.floating) and not isinstance(
        u_max, bool | np.bool_
    ):
        val = _lqr_scalar_f64(u_max, "u_max")
        if val <= 0.0:
            raise SourceError(f"u_max must be > 0, got {val!r}", code="src.lqr_invalid")
        return np.full((control_dim,), val, dtype=np.float64), val
    if isinstance(u_max, bool | np.bool_ | complex | np.complexfloating):
        raise SourceError(
            f"u_max must be a positive finite number or 1D vector, got {type(u_max).__name__}",
            code="src.lqr_invalid",
        )
    vec = _lqr_as_1d_f64(u_max, "u_max", expected_len=control_dim, strictly_positive=True)
    return vec, tuple(_canon_zero(float(v)) for v in vec.tolist())


def _safe_fro_norm(mat: np.ndarray[Any, np.dtype[np.float64]]) -> float:
    """Overflow- and underflow-safe Frobenius norm ``||mat||_F``."""
    if mat.size == 0:
        return 0.0
    s = float(np.max(np.abs(mat)))
    if not math.isfinite(s):
        return s
    if s == 0.0:
        return 0.0
    return float(s * float(np.linalg.norm(mat / s, ord="fro")))


def _lqr_validate_symmetric_psd(
    mat: np.ndarray[Any, np.dtype[np.float64]],
    name: str,
    *,
    strictly_pd: bool,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    max_abs = float(np.max(np.abs(mat)))
    with np.errstate(over="ignore", under="ignore"):
        asym = float(np.max(np.abs(mat - mat.T)))
    if not math.isfinite(asym) or (max_abs > 0.0 and asym > 1e-8 * max_abs):
        raise SourceError(
            f"{name} must be symmetric (max |{name} - {name}^T| = {asym:.3e})",
            code="src.lqr_invalid",
        )
    sym = 0.5 * mat + 0.5 * mat.T
    if max_abs == 0.0:
        if strictly_pd:
            raise SourceError(
                f"{name} must be symmetric positive definite (zero matrix)",
                code="src.lqr_invalid",
            )
        n = int(mat.shape[0])
        return sym, np.zeros(n, dtype=np.float64), np.eye(n, dtype=np.float64)

    sym_s = sym / max_abs
    try:
        eigs_s, vecs = np.linalg.eigh(sym_s)
    except np.linalg.LinAlgError as exc:
        raise SourceError(
            f"{name} eigendecomposition failed: {exc}",
            code="src.lqr_invalid",
        ) from exc
    if not bool(np.all(np.isfinite(eigs_s))) or not bool(np.all(np.isfinite(vecs))):
        raise SourceError(
            f"{name} eigendecomposition produced non-finite values",
            code="src.lqr_invalid",
        )
    max_eig_s = float(np.max(np.abs(eigs_s)))
    min_eig_s = float(eigs_s[0])
    with np.errstate(over="ignore", under="ignore"):
        eigs = eigs_s * max_abs
    min_eig = float(eigs[0])
    if strictly_pd:
        if (
            max_eig_s <= 0.0
            or min_eig_s <= 1e-12 * max_eig_s
            or min_eig_s <= 0.0
            or min_eig <= 0.0
            or not bool(np.all(np.isfinite(eigs)))
        ):
            raise SourceError(
                f"{name} must be symmetric positive definite (min eigenvalue = {min_eig:.3e})",
                code="src.lqr_invalid",
            )
        return sym, eigs, vecs
    if min_eig_s < -1e-12 * max_eig_s or float(eigs_s[-1]) <= 0.0:
        raise SourceError(
            f"{name} must be symmetric positive semidefinite (min eigenvalue = {min_eig:.3e})",
            code="src.lqr_invalid",
        )
    if min_eig_s < 0.0:
        eigs_s = np.maximum(eigs_s, 0.0)
        sym_s = (vecs * eigs_s[None, :]) @ vecs.T
        with np.errstate(over="ignore", under="ignore"):
            sym = max_abs * (0.5 * sym_s + 0.5 * sym_s.T)
            eigs = eigs_s * max_abs
    if not bool(np.all(np.isfinite(sym))) or not bool(np.all(np.isfinite(eigs))):
        raise SourceError(
            f"{name} PSD projection overflowed float64",
            code="src.lqr_invalid",
        )
    return sym, eigs, vecs


def _lqr_check_pbh_stabilizable_and_detectable(
    a_mat: np.ndarray[Any, np.dtype[np.float64]],
    b_mat: np.ndarray[Any, np.dtype[np.float64]],
    q_eigs: np.ndarray[Any, np.dtype[np.float64]],
    q_vecs: np.ndarray[Any, np.dtype[np.float64]],
) -> None:
    n = int(a_mat.shape[0])
    eye_n = np.eye(n, dtype=np.complex128)
    try:
        eigvals = np.linalg.eigvals(a_mat)
    except np.linalg.LinAlgError as exc:
        raise SourceError(
            f"eigenvalue computation for A failed: {exc}",
            code="src.lqr_invalid",
        ) from exc
    if not bool(np.all(np.isfinite(eigvals))):
        raise SourceError("eigenvalues of A are non-finite", code="src.lqr_invalid")

    a_abs_max = float(np.max(np.abs(a_mat)))
    if a_abs_max == 0.0:
        a_norm2 = 0.0
    else:
        try:
            a_norm2 = a_abs_max * float(np.linalg.svd(a_mat / a_abs_max, compute_uv=False)[0])
        except np.linalg.LinAlgError as exc:
            raise SourceError(
                f"SVD of A failed during PBH check: {exc}",
                code="src.lqr_invalid",
            ) from exc
        if not math.isfinite(a_norm2):
            raise SourceError("spectral norm of A overflowed float64", code="src.lqr_invalid")

    q_max_eig = float(np.max(q_eigs))
    if q_max_eig > 0.0:
        q_rel = np.maximum(q_eigs / q_max_eig, 0.0)
        q_target_scale = max(1.0, a_norm2)
        q_sqrt = (q_target_scale * np.sqrt(q_rel))[:, None] * q_vecs.T
    else:
        q_sqrt = np.zeros((n, n), dtype=np.float64)

    for lam in eigvals:
        if abs(lam) >= 1.0 - 1e-12:
            # PBH stabilizability test: rank([lam*I - A, B]) == n
            pbh_ctrl = np.hstack([lam * eye_n - a_mat, b_mat.astype(np.complex128)])
            ctrl_max = float(np.max(np.abs(pbh_ctrl)))
            if ctrl_max == 0.0:
                raise SourceError(
                    f"linear system (A, B) is not stabilizable: unstable mode |lambda|="
                    f"{abs(lam):.6g} is uncontrollable (sigma_min=0.000e+00)",
                    code="src.lqr_not_stabilizable",
                )
            try:
                s_ctrl_s = np.linalg.svd(pbh_ctrl / ctrl_max, compute_uv=False)
            except np.linalg.LinAlgError as exc:
                raise SourceError(
                    f"PBH stabilizability SVD failed: {exc}",
                    code="src.lqr_invalid",
                ) from exc
            s_ctrl_min = ctrl_max * float(s_ctrl_s[-1])
            s_ctrl_max = ctrl_max * float(s_ctrl_s[0])
            ctrl_scale = max(1.0, s_ctrl_max)
            if not math.isfinite(s_ctrl_min) or s_ctrl_min <= 1e-10 * ctrl_scale:
                raise SourceError(
                    f"linear system (A, B) is not stabilizable: unstable mode |lambda|="
                    f"{abs(lam):.6g} is uncontrollable (sigma_min={s_ctrl_min:.3e})",
                    code="src.lqr_not_stabilizable",
                )
            # PBH detectability test: rank([lam*I - A; Q^{1/2}]) == n (scale-invariant in Q)
            pbh_obs = np.vstack([lam * eye_n - a_mat, q_sqrt.astype(np.complex128)])
            obs_max = float(np.max(np.abs(pbh_obs)))
            if obs_max == 0.0:
                raise SourceError(
                    f"pair (A, Q^(1/2)) is not detectable: unstable mode |lambda|="
                    f"{abs(lam):.6g} is unobservable in Q so LQR cannot stabilize it",
                    code="src.lqr_not_stabilizable",
                )
            try:
                s_obs_s = np.linalg.svd(pbh_obs / obs_max, compute_uv=False)
            except np.linalg.LinAlgError as exc:
                raise SourceError(
                    f"PBH detectability SVD failed: {exc}",
                    code="src.lqr_invalid",
                ) from exc
            if float(s_obs_s[0]) == 0.0 or float(s_obs_s[-1]) <= 1e-10 * float(s_obs_s[0]):
                raise SourceError(
                    f"pair (A, Q^(1/2)) is not detectable: unstable mode |lambda|="
                    f"{abs(lam):.6g} is unobservable in Q so LQR cannot stabilize it",
                    code="src.lqr_not_stabilizable",
                )


def _solve_discrete_lyapunov_smith(
    a_cl: np.ndarray[Any, np.dtype[np.float64]],
    w_mat: np.ndarray[Any, np.dtype[np.float64]],
    *,
    tol: float = 1e-13,
    max_iter: int = 80,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Solve discrete Lyapunov equation ``X - A_cl^T X A_cl = W`` via Smith doubling."""
    m_cur = np.array(a_cl, dtype=np.float64, copy=True)
    x_cur = 0.5 * w_mat + 0.5 * w_mat.T
    for _ in range(max_iter):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            delta = m_cur.T @ x_cur @ m_cur
            x_next = x_cur + delta
            x_next = 0.5 * x_next + 0.5 * x_next.T
            m_next = m_cur @ m_cur
        if not bool(np.all(np.isfinite(x_next))) or not bool(np.all(np.isfinite(m_next))):
            raise SourceError(
                "discrete Lyapunov Smith doubling overflowed float64",
                code="src.lqr_not_stabilizable",
            )
        diff = _safe_fro_norm(delta)
        x_scale = _safe_fro_norm(x_next)
        m_norm = _safe_fro_norm(m_next)
        x_cur = x_next
        m_cur = m_next
        if (x_scale == 0.0 or diff <= tol * x_scale) and m_norm <= 1e-10:
            break
    return x_cur


def _dare_step_eval(
    a_mat: np.ndarray[Any, np.dtype[np.float64]],
    b_mat: np.ndarray[Any, np.dtype[np.float64]],
    q_mat: np.ndarray[Any, np.dtype[np.float64]],
    r_mat: np.ndarray[Any, np.dtype[np.float64]],
    p_mat: np.ndarray[Any, np.dtype[np.float64]],
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    float,
]:
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        p_sym = 0.5 * p_mat + 0.5 * p_mat.T
        s_mat = r_mat + b_mat.T @ p_sym @ b_mat
        s_mat = 0.5 * s_mat + 0.5 * s_mat.T
        rhs = b_mat.T @ p_sym @ a_mat
    if not bool(np.all(np.isfinite(s_mat))) or not bool(np.all(np.isfinite(rhs))):
        raise SourceError(
            "DARE Riccati gain computation overflowed float64",
            code="src.lqr_invalid",
        )
    try:
        chol = np.linalg.cholesky(s_mat)
        y_tmp = np.linalg.solve(chol, rhs)
        k_mat = np.linalg.solve(chol.T, y_tmp)
    except np.linalg.LinAlgError:
        try:
            k_mat = np.linalg.solve(s_mat, rhs)
        except np.linalg.LinAlgError as exc:
            raise SourceError(
                f"DARE Riccati gain solve failed (singular R + B^T P B): {exc}",
                code="src.lqr_not_stabilizable",
            ) from exc
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        a_cl = a_mat - b_mat @ k_mat
        # Joseph form: Q + K^T R K + A_cl^T P A_cl == Q + A^T P A - A^T P B S^{-1} B^T P A
        p_rhs = q_mat + k_mat.T @ r_mat @ k_mat + a_cl.T @ p_sym @ a_cl
        p_rhs = 0.5 * p_rhs + 0.5 * p_rhs.T
        residual = _safe_fro_norm(p_sym - p_rhs)
    return k_mat, a_cl, p_rhs, residual


def _lyapunov_contraction_factor(
    a_cl: np.ndarray[Any, np.dtype[np.float64]],
    p_mat: np.ndarray[Any, np.dtype[np.float64]],
) -> float:
    """Compute exact contraction ``rho_V = lambda_max(P^{-1/2} A_cl^T P A_cl P^{-1/2})``."""
    p_sym = 0.5 * p_mat + 0.5 * p_mat.T
    p_abs = float(np.max(np.abs(p_sym)))
    if not math.isfinite(p_abs) or p_abs <= 0.0:
        return float("nan")
    try:
        eigs_s, vecs = np.linalg.eigh(p_sym / p_abs)
    except np.linalg.LinAlgError:
        return float("nan")
    if not bool(np.all(np.isfinite(eigs_s))) or float(eigs_s[0]) <= 0.0:
        return float("nan")
    sqrt_e = np.sqrt(eigs_s)
    inv_sqrt_e = 1.0 / sqrt_e
    p_sqrt = (vecs * sqrt_e[None, :]) @ vecs.T
    p_inv_sqrt = (vecs * inv_sqrt_e[None, :]) @ vecs.T
    t_mat = p_sqrt @ a_cl @ p_inv_sqrt
    if not bool(np.all(np.isfinite(t_mat))):
        return float("nan")
    try:
        sigma_max = float(np.linalg.svd(t_mat, compute_uv=False)[0])
    except np.linalg.LinAlgError:
        return float("nan")
    return _canon_zero(sigma_max * sigma_max)


def _solve_dare_sda(
    a_mat: np.ndarray[Any, np.dtype[np.float64]],
    b_mat: np.ndarray[Any, np.dtype[np.float64]],
    q_mat: np.ndarray[Any, np.dtype[np.float64]],
    r_mat: np.ndarray[Any, np.dtype[np.float64]],
    *,
    tol: float,
    max_iter: int,
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
    float,
    int,
]:
    """Solve DARE in float64 using Structure-Preserving Doubling (SDA) + Newton-Kleinman polish."""
    n = int(a_mat.shape[0])
    eye_n = np.eye(n, dtype=np.float64)

    # Compute G = B R^{-1} B^T stably via Cholesky of R > 0
    try:
        l_r = np.linalg.cholesky(r_mat)
        z_mat = np.linalg.solve(l_r, b_mat.T)
    except np.linalg.LinAlgError as exc:
        raise SourceError(
            "R must be strictly positive definite (Cholesky factorization failed)",
            code="src.lqr_invalid",
        ) from exc
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        g_raw = z_mat.T @ z_mat
        g_raw = 0.5 * g_raw + 0.5 * g_raw.T
    g_finite = bool(np.all(np.isfinite(g_raw)))

    h_norm = _safe_fro_norm(q_mat)
    if h_norm == 0.0:
        p_zero = np.zeros((n, n), dtype=np.float64)
        k_zero, a_cl_zero, _, res_zero = _dare_step_eval(a_mat, b_mat, q_mat, r_mat, p_zero)
        return p_zero, k_zero, a_cl_zero, _canon_zero(res_zero), 1

    iters_used = 0
    sda_ok = g_finite
    alpha = 1.0
    h_k = np.array(q_mat, dtype=np.float64, copy=True)

    if sda_ok:
        g_norm = _safe_fro_norm(g_raw)
        # Rescale (Q, R) -> (alpha Q, alpha R) to balance ||G||_F == ||H||_F (K is invariant!)
        if g_norm > 0.0 and math.isfinite(g_norm):
            raw_alpha = math.sqrt(g_norm / h_norm)
            if math.isfinite(raw_alpha) and raw_alpha > 0.0:
                alpha = min(max(raw_alpha, 1e-100), 1e100)

        a_k = np.array(a_mat, dtype=np.float64, copy=True)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            g_k = g_raw / alpha
            h_k = q_mat * alpha
        if not bool(np.all(np.isfinite(g_k))) or not bool(np.all(np.isfinite(h_k))):
            sda_ok = False

        if sda_ok:
            for it in range(1, max_iter + 1):
                iters_used = it
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    w_k = eye_n + g_k @ h_k
                if not bool(np.all(np.isfinite(w_k))):
                    sda_ok = False
                    break
                try:
                    x_k = np.linalg.solve(w_k, a_k)
                    y_k = np.linalg.solve(w_k, g_k)
                except np.linalg.LinAlgError:
                    sda_ok = False
                    break
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    a_next = a_k @ x_k
                    g_next = g_k + a_k @ y_k @ a_k.T
                    g_next = 0.5 * g_next + 0.5 * g_next.T
                    h_next = h_k + a_k.T @ h_k @ x_k
                    h_next = 0.5 * h_next + 0.5 * h_next.T

                if not (
                    bool(np.all(np.isfinite(a_next)))
                    and bool(np.all(np.isfinite(g_next)))
                    and bool(np.all(np.isfinite(h_next)))
                ):
                    sda_ok = False
                    break

                diff = _safe_fro_norm(h_next - h_k)
                scale_h = _safe_fro_norm(h_next)
                a_norm = _safe_fro_norm(a_next)
                a_k, g_k, h_k = a_next, g_next, h_next
                if scale_h > 0.0 and diff <= min(tol, 1e-13) * scale_h and a_norm <= 1e-8:
                    break

    if sda_ok:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            p_cur = (0.5 * h_k + 0.5 * h_k.T) / alpha
        if not bool(np.all(np.isfinite(p_cur))):
            sda_ok = False

    if not sda_ok:
        # Fallback: Joseph-form Riccati value iteration
        p_cur = np.array(q_mat, dtype=np.float64, copy=True)
        for it_fb in range(1, max(max_iter * 20, 2000) + 1):
            iters_used = it_fb
            _, _, p_next, res_fb = _dare_step_eval(a_mat, b_mat, q_mat, r_mat, p_cur)
            if not bool(np.all(np.isfinite(p_next))):
                raise SourceError(
                    "DARE solver diverged (system may be unstabilizable or ill-conditioned)",
                    code="src.lqr_not_stabilizable",
                )
            p_cur = p_next
            p_fb_scale = _safe_fro_norm(p_cur)
            if p_fb_scale > 0.0 and res_fb <= tol * p_fb_scale:
                break

    k_mat, a_cl, _, dare_res = _dare_step_eval(a_mat, b_mat, q_mat, r_mat, p_cur)

    # Exact Newton-Kleinman polishing (at most 5 steps) when A_cl is Schur stable
    p_scale = _safe_fro_norm(p_cur)
    if p_scale > 0.0 and dare_res > min(tol * 0.1, 1e-13) * p_scale:
        for _ in range(5):
            try:
                rho_cl = float(np.max(np.abs(np.linalg.eigvals(a_cl))))
            except np.linalg.LinAlgError:
                break
            if not math.isfinite(rho_cl) or rho_cl >= 1.0 - 1e-12:
                break
            w_nk = q_mat + k_mat.T @ r_mat @ k_mat
            w_nk = 0.5 * w_nk + 0.5 * w_nk.T
            if not bool(np.all(np.isfinite(w_nk))):
                break
            try:
                p_cand = _solve_discrete_lyapunov_smith(a_cl, w_nk, tol=1e-14, max_iter=80)
                k_cand, a_cl_cand, _, res_cand = _dare_step_eval(a_mat, b_mat, q_mat, r_mat, p_cand)
            except (SourceError, np.linalg.LinAlgError):
                break
            if math.isfinite(res_cand) and res_cand <= dare_res:
                p_cur, k_mat, a_cl, dare_res = p_cand, k_cand, a_cl_cand, res_cand
                p_scale = _safe_fro_norm(p_cur)
                if p_scale > 0.0 and dare_res <= min(tol * 0.1, 1e-13) * p_scale:
                    break
            else:
                break

    p_cur = np.where(p_cur == 0.0, 0.0, 0.5 * p_cur + 0.5 * p_cur.T)
    k_mat = np.where(k_mat == 0.0, 0.0, k_mat)
    a_cl = np.where(a_cl == 0.0, 0.0, a_cl)
    return p_cur, k_mat, a_cl, _canon_zero(dare_res), iters_used


class LQRCircuit(nn.Module):
    """Zero-parameter compiled discrete-time LQR linear state-feedback controller.

    Computes ``u = -K (x - x_ref)`` (optionally clamped elementwise to ``[-u_max, +u_max]``)
    with strictly zero learned parameters (``list(circuit.parameters()) == []``).
    """

    K: torch.Tensor
    _x_ref_buf: torch.Tensor | None
    _u_max_buf: torch.Tensor | None

    def __init__(
        self,
        K: Any,
        x_ref: Any = None,
        u_max: Any = None,
        *,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if not isinstance(dtype, torch.dtype) or dtype not in _FLOAT_DTYPES:
            raise SourceError(
                f"dtype must be torch.float32 or torch.float64, got {dtype!r}",
                code="src.lqr_invalid",
            )
        k_np = _lqr_as_2d_f64(K, "K")
        m_dim, n_dim = int(k_np.shape[0]), int(k_np.shape[1])
        self._state_dim = n_dim
        self._control_dim = m_dim
        self._dtype = dtype

        k_t = torch.tensor(k_np, dtype=dtype)
        if not bool(torch.isfinite(k_t).all().item()):
            raise SourceError(
                f"K overflowed to non-finite values when cast to {dtype}",
                code="src.lqr_invalid",
            )
        self.register_buffer("K", k_t)

        if x_ref is not None:
            xref_np = _lqr_as_1d_f64(x_ref, "x_ref", expected_len=n_dim)
            xref_t = torch.tensor(xref_np, dtype=dtype)
            if not bool(torch.isfinite(xref_t).all().item()):
                raise SourceError(
                    f"x_ref overflowed to non-finite values when cast to {dtype}",
                    code="src.lqr_invalid",
                )
            self.register_buffer("_x_ref_buf", xref_t)
        else:
            self.register_buffer("_x_ref_buf", None)

        u_max_np, _ = _lqr_parse_u_max(u_max, m_dim)
        if u_max_np is not None:
            u_max_t = torch.tensor(u_max_np, dtype=dtype)
            if not bool(torch.isfinite(u_max_t).all().item()):
                raise SourceError(
                    f"u_max overflowed to non-finite values when cast to {dtype}",
                    code="src.lqr_invalid",
                )
            if not bool((u_max_t > 0.0).all().item()):
                raise SourceError(
                    f"u_max underflowed to non-positive values when cast to {dtype}",
                    code="src.lqr_invalid",
                )
            self.register_buffer("_u_max_buf", u_max_t)
        else:
            self.register_buffer("_u_max_buf", None)

    @property
    def state_dim(self) -> int:
        return self._state_dim

    @property
    def control_dim(self) -> int:
        return self._control_dim

    @property
    def gain(self) -> torch.Tensor:
        return self.K

    @property
    def x_ref(self) -> torch.Tensor | None:
        return self._x_ref_buf

    @property
    def u_max(self) -> torch.Tensor | None:
        return self._u_max_buf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute feedback ``u = -K (x - x_ref)``, optionally clamped to ``[-u_max, u_max]``."""
        xt = _check_float_tensor(x, "x", min_ndim=1, last_dim=self._state_dim)
        out_dtype = xt.dtype
        work_dtype = torch.float64 if self._dtype == torch.float64 else out_dtype
        xw = xt.to(dtype=work_dtype)
        if self._x_ref_buf is not None:
            xw = xw - self._x_ref_buf.to(dtype=work_dtype, device=xw.device)
        k_w = self.K.to(dtype=work_dtype, device=xw.device)
        u = -torch.matmul(xw, k_w.transpose(-1, -2))
        if self._u_max_buf is not None:
            um = self._u_max_buf.to(dtype=work_dtype, device=u.device)
            u = torch.clamp(u, min=-um, max=um)
        out = u.to(dtype=out_dtype)
        if not bool(torch.isfinite(out).all().item()):
            raise SourceError(
                "LQRCircuit.forward produced non-finite control output",
                code="src.nonfinite",
            )
        return out

    def step(
        self,
        x: torch.Tensor,
        A: Any,
        B: Any,
        disturbance: Any = None,
    ) -> torch.Tensor:
        """Advance discrete-time linear dynamics ``x_{t+1} = A x_t + B u_t + w_t`` by one step."""
        xt = _check_float_tensor(x, "x", min_ndim=1, last_dim=self._state_dim)
        a_np = _lqr_as_2d_f64(A, "A")
        b_np = _lqr_as_2d_f64(B, "B")
        if a_np.shape != (self._state_dim, self._state_dim):
            raise SourceError(
                f"A must have shape {(self._state_dim, self._state_dim)}, got {a_np.shape}",
                code="src.lqr_invalid",
            )
        if b_np.shape != (self._state_dim, self._control_dim):
            raise SourceError(
                f"B must have shape {(self._state_dim, self._control_dim)}, got {b_np.shape}",
                code="src.lqr_invalid",
            )
        out_dtype = xt.dtype
        work_dtype = torch.float64 if self._dtype == torch.float64 else out_dtype
        u = self.forward(xt).to(dtype=work_dtype)
        xw = xt.to(dtype=work_dtype)
        a_t = torch.tensor(a_np, dtype=work_dtype, device=xt.device)
        b_t = torch.tensor(b_np, dtype=work_dtype, device=xt.device)
        x_next = torch.matmul(xw, a_t.transpose(-1, -2)) + torch.matmul(u, b_t.transpose(-1, -2))
        if disturbance is not None:
            if isinstance(disturbance, torch.Tensor):
                w_raw = _check_float_tensor(disturbance, "disturbance", min_ndim=1)
                w_t = w_raw.to(dtype=work_dtype, device=xt.device)
            elif isinstance(disturbance, np.ndarray):
                if (
                    disturbance.dtype == np.bool_
                    or np.issubdtype(disturbance.dtype, np.complexfloating)
                    or not np.issubdtype(disturbance.dtype, np.number)
                    or disturbance.ndim < 1
                    or disturbance.size == 0
                    or int(disturbance.shape[-1]) != self._state_dim
                    or not bool(np.all(np.isfinite(disturbance)))
                ):
                    raise SourceError(
                        f"disturbance must be a non-empty finite real array with last dim == "
                        f"{self._state_dim}",
                        code="src.lqr_invalid",
                    )
                w_t = torch.tensor(
                    np.asarray(disturbance, dtype=np.float64), dtype=work_dtype, device=xt.device
                )
            elif isinstance(disturbance, Sequence) and not isinstance(disturbance, str | bytes):
                if len(disturbance) == 0:
                    raise SourceError("disturbance must be non-empty", code="src.lqr_invalid")
                first_elem = disturbance[0]
                if isinstance(first_elem, Sequence) and not isinstance(first_elem, str | bytes):
                    w_np = _lqr_as_2d_f64(disturbance, "disturbance")
                    if int(w_np.shape[-1]) != self._state_dim:
                        raise SourceError(
                            f"disturbance last dim ({w_np.shape[-1]}) must match state_dim "
                            f"({self._state_dim})",
                            code="src.lqr_invalid",
                        )
                else:
                    w_np = _lqr_as_1d_f64(disturbance, "disturbance", expected_len=self._state_dim)
                w_t = torch.tensor(w_np, dtype=work_dtype, device=xt.device)
            else:
                raise SourceError(
                    f"disturbance must be a tensor, array, or sequence, "
                    f"got {type(disturbance).__name__}",
                    code="src.lqr_invalid",
                )
            if not bool(torch.isfinite(w_t).all().item()):
                raise SourceError(
                    f"disturbance overflowed to non-finite values when cast to {work_dtype}",
                    code="src.lqr_invalid",
                )
            if int(w_t.shape[-1]) != self._state_dim:
                raise SourceError(
                    f"disturbance last dim ({w_t.shape[-1]}) must match state_dim "
                    f"({self._state_dim})",
                    code="src.lqr_invalid",
                )
            if w_t.ndim > x_next.ndim:
                raise SourceError(
                    f"disturbance ndim ({w_t.ndim}) cannot exceed state x ndim ({x_next.ndim})",
                    code="src.lqr_invalid",
                )
            aligned_x_dims = x_next.shape[x_next.ndim - w_t.ndim :]
            for x_dim, w_dim in zip(aligned_x_dims[:-1], w_t.shape[:-1], strict=True):
                if w_dim != x_dim and w_dim != 1:
                    raise SourceError(
                        f"disturbance shape {tuple(w_t.shape)} cannot broadcast to "
                        f"{tuple(x_next.shape)} without expanding state batch dimensions",
                        code="src.lqr_invalid",
                    )
            x_next = x_next + w_t
        out = x_next.to(dtype=out_dtype)
        if not bool(torch.isfinite(out).all().item()):
            raise SourceError(
                "LQRCircuit.step produced non-finite next state",
                code="src.nonfinite",
            )
        return out


@dataclass(frozen=True)
class LQRCompileResult:
    """Exact compiled discrete-time LQR solution and closed-loop stability certificate."""

    circuit: LQRCircuit
    K: np.ndarray[Any, np.dtype[np.float64]]
    P: np.ndarray[Any, np.dtype[np.float64]]
    A_cl: np.ndarray[Any, np.dtype[np.float64]]
    lyapunov_P: np.ndarray[Any, np.dtype[np.float64]]
    spectral_radius: float
    contraction_factor: float
    dare_residual: float
    dare_iterations: int
    state_dim: int
    control_dim: int
    x_ref: tuple[float, ...] | None
    u_max: float | tuple[float, ...] | None
    is_schur_stable: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "A_cl": [[_canon_zero(float(v)) for v in row] for row in self.A_cl.tolist()],
            "K": [[_canon_zero(float(v)) for v in row] for row in self.K.tolist()],
            "P": [[_canon_zero(float(v)) for v in row] for row in self.P.tolist()],
            "contraction_factor": _canon_zero(self.contraction_factor),
            "control_dim": self.control_dim,
            "dare_iterations": self.dare_iterations,
            "dare_residual": _canon_zero(self.dare_residual),
            "is_schur_stable": self.is_schur_stable,
            "lyapunov_P": [
                [_canon_zero(float(v)) for v in row] for row in self.lyapunov_P.tolist()
            ],
            "spectral_radius": _canon_zero(self.spectral_radius),
            "state_dim": self.state_dim,
            "u_max": (
                None
                if self.u_max is None
                else (
                    list(self.u_max) if isinstance(self.u_max, tuple) else _canon_zero(self.u_max)
                )
            ),
            "x_ref": None if self.x_ref is None else list(self.x_ref),
        }


def compile_lqr_circuit(
    A: Any,
    B: Any,
    Q: Any,
    R: Any,
    *,
    x_ref: Any = None,
    u_max: Any = None,
    tol: float = 1e-10,
    max_iter: int = 100,
    dtype: torch.dtype = torch.float64,
) -> LQRCompileResult:
    """Compile an exact zero-training discrete-time LQR feedback circuit from ``(A, B, Q, R)``.

    Solves the Discrete Algebraic Riccati Equation (DARE)

    ``P = Q + A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A``

    in float64 via pure-NumPy Structure-Preserving Doubling (SDA) with Newton-Kleinman
    polishing, certifies DARE residual ``<= tol`` and closed-loop Schur stability
    ``rho(A - B K) < 1``, computes the exact single-step Lyapunov contraction factor
    ``rho_V = lambda_max(P^{-1/2} A_cl^T P A_cl P^{-1/2}) < 1``, and returns a runnable
    zero-parameter :class:`LQRCircuit` module wrapped in :class:`LQRCompileResult`.
    """
    a_mat = _lqr_as_2d_f64(A, "A")
    b_mat = _lqr_as_2d_f64(B, "B")
    q_raw = _lqr_as_2d_f64(Q, "Q")
    r_raw = _lqr_as_2d_f64(R, "R")

    n = int(a_mat.shape[0])
    if int(a_mat.shape[1]) != n:
        raise SourceError(
            f"A must be square (n, n), got shape {a_mat.shape}", code="src.lqr_invalid"
        )
    if int(b_mat.shape[0]) != n:
        raise SourceError(
            f"B rows ({b_mat.shape[0]}) must match A state_dim ({n})",
            code="src.lqr_invalid",
        )
    m = int(b_mat.shape[1])
    if q_raw.shape != (n, n):
        raise SourceError(f"Q must have shape {(n, n)}, got {q_raw.shape}", code="src.lqr_invalid")
    if r_raw.shape != (m, m):
        raise SourceError(f"R must have shape {(m, m)}, got {r_raw.shape}", code="src.lqr_invalid")

    tol_f = _lqr_scalar_f64(tol, "tol")
    if tol_f <= 0.0:
        raise SourceError(f"tol must be > 0, got {tol_f!r}", code="src.lqr_invalid")
    if isinstance(max_iter, bool | np.bool_) or not isinstance(max_iter, int | np.integer):
        raise SourceError(
            f"max_iter must be a positive int, got {type(max_iter).__name__}",
            code="src.lqr_invalid",
        )
    max_it = int(max_iter)
    if max_it < 1:
        raise SourceError(f"max_iter must be >= 1, got {max_it}", code="src.lqr_invalid")
    if not isinstance(dtype, torch.dtype) or dtype not in _FLOAT_DTYPES:
        raise SourceError(
            f"dtype must be torch.float32 or torch.float64, got {dtype!r}",
            code="src.lqr_invalid",
        )

    xref_tuple: tuple[float, ...] | None = None
    xref_np: np.ndarray[Any, np.dtype[np.float64]] | None = None
    if x_ref is not None:
        xref_np = _lqr_as_1d_f64(x_ref, "x_ref", expected_len=n)
        xref_tuple = tuple(_canon_zero(float(v)) for v in xref_np.tolist())
    u_max_np, u_max_val = _lqr_parse_u_max(u_max, m)

    q_mat, q_eigs, q_vecs = _lqr_validate_symmetric_psd(q_raw, "Q", strictly_pd=False)
    r_mat, _, _ = _lqr_validate_symmetric_psd(r_raw, "R", strictly_pd=True)

    _lqr_check_pbh_stabilizable_and_detectable(a_mat, b_mat, q_eigs, q_vecs)

    qr_scale = max(float(np.max(np.abs(q_mat))), float(np.max(np.abs(r_mat))))
    q_scaled = q_mat / qr_scale
    r_scaled = r_mat / qr_scale

    p_scaled, k_mat, a_cl, dare_res_scaled, dare_iters = _solve_dare_sda(
        a_mat, b_mat, q_scaled, r_scaled, tol=tol_f, max_iter=max_it
    )

    p_s_scale = _safe_fro_norm(p_scaled)
    if not math.isfinite(p_s_scale):
        raise SourceError(
            "DARE solver produced non-finite solution norm",
            code="src.lqr_invalid",
        )
    if (
        not math.isfinite(dare_res_scaled)
        or (p_s_scale > 0.0 and (dare_res_scaled / p_s_scale) > tol_f)
        or (p_s_scale == 0.0 and dare_res_scaled > tol_f)
    ):
        raise SourceError(
            f"DARE solver did not meet residual tolerance {tol_f:.3e} "
            f"(got scaled residual={dare_res_scaled:.3e}, ||P_scaled||_F={p_s_scale:.3e})",
            code="src.lqr_not_stabilizable",
        )

    with np.errstate(over="ignore", under="ignore"):
        p_mat = p_scaled * qr_scale
        p_mat = np.where(p_mat == 0.0, 0.0, 0.5 * p_mat + 0.5 * p_mat.T)
    if not bool(np.all(np.isfinite(p_mat))):
        raise SourceError(
            "DARE solution P overflowed float64 after rescaling",
            code="src.lqr_invalid",
        )
    p_scale = _safe_fro_norm(p_mat)
    if not math.isfinite(p_scale):
        raise SourceError(
            "DARE solution norm ||P||_F overflowed float64 after rescaling",
            code="src.lqr_invalid",
        )
    if p_s_scale > 0.0 and p_scale == 0.0:
        raise SourceError(
            "DARE solution P underflowed to zero after rescaling",
            code="src.lqr_invalid",
        )
    with np.errstate(over="ignore", under="ignore"):
        dare_res = _canon_zero(dare_res_scaled * qr_scale)
    if not math.isfinite(dare_res):
        raise SourceError(
            "DARE residual overflowed float64 after rescaling",
            code="src.lqr_invalid",
        )
    if (p_scale > 0.0 and (dare_res / p_scale) > tol_f) or (p_scale == 0.0 and dare_res > tol_f):
        raise SourceError(
            f"DARE solver did not meet residual tolerance {tol_f:.3e} "
            f"(got residual={dare_res:.3e}, ||P||_F={p_scale:.3e})",
            code="src.lqr_not_stabilizable",
        )

    try:
        cl_eigs = np.linalg.eigvals(a_cl)
    except np.linalg.LinAlgError as exc:
        raise SourceError(
            f"closed-loop eigenvalue computation failed: {exc}",
            code="src.lqr_invalid",
        ) from exc
    spectral_radius = _canon_zero(float(np.max(np.abs(cl_eigs))))
    if not math.isfinite(spectral_radius) or spectral_radius >= 1.0 - 1e-12:
        raise SourceError(
            f"closed-loop matrix A - B K is not Schur stable "
            f"(spectral radius = {spectral_radius:.6g})",
            code="src.lqr_not_stabilizable",
        )

    # Certify strictly positive definite Lyapunov matrix P > 0 with rho_V < 1 (pure relative scale)
    p_abs_max = float(np.max(np.abs(p_mat)))
    if p_abs_max > 0.0:
        try:
            p_eigs_s = np.linalg.eigvalsh(p_mat / p_abs_max)
        except np.linalg.LinAlgError as exc:
            raise SourceError(
                f"Lyapunov matrix eigendecomposition failed: {exc}",
                code="src.lqr_invalid",
            ) from exc
        p_max_eig_s = float(p_eigs_s[-1])
        p_min_eig_s = float(p_eigs_s[0])
        p_is_pd = (
            p_max_eig_s > 0.0
            and p_min_eig_s > 1e-12 * p_max_eig_s
            and (p_min_eig_s * p_abs_max) > 0.0
        )
    else:
        p_is_pd = False
    if p_is_pd:
        rho_v = _lyapunov_contraction_factor(a_cl, p_mat)
        if math.isfinite(rho_v) and rho_v < 1.0 - 1e-12:
            lyap_p = p_mat
            contraction = rho_v
        else:
            lyap_p = _solve_discrete_lyapunov_smith(a_cl, np.eye(n, dtype=np.float64))
            contraction = _lyapunov_contraction_factor(a_cl, lyap_p)
    else:
        lyap_p = _solve_discrete_lyapunov_smith(a_cl, np.eye(n, dtype=np.float64))
        contraction = _lyapunov_contraction_factor(a_cl, lyap_p)

    if not math.isfinite(contraction) or contraction >= 1.0 - 1e-12:
        raise SourceError(
            f"failed to certify strict discrete Lyapunov contraction (rho_V={contraction:.6g})",
            code="src.lqr_not_stabilizable",
        )

    circuit = LQRCircuit(k_mat, x_ref=xref_np, u_max=u_max_np, dtype=dtype)

    k_ro = np.array(k_mat, dtype=np.float64, copy=True)
    p_ro = np.array(p_mat, dtype=np.float64, copy=True)
    acl_ro = np.array(a_cl, dtype=np.float64, copy=True)
    lyap_ro = np.array(lyap_p, dtype=np.float64, copy=True)
    k_ro.setflags(write=False)
    p_ro.setflags(write=False)
    acl_ro.setflags(write=False)
    lyap_ro.setflags(write=False)

    return LQRCompileResult(
        circuit=circuit,
        K=k_ro,
        P=p_ro,
        A_cl=acl_ro,
        lyapunov_P=lyap_ro,
        spectral_radius=spectral_radius,
        contraction_factor=contraction,
        dare_residual=dare_res,
        dare_iterations=dare_iters,
        state_dim=n,
        control_dim=m,
        x_ref=xref_tuple,
        u_max=u_max_val,
        is_schur_stable=True,
    )
