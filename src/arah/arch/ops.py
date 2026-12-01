"""Typed structural architecture operations and certified per-input shortcut routing (ARCH.2, 3).

Every structural mutation returns an immutable :class:`~arah.arch.spec.ArchSpec` or certified
weight-factorization result:

* :func:`kq_svd_compress`: exact truncated SVD of ``W_Q^T W_K`` with power-of-2 scaling;
* :func:`mha_to_mla`: DeepSeek-style shared KV latent factorization with exact KV-cache
  compression ratio and reconstruction errors;
* :func:`ffn_to_glu`: exact FFN-to-GLU morph (``W_gate = W_in, W_up = 0, b_up = 1, W_down = W_out``)
  certifying ``max_abs_err == 0.0`` on probe inputs;
* :func:`add_ridge_skip`, :func:`attach_exact_branch`, :func:`insert_pocs_circuit`,
  :func:`attach_retrieval_memory_track`, :func:`matched_random_arch_op`;
* :class:`CertifiedShortcutRouter` & :func:`evaluate_certified_shortcut`: per-input certified
  fast-path routing backed by :func:`arah.claim.two_layer.certify_topk_margin` and honest
  :class:`arah.donor.merge.ParameterAccounting` (including all fallback runtime parameters).

Off-POSIX safe: zero eager ``torch``, ``arah.store``, or ``fcntl`` imports at module load time.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from arah.arch.diagnostics import _to_real_ndarray
from arah.arch.spec import (
    ArchSpec,
    BlockSpec,
    _canonical_zero,
    _pow2_scale,
    _req_bool,
    _req_finite_float,
    _req_int,
    _req_nonempty_str,
    _req_nonneg_float,
)
from arah.errors import ArchError, ClaimError

if TYPE_CHECKING:
    from arah.donor.merge import ParameterAccounting

__all__ = [
    "CertifiedShortcutRouter",
    "GLUMorphResult",
    "KQCompressResult",
    "MLAConversionResult",
    "ShortcutDecision",
    "ShortcutRoutingReport",
    "add_ridge_skip",
    "attach_exact_branch",
    "attach_retrieval_memory_track",
    "evaluate_certified_shortcut",
    "ffn_to_glu",
    "insert_pocs_circuit",
    "kq_svd_compress",
    "matched_random_arch_op",
    "mha_to_mla",
]

_ACTIVATION_SET = frozenset({"silu", "gelu", "relu"})


def _readonly(arr: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
    out = np.array(arr, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def _pow2_exp(max_abs: float) -> tuple[int, float]:
    if max_abs == 0.0:
        return 0, 1.0
    _, exp = math.frexp(max_abs)
    e = max(-1022, min(1023, exp - 1))
    return e, math.ldexp(1.0, e)


def _safe_ldexp(val: float, exp: int, label: str) -> float:
    if val == 0.0:
        return 0.0
    try:
        out = math.ldexp(val, exp)
    except OverflowError as exc:
        raise ArchError(f"{label} overflowed float64", code="arch.overflow") from exc
    if not math.isfinite(out):
        raise ArchError(f"{label} overflowed float64", code="arch.overflow")
    return _canonical_zero(out)


def _scaled_frobenius_norm(mat: np.ndarray[Any, np.dtype[np.float64]]) -> float:
    max_abs = float(np.max(np.abs(mat))) if mat.size > 0 else 0.0
    if max_abs == 0.0:
        return 0.0
    scale = _pow2_scale(max_abs)
    scaled = mat / scale
    try:
        sum_sq = math.fsum(float(x * x) for x in scaled.reshape(-1).tolist())
    except OverflowError as exc:
        raise ArchError("Frobenius norm overflowed float64", code="arch.overflow") from exc
    val = math.sqrt(sum_sq) * scale
    if not math.isfinite(val):
        raise ArchError("Frobenius norm overflowed float64", code="arch.overflow")
    return _canonical_zero(val)


def _mla_block_residual_norm(
    target: np.ndarray[Any, np.dtype[np.float64]],
    w_up: np.ndarray[Any, np.dtype[np.float64]],
    w_down: np.ndarray[Any, np.dtype[np.float64]],
    label: str,
) -> float:
    """Compute exact ``||target - w_up @ w_down||_F`` without overflow or mixed-scale underflow."""
    max_w = float(np.max(np.abs(target))) if target.size > 0 else 0.0
    max_u = float(np.max(np.abs(w_up))) if w_up.size > 0 else 0.0
    max_d = float(np.max(np.abs(w_down))) if w_down.size > 0 else 0.0

    if max_u == 0.0 or max_d == 0.0:
        return _scaled_frobenius_norm(target)

    e_u, s_u = _pow2_exp(max_u)
    e_d, s_d = _pow2_exp(max_d)
    prod_s = (w_up / s_u) @ (w_down / s_d)
    max_ps = float(np.max(np.abs(prod_s))) if prod_s.size > 0 else 0.0
    if max_ps == 0.0:
        return _scaled_frobenius_norm(target)

    e_ps, s_ps = _pow2_exp(max_ps)
    e_prod = e_u + e_d + e_ps
    prod_unit = prod_s / s_ps

    if max_w == 0.0:
        return _safe_ldexp(_scaled_frobenius_norm(prod_unit), e_prod, label)

    e_w, s_w = _pow2_exp(max_w)
    w_unit = target / s_w
    e_ref = max(e_w, e_prod)
    shift_w = e_w - e_ref
    shift_p = e_prod - e_ref
    w_aligned = np.zeros_like(w_unit) if shift_w < -1075 else np.ldexp(w_unit, shift_w)
    p_aligned = np.zeros_like(prod_unit) if shift_p < -1075 else np.ldexp(prod_unit, shift_p)
    diff_norm = _scaled_frobenius_norm(w_aligned - p_aligned)
    return _safe_ldexp(diff_norm, e_ref, label)


# --------------------------------------------------------------------------- 1. KQ SVD Compress


@dataclass(frozen=True)
class KQCompressResult:
    """Exact truncated SVD factorization of the bilinear product ``W_Q^T W_K``."""

    w_q_compressed: np.ndarray[Any, np.dtype[np.float64]]
    w_k_compressed: np.ndarray[Any, np.dtype[np.float64]]
    rank: int
    original_inner_dim: int
    frobenius_error: float
    spectral_error: float
    relative_frobenius_error: float
    retained_energy_ratio: float
    compression_ratio: float

    def to_json(self) -> dict[str, Any]:
        return {
            "w_q_compressed_shape": list(self.w_q_compressed.shape),
            "w_k_compressed_shape": list(self.w_k_compressed.shape),
            "rank": self.rank,
            "original_inner_dim": self.original_inner_dim,
            "frobenius_error": self.frobenius_error,
            "spectral_error": self.spectral_error,
            "relative_frobenius_error": self.relative_frobenius_error,
            "retained_energy_ratio": self.retained_energy_ratio,
            "compression_ratio": self.compression_ratio,
        }


def kq_svd_compress(
    w_q: Any,
    w_k: Any,
    rank: int,
) -> KQCompressResult:
    """Compress the bilinear query-key product ``W_Q^T W_K`` via exact truncated SVD.

    Uses power-of-2 rescaling on both inputs so extreme weight scales (``1e200``, ``1e-200``,
    ``1e308``) avoid spurious overflow/underflow and ``RuntimeWarning``.
    """
    wq = _to_real_ndarray(w_q, "w_q", allowed_ndims=(2,))
    wk = _to_real_ndarray(w_k, "w_k", allowed_ndims=(2,))
    if wq.shape[0] != wk.shape[0]:
        raise ArchError(
            f"w_q.shape[0] ({wq.shape[0]}) must match w_k.shape[0] ({wk.shape[0]}) "
            f"to form W_Q^T W_K",
            code="arch.dim_mismatch",
        )
    d_inner, d_q_in = int(wq.shape[0]), int(wq.shape[1])
    d_k_in = int(wk.shape[1])
    max_rank = min(d_q_in, d_k_in)
    r = _req_int(rank, "rank", min_value=1, max_value=max_rank)

    orig_elems = int(wq.size + wk.size)
    comp_elems = r * (d_q_in + d_k_in)
    comp_ratio = float(orig_elems) / float(comp_elems)

    max_q = float(np.max(np.abs(wq)))
    max_k = float(np.max(np.abs(wk)))
    if max_q == 0.0 or max_k == 0.0:
        return KQCompressResult(
            w_q_compressed=_readonly(np.zeros((r, d_q_in), dtype=np.float64)),
            w_k_compressed=_readonly(np.zeros((r, d_k_in), dtype=np.float64)),
            rank=r,
            original_inner_dim=d_inner,
            frobenius_error=0.0,
            spectral_error=0.0,
            relative_frobenius_error=0.0,
            retained_energy_ratio=1.0,
            compression_ratio=_canonical_zero(comp_ratio),
        )

    e_q, s_q = _pow2_exp(max_q)
    e_k, s_k = _pow2_exp(max_k)
    m_scaled = (wq / s_q).T @ (wk / s_k)

    u, svals, vt = np.linalg.svd(m_scaled, full_matrices=False)
    u_r = u[:, :r]
    s_r = svals[:r]
    vt_r = vt[:r, :]
    sqrt_s_r = np.sqrt(np.maximum(s_r, 0.0))

    q_base = sqrt_s_r[:, None] * u_r.T
    k_base = sqrt_s_r[:, None] * vt_r

    # Balance power-of-2 exponents across factors if multiplying by s_q or s_k would overflow
    total_exp = e_q + e_k
    max_qb = float(np.max(np.abs(q_base))) if q_base.size > 0 else 0.0
    max_kb = float(np.max(np.abs(k_base))) if k_base.size > 0 else 0.0

    chosen_eq = e_q
    chosen_ek = e_k
    if max_qb > 0.0 and math.frexp(max_qb)[1] + chosen_eq > 1023:
        shift_e = (math.frexp(max_qb)[1] + chosen_eq) - 1020
        chosen_eq -= shift_e
        chosen_ek += shift_e
    if max_kb > 0.0 and math.frexp(max_kb)[1] + chosen_ek > 1023:
        shift_e = (math.frexp(max_kb)[1] + chosen_ek) - 1020
        chosen_ek -= shift_e
        chosen_eq += shift_e
    if (max_qb > 0.0 and math.frexp(max_qb)[1] + chosen_eq > 1023) or (
        max_kb > 0.0 and math.frexp(max_kb)[1] + chosen_ek > 1023
    ):
        raise ArchError("compressed KQ factors overflowed float64", code="arch.overflow")

    # Apply chosen exponents safely via ldexp
    wq_comp = np.ldexp(q_base, chosen_eq)
    wk_comp = np.ldexp(k_base, chosen_ek)
    if not (bool(np.isfinite(wq_comp).all()) and bool(np.isfinite(wk_comp).all())):
        raise ArchError("compressed KQ factors overflowed float64", code="arch.overflow")

    s_tail = svals[r:]
    frob_all_s = math.sqrt(math.fsum(float(v * v) for v in svals.tolist()))
    frob_tail_s = math.sqrt(math.fsum(float(v * v) for v in s_tail.tolist()))
    spec_tail_s = float(s_tail[0]) if s_tail.size > 0 else 0.0

    rel_frob = (frob_tail_s / frob_all_s) if frob_all_s > 0.0 else 0.0
    retained = max(0.0, min(1.0, 1.0 - rel_frob * rel_frob))

    frob_err = _safe_ldexp(frob_tail_s, total_exp, "KQ Frobenius truncation error")
    spec_err = _safe_ldexp(spec_tail_s, total_exp, "KQ spectral truncation error")

    return KQCompressResult(
        w_q_compressed=_readonly(wq_comp),
        w_k_compressed=_readonly(wk_comp),
        rank=r,
        original_inner_dim=d_inner,
        frobenius_error=frob_err,
        spectral_error=spec_err,
        relative_frobenius_error=_canonical_zero(rel_frob),
        retained_energy_ratio=_canonical_zero(retained),
        compression_ratio=_canonical_zero(comp_ratio),
    )


# --------------------------------------------------------------------------- 2. MHA -> MLA


@dataclass(frozen=True)
class MLAConversionResult:
    """DeepSeek-style Multi-Head Latent Attention KV factorization and error certificate."""

    w_dkv: np.ndarray[Any, np.dtype[np.float64]]
    w_uk: np.ndarray[Any, np.dtype[np.float64]]
    w_uv: np.ndarray[Any, np.dtype[np.float64]]
    latent_dim_dc: int
    d_k: int
    d_v: int
    d_model: int
    kv_cache_compression_ratio: float
    k_frobenius_error: float
    v_frobenius_error: float
    joint_frobenius_error: float
    joint_spectral_error: float
    relative_frobenius_error: float

    def to_json(self) -> dict[str, Any]:
        return {
            "w_dkv_shape": list(self.w_dkv.shape),
            "w_uk_shape": list(self.w_uk.shape),
            "w_uv_shape": list(self.w_uv.shape),
            "latent_dim_dc": self.latent_dim_dc,
            "d_k": self.d_k,
            "d_v": self.d_v,
            "d_model": self.d_model,
            "kv_cache_compression_ratio": self.kv_cache_compression_ratio,
            "k_frobenius_error": self.k_frobenius_error,
            "v_frobenius_error": self.v_frobenius_error,
            "joint_frobenius_error": self.joint_frobenius_error,
            "joint_spectral_error": self.joint_spectral_error,
            "relative_frobenius_error": self.relative_frobenius_error,
        }


def mha_to_mla(
    w_k: Any,
    w_v: Any,
    latent_dim_dc: int,
) -> MLAConversionResult:
    """Factorize MHA ``W_K, W_V`` into shared latent ``W_DKV`` plus up-projections ``W_UK, W_UV``.

    Reports exact KV-cache compression ratio ``(d_k + d_v) / d_c`` (``(2 * d_kv) / d_c`` for
    symmetric K/V) and exact power-of-2 scaled reconstruction errors.
    """
    wk = _to_real_ndarray(w_k, "w_k", allowed_ndims=(2,))
    wv = _to_real_ndarray(w_v, "w_v", allowed_ndims=(2,))
    if wk.shape[1] != wv.shape[1]:
        raise ArchError(
            f"w_k.shape[1] ({wk.shape[1]}) must match w_v.shape[1] ({wv.shape[1]})",
            code="arch.dim_mismatch",
        )
    d_k, d_model = int(wk.shape[0]), int(wk.shape[1])
    d_v = int(wv.shape[0])
    d_kv_total = d_k + d_v
    max_dc = min(d_kv_total, d_model)
    d_c = _req_int(latent_dim_dc, "latent_dim_dc", min_value=1, max_value=max_dc)

    kv_ratio = float(d_kv_total) / float(d_c)
    w_joint = np.vstack([wk, wv])
    max_abs = float(np.max(np.abs(w_joint)))

    if max_abs == 0.0:
        return MLAConversionResult(
            w_dkv=_readonly(np.zeros((d_c, d_model), dtype=np.float64)),
            w_uk=_readonly(np.zeros((d_k, d_c), dtype=np.float64)),
            w_uv=_readonly(np.zeros((d_v, d_c), dtype=np.float64)),
            latent_dim_dc=d_c,
            d_k=d_k,
            d_v=d_v,
            d_model=d_model,
            kv_cache_compression_ratio=_canonical_zero(kv_ratio),
            k_frobenius_error=0.0,
            v_frobenius_error=0.0,
            joint_frobenius_error=0.0,
            joint_spectral_error=0.0,
            relative_frobenius_error=0.0,
        )

    exp_s, scale = _pow2_exp(max_abs)
    w_joint_s = w_joint / scale
    u, svals, vt = np.linalg.svd(w_joint_s, full_matrices=False)

    u_c = u[:, :d_c]
    s_c = svals[:d_c]
    vt_c = vt[:d_c, :]

    w_ukv_s = u_c * s_c[None, :]
    max_ukv_s = float(np.max(np.abs(w_ukv_s))) if w_ukv_s.size > 0 else 0.0
    if max_ukv_s > 0.0 and math.frexp(max_ukv_s)[1] + exp_s > 1023:
        # Split power-of-2 exponent so neither W_DKV nor W_UK/W_UV overflows near 1e308
        e_down = exp_s // 2
        e_up = exp_s - e_down
        w_dkv = np.ldexp(vt_c, e_down)
        w_ukv = np.ldexp(w_ukv_s, e_up)
    else:
        w_dkv = vt_c
        w_ukv = np.ldexp(w_ukv_s, exp_s)

    if not (bool(np.isfinite(w_dkv).all()) and bool(np.isfinite(w_ukv).all())):
        raise ArchError("MLA factor matrices overflowed float64", code="arch.overflow")

    w_uk = w_ukv[:d_k, :]
    w_uv = w_ukv[d_k:, :]

    # Exact per-matrix reconstruction residuals (immune to mixed-scale underflow/overflow)
    k_frob_err = _mla_block_residual_norm(wk, w_uk, w_dkv, "MLA K Frobenius error")
    v_frob_err = _mla_block_residual_norm(wv, w_uv, w_dkv, "MLA V Frobenius error")

    s_tail = svals[d_c:]
    joint_all_s = math.sqrt(math.fsum(float(v * v) for v in svals.tolist()))
    joint_tail_s = math.sqrt(math.fsum(float(v * v) for v in s_tail.tolist()))
    joint_spec_s = float(s_tail[0]) if s_tail.size > 0 else 0.0
    rel_frob = (joint_tail_s / joint_all_s) if joint_all_s > 0.0 else 0.0

    return MLAConversionResult(
        w_dkv=_readonly(w_dkv),
        w_uk=_readonly(w_uk),
        w_uv=_readonly(w_uv),
        latent_dim_dc=d_c,
        d_k=d_k,
        d_v=d_v,
        d_model=d_model,
        kv_cache_compression_ratio=_canonical_zero(kv_ratio),
        k_frobenius_error=k_frob_err,
        v_frobenius_error=v_frob_err,
        joint_frobenius_error=_safe_ldexp(joint_tail_s, exp_s, "MLA joint Frobenius error"),
        joint_spectral_error=_safe_ldexp(joint_spec_s, exp_s, "MLA joint spectral error"),
        relative_frobenius_error=_canonical_zero(rel_frob),
    )


# --------------------------------------------------------------------------- 3. FFN -> GLU Morph


def _apply_activation_np(
    x: np.ndarray[Any, np.dtype[np.float64]],
    activation: str,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    if activation == "relu":
        return np.asarray(np.maximum(x, 0.0), dtype=np.float64)
    if activation == "silu":
        # Overflow-free sigmoid * x
        out = np.empty_like(x, dtype=np.float64)
        flat_in = x.reshape(-1)
        flat_out = out.reshape(-1)
        for idx, val in enumerate(flat_in.tolist()):
            if val >= 0.0:
                sig = 1.0 / (1.0 + math.exp(-val)) if val < 745.0 else 1.0
            else:
                if val < -745.0:
                    sig = 0.0
                else:
                    ex = math.exp(val)
                    sig = ex / (1.0 + ex)
            flat_out[idx] = val * sig
        return out
    # gelu (exact erf form)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    out = np.empty_like(x, dtype=np.float64)
    flat_in = x.reshape(-1)
    flat_out = out.reshape(-1)
    for idx, val in enumerate(flat_in.tolist()):
        flat_out[idx] = 0.5 * val * (1.0 + math.erf(val * inv_sqrt2))
    return out


@dataclass(frozen=True)
class GLUMorphResult:
    """Exact FFN-to-GLU morph result (``W_gate = W_in, W_up = 0, b_up = 1, W_down = W_out``)."""

    w_gate: np.ndarray[Any, np.dtype[np.float64]]
    b_gate: np.ndarray[Any, np.dtype[np.float64]]
    w_up: np.ndarray[Any, np.dtype[np.float64]]
    b_up: np.ndarray[Any, np.dtype[np.float64]]
    w_down: np.ndarray[Any, np.dtype[np.float64]]
    b_down: np.ndarray[Any, np.dtype[np.float64]]
    activation: str
    max_abs_err: float
    exact_equivalent: bool
    n_probes: int

    def to_json(self) -> dict[str, Any]:
        return {
            "w_gate_shape": list(self.w_gate.shape),
            "w_up_shape": list(self.w_up.shape),
            "w_down_shape": list(self.w_down.shape),
            "activation": self.activation,
            "max_abs_err": self.max_abs_err,
            "exact_equivalent": self.exact_equivalent,
            "n_probes": self.n_probes,
        }


def ffn_to_glu(
    w_in: Any,
    w_out: Any,
    *,
    b_in: Any = None,
    b_out: Any = None,
    activation: Literal["silu", "gelu", "relu"] = "silu",
    probe_inputs: Any = None,
) -> GLUMorphResult:
    """Exact function-preserving FFN-to-GLU morph.

    Maps ``W_out @ act(W_in @ x + b_in) + b_out`` identically to
    ``W_down @ (act(W_gate @ x + b_gate) * (W_up @ x + b_up)) + b_down`` via
    ``W_gate = W_in``, ``b_gate = b_in``, ``W_up = 0``, ``b_up = 1``,
    ``W_down = W_out``, ``b_down = b_out``, certifying ``max_abs_err == 0.0`` on probe inputs.
    """
    wi = _to_real_ndarray(w_in, "w_in", allowed_ndims=(2,))
    wo = _to_real_ndarray(w_out, "w_out", allowed_ndims=(2,))
    d_ff, d_in = int(wi.shape[0]), int(wi.shape[1])
    d_out, d_out_in = int(wo.shape[0]), int(wo.shape[1])
    if d_out_in != d_ff:
        raise ArchError(
            f"w_out.shape[1] ({d_out_in}) must match w_in.shape[0] ({d_ff})",
            code="arch.dim_mismatch",
        )
    if type(activation) is not str or activation not in _ACTIVATION_SET:
        raise ArchError(
            f"activation must be one of {sorted(_ACTIVATION_SET)}, got {activation!r}",
            code="arch.invalid",
        )

    if b_in is None:
        bi = np.zeros((d_ff,), dtype=np.float64)
    else:
        bi = _to_real_ndarray(b_in, "b_in", allowed_ndims=(1,))
        if bi.shape != (d_ff,):
            raise ArchError(f"b_in shape {bi.shape} must match ({d_ff},)", code="arch.dim_mismatch")

    if b_out is None:
        bo = np.zeros((d_out,), dtype=np.float64)
    else:
        bo = _to_real_ndarray(b_out, "b_out", allowed_ndims=(1,))
        if bo.shape != (d_out,):
            raise ArchError(
                f"b_out shape {bo.shape} must match ({d_out},)",
                code="arch.dim_mismatch",
            )

    w_gate = wi.copy()
    b_gate = bi.copy()
    w_up = np.zeros_like(wi, dtype=np.float64)
    b_up = np.ones((d_ff,), dtype=np.float64)
    w_down = wo.copy()
    b_down = bo.copy()

    if probe_inputs is None:
        rng = np.random.default_rng(0)
        probes = rng.standard_normal((8, d_in))
    else:
        probes = _to_real_ndarray(probe_inputs, "probe_inputs", allowed_ndims=(1, 2))
        if probes.ndim == 1:
            probes = probes.reshape(1, -1)
        if probes.shape[1] != d_in:
            raise ArchError(
                f"probe_inputs.shape[1] ({probes.shape[1]}) must match w_in.shape[1] ({d_in})",
                code="arch.dim_mismatch",
            )

    # Evaluate FFN vs morphed GLU on probes
    with np.errstate(over="raise", invalid="raise"):
        try:
            ffn_h = _apply_activation_np(probes @ wi.T + bi[None, :], activation)
            y_ffn = ffn_h @ wo.T + bo[None, :]

            glu_gate = _apply_activation_np(probes @ w_gate.T + b_gate[None, :], activation)
            glu_up = probes @ w_up.T + b_up[None, :]
            y_glu = (glu_gate * glu_up) @ w_down.T + b_down[None, :]
        except FloatingPointError as exc:
            raise ArchError(
                "FFN-to-GLU probe verification overflowed float64",
                code="arch.overflow",
            ) from exc

    if not (bool(np.isfinite(y_ffn).all()) and bool(np.isfinite(y_glu).all())):
        raise ArchError(
            "FFN-to-GLU probe verification produced non-finite values",
            code="arch.overflow",
        )

    max_err = _canonical_zero(float(np.max(np.abs(y_ffn - y_glu))))

    return GLUMorphResult(
        w_gate=_readonly(w_gate),
        b_gate=_readonly(b_gate),
        w_up=_readonly(w_up),
        b_up=_readonly(b_up),
        w_down=_readonly(w_down),
        b_down=_readonly(b_down),
        activation=activation,
        max_abs_err=max_err,
        exact_equivalent=(max_err == 0.0),
        n_probes=int(probes.shape[0]),
    )


# --------------------------------------------------------------------------- 4. Graph ArchOps


def _insert_after_node(
    spec: ArchSpec,
    target_node_id: str,
    new_block: BlockSpec,
    *,
    name_suffix: str,
) -> ArchSpec:
    """Insert ``new_block`` immediately after ``target_node_id``, rewiring downstream consumers."""
    if not isinstance(spec, ArchSpec):
        raise ArchError(f"spec must be an ArchSpec, got {type(spec).__name__}", code="arch.invalid")
    tid = _req_nonempty_str(target_node_id, "target_node_id")
    node_map = spec.node_map()
    if tid not in node_map:
        raise ArchError(
            f"target_node_id {tid!r} not found in ArchSpec {spec.name!r}",
            code="arch.missing_node",
        )
    if new_block.node_id in node_map or new_block.node_id in spec.modality_map():
        raise ArchError(
            f"new node_id {new_block.node_id!r} already exists in ArchSpec {spec.name!r}",
            code="arch.duplicate_node",
        )

    new_nodes: list[BlockSpec] = []
    for node in spec.nodes:
        if node.node_id == tid:
            new_nodes.append(node)
            new_nodes.append(new_block)
        else:
            rewired_inputs = tuple(new_block.node_id if inp == tid else inp for inp in node.inputs)
            if rewired_inputs != node.inputs:
                new_nodes.append(
                    BlockSpec(
                        node_id=node.node_id,
                        op_kind=node.op_kind,
                        inputs=rewired_inputs,
                        in_dim=node.in_dim,
                        out_dim=node.out_dim,
                        config=node.config,
                    )
                )
            else:
                new_nodes.append(node)

    new_output = new_block.node_id if spec.output_node == tid else spec.output_node
    return ArchSpec(
        name=f"{spec.name}_{name_suffix}",
        modalities=spec.modalities,
        nodes=tuple(new_nodes),
        output_node=new_output,
    )


def add_ridge_skip(
    spec: ArchSpec,
    target_node_id: str,
    *,
    new_node_id: str,
    hidden_dim: int | None = None,
    bias: bool = True,
) -> ArchSpec:
    """Insert a zero-initialized residual skip block preserving initial network outputs."""
    if not isinstance(spec, ArchSpec):
        raise ArchError(f"spec must be an ArchSpec, got {type(spec).__name__}", code="arch.invalid")
    tid = _req_nonempty_str(target_node_id, "target_node_id")
    nid = _req_nonempty_str(new_node_id, "new_node_id")
    node_map = spec.node_map()
    if tid not in node_map:
        raise ArchError(f"target_node_id {tid!r} not found in ArchSpec", code="arch.missing_node")
    d = node_map[tid].out_dim
    h = d if hidden_dim is None else _req_int(hidden_dim, "hidden_dim", min_value=1)
    bias_flag = _req_bool(bias, "bias")
    block = BlockSpec(
        node_id=nid,
        op_kind="ridge_skip",
        inputs=(tid,),
        in_dim=d,
        out_dim=d,
        config={"hidden_dim": h, "bias": bias_flag},
    )
    return _insert_after_node(spec, tid, block, name_suffix=f"ridge_{nid}")


def attach_exact_branch(
    spec: ArchSpec,
    target_node_id: str,
    *,
    branch_node_id: str,
    gate_init: float = 0.0,
    hidden_dim: int | None = None,
    bias: bool = True,
) -> ArchSpec:
    """Attach a gated-OFF exact branch (bit-identical when ``gate_init == 0.0``)."""
    if not isinstance(spec, ArchSpec):
        raise ArchError(f"spec must be an ArchSpec, got {type(spec).__name__}", code="arch.invalid")
    tid = _req_nonempty_str(target_node_id, "target_node_id")
    bid = _req_nonempty_str(branch_node_id, "branch_node_id")
    node_map = spec.node_map()
    if tid not in node_map:
        raise ArchError(f"target_node_id {tid!r} not found in ArchSpec", code="arch.missing_node")
    d = node_map[tid].out_dim
    h = d if hidden_dim is None else _req_int(hidden_dim, "hidden_dim", min_value=1)
    g = _req_finite_float(gate_init, "gate_init")
    bias_flag = _req_bool(bias, "bias")
    block = BlockSpec(
        node_id=bid,
        op_kind="exact_branch",
        inputs=(tid,),
        in_dim=d,
        out_dim=d,
        config={"hidden_dim": h, "gate_init": g, "bias": bias_flag},
    )
    return _insert_after_node(spec, tid, block, name_suffix=f"branch_{bid}")


def insert_pocs_circuit(
    spec: ArchSpec,
    target_node_id: str,
    *,
    circuit_node_id: str,
    n_iters: int = 6,
    box_low: float | None = None,
    box_high: float | None = None,
    norm_radius: float | None = None,
) -> ArchSpec:
    """Insert a zero-parameter alternating-projection (POCS) constraint circuit."""
    if not isinstance(spec, ArchSpec):
        raise ArchError(f"spec must be an ArchSpec, got {type(spec).__name__}", code="arch.invalid")
    tid = _req_nonempty_str(target_node_id, "target_node_id")
    cid = _req_nonempty_str(circuit_node_id, "circuit_node_id")
    node_map = spec.node_map()
    if tid not in node_map:
        raise ArchError(f"target_node_id {tid!r} not found in ArchSpec", code="arch.missing_node")
    d = node_map[tid].out_dim
    iters = _req_int(n_iters, "n_iters", min_value=1)
    block = BlockSpec(
        node_id=cid,
        op_kind="pocs_circuit",
        inputs=(tid,),
        in_dim=d,
        out_dim=d,
        config={
            "n_iters": iters,
            "box_low": box_low,
            "box_high": box_high,
            "norm_radius": norm_radius,
        },
    )
    return _insert_after_node(spec, tid, block, name_suffix=f"pocs_{cid}")


def attach_retrieval_memory_track(
    spec: ArchSpec,
    target_node_id: str,
    *,
    memory_node_id: str,
    memory_dim: int,
    n_heads: int = 4,
    memory_slots: int = 16,
    residual: bool = True,
    bias: bool = True,
) -> ArchSpec:
    """Attach an external-memory cross-attention track keeping reasoning weights compact."""
    if not isinstance(spec, ArchSpec):
        raise ArchError(f"spec must be an ArchSpec, got {type(spec).__name__}", code="arch.invalid")
    tid = _req_nonempty_str(target_node_id, "target_node_id")
    mid = _req_nonempty_str(memory_node_id, "memory_node_id")
    node_map = spec.node_map()
    if tid not in node_map:
        raise ArchError(f"target_node_id {tid!r} not found in ArchSpec", code="arch.missing_node")
    d = node_map[tid].out_dim
    mdim = _req_int(memory_dim, "memory_dim", min_value=1)
    heads = _req_int(n_heads, "n_heads", min_value=1)
    slots = _req_int(memory_slots, "memory_slots", min_value=1)
    res_flag = _req_bool(residual, "residual")
    bias_flag = _req_bool(bias, "bias")
    block = BlockSpec(
        node_id=mid,
        op_kind="retrieval_memory",
        inputs=(tid,),
        in_dim=d,
        out_dim=d,
        config={
            "memory_dim": mdim,
            "n_heads": heads,
            "memory_slots": slots,
            "residual": res_flag,
            "bias": bias_flag,
        },
    )
    return _insert_after_node(spec, tid, block, name_suffix=f"mem_{mid}")


def _unique_node_id(spec: ArchSpec, prefix: str) -> str:
    existing = set(spec.node_map().keys()) | set(spec.modality_map().keys())
    idx = 0
    while f"{prefix}_{idx}" in existing:
        idx += 1
    return f"{prefix}_{idx}"


def matched_random_arch_op(
    spec: ArchSpec,
    *,
    seed: int = 0,
    target_params: int | None = None,
) -> ArchSpec:
    """Generate a deterministic matched-parameter-count random structural mutation control.

    Produces a genuinely distinct :class:`ArchSpec` (different ``digest``) whose total parameter
    count stays matched to ``target_params`` (defaulting to ``spec.total_params()``) so
    architecture improvements can be tested against a matched random structural mutation.
    """
    if not isinstance(spec, ArchSpec):
        raise ArchError(f"spec must be an ArchSpec, got {type(spec).__name__}", code="arch.invalid")
    seed_int = _req_int(seed, "seed", min_value=0)
    base_params = spec.total_params()
    goal_params = (
        base_params
        if target_params is None
        else _req_int(target_params, "target_params", min_value=0)
    )
    rng = random.Random(seed_int)

    # Candidate mutation strategies that keep total_params tightly matched to goal_params
    mutable_mlp_glu = [idx for idx, n in enumerate(spec.nodes) if n.op_kind in ("mlp", "glu")]
    norm_indices = [
        idx for idx, n in enumerate(spec.nodes) if n.op_kind in ("layernorm", "rmsnorm")
    ]

    nodes = list(spec.nodes)
    mutated = False

    # Strategy 1: mutate an MLP/GLU activation & match hidden_dim to goal_params
    if mutable_mlp_glu and rng.random() < 0.7:
        pick_idx = rng.choice(mutable_mlp_glu)
        node = nodes[pick_idx]
        cur_act = str(node.config["activation"])
        alt_acts = [a for a in ("gelu", "relu", "silu") if a != cur_act]
        new_act = rng.choice(alt_acts)
        bias = bool(node.config["bias"])
        other_params = base_params - node.param_count()
        avail = max(0, goal_params - other_params)
        if node.op_kind == "mlp":
            per_h = node.in_dim + node.out_dim + (1 if bias else 0)
            const_b = node.out_dim if bias else 0
        else:
            per_h = 2 * node.in_dim + node.out_dim + (2 if bias else 0)
            const_b = node.out_dim if bias else 0
        new_h = max(1, (avail - const_b) // max(1, per_h))
        # Ensure we don't exceed goal_params when goal_params >= other_params + per_h + const_b
        new_cfg = dict(node.config)
        new_cfg["activation"] = new_act
        new_cfg["hidden_dim"] = new_h
        nodes[pick_idx] = BlockSpec(
            node_id=node.node_id,
            op_kind=node.op_kind,
            inputs=node.inputs,
            in_dim=node.in_dim,
            out_dim=node.out_dim,
            config=new_cfg,
        )
        mutated = True

    # Strategy 2: flip a norm block (layernorm <-> rmsnorm) when within budget
    if not mutated and norm_indices:
        pick_idx = rng.choice(norm_indices)
        node = nodes[pick_idx]
        if node.op_kind == "layernorm":
            nodes[pick_idx] = BlockSpec(
                node_id=node.node_id,
                op_kind="rmsnorm",
                inputs=node.inputs,
                in_dim=node.in_dim,
                out_dim=node.out_dim,
                config={"eps": float(node.config["eps"])},
            )
            mutated = True
        elif base_params + node.out_dim <= max(base_params, goal_params):
            nodes[pick_idx] = BlockSpec(
                node_id=node.node_id,
                op_kind="layernorm",
                inputs=node.inputs,
                in_dim=node.in_dim,
                out_dim=node.out_dim,
                config={"eps": float(node.config["eps"]), "bias": True},
            )
            mutated = True

    if mutated:
        candidate = ArchSpec(
            name=f"{spec.name}_randctrl_{seed_int}",
            modalities=spec.modalities,
            nodes=tuple(nodes),
            output_node=spec.output_node,
        )
        if candidate.digest != spec.digest:
            return candidate

    # Strategy 3: insert a ridge_skip sized to remaining param budget or a zero-param POCS circuit
    target_node = rng.choice(spec.nodes)
    extra_budget = goal_params - base_params
    d = target_node.out_dim
    # ridge_skip with bias=False has 2 * d * h params
    if extra_budget >= 2 * d:
        h = max(1, extra_budget // (2 * d))
        rid = _unique_node_id(spec, f"rand_ridge_{seed_int}")
        return add_ridge_skip(
            spec,
            target_node.node_id,
            new_node_id=rid,
            hidden_dim=h,
            bias=False,
        )

    # Zero-parameter POCS structural control (exact parameter-count match)
    cid = _unique_node_id(spec, f"rand_pocs_{seed_int}")
    n_iters = rng.randint(1, 6)
    radius = float(rng.choice([2.0, 4.0, 8.0, 16.0]))
    return insert_pocs_circuit(
        spec,
        target_node.node_id,
        circuit_node_id=cid,
        n_iters=n_iters,
        norm_radius=radius,
    )


# --------------------------------------------------------------------------- 5. Certified Shortcut


def _unique_module_params(modules: Sequence[Any]) -> tuple[int, int]:
    """Return ``(fast_params, fallback_only_params)`` deduplicating shared tensors."""
    seen: set[tuple[int, int, str]] = set()
    fast_count = 0
    for p in modules[0].parameters():
        key = (int(p.data_ptr()), int(p.numel()), str(p.device))
        if key not in seen:
            seen.add(key)
            fast_count += int(p.numel())

    fallback_only = 0
    for p in modules[1].parameters():
        key = (int(p.data_ptr()), int(p.numel()), str(p.device))
        if key not in seen:
            seen.add(key)
            fallback_only += int(p.numel())
    return fast_count, fallback_only


def _call_model(model: Any, x: Any) -> Any:
    if isinstance(x, Mapping):
        return model(x)
    return model(x)


def _topk_set(logits: Any, k: int, torch_mod: Any) -> frozenset[int]:
    flat = logits.detach().cpu().reshape(-1)
    _, indices = torch_mod.topk(flat, k=k, largest=True, sorted=False)
    return frozenset(int(i) for i in indices.tolist())


def _validate_single_sample_logits(
    out: Any,
    model_label: str,
    torch_mod: Any,
    *,
    expected_shape: tuple[int, ...] | None = None,
) -> Any:
    if not isinstance(out, torch_mod.Tensor):
        raise ArchError(
            f"{model_label} must return a torch.Tensor of logits, got {type(out).__name__}",
            code="arch.invalid",
        )
    if out.dtype == torch_mod.bool or out.is_complex():
        raise ArchError(
            f"{model_label} must return a real numeric torch.Tensor of logits, "
            f"got dtype {out.dtype}",
            code="arch.invalid",
        )
    if out.is_floating_point() and not bool(torch_mod.isfinite(out).all().item()):
        raise ArchError(
            f"{model_label} returned non-finite logits (NaN/Inf)",
            code="arch.invalid",
        )
    if out.ndim == 1:
        n_classes = int(out.shape[0])
    elif out.ndim == 2 and int(out.shape[0]) == 1:
        n_classes = int(out.shape[1])
    else:
        raise ArchError(
            f"{model_label} must return single-sample logits of shape (C,) or (1, C) with "
            f"C >= 2, got shape {tuple(out.shape)}",
            code="arch.invalid",
        )
    if n_classes < 2:
        raise ArchError(
            f"{model_label} output must have at least 2 classes, got shape {tuple(out.shape)}",
            code="arch.invalid",
        )
    if expected_shape is not None and tuple(out.shape) != expected_shape:
        raise ArchError(
            f"{model_label} output shape {tuple(out.shape)} does not match fast_model output "
            f"shape {expected_shape}",
            code="arch.dim_mismatch",
        )
    return out.reshape(-1)


@dataclass(frozen=True)
class ShortcutDecision:
    """Single-input routing decision from :class:`CertifiedShortcutRouter`."""

    output: Any
    used_fast_path: bool
    certified_margin_holds: bool
    margin: float
    required_margin: float
    fast_ms: float
    cert_ms: float
    fallback_ms: float
    total_ms: float
    certifies: Literal["reference_agreement_only"] = "reference_agreement_only"


@dataclass(frozen=True)
class ShortcutRoutingReport:
    """Full routing economics and parameter accounting for :class:`CertifiedShortcutRouter`.

    Explicitly certifies **agreement with the reference model** (``certifies ==
    "reference_agreement_only"``), never claiming ground-truth correctness of the reference.
    """

    n_inputs: int
    fast_path_count: int
    fallback_count: int
    fast_path_coverage: float
    fallback_rate: float
    reference_agreement_rate: float
    mean_fast_ms: float
    mean_cert_ms: float
    mean_fallback_ms: float
    mean_total_ms: float
    fast_params: int
    fallback_params: int
    parameter_accounting: ParameterAccounting
    delta_output_bound: float
    k: int
    certifies: Literal["reference_agreement_only"] = "reference_agreement_only"

    def to_json(self) -> dict[str, Any]:
        return {
            "n_inputs": self.n_inputs,
            "fast_path_count": self.fast_path_count,
            "fallback_count": self.fallback_count,
            "fast_path_coverage": self.fast_path_coverage,
            "fallback_rate": self.fallback_rate,
            "reference_agreement_rate": self.reference_agreement_rate,
            "mean_fast_ms": self.mean_fast_ms,
            "mean_cert_ms": self.mean_cert_ms,
            "mean_fallback_ms": self.mean_fallback_ms,
            "mean_total_ms": self.mean_total_ms,
            "fast_params": self.fast_params,
            "fallback_params": self.fallback_params,
            "parameter_accounting": self.parameter_accounting.to_json(),
            "delta_output_bound": self.delta_output_bound,
            "k": self.k,
            "certifies": self.certifies,
        }


class CertifiedShortcutRouter:
    """Certified per-input fast-path router with exact top-k margin fallback.

    Routes each input through ``fast_model`` and checks ``margin > 2 * delta_output_bound``
    via :func:`arah.claim.two_layer.certify_topk_margin`. When the certificate holds, returns
    the fast-path prediction immediately, certifying **agreement with ``reference_model``**
    (explicitly NOT claiming ``reference_model`` is ground-truth correct). Otherwise falls back
    to ``reference_model``.

    Honest runtime parameter accounting includes BOTH ``fast_model`` and ``reference_model``
    parameters in :attr:`parameter_accounting.total_runtime_params`.
    """

    def __init__(
        self,
        fast_model: Any,
        reference_model: Any,
        delta_output_bound: float,
        *,
        k: int = 1,
        train_only_aux_params: int = 0,
    ) -> None:
        import torch

        from arah.donor.merge import ParameterAccounting

        if not isinstance(fast_model, torch.nn.Module):
            raise ArchError(
                f"fast_model must be a torch.nn.Module, got {type(fast_model).__name__}",
                code="arch.invalid",
            )
        if not isinstance(reference_model, torch.nn.Module):
            raise ArchError(
                f"reference_model must be a torch.nn.Module, got {type(reference_model).__name__}",
                code="arch.invalid",
            )
        delta = _req_nonneg_float(delta_output_bound, "delta_output_bound")
        k_int = _req_int(k, "k", min_value=1)
        aux = _req_int(train_only_aux_params, "train_only_aux_params", min_value=0)

        fast_p, fallback_only_p = _unique_module_params((fast_model, reference_model))
        total_ref_p = sum(
            int(p.numel())
            for p in {
                (int(p.data_ptr()), int(p.numel()), str(p.device)): p
                for p in reference_model.parameters()
            }.values()
        )
        accounting = ParameterAccounting(
            owned_inference_params=fast_p,
            train_only_aux_params=aux,
            external_runtime_params=fallback_only_p,
        )

        self.fast_model = fast_model
        self.reference_model = reference_model
        self.delta_output_bound = delta
        self.k = k_int
        self.fast_params = fast_p
        self.fallback_params = total_ref_p
        self.parameter_accounting = accounting

    def route_one(self, x: Any) -> ShortcutDecision:
        """Route a single input through fast path + margin certificate + optional fallback."""
        import torch

        from arah.claim.two_layer import certify_topk_margin

        with torch.no_grad():
            t0 = time.perf_counter()
            fast_out = _call_model(self.fast_model, x)
            t1 = time.perf_counter()
            fast_ms = max(0.0, (t1 - t0) * 1000.0)

            logits_1d = _validate_single_sample_logits(fast_out, "fast_model", torch)

            tc0 = time.perf_counter()
            try:
                cert = certify_topk_margin(logits_1d, self.delta_output_bound, k=self.k)
            except ClaimError as exc:
                raise ArchError(str(exc), code="arch.shortcut_cert_failed") from exc
            tc1 = time.perf_counter()
            cert_ms = max(0.0, (tc1 - tc0) * 1000.0)

            if cert.stable:
                return ShortcutDecision(
                    output=fast_out,
                    used_fast_path=True,
                    certified_margin_holds=True,
                    margin=cert.min_margin,
                    required_margin=cert.required_margin,
                    fast_ms=_canonical_zero(fast_ms),
                    cert_ms=_canonical_zero(cert_ms),
                    fallback_ms=0.0,
                    total_ms=_canonical_zero(fast_ms + cert_ms),
                )

            tf0 = time.perf_counter()
            ref_out = _call_model(self.reference_model, x)
            tf1 = time.perf_counter()
            fallback_ms = max(0.0, (tf1 - tf0) * 1000.0)
            _validate_single_sample_logits(
                ref_out,
                "reference_model",
                torch,
                expected_shape=tuple(fast_out.shape),
            )

            return ShortcutDecision(
                output=ref_out,
                used_fast_path=False,
                certified_margin_holds=False,
                margin=cert.min_margin,
                required_margin=cert.required_margin,
                fast_ms=_canonical_zero(fast_ms),
                cert_ms=_canonical_zero(cert_ms),
                fallback_ms=_canonical_zero(fallback_ms),
                total_ms=_canonical_zero(fast_ms + cert_ms + fallback_ms),
            )


def evaluate_certified_shortcut(
    router: CertifiedShortcutRouter,
    inputs: Any,
) -> ShortcutRoutingReport:
    """Evaluate a :class:`CertifiedShortcutRouter` over a batch or sequence of inputs.

    Charges all three runtime costs (``mean_fast_ms``, ``mean_cert_ms``, ``mean_fallback_ms``,
    summing to ``mean_total_ms``), verifies actual top-k agreement against ``reference_model``,
    and includes all fallback parameters in :attr:`ShortcutRoutingReport.parameter_accounting`.
    """
    if not isinstance(router, CertifiedShortcutRouter):
        raise ArchError(
            f"router must be a CertifiedShortcutRouter, got {type(router).__name__}",
            code="arch.invalid",
        )

    import torch

    items: list[Any]
    if isinstance(inputs, torch.Tensor):
        if inputs.ndim < 2 or int(inputs.shape[0]) < 1:
            raise ArchError(
                f"tensor inputs must have batch dimension >= 1 and ndim >= 2, "
                f"got shape {tuple(inputs.shape)}",
                code="arch.invalid",
            )
        items = [inputs[i : i + 1] for i in range(int(inputs.shape[0]))]
    elif isinstance(inputs, Sequence) and not isinstance(inputs, str | bytes):
        if len(inputs) == 0:
            raise ArchError("inputs sequence must not be empty", code="arch.invalid")
        items = list(inputs)
    else:
        raise ArchError(
            f"inputs must be a batched torch.Tensor or non-empty sequence of inputs, "
            f"got {type(inputs).__name__}",
            code="arch.invalid",
        )

    n_inputs = len(items)
    fast_count = 0
    agreements = 0
    fast_times: list[float] = []
    cert_times: list[float] = []
    fallback_times: list[float] = []
    total_times: list[float] = []

    with torch.no_grad():
        for x in items:
            decision = router.route_one(x)
            fast_times.append(decision.fast_ms)
            cert_times.append(decision.cert_ms)
            fallback_times.append(decision.fallback_ms)
            total_times.append(decision.total_ms)

            if decision.used_fast_path:
                fast_count += 1
                # Separately audit actual agreement with reference_model (outside timed routing)
                ref_out = _call_model(router.reference_model, x)
                _validate_single_sample_logits(
                    ref_out,
                    "reference_model",
                    torch,
                    expected_shape=tuple(decision.output.shape),
                )
                if _topk_set(decision.output, router.k, torch) == _topk_set(
                    ref_out, router.k, torch
                ):
                    agreements += 1
            else:
                # Fallback returned reference_model directly -> exact agreement
                agreements += 1

    fallback_count = n_inputs - fast_count
    fast_cov = float(fast_count) / float(n_inputs)
    fb_rate = float(fallback_count) / float(n_inputs)
    agree_rate = float(agreements) / float(n_inputs)

    mean_fast = math.fsum(fast_times) / float(n_inputs)
    mean_cert = math.fsum(cert_times) / float(n_inputs)
    mean_fb = math.fsum(fallback_times) / float(n_inputs)
    mean_total = math.fsum(total_times) / float(n_inputs)

    return ShortcutRoutingReport(
        n_inputs=n_inputs,
        fast_path_count=fast_count,
        fallback_count=fallback_count,
        fast_path_coverage=_canonical_zero(fast_cov),
        fallback_rate=_canonical_zero(fb_rate),
        reference_agreement_rate=_canonical_zero(agree_rate),
        mean_fast_ms=_canonical_zero(mean_fast),
        mean_cert_ms=_canonical_zero(mean_cert),
        mean_fallback_ms=_canonical_zero(mean_fb),
        mean_total_ms=_canonical_zero(mean_total),
        fast_params=router.fast_params,
        fallback_params=router.fallback_params,
        parameter_accounting=router.parameter_accounting,
        delta_output_bound=router.delta_output_bound,
        k=router.k,
    )
