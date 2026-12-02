"""Typed structural architecture operations, TRMP recurrence, carving, speculative decoding,
certified per-input shortcut routing, and active architecture mutation synthesis (ARCH.2-4).

Every structural mutation returns an immutable :class:`~arah.arch.spec.ArchSpec`, certified
weight-factorization result, or physically pruned PyTorch module:

* :func:`kq_svd_compress`: exact truncated SVD of ``W_Q^T W_K`` with power-of-2 scaling;
* :func:`mha_to_mla`: DeepSeek-style shared KV latent factorization with exact KV-cache
  compression ratio and reconstruction errors;
* :func:`ffn_to_glu`: exact FFN-to-GLU morph (``W_gate = W_in, W_up = 0, b_up = 1, W_down = W_out``)
  certifying ``max_abs_err == 0.0`` on probe inputs;
* :func:`add_ridge_skip`, :func:`attach_exact_branch`, :func:`insert_pocs_circuit`,
  :func:`attach_retrieval_memory_track`, :func:`matched_random_arch_op`;
* :class:`CertifiedShortcutRouter` & :func:`evaluate_certified_shortcut`: per-input certified
  fast-path routing backed by :func:`arah.claim.two_layer.certify_topk_margin` and honest
  :class:`arah.donor.merge.ParameterAccounting` (including all fallback runtime parameters);
* :class:`TRMPBlock` & :class:`TRMPTrace`: permutation-equivariant shared-weight recursive
  factor-graph message-passing block with Graves (2016) Adaptive Computation Time halting;
* :func:`carve_sublayers`: compute-normalized gradient-free sublayer gate carving returning a
  physically pruned smaller/faster module and carved :class:`~arah.arch.spec.ArchSpec`;
* :class:`LosslessSpeculativeDecoder`: exact Leviathan/Chen lossless speculative decoding paired
  with :func:`arah.tgt.roofline.speculative_decoding_plan`;
* :func:`propose_architecture_mutations`: general active architecture synthesis mapping diagnosed
  bottlenecks to concrete, runnable candidate :class:`~arah.arch.spec.ArchSpec` graphs.

Off-POSIX safe: zero eager ``torch``, ``arah.store``, or ``fcntl`` imports at module load time.
"""

from __future__ import annotations

import copy
import math
import random
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from arah.arch.diagnostics import (
    ArchitectureBottleneckReport,
    _to_real_ndarray,
)
from arah.arch.spec import (
    ArchSpec,
    BlockSpec,
    DAGModule,
    _canonical_zero,
    _freeze_json_value,
    _pow2_scale,
    _req_bool,
    _req_finite_float,
    _req_int,
    _req_nonempty_str,
    _req_nonneg_float,
    _req_open_unit_float,
    _thaw_json_value,
    build_module,
)
from arah.errors import ArchError, ClaimError, TargetError
from arah.tgt.profile import TargetProfile

if TYPE_CHECKING:
    from arah.donor.merge import ParameterAccounting
    from arah.tgt.roofline import SpeculativeDecodingPlan

__all__ = [
    "ArchitectureProposal",
    "CarvingResult",
    "CertifiedShortcutRouter",
    "GLUMorphResult",
    "KQCompressResult",
    "LosslessSpeculativeDecoder",
    "MLAConversionResult",
    "ProposalMutationKind",
    "ShortcutDecision",
    "ShortcutRoutingReport",
    "SpeculativeDecodeResult",
    "SublayerImportance",
    "TRMPBlock",
    "TRMPTrace",
    "add_ridge_skip",
    "attach_exact_branch",
    "attach_retrieval_memory_track",
    "carve_sublayers",
    "evaluate_certified_shortcut",
    "ffn_to_glu",
    "insert_pocs_circuit",
    "kq_svd_compress",
    "matched_random_arch_op",
    "mha_to_mla",
    "propose_architecture_mutations",
]

ProposalMutationKind = Literal[
    "widen_bottleneck",
    "insert_solved_residual",
    "carve_and_reinvest",
    "upgrade_attention_mla_glu",
    "replace_with_ssm",
    "insert_trmp_recurrence",
    "swap_readout_solver",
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


# --------------------------------------------------------------------------- 6. TRMP Block


@dataclass(frozen=True)
class TRMPTrace:
    """Adaptive Computation Time (ACT) execution trace for :class:`TRMPBlock`."""

    steps_executed: int
    mean_steps: float
    halting_probs: tuple[float, ...]
    halted_early: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "steps_executed": self.steps_executed,
            "mean_steps": self.mean_steps,
            "halting_probs": list(self.halting_probs),
            "halted_early": self.halted_early,
        }


class TRMPBlock:
    """Permutation-equivariant Tiny Recursive Message Passing block with Graves (2016) ACT halting.

    Instantiating :class:`TRMPBlock` lazily creates a genuine ``torch.nn.Module`` instance that
    also satisfies ``isinstance(block, TRMPBlock)`` without eagerly importing ``torch`` at module
    load time.

    Processes node states of shape ``(B, N, D)`` (or ``(B, D)`` treated as a single node) with an
    optional symmetric adjacency / factor incidence matrix ``adj`` of shape ``(N, N)`` or
    ``(B, N, N)`` (``None`` performs mean-field all-to-all aggregation). Provably equivariant
    under node permutations ``P``: ``block(P X, P A P^T) == P block(X, A)``.
    """

    d_model: int
    hidden_dim: int
    max_steps: int
    halt_eps: float
    bias: bool
    msg_proj: Any
    self_proj: Any
    out_proj: Any
    halt_proj: Any

    def __new__(
        cls,
        d_model: int,
        hidden_dim: int | None = None,
        max_steps: int = 4,
        *,
        halt_eps: float = 1e-2,
        bias: bool = True,
        seed: int = 0,
        dtype: Any = None,
        _generator: Any = None,
    ) -> TRMPBlock:
        if cls is TRMPBlock:
            impl_cls = _get_torch_trmp_block_class()
            return object.__new__(impl_cls)  # type: ignore[no-any-return]
        return object.__new__(cls)

    def __init__(
        self,
        d_model: int,
        hidden_dim: int | None = None,
        max_steps: int = 4,
        *,
        halt_eps: float = 1e-2,
        bias: bool = True,
        seed: int = 0,
        dtype: Any = None,
        _generator: Any = None,
    ) -> None:  # pragma: no cover - overridden by _TorchTRMPBlock
        raise NotImplementedError

    def forward_with_trace(
        self,
        x: Any,
        adj: Any | None = None,
    ) -> tuple[Any, TRMPTrace]:  # pragma: no cover - overridden by _TorchTRMPBlock
        raise NotImplementedError

    def forward(
        self,
        x: Any,
        adj: Any | None = None,
    ) -> Any:  # pragma: no cover - overridden by _TorchTRMPBlock
        raise NotImplementedError

    def __call__(
        self,
        x: Any,
        adj: Any | None = None,
    ) -> Any:  # pragma: no cover - overridden by torch.nn.Module.__call__
        return self.forward(x, adj=adj)


_TRMP_BLOCK_CLASS_CACHE: type[Any] | None = None


def _get_torch_trmp_block_class() -> type[Any]:
    global _TRMP_BLOCK_CLASS_CACHE
    if _TRMP_BLOCK_CLASS_CACHE is not None:
        return _TRMP_BLOCK_CLASS_CACHE

    import torch

    from arah.arch.spec import _init_linear

    nn = torch.nn

    class _TorchTRMPBlock(torch.nn.Module, TRMPBlock):
        def __init__(
            self,
            d_model: int,
            hidden_dim: int | None = None,
            max_steps: int = 4,
            *,
            halt_eps: float = 1e-2,
            bias: bool = True,
            seed: int = 0,
            dtype: Any = None,
            _generator: Any = None,
        ) -> None:
            super().__init__()
            d = _req_int(d_model, "d_model", min_value=1)
            h = d if hidden_dim is None else _req_int(hidden_dim, "hidden_dim", min_value=1)
            steps = _req_int(max_steps, "max_steps", min_value=1)
            eps = _req_open_unit_float(halt_eps, "halt_eps")
            use_bias = _req_bool(bias, "bias")
            seed_int = _req_int(seed, "seed", min_value=0)

            resolved_dtype = torch.float32 if dtype is None else dtype
            if (
                not isinstance(resolved_dtype, torch.dtype)
                or not resolved_dtype.is_floating_point
                or resolved_dtype.is_complex
            ):
                raise ArchError(
                    f"dtype must be a real floating-point torch.dtype, got {resolved_dtype!r}",
                    code="arch.invalid",
                )

            self.d_model = d
            self.hidden_dim = h
            self.max_steps = steps
            self.halt_eps = eps
            self.bias = use_bias

            gen = torch.Generator().manual_seed(seed_int) if _generator is None else _generator
            with torch.random.fork_rng(devices=[]):
                self.msg_proj = nn.Linear(d, h, bias=use_bias, dtype=resolved_dtype)
                self.self_proj = nn.Linear(d, h, bias=use_bias, dtype=resolved_dtype)
                self.out_proj = nn.Linear(h, d, bias=use_bias, dtype=resolved_dtype)
                self.halt_proj = nn.Linear(d, 1, bias=use_bias, dtype=resolved_dtype)
                _init_linear(self.msg_proj, gen=gen, torch_mod=torch)
                _init_linear(self.self_proj, gen=gen, torch_mod=torch)
                _init_linear(self.out_proj, gen=gen, torch_mod=torch)
                _init_linear(self.halt_proj, gen=gen, torch_mod=torch)
                if self.halt_proj.bias is not None:
                    with torch.no_grad():
                        self.halt_proj.bias.fill_(-0.5)

        def _prepare_adj(
            self,
            adj: Any,
            *,
            bsz: int,
            n_nodes: int,
            device: Any,
            dtype: Any,
        ) -> Any:
            work_dtype = torch.float64 if device.type != "mps" else dtype
            if isinstance(adj, torch.Tensor):
                if adj.dtype == torch.bool or adj.is_complex():
                    raise ArchError(
                        f"adj must be real numeric (not bool/complex), got {adj.dtype}",
                        code="arch.invalid",
                    )
                adj_t = adj.to(device=device, dtype=work_dtype)
            elif isinstance(adj, np.ndarray):
                if adj.dtype == np.bool_ or np.iscomplexobj(adj) or adj.dtype.kind not in "iuf":
                    raise ArchError(
                        f"adj must be real numeric (not bool/complex), got dtype {adj.dtype}",
                        code="arch.invalid",
                    )
                adj_t = torch.as_tensor(adj, device=device, dtype=work_dtype)
            else:
                arr = _to_real_ndarray(adj, "adj", allowed_ndims=(2, 3))
                adj_t = torch.as_tensor(arr, device=device, dtype=work_dtype)

            if not bool(torch.isfinite(adj_t).all().item()):
                raise ArchError("adj must contain only finite values", code="arch.invalid")

            if adj_t.ndim == 2:
                if tuple(adj_t.shape) != (n_nodes, n_nodes):
                    raise ArchError(
                        f"adj shape {tuple(adj_t.shape)} must match ({n_nodes}, {n_nodes})",
                        code="arch.dim_mismatch",
                    )
            elif adj_t.ndim == 3:
                if tuple(adj_t.shape) != (bsz, n_nodes, n_nodes):
                    raise ArchError(
                        f"adj shape {tuple(adj_t.shape)} must match ({bsz}, {n_nodes}, {n_nodes})",
                        code="arch.dim_mismatch",
                    )
            else:
                raise ArchError(
                    f"adj must be 2-D (N, N) or 3-D (B, N, N), got shape {tuple(adj_t.shape)}",
                    code="arch.dim_mismatch",
                )

            # Scale-invariant row-L1 normalization: divide each non-zero row by row_max first
            # so tiny (1e-20) and extreme (2e38 fp32 / 1e308 fp64) weights never distort or overflow
            row_max = adj_t.abs().amax(dim=-1, keepdim=True)
            nonzero = row_max > 0.0
            safe_max = torch.where(nonzero, row_max, torch.ones_like(row_max))
            scaled = adj_t / safe_max
            row_sum = scaled.abs().sum(dim=-1, keepdim=True)
            safe_sum = torch.where(nonzero, row_sum, torch.ones_like(row_sum))
            normed = torch.where(nonzero, scaled / safe_sum, torch.zeros_like(adj_t))
            return normed.to(dtype=dtype)

        def forward_with_trace(
            self,
            x: Any,
            adj: Any | None = None,
        ) -> tuple[Any, TRMPTrace]:
            if not isinstance(x, torch.Tensor):
                raise ArchError(
                    f"TRMPBlock input must be a torch.Tensor, got {type(x).__name__}",
                    code="arch.invalid",
                )
            if not x.is_floating_point() or x.is_complex():
                raise ArchError(
                    f"TRMPBlock input must be real floating-point, got {x.dtype}",
                    code="arch.invalid",
                )
            if x.ndim not in (2, 3):
                raise ArchError(
                    f"TRMPBlock expects 2-D (B, D) or 3-D (B, N, D) tensor, "
                    f"got shape {tuple(x.shape)}",
                    code="arch.dim_mismatch",
                )
            if int(x.shape[0]) < 1 or (x.ndim == 3 and int(x.shape[1]) < 1):
                raise ArchError(
                    f"TRMPBlock input must have non-empty batch/node dims, got {tuple(x.shape)}",
                    code="arch.invalid",
                )
            if int(x.shape[-1]) != self.d_model:
                raise ArchError(
                    f"TRMPBlock expected last dim {self.d_model}, got {int(x.shape[-1])}",
                    code="arch.dim_mismatch",
                )
            if not bool(torch.isfinite(x).all().item()):
                raise ArchError(
                    "TRMPBlock input must contain only finite values",
                    code="arch.nonfinite",
                )

            squeeze_node = x.ndim == 2
            state = x.unsqueeze(1) if squeeze_node else x
            bsz, n_nodes, _ = state.shape
            adj_norm = (
                None
                if adj is None
                else self._prepare_adj(
                    adj, bsz=bsz, n_nodes=n_nodes, device=state.device, dtype=state.dtype
                )
            )

            cum_prob = torch.zeros((bsz, n_nodes, 1), device=state.device, dtype=state.dtype)
            still_running = torch.ones((bsz, n_nodes, 1), device=state.device, dtype=torch.bool)
            output = torch.zeros_like(state)
            n_updates = torch.zeros((bsz, n_nodes, 1), device=state.device, dtype=torch.float64)
            zeros_w = torch.zeros_like(cum_prob)
            ones_c = torch.ones_like(cum_prob)
            threshold = 1.0 - self.halt_eps

            halting_probs_list: list[float] = []
            steps_executed = 0
            halted_early = False

            for step in range(self.max_steps):
                steps_executed = step + 1
                msg = torch.tanh(self.msg_proj(state))
                if adj_norm is None:
                    agg = msg.mean(dim=-2, keepdim=True).expand_as(msg)
                else:
                    agg = torch.matmul(adj_norm, msg)
                hidden = torch.tanh(self.self_proj(state) + agg)
                new_state = state + self.out_proj(hidden)
                state = torch.where(still_running, new_state, state)

                p_halt = torch.sigmoid(self.halt_proj(state))
                if step == self.max_steps - 1:
                    newly_halted = still_running
                else:
                    newly_halted = still_running & ((cum_prob + p_halt) >= threshold)

                rem = torch.clamp(1.0 - cum_prob, min=0.0)
                weight = torch.where(
                    newly_halted,
                    rem,
                    torch.where(still_running, p_halt, zeros_w),
                )
                output = output + weight * state
                cum_prob = torch.where(
                    newly_halted,
                    ones_c,
                    torch.where(still_running, cum_prob + p_halt, cum_prob),
                )
                n_updates = n_updates + still_running.to(torch.float64)
                halting_probs_list.append(
                    _canonical_zero(float(p_halt.detach().to(torch.float64).mean().item()))
                )
                still_running = still_running & (~newly_halted)
                if not bool(still_running.any().item()):
                    if steps_executed < self.max_steps:
                        halted_early = True
                    break

            mean_steps = _canonical_zero(float(n_updates.mean().item()))
            out_tensor = output.squeeze(1) if squeeze_node else output
            trace = TRMPTrace(
                steps_executed=steps_executed,
                mean_steps=mean_steps,
                halting_probs=tuple(halting_probs_list),
                halted_early=halted_early,
            )
            return out_tensor, trace

        def forward(self, x: Any, adj: Any | None = None) -> Any:
            out, _ = self.forward_with_trace(x, adj=adj)
            return out

    _TRMP_BLOCK_CLASS_CACHE = _TorchTRMPBlock
    return _TRMP_BLOCK_CLASS_CACHE


# --------------------------------------------------------------------------- 7. Sublayer Carving


@dataclass(frozen=True)
class SublayerImportance:
    """Compute-normalized bypass importance profile for a single candidate sublayer."""

    node_id: str
    op_kind: str
    param_count: int
    flops: int
    individual_drift: float
    importance_per_flop: float
    carved: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "op_kind": self.op_kind,
            "param_count": self.param_count,
            "flops": self.flops,
            "individual_drift": self.individual_drift,
            "importance_per_flop": self.importance_per_flop,
            "carved": self.carved,
        }


@dataclass(frozen=True)
class CarvingResult:
    """Compute-normalized sublayer carving result with physically pruned module and spec."""

    pruned_model: Any
    carved_spec: ArchSpec | None
    params_before: int
    params_after: int
    flops_before: int
    flops_after: int
    flops_reduction_fraction: float
    measured_output_drift: float
    carved_nodes: tuple[str, ...]
    sublayer_importances: tuple[SublayerImportance, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "carved_spec": None if self.carved_spec is None else self.carved_spec.to_json(),
            "params_before": self.params_before,
            "params_after": self.params_after,
            "flops_before": self.flops_before,
            "flops_after": self.flops_after,
            "flops_reduction_fraction": self.flops_reduction_fraction,
            "measured_output_drift": self.measured_output_drift,
            "carved_nodes": list(self.carved_nodes),
            "sublayer_importances": [s.to_json() for s in self.sublayer_importances],
        }


def _count_unique_params(module: Any) -> int:
    seen: set[tuple[int, int, str]] = set()
    total = 0
    for p in module.parameters():
        key = (int(p.data_ptr()), int(p.numel()), str(p.device))
        if key not in seen:
            seen.add(key)
            total += int(p.numel())
    return total


def _vec_l2_pow2(vec: np.ndarray[Any, np.dtype[np.float64]]) -> tuple[float, int]:
    """Return ``(mantissa, exp)`` such that ``||vec||_2 == mantissa * 2**exp`` without overflow."""
    max_abs = float(np.max(np.abs(vec))) if vec.size > 0 else 0.0
    if max_abs == 0.0:
        return 0.0, 0
    e_s, scale = _pow2_exp(max_abs)
    scaled = vec / scale
    try:
        sum_sq = math.fsum(float(v * v) for v in scaled.tolist())
    except OverflowError as exc:
        raise ArchError("output drift L2 norm overflowed float64", code="arch.overflow") from exc
    norm_s = math.sqrt(sum_sq)
    m, e_m = math.frexp(norm_s)
    return m, e_s + e_m


def _normalized_l2_drift(y_ref: Any, y_pert: Any, torch_mod: Any) -> float:
    """Scale-invariant normalized L2 output drift ``||y_pert - y_ref||_2 / ||y_ref||_2``."""
    if not isinstance(y_ref, torch_mod.Tensor) or not isinstance(y_pert, torch_mod.Tensor):
        raise ArchError(
            "model must return a torch.Tensor on calibration_inputs",
            code="arch.invalid",
        )
    if tuple(y_ref.shape) != tuple(y_pert.shape):
        raise ArchError(
            f"bypassed output shape {tuple(y_pert.shape)} != baseline shape {tuple(y_ref.shape)}",
            code="arch.dim_mismatch",
        )
    ref_np = y_ref.detach().cpu().to(torch_mod.float64).numpy().reshape(-1)
    pert_np = y_pert.detach().cpu().to(torch_mod.float64).numpy().reshape(-1)
    if not (bool(np.isfinite(ref_np).all()) and bool(np.isfinite(pert_np).all())):
        raise ArchError("model produced non-finite calibration outputs", code="arch.invalid")

    if ref_np.size == 0:
        return 0.0

    # Compute (diff_m, diff_e) and (ref_m, ref_e) independently via power-of-2 exponent tracking
    with np.errstate(over="ignore"):
        diff = pert_np - ref_np
    if bool(np.isfinite(diff).all()):
        diff_m, diff_e = _vec_l2_pow2(diff)
    else:
        half_diff = (pert_np * 0.5) - (ref_np * 0.5)
        diff_m, diff_e = _vec_l2_pow2(half_diff)
        diff_e += 1

    if diff_m == 0.0:
        return 0.0

    ref_m, ref_e = _vec_l2_pow2(ref_np)
    if ref_m == 0.0:
        return _safe_ldexp(diff_m, diff_e, "output drift")

    rm, re = math.frexp(diff_m / ref_m)
    total_exp = re + diff_e - ref_e
    if total_exp > 1024:
        raise ArchError("output drift overflowed float64", code="arch.overflow")
    drift = _safe_ldexp(rm, total_exp, "output drift")
    if drift == 0.0:
        # Never return 0.0 when diff is strictly non-zero
        return math.nextafter(0.0, 1.0)
    return drift


def _estimate_leaf_flops(mod: Any, inputs: tuple[Any, ...], output: Any, torch_mod: Any) -> int:
    nn = torch_mod.nn
    if isinstance(mod, nn.Linear) and inputs and isinstance(inputs[0], torch_mod.Tensor):
        x = inputs[0]
        in_f = int(mod.in_features)
        out_f = int(mod.out_features)
        tokens = int(x.numel()) // max(1, in_f)
        return 2 * tokens * in_f * out_f
    if isinstance(mod, nn.Conv1d | nn.Conv2d | nn.Conv3d) and isinstance(output, torch_mod.Tensor):
        k_prod = math.prod(int(k) for k in mod.kernel_size)
        in_per_g = int(mod.in_channels) // max(1, int(mod.groups))
        return 2 * int(output.numel()) * in_per_g * k_prod
    if isinstance(mod, nn.LayerNorm) and isinstance(output, torch_mod.Tensor):
        return 5 * int(output.numel())
    # Custom parameter-bearing leaf (e.g., RMSNorm or custom Parameter layer)
    direct_params = sum(int(p.numel()) for p in mod.parameters(recurse=False))
    if direct_params > 0 and isinstance(output, torch_mod.Tensor):
        lead = int(output.numel()) // max(1, int(output.shape[-1]))
        return max(1, 2 * lead * direct_params)
    return 0


def _measure_model_and_sublayer_flops(
    model: Any,
    calibration_inputs: Any,
    sublayer_modules: Mapping[str, Any],
    torch_mod: Any,
) -> tuple[Any, int, dict[str, int]]:
    """Run one ``torch.no_grad()`` pass measuring baseline output, total, and sublayer FLOPs."""
    total_flops = 0
    per_sublayer_flops: dict[str, int] = {k: 0 for k in sublayer_modules}

    # Map each leaf module id -> list of owning candidate sublayer names
    leaf_owners: dict[int, list[str]] = {}
    for sname, smod in sublayer_modules.items():
        for sub in smod.modules():
            if len(list(sub.children())) == 0 or any(True for _ in sub.parameters(recurse=False)):
                leaf_owners.setdefault(id(sub), []).append(sname)

    hooks: list[Any] = []
    hooked_ids: set[int] = set()

    def _register_leaf(mod: Any) -> None:
        mid = id(mod)
        if mid in hooked_ids:
            return
        is_leaf = len(list(mod.children())) == 0
        has_direct_p = any(True for _ in mod.parameters(recurse=False))
        if not (is_leaf or has_direct_p):
            return
        hooked_ids.add(mid)

        def _hook(m: Any, inp: tuple[Any, ...], out: Any) -> None:
            nonlocal total_flops
            fl = _estimate_leaf_flops(m, inp, out, torch_mod)
            if fl > 0:
                total_flops += fl
                for owner in leaf_owners.get(id(m), ()):
                    per_sublayer_flops[owner] += fl

        hooks.append(mod.register_forward_hook(_hook))

    for mod in model.modules():
        _register_leaf(mod)

    try:
        with torch_mod.no_grad():
            y_ref = _call_model(model, calibration_inputs)
    finally:
        for h in hooks:
            h.remove()

    # Guarantee every parametric sublayer has positive compute cost proxy
    for sname, smod in sublayer_modules.items():
        if per_sublayer_flops[sname] == 0:
            pc = _count_unique_params(smod)
            if pc > 0:
                per_sublayer_flops[sname] = 2 * pc
                total_flops += 2 * pc

    return y_ref, total_flops, per_sublayer_flops


def _find_dag_bypass_candidates(
    spec: ArchSpec,
    allowed_names: set[str] | None = None,
) -> list[tuple[str, str, str, str | None]]:
    """Return bypassable DAG entries as ``(node_id, op_kind, bypass_src, paired_add_id)``.

    Handles BOTH:
    * Pattern 1: explicit ``add`` residual branch ``add(src, sub(src))`` (carves both ``sub`` and
      ``add``, rewiring consumers of ``add`` directly to ``src``).
    * Pattern 2: direct single-input shape-preserving block ``sub(src)`` with ``in_dim == out_dim``
      (carves ``sub`` and rewires consumers of ``sub`` to ``src``).
    """
    node_map = spec.node_map()
    consumers: dict[str, list[BlockSpec]] = {n.node_id: [] for n in spec.nodes}
    for n in spec.nodes:
        for src in n.inputs:
            if src in consumers:
                consumers[src].append(n)

    candidates: list[tuple[str, str, str, str | None]] = []
    for nid in spec.topological_order:
        if allowed_names is not None and nid not in allowed_names:
            continue
        node = node_map[nid]
        if node.op_kind in ("add", "concat", "pocs_circuit"):
            continue
        if len(node.inputs) != 1 or node.in_dim != node.out_dim:
            continue
        if node.param_count() == 0:
            continue
        src = node.inputs[0]
        cons = consumers[nid]
        paired_add: str | None = None
        if (
            nid != spec.output_node
            and len(cons) == 1
            and cons[0].op_kind == "add"
            and len(cons[0].inputs) == 2
            and set(cons[0].inputs) == {src, nid}
        ):
            paired_add = cons[0].node_id
        candidates.append((nid, node.op_kind, src, paired_add))
    return candidates


def _resolve_remap(name: str, remap: Mapping[str, str]) -> str:
    cur = name
    visited: set[str] = set()
    while cur in remap and cur not in visited:
        visited.add(cur)
        cur = remap[cur]
    return cur


def _build_carved_spec(
    spec: ArchSpec,
    carved_entries: Sequence[tuple[str, str, str, str | None]],
) -> ArchSpec | None:
    """Remove carved entries from ``spec`` cleanly, returning ``None`` if DAG would become empty."""
    if not carved_entries:
        return spec
    removed: set[str] = set()
    remap: dict[str, str] = {}
    for nid, _op, src, paired_add in carved_entries:
        removed.add(nid)
        if paired_add is not None:
            removed.add(paired_add)
            remap[paired_add] = src
        else:
            remap[nid] = src

    remaining_nodes: list[BlockSpec] = []
    remaining_ids: set[str] = set()
    for node in spec.nodes:
        if node.node_id in removed:
            continue
        new_inputs = tuple(_resolve_remap(inp, remap) for inp in node.inputs)
        if new_inputs != node.inputs:
            remaining_nodes.append(
                BlockSpec(
                    node_id=node.node_id,
                    op_kind=node.op_kind,
                    inputs=new_inputs,
                    in_dim=node.in_dim,
                    out_dim=node.out_dim,
                    config=node.config,
                )
            )
        else:
            remaining_nodes.append(node)
        remaining_ids.add(node.node_id)

    if not remaining_nodes:
        return None
    new_output = _resolve_remap(spec.output_node, remap)
    if new_output not in remaining_ids:
        return None
    return ArchSpec(
        name=f"{spec.name}_carved",
        modalities=spec.modalities,
        nodes=tuple(remaining_nodes),
        output_node=new_output,
    )


def _dag_forward_with_bypasses(
    model: Any,
    calibration_inputs: Any,
    carved_entries: Sequence[tuple[str, str, str, str | None]],
    torch_mod: Any,
) -> Any:
    """Execute a ``DAGModule`` under ``torch.no_grad()`` bypassing ``carved_entries`` exactly."""
    spec: ArchSpec = model.spec
    node_map = spec.node_map()
    mod_names = tuple(m.name for m in spec.modalities)
    if isinstance(calibration_inputs, Mapping):
        values: dict[str, Any] = dict(calibration_inputs)
    elif isinstance(calibration_inputs, torch_mod.Tensor) and len(mod_names) == 1:
        values = {mod_names[0]: calibration_inputs}
    else:
        raise ArchError(
            "calibration_inputs must be a torch.Tensor (single-modality) or modality dict",
            code="arch.invalid",
        )

    skip_nodes: set[str] = set()
    bypass_to: dict[str, str] = {}
    for nid, _op, src, paired_add in carved_entries:
        skip_nodes.add(nid)
        if paired_add is not None:
            skip_nodes.add(paired_add)
            bypass_to[paired_add] = src
        else:
            bypass_to[nid] = src

    with torch_mod.no_grad():
        for nid in spec.topological_order:
            if nid in bypass_to:
                values[nid] = values[bypass_to[nid]]
                continue
            if nid in skip_nodes:
                continue
            node = node_map[nid]
            blk = model.blocks[nid]
            in_tensors = [values[src] for src in node.inputs]
            values[nid] = blk(*in_tensors)

    return values[spec.output_node]


def _copy_dag_weights(src_dag: Any, dst_dag: Any) -> None:
    """Copy exact weights and buffers from ``src_dag`` to ``dst_dag`` for all surviving nodes."""
    for nid in dst_dag.spec.topological_order:
        src_blk = src_dag.blocks[nid]
        dst_blk = dst_dag.blocks[nid]
        if (
            hasattr(src_blk, "memory_bank")
            and hasattr(dst_blk, "set_memory_bank")
            and tuple(src_blk.memory_bank.shape) != tuple(dst_blk.memory_bank.shape)
        ):
            dst_blk.set_memory_bank(src_blk.memory_bank.detach().clone())
        dst_blk.load_state_dict(src_blk.state_dict())


def _infer_module_dtype(module: Any, torch_mod: Any) -> Any:
    for p in module.parameters():
        if p.is_floating_point():
            return p.dtype
    for b in module.buffers():
        if b.is_floating_point():
            return b.dtype
    return torch_mod.float32


def _infer_module_device(module: Any, torch_mod: Any) -> Any:
    for p in module.parameters():
        return p.device
    for b in module.buffers():
        return b.device
    return torch_mod.device("cpu")


def _discover_non_dag_candidates(
    model: Any,
    sublayer_names: Sequence[str] | None,
    torch_mod: Any,
) -> list[tuple[str, Any]]:
    nn = torch_mod.nn
    if sublayer_names is not None:
        out: list[tuple[str, Any]] = []
        for name in sublayer_names:
            try:
                sub = model.get_submodule(name)
            except AttributeError as exc:
                raise ArchError(
                    f"sublayer {name!r} not found in model",
                    code="arch.missing_node",
                ) from exc
            out.append((name, sub))
        return out

    if isinstance(model, nn.Sequential):
        return list(model.named_children())

    # Look for a Sequential or ModuleList child container (common residual-block pattern)
    container_cands: list[tuple[str, Any]] = []
    for cname, child in model.named_children():
        if isinstance(child, nn.Sequential | nn.ModuleList):
            for idx_name, item in child.named_children():
                container_cands.append((f"{cname}.{idx_name}", item))
    if container_cands:
        return container_cands

    return list(model.named_children())


def _physically_prune_non_dag(
    model: Any,
    carved_names: Sequence[str],
    torch_mod: Any,
) -> Any:
    nn = torch_mod.nn
    pruned = copy.deepcopy(model)
    carved_set = set(carved_names)
    if not carved_set:
        return pruned

    # Group carved paths by parent path so Sequential / ModuleList containers are physically shrunk
    by_parent: dict[str, set[str]] = {}
    for full_name in carved_names:
        if "." in full_name:
            p_path, attr = full_name.rsplit(".", 1)
        else:
            p_path, attr = "", full_name
        by_parent.setdefault(p_path, set()).add(attr)

    # Prune deepest containers first so nested edits apply before any ancestor container rebuilds
    ordered_parents = sorted(
        by_parent.items(),
        key=lambda kv: (kv[0] == "", -kv[0].count("."), kv[0]),
    )
    for p_path, attrs in ordered_parents:
        parent = pruned if p_path == "" else pruned.get_submodule(p_path)
        if isinstance(parent, nn.Sequential):
            kept_seq = nn.Sequential(
                OrderedDict((k, ch) for k, ch in parent.named_children() if k not in attrs)
            )
            if p_path == "":
                pruned = kept_seq
                continue
            gp_path, p_attr = p_path.rsplit(".", 1) if "." in p_path else ("", p_path)
            gp = pruned if gp_path == "" else pruned.get_submodule(gp_path)
            setattr(gp, p_attr, kept_seq)
        elif isinstance(parent, nn.ModuleList):
            kept_list = nn.ModuleList(
                [ch for idx_k, ch in parent.named_children() if idx_k not in attrs]
            )
            if p_path == "":
                pruned = kept_list
                continue
            gp_path, p_attr = p_path.rsplit(".", 1) if "." in p_path else ("", p_path)
            gp = pruned if gp_path == "" else pruned.get_submodule(gp_path)
            setattr(gp, p_attr, kept_list)
        else:
            for attr in attrs:
                setattr(parent, attr, nn.Identity())

    return pruned


def carve_sublayers(
    model: Any,
    calibration_inputs: Any,
    *,
    spec: ArchSpec | None = None,
    target_flops_reduction: float | None = None,
    max_carve_count: int | None = None,
    max_output_drift: float | None = None,
    sublayer_names: Sequence[str] | None = None,
) -> CarvingResult:
    """Compute-normalized gradient-free sublayer carving with true joint drift verification.

    Runs strictly under ``torch.no_grad()`` (zero backpropagation), scoring every candidate
    residual/bypassable sublayer by ``importance_per_flop = drift / max(flops, 1e-12)``.
    Greedily carves lowest-score sublayers while re-evaluating true joint multi-sublayer drift
    against ``max_output_drift`` and returns a genuinely pruned smaller/faster ``nn.Module``
    (and carved :class:`~arah.arch.spec.ArchSpec` when available).
    """
    import torch

    if not isinstance(model, torch.nn.Module):
        raise ArchError(
            f"model must be a torch.nn.Module, got {type(model).__name__}",
            code="arch.invalid",
        )
    if spec is not None and not isinstance(spec, ArchSpec):
        raise ArchError(
            f"spec must be an ArchSpec or None, got {type(spec).__name__}",
            code="arch.invalid",
        )
    target_red: float | None = None
    if target_flops_reduction is not None:
        target_red = _req_nonneg_float(target_flops_reduction, "target_flops_reduction")
        if target_red > 1.0:
            raise ArchError(
                f"target_flops_reduction must be in [0, 1], got {target_red!r}",
                code="arch.invalid",
            )
    max_carve: int | None = (
        None
        if max_carve_count is None
        else _req_int(max_carve_count, "max_carve_count", min_value=0)
    )
    max_drift: float | None = (
        None
        if max_output_drift is None
        else _req_nonneg_float(max_output_drift, "max_output_drift")
    )
    if target_red is None and max_carve is None and max_drift is None:
        max_drift = 0.05

    req_names: tuple[str, ...] | None = None
    if sublayer_names is not None:
        if isinstance(sublayer_names, str | bytes) or not isinstance(sublayer_names, Sequence):
            raise ArchError("sublayer_names must be a sequence of str", code="arch.invalid")
        if len(sublayer_names) == 0:
            raise ArchError("sublayer_names must not be empty", code="arch.invalid")
        seen_sublayers: set[str] = set()
        parsed_sublayers: list[str] = []
        for i, s in enumerate(sublayer_names):
            name_s = _req_nonempty_str(s, f"sublayer_names[{i}]")
            if name_s in seen_sublayers:
                raise ArchError(
                    f"duplicate sublayer name {name_s!r} in sublayer_names",
                    code="arch.invalid",
                )
            seen_sublayers.add(name_s)
            parsed_sublayers.append(name_s)
        req_names = tuple(parsed_sublayers)

    is_dag = isinstance(model, DAGModule)
    effective_spec: ArchSpec | None = None
    dag_blocks: Mapping[str, Any] = {}
    if isinstance(model, DAGModule):
        dag_spec: ArchSpec = model.spec
        if spec is not None and spec.digest != dag_spec.digest:
            raise ArchError(
                "supplied spec digest does not match DAGModule.spec.digest",
                code="arch.invalid",
            )
        effective_spec = dag_spec
        dag_blocks = model.blocks
    elif spec is not None:
        effective_spec = None  # non-DAG PyTorch module has no DAG block map

    params_before = _count_unique_params(model)

    if is_dag:
        assert effective_spec is not None
        node_map = effective_spec.node_map()
        allowed_set: set[str] | None = None
        if req_names is not None:
            for rname in req_names:
                if rname not in node_map:
                    raise ArchError(
                        f"sublayer {rname!r} not found in ArchSpec {effective_spec.name!r}",
                        code="arch.missing_node",
                    )
            allowed_set = set(req_names)

        dag_cands = _find_dag_bypass_candidates(effective_spec, allowed_names=allowed_set)
        sub_mods = {nid: dag_blocks[nid] for nid, _, _, _ in dag_cands}
        y_ref, flops_before, per_flops = _measure_model_and_sublayer_flops(
            model, calibration_inputs, sub_mods, torch
        )

        # Score each candidate individually under torch.no_grad()
        scored_dag: list[tuple[tuple[str, str, str, str | None], int, int, float, float]] = []
        for entry in dag_cands:
            nid, _op, _src, _add = entry
            y_pert = _dag_forward_with_bypasses(model, calibration_inputs, (entry,), torch)
            drift_i = _normalized_l2_drift(y_ref, y_pert, torch)
            fl_i = per_flops[nid]
            p_i = node_map[nid].param_count()
            cost_i = float(fl_i) if fl_i > 0 else float(p_i)
            ipf_i = _canonical_zero(drift_i / max(cost_i, 1e-12))
            scored_dag.append((entry, p_i, fl_i, drift_i, ipf_i))

        scored_dag.sort(key=lambda t: (t[4], t[3], t[0][0]))

        carved_entries: list[tuple[str, str, str, str | None]] = []
        est_carved_flops = 0
        for entry, _p_i, fl_i, _drift_i, _ipf_i in scored_dag:
            if max_carve is not None and len(carved_entries) >= max_carve:
                break
            if target_red is not None and (
                target_red == 0.0
                or (
                    flops_before > 0
                    and (float(est_carved_flops) / float(flops_before)) >= target_red
                )
            ):
                break
            trial = [*carved_entries, entry]
            if _build_carved_spec(effective_spec, trial) is None:
                continue
            y_joint = _dag_forward_with_bypasses(model, calibration_inputs, trial, torch)
            joint_drift = _normalized_l2_drift(y_ref, y_joint, torch)
            if max_drift is not None and joint_drift > max_drift:
                continue
            carved_entries = trial
            est_carved_flops += fl_i

        carved_set = {e[0] for e in carved_entries}
        carved_spec = _build_carved_spec(effective_spec, carved_entries)
        assert carved_spec is not None

        orig_dtype = _infer_module_dtype(model, torch)
        orig_device = _infer_module_device(model, torch)
        pruned_model = build_module(carved_spec, seed=0, dtype=orig_dtype)
        if orig_device != torch.device("cpu"):
            pruned_model = pruned_model.to(device=orig_device)
        _copy_dag_weights(model, pruned_model)
        pruned_model.train(model.training)

        y_pruned, flops_after, _ = _measure_model_and_sublayer_flops(
            pruned_model, calibration_inputs, {}, torch
        )
        measured_drift = _normalized_l2_drift(y_ref, y_pruned, torch)
        params_after = _count_unique_params(pruned_model)
        red_frac = (
            0.0
            if flops_before == 0
            else _canonical_zero(max(0.0, float(flops_before - flops_after) / float(flops_before)))
        )

        importances = tuple(
            SublayerImportance(
                node_id=entry[0],
                op_kind=entry[1],
                param_count=p_i,
                flops=fl_i,
                individual_drift=drift_i,
                importance_per_flop=ipf_i,
                carved=(entry[0] in carved_set),
            )
            for entry, p_i, fl_i, drift_i, ipf_i in scored_dag
        )
        return CarvingResult(
            pruned_model=pruned_model,
            carved_spec=carved_spec,
            params_before=params_before,
            params_after=params_after,
            flops_before=flops_before,
            flops_after=flops_after,
            flops_reduction_fraction=red_frac,
            measured_output_drift=measured_drift,
            carved_nodes=tuple(e[0] for e in carved_entries),
            sublayer_importances=importances,
        )

    # Non-DAG PyTorch nn.Module path (nn.Sequential / residual blocks / ModuleList)
    raw_cands = _discover_non_dag_candidates(model, req_names, torch)
    shape_match: dict[str, bool] = {}
    shape_hooks: list[Any] = []
    for cname, cmod in raw_cands:

        def _make_shape_hook(name_key: str) -> Callable[[Any, tuple[Any, ...], Any], None]:
            def _h(_m: Any, inp: tuple[Any, ...], out: Any) -> None:
                if (
                    len(inp) == 1
                    and isinstance(inp[0], torch.Tensor)
                    and isinstance(out, torch.Tensor)
                    and tuple(inp[0].shape) == tuple(out.shape)
                ):
                    shape_match[name_key] = True
                else:
                    shape_match[name_key] = False

            return _h

        shape_hooks.append(cmod.register_forward_hook(_make_shape_hook(cname)))

    cand_map = {cname: cmod for cname, cmod in raw_cands}
    try:
        y_ref, flops_before, per_flops = _measure_model_and_sublayer_flops(
            model, calibration_inputs, cand_map, torch
        )
    finally:
        for sh in shape_hooks:
            sh.remove()

    bypassable = [
        (cname, cmod)
        for cname, cmod in raw_cands
        if shape_match.get(cname, False) and _count_unique_params(cmod) > 0
    ]

    def _eval_non_dag_carve(names_to_carve: Sequence[str]) -> Any:
        trial_model = _physically_prune_non_dag(model, names_to_carve, torch)
        with torch.no_grad():
            return _call_model(trial_model, calibration_inputs)

    scored_mod: list[tuple[str, str, int, int, float, float]] = []
    for cname, cmod in bypassable:
        y_pert = _eval_non_dag_carve((cname,))
        drift_i = _normalized_l2_drift(y_ref, y_pert, torch)
        fl_i = per_flops[cname]
        p_i = _count_unique_params(cmod)
        cost_i = float(fl_i) if fl_i > 0 else float(p_i)
        ipf_i = _canonical_zero(drift_i / max(cost_i, 1e-12))
        scored_mod.append((cname, type(cmod).__name__, p_i, fl_i, drift_i, ipf_i))

    scored_mod.sort(key=lambda t: (t[5], t[4], t[0]))

    carved_names: list[str] = []
    est_carved_flops = 0
    for cname, _opk, _p_i, fl_i, _drift_i, _ipf_i in scored_mod:
        if max_carve is not None and len(carved_names) >= max_carve:
            break
        if target_red is not None and (
            target_red == 0.0
            or (flops_before > 0 and (float(est_carved_flops) / float(flops_before)) >= target_red)
        ):
            break
        trial_names = [*carved_names, cname]
        y_joint = _eval_non_dag_carve(trial_names)
        joint_drift = _normalized_l2_drift(y_ref, y_joint, torch)
        if max_drift is not None and joint_drift > max_drift:
            continue
        carved_names = trial_names
        est_carved_flops += fl_i

    carved_name_set = set(carved_names)
    pruned_model = _physically_prune_non_dag(model, carved_names, torch)
    y_pruned, flops_after, _ = _measure_model_and_sublayer_flops(
        pruned_model, calibration_inputs, {}, torch
    )
    measured_drift = _normalized_l2_drift(y_ref, y_pruned, torch)
    params_after = _count_unique_params(pruned_model)
    red_frac = (
        0.0
        if flops_before == 0
        else _canonical_zero(max(0.0, float(flops_before - flops_after) / float(flops_before)))
    )

    importances = tuple(
        SublayerImportance(
            node_id=cname,
            op_kind=opk,
            param_count=p_i,
            flops=fl_i,
            individual_drift=drift_i,
            importance_per_flop=ipf_i,
            carved=(cname in carved_name_set),
        )
        for cname, opk, p_i, fl_i, drift_i, ipf_i in scored_mod
    )
    return CarvingResult(
        pruned_model=pruned_model,
        carved_spec=None,
        params_before=params_before,
        params_after=params_after,
        flops_before=flops_before,
        flops_after=flops_after,
        flops_reduction_fraction=red_frac,
        measured_output_drift=measured_drift,
        carved_nodes=tuple(carved_names),
        sublayer_importances=importances,
    )


# --------------------------------------------------------------------------- 8. Speculative Decode


_PROB_TOL = 1e-6


def _validate_prob_dist(
    raw: Any,
    name: str,
    *,
    expected_vocab: int | None = None,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    arr = _to_real_ndarray(raw, name, allowed_ndims=(1,))
    if bool(np.any(arr < 0.0)):
        raise ArchError(
            f"{name} must have nonnegative probabilities",
            code="arch.invalid_distribution",
        )
    if expected_vocab is not None and int(arr.shape[0]) != expected_vocab:
        raise ArchError(
            f"{name} vocab size {int(arr.shape[0])} != expected {expected_vocab}",
            code="arch.dim_mismatch",
        )
    try:
        total = math.fsum(arr.tolist())
    except OverflowError as exc:
        raise ArchError(
            f"{name} sum overflowed float64",
            code="arch.invalid_distribution",
        ) from exc
    if not math.isfinite(total) or abs(total - 1.0) > _PROB_TOL:
        raise ArchError(
            f"{name} sums to {total!r}, expected 1.0 within {_PROB_TOL}",
            code="arch.invalid_distribution",
        )
    return arr / total


def _sample_categorical(
    probs: np.ndarray[Any, np.dtype[np.float64]],
    rng: np.random.Generator,
) -> int:
    u = float(rng.random())
    cdf = 0.0
    last_pos = int(probs.shape[0]) - 1
    for idx, p in enumerate(probs.tolist()):
        if p > 0.0:
            last_pos = idx
        cdf += p
        if u < cdf:
            return idx
    return last_pos


@dataclass(frozen=True)
class SpeculativeDecodeResult:
    """Exact lossless speculative decoding trace and distribution-preservation certificate."""

    tokens: tuple[int, ...]
    n_steps: int
    total_draft_tokens: int
    total_accepted_draft_tokens: int
    empirical_acceptance_rate: float
    mean_tokens_per_step: float
    theoretical_tv_distance: float
    gamma_used: int
    distribution_exact: bool = True
    plan: SpeculativeDecodingPlan | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "tokens": list(self.tokens),
            "n_steps": self.n_steps,
            "total_draft_tokens": self.total_draft_tokens,
            "total_accepted_draft_tokens": self.total_accepted_draft_tokens,
            "empirical_acceptance_rate": self.empirical_acceptance_rate,
            "mean_tokens_per_step": self.mean_tokens_per_step,
            "theoretical_tv_distance": self.theoretical_tv_distance,
            "gamma_used": self.gamma_used,
            "distribution_exact": self.distribution_exact,
            "plan": None if self.plan is None else self.plan.to_json(),
        }


class LosslessSpeculativeDecoder:
    """Exact lossless speculative decoder (Leviathan et al. 2023 / Chen et al. 2023).

    Drafts ``gamma`` tokens from ``draft_probs_fn`` (or auto-selects optimal ``gamma`` via
    :func:`arah.tgt.roofline.speculative_decoding_plan`), verifies them in one target batch,
    accepts each draft token ``x_i`` with probability ``min(1, p(x_i) / q(x_i))``, and upon first
    rejection resamples from the exact normalized residual distribution
    ``max(0, p - q) / sum(max(0, p - q))`` (or samples a bonus token from ``p`` when all draft
    tokens are accepted). Provably samples from the exact target distribution ``p``.
    """

    def __init__(
        self,
        draft_probs_fn: Callable[[tuple[int, ...]], Any],
        target_probs_fn: Callable[[tuple[int, ...]], Any],
        *,
        gamma: int | None = None,
        draft_latency_ms: float | None = None,
        target_latency_ms: float | None = None,
        estimated_alpha: float | None = None,
        max_gamma: int = 16,
        seed: int = 0,
    ) -> None:
        if not callable(draft_probs_fn):
            raise ArchError("draft_probs_fn must be callable", code="arch.invalid")
        if not callable(target_probs_fn):
            raise ArchError("target_probs_fn must be callable", code="arch.invalid")
        seed_int = _req_int(seed, "seed", min_value=0)
        max_gamma_int = _req_int(max_gamma, "max_gamma", min_value=0)

        plan_args = (draft_latency_ms, target_latency_ms, estimated_alpha)
        any_plan = any(a is not None for a in plan_args)
        all_plan = all(a is not None for a in plan_args)
        if any_plan and not all_plan:
            raise ArchError(
                "pass all three of draft_latency_ms, target_latency_ms, and estimated_alpha "
                "together, or none of them",
                code="arch.invalid",
            )

        plan_obj: SpeculativeDecodingPlan | None = None
        if all_plan:
            assert draft_latency_ms is not None
            assert target_latency_ms is not None
            assert estimated_alpha is not None
            from arah.tgt.roofline import speculative_decoding_plan

            try:
                plan_obj = speculative_decoding_plan(
                    estimated_alpha,
                    draft_latency_ms,
                    target_latency_ms,
                    max_gamma=max_gamma_int,
                )
            except TargetError as exc:
                raise ArchError(str(exc), code="arch.invalid") from exc

        if gamma is None:
            gamma_used = 4 if plan_obj is None else plan_obj.optimal_gamma
        else:
            gamma_used = _req_int(gamma, "gamma", min_value=0)

        self.draft_probs_fn = draft_probs_fn
        self.target_probs_fn = target_probs_fn
        self.gamma_used = gamma_used
        self.seed = seed_int
        self.plan = plan_obj

    def decode(
        self,
        prompt: Sequence[int] = (),
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        seed: int | None = None,
    ) -> SpeculativeDecodeResult:
        """Generate up to ``max_new_tokens`` tokens sampling from the exact target distribution."""
        if isinstance(prompt, str | bytes) or not isinstance(prompt, Sequence):
            raise ArchError("prompt must be a sequence of token ints", code="arch.invalid")
        prefix_list = [_req_int(tok, f"prompt[{i}]", min_value=0) for i, tok in enumerate(prompt)]
        n_new = _req_int(max_new_tokens, "max_new_tokens", min_value=1)
        eos_id = (
            None if eos_token_id is None else _req_int(eos_token_id, "eos_token_id", min_value=0)
        )
        run_seed = self.seed if seed is None else _req_int(seed, "seed", min_value=0)
        rng = np.random.default_rng(run_seed)

        generated: list[int] = []
        n_steps = 0
        total_draft = 0
        total_accepted = 0
        tv_terms: list[float] = []
        vocab_size: int | None = None

        while len(generated) < n_new:
            n_steps += 1
            remaining = n_new - len(generated)
            step_gamma = min(self.gamma_used, remaining)

            if step_gamma == 0:
                p0 = _validate_prob_dist(
                    self.target_probs_fn(tuple(prefix_list)),
                    "target_probs",
                    expected_vocab=vocab_size,
                )
                vocab_size = int(p0.shape[0])
                tok = _sample_categorical(p0, rng)
                generated.append(tok)
                prefix_list.append(tok)
                if eos_id is not None and tok == eos_id:
                    break
                continue

            # 1. Draft step_gamma tokens sequentially from q
            draft_tokens: list[int] = []
            draft_dists: list[np.ndarray[Any, np.dtype[np.float64]]] = []
            draft_prefixes: list[tuple[int, ...]] = []
            work_prefix = list(prefix_list)
            for _ in range(step_gamma):
                pref_t = tuple(work_prefix)
                q_i = _validate_prob_dist(
                    self.draft_probs_fn(pref_t),
                    "draft_probs",
                    expected_vocab=vocab_size,
                )
                vocab_size = int(q_i.shape[0])
                x_i = _sample_categorical(q_i, rng)
                draft_prefixes.append(pref_t)
                draft_dists.append(q_i)
                draft_tokens.append(x_i)
                work_prefix.append(x_i)
            bonus_prefix = tuple(work_prefix)
            total_draft += step_gamma

            # 2. Verify all step_gamma + 1 positions in one target batch
            need_bonus = remaining > step_gamma
            verify_prefixes = [*draft_prefixes, bonus_prefix] if need_bonus else draft_prefixes
            target_dists = [
                _validate_prob_dist(
                    self.target_probs_fn(pref_t),
                    "target_probs",
                    expected_vocab=vocab_size,
                )
                for pref_t in verify_prefixes
            ]

            for q_i, p_i in zip(draft_dists, target_dists[:step_gamma], strict=True):
                tv_i = 0.5 * math.fsum(
                    abs(a - b) for a, b in zip(p_i.tolist(), q_i.tolist(), strict=True)
                )
                tv_terms.append(tv_i)

            # 3. Exact accept/reject and normalized residual resampling
            rejected = False
            hit_eos = False
            for i in range(step_gamma):
                x_i = draft_tokens[i]
                q_i = draft_dists[i]
                p_i = target_dists[i]
                q_x = float(q_i[x_i])
                p_x = float(p_i[x_i])

                accept_prob = 1.0 if p_x >= q_x else (p_x / q_x if q_x > 0.0 else 0.0)
                if accept_prob >= 1.0 or float(rng.random()) < accept_prob:
                    total_accepted += 1
                    generated.append(x_i)
                    prefix_list.append(x_i)
                    if eos_id is not None and x_i == eos_id:
                        hit_eos = True
                        break
                    if len(generated) >= n_new:
                        break
                else:
                    resid = np.maximum(0.0, p_i - q_i)
                    resid_sum = math.fsum(resid.tolist())
                    resid_probs = (resid / resid_sum) if resid_sum > 0.0 else p_i
                    x_corr = _sample_categorical(resid_probs, rng)
                    generated.append(x_corr)
                    prefix_list.append(x_corr)
                    rejected = True
                    if eos_id is not None and x_corr == eos_id:
                        hit_eos = True
                    break

            if hit_eos or len(generated) >= n_new:
                break

            # 4. Bonus token when all step_gamma draft tokens were accepted
            if not rejected and need_bonus:
                p_bonus = target_dists[step_gamma]
                x_bonus = _sample_categorical(p_bonus, rng)
                generated.append(x_bonus)
                prefix_list.append(x_bonus)
                if eos_id is not None and x_bonus == eos_id:
                    break

        emp_acc = (
            0.0 if total_draft == 0 else _canonical_zero(float(total_accepted) / float(total_draft))
        )
        mean_tps = 0.0 if n_steps == 0 else _canonical_zero(float(len(generated)) / float(n_steps))
        mean_tv = (
            0.0 if not tv_terms else _canonical_zero(math.fsum(tv_terms) / float(len(tv_terms)))
        )

        return SpeculativeDecodeResult(
            tokens=tuple(generated),
            n_steps=n_steps,
            total_draft_tokens=total_draft,
            total_accepted_draft_tokens=total_accepted,
            empirical_acceptance_rate=emp_acc,
            mean_tokens_per_step=mean_tps,
            theoretical_tv_distance=mean_tv,
            gamma_used=self.gamma_used,
            distribution_exact=True,
            plan=self.plan,
        )


# --------------------------------------------------------------------------- 9. Active Synthesis


@dataclass(frozen=True)
class ArchitectureProposal:
    """Concrete, runnable candidate architecture mutation synthesized from bottleneck diagnosis."""

    proposal_id: str
    mutation_kind: ProposalMutationKind
    candidate_spec: ArchSpec
    rationale: str
    constructor_recipe: Mapping[str, Any]
    params_before: int
    params_after: int
    delta_params: int
    preserves_budget: bool
    priority_score: float

    def to_json(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "mutation_kind": self.mutation_kind,
            "candidate_spec": self.candidate_spec.to_json(),
            "rationale": self.rationale,
            "constructor_recipe": _thaw_json_value(self.constructor_recipe),
            "params_before": self.params_before,
            "params_after": self.params_after,
            "delta_params": self.delta_params,
            "preserves_budget": self.preserves_budget,
            "priority_score": self.priority_score,
        }


def _check_budget_preserved(
    params_before: int,
    params_after: int,
    target: TargetProfile | None,
    *,
    bytes_per_param: int = 4,
) -> bool:
    if target is not None and target.vram_bytes > 0:
        return (params_after * bytes_per_param) <= target.vram_bytes
    return params_after <= params_before


def _synth_widen_bottleneck(
    spec: ArchSpec,
    report: ArchitectureBottleneckReport,
) -> tuple[ArchSpec, dict[str, Any], str]:
    mult = report.recommended_width_multiplier or 1.5
    mult = max(1.15, float(mult))
    new_nodes: list[BlockSpec] = []
    widened_ids: list[str] = []

    for node in spec.nodes:
        cfg = dict(node.config)
        if node.op_kind in ("mlp", "glu", "ridge_skip", "exact_branch", "trmp"):
            old_h = int(cfg["hidden_dim"])
            new_h = max(old_h + 1, round(old_h * mult))
            cfg["hidden_dim"] = new_h
            new_nodes.append(
                BlockSpec(
                    node_id=node.node_id,
                    op_kind=node.op_kind,
                    inputs=node.inputs,
                    in_dim=node.in_dim,
                    out_dim=node.out_dim,
                    config=cfg,
                )
            )
            widened_ids.append(node.node_id)
        elif node.op_kind == "ssm":
            old_s = int(cfg["state_dim"])
            cfg["state_dim"] = max(old_s + 1, round(old_s * mult))
            new_nodes.append(
                BlockSpec(
                    node_id=node.node_id,
                    op_kind="ssm",
                    inputs=node.inputs,
                    in_dim=node.in_dim,
                    out_dim=node.out_dim,
                    config=cfg,
                )
            )
            widened_ids.append(node.node_id)
        else:
            new_nodes.append(node)

    if widened_ids:
        cand = ArchSpec(
            name=f"{spec.name}_widened",
            modalities=spec.modalities,
            nodes=tuple(new_nodes),
            output_node=spec.output_node,
        )
    else:
        # Pure linear / non-hidden DAG: upgrade first linear or add widened ridge_skip
        lin_nodes = [n for n in spec.nodes if n.op_kind == "linear"]
        if lin_nodes:
            target_n = lin_nodes[0]
            base_d = max(target_n.in_dim, target_n.out_dim)
            h_new = max(target_n.in_dim + 1, round(base_d * mult))
            upgraded = [
                BlockSpec(
                    node_id=n.node_id,
                    op_kind="mlp",
                    inputs=n.inputs,
                    in_dim=n.in_dim,
                    out_dim=n.out_dim,
                    config={
                        "hidden_dim": h_new,
                        "activation": "silu",
                        "bias": bool(n.config["bias"]),
                    },
                )
                if n.node_id == target_n.node_id
                else n
                for n in spec.nodes
            ]
            widened_ids.append(target_n.node_id)
            cand = ArchSpec(
                name=f"{spec.name}_widened",
                modalities=spec.modalities,
                nodes=tuple(upgraded),
                output_node=spec.output_node,
            )
        else:
            anchor = spec.output_node
            d_anchor = spec.node_map()[anchor].out_dim
            rid = _unique_node_id(spec, "widen_ridge")
            widened_ids.append(rid)
            cand = add_ridge_skip(
                spec,
                anchor,
                new_node_id=rid,
                hidden_dim=max(d_anchor + 1, round(d_anchor * mult)),
            )

    recipe = {
        "initializer": "spectral_initialize_student",
        "solver": "stream_ridge_fit",
        "width_multiplier": _canonical_zero(mult),
        "widened_nodes": widened_ids,
    }
    rationale = (
        f"Widen bottleneck hidden capacity by {mult:.2f}x across {widened_ids} to relieve "
        f"diagnosed capacity/rank starvation."
    )
    return cand, recipe, rationale


def _synth_insert_solved_residual(
    spec: ArchSpec,
    report: ArchitectureBottleneckReport,
) -> tuple[ArchSpec, dict[str, Any], str]:
    node_map = spec.node_map()
    # Prefer an affected node present in spec, else penultimate node (before readout head)
    anchor: str | None = None
    for f in report.bottlenecks:
        if f.kind in ("capacity_rank_starved", "representation_anisotropy"):
            for nid in f.affected_nodes:
                if nid in node_map:
                    anchor = nid
                    break
        if anchor is not None:
            break
    if anchor is None:
        out_node = node_map[spec.output_node]
        prev_nodes = [inp for inp in out_node.inputs if inp in node_map]
        anchor = prev_nodes[0] if prev_nodes else spec.output_node

    d = node_map[anchor].out_dim
    mult = report.recommended_width_multiplier or 1.5
    h_res = max(d, round(d * max(1.0, float(mult))))
    res_id = _unique_node_id(spec, "solved_res")
    add_id = _unique_node_id(spec, "solved_res_add")
    if add_id == res_id:
        add_id = f"{res_id}_add"

    res_blk = BlockSpec(
        node_id=res_id,
        op_kind="mlp",
        inputs=(anchor,),
        in_dim=d,
        out_dim=d,
        config={"hidden_dim": h_res, "activation": "silu", "bias": True},
    )
    add_blk = BlockSpec(
        node_id=add_id,
        op_kind="add",
        inputs=(anchor, res_id),
        in_dim=d,
        out_dim=d,
    )

    new_nodes: list[BlockSpec] = []
    for node in spec.nodes:
        if node.node_id == anchor:
            new_nodes.append(node)
            new_nodes.append(res_blk)
            new_nodes.append(add_blk)
        else:
            rewired = tuple(add_id if inp == anchor else inp for inp in node.inputs)
            if rewired != node.inputs:
                new_nodes.append(
                    BlockSpec(
                        node_id=node.node_id,
                        op_kind=node.op_kind,
                        inputs=rewired,
                        in_dim=node.in_dim,
                        out_dim=node.out_dim,
                        config=node.config,
                    )
                )
            else:
                new_nodes.append(node)

    new_output = add_id if spec.output_node == anchor else spec.output_node
    cand = ArchSpec(
        name=f"{spec.name}_solved_res",
        modalities=spec.modalities,
        nodes=tuple(new_nodes),
        output_node=new_output,
    )
    recipe = {
        "solver": "solve_residual_block",
        "anchor_node": anchor,
        "residual_node": res_id,
        "add_node": add_id,
        "hidden_dim": h_res,
        "activation": "silu",
    }
    rationale = (
        f"Insert closed-form nonlinear residual block {res_id!r} with additive skip {add_id!r} "
        f"after {anchor!r} to fit predictable residual structure via solve_residual_block."
    )
    return cand, recipe, rationale


def _synth_carve_and_reinvest(
    spec: ArchSpec,
    report: ArchitectureBottleneckReport,
    target: TargetProfile | None,
    *,
    bytes_per_param: int = 4,
) -> tuple[ArchSpec, dict[str, Any], str]:
    hw_exceeded = any(f.kind == "hardware_budget_exceeded" for f in report.bottlenecks)
    bypass_cands = _find_dag_bypass_candidates(spec)
    bypass_by_id = {e[0]: e for e in bypass_cands}

    # Prefer carving specifically flagged redundant nodes
    flagged_redundant: list[str] = []
    for f in report.bottlenecks:
        if f.kind == "redundant_depth":
            for nid in f.affected_nodes:
                if nid in bypass_by_id and nid not in flagged_redundant:
                    flagged_redundant.append(nid)

    carve_list: list[tuple[str, str, str, str | None]] = []
    if flagged_redundant:
        for nid in flagged_redundant:
            trial = [*carve_list, bypass_by_id[nid]]
            if _build_carved_spec(spec, trial) is not None:
                carve_list = trial
    elif bypass_cands:
        # Pick largest bypassable residual block(s) to carve
        node_map = spec.node_map()
        ordered = sorted(
            bypass_cands,
            key=lambda e: (-node_map[e[0]].param_count(), e[0]),
        )
        for entry in ordered:
            trial = [*carve_list, entry]
            built = _build_carved_spec(spec, trial)
            if built is None:
                continue
            carve_list = trial
            if not hw_exceeded or (
                target is not None and built.total_params() * bytes_per_param <= target.vram_bytes
            ):
                break

    carved_spec = _build_carved_spec(spec, carve_list) if carve_list else None
    carved_ids = [e[0] for e in carve_list]

    if carved_spec is not None and (
        carved_spec.nodes != spec.nodes or carved_spec.output_node != spec.output_node
    ):
        if not hw_exceeded:
            # Reinvest freed parameter budget into widening a surviving bottleneck block or glu
            freed = spec.total_params() - carved_spec.total_params()
            reinvested_node: str | None = None
            updated_nodes = list(carved_spec.nodes)
            for idx, node in enumerate(updated_nodes):
                if node.op_kind in ("mlp", "glu") and freed > 0:
                    bias = bool(node.config["bias"])
                    old_h = int(node.config["hidden_dim"])
                    per_h = (
                        (node.in_dim + node.out_dim + (1 if bias else 0))
                        if node.op_kind == "mlp"
                        else (2 * node.in_dim + node.out_dim + (2 if bias else 0))
                    )
                    add_h = freed // max(1, per_h)
                    if add_h >= 1:
                        cfg = dict(node.config)
                        cfg["hidden_dim"] = old_h + add_h
                        updated_nodes[idx] = BlockSpec(
                            node_id=node.node_id,
                            op_kind=node.op_kind,
                            inputs=node.inputs,
                            in_dim=node.in_dim,
                            out_dim=node.out_dim,
                            config=cfg,
                        )
                        reinvested_node = node.node_id
                        break
            cand = ArchSpec(
                name=f"{spec.name}_carve_reinvest",
                modalities=carved_spec.modalities,
                nodes=tuple(updated_nodes),
                output_node=carved_spec.output_node,
            )
            recipe: dict[str, Any] = {
                "operation": "carve_sublayers",
                "carved_nodes": carved_ids,
                "reinvested_node": reinvested_node,
                "quantization": "water_filling_bit_allocation",
            }
            rationale = (
                f"Carve redundant sublayer(s) {carved_ids} via carve_sublayers and reinvest "
                f"freed budget within original parameter ceiling."
            )
            return cand, recipe, rationale

        recipe = {
            "operation": "carve_sublayers",
            "carved_nodes": carved_ids,
            "quantization": "water_filling_bit_allocation",
        }
        rationale = (
            f"Carve sublayer(s) {carved_ids} via carve_sublayers and pair with "
            f"water_filling_bit_allocation to meet hardware VRAM budget."
        )
        return carved_spec, recipe, rationale

    # Fallback when no bypassable sublayer exists: shrink largest hidden_dim / compress mha->mla
    shrunk_nodes: list[BlockSpec] = []
    shrunk_ids: list[str] = []
    for node in spec.nodes:
        if node.op_kind in ("mlp", "glu", "ridge_skip", "exact_branch", "trmp"):
            old_h = int(node.config["hidden_dim"])
            new_h = max(1, old_h // 2)
            if new_h < old_h:
                cfg = dict(node.config)
                cfg["hidden_dim"] = new_h
                shrunk_nodes.append(
                    BlockSpec(
                        node_id=node.node_id,
                        op_kind=node.op_kind,
                        inputs=node.inputs,
                        in_dim=node.in_dim,
                        out_dim=node.out_dim,
                        config=cfg,
                    )
                )
                shrunk_ids.append(node.node_id)
                continue
        elif node.op_kind == "mha":
            shrunk_nodes.append(
                BlockSpec(
                    node_id=node.node_id,
                    op_kind="mla",
                    inputs=node.inputs,
                    in_dim=node.in_dim,
                    out_dim=node.out_dim,
                    config={
                        "n_heads": int(node.config["n_heads"]),
                        "latent_dim_dc": max(1, node.in_dim // 4),
                        "kv_dim": int(node.config["kv_dim"]),
                        "bias": bool(node.config["bias"]),
                    },
                )
            )
            shrunk_ids.append(node.node_id)
            continue
        shrunk_nodes.append(node)

    cand = ArchSpec(
        name=f"{spec.name}_budget_carved",
        modalities=spec.modalities,
        nodes=tuple(shrunk_nodes),
        output_node=spec.output_node,
    )
    recipe = {
        "operation": "carve_sublayers",
        "shrunk_nodes": shrunk_ids,
        "quantization": "water_filling_bit_allocation",
    }
    rationale = (
        f"Compress bottleneck widths/attention on {shrunk_ids or [spec.output_node]} and apply "
        f"water_filling_bit_allocation to satisfy hardware budget."
    )
    return cand, recipe, rationale


def _synth_replace_with_ssm(
    spec: ArchSpec,
    report: ArchitectureBottleneckReport,
) -> tuple[ArchSpec, dict[str, Any], str]:
    recipe: dict[str, Any]
    existing_ssm = [n for n in spec.nodes if n.op_kind == "ssm"]
    if existing_ssm:
        # Upgrade existing SSM nodes to ZOH with larger state_dim / safe dt
        updated: list[BlockSpec] = []
        upgraded_ids: list[str] = []
        for node in spec.nodes:
            if node.op_kind == "ssm":
                cfg = dict(node.config)
                cfg["discretization"] = "zoh"
                cfg["dt"] = min(float(cfg["dt"]), 0.05)
                cfg["state_dim"] = max(int(cfg["state_dim"]), max(8, node.in_dim))
                updated.append(
                    BlockSpec(
                        node_id=node.node_id,
                        op_kind="ssm",
                        inputs=node.inputs,
                        in_dim=node.in_dim,
                        out_dim=node.out_dim,
                        config=cfg,
                    )
                )
                upgraded_ids.append(node.node_id)
            else:
                updated.append(node)
        cand = ArchSpec(
            name=f"{spec.name}_zoh_ssm",
            modalities=spec.modalities,
            nodes=tuple(updated),
            output_node=spec.output_node,
        )
        recipe = {
            "operation": "replace_with_ssm",
            "discretization": "zoh",
            "stability_check": "ssm_stability_diagnostic",
            "upgraded_nodes": upgraded_ids,
        }
        rationale = (
            f"Switch SSM node(s) {upgraded_ids} to unconditionally Schur-stable ZOH discretization "
            f"with extended decay horizon."
        )
        return cand, recipe, rationale

    # Replace first single-input attention or shape-preserving FFN block with ZOH SSM
    replaceable = [
        n for n in spec.nodes if len(n.inputs) == 1 and n.op_kind in ("mha", "mla", "mlp", "glu")
    ]
    if replaceable:
        pick = replaceable[0]
        s_dim = max(8, min(pick.in_dim, pick.out_dim))
        updated = [
            BlockSpec(
                node_id=n.node_id,
                op_kind="ssm",
                inputs=n.inputs,
                in_dim=n.in_dim,
                out_dim=n.out_dim,
                config={
                    "state_dim": s_dim,
                    "dt": 0.1,
                    "discretization": "zoh",
                    "bias": bool(n.config.get("bias", True)),
                },
            )
            if n.node_id == pick.node_id
            else n
            for n in spec.nodes
        ]
        cand = ArchSpec(
            name=f"{spec.name}_ssm",
            modalities=spec.modalities,
            nodes=tuple(updated),
            output_node=spec.output_node,
        )
        recipe = {
            "operation": "replace_with_ssm",
            "replaced_node": pick.node_id,
            "state_dim": s_dim,
            "dt": 0.1,
            "discretization": "zoh",
            "stability_check": "ssm_stability_diagnostic",
        }
        rationale = (
            f"Replace {pick.node_id!r} ({pick.op_kind}) with Hurwitz/ZOH-stable diagonal SSM "
            f"(state_dim={s_dim}, dt=0.1)."
        )
        return cand, recipe, rationale

    # Otherwise insert a ZOH-stable SSM block before or at the output node
    anchor = spec.output_node
    d = spec.node_map()[anchor].out_dim
    ssm_id = _unique_node_id(spec, "zoh_ssm")
    s_dim = max(8, d)
    blk = BlockSpec(
        node_id=ssm_id,
        op_kind="ssm",
        inputs=(anchor,),
        in_dim=d,
        out_dim=d,
        config={"state_dim": s_dim, "dt": 0.1, "discretization": "zoh", "bias": True},
    )
    cand = _insert_after_node(spec, anchor, blk, name_suffix="ssm")
    recipe = {
        "operation": "replace_with_ssm",
        "inserted_node": ssm_id,
        "state_dim": s_dim,
        "dt": 0.1,
        "discretization": "zoh",
        "stability_check": "ssm_stability_diagnostic",
    }
    rationale = (
        f"Insert ZOH-stable diagonal SSM block {ssm_id!r} (state_dim={s_dim}, dt=0.1) "
        f"after {anchor!r}."
    )
    return cand, recipe, rationale


def _synth_insert_trmp_recurrence(
    spec: ArchSpec,
    report: ArchitectureBottleneckReport,
) -> tuple[ArchSpec, dict[str, Any], str]:
    # Replace shape-preserving MLP/GLU with a parameter-tied TRMP block at matched/smaller budget
    same_dim_ffn = [
        n
        for n in spec.nodes
        if len(n.inputs) == 1 and n.in_dim == n.out_dim and n.op_kind in ("mlp", "glu")
    ]
    if same_dim_ffn:
        pick = same_dim_ffn[0]
        d = pick.in_dim
        bias = bool(pick.config["bias"])
        orig_p = pick.param_count()
        # Size TRMP hidden_dim so total params <= orig_p whenever possible
        per_h = 3 * d + (2 if bias else 0)
        const_p = d + ((d + 1) if bias else 0)
        h_trmp = max(1, (orig_p - const_p) // max(1, per_h))
        updated = [
            BlockSpec(
                node_id=n.node_id,
                op_kind="trmp",
                inputs=n.inputs,
                in_dim=d,
                out_dim=d,
                config={
                    "hidden_dim": h_trmp,
                    "max_steps": 4,
                    "halt_eps": 1e-2,
                    "bias": bias,
                },
            )
            if n.node_id == pick.node_id
            else n
            for n in spec.nodes
        ]
        cand = ArchSpec(
            name=f"{spec.name}_trmp",
            modalities=spec.modalities,
            nodes=tuple(updated),
            output_node=spec.output_node,
        )
        recipe = {
            "operation": "insert_trmp_recurrence",
            "replaced_node": pick.node_id,
            "hidden_dim": h_trmp,
            "max_steps": 4,
            "halt_eps": 1e-2,
            "equivariance_check": "EquivarianceContract",
        }
        rationale = (
            f"Replace {pick.node_id!r} ({pick.op_kind}) with parameter-tied equivariant "
            f"TRMP recurrence (max_steps=4, hidden_dim={h_trmp}) to gain iterative depth without "
            f"inflating parameters."
        )
        return cand, recipe, rationale

    # Otherwise insert a compact TRMP block after the penultimate or output node
    node_map = spec.node_map()
    out_node = node_map[spec.output_node]
    prev_nodes = [inp for inp in out_node.inputs if inp in node_map]
    anchor = prev_nodes[0] if prev_nodes else spec.output_node
    d = node_map[anchor].out_dim
    tid = _unique_node_id(spec, "trmp_rec")
    blk = BlockSpec(
        node_id=tid,
        op_kind="trmp",
        inputs=(anchor,),
        in_dim=d,
        out_dim=d,
        config={"hidden_dim": max(1, d), "max_steps": 4, "halt_eps": 1e-2, "bias": True},
    )
    cand = _insert_after_node(spec, anchor, blk, name_suffix="trmp")
    recipe = {
        "operation": "insert_trmp_recurrence",
        "inserted_node": tid,
        "hidden_dim": max(1, d),
        "max_steps": 4,
        "halt_eps": 1e-2,
        "equivariance_check": "EquivarianceContract",
    }
    rationale = (
        f"Insert parameter-tied permutation-equivariant TRMP block {tid!r} (max_steps=4) "
        f"after {anchor!r}."
    )
    return cand, recipe, rationale


def propose_architecture_mutations(
    spec: ArchSpec,
    bottleneck_report: ArchitectureBottleneckReport,
    *,
    target: TargetProfile | None = None,
    max_proposals: int = 5,
    bytes_per_param: int = 4,
) -> tuple[ArchitectureProposal, ...]:
    """Synthesize concrete, runnable candidate :class:`ArchSpec` graphs from bottleneck diagnosis.

    Generalizes :func:`arah.arch.shootout.propose_better_bert_spec` to arbitrary multimodal DAG
    architectures. Every returned :attr:`ArchitectureProposal.candidate_spec` is guaranteed to be
    a valid :class:`ArchSpec` that compiles cleanly via :func:`build_module`.
    """
    if not isinstance(spec, ArchSpec):
        raise ArchError(
            f"spec must be an ArchSpec, got {type(spec).__name__}",
            code="arch.invalid",
        )
    if not isinstance(bottleneck_report, ArchitectureBottleneckReport):
        raise ArchError(
            f"bottleneck_report must be an ArchitectureBottleneckReport, "
            f"got {type(bottleneck_report).__name__}",
            code="arch.invalid",
        )
    if bottleneck_report.spec_digest != spec.digest:
        raise ArchError(
            f"bottleneck_report.spec_digest ({bottleneck_report.spec_digest!r}) does not match "
            f"spec.digest ({spec.digest!r})",
            code="arch.spec_mismatch",
        )
    if target is not None and not isinstance(target, TargetProfile):
        raise ArchError(
            f"target must be a TargetProfile or None, got {type(target).__name__}",
            code="arch.invalid",
        )
    max_p = _req_int(max_proposals, "max_proposals", min_value=1)
    bpp = _req_int(bytes_per_param, "bytes_per_param", min_value=1)

    if not bottleneck_report.bottlenecks:
        return ()

    params_before = spec.total_params()
    # Map each mutation kind to highest triggering bottleneck severity
    kind_severity: dict[ProposalMutationKind, float] = {}
    finding_to_muts: dict[str, tuple[ProposalMutationKind, ...]] = {
        "capacity_rank_starved": ("widen_bottleneck", "insert_solved_residual"),
        "representation_anisotropy": ("insert_solved_residual", "upgrade_attention_mla_glu"),
        "redundant_depth": ("carve_and_reinvest", "insert_trmp_recurrence"),
        "recurrence_instability": ("replace_with_ssm",),
        "readout_limited": ("swap_readout_solver",),
        "attention_efficiency": ("upgrade_attention_mla_glu",),
        "hardware_budget_exceeded": ("carve_and_reinvest", "insert_trmp_recurrence"),
    }
    for finding in bottleneck_report.bottlenecks:
        muts = finding_to_muts.get(finding.kind, ())
        for idx, mk in enumerate(muts):
            # Slight discount for secondary mutation of the same finding so primary ranks first
            score = max(0.05, finding.severity - 0.04 * idx)
            if mk not in kind_severity or score > kind_severity[mk]:
                kind_severity[mk] = score

    proposals: list[ArchitectureProposal] = []
    for mk, base_sev in kind_severity.items():
        if mk == "widen_bottleneck":
            cand_spec, recipe, rationale = _synth_widen_bottleneck(spec, bottleneck_report)
        elif mk == "insert_solved_residual":
            cand_spec, recipe, rationale = _synth_insert_solved_residual(spec, bottleneck_report)
        elif mk == "carve_and_reinvest":
            cand_spec, recipe, rationale = _synth_carve_and_reinvest(
                spec, bottleneck_report, target, bytes_per_param=bpp
            )
        elif mk == "upgrade_attention_mla_glu":
            from arah.arch.shootout import propose_better_bert_spec

            cand_spec = propose_better_bert_spec(spec)
            recipe = {
                "operation": "propose_better_bert_spec",
                "attention_op": "mha_to_mla",
                "ffn_op": "ffn_to_glu",
                "norm_upgrade": "layernorm_to_rmsnorm",
            }
            rationale = (
                "Upgrade legacy MHA/MLP/LayerNorm blocks to MLA + SwiGLU + RMSNorm at matched "
                "parameter budget via propose_better_bert_spec."
            )
        elif mk == "replace_with_ssm":
            cand_spec, recipe, rationale = _synth_replace_with_ssm(spec, bottleneck_report)
        elif mk == "insert_trmp_recurrence":
            cand_spec, recipe, rationale = _synth_insert_trmp_recurrence(spec, bottleneck_report)
        else:  # swap_readout_solver
            cand_spec = spec
            recipe = {
                "backbone_frozen": True,
                "solvers": ["rlda_fit", "multinomial_irls_fit", "fit_temperature_oof"],
                "target_node": spec.output_node,
            }
            rationale = (
                "Keep backbone intact and replace/recalibrate readout head in closed form via "
                "rlda_fit, multinomial_irls_fit, and fit_temperature_oof."
            )

        # Reject structural no-op proposals (comparing nodes/output_node, not only spec.name digest)
        if (
            mk != "swap_readout_solver"
            and cand_spec.nodes == spec.nodes
            and cand_spec.output_node == spec.output_node
        ):
            continue

        params_after = cand_spec.total_params()
        delta_p = params_after - params_before
        preserves = _check_budget_preserved(
            params_before, params_after, target, bytes_per_param=bpp
        )
        prio = min(1.0, max(0.0, base_sev + (0.02 if preserves else 0.0)))
        frozen_recipe = _freeze_json_value(recipe, f"proposal({mk!r}).constructor_recipe")

        proposals.append(
            ArchitectureProposal(
                proposal_id=f"{spec.name}__{mk}",
                mutation_kind=mk,
                candidate_spec=cand_spec,
                rationale=rationale,
                constructor_recipe=frozen_recipe,
                params_before=params_before,
                params_after=params_after,
                delta_params=delta_p,
                preserves_budget=preserves,
                priority_score=_canonical_zero(prio),
            )
        )

    proposals.sort(key=lambda p: (-p.priority_score, p.proposal_id))
    return tuple(proposals[:max_p])
