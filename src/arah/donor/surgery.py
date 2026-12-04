"""OCP MXFP block dequantization, modality dissection, surgical excision, and
causal-to-bidirectional metamorphosis.

Transforms pretrained multimodal checkpoints or live PyTorch models (including multimodal
MoE models) into specialized single-modality encoders cleanly, deterministically, and
without gradient descent:

* :func:`dequantize_mxfp_block`: exact OCP Microscaling (MX) block dequantization for
  MXFP8 (``e4m3`` / ``e5m2``) and packed MXFP4 (``e2m1``) with ``E8M0`` power-of-two
  block scales (``2^(e - 127)`` for ``e in 0..254``, ``NaN`` for ``e == 255``).
* :func:`identify_modality_components`: static structural naming classification plus
  dynamic MoE router Jensen-Shannon divergence and modality activation attribution over
  live ``nn.Module`` instances, lazy :class:`~arah.donor.Donor` handles, or metadata
  mappings ``{name: (shape, nbytes)}`` (zero forward passes required).
* :func:`excise_modality`: builds a verified :class:`~arah.compress.plan.CompressionPlan`
  with ``Drop``/``Keep`` assignments on a lazy :class:`~arah.donor.Donor`, OR returns a
  clean deep-copied PyTorch ``nn.Module`` that physically deletes excised modality
  submodules, prunes modality-biased MoE experts alongside slicing paired router
  ``nn.Linear`` gates, optionally prunes multimodal vocabulary token rows, and certifies
  scale-safe normalized L2 text output preservation.
* :func:`metamorphose_causal_to_bidirectional`: creates a hook-free
  :class:`BidirectionalEncoderModule` (subclassing ``torch.nn.Module``) over a clean copy
  with unmasked bidirectional attention, exact sequence pooling, optional closed-form
  scale-invariant ZCA/PCA isotropy whitening head, and direct causal-vs-bidirectional
  token sensitivity verification.

Off-POSIX safe: zero eager imports of ``torch``, ``arah.store``, ``arah.donor.handle``,
or ``fcntl`` at module import time.
"""

from __future__ import annotations

import copy
import inspect
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah.errors import DonorError

if TYPE_CHECKING:
    import torch

__all__ = [
    "BidirectionalEncoderModule",
    "BidirectionalMetamorphosisResult",
    "ModalityComponent",
    "ModalityExcisionResult",
    "ModalityInventory",
    "ModalityKind",
    "PoolingKind",
    "dequantize_mxfp_block",
    "excise_modality",
    "identify_modality_components",
    "metamorphose_causal_to_bidirectional",
]

ModalityKind = Literal[
    "text",
    "vision",
    "audio",
    "multimodal_bridge",
    "shared_backbone",
    "moe_expert",
    "unknown",
]
PoolingKind = Literal["mean", "cls", "last", "max", "none"]

_MODALITY_KINDS: tuple[ModalityKind, ...] = (
    "text",
    "vision",
    "audio",
    "multimodal_bridge",
    "shared_backbone",
    "moe_expert",
    "unknown",
)
_MODALITY_KIND_SET: frozenset[str] = frozenset(_MODALITY_KINDS)
_POOLING_KINDS: frozenset[str] = frozenset({"mean", "cls", "last", "max", "none"})
_MXFP_E2M1_MAG_LUT: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# Exact structural classification rules (evaluated in strict precedence order).
_BRIDGE_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "mm_projector",
        "multi_modal_projector",
        "multimodal_projector",
        "vision_proj",
        "audio_proj",
        "image_proj",
        "visual_projection",
        "audio_projection",
        "cross_attn",
        "cross_attention",
        "resampler",
        "perceiver",
        "image_newline",
        "modality_embed",
        "vision_memory",
        "mm_proj",
        "vision_resampler",
        "modality_projector",
    }
)
_BRIDGE_SUBSTRINGS: tuple[str, ...] = (
    "mm_projector",
    "multi_modal_projector",
    "multimodal_projector",
    "vision_proj",
    "audio_proj",
    "image_proj",
    "visual_projection",
    "audio_projection",
    "cross_attn",
    "cross_attention",
    "resampler",
    "perceiver",
    "image_newline",
    "modality_embed",
    "vision_memory",
)
_VISION_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "vision_tower",
        "visual",
        "patch_embed",
        "vit",
        "siglip",
        "clip_vision",
        "image_encoder",
        "vision_model",
        "vision_encoder",
        "vision_backbone",
        "image_tower",
        "pixel_embed",
        "visual_encoder",
    }
)
_VISION_SUBSTRINGS: tuple[str, ...] = (
    "vision_tower",
    "patch_embed",
    "siglip",
    "clip_vision",
    "image_encoder",
    "vision_model",
    "vision_encoder",
    "vision_backbone",
    "image_tower",
    "pixel_embed",
    "visual_encoder",
)
_AUDIO_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "audio_tower",
        "audio_encoder",
        "whisper",
        "mel_proj",
        "audio_model",
        "audio_backbone",
        "speech_encoder",
        "mel_encoder",
        "audio_conv",
    }
)
_AUDIO_SUBSTRINGS: tuple[str, ...] = (
    "audio_tower",
    "audio_encoder",
    "whisper",
    "mel_proj",
    "audio_model",
    "audio_backbone",
    "speech_encoder",
    "mel_encoder",
    "audio_conv",
)
_TEXT_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "embed_tokens",
        "lm_head",
        "tok_embeddings",
        "word_embeddings",
        "wte",
        "token_emb",
        "text_embed",
        "text_encoder",
        "text_model",
        "vocab_embed",
        "output_embeddings",
    }
)
_TEXT_SUBSTRINGS: tuple[str, ...] = (
    "embed_tokens",
    "lm_head",
    "tok_embeddings",
    "word_embeddings",
    "token_emb",
    "text_embed",
    "text_encoder",
    "text_model",
    "vocab_embed",
    "output_embeddings",
)
_BACKBONE_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "shared_experts",
        "shared_expert",
        "layers",
        "blocks",
        "h",
        "transformer",
        "encoder",
        "decoder",
        "self_attn",
        "attn",
        "attention",
        "mlp",
        "ffn",
        "feed_forward",
        "moe",
        "block_sparse_moe",
        "router",
        "gate",
        "gating",
        "norm",
        "rmsnorm",
        "layernorm",
        "ln",
        "ln_f",
        "ln_1",
        "ln_2",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "qkv",
        "up_proj",
        "down_proj",
        "gate_proj",
        "w1",
        "w2",
        "w3",
        "fc1",
        "fc2",
        "rotary",
        "rope",
        "model",
        "backbone",
    }
)
_BACKBONE_SUBSTRINGS: tuple[str, ...] = (
    "shared_expert",
    "self_attn",
    "rmsnorm",
    "layernorm",
    "feed_forward",
    "block_sparse_moe",
)
_MOE_EXPERT_RE = re.compile(r"(?:^|\.)(?:routed_)?experts\.([0-9]+)(?:\.|$)")
_MOE_EXPERT_PATH_RE = re.compile(
    r"^(?:(?P<prefix>.+)\.)?(?P<bank>(?:routed_)?experts)\.(?P<idx>[0-9]+)(?:\.|$)"
)
_MOE_BANK_SUFFIX_RE = re.compile(r"^(?P<prefix>.+)\.(?:routed_)?experts$")
_TOKEN_ID_INPUT_KEYS: frozenset[str] = frozenset(
    {"input_ids", "tokens", "ids", "decoder_input_ids"}
)
_NON_TOKEN_MASK_KEYS: frozenset[str] = frozenset(
    {"attention_mask", "token_type_ids", "position_ids", "key_padding_mask"}
)
_ROUTER_NAMES: tuple[str, ...] = (
    "router",
    "gate",
    "gating",
    "router_proj",
    "gate_linear",
    "moe_gate",
)
_LM_HEAD_NAMES: frozenset[str] = frozenset({"lm_head", "output", "output_embeddings", "head"})
_TEXT_VOCAB_EMBED_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "embed_tokens",
        "tok_embeddings",
        "word_embeddings",
        "wte",
        "token_emb",
        "token_embed",
        "token_embedding",
        "token_embeddings",
        "text_embed",
        "text_embedding",
        "text_embeddings",
        "vocab_embed",
        "vocab_embedding",
        "vocab_embeddings",
        "output_embeddings",
        "input_embeddings",
        "shared_embedding",
        "shared_embeddings",
        "word_embed",
        "word_embedding",
        "tok_emb",
        "tok_embed",
    }
)
_NON_VOCAB_EMBED_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "embed_positions",
        "positions",
        "position",
        "pos_encoding",
        "pos_emb",
        "pos_embed",
        "pos_embedding",
        "pos_embeddings",
        "position_emb",
        "position_embed",
        "position_embedding",
        "position_embeddings",
        "positional_emb",
        "positional_embed",
        "positional_embedding",
        "positional_embeddings",
        "wpe",
        "pe",
        "rel_pos",
        "relative_position",
        "token_type",
        "type_emb",
        "type_embed",
        "type_embedding",
        "type_embeddings",
        "token_type_emb",
        "token_type_embed",
        "token_type_embedding",
        "token_type_embeddings",
        "segment_emb",
        "segment_embed",
        "segment_embedding",
        "segment_embeddings",
        "seg_emb",
        "seg_embed",
        "modality_emb",
        "modality_embed",
        "modality_embedding",
        "modality_embeddings",
        "lang_emb",
        "lang_embed",
        "lang_embedding",
        "lang_embeddings",
        "language_emb",
        "language_embed",
        "task_emb",
        "task_embed",
        "task_embedding",
        "task_embeddings",
    }
)
_NON_VOCAB_EMBED_SUBSTRINGS: tuple[str, ...] = (
    "embed_positions",
    "position",
    "pos_encoding",
    "pos_emb",
    "rel_pos",
    "relative_position",
    "token_type",
    "type_emb",
    "segment_emb",
    "modality_emb",
    "lang_emb",
    "task_emb",
    "patch_emb",
    "pixel_emb",
    "vision_emb",
    "image_emb",
    "audio_emb",
)
_STACKED_MOE_PARAM_SEGMENTS: frozenset[str] = frozenset(
    {
        "experts",
        "routed_experts",
        "gate_up_proj",
        "up_gate_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "w1",
        "w2",
        "w3",
        "fc1",
        "fc2",
        "wi",
        "wo",
        "wi_0",
        "wi_1",
        "expert_weights",
    }
)
_STACKED_MOE_PARAM_SUBSTRINGS: tuple[str, ...] = (
    "gate_up_proj",
    "up_gate_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "expert_w",
    "experts_w",
)


# --------------------------------------------------------------------------- validation & math


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_strict_int(value: object, what: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool | np.bool_) or type(value) is not int:
        raise DonorError(f"{what} must be an int (not bool), got {value!r}", code="donor.invalid")
    if min_value is not None and value < min_value:
        raise DonorError(f"{what} must be >= {min_value}, got {value!r}", code="donor.invalid")
    return value


def _check_strict_bool(value: object, what: str) -> bool:
    if type(value) is not bool:
        raise DonorError(f"{what} must be a bool, got {type(value).__name__}", code="donor.invalid")
    return value


def _check_finite_float(
    value: object,
    what: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise DonorError(
            f"{what} must be a finite real number, got {type(value).__name__}",
            code="donor.invalid",
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise DonorError(f"{what} overflows float64, got {value!r}", code="donor.overflow") from exc
    if not math.isfinite(out):
        raise DonorError(f"{what} must be finite, got {value!r}", code="donor.nonfinite")
    out = _canonical_zero(out)
    if min_value is not None and out < min_value:
        raise DonorError(f"{what} must be >= {min_value}, got {out!r}", code="donor.invalid")
    if max_value is not None and out > max_value:
        raise DonorError(f"{what} must be <= {max_value}, got {out!r}", code="donor.invalid")
    return out


def _check_utf8_str(value: object, what: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise DonorError(f"{what} must be a str, got {type(value).__name__}", code="donor.invalid")
    if not allow_empty and not value:
        raise DonorError(f"{what} must be a non-empty string", code="donor.invalid")
    if "\x00" in value:
        raise DonorError(f"{what} must not contain NUL bytes", code="donor.invalid")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise DonorError(
            f"{what} must be valid UTF-8 (no lone surrogates)", code="donor.invalid"
        ) from None
    return value


def _check_modality(value: object, what: str) -> ModalityKind:
    if type(value) is not str or value not in _MODALITY_KIND_SET:
        raise DonorError(
            f"{what} must be one of {list(_MODALITY_KINDS)}, got {value!r}",
            code="donor.invalid",
        )
    return value  # type: ignore[return-value]


def _check_pooling(value: object, what: str = "pooling") -> PoolingKind:
    if type(value) is not str or value not in _POOLING_KINDS:
        raise DonorError(
            f"{what} must be one of {sorted(_POOLING_KINDS)}, got {value!r}",
            code="donor.invalid",
        )
    return value  # type: ignore[return-value]


def _json_float(value: float | None, what: str) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value):
        raise DonorError(f"{what} is non-finite ({value!r})", code="donor.nonfinite")
    return _canonical_zero(float(value))


def _safe_fro_norm_scaled(arr: NDArray[np.float64]) -> tuple[float, int]:
    """Return ``(mantissa, exp2)`` where ``||arr||_2 == mantissa * 2**exp2`` without overflow."""
    if arr.size == 0:
        return (0.0, 0)
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return (math.inf, 0)
    if max_abs == 0.0:
        return (0.0, 0)
    _, exp_s = math.frexp(max_abs)
    with np.errstate(over="ignore", under="ignore"):
        scaled = np.ldexp(arr, -exp_s) if exp_s != 0 else arr
    ssq = math.fsum((scaled * scaled).ravel().tolist())
    return (math.sqrt(max(0.0, ssq)), exp_s)


def _normalized_l2_drift_f64(ref: NDArray[np.float64], cand: NDArray[np.float64]) -> float:
    """Scale-safe normalized L2 drift ``||cand - ref||_2 / ||ref||_2`` via power-of-2 scaling."""
    if ref.shape != cand.shape:
        raise DonorError(
            f"cannot compute drift between mismatched shapes {ref.shape} and {cand.shape}",
            code="donor.shape_mismatch",
        )
    if ref.size == 0:
        return 0.0
    if not (bool(np.all(np.isfinite(ref))) and bool(np.all(np.isfinite(cand)))):
        raise DonorError(
            "non-finite values encountered while measuring output drift",
            code="donor.nonfinite",
        )
    max_ref = float(np.max(np.abs(ref)))
    max_cand = float(np.max(np.abs(cand)))
    max_both = max(max_ref, max_cand)
    if max_both == 0.0:
        return 0.0
    _, exp_both = math.frexp(max_both)
    with np.errstate(over="ignore", under="ignore"):
        diff_s = (
            np.ldexp(cand, -exp_both) - np.ldexp(ref, -exp_both) if exp_both != 0 else (cand - ref)
        )
    m_d, e_d_rel = _safe_fro_norm_scaled(diff_s)
    e_d = e_d_rel + exp_both
    if m_d == 0.0:
        return 0.0
    m_r, e_r = _safe_fro_norm_scaled(ref)
    if m_r == 0.0:
        try:
            abs_norm = math.ldexp(m_d, e_d)
        except OverflowError:
            raise DonorError("drift norm overflows float64", code="donor.overflow") from None
        if not math.isfinite(abs_norm):
            raise DonorError("drift norm overflows float64", code="donor.overflow")
        return _canonical_zero(abs_norm)
    ratio_mant = m_d / m_r
    exp_delta = e_d - e_r
    try:
        drift = math.ldexp(ratio_mant, exp_delta)
    except OverflowError:
        raise DonorError("normalized drift overflows float64", code="donor.overflow") from None
    if not math.isfinite(drift):
        raise DonorError("normalized drift overflows float64", code="donor.overflow")
    return _canonical_zero(drift)


def _js_divergence_bits(p: NDArray[np.float64], q: NDArray[np.float64]) -> float:
    """Exact base-2 Jensen-Shannon divergence in ``[0.0, 1.0]`` between probability vectors."""
    m = 0.5 * (p + q)
    terms: list[float] = []
    for pi, qi, mi in zip(p.tolist(), q.tolist(), m.tolist(), strict=True):
        if mi <= 0.0:
            continue
        if pi > 0.0:
            terms.append(0.5 * pi * math.log2(pi / mi))
        if qi > 0.0:
            terms.append(0.5 * qi * math.log2(qi / mi))
    js = math.fsum(terms)
    return _canonical_zero(min(1.0, max(0.0, js)))


def _effective_rank_f64(mat: NDArray[np.float64]) -> float:
    """Roy-Vetterli (2007) spectral effective rank of centered matrix ``mat`` in float64."""
    n, d = mat.shape
    if n < 2 or d < 1:
        return 1.0
    if bool(np.all(mat == mat[:1])):
        return 1.0
    max_abs = float(np.max(np.abs(mat)))
    if max_abs == 0.0 or not math.isfinite(max_abs):
        return 1.0
    _, exp_s = math.frexp(max_abs)
    with np.errstate(over="ignore", under="ignore"):
        mat_s = np.ldexp(mat, -exp_s) if exp_s != 0 else mat
    centered = mat_s - np.mean(mat_s, axis=0, keepdims=True)
    if float(np.max(np.abs(centered))) <= 64.0 * float(np.finfo(np.float64).eps):
        return 1.0
    sv = np.linalg.svd(centered, compute_uv=False)
    pos = sv[sv > 0.0]
    if pos.size == 0:
        return 1.0
    total = float(math.fsum(pos.tolist()))
    if total <= 0.0 or not math.isfinite(total):
        return 1.0
    with np.errstate(under="ignore"):
        p = pos / total
        p = p[p > 0.0]
        if p.size == 0:
            return 1.0
        ent = -math.fsum((p * np.log(p)).tolist())
    if not math.isfinite(ent):
        return 1.0
    return _canonical_zero(max(1.0, math.exp(max(0.0, ent))))


def _anisotropy_f64(mat: NDArray[np.float64]) -> float:
    """Mean off-diagonal squared cosine similarity across non-zero rows in ``[0.0, 1.0]``.

    Computed in ``O(N D^2)`` via the Gram identity
    ``mean_{i != j} cos^2(h_i, h_j) = (||H_hat^T H_hat||_F^2 - M) / (M * (M - 1))``
    with scale-safe per-row normalization (handles ``1e308`` and ``1e-308`` safely).
    Equals ``1.0`` for collinear/narrow-cone representations and approaches ``1 / D`` for
    isotropic representations in ``R^D``.
    """
    n, d = mat.shape
    if n < 2 or d < 1:
        return 0.0
    row_max = np.max(np.abs(mat), axis=1)
    nonzero_mask = row_max > 0.0
    m = int(np.sum(nonzero_mask))
    if m < 2:
        return 0.0
    active = mat[nonzero_mask]
    exps = np.array([math.frexp(float(v))[1] for v in row_max[nonzero_mask]], dtype=np.int32)
    with np.errstate(over="ignore", under="ignore"):
        scaled = np.ldexp(active, -exps[:, None])
    norms = np.sqrt(np.sum(scaled * scaled, axis=1, keepdims=True))
    valid = (norms[:, 0] > 0.0) & np.isfinite(norms[:, 0])
    m = int(np.sum(valid))
    if m < 2:
        return 0.0
    unit = scaled[valid] / norms[valid]
    gram = unit.T @ unit
    frob_sq = float(math.fsum((gram * gram).ravel().tolist()))
    aniso = (frob_sq - float(m)) / float(m * (m - 1))
    return _canonical_zero(min(1.0, max(0.0, aniso)))


# --------------------------------------------------------------------------- 0. OCP MXFP dequant


def dequantize_mxfp_block(
    quant_bytes: torch.Tensor,
    scale_e8m0: torch.Tensor,
    *,
    block_size: int = 32,
    format: str = "mxfp8_e4m3",
    out_dtype: torch.dtype | None = None,
    strict_finite: bool = False,
) -> torch.Tensor:
    """Dequantize OCP Microscaling (MX) block-scaled FP8 or packed FP4 weights.

    Parameters
    ----------
    quant_bytes:
        Quantized elements on CPU/device:
        * For ``format="mxfp8_e4m3"`` (or ``"e4m3"``, ``"f8_e4m3"``): ``torch.float8_e4m3fn``
          or raw ``torch.uint8`` of shape ``(*leading, K)``.
        * For ``format="mxfp8_e5m2"`` (or ``"e5m2"``, ``"f8_e5m2"``): ``torch.float8_e5m2``
          or raw ``torch.uint8`` of shape ``(*leading, K)``.
        * For ``format="mxfp4_e2m1"`` (or ``"mxfp4"``, ``"f4"``, ``"e2m1"``): packed
          ``torch.uint8`` (or ``torch.float4_e2m1fn_x2``) of shape ``(*leading, K // 2)``,
          packing two 4-bit E2M1 elements per byte (low nibble = even index, high nibble =
          odd index; magnitude LUT ``[0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]`` with sign bit).
    scale_e8m0:
        Block exponent scales of shape ``(*leading, K // block_size)`` with dtype
        ``torch.float8_e8m0fnu`` or ``torch.uint8``. Each byte ``e`` decodes to exact
        ``2^(e - 127)`` for ``0 <= e <= 254``, and ``NaN`` for ``e == 255``.
    block_size:
        Number of elements sharing each E8M0 scale (default ``32``, OCP MX v1.0 standard).
    format:
        Quantized element format: ``"mxfp8_e4m3"``, ``"mxfp8_e5m2"``, or ``"mxfp4_e2m1"``.
    out_dtype:
        Output floating-point dtype (defaults to ``torch.float32``). Intermediate scaling is
        always performed in exact ``torch.float64`` via ``torch.ldexp``.
    strict_finite:
        When ``True``, raises :class:`~arah.errors.DonorError` (code ``donor.nonfinite``) if
        any scale is ``255`` (``NaN``) or any dequantized element is non-finite.
    """
    import torch

    if not isinstance(quant_bytes, torch.Tensor):
        raise DonorError(
            f"quant_bytes must be a torch.Tensor, got {type(quant_bytes).__name__}",
            code="donor.invalid",
        )
    if not isinstance(scale_e8m0, torch.Tensor):
        raise DonorError(
            f"scale_e8m0 must be a torch.Tensor, got {type(scale_e8m0).__name__}",
            code="donor.invalid",
        )
    bs = _check_strict_int(block_size, "block_size", min_value=1)
    _check_strict_bool(strict_finite, "strict_finite")
    fmt_raw = _check_utf8_str(format, "format").lower()
    if fmt_raw in ("mxfp8_e4m3", "e4m3", "f8_e4m3"):
        fmt_norm = "mxfp8_e4m3"
    elif fmt_raw in ("mxfp8_e5m2", "e5m2", "f8_e5m2"):
        fmt_norm = "mxfp8_e5m2"
    elif fmt_raw in ("mxfp4_e2m1", "mxfp4", "f4", "e2m1"):
        fmt_norm = "mxfp4_e2m1"
    else:
        raise DonorError(
            f"unknown MXFP format {format!r}; expected 'mxfp8_e4m3', 'mxfp8_e5m2', or 'mxfp4_e2m1'",
            code="donor.invalid",
        )

    allowed_out_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    target_dtype: torch.dtype
    if out_dtype is None:
        target_dtype = torch.float32
    else:
        if not isinstance(out_dtype, torch.dtype) or out_dtype not in allowed_out_dtypes:
            raise DonorError(
                "out_dtype must be one of (torch.float16, torch.bfloat16, torch.float32, "
                f"torch.float64) or None, got {out_dtype!r}",
                code="donor.invalid",
            )
        target_dtype = out_dtype

    if quant_bytes.ndim < 1:
        raise DonorError(
            f"quant_bytes must have at least 1 dimension, got shape {tuple(quant_bytes.shape)}",
            code="donor.shape_mismatch",
        )
    if scale_e8m0.ndim < 1:
        raise DonorError(
            f"scale_e8m0 must have at least 1 dimension, got shape {tuple(scale_e8m0.shape)}",
            code="donor.shape_mismatch",
        )

    # Decode E8M0 unsigned exponent scales exactly in float64.
    e8m0_dt = getattr(torch, "float8_e8m0fnu", None)
    if scale_e8m0.dtype == torch.uint8:
        scale_u8 = scale_e8m0.detach().contiguous()
    elif e8m0_dt is not None and scale_e8m0.dtype == e8m0_dt:
        scale_u8 = scale_e8m0.detach().contiguous().view(torch.uint8)
    else:
        raise DonorError(
            f"scale_e8m0 must have dtype torch.float8_e8m0fnu or torch.uint8, "
            f"got {scale_e8m0.dtype}",
            code="donor.invalid",
        )

    leading = tuple(quant_bytes.shape[:-1])
    if fmt_norm == "mxfp4_e2m1":
        fp4_dt = getattr(torch, "float4_e2m1fn_x2", None)
        if quant_bytes.dtype == torch.uint8:
            packed_u8 = quant_bytes.detach().contiguous()
        elif fp4_dt is not None and quant_bytes.dtype == fp4_dt:
            packed_u8 = quant_bytes.detach().contiguous().view(torch.uint8)
        else:
            raise DonorError(
                f"mxfp4_e2m1 quant_bytes must have dtype torch.uint8 or torch.float4_e2m1fn_x2, "
                f"got {quant_bytes.dtype}",
                code="donor.invalid",
            )
        k_elems = int(packed_u8.shape[-1]) * 2
        lut = torch.tensor(_MXFP_E2M1_MAG_LUT, dtype=torch.float64, device=packed_u8.device)
        lo_nib = packed_u8 & 0x0F
        hi_nib = (packed_u8 >> 4) & 0x0F
        lo_sign = torch.where((lo_nib & 0x08) != 0, -1.0, 1.0).to(torch.float64)
        hi_sign = torch.where((hi_nib & 0x08) != 0, -1.0, 1.0).to(torch.float64)
        lo_val = lo_sign * lut[(lo_nib & 0x07).to(torch.long)]
        hi_val = hi_sign * lut[(hi_nib & 0x07).to(torch.long)]
        vals_f64 = torch.stack((lo_val, hi_val), dim=-1).reshape(*leading, k_elems)
    elif fmt_norm == "mxfp8_e4m3":
        if quant_bytes.dtype == torch.float8_e4m3fn:
            q_fp8 = quant_bytes.detach().contiguous()
        elif quant_bytes.dtype == torch.uint8:
            q_fp8 = quant_bytes.detach().contiguous().view(torch.float8_e4m3fn)
        else:
            raise DonorError(
                f"mxfp8_e4m3 quant_bytes must have dtype torch.float8_e4m3fn or torch.uint8, "
                f"got {quant_bytes.dtype}",
                code="donor.invalid",
            )
        k_elems = int(q_fp8.shape[-1])
        vals_f64 = q_fp8.to(torch.float64)
    else:
        if quant_bytes.dtype == torch.float8_e5m2:
            q_fp8 = quant_bytes.detach().contiguous()
        elif quant_bytes.dtype == torch.uint8:
            q_fp8 = quant_bytes.detach().contiguous().view(torch.float8_e5m2)
        else:
            raise DonorError(
                f"mxfp8_e5m2 quant_bytes must have dtype torch.float8_e5m2 or torch.uint8, "
                f"got {quant_bytes.dtype}",
                code="donor.invalid",
            )
        k_elems = int(q_fp8.shape[-1])
        vals_f64 = q_fp8.to(torch.float64)

    if k_elems % bs != 0:
        raise DonorError(
            f"unpacked last dimension {k_elems} is not divisible by block_size={bs}",
            code="donor.shape_mismatch",
        )
    n_blocks = k_elems // bs
    expected_scale_shape = (*leading, n_blocks)
    if tuple(scale_u8.shape) != expected_scale_shape:
        raise DonorError(
            f"scale_e8m0 shape {tuple(scale_u8.shape)} does not match expected "
            f"{expected_scale_shape} for unpacked shape {(*leading, k_elems)} and "
            f"block_size={bs}",
            code="donor.shape_mismatch",
        )

    if k_elems == 0 or vals_f64.numel() == 0:
        return torch.empty((*leading, k_elems), dtype=target_dtype, device=vals_f64.device)

    scale_u8 = scale_u8.to(device=vals_f64.device)
    is_nan_scale = scale_u8 == 255
    if strict_finite and bool(is_nan_scale.any()):
        raise DonorError(
            "scale_e8m0 contains 255 (OCP MX E8M0 NaN) with strict_finite=True",
            code="donor.nonfinite",
        )
    # Clamp exponent for ldexp computation, then mask 255 -> exact NaN.
    safe_e = torch.where(is_nan_scale, torch.full_like(scale_u8, 127), scale_u8)
    exp_i64 = safe_e.to(torch.int64) - 127
    scale_f64 = torch.ldexp(torch.ones_like(exp_i64, dtype=torch.float64), exp_i64)
    if bool(is_nan_scale.any()):
        scale_f64 = scale_f64.masked_fill(is_nan_scale, float("nan"))

    out_f64 = (vals_f64.reshape(*leading, n_blocks, bs) * scale_f64.unsqueeze(-1)).reshape(
        *leading, k_elems
    )
    out = out_f64.to(target_dtype)
    if strict_finite and not bool(torch.isfinite(out).all()):
        raise DonorError(
            f"dequantized MXFP tensor contains non-finite values in dtype {target_dtype}",
            code="donor.nonfinite",
        )
    return out


# --------------------------------------------------------------------------- data types


@dataclass(frozen=True)
class ModalityComponent:
    """One classified parameter/tensor component in a multimodal model or donor."""

    name: str
    modality: ModalityKind
    param_count: int
    nbytes: int
    confidence: float
    evidence: str
    expert_index: int | None = None
    text_routing_share: float | None = None
    modality_js_divergence: float | None = None
    excisable: bool = False

    def __post_init__(self) -> None:
        _check_utf8_str(self.name, "ModalityComponent.name")
        _check_modality(self.modality, "ModalityComponent.modality")
        _check_strict_int(self.param_count, "ModalityComponent.param_count", min_value=0)
        _check_strict_int(self.nbytes, "ModalityComponent.nbytes", min_value=0)
        conf = _check_finite_float(
            self.confidence, "ModalityComponent.confidence", min_value=0.0, max_value=1.0
        )
        object.__setattr__(self, "confidence", conf)
        _check_utf8_str(self.evidence, "ModalityComponent.evidence")
        if self.expert_index is not None:
            _check_strict_int(self.expert_index, "ModalityComponent.expert_index", min_value=0)
        if self.text_routing_share is not None:
            trs = _check_finite_float(
                self.text_routing_share,
                "ModalityComponent.text_routing_share",
                min_value=0.0,
                max_value=1.0,
            )
            object.__setattr__(self, "text_routing_share", trs)
        if self.modality_js_divergence is not None:
            js = _check_finite_float(
                self.modality_js_divergence,
                "ModalityComponent.modality_js_divergence",
                min_value=0.0,
                max_value=1.0,
            )
            object.__setattr__(self, "modality_js_divergence", js)
        _check_strict_bool(self.excisable, "ModalityComponent.excisable")

    def to_json(self) -> dict[str, Any]:
        return {
            "confidence": _json_float(self.confidence, "confidence"),
            "evidence": self.evidence,
            "excisable": self.excisable,
            "expert_index": self.expert_index,
            "modality": self.modality,
            "modality_js_divergence": _json_float(
                self.modality_js_divergence, "modality_js_divergence"
            ),
            "name": self.name,
            "nbytes": self.nbytes,
            "param_count": self.param_count,
            "text_routing_share": _json_float(self.text_routing_share, "text_routing_share"),
        }


@dataclass(frozen=True)
class ModalityInventory:
    """Complete modality dissection inventory over a model, donor handle, or shape mapping."""

    target_modality: ModalityKind
    components: tuple[ModalityComponent, ...]
    params_by_modality: Mapping[str, int]
    bytes_by_modality: Mapping[str, int]
    total_params: int
    total_bytes: int
    excisable_params: int
    excisable_bytes: int
    excisable_param_fraction: float
    excisable_byte_fraction: float
    recommended_drop_names: tuple[str, ...]
    recommended_drop_experts: Mapping[str, tuple[int, ...]]

    def __post_init__(self) -> None:
        _check_modality(self.target_modality, "ModalityInventory.target_modality")
        if type(self.components) is not tuple or any(
            not isinstance(c, ModalityComponent) for c in self.components
        ):
            raise DonorError(
                "ModalityInventory.components must be a tuple of ModalityComponent",
                code="donor.invalid",
            )
        pbm = {
            str(k): _check_strict_int(v, f"params_by_modality[{k!r}]", min_value=0)
            for k, v in sorted(self.params_by_modality.items())
        }
        bbm = {
            str(k): _check_strict_int(v, f"bytes_by_modality[{k!r}]", min_value=0)
            for k, v in sorted(self.bytes_by_modality.items())
        }
        rde = {
            _check_utf8_str(k, "recommended_drop_experts key"): tuple(
                _check_strict_int(i, f"recommended_drop_experts[{k!r}]", min_value=0) for i in v
            )
            for k, v in sorted(self.recommended_drop_experts.items())
        }
        object.__setattr__(self, "params_by_modality", MappingProxyType(pbm))
        object.__setattr__(self, "bytes_by_modality", MappingProxyType(bbm))
        object.__setattr__(self, "recommended_drop_experts", MappingProxyType(rde))
        _check_strict_int(self.total_params, "ModalityInventory.total_params", min_value=0)
        _check_strict_int(self.total_bytes, "ModalityInventory.total_bytes", min_value=0)
        _check_strict_int(self.excisable_params, "ModalityInventory.excisable_params", min_value=0)
        _check_strict_int(self.excisable_bytes, "ModalityInventory.excisable_bytes", min_value=0)
        epf = _check_finite_float(
            self.excisable_param_fraction,
            "ModalityInventory.excisable_param_fraction",
            min_value=0.0,
            max_value=1.0,
        )
        ebf = _check_finite_float(
            self.excisable_byte_fraction,
            "ModalityInventory.excisable_byte_fraction",
            min_value=0.0,
            max_value=1.0,
        )
        object.__setattr__(self, "excisable_param_fraction", epf)
        object.__setattr__(self, "excisable_byte_fraction", ebf)

    def to_json(self) -> dict[str, Any]:
        return {
            "bytes_by_modality": dict(self.bytes_by_modality),
            "components": [c.to_json() for c in self.components],
            "excisable_byte_fraction": _json_float(
                self.excisable_byte_fraction, "excisable_byte_fraction"
            ),
            "excisable_bytes": self.excisable_bytes,
            "excisable_param_fraction": _json_float(
                self.excisable_param_fraction, "excisable_param_fraction"
            ),
            "excisable_params": self.excisable_params,
            "params_by_modality": dict(self.params_by_modality),
            "recommended_drop_experts": {
                k: list(v) for k, v in sorted(self.recommended_drop_experts.items())
            },
            "recommended_drop_names": list(self.recommended_drop_names),
            "target_modality": self.target_modality,
            "total_bytes": self.total_bytes,
            "total_params": self.total_params,
        }


@dataclass(frozen=True)
class ModalityExcisionResult:
    """Outcome of surgical modality excision on a PyTorch module or lazy Donor."""

    kept_modalities: tuple[ModalityKind, ...]
    pruned_model: Any | None
    compression_plan: Any | None
    dropped_names: tuple[str, ...]
    dropped_experts: Mapping[str, tuple[int, ...]]
    params_before: int
    params_after: int
    bytes_before: int
    bytes_after: int
    param_reduction_fraction: float
    byte_reduction_fraction: float
    measured_text_drift: float | None
    text_preservation_ok: bool | None

    def __post_init__(self) -> None:
        if type(self.kept_modalities) is not tuple or not self.kept_modalities:
            raise DonorError(
                "ModalityExcisionResult.kept_modalities must be a non-empty tuple",
                code="donor.invalid",
            )
        for m in self.kept_modalities:
            _check_modality(m, "ModalityExcisionResult.kept_modalities")
        de = {
            _check_utf8_str(k, "dropped_experts key"): tuple(
                _check_strict_int(i, f"dropped_experts[{k!r}]", min_value=0) for i in v
            )
            for k, v in sorted(self.dropped_experts.items())
        }
        object.__setattr__(self, "dropped_experts", MappingProxyType(de))
        _check_strict_int(self.params_before, "params_before", min_value=0)
        _check_strict_int(self.params_after, "params_after", min_value=0)
        _check_strict_int(self.bytes_before, "bytes_before", min_value=0)
        _check_strict_int(self.bytes_after, "bytes_after", min_value=0)
        prf = _check_finite_float(
            self.param_reduction_fraction, "param_reduction_fraction", min_value=0.0, max_value=1.0
        )
        brf = _check_finite_float(
            self.byte_reduction_fraction, "byte_reduction_fraction", min_value=0.0, max_value=1.0
        )
        object.__setattr__(self, "param_reduction_fraction", prf)
        object.__setattr__(self, "byte_reduction_fraction", brf)
        if self.measured_text_drift is not None:
            mtd = _check_finite_float(
                self.measured_text_drift, "measured_text_drift", min_value=0.0
            )
            object.__setattr__(self, "measured_text_drift", mtd)
        if self.text_preservation_ok is not None:
            _check_strict_bool(self.text_preservation_ok, "text_preservation_ok")

    def to_json(self) -> dict[str, Any]:
        return {
            "byte_reduction_fraction": _json_float(
                self.byte_reduction_fraction, "byte_reduction_fraction"
            ),
            "bytes_after": self.bytes_after,
            "bytes_before": self.bytes_before,
            "dropped_experts": {k: list(v) for k, v in sorted(self.dropped_experts.items())},
            "dropped_names": list(self.dropped_names),
            "has_compression_plan": self.compression_plan is not None,
            "has_pruned_model": self.pruned_model is not None,
            "kept_modalities": list(self.kept_modalities),
            "measured_text_drift": _json_float(self.measured_text_drift, "measured_text_drift"),
            "param_reduction_fraction": _json_float(
                self.param_reduction_fraction, "param_reduction_fraction"
            ),
            "params_after": self.params_after,
            "params_before": self.params_before,
            "text_preservation_ok": self.text_preservation_ok,
        }


@dataclass(frozen=True)
class BidirectionalMetamorphosisResult:
    """Outcome of causal-to-bidirectional metamorphosis with isotropy whitening."""

    encoder_module: Any
    arch_spec: Any | None
    pooling: PoolingKind
    unmasked_attention_layers: tuple[str, ...]
    bidirectional_sensitivity_before: float | None
    bidirectional_sensitivity_after: float | None
    effective_rank_before: float | None
    effective_rank_after: float | None
    anisotropy_before: float | None
    anisotropy_after: float | None
    whitening_applied: bool
    target_dim: int | None

    def __post_init__(self) -> None:
        _check_pooling(self.pooling, "BidirectionalMetamorphosisResult.pooling")
        if type(self.unmasked_attention_layers) is not tuple or any(
            type(s) is not str for s in self.unmasked_attention_layers
        ):
            raise DonorError(
                "unmasked_attention_layers must be a tuple of strings",
                code="donor.invalid",
            )
        for fname in (
            "bidirectional_sensitivity_before",
            "bidirectional_sensitivity_after",
            "effective_rank_before",
            "effective_rank_after",
            "anisotropy_before",
            "anisotropy_after",
        ):
            val = getattr(self, fname)
            if val is not None:
                clean = _check_finite_float(val, fname, min_value=0.0)
                object.__setattr__(self, fname, clean)
        _check_strict_bool(self.whitening_applied, "whitening_applied")
        if self.target_dim is not None:
            _check_strict_int(self.target_dim, "target_dim", min_value=1)

    def to_json(self) -> dict[str, Any]:
        spec_json = (
            self.arch_spec.to_json()
            if self.arch_spec is not None and hasattr(self.arch_spec, "to_json")
            else None
        )
        return {
            "anisotropy_after": _json_float(self.anisotropy_after, "anisotropy_after"),
            "anisotropy_before": _json_float(self.anisotropy_before, "anisotropy_before"),
            "arch_spec": spec_json,
            "bidirectional_sensitivity_after": _json_float(
                self.bidirectional_sensitivity_after, "bidirectional_sensitivity_after"
            ),
            "bidirectional_sensitivity_before": _json_float(
                self.bidirectional_sensitivity_before, "bidirectional_sensitivity_before"
            ),
            "effective_rank_after": _json_float(self.effective_rank_after, "effective_rank_after"),
            "effective_rank_before": _json_float(
                self.effective_rank_before, "effective_rank_before"
            ),
            "pooling": self.pooling,
            "target_dim": self.target_dim,
            "unmasked_attention_layers": list(self.unmasked_attention_layers),
            "whitening_applied": self.whitening_applied,
        }


# --------------------------------------------------------------------------- source inspection


def _is_donor_handle(obj: object) -> bool:
    handle_mod = sys.modules.get("arah.donor.handle")
    if handle_mod is None:
        return False
    donor_cls = getattr(handle_mod, "Donor", None)
    return donor_cls is not None and isinstance(obj, donor_cls)


def _is_torch_module(obj: object) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    nn_mod = getattr(torch_mod, "nn", None)
    mod_cls = getattr(nn_mod, "Module", None) if nn_mod is not None else None
    return mod_cls is not None and isinstance(obj, mod_cls)


def _extract_source_specs(
    source: Any,
) -> tuple[str, list[tuple[str, tuple[int, ...], int, int]]]:
    """Extract ``(source_kind, [(name, shape, param_count, nbytes), ...])`` lazily."""
    if _is_donor_handle(source):
        source._check_open()
        items: list[tuple[str, tuple[int, ...], int, int]] = []
        for name in source._physical_names:
            info = source._tensors[name]
            raw_shape = getattr(info, "raw_shape", None)
            shape = tuple(int(d) for d in (raw_shape if raw_shape is not None else info.shape))
            items.append((name, shape, int(info.numel), int(info.nbytes)))
        return "donor", items

    if _is_torch_module(source):
        items = []
        for name, param in source.named_parameters(remove_duplicate=True):
            n_el = int(param.numel())
            n_by = int(n_el * param.element_size())
            shape = tuple(int(d) for d in param.shape)
            items.append((name, shape, n_el, n_by))
        items.sort(key=lambda x: x[0])
        return "module", items

    if isinstance(source, Mapping):
        items = []
        for raw_name, raw_val in source.items():
            name = _check_utf8_str(raw_name, "source key")
            # Support TensorInfo-like descriptors OR (shape, nbytes) tuples.
            if hasattr(raw_val, "shape") and hasattr(raw_val, "nbytes"):
                raw_shape = getattr(raw_val, "raw_shape", None)
                shape_val = raw_shape if raw_shape is not None else raw_val.shape
                nbytes_val = raw_val.nbytes
            elif isinstance(raw_val, tuple | list) and len(raw_val) == 2:
                shape_val, nbytes_val = raw_val
            else:
                raise DonorError(
                    f"source[{name!r}] must be (shape, nbytes) or TensorInfo, "
                    f"got {type(raw_val).__name__}",
                    code="donor.invalid",
                    path=name,
                )
            if not isinstance(shape_val, tuple | list):
                raise DonorError(
                    f"source[{name!r}] shape must be a sequence of non-negative ints",
                    code="donor.invalid",
                    path=name,
                )
            dims = tuple(
                _check_strict_int(d, f"source[{name!r}].shape", min_value=0) for d in shape_val
            )
            nbytes = _check_strict_int(nbytes_val, f"source[{name!r}].nbytes", min_value=0)
            items.append((name, dims, int(math.prod(dims)), nbytes))
        items.sort(key=lambda x: x[0])
        return "mapping", items

    raise DonorError(
        "source must be a PyTorch nn.Module, an open Donor handle, or a mapping "
        f"{{name: (shape, nbytes)}}, got {type(source).__name__}",
        code="donor.invalid",
    )


# --------------------------------------------------------------------------- 1. identify


def _compile_custom_patterns(
    custom_patterns: Mapping[str, Sequence[str]] | None,
) -> list[tuple[ModalityKind, str, re.Pattern[str]]]:
    if custom_patterns is None:
        return []
    if not isinstance(custom_patterns, Mapping):
        raise DonorError(
            f"custom_patterns must be a mapping or None, got {type(custom_patterns).__name__}",
            code="donor.invalid",
        )
    compiled: list[tuple[ModalityKind, str, re.Pattern[str]]] = []
    for raw_mod, pats in custom_patterns.items():
        mod = _check_modality(raw_mod, "custom_patterns key")
        if isinstance(pats, str | bytes | bytearray) or not isinstance(pats, Sequence):
            raise DonorError(
                f"custom_patterns[{mod!r}] must be a sequence of regex strings",
                code="donor.invalid",
            )
        for p in pats:
            pat_s = _check_utf8_str(p, f"custom_patterns[{mod!r}]")
            try:
                compiled.append((mod, pat_s, re.compile(pat_s)))
            except re.error as exc:
                raise DonorError(
                    f"invalid regex {pat_s!r} in custom_patterns[{mod!r}]: {exc}",
                    code="donor.invalid",
                ) from exc
    return compiled


def _classify_static_name(
    name: str,
    compiled_custom: Sequence[tuple[ModalityKind, str, re.Pattern[str]]],
) -> tuple[ModalityKind, float, str, int | None]:
    """Return ``(modality, confidence, evidence, expert_index)`` from parameter name."""
    for mod, pat_s, rx in compiled_custom:
        if rx.search(name):
            em = _MOE_EXPERT_RE.search(name)
            ex_idx = int(em.group(1)) if (mod == "moe_expert" and em is not None) else None
            return mod, 0.95, f"custom pattern {pat_s!r}", ex_idx

    low = name.lower()
    segs = low.split(".")

    for seg in segs:
        if seg in _BRIDGE_EXACT_SEGMENTS:
            return "multimodal_bridge", 0.95, f"bridge segment {seg!r}", None
    for sub in _BRIDGE_SUBSTRINGS:
        if sub in low:
            return "multimodal_bridge", 0.90, f"bridge token {sub!r}", None

    for seg in segs:
        if seg in _VISION_EXACT_SEGMENTS:
            return "vision", 0.95, f"vision segment {seg!r}", None
    for sub in _VISION_SUBSTRINGS:
        if sub in low:
            return "vision", 0.90, f"vision token {sub!r}", None

    for seg in segs:
        if seg in _AUDIO_EXACT_SEGMENTS:
            return "audio", 0.95, f"audio segment {seg!r}", None
    for sub in _AUDIO_SUBSTRINGS:
        if sub in low:
            return "audio", 0.90, f"audio token {sub!r}", None

    em = _MOE_EXPERT_RE.search(name)
    if em is not None:
        return "moe_expert", 0.95, f"routed expert index {em.group(1)}", int(em.group(1))

    for seg in segs:
        if seg in _TEXT_EXACT_SEGMENTS:
            return "text", 0.95, f"text segment {seg!r}", None
    for sub in _TEXT_SUBSTRINGS:
        if sub in low:
            return "text", 0.90, f"text token {sub!r}", None

    for seg in segs:
        if seg in _BACKBONE_EXACT_SEGMENTS:
            return "shared_backbone", 0.85, f"backbone segment {seg!r}", None
    for sub in _BACKBONE_SUBSTRINGS:
        if sub in low:
            return "shared_backbone", 0.80, f"backbone token {sub!r}", None

    return "unknown", 0.30, "no structural modality rule matched", None


def _is_non_vocab_embedding_name(name: str) -> bool:
    low = name.lower()
    segs = low.split(".")
    if any(seg in _NON_VOCAB_EMBED_EXACT_SEGMENTS for seg in segs):
        return True
    return any(sub in low for sub in _NON_VOCAB_EMBED_SUBSTRINGS)


def _is_text_vocab_embedding_name(name: str) -> bool:
    if _is_non_vocab_embedding_name(name):
        return False
    leaf = name.rsplit(".", 1)[-1].lower()
    return leaf in _TEXT_VOCAB_EMBED_LEAF_NAMES


def _is_stacked_moe_tensor(name: str, shape: tuple[int, ...]) -> bool:
    """Return True if ``(name, shape)`` represents a stacked 3-D routed MoE expert tensor."""
    if len(shape) != 3 or _moe_layer_key_from_name(name) is not None:
        return False
    low = name.lower()
    segs = low.split(".")
    if any(seg in ("shared_experts", "shared_expert") for seg in segs):
        return False
    if any(seg in _STACKED_MOE_PARAM_SEGMENTS for seg in segs):
        return True
    leaf = segs[-1]
    prev = segs[-2] if len(segs) >= 2 else ""
    check_str = f"{prev}.{leaf}" if prev else leaf
    return any(sub in check_str for sub in _STACKED_MOE_PARAM_SUBSTRINGS)


def _find_stacked_moe_tensors_under(
    layer_key: str,
    name_shapes: Sequence[tuple[str, tuple[int, ...]]],
) -> list[tuple[str, tuple[int, ...]]]:
    prefix = layer_key + "."
    return [
        (name, shape)
        for name, shape in name_shapes
        if (name == layer_key or name.startswith(prefix)) and _is_stacked_moe_tensor(name, shape)
    ]


def _validate_router_analysis_on_shapes(
    canon_router: str,
    analysis: _LayerRouterAnalysis,
    name_shapes: Sequence[tuple[str, tuple[int, ...]]],
) -> None:
    """Validate ``analysis.n_experts`` against stacked 3-D MoE tensors under ``canon_router``."""
    for tname, tshape in _find_stacked_moe_tensors_under(canon_router, name_shapes):
        e_dim = int(tshape[0])
        if analysis.n_experts != e_dim:
            raise DonorError(
                f"router_stats[{canon_router!r}] specifies {analysis.n_experts} experts, "
                f"which does not match {e_dim} experts in {tname!r}",
                code="donor.shape_mismatch",
                path=canon_router,
            )


def _moe_layer_key_from_name(name: str) -> tuple[str, int] | None:
    m = _MOE_EXPERT_PATH_RE.match(name)
    if m is None:
        return None
    prefix = m.group("prefix")
    layer_key = prefix if prefix else m.group("bank")
    return layer_key, int(m.group("idx"))


def _normalize_moe_layer_key(key: str) -> str:
    parsed = _moe_layer_key_from_name(key)
    if parsed is not None:
        return parsed[0]
    m = _MOE_BANK_SUFFIX_RE.match(key)
    if m is not None:
        return m.group("prefix")
    return key


@dataclass(frozen=True, slots=True)
class _LayerRouterAnalysis:
    n_experts: int
    target_shares: tuple[float, ...]
    raw_target_counts: tuple[float, ...]
    non_target_masses: tuple[float, ...]
    js_divergence: float
    excisable_experts: tuple[int, ...]


def _analyze_router_stats(
    router_stats: Mapping[str, Mapping[str, Sequence[float]]] | None,
    *,
    target_modality: ModalityKind,
    threshold: float,
) -> dict[str, _LayerRouterAnalysis]:
    if router_stats is None:
        return {}
    if not isinstance(router_stats, Mapping):
        raise DonorError(
            f"router_stats must be a mapping or None, got {type(router_stats).__name__}",
            code="donor.invalid",
        )
    out: dict[str, _LayerRouterAnalysis] = {}
    seen_raw_keys: dict[str, str] = {}
    for raw_layer, mod_map in router_stats.items():
        layer = _check_utf8_str(raw_layer, "router_stats layer key")
        canon_layer = _normalize_moe_layer_key(layer)
        if canon_layer in out:
            prev_raw = seen_raw_keys[canon_layer]
            raise DonorError(
                f"duplicate router_stats entries {prev_raw!r} and {layer!r} normalize to "
                f"the same MoE layer key {canon_layer!r}",
                code="donor.invalid",
                path=canon_layer,
            )
        seen_raw_keys[canon_layer] = layer
        if not isinstance(mod_map, Mapping) or not mod_map:
            raise DonorError(
                f"router_stats[{layer!r}] must be a non-empty mapping of modality -> expert counts",
                code="donor.invalid",
                path=layer,
            )
        raw_vals: dict[str, NDArray[np.float64]] = {}
        dists: dict[str, NDArray[np.float64]] = {}
        n_experts: int | None = None
        for raw_m, seq in mod_map.items():
            m_name = _check_utf8_str(raw_m, f"router_stats[{layer!r}] modality")
            if isinstance(seq, str | bytes | bytearray) or not isinstance(seq, Sequence) or not seq:
                raise DonorError(
                    f"router_stats[{layer!r}][{m_name!r}] must be a non-empty numeric sequence",
                    code="donor.invalid",
                    path=f"{layer}.{m_name}",
                )
            vals = np.array(
                [
                    _check_finite_float(v, f"router_stats[{layer!r}][{m_name!r}]", min_value=0.0)
                    for v in seq
                ],
                dtype=np.float64,
            )
            if n_experts is None:
                n_experts = int(vals.size)
            elif int(vals.size) != n_experts:
                raise DonorError(
                    f"router_stats[{layer!r}][{m_name!r}] has {vals.size} experts, "
                    f"expected {n_experts}",
                    code="donor.shape_mismatch",
                    path=f"{layer}.{m_name}",
                )
            raw_vals[m_name] = vals
            total = float(math.fsum(vals.tolist()))
            if total > 0.0:
                dists[m_name] = vals / total
            else:
                dists[m_name] = np.zeros(n_experts, dtype=np.float64)

        assert n_experts is not None
        p_target = dists.get(target_modality, np.zeros(n_experts, dtype=np.float64))
        raw_target = raw_vals.get(target_modality, np.zeros(n_experts, dtype=np.float64))
        other_keys = [k for k in sorted(dists) if k != target_modality]
        if other_keys:
            other_sum = np.zeros(n_experts, dtype=np.float64)
            for k in other_keys:
                other_sum = other_sum + dists[k]
            q_other_mean = other_sum / float(len(other_keys))
            js_div = _js_divergence_bits(p_target, q_other_mean)
        else:
            other_sum = np.zeros(n_experts, dtype=np.float64)
            js_div = 0.0

        shares: list[float] = []
        non_target_masses: list[float] = []
        excisable: list[int] = []
        for e in range(n_experts):
            pt = float(p_target[e])
            nt = float(other_sum[e])
            non_target_masses.append(_canonical_zero(nt))
            if other_keys:
                denom = pt + nt
                share = (pt / denom) if denom > 0.0 else 0.0
                share = _canonical_zero(min(1.0, max(0.0, share)))
                shares.append(share)
                if share < threshold and nt > 1e-12:
                    excisable.append(e)
            else:
                share = _canonical_zero(min(1.0, max(0.0, pt)))
                shares.append(share)
                if share < threshold:
                    excisable.append(e)

        # At-least-1-survivor invariant: never recommend excising 100% of experts in a layer.
        if n_experts >= 1 and len(excisable) == n_experts:
            survivor = max(
                range(n_experts),
                key=lambda e: (shares[e], float(raw_target[e]), -e),
            )
            excisable = [e for e in excisable if e != survivor]

        out[canon_layer] = _LayerRouterAnalysis(
            n_experts=n_experts,
            target_shares=tuple(shares),
            raw_target_counts=tuple(_canonical_zero(float(v)) for v in raw_target.tolist()),
            non_target_masses=tuple(non_target_masses),
            js_divergence=js_div,
            excisable_experts=tuple(excisable),
        )
    return out


def _match_prefix_key(name: str, keys: Sequence[str]) -> str | None:
    best: str | None = None
    for k in keys:
        if (name == k or name.startswith(k + ".")) and (best is None or len(k) > len(best)):
            best = k
    return best


def _validate_modality_activations(
    modality_activations: Mapping[str, Mapping[str, float]] | None,
) -> dict[str, dict[str, float]]:
    if modality_activations is None:
        return {}
    if not isinstance(modality_activations, Mapping):
        raise DonorError(
            f"modality_activations must be a mapping or None, "
            f"got {type(modality_activations).__name__}",
            code="donor.invalid",
        )
    out: dict[str, dict[str, float]] = {}
    for raw_k, mod_map in modality_activations.items():
        key = _check_utf8_str(raw_k, "modality_activations key")
        if not isinstance(mod_map, Mapping) or not mod_map:
            raise DonorError(
                f"modality_activations[{key!r}] must be a non-empty mapping of modality -> score",
                code="donor.invalid",
                path=key,
            )
        out[key] = {
            _check_utf8_str(m, f"modality_activations[{key!r}] modality"): _check_finite_float(
                v, f"modality_activations[{key!r}][{m!r}]", min_value=0.0
            )
            for m, v in mod_map.items()
        }
    return out


def identify_modality_components(
    source: Any,
    *,
    target_modality: ModalityKind = "text",
    router_stats: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
    modality_activations: Mapping[str, Mapping[str, float]] | None = None,
    expert_text_mass_threshold: float = 0.05,
    custom_patterns: Mapping[str, Sequence[str]] | None = None,
) -> ModalityInventory:
    """Classify parameters/tensors by modality and identify excisable non-target components.

    Accepts a live PyTorch ``nn.Module``, a lazy :class:`~arah.donor.Donor` handle, or a
    plain metadata mapping ``{name: (shape, nbytes)}`` with zero forward passes.
    """
    target = _check_modality(target_modality, "target_modality")
    thresh = _check_finite_float(
        expert_text_mass_threshold,
        "expert_text_mass_threshold",
        min_value=0.0,
        max_value=1.0,
    )
    compiled_custom = _compile_custom_patterns(custom_patterns)
    _kind, specs = _extract_source_specs(source)
    router_analyses = _analyze_router_stats(router_stats, target_modality=target, threshold=thresh)
    act_map = _validate_modality_activations(modality_activations)

    router_keys = sorted(router_analyses)
    act_keys = sorted(act_map)

    components: list[ModalityComponent] = []
    params_by_mod: dict[str, int] = {m: 0 for m in _MODALITY_KINDS}
    bytes_by_mod: dict[str, int] = {m: 0 for m in _MODALITY_KINDS}
    drop_experts_acc: dict[str, set[int]] = {
        layer: set(analysis.excisable_experts)
        for layer, analysis in router_analyses.items()
        if analysis.excisable_experts
    }
    discovered_experts_by_layer: dict[str, set[int]] = {}
    excisable_experts_by_layer: dict[str, set[int]] = {}
    expert_rank_metrics: dict[tuple[str, int], tuple[float, float, float]] = {}
    comp_moe_layers: list[tuple[str, int] | None] = []

    for name, _shape, param_count, nbytes in specs:
        modality, conf, evidence, expert_idx = _classify_static_name(name, compiled_custom)
        text_share: float | None = None
        js_div: float | None = None
        excisable = False
        moe_parsed = _moe_layer_key_from_name(name) if modality == "moe_expert" else None
        router_target_share = 0.0
        router_raw_target = 0.0
        act_target_val = 0.0

        # Static modality excision: drop foreign modalities & multimodal bridges.
        if modality in ("vision", "audio", "multimodal_bridge", "text") and modality != target:
            excisable = True

        # Dynamic MoE router attribution.
        if modality == "moe_expert" and expert_idx is not None and router_keys:
            matched_layer = _match_prefix_key(name, router_keys)
            if matched_layer is not None:
                analysis = router_analyses[matched_layer]
                if expert_idx < analysis.n_experts:
                    text_share = analysis.target_shares[expert_idx]
                    router_target_share = text_share
                    router_raw_target = analysis.raw_target_counts[expert_idx]
                    js_div = analysis.js_divergence
                    conf = max(conf, 0.98)
                    if expert_idx in analysis.excisable_experts:
                        excisable = True
                        drop_experts_acc.setdefault(matched_layer, set()).add(expert_idx)
                        evidence = (
                            f"{evidence}; router {matched_layer!r} {target}_share="
                            f"{text_share:.4f} < {thresh:.4f} (js={js_div:.4f})"
                        )
                    else:
                        evidence = (
                            f"{evidence}; router {matched_layer!r} {target}_share="
                            f"{text_share:.4f} (js={js_div:.4f})"
                        )

        # Dynamic activation attribution (handles non-MoE unknown components & unmapped experts).
        if act_keys:
            matched_act = _match_prefix_key(name, act_keys)
            if matched_act is not None:
                scores = act_map[matched_act]
                total_a = float(math.fsum(scores.values()))
                target_a = scores.get(target, 0.0)
                non_target_a = total_a - target_a
                act_target_val = target_a
                if total_a > 0.0:
                    act_share = _canonical_zero(min(1.0, max(0.0, target_a / total_a)))
                    if text_share is None:
                        text_share = act_share
                    if act_share < thresh and non_target_a > 1e-12:
                        if modality == "unknown":
                            dom_mod = max(
                                (m for m in scores if m != target),
                                key=lambda m: scores[m],
                            )
                            if dom_mod in ("vision", "audio", "multimodal_bridge", "text"):
                                modality = dom_mod  # type: ignore[assignment]
                        if modality != target:
                            excisable = True
                            conf = max(conf, 0.92)
                            evidence = (
                                f"{evidence}; activation {matched_act!r} {target}_share="
                                f"{act_share:.4f} < {thresh:.4f}"
                            )
                            if modality == "moe_expert" and expert_idx is not None:
                                norm_act_layer = (
                                    moe_parsed[0]
                                    if moe_parsed is not None
                                    else _normalize_moe_layer_key(matched_act)
                                )
                                drop_experts_acc.setdefault(norm_act_layer, set()).add(expert_idx)

        comp = ModalityComponent(
            name=name,
            modality=modality,
            param_count=param_count,
            nbytes=nbytes,
            confidence=conf,
            evidence=evidence,
            expert_index=expert_idx,
            text_routing_share=text_share,
            modality_js_divergence=js_div,
            excisable=excisable,
        )
        components.append(comp)
        comp_moe_layers.append(moe_parsed)
        params_by_mod[modality] += param_count
        bytes_by_mod[modality] += nbytes

        if moe_parsed is not None:
            canon_layer, e_idx = moe_parsed
            discovered_experts_by_layer.setdefault(canon_layer, set()).add(e_idx)
            if excisable:
                excisable_experts_by_layer.setdefault(canon_layer, set()).add(e_idx)
            prev = expert_rank_metrics.get((canon_layer, e_idx))
            cur = (act_target_val, router_target_share, router_raw_target)
            if prev is None or cur > prev:
                expert_rank_metrics[(canon_layer, e_idx)] = cur

    # Validate router_stats expert counts against discovered MoE experts per layer.
    if router_analyses:
        checked_router_keys: set[str] = set()
        for canon_layer, discovered_idxs in sorted(discovered_experts_by_layer.items()):
            if not discovered_idxs:
                continue
            matched_router = _match_prefix_key(canon_layer, router_keys)
            if matched_router is None:
                continue
            checked_router_keys.add(matched_router)
            analysis = router_analyses[matched_router]
            if analysis.n_experts != len(discovered_idxs) or discovered_idxs != set(
                range(analysis.n_experts)
            ):
                raise DonorError(
                    f"router_stats[{matched_router!r}] specifies {analysis.n_experts} experts, "
                    f"which does not match discovered experts {sorted(discovered_idxs)} in "
                    f"{canon_layer!r}",
                    code="donor.shape_mismatch",
                    path=canon_layer,
                )
        if _kind == "module":
            torch_mod = sys.modules["torch"]
            for canon_router, analysis in sorted(router_analyses.items()):
                _validate_router_analysis_on_module(source, canon_router, analysis, torch_mod)
        else:
            name_shapes = [(name, shape) for name, shape, _pc, _nb in specs]
            for canon_router, analysis in sorted(router_analyses.items()):
                if canon_router in checked_router_keys:
                    continue
                _validate_router_analysis_on_shapes(canon_router, analysis, name_shapes)

    # Enforce at-least-1-survivor MoE expert invariant across all discovered MoE layers
    # (covering modality_activations alone, router_stats alone, or both combined).
    for canon_layer, discovered_idxs in sorted(discovered_experts_by_layer.items()):
        exc_idxs = excisable_experts_by_layer.get(canon_layer, set())
        if len(discovered_idxs) >= 1 and discovered_idxs.issubset(exc_idxs):
            survivor = max(
                discovered_idxs,
                key=lambda e: (*expert_rank_metrics.get((canon_layer, e), (0.0, 0.0, 0.0)), -e),
            )
            for i, (comp, parsed) in enumerate(zip(components, comp_moe_layers, strict=True)):
                if parsed == (canon_layer, survivor) and comp.excisable:
                    components[i] = ModalityComponent(
                        name=comp.name,
                        modality=comp.modality,
                        param_count=comp.param_count,
                        nbytes=comp.nbytes,
                        confidence=comp.confidence,
                        evidence=f"{comp.evidence}; preserved as last surviving expert",
                        expert_index=comp.expert_index,
                        text_routing_share=comp.text_routing_share,
                        modality_js_divergence=comp.modality_js_divergence,
                        excisable=False,
                    )
            for layer_key, drop_set in list(drop_experts_acc.items()):
                if layer_key == canon_layer or canon_layer.startswith(layer_key + "."):
                    drop_set.discard(survivor)
                    if not drop_set:
                        del drop_experts_acc[layer_key]

    total_params = sum(c.param_count for c in components)
    total_bytes = sum(c.nbytes for c in components)
    excisable_params = sum(c.param_count for c in components if c.excisable)
    excisable_bytes = sum(c.nbytes for c in components if c.excisable)
    epf = (excisable_params / total_params) if total_params > 0 else 0.0
    ebf = (excisable_bytes / total_bytes) if total_bytes > 0 else 0.0
    rec_drop_names = tuple(c.name for c in components if c.excisable)
    rec_drop_experts = {
        layer: tuple(sorted(idxs)) for layer, idxs in sorted(drop_experts_acc.items()) if idxs
    }

    return ModalityInventory(
        target_modality=target,
        components=tuple(components),
        params_by_modality=MappingProxyType(params_by_mod),
        bytes_by_modality=MappingProxyType(bytes_by_mod),
        total_params=total_params,
        total_bytes=total_bytes,
        excisable_params=excisable_params,
        excisable_bytes=excisable_bytes,
        excisable_param_fraction=_canonical_zero(min(1.0, max(0.0, epf))),
        excisable_byte_fraction=_canonical_zero(min(1.0, max(0.0, ebf))),
        recommended_drop_names=rec_drop_names,
        recommended_drop_experts=MappingProxyType(rec_drop_experts),
    )


# --------------------------------------------------------------------------- 2. excise


def _resolve_submodule(root: Any, dotted: str) -> Any | None:
    if not dotted:
        return root
    cur = root
    for seg in dotted.split("."):
        if hasattr(cur, "_modules") and seg in cur._modules:
            cur = cur._modules[seg]
        elif hasattr(cur, seg):
            cur = getattr(cur, seg)
        else:
            return None
    return cur


def _split_parent_attr(root: Any, dotted: str) -> tuple[Any, str] | None:
    parts = dotted.split(".")
    parent = _resolve_submodule(root, ".".join(parts[:-1]))
    if parent is None:
        return None
    return parent, parts[-1]


def _call_model(model: Any, inputs: Any) -> Any:
    if isinstance(inputs, Mapping):
        return model(**inputs)
    if isinstance(inputs, tuple):
        return model(*inputs)
    return model(inputs)


def _extract_tensor_output(out: Any, torch_mod: Any) -> Any:
    if isinstance(out, torch_mod.Tensor):
        return out
    if isinstance(out, tuple | list) and out and isinstance(out[0], torch_mod.Tensor):
        return out[0]
    if isinstance(out, Mapping):
        for key in ("last_hidden_state", "logits", "hidden_states", "output"):
            val = out.get(key)
            if isinstance(val, torch_mod.Tensor):
                return val
    for attr in ("last_hidden_state", "logits"):
        val = getattr(out, attr, None)
        if isinstance(val, torch_mod.Tensor):
            return val
    raise DonorError(
        f"cannot extract a torch.Tensor from model output of type {type(out).__name__}",
        code="donor.invalid",
    )


def _remap_token_ids(inputs: Any, keep_ids: Sequence[int], vocab_size: int, torch_mod: Any) -> Any:
    id_map = torch_mod.full((vocab_size,), -1, dtype=torch_mod.long)
    for new_idx, old_idx in enumerate(keep_ids):
        id_map[old_idx] = new_idx

    def _map_tensor(t: Any) -> Any:
        if (
            not isinstance(t, torch_mod.Tensor)
            or t.is_floating_point()
            or t.dtype == torch_mod.bool
        ):
            return t
        if t.numel() == 0:
            return t
        t_min = int(t.min().item())
        t_max = int(t.max().item())
        if t_min < 0 or t_max >= vocab_size:
            return t
        mapped = id_map.to(device=t.device)[t.to(torch_mod.long)]
        if bool((mapped < 0).any()):
            raise DonorError(
                "calibration_inputs contains token IDs that were pruned by prune_vocab_ids",
                code="donor.invalid",
            )
        return mapped.to(dtype=t.dtype)

    if isinstance(inputs, torch_mod.Tensor):
        return _map_tensor(inputs)
    if isinstance(inputs, tuple):
        if not inputs:
            return inputs
        return (_map_tensor(inputs[0]), *inputs[1:])
    if isinstance(inputs, list):
        if not inputs:
            return inputs
        return [_map_tensor(inputs[0]), *inputs[1:]]
    if isinstance(inputs, Mapping):
        return {k: (_map_tensor(v) if k in _TOKEN_ID_INPUT_KEYS else v) for k, v in inputs.items()}
    return inputs


def _find_moe_expert_banks(root: Any, layer_key: str, torch_mod: Any) -> list[tuple[Any, str, Any]]:
    """Return all ``(container, attr_name, nn.ModuleList)`` expert banks under ``layer_key``."""
    mod = _resolve_submodule(root, layer_key)
    if mod is None:
        return []
    last_seg = layer_key.rsplit(".", 1)[-1]
    if last_seg in ("experts", "routed_experts") and isinstance(mod, torch_mod.nn.ModuleList):
        pair = _split_parent_attr(root, layer_key)
        if pair is not None:
            return [(pair[0], pair[1], mod)]

    banks: list[tuple[Any, str, Any]] = []
    seen_pairs: set[tuple[int, str]] = set()
    for _sub_name, sub_mod in mod.named_modules():
        for attr in ("experts", "routed_experts"):
            child = (
                sub_mod._modules.get(attr)
                if hasattr(sub_mod, "_modules") and attr in sub_mod._modules
                else getattr(sub_mod, attr, None)
            )
            if isinstance(child, torch_mod.nn.ModuleList):
                key = (id(sub_mod), attr)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    banks.append((sub_mod, attr, child))
    return banks


def _find_stacked_moe_targets(
    root: Any, layer_key: str, torch_mod: Any
) -> list[tuple[Any, Any, list[tuple[str, Any]]]]:
    """Return all ``(router_container, param_owner, [(attr, param), ...])`` 3-D stacked banks."""
    layer_mod = _resolve_submodule(root, layer_key)
    if layer_mod is None:
        return []
    conv_cls = getattr(
        getattr(getattr(torch_mod.nn, "modules", None), "conv", None), "_ConvNd", None
    )

    def _is_conv(m: Any) -> bool:
        return conv_cls is not None and isinstance(m, conv_cls)

    def _direct_3d_params(m: Any) -> list[tuple[str, Any]]:
        if _is_conv(m):
            return []
        return [
            (p_attr, p_val)
            for p_attr, p_val in list(m._parameters.items())
            if p_val is not None and p_val.ndim == 3
        ]

    direct_params = _direct_3d_params(layer_mod)
    if direct_params:
        router_container = layer_mod
        last_seg = layer_key.rsplit(".", 1)[-1]
        if last_seg in ("experts", "routed_experts"):
            pair = _split_parent_attr(root, layer_key)
            if pair is not None:
                router_container = pair[0]
        return [(router_container, layer_mod, direct_params)]

    targets: list[tuple[Any, Any, list[tuple[str, Any]]]] = []
    seen_owners: set[int] = set()
    for _sub_name, sub_mod in layer_mod.named_modules():
        for attr in ("experts", "routed_experts"):
            child = (
                sub_mod._modules.get(attr)
                if hasattr(sub_mod, "_modules") and attr in sub_mod._modules
                else getattr(sub_mod, attr, None)
            )
            if (
                isinstance(child, torch_mod.nn.Module)
                and not isinstance(child, torch_mod.nn.ModuleList)
                and id(child) not in seen_owners
            ):
                child_params = _direct_3d_params(child)
                if child_params:
                    seen_owners.add(id(child))
                    targets.append((sub_mod, child, child_params))
    if targets:
        return targets

    for sub_name, sub_mod in layer_mod.named_modules():
        if not sub_name or id(sub_mod) in seen_owners or _is_conv(sub_mod):
            continue
        full_prefix = f"{layer_key}.{sub_name}"
        matched_params = [
            (p_attr, p_val)
            for p_attr, p_val in list(sub_mod._parameters.items())
            if p_val is not None
            and _is_stacked_moe_tensor(
                f"{full_prefix}.{p_attr}", tuple(int(d) for d in p_val.shape)
            )
        ]
        if matched_params:
            seen_owners.add(id(sub_mod))
            targets.append((sub_mod, sub_mod, matched_params))
    return targets


def _validate_router_analysis_on_module(
    root: Any,
    canon_router: str,
    analysis: _LayerRouterAnalysis,
    torch_mod: Any,
) -> None:
    """Validate ``analysis.n_experts`` against all matching live ``nn.Module`` MoE banks."""
    banks = _find_moe_expert_banks(root, canon_router, torch_mod)
    if banks:
        for _container, _attr, experts_list in banks:
            orig_n = len(experts_list)
            if analysis.n_experts != orig_n:
                raise DonorError(
                    f"router_stats[{canon_router!r}] specifies {analysis.n_experts} experts, "
                    f"which does not match {orig_n} experts in {canon_router!r}",
                    code="donor.shape_mismatch",
                    path=canon_router,
                )
        return
    stacked_list = _find_stacked_moe_targets(root, canon_router, torch_mod)
    if stacked_list:
        for _router_container, _param_owner, stacked_params in stacked_list:
            for p_attr, p_val in stacked_params:
                e_dim = int(p_val.shape[0])
                if analysis.n_experts != e_dim:
                    raise DonorError(
                        f"router_stats[{canon_router!r}] specifies {analysis.n_experts} experts, "
                        f"which does not match {e_dim} experts in {canon_router!r}.{p_attr}",
                        code="donor.shape_mismatch",
                        path=canon_router,
                    )


def _slice_paired_router(
    container: Any,
    orig_n_experts: int,
    keep_indices: list[int],
    torch_mod: Any,
) -> None:
    """Physically slice a paired MoE router ``nn.Linear`` gate to ``keep_indices``."""
    nn = torch_mod.nn
    router_attr: str | None = None
    router_mod: Any = None
    for cand in _ROUTER_NAMES:
        m = (
            container._modules.get(cand)
            if hasattr(container, "_modules") and cand in container._modules
            else getattr(container, cand, None)
        )
        if isinstance(m, nn.Linear) and m.out_features == orig_n_experts:
            router_attr = cand
            router_mod = m
            break
    if router_mod is None:
        for attr_name, m in container._modules.items():
            if attr_name in ("experts", "routed_experts", "shared_experts", "shared_expert"):
                continue
            if isinstance(m, nn.Linear) and m.out_features == orig_n_experts:
                router_attr = attr_name
                router_mod = m
                break
    if router_mod is not None and router_attr is not None:
        idx_t = torch_mod.tensor(
            keep_indices, dtype=torch_mod.long, device=router_mod.weight.device
        )
        new_router = nn.Linear(
            router_mod.in_features,
            len(keep_indices),
            bias=(router_mod.bias is not None),
            device=router_mod.weight.device,
            dtype=router_mod.weight.dtype,
        )
        with torch_mod.no_grad():
            new_router.weight.copy_(router_mod.weight.detach()[idx_t])
            if router_mod.bias is not None and new_router.bias is not None:
                new_router.bias.copy_(router_mod.bias.detach()[idx_t])
        if isinstance(container, nn.ModuleDict):
            container[router_attr] = new_router
        else:
            setattr(container, router_attr, new_router)

    # Keep common integer metadata attributes synchronized on the container.
    for count_attr in ("num_experts", "n_experts"):
        if getattr(container, count_attr, None) == orig_n_experts:
            setattr(container, count_attr, len(keep_indices))
    top_k = getattr(container, "top_k", None)
    if type(top_k) is int and top_k > len(keep_indices):
        container.top_k = len(keep_indices)


def _prune_vocab_on_module(
    pruned: Any,
    prune_ids: Sequence[int],
    torch_mod: Any,
) -> tuple[int, list[int]] | None:
    """Prune rows ``prune_ids`` from ``nn.Embedding`` and paired output ``nn.Linear`` heads."""
    nn = torch_mod.nn
    embeddings: list[tuple[str, Any]] = []
    for name, mod in pruned.named_modules():
        if isinstance(mod, nn.Embedding):
            embeddings.append((name, mod))
    if not embeddings:
        raise DonorError(
            "prune_vocab_ids was provided but the model contains no nn.Embedding layer",
            code="donor.invalid",
        )
    # Primary vocabulary embedding: prefer text vocab names, deprioritize non-vocab names,
    # then break ties by largest num_embeddings and name.
    embeddings.sort(
        key=lambda item: (
            0
            if _is_text_vocab_embedding_name(item[0])
            else (2 if _is_non_vocab_embedding_name(item[0]) else 1),
            -int(item[1].num_embeddings),
            item[0],
        )
    )
    primary_name, primary_emb = embeddings[0]
    primary_ptr = int(primary_emb.weight.data_ptr())
    primary_nonempty = int(primary_emb.weight.numel()) > 0
    vocab_size = int(primary_emb.num_embeddings)
    prune_set = set(prune_ids)
    for tid in prune_set:
        if tid < 0 or tid >= vocab_size:
            raise DonorError(
                f"prune_vocab_ids entry {tid} out of range for vocab_size={vocab_size}",
                code="donor.invalid",
            )
    keep_ids = [i for i in range(vocab_size) if i not in prune_set]
    if not keep_ids:
        raise DonorError(
            f"cannot prune all {vocab_size} vocabulary tokens; at least 1 token must remain",
            code="donor.invalid",
        )

    old_to_new = {old: new for new, old in enumerate(keep_ids)}
    tied_ptrs: dict[int, Any] = {}

    for emb_name, emb in embeddings:
        if int(emb.num_embeddings) != vocab_size:
            continue
        old_ptr = int(emb.weight.data_ptr())
        is_primary = emb_name == primary_name
        shares_primary = primary_nonempty and int(emb.weight.numel()) > 0 and old_ptr == primary_ptr
        is_explicit_vocab = _is_text_vocab_embedding_name(emb_name)
        if not (is_primary or shares_primary or is_explicit_vocab):
            continue
        pair = _split_parent_attr(pruned, emb_name)
        if pair is None:
            continue
        parent, attr = pair
        new_pad = old_to_new.get(emb.padding_idx) if emb.padding_idx is not None else None
        idx_t = torch_mod.tensor(keep_ids, dtype=torch_mod.long, device=emb.weight.device)
        new_emb = nn.Embedding(
            len(keep_ids),
            emb.embedding_dim,
            padding_idx=new_pad,
            max_norm=emb.max_norm,
            norm_type=emb.norm_type,
            scale_grad_by_freq=emb.scale_grad_by_freq,
            sparse=emb.sparse,
            device=emb.weight.device,
            dtype=emb.weight.dtype,
        )
        if int(emb.weight.numel()) > 0 and old_ptr in tied_ptrs:
            new_emb.weight = tied_ptrs[old_ptr]
        else:
            with torch_mod.no_grad():
                new_emb.weight.copy_(emb.weight.detach()[idx_t])
            if int(emb.weight.numel()) > 0:
                tied_ptrs[old_ptr] = new_emb.weight
        setattr(parent, attr, new_emb)

    # Prune output lm_head Linear layers matching vocab_size.
    for mod_name, mod in list(pruned.named_modules()):
        if not isinstance(mod, nn.Linear) or int(mod.out_features) != vocab_size:
            continue
        last_seg = mod_name.split(".")[-1].lower()
        is_tied = int(mod.weight.data_ptr()) in tied_ptrs
        if not (is_tied or last_seg in _LM_HEAD_NAMES or "lm_head" in mod_name.lower()):
            continue
        pair = _split_parent_attr(pruned, mod_name)
        if pair is None:
            continue
        parent, attr = pair
        idx_t = torch_mod.tensor(keep_ids, dtype=torch_mod.long, device=mod.weight.device)
        new_head = nn.Linear(
            mod.in_features,
            len(keep_ids),
            bias=(mod.bias is not None),
            device=mod.weight.device,
            dtype=mod.weight.dtype,
        )
        if is_tied:
            new_head.weight = tied_ptrs[int(mod.weight.data_ptr())]
        else:
            with torch_mod.no_grad():
                new_head.weight.copy_(mod.weight.detach()[idx_t])
        if mod.bias is not None and new_head.bias is not None:
            with torch_mod.no_grad():
                new_head.bias.copy_(mod.bias.detach()[idx_t])
        setattr(parent, attr, new_head)

    return vocab_size, keep_ids


def excise_modality(
    source: Any,
    inventory: ModalityInventory | None = None,
    *,
    keep_modalities: Sequence[ModalityKind] = ("text",),
    target_modality: ModalityKind = "text",
    prune_unused_experts: bool = True,
    expert_text_mass_threshold: float = 0.05,
    prune_vocab_ids: Sequence[int] | None = None,
    calibration_inputs: Any = None,
    max_text_drift: float = 1e-4,
    router_stats: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
) -> ModalityExcisionResult:
    """Surgically excise non-target modalities (and dead MoE experts) from a model or Donor.

    * On a lazy :class:`~arah.donor.Donor`: constructs a complete
      :class:`~arah.compress.plan.CompressionPlan` with ``Drop()`` on excised tensors and
      ``Keep()`` on surviving tensors.
    * On a live PyTorch ``nn.Module``: operates on a clean deep copy (never mutating
      ``source`` in place), physically deleting excised modality submodules/parameters,
      rebuilding MoE expert ``nn.ModuleList`` banks with paired router ``nn.Linear`` gate
      slicing, optionally pruning vocabulary token rows, and certifying scale-safe text
      output drift when ``calibration_inputs`` is provided.
    """
    if (
        isinstance(keep_modalities, str | bytes | bytearray)
        or not isinstance(keep_modalities, Sequence)
        or not keep_modalities
    ):
        raise DonorError(
            "keep_modalities must be a non-empty sequence of ModalityKind strings",
            code="donor.invalid",
        )
    kept_dedup: list[ModalityKind] = []
    for m in keep_modalities:
        mc = _check_modality(m, "keep_modalities")
        if mc not in kept_dedup:
            kept_dedup.append(mc)
    kept_tuple = tuple(kept_dedup)
    target = _check_modality(target_modality, "target_modality")
    _check_strict_bool(prune_unused_experts, "prune_unused_experts")
    thresh = _check_finite_float(
        expert_text_mass_threshold,
        "expert_text_mass_threshold",
        min_value=0.0,
        max_value=1.0,
    )
    drift_limit = _check_finite_float(max_text_drift, "max_text_drift", min_value=0.0)

    clean_vocab_ids: tuple[int, ...] = ()
    if prune_vocab_ids is not None:
        if isinstance(prune_vocab_ids, str | bytes | bytearray) or not isinstance(
            prune_vocab_ids, Sequence
        ):
            raise DonorError(
                "prune_vocab_ids must be a sequence of non-negative ints or None",
                code="donor.invalid",
            )
        clean_vocab_ids = tuple(
            sorted({_check_strict_int(v, "prune_vocab_ids", min_value=0) for v in prune_vocab_ids})
        )

    if inventory is not None and not isinstance(inventory, ModalityInventory):
        raise DonorError(
            f"inventory must be a ModalityInventory or None, got {type(inventory).__name__}",
            code="donor.invalid",
        )
    inv = (
        inventory
        if inventory is not None
        else identify_modality_components(
            source,
            target_modality=target,
            router_stats=router_stats,
            expert_text_mass_threshold=thresh,
        )
    )

    kept_set = set(kept_tuple) | {"shared_backbone", "unknown"}
    drop_names_set: set[str] = set()
    non_expert_drop_set: set[str] = set()
    comp_by_name: dict[str, ModalityComponent] = {c.name: c for c in inv.components}

    for comp in inv.components:
        if comp.modality in ("vision", "audio", "multimodal_bridge", "text"):
            if comp.modality not in kept_set:
                drop_names_set.add(comp.name)
                non_expert_drop_set.add(comp.name)
        elif comp.modality == "moe_expert":
            if prune_unused_experts and comp.excisable:
                drop_names_set.add(comp.name)
        elif comp.excisable and comp.modality not in kept_set:
            drop_names_set.add(comp.name)
            non_expert_drop_set.add(comp.name)

    dropped_experts_acc: dict[str, set[int]] = {}
    if prune_unused_experts:
        for raw_k, raw_v in inv.recommended_drop_experts.items():
            if not raw_v:
                continue
            norm_k = _normalize_moe_layer_key(raw_k)
            dropped_experts_acc.setdefault(norm_k, set()).update(raw_v)
        for comp in inv.components:
            if comp.modality == "moe_expert" and comp.excisable:
                parsed = _moe_layer_key_from_name(comp.name)
                if parsed is not None:
                    canon_layer, e_idx = parsed
                    if comp.expert_index is not None and comp.expert_index != e_idx:
                        raise DonorError(
                            f"ModalityComponent {comp.name!r} has expert_index="
                            f"{comp.expert_index}, which disagrees with parsed index {e_idx}",
                            code="donor.invalid",
                            path=comp.name,
                        )
                    covered = any(
                        (canon_layer == k or canon_layer.startswith(k + ".")) and e_idx in idxs
                        for k, idxs in dropped_experts_acc.items()
                    )
                    if not covered:
                        dropped_experts_acc.setdefault(canon_layer, set()).add(e_idx)
    dropped_experts: dict[str, tuple[int, ...]] = {
        k: tuple(sorted(v)) for k, v in sorted(dropped_experts_acc.items()) if v
    }

    # Path A: lazy Donor -> declarative CompressionPlan (Drop/Keep).
    if _is_donor_handle(source):
        from arah.compress.formats import Drop, Keep
        from arah.compress.plan import CompressionPlan

        if prune_vocab_ids is not None:
            raise DonorError(
                "prune_vocab_ids is not supported when excising a lazy Donor handle because "
                "CompressionPlan assigns whole tensors (Keep/Drop) rather than slicing rows",
                code="donor.invalid",
            )

        source._check_open()
        plan = CompressionPlan(source)

        # Discover MoE experts in the donor to enforce range and at-least-1-survivor invariants.
        donor_experts_by_layer: dict[str, dict[int, list[str]]] = {}
        donor_name_shapes: list[tuple[str, tuple[int, ...]]] = []
        for name in plan.active_names:
            tinfo = source.info(name)
            raw_shape = getattr(tinfo, "raw_shape", None)
            tshape = tuple(int(d) for d in (raw_shape if raw_shape is not None else tinfo.shape))
            donor_name_shapes.append((name, tshape))
            parsed = _moe_layer_key_from_name(name)
            if parsed is not None:
                canon_layer, e_idx = parsed
                donor_experts_by_layer.setdefault(canon_layer, {}).setdefault(e_idx, []).append(
                    name
                )

        if inventory is not None and router_stats is not None:
            rs_analyses = _analyze_router_stats(
                router_stats, target_modality=target, threshold=thresh
            )
            rs_keys = sorted(rs_analyses)
            checked_rs: set[str] = set()
            for canon_layer, existing_map in sorted(donor_experts_by_layer.items()):
                existing_idxs = set(existing_map)
                if not existing_idxs:
                    continue
                matched_router = _match_prefix_key(canon_layer, rs_keys)
                if matched_router is None:
                    continue
                checked_rs.add(matched_router)
                analysis = rs_analyses[matched_router]
                if analysis.n_experts != len(existing_idxs) or existing_idxs != set(
                    range(analysis.n_experts)
                ):
                    raise DonorError(
                        f"router_stats[{matched_router!r}] specifies {analysis.n_experts} experts, "
                        f"which does not match discovered experts {sorted(existing_idxs)} in "
                        f"{canon_layer!r}",
                        code="donor.shape_mismatch",
                        path=canon_layer,
                    )
            for canon_router, analysis in sorted(rs_analyses.items()):
                if canon_router in checked_rs:
                    continue
                _validate_router_analysis_on_shapes(canon_router, analysis, donor_name_shapes)

        surviving_name_shapes = [
            (n, s) for n, s in donor_name_shapes if n not in non_expert_drop_set
        ]
        if prune_unused_experts and dropped_experts:
            for layer_key, drop_idxs in sorted(dropped_experts.items()):
                if not drop_idxs:
                    continue
                min_idx = min(drop_idxs)
                max_idx = max(drop_idxs)
                if min_idx < 0:
                    raise DonorError(
                        f"dropped expert index {min_idx} in {layer_key!r} must be >= 0",
                        code="donor.shape_mismatch",
                        path=layer_key,
                    )
                drop_set = set(drop_idxs)
                matched_canons = [
                    canon
                    for canon in sorted(donor_experts_by_layer)
                    if canon == layer_key or canon.startswith(layer_key + ".")
                ]
                if matched_canons:
                    for canon in matched_canons:
                        existing_map = donor_experts_by_layer[canon]
                        existing_idxs = set(existing_map)
                        orig_n = max(existing_idxs) + 1
                        if max_idx >= orig_n or any(idx not in existing_idxs for idx in drop_idxs):
                            raise DonorError(
                                f"dropped expert index out of range for {canon!r} "
                                f"({len(existing_idxs)} experts)",
                                code="donor.shape_mismatch",
                                path=layer_key,
                            )
                        if existing_idxs.issubset(drop_set):
                            raise DonorError(
                                f"cannot excise all {len(existing_idxs)} experts in {canon!r}; "
                                "at least 1 must survive",
                                code="donor.invalid",
                                path=canon,
                            )
                        for idx in drop_idxs:
                            drop_names_set.update(existing_map[idx])
                else:
                    layer_tensors = [
                        n
                        for n in plan.active_names
                        if n == layer_key or n.startswith(layer_key + ".")
                    ]
                    if not layer_tensors:
                        raise DonorError(
                            f"cannot locate MoE layer {layer_key!r} in donor for expert excision",
                            code="donor.shape_mismatch",
                            path=layer_key,
                        )
                    if all(n in non_expert_drop_set for n in layer_tensors):
                        continue
                    stacked_tensors = _find_stacked_moe_tensors_under(
                        layer_key, surviving_name_shapes
                    )
                    if stacked_tensors:
                        for tname, tshape in stacked_tensors:
                            e_dim = int(tshape[0])
                            if max_idx >= e_dim:
                                raise DonorError(
                                    f"dropped expert index {max_idx} out of range for "
                                    f"{tname!r} ({e_dim} experts)",
                                    code="donor.shape_mismatch",
                                    path=layer_key,
                                )
                        raise DonorError(
                            f"cannot excise experts from stacked 3-D MoE layer {layer_key!r} "
                            "on a lazy Donor handle because CompressionPlan assigns whole "
                            "tensors (Keep/Drop) rather than slicing stacked expert banks",
                            code="donor.invalid",
                            path=layer_key,
                        )
                    raise DonorError(
                        f"MoE layer {layer_key!r} in donor has no routed expert tensors "
                        "or stacked 3-D expert parameters",
                        code="donor.shape_mismatch",
                        path=layer_key,
                    )

        # Also validate at-least-1-survivor across all donor MoE layers directly against
        # drop_names_set (guards hand-crafted inventories without recommended_drop_experts).
        for canon, existing_map in sorted(donor_experts_by_layer.items()):
            moe_idxs = {
                idx
                for idx, tnames in existing_map.items()
                if any(
                    (
                        comp_by_name[t].modality == "moe_expert"
                        if t in comp_by_name
                        else _classify_static_name(t, ())[0] == "moe_expert"
                    )
                    for t in tnames
                )
            }
            if moe_idxs and all(
                any(t in drop_names_set for t in existing_map[idx]) for idx in moe_idxs
            ):
                raise DonorError(
                    f"cannot excise all {len(moe_idxs)} experts in {canon!r}; "
                    "at least 1 must survive",
                    code="donor.invalid",
                    path=canon,
                )

        params_before = 0
        bytes_before = 0
        params_dropped = 0
        bytes_dropped = 0
        actual_dropped: list[str] = []

        for name in plan.active_names:
            info = source.info(name)
            n_el = int(info.numel)
            n_by = int(info.nbytes)
            params_before += n_el
            bytes_before += n_by
            comp_entry = comp_by_name.get(name)
            mod_label = comp_entry.modality if comp_entry is not None else "unknown"
            if name in drop_names_set:
                plan.assign(
                    name,
                    Drop(),
                    why=f"modality excision: drop {mod_label} tensor (keeping {kept_tuple})",
                )
                params_dropped += n_el
                bytes_dropped += n_by
                actual_dropped.append(name)
            else:
                plan.assign(
                    name,
                    Keep(),
                    why=f"modality excision: keep {mod_label} tensor",
                )

        params_after = params_before - params_dropped
        bytes_after = bytes_before - bytes_dropped
        prf = (params_dropped / params_before) if params_before > 0 else 0.0
        brf = (bytes_dropped / bytes_before) if bytes_before > 0 else 0.0
        return ModalityExcisionResult(
            kept_modalities=kept_tuple,
            pruned_model=None,
            compression_plan=plan,
            dropped_names=tuple(sorted(actual_dropped)),
            dropped_experts=MappingProxyType(dropped_experts),
            params_before=params_before,
            params_after=params_after,
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            param_reduction_fraction=_canonical_zero(min(1.0, max(0.0, prf))),
            byte_reduction_fraction=_canonical_zero(min(1.0, max(0.0, brf))),
            measured_text_drift=None,
            text_preservation_ok=None,
        )

    # Path B: live PyTorch nn.Module -> clean deep-copied physically pruned nn.Module.
    if not _is_torch_module(source):
        raise DonorError(
            f"excise_modality requires a PyTorch nn.Module or open Donor handle, "
            f"got {type(source).__name__}",
            code="donor.invalid",
        )

    import torch

    if router_stats is not None:
        rs_analyses = _analyze_router_stats(router_stats, target_modality=target, threshold=thresh)
        for canon_router, analysis in sorted(rs_analyses.items()):
            _validate_router_analysis_on_module(source, canon_router, analysis, torch)

    params_before = sum(int(p.numel()) for p in source.parameters())
    bytes_before = sum(int(p.numel() * p.element_size()) for p in source.parameters())
    pruned = copy.deepcopy(source)

    # Propagate drops to tied parameter aliases whose own classified modality is outside
    # kept_set (named_parameters(remove_duplicate=True) only surfaced the first alias).
    # Never drop an alias whose own modality is in kept_set so a kept tensor stays intact.
    tied_groups: dict[tuple[int, int], list[str]] = {}
    for pname, pval in pruned.named_parameters(remove_duplicate=False):
        key_id = (0, int(pval.data_ptr())) if pval.numel() > 0 else (1, id(pval))
        tied_groups.setdefault(key_id, []).append(pname)
    for tied_names in tied_groups.values():
        if len(tied_names) < 2:
            continue
        for pname in tied_names:
            if pname in non_expert_drop_set:
                continue
            comp_entry = comp_by_name.get(pname)
            alias_mod = (
                comp_entry.modality
                if comp_entry is not None
                else _classify_static_name(pname, ())[0]
            )
            if (
                alias_mod in ("vision", "audio", "multimodal_bridge", "text")
                and alias_mod not in kept_set
            ):
                non_expert_drop_set.add(pname)
                drop_names_set.add(pname)

    # Stage 1: Physically remove excised non-expert modality submodules & standalone params.
    # Identify submodules whose ENTIRE parameter set is marked for excision.
    mod_all_params: dict[str, list[str]] = {}
    for pname, _p in pruned.named_parameters(remove_duplicate=False):
        parts = pname.split(".")
        for depth in range(1, len(parts)):
            prefix = ".".join(parts[:depth])
            mod_all_params.setdefault(prefix, []).append(pname)

    removable_submodules: list[str] = []
    for mod_path, pnames in sorted(
        mod_all_params.items(), key=lambda kv: (kv[0].count("."), kv[0])
    ):
        if pnames and all(p in non_expert_drop_set for p in pnames):
            # Skip if an ancestor is already queued for removal.
            if any(mod_path.startswith(anc + ".") for anc in removable_submodules):
                continue
            removable_submodules.append(mod_path)

    for mod_path in removable_submodules:
        pair = _split_parent_attr(pruned, mod_path)
        if pair is None:
            continue
        parent, attr = pair
        if isinstance(parent, torch.nn.ModuleDict):
            if attr in parent:
                del parent[attr]
        elif isinstance(parent, torch.nn.ModuleList):
            idx = int(attr)
            if 0 <= idx < len(parent):
                parent[idx] = torch.nn.Identity()
        elif isinstance(parent, torch.nn.Sequential):
            if attr in parent._modules:
                parent._modules[attr] = torch.nn.Identity()
        else:
            setattr(parent, attr, None)

    # Remove any remaining standalone excised nn.Parameter attributes directly on surviving modules.
    for pname in sorted(non_expert_drop_set):
        pair = _split_parent_attr(pruned, pname)
        if pair is None:
            continue
        parent, attr = pair
        if hasattr(parent, "_parameters") and attr in parent._parameters:
            delattr(parent, attr)
            setattr(parent, attr, None)

    # Stage 2: Physically prune dead MoE experts AND slice paired router nn.Linear gates.
    # Resolve all targets first and merge drop index sets by physical module identity so
    # aliasing keys can never slice the same expert bank twice with shifted indices.
    if prune_unused_experts and dropped_experts:
        bank_targets: dict[
            int,
            tuple[str, Any, dict[tuple[int, str], tuple[Any, str]], set[int]],
        ] = {}
        stacked_targets: dict[
            int,
            tuple[str, Any, Any, list[tuple[str, Any]], set[int]],
        ] = {}

        for layer_key, drop_idxs in sorted(dropped_experts.items()):
            if not drop_idxs:
                continue
            min_idx = min(drop_idxs)
            if min_idx < 0:
                raise DonorError(
                    f"dropped expert index {min_idx} in {layer_key!r} must be >= 0",
                    code="donor.shape_mismatch",
                    path=layer_key,
                )
            banks = _find_moe_expert_banks(pruned, layer_key, torch)
            if banks:
                for container, experts_attr, experts_list in banks:
                    bank_id = id(experts_list)
                    if bank_id not in bank_targets:
                        bank_targets[bank_id] = (
                            layer_key,
                            experts_list,
                            {(id(container), experts_attr): (container, experts_attr)},
                            set(drop_idxs),
                        )
                    else:
                        _, _, containers_map, merged_drops = bank_targets[bank_id]
                        containers_map[(id(container), experts_attr)] = (container, experts_attr)
                        merged_drops.update(drop_idxs)
                continue

            if any(
                layer_key == rm or layer_key.startswith(rm + ".") for rm in removable_submodules
            ):
                continue

            # Check for stacked 3-D expert Parameter tensors under layer_key.
            layer_mod = _resolve_submodule(pruned, layer_key)
            if layer_mod is None:
                raise DonorError(
                    f"cannot locate MoE layer {layer_key!r} for expert excision",
                    code="donor.shape_mismatch",
                    path=layer_key,
                )
            stacked_list = _find_stacked_moe_targets(pruned, layer_key, torch)
            if not stacked_list:
                raise DonorError(
                    f"MoE layer {layer_key!r} has no expert ModuleList or stacked 3-D "
                    "expert parameter",
                    code="donor.shape_mismatch",
                    path=layer_key,
                )
            for router_container, param_owner, stacked_params in stacked_list:
                owner_id = id(param_owner)
                if owner_id not in stacked_targets:
                    stacked_targets[owner_id] = (
                        layer_key,
                        router_container,
                        param_owner,
                        stacked_params,
                        set(drop_idxs),
                    )
                else:
                    stacked_targets[owner_id][4].update(drop_idxs)

        validated_banks: list[
            tuple[Any, dict[tuple[int, str], tuple[Any, str]], int, list[int]]
        ] = []
        for rep_key, experts_list, containers_map, drop_set in bank_targets.values():
            orig_n = len(experts_list)
            max_idx = max(drop_set)
            if max_idx >= orig_n:
                raise DonorError(
                    f"dropped expert index {max_idx} out of range for {rep_key!r} "
                    f"({orig_n} experts)",
                    code="donor.shape_mismatch",
                    path=rep_key,
                )
            keep_indices = [i for i in range(orig_n) if i not in drop_set]
            if not keep_indices:
                raise DonorError(
                    f"cannot excise all {orig_n} experts in {rep_key!r}; at least 1 must survive",
                    code="donor.invalid",
                    path=rep_key,
                )
            validated_banks.append((experts_list, containers_map, orig_n, keep_indices))

        validated_stacked: list[
            tuple[Any, Any, list[tuple[str, Any, list[int]]], int | None, list[int]]
        ] = []
        for (
            rep_key,
            router_container,
            param_owner,
            stacked_params,
            drop_set,
        ) in stacked_targets.values():
            max_idx = max(drop_set)
            param_plans: list[tuple[str, Any, list[int]]] = []
            orig_e: int | None = None
            keep_list: list[int] = []
            for p_attr, p_val in stacked_params:
                e_dim = int(p_val.shape[0])
                if max_idx >= e_dim:
                    raise DonorError(
                        f"dropped expert index {max_idx} out of range for "
                        f"{rep_key!r}.{p_attr} ({e_dim} experts)",
                        code="donor.shape_mismatch",
                        path=rep_key,
                    )
                orig_e = e_dim
                keep_list = [i for i in range(orig_e) if i not in drop_set]
                if not keep_list:
                    raise DonorError(
                        f"cannot excise all {orig_e} experts in {rep_key!r}; "
                        "at least 1 must survive",
                        code="donor.invalid",
                        path=rep_key,
                    )
                param_plans.append((p_attr, p_val, keep_list))
            validated_stacked.append(
                (router_container, param_owner, param_plans, orig_e, keep_list)
            )

        for experts_list, containers_map, orig_n, keep_indices in validated_banks:
            new_experts = torch.nn.ModuleList([experts_list[i] for i in keep_indices])
            sliced_containers: set[int] = set()
            for container, experts_attr in containers_map.values():
                if isinstance(container, torch.nn.ModuleDict):
                    container[experts_attr] = new_experts
                else:
                    setattr(container, experts_attr, new_experts)
                cid = id(container)
                if cid not in sliced_containers:
                    _slice_paired_router(container, orig_n, keep_indices, torch)
                    sliced_containers.add(cid)

        for router_container, param_owner, param_plans, orig_e, keep_list in validated_stacked:
            for p_attr, p_val, p_keep in param_plans:
                idx_t = torch.tensor(p_keep, dtype=torch.long, device=p_val.device)
                setattr(
                    param_owner,
                    p_attr,
                    torch.nn.Parameter(
                        p_val.detach()[idx_t].clone(), requires_grad=p_val.requires_grad
                    ),
                )
            if orig_e is not None:
                _slice_paired_router(router_container, orig_e, keep_list, torch)

    # Stage 3: Optional multimodal vocabulary row pruning.
    vocab_keep_info: tuple[int, list[int]] | None = None
    if clean_vocab_ids:
        vocab_keep_info = _prune_vocab_on_module(pruned, clean_vocab_ids, torch)

    params_after = sum(int(p.numel()) for p in pruned.parameters())
    bytes_after = sum(int(p.numel() * p.element_size()) for p in pruned.parameters())
    prf = ((params_before - params_after) / params_before) if params_before > 0 else 0.0
    brf = ((bytes_before - bytes_after) / bytes_before) if bytes_before > 0 else 0.0
    prf = _canonical_zero(min(1.0, max(0.0, prf)))
    brf = _canonical_zero(min(1.0, max(0.0, brf)))

    # Stage 4: Scale-safe text preservation certification on calibration_inputs.
    measured_drift: float | None = None
    preservation_ok: bool | None = None
    if calibration_inputs is not None:
        was_src_train = bool(source.training)
        was_pruned_train = bool(pruned.training)
        try:
            source.eval()
            pruned.eval()
            with torch.no_grad():
                out_src = _extract_tensor_output(_call_model(source, calibration_inputs), torch)
                pruned_inputs = (
                    _remap_token_ids(
                        calibration_inputs, vocab_keep_info[1], vocab_keep_info[0], torch
                    )
                    if vocab_keep_info is not None
                    else calibration_inputs
                )
                out_pruned = _extract_tensor_output(_call_model(pruned, pruned_inputs), torch)
                if (
                    vocab_keep_info is not None
                    and out_src.ndim >= 1
                    and out_src.shape[-1] == vocab_keep_info[0]
                    and out_pruned.shape[-1] == len(vocab_keep_info[1])
                ):
                    idx_v = torch.tensor(
                        vocab_keep_info[1], dtype=torch.long, device=out_src.device
                    )
                    out_src = out_src.index_select(-1, idx_v)
                ref_np = out_src.detach().to(device="cpu", dtype=torch.float64).numpy()
                cand_np = out_pruned.detach().to(device="cpu", dtype=torch.float64).numpy()
                measured_drift = _normalized_l2_drift_f64(ref_np, cand_np)
                preservation_ok = bool(measured_drift <= drift_limit)
        finally:
            source.train(was_src_train)
            pruned.train(was_pruned_train)

    return ModalityExcisionResult(
        kept_modalities=kept_tuple,
        pruned_model=pruned,
        compression_plan=None,
        dropped_names=tuple(sorted(drop_names_set)),
        dropped_experts=MappingProxyType(dropped_experts),
        params_before=params_before,
        params_after=params_after,
        bytes_before=bytes_before,
        bytes_after=bytes_after,
        param_reduction_fraction=prf,
        byte_reduction_fraction=brf,
        measured_text_drift=measured_drift,
        text_preservation_ok=preservation_ok,
    )


# --------------------------------------------------------------------------- 3. metamorphosis


class BidirectionalEncoderModule:
    """Hook-free bidirectional encoder wrapper over an unmasked backbone.

    Subclasses ``torch.nn.Module`` lazily on first construction so importing
    :mod:`arah.donor.surgery` never eagerly imports ``torch``. Every instance satisfies both
    ``isinstance(enc, BidirectionalEncoderModule)`` and ``isinstance(enc, torch.nn.Module)``.
    """

    backbone: Any
    pooling: PoolingKind
    whitening_head: Any

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        if cls is BidirectionalEncoderModule:
            torch_cls = _get_torch_bidirectional_encoder_class()
            return torch_cls(*args, **kwargs)
        return super().__new__(cls)


_BIDIRECTIONAL_ENCODER_CLASS_CACHE: type[Any] | None = None
_BIDIRECTIONAL_MHA_CLASS_CACHE: type[Any] | None = None
_BIDIRECTIONAL_ENC_LAYER_CLASS_CACHE: type[Any] | None = None
_BIDIRECTIONAL_DEC_LAYER_CLASS_CACHE: type[Any] | None = None


def _register_lazy_torch_class(cls: type[Any]) -> type[Any]:
    cls.__module__ = __name__
    cls.__qualname__ = cls.__name__
    globals()[cls.__name__] = cls
    return cls


def _is_causal_upper_mask(mask: Any, torch_mod: Any) -> bool:
    """Detect whether a 2-D or 3-D square attention mask is an upper-triangular causal mask."""
    if not isinstance(mask, torch_mod.Tensor) or mask.ndim not in (2, 3):
        return False
    t0, t1 = int(mask.shape[-2]), int(mask.shape[-1])
    if t0 != t1 or t0 < 2 or mask.numel() == 0:
        return False
    triu = torch_mod.triu(
        torch_mod.ones((t0, t1), dtype=torch_mod.bool, device=mask.device), diagonal=1
    )
    tril = ~triu
    upper = mask[..., triu]
    lower = mask[..., tril]
    if mask.dtype == torch_mod.bool:
        return bool(upper.all() and (~lower).all())
    if mask.is_floating_point():
        upper_blocked = bool(torch_mod.isneginf(upper).all() or (upper <= -1e4).all())
        lower_open = bool((lower == 0.0).all())
        return upper_blocked and lower_open
    return False


def _get_bidirectional_mha_class() -> type[Any]:
    global _BIDIRECTIONAL_MHA_CLASS_CACHE
    if _BIDIRECTIONAL_MHA_CLASS_CACHE is not None:
        return _BIDIRECTIONAL_MHA_CLASS_CACHE

    import torch

    class _BidirectionalMultiheadAttention(torch.nn.MultiheadAttention):
        """Hook-free ``nn.MultiheadAttention`` subclass enforcing bidirectional attention."""

        def forward(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            key_padding_mask: torch.Tensor | None = None,
            need_weights: bool = True,
            attn_mask: torch.Tensor | None = None,
            average_attn_weights: bool = True,
            is_causal: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            clean_mask = None if _is_causal_upper_mask(attn_mask, torch) else attn_mask
            return super().forward(
                query,
                key,
                value,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=clean_mask,
                average_attn_weights=average_attn_weights,
                is_causal=False,
            )

    _BIDIRECTIONAL_MHA_CLASS_CACHE = _register_lazy_torch_class(_BidirectionalMultiheadAttention)
    return _BIDIRECTIONAL_MHA_CLASS_CACHE


def _get_bidirectional_transformer_encoder_layer_class() -> type[Any]:
    global _BIDIRECTIONAL_ENC_LAYER_CLASS_CACHE
    if _BIDIRECTIONAL_ENC_LAYER_CLASS_CACHE is not None:
        return _BIDIRECTIONAL_ENC_LAYER_CLASS_CACHE

    import torch

    class _BidirectionalTransformerEncoderLayer(torch.nn.TransformerEncoderLayer):
        """Hook-free ``nn.TransformerEncoderLayer`` subclass stripping causal masks before
        the C++ fast path executes."""

        def forward(
            self,
            src: torch.Tensor,
            src_mask: torch.Tensor | None = None,
            src_key_padding_mask: torch.Tensor | None = None,
            is_causal: bool = False,
        ) -> torch.Tensor:
            clean_mask = None if _is_causal_upper_mask(src_mask, torch) else src_mask
            return super().forward(
                src,
                src_mask=clean_mask,
                src_key_padding_mask=src_key_padding_mask,
                is_causal=False,
            )

    _BIDIRECTIONAL_ENC_LAYER_CLASS_CACHE = _register_lazy_torch_class(
        _BidirectionalTransformerEncoderLayer
    )
    return _BIDIRECTIONAL_ENC_LAYER_CLASS_CACHE


def _get_bidirectional_transformer_decoder_layer_class() -> type[Any]:
    global _BIDIRECTIONAL_DEC_LAYER_CLASS_CACHE
    if _BIDIRECTIONAL_DEC_LAYER_CLASS_CACHE is not None:
        return _BIDIRECTIONAL_DEC_LAYER_CLASS_CACHE

    import torch

    class _BidirectionalTransformerDecoderLayer(torch.nn.TransformerDecoderLayer):
        """Hook-free ``nn.TransformerDecoderLayer`` subclass stripping causal target masks."""

        def forward(
            self,
            tgt: torch.Tensor,
            memory: torch.Tensor,
            tgt_mask: torch.Tensor | None = None,
            memory_mask: torch.Tensor | None = None,
            tgt_key_padding_mask: torch.Tensor | None = None,
            memory_key_padding_mask: torch.Tensor | None = None,
            tgt_is_causal: bool = False,
            memory_is_causal: bool = False,
        ) -> torch.Tensor:
            clean_tgt_mask = None if _is_causal_upper_mask(tgt_mask, torch) else tgt_mask
            return super().forward(
                tgt,
                memory,
                tgt_mask=clean_tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                tgt_is_causal=False,
                memory_is_causal=memory_is_causal,
            )

    _BIDIRECTIONAL_DEC_LAYER_CLASS_CACHE = _register_lazy_torch_class(
        _BidirectionalTransformerDecoderLayer
    )
    return _BIDIRECTIONAL_DEC_LAYER_CLASS_CACHE


def _pool_sequence(
    hidden: Any,
    pooling: PoolingKind,
    attention_mask: Any,
    torch_mod: Any,
) -> Any:
    if pooling == "none" or hidden.ndim < 3:
        return hidden
    mask: Any = None
    if attention_mask is not None:
        if not isinstance(attention_mask, torch_mod.Tensor):
            raise DonorError(
                "attention_mask must be a torch.Tensor or None, "
                f"got {type(attention_mask).__name__}",
                code="donor.invalid",
            )
        mask = attention_mask.to(device=hidden.device)
        if mask.ndim != 2 or tuple(mask.shape) != (int(hidden.shape[0]), int(hidden.shape[1])):
            raise DonorError(
                f"attention_mask must be 2-D ({int(hidden.shape[0])}, {int(hidden.shape[1])}), "
                f"got shape {tuple(mask.shape)}",
                code="donor.shape_mismatch",
            )
    if int(hidden.shape[1]) == 0:
        return hidden.new_zeros((hidden.shape[0], *hidden.shape[2:]))
    if mask is None:
        if pooling == "cls":
            return hidden[:, 0, ...]
        if pooling == "mean":
            return hidden.mean(dim=1)
        if pooling == "last":
            return hidden[:, -1, ...]
        if pooling == "max":
            return hidden.max(dim=1).values
        return hidden

    mask_bool = mask > 0
    mask_f = mask_bool.to(dtype=hidden.dtype)
    extra_dims = (1,) * (hidden.ndim - 2)
    mask_exp_shape = (int(hidden.shape[0]), int(hidden.shape[1]), *extra_dims)
    has_tok_shape = (int(hidden.shape[0]), *extra_dims)
    has_tok = (mask_bool.sum(dim=1) > 0).reshape(has_tok_shape)

    if pooling == "cls":
        cls_tok = hidden[:, 0, ...]
        return torch_mod.where(has_tok, cls_tok, torch_mod.zeros_like(cls_tok))
    if pooling == "mean":
        denom = mask_f.sum(dim=1).clamp(min=1.0).reshape(has_tok_shape)
        return (hidden * mask_f.reshape(mask_exp_shape)).sum(dim=1) / denom
    if pooling == "last":
        positions = torch_mod.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        last_idx = (
            torch_mod.where(mask_bool, positions, torch_mod.zeros_like(positions)).max(dim=1).values
        )
        batch_idx = torch_mod.arange(hidden.shape[0], device=hidden.device)
        picked = hidden[batch_idx, last_idx, ...]
        return torch_mod.where(has_tok, picked, torch_mod.zeros_like(picked))
    if pooling == "max":
        fill_min = (
            torch_mod.finfo(hidden.dtype).min
            if hidden.is_floating_point()
            else torch_mod.iinfo(hidden.dtype).min
        )
        masked = hidden.masked_fill(~mask_bool.reshape(mask_exp_shape), fill_min)
        return torch_mod.where(
            has_tok, masked.max(dim=1).values, torch_mod.zeros_like(masked[:, 0, ...])
        )
    return hidden


def _get_torch_bidirectional_encoder_class() -> type[Any]:
    global _BIDIRECTIONAL_ENCODER_CLASS_CACHE
    if _BIDIRECTIONAL_ENCODER_CLASS_CACHE is not None:
        return _BIDIRECTIONAL_ENCODER_CLASS_CACHE

    import torch

    class _TorchBidirectionalEncoderModule(torch.nn.Module, BidirectionalEncoderModule):
        def __init__(
            self,
            backbone: torch.nn.Module,
            *,
            pooling: PoolingKind = "mean",
            whitening_head: torch.nn.Linear | None = None,
        ) -> None:
            super().__init__()
            _check_pooling(pooling, "pooling")
            self.backbone = backbone
            self.pooling: PoolingKind = pooling
            self.whitening_head = whitening_head
            try:
                sig = inspect.signature(backbone.forward)
                self._accepts_is_causal = "is_causal" in sig.parameters
            except (TypeError, ValueError):
                self._accepts_is_causal = False

        def encode_tokens(self, inputs: Any, **kwargs: Any) -> torch.Tensor:
            """Run the unmasked bidirectional backbone and return unpooled token states."""
            if self._accepts_is_causal and "is_causal" not in kwargs:
                kwargs = {**kwargs, "is_causal": False}
            if isinstance(inputs, Mapping):
                out = self.backbone(**{**inputs, **kwargs})
            elif isinstance(inputs, tuple):
                out = self.backbone(*inputs, **kwargs)
            else:
                out = self.backbone(inputs, **kwargs)
            extracted = _extract_tensor_output(out, torch)
            assert isinstance(extracted, torch.Tensor)
            return extracted

        def forward(
            self,
            inputs: Any,
            *,
            attention_mask: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            hidden = self.encode_tokens(inputs, **kwargs)
            pooled = _pool_sequence(hidden, self.pooling, attention_mask, torch)
            if self.whitening_head is not None:
                if pooled.dtype != self.whitening_head.weight.dtype:
                    pooled = pooled.to(dtype=self.whitening_head.weight.dtype)
                pooled = self.whitening_head(pooled)
            assert isinstance(pooled, torch.Tensor)
            return pooled

    _BIDIRECTIONAL_ENCODER_CLASS_CACHE = _register_lazy_torch_class(
        _TorchBidirectionalEncoderModule
    )
    return _BIDIRECTIONAL_ENCODER_CLASS_CACHE


_LAZY_TORCH_CLASSES: dict[str, Callable[[], type[Any]]] = {
    "_TorchBidirectionalEncoderModule": _get_torch_bidirectional_encoder_class,
    "_BidirectionalMultiheadAttention": _get_bidirectional_mha_class,
    "_BidirectionalTransformerEncoderLayer": _get_bidirectional_transformer_encoder_layer_class,
    "_BidirectionalTransformerDecoderLayer": _get_bidirectional_transformer_decoder_layer_class,
}


def __getattr__(name: str) -> Any:
    builder = _LAZY_TORCH_CLASSES.get(name)
    if builder is not None:
        return builder()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _unmask_causal_attention(backbone: Any, torch_mod: Any) -> tuple[str, ...]:
    """Walk ``backbone`` in place (on a deep copy) to unmask all causal attention layers."""
    nn = torch_mod.nn
    bidir_mha_cls = _get_bidirectional_mha_class()
    bidir_enc_layer_cls = _get_bidirectional_transformer_encoder_layer_class()
    bidir_dec_layer_cls = _get_bidirectional_transformer_decoder_layer_class()
    unmasked: list[str] = []

    for mod_name, mod in list(backbone.named_modules()):
        label = mod_name if mod_name else "<root>"
        touched = False

        for flag_name in ("is_causal", "causal"):
            if hasattr(mod, flag_name) and getattr(mod, flag_name) is True:
                setattr(mod, flag_name, False)
                touched = True

        # Unmask explicit causal_mask buffers (e.g., lower-triangular 0/1 or upper -inf masks).
        for buf_name, buf in list(mod.named_buffers(recurse=False)):
            if buf is None:
                continue
            low_b = buf_name.lower()
            if not (low_b == "causal_mask" or low_b.endswith("_causal_mask")):
                continue
            if buf.ndim >= 2 and buf.shape[-1] == buf.shape[-2] and buf.shape[-1] >= 2:
                if buf.dtype == torch_mod.bool:
                    # If lower-triangular True (keep-mask), set all True; if upper-triangular True
                    # (block-mask), set all False.
                    t = int(buf.shape[-1])
                    diag_val = bool(buf.reshape(-1, t, t)[0, 0, 0].item())
                    buf.fill_(diag_val)
                    touched = True
                elif buf.is_floating_point():
                    t = int(buf.shape[-1])
                    sample = buf.reshape(-1, t, t)[0]
                    if bool(torch_mod.isneginf(sample[0, -1])) or float(sample[0, -1]) <= -1e4:
                        buf.zero_()
                    else:
                        buf.fill_(1.0)
                    touched = True

        # Replace standard PyTorch attention / Transformer layers with hook-free bidirectional
        # subclasses preserving exact parameter/buffer objects and state_dict keys.
        if type(mod) is nn.MultiheadAttention:
            mod.__class__ = bidir_mha_cls
            touched = True
        elif type(mod) is nn.TransformerEncoderLayer:
            mod.__class__ = bidir_enc_layer_cls
            touched = True
        elif type(mod) is nn.TransformerDecoderLayer:
            mod.__class__ = bidir_dec_layer_cls
            touched = True

        if touched and label not in unmasked:
            unmasked.append(label)

    return tuple(unmasked)


def _needs_f64_fallback(
    arr_f64: NDArray[np.float64], cast_t: Any, head_dtype: Any, torch_mod: Any
) -> bool:
    """Return True if casting ``arr_f64`` to ``head_dtype`` overflows or underflows."""
    if not bool(torch_mod.isfinite(cast_t).all()):
        return True
    if arr_f64.size == 0:
        return False
    max_abs = float(np.max(np.abs(arr_f64)))
    if max_abs == 0.0:
        return False
    cast_max = float(cast_t.detach().abs().max().item())
    tiny_floor = float(torch_mod.finfo(head_dtype).tiny) * 16.0
    return cast_max == 0.0 or max_abs < tiny_floor


def _fit_whitening_linear(
    h_np: NDArray[np.float64],
    *,
    target_dim: int | None,
    ridge_lam: float,
    eps: float,
    out_dtype: Any,
    device: Any,
    torch_mod: Any,
) -> tuple[Any, NDArray[np.float64]]:
    """Fit closed-form scale-invariant ZCA (or PCA when ``target_dim < D``) whitening head."""
    n, d = h_np.shape
    if d < 1:
        raise DonorError(f"hidden dimension must be >= 1, got {d}", code="donor.invalid")
    if target_dim is not None and target_dim > d:
        raise DonorError(
            f"target_dim ({target_dim}) cannot exceed hidden dimension ({d})",
            code="donor.invalid",
        )
    k = d if target_dim is None else target_dim
    zero_var_tol = 64.0 * float(np.finfo(np.float64).eps)

    max_abs = float(np.max(np.abs(h_np)))
    is_constant_branch = False
    if max_abs == 0.0 or not math.isfinite(max_abs):
        w_f64 = np.eye(k, d, dtype=np.float64)
        b_f64 = np.zeros(k, dtype=np.float64)
        z_f64 = np.zeros((n, k), dtype=np.float64)
        is_constant_branch = True
    elif bool(np.all(h_np == h_np[:1])):
        w_f64 = np.eye(k, d, dtype=np.float64)
        b_f64 = -h_np[0, :k].copy()
        z_f64 = np.zeros((n, k), dtype=np.float64)
        is_constant_branch = True
    else:
        _, exp_s = math.frexp(max_abs)
        with np.errstate(over="ignore", under="ignore"):
            h_s = np.ldexp(h_np, -exp_s) if exp_s != 0 else h_np
        mu_s = np.mean(h_s, axis=0)
        c_s = h_s - mu_s
        if float(np.max(np.abs(c_s))) <= zero_var_tol:
            w_f64 = np.eye(k, d, dtype=np.float64)
            with np.errstate(over="ignore", under="ignore"):
                mu_full = np.ldexp(mu_s, exp_s) if exp_s != 0 else mu_s
            b_f64 = -mu_full[:k].copy()
            z_f64 = np.zeros((n, k), dtype=np.float64)
            is_constant_branch = True
        else:
            denom_sqrt = math.sqrt(float(max(n - 1, 1)))
            c_norm = c_s / denom_sqrt
            _u, sv, vt = np.linalg.svd(c_norm, full_matrices=True)
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                lam = sv * sv
                lam_max = float(lam[0]) if lam.size > 0 and float(lam[0]) > 0.0 else 1.0
                tau = (ridge_lam + eps) * lam_max
                if not (math.isfinite(tau) and tau > 0.0):
                    raise DonorError(
                        "whitening regularization parameter tau overflowed or underflowed float64",
                        code="donor.overflow",
                    )
                # Pad eigenvalues to full dimension D with zeros for any null directions.
                full_lam = np.zeros(d, dtype=np.float64)
                full_lam[: lam.size] = lam
                denom = full_lam + tau
                if not (bool(np.all(np.isfinite(denom))) and bool(np.all(denom > 0.0))):
                    raise DonorError(
                        "whitening regularized eigenvalues overflowed or underflowed float64",
                        code="donor.overflow",
                    )
                inv_sqrt = 1.0 / np.sqrt(denom)
                if not bool(np.all(np.isfinite(inv_sqrt))):
                    raise DonorError(
                        "whitening inverse square-root eigenvalues are non-finite",
                        code="donor.overflow",
                    )

                # Exact ZCA (k == D) or top-k PCA whitening projection (k < D).
                w_scaled = (
                    (vt.T * inv_sqrt[None, :]) @ vt if k == d else inv_sqrt[:k, None] * vt[:k, :]
                )
                if not (
                    bool(np.all(np.isfinite(w_scaled))) and float(np.max(np.abs(w_scaled))) > 0.0
                ):
                    raise DonorError(
                        "whitening projection matrix overflowed or underflowed to zero",
                        code="donor.overflow",
                    )

                # Compute whitened calibration states in scaled coordinates (overflow-safe).
                z_f64 = c_s @ w_scaled.T
                w_f64 = np.ldexp(w_scaled, -exp_s) if exp_s != 0 else w_scaled
                b_f64 = -(w_scaled @ mu_s)

            if not (
                bool(np.all(np.isfinite(w_f64)))
                and bool(np.all(np.isfinite(b_f64)))
                and bool(np.all(np.isfinite(z_f64)))
            ):
                raise DonorError(
                    "whitening head weights overflow float64 due to extreme input scale",
                    code="donor.overflow",
                )
            if float(np.max(np.abs(w_f64))) == 0.0:
                raise DonorError(
                    "whitening head weights underflow float64 due to extreme input scale",
                    code="donor.overflow",
                )

    # Choose head dtype: use backbone's dtype if neither overflowing nor underflowing,
    # otherwise fall back to float64 cleanly.
    head_dtype = out_dtype if out_dtype.is_floating_point else torch_mod.float32
    w_t = torch_mod.from_numpy(np.ascontiguousarray(w_f64)).to(device=device, dtype=head_dtype)
    b_t = torch_mod.from_numpy(np.ascontiguousarray(b_f64)).to(device=device, dtype=head_dtype)
    bias_needs_f64 = (
        _needs_f64_fallback(b_f64, b_t, head_dtype, torch_mod)
        if is_constant_branch
        else (not bool(torch_mod.isfinite(b_t).all().item()))
    )
    if head_dtype != torch_mod.float64 and (
        _needs_f64_fallback(w_f64, w_t, head_dtype, torch_mod) or bias_needs_f64
    ):
        head_dtype = torch_mod.float64
        w_t = torch_mod.from_numpy(np.ascontiguousarray(w_f64)).to(device=device, dtype=head_dtype)
        b_t = torch_mod.from_numpy(np.ascontiguousarray(b_f64)).to(device=device, dtype=head_dtype)

    head = torch_mod.nn.Linear(d, k, bias=True, device=device, dtype=head_dtype)
    with torch_mod.no_grad():
        head.weight.copy_(w_t)
        head.bias.copy_(b_t)
    return head, z_f64


def _perturb_last_token(inputs: Any, model: Any, torch_mod: Any) -> Any | None:
    """Create a clean copy of ``inputs`` with ONLY the last position ``T - 1`` perturbed."""
    nn = torch_mod.nn
    embeddings: list[tuple[str, int]] = [
        (name, int(m.num_embeddings))
        for name, m in model.named_modules()
        if isinstance(m, nn.Embedding)
    ]

    def _select_vocab_size(t_max: int) -> int | None:
        valid = [(name, v) for name, v in embeddings if v >= t_max + 1]
        if not valid:
            return None
        tier0 = [
            v
            for name, v in valid
            if _is_text_vocab_embedding_name(name) and not _is_non_vocab_embedding_name(name)
        ]
        if tier0:
            return max(tier0)
        tier1 = [v for name, v in valid if not _is_non_vocab_embedding_name(name)]
        if tier1:
            return min(tier1)
        return None

    def _perturb_tensor(t: Any) -> Any | None:
        if (
            not isinstance(t, torch_mod.Tensor)
            or t.ndim < 2
            or int(t.shape[1]) < 2
            or t.numel() == 0
        ):
            return None
        pert = t.clone()
        if t.is_floating_point():
            max_abs = float(t.detach().abs().max().item())
            if not math.isfinite(max_abs):
                return None
            max_f = float(torch_mod.finfo(t.dtype).max)
            if max_abs > max_f * 0.25:
                pert[:, -1, ...] = -pert[:, -1, ...] * 0.5
            else:
                delta = max(max_abs * 0.5, 1.0)
                pert[:, -1, ...] = -pert[:, -1, ...] + delta
            return pert
        if t.dtype in (
            torch_mod.int8,
            torch_mod.int16,
            torch_mod.int32,
            torch_mod.int64,
            torch_mod.uint8,
        ):
            t_min = int(t.min().item())
            t_max = int(t.max().item())
            if t_min < 0:
                return None
            emb_vocab = _select_vocab_size(t_max)
            if emb_vocab is not None and emb_vocab >= 2:
                mod_v = emb_vocab
            elif t_max >= 1:
                mod_v = t_max + 1
            else:
                return None
            mod_v = min(mod_v, int(torch_mod.iinfo(t.dtype).max) + 1)
            if mod_v < 2:
                return None
            last_vals = pert[:, -1, ...].to(torch_mod.long)
            next_vals = torch_mod.where(
                last_vals >= (mod_v - 1),
                torch_mod.zeros_like(last_vals),
                last_vals + 1,
            )
            pert[:, -1, ...] = next_vals.to(dtype=t.dtype)
            return pert
        return None

    if isinstance(inputs, torch_mod.Tensor):
        return _perturb_tensor(inputs)
    if isinstance(inputs, tuple) and inputs:
        p0 = _perturb_tensor(inputs[0])
        if p0 is None:
            return None
        return (p0, *inputs[1:])
    if isinstance(inputs, Mapping):
        for key in ("input_ids", "inputs_embeds", "x", "tokens", "hidden_states"):
            if key in inputs:
                pk = _perturb_tensor(inputs[key])
                if pk is not None:
                    return {**inputs, key: pk}
        for key, val in inputs.items():
            if key in _NON_TOKEN_MASK_KEYS:
                continue
            pk = _perturb_tensor(val)
            if pk is not None:
                return {**inputs, key: pk}
    return None


def _as_hidden_matrix_f64(
    raw: Any, what: str, torch_mod: Any
) -> tuple[NDArray[np.float64], Any, Any]:
    """Convert 2-D ``(N, D)`` or 3-D ``(B, T, D)`` hidden states to contiguous finite float64."""
    if isinstance(raw, torch_mod.Tensor):
        t = raw.detach()
        if t.dtype == torch_mod.bool or t.is_complex():
            raise DonorError(f"{what} must be real numeric, got {t.dtype}", code="donor.invalid")
        dev = t.device
        dt = t.dtype if t.is_floating_point() else torch_mod.float32
        arr = t.to(device="cpu", dtype=torch_mod.float64).numpy()
    else:
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (ValueError, TypeError, OverflowError) as exc:
            raise DonorError(
                f"{what} must be a finite real tensor/array: {exc}", code="donor.invalid"
            ) from exc
        dev = torch_mod.device("cpu")
        dt = torch_mod.float32
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim != 2:
        raise DonorError(
            f"{what} must be 2-D (N, D) or 3-D (B, T, D), got shape {arr.shape}",
            code="donor.shape_mismatch",
        )
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise DonorError(f"{what} must be non-empty, got shape {arr.shape}", code="donor.invalid")
    if not bool(np.all(np.isfinite(arr))):
        raise DonorError(f"{what} contains non-finite values", code="donor.nonfinite")
    return np.ascontiguousarray(arr, dtype=np.float64), dt, dev


def metamorphose_causal_to_bidirectional(
    model: Any,
    *,
    calibration_inputs: Any = None,
    calibration_hidden: Any = None,
    pooling: PoolingKind = "mean",
    add_whitening_head: bool = True,
    target_dim: int | None = None,
    ridge_lam: float = 1e-3,
    eps: float = 1e-5,
    verify_symmetry: bool = True,
) -> BidirectionalMetamorphosisResult:
    """Convert a causal model into a bidirectional encoder with optional closed-form whitening.

    Never mutates ``model`` in place: operates on a clean deep copy, unmasks causal
    attention layers without PyTorch hooks, wraps the backbone in a
    :class:`BidirectionalEncoderModule` (subclassing ``torch.nn.Module``), fits a closed-form
    scale-invariant ZCA/PCA isotropy whitening head in float64 when calibration states are
    provided, and optionally certifies bidirectional token sensitivity (perturbing token
    ``T - 1`` and measuring change at token ``0``).
    """
    import torch

    if not isinstance(model, torch.nn.Module):
        raise DonorError(
            f"model must be a torch.nn.Module, got {type(model).__name__}",
            code="donor.invalid",
        )
    pool_clean = _check_pooling(pooling, "pooling")
    _check_strict_bool(add_whitening_head, "add_whitening_head")
    _check_strict_bool(verify_symmetry, "verify_symmetry")
    if target_dim is not None:
        _check_strict_int(target_dim, "target_dim", min_value=1)
    r_lam = _check_finite_float(ridge_lam, "ridge_lam", min_value=0.0)
    eps_clean = _check_finite_float(eps, "eps", min_value=0.0)
    if eps_clean <= 0.0:
        raise DonorError(f"eps must be strictly positive, got {eps!r}", code="donor.invalid")

    backbone = copy.deepcopy(model)
    unmasked_layers = _unmask_causal_attention(backbone, torch)

    # Probe backbone device / dtype cleanly.
    first_param = next(backbone.parameters(), None)
    backbone_device = first_param.device if first_param is not None else torch.device("cpu")
    backbone_dtype = (
        first_param.dtype
        if (first_param is not None and first_param.is_floating_point())
        else torch.float32
    )

    was_orig_train = bool(model.training)
    was_bb_train = bool(backbone.training)
    encoder: Any = None
    whitening_head: Any = None
    whitening_applied = False
    erank_before: float | None = None
    erank_after: float | None = None
    aniso_before: float | None = None
    aniso_after: float | None = None
    sens_before: float | None = None
    sens_after: float | None = None

    try:
        model.eval()
        backbone.eval()

        # Build temporary wrapper without whitening to extract unmasked states cleanly.
        encoder = BidirectionalEncoderModule(backbone, pooling=pool_clean, whitening_head=None)
        encoder.eval()

        h_fit_np: NDArray[np.float64] | None = None
        h_causal_np: NDArray[np.float64] | None = None
        fit_dtype = backbone_dtype
        fit_device = backbone_device

        if calibration_hidden is not None:
            h_fit_np, fit_dtype, fit_device = _as_hidden_matrix_f64(
                calibration_hidden, "calibration_hidden", torch
            )
            fit_device = backbone_device
            fit_dtype = backbone_dtype
        elif calibration_inputs is not None:
            with torch.no_grad():
                tok_unmasked = encoder.encode_tokens(calibration_inputs)
                tok_causal = _extract_tensor_output(_call_model(model, calibration_inputs), torch)
                if tok_unmasked.ndim == 3 and pool_clean != "none":
                    cal_mask = (
                        calibration_inputs.get("attention_mask")
                        if isinstance(calibration_inputs, Mapping)
                        else None
                    )
                    if not (
                        isinstance(cal_mask, torch.Tensor)
                        and cal_mask.ndim == 2
                        and tuple(cal_mask.shape)
                        == (int(tok_unmasked.shape[0]), int(tok_unmasked.shape[1]))
                    ):
                        cal_mask = None
                    pooled_unmasked = _pool_sequence(tok_unmasked, pool_clean, cal_mask, torch)
                    pooled_causal = _pool_sequence(tok_causal, pool_clean, cal_mask, torch)
                    d_dim = int(pooled_unmasked.shape[-1])
                    if int(pooled_unmasked.shape[0]) >= max(4, min(d_dim, 8)):
                        h_fit_np, fit_dtype, fit_device = _as_hidden_matrix_f64(
                            pooled_unmasked, "pooled calibration states", torch
                        )
                        h_causal_np, _, _ = _as_hidden_matrix_f64(
                            pooled_causal, "causal calibration states", torch
                        )
                    else:
                        h_fit_np, fit_dtype, fit_device = _as_hidden_matrix_f64(
                            tok_unmasked, "token calibration states", torch
                        )
                        h_causal_np, _, _ = _as_hidden_matrix_f64(
                            tok_causal, "causal token states", torch
                        )
                else:
                    h_fit_np, fit_dtype, fit_device = _as_hidden_matrix_f64(
                        tok_unmasked, "calibration states", torch
                    )
                    h_causal_np, _, _ = _as_hidden_matrix_f64(
                        tok_causal, "causal calibration states", torch
                    )

        if add_whitening_head:
            if h_fit_np is not None:
                erank_before = _effective_rank_f64(h_fit_np)
                aniso_before = _anisotropy_f64(h_fit_np)
                whitening_head, z_np = _fit_whitening_linear(
                    h_fit_np,
                    target_dim=target_dim,
                    ridge_lam=r_lam,
                    eps=eps_clean,
                    out_dtype=fit_dtype,
                    device=fit_device,
                    torch_mod=torch,
                )
                encoder = BidirectionalEncoderModule(
                    backbone, pooling=pool_clean, whitening_head=whitening_head
                )
                encoder.eval()
                whitening_applied = True
                erank_after = _effective_rank_f64(z_np)
                aniso_after = _anisotropy_f64(z_np)
            elif target_dim is not None:
                raise DonorError(
                    "target_dim requires calibration_inputs or calibration_hidden to fit the "
                    "PCA whitening projection head",
                    code="donor.invalid",
                )
        elif h_fit_np is not None:
            ref_h = h_causal_np if h_causal_np is not None else h_fit_np
            erank_before = _effective_rank_f64(ref_h)
            aniso_before = _anisotropy_f64(ref_h)
            erank_after = _effective_rank_f64(h_fit_np)
            aniso_after = _anisotropy_f64(h_fit_np)

        if verify_symmetry and calibration_inputs is not None:
            perturbed = _perturb_last_token(calibration_inputs, model, torch)
            if perturbed is not None:
                with torch.no_grad():
                    y0 = _extract_tensor_output(_call_model(model, calibration_inputs), torch)
                    y1 = _extract_tensor_output(_call_model(model, perturbed), torch)
                    z0 = encoder.encode_tokens(calibration_inputs)
                    z1 = encoder.encode_tokens(perturbed)
                    if y0.ndim >= 3 and y1.ndim >= 3 and z0.ndim >= 3 and z1.ndim >= 3:
                        y0_t0 = y0[:, 0, ...].detach().to(device="cpu", dtype=torch.float64).numpy()
                        y1_t0 = y1[:, 0, ...].detach().to(device="cpu", dtype=torch.float64).numpy()
                        z0_t0 = z0[:, 0, ...].detach().to(device="cpu", dtype=torch.float64).numpy()
                        z1_t0 = z1[:, 0, ...].detach().to(device="cpu", dtype=torch.float64).numpy()
                        sens_before = _normalized_l2_drift_f64(y0_t0, y1_t0)
                        sens_after = _normalized_l2_drift_f64(z0_t0, z1_t0)
    finally:
        model.train(was_orig_train)
        if encoder is not None:
            encoder.train(was_orig_train)
        else:
            backbone.train(was_bb_train)

    arch_spec = getattr(model, "spec", None)
    return BidirectionalMetamorphosisResult(
        encoder_module=encoder,
        arch_spec=arch_spec,
        pooling=pool_clean,
        unmasked_attention_layers=unmasked_layers,
        bidirectional_sensitivity_before=sens_before,
        bidirectional_sensitivity_after=sens_after,
        effective_rank_before=erank_before,
        effective_rank_after=erank_after,
        anisotropy_before=aniso_before,
        anisotropy_after=aniso_after,
        whitening_applied=whitening_applied,
        target_dim=target_dim if whitening_applied else None,
    )
