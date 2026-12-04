"""Exact dyadic compression error computation and half-step ceiling diagnostics.

:func:`exact_error` computes exact :class:`~arah._exact.ExactNorms` and a tight float64
``[lo, hi]`` enclosure on the relative Frobenius error ``||W_hat - W||_F / ||W||_F``
against the effective weight ``W_hat`` that runtime kernels multiply (Amendment A:
rounded via :func:`~arah.recipe._cast.cast_exact` into ``fmt.compute_dtype`` when set,
or the exact unrounded reconstruction when ``compute_dtype is None``).

For :class:`~arah.compress.formats.LowRank` with ``compute_dtype=None``, exact norms are
computed directly from the exact split product (``(hi, lo)`` from
:func:`~arah._exact.matmul_exact` for fp16 factors, or the exact float64 expansion for
bf16 factors) with zero intermediate float64 rounding.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from arah._canonical import canonical_digest
from arah._exact import (
    _PRODUCT_EXP,
    _PRODUCT_POSITIONS,
    _SINGLE_EXP,
    _SINGLE_POSITIONS,
    GROUP_LIMIT,
    Dyadic,
    ExactNorms,
    _Accumulator,
    _decode,
    _float_limbs,
    _matrix_shape,
    _place,
    _product_digits,
    _two_diff,
    exact_diff_norms,
    exact_max_abs,
    exact_max_abs_diff,
    exact_sum_sq,
    matmul_exact,
    sqrt_ratio,
)
from arah._fpenv import exact_fp
from arah.compress.formats import (
    _BF16_MATMUL_TILE,
    _COMPUTE_DTYPES,
    AliasOf,
    Cast,
    ComputeDtype,
    Drop,
    Int4Group,
    Int8Channel,
    Int8Group,
    Keep,
    LowRank,
    MethodClass,
    PackedTensors,
    QuantScheme,
    TensorFormat,
    _check_format,
    _check_keep_tensor,
    _check_real_float_tensor,
    _dequantize_split,
    _err,
    _matmul_exact_bf16_tile,
    _normalize_dtype_choice,
    _refuse_nonfinite_tensor,
    _sweep_expansion,
    unpack,
)
from arah.errors import CanonicalFormError, CompressionError
from arah.tensor_id import TensorSpec, dtype_from_name, dtype_name

__all__ = [
    "ArgmaxMarginReport",
    "DiagonalHessianQuantBound",
    "ExactError",
    "HalfStepViolation",
    "OutlierInflationResult",
    "codebook_pigeonhole_floor",
    "diagonal_hessian_quant_ceiling",
    "exact_error",
    "half_step_violations",
    "outlier_mse_inflation_wall",
    "quantization_argmax_margin_certificate",
]

_ZERO = Dyadic(0, 0)
_HALF = Dyadic(1, -1)
_METHOD_CLASSES: frozenset[str] = frozenset({"closed_form", "calibrated", "fitted"})
_EXACT_ERROR_KEYS: frozenset[str] = frozenset(
    {"norms", "rel_fro", "numel", "method_class", "compute_dtype"}
)
_SPLIT_ROW_TILE = 256


# --------------------------------------------------------------------------------------
# ExactError dataclass


def _check_rel_bound(v: object, what: str, *, strict_json: bool) -> float:
    if type(v) is not float or math.isnan(v) or v < 0.0:
        msg = f"{what} must be a non-negative non-NaN float, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.error")
        raise _err(msg, "compress.error")
    if v == 0.0 and math.copysign(1.0, v) < 0.0:
        msg = f"{what} cannot be negative zero (-0.0)"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.error")
        raise _err(msg, "compress.error")
    return v


@dataclass(frozen=True, slots=True)
class ExactError:
    """Exact compression error of a single tensor under a :data:`TensorFormat`.

    * ``norms``: exact dyadic norms (:class:`~arah._exact.ExactNorms`) of ``W_hat - W``,
      including ``spectral_upper = min(ceil_sqrt(l1 * linf), ceil_sqrt(fro_sq))``;
    * ``rel_fro``: tight float64 ``(lo, hi)`` enclosure on ``||W_hat - W||_F / ||W||_F``
      computed by single-rounded :func:`~arah._exact.sqrt_ratio` in ``"down"`` and ``"up"``
      modes (``(0.0, 0.0)`` when error is zero; ``(inf, inf)`` when error is nonzero on an
      all-zero donor tensor);
    * ``numel``: number of elements in the donor tensor;
    * ``method_class``: ``"closed_form"``, ``"calibrated"``, or ``"fitted"``;
    * ``compute_dtype``: canonical dtype string of the effective runtime weight, or ``None``
      when evaluated against exact float64 ``W_hat``.
    """

    norms: ExactNorms
    rel_fro: tuple[float, float]
    numel: int
    method_class: MethodClass
    compute_dtype: ComputeDtype | None

    def __post_init__(self) -> None:
        if not isinstance(self.norms, ExactNorms):
            raise _err(
                f"ExactError.norms must be an ExactNorms, got {type(self.norms).__name__}",
                "compress.error",
            )
        if not isinstance(self.rel_fro, tuple) or len(self.rel_fro) != 2:
            raise _err(
                f"ExactError.rel_fro must be a 2-tuple of floats, got {self.rel_fro!r}",
                "compress.error",
            )
        lo = _check_rel_bound(self.rel_fro[0], "ExactError.rel_fro[0]", strict_json=False)
        hi = _check_rel_bound(self.rel_fro[1], "ExactError.rel_fro[1]", strict_json=False)
        if lo > hi:
            raise _err(
                f"ExactError.rel_fro lower bound {lo!r} exceeds upper bound {hi!r}",
                "compress.error",
            )
        if self.norms.fro_sq.is_zero() and (lo != 0.0 or hi != 0.0):
            raise _err(
                f"ExactError has zero fro_sq but nonzero rel_fro {(lo, hi)!r}",
                "compress.error",
            )
        if type(self.numel) is not int or self.numel < 0:
            raise _err(
                f"ExactError.numel must be a non-negative int, got {self.numel!r}",
                "compress.error",
            )
        if type(self.method_class) is not str or self.method_class not in _METHOD_CLASSES:
            raise _err(
                f"ExactError.method_class must be one of {sorted(_METHOD_CLASSES)}, "
                f"got {self.method_class!r}",
                "compress.error",
            )
        cd = _normalize_dtype_choice(
            self.compute_dtype,
            _COMPUTE_DTYPES,
            "ExactError.compute_dtype",
            allow_none=True,
        )
        object.__setattr__(self, "rel_fro", (lo, hi))
        object.__setattr__(self, "compute_dtype", cd)

    def to_json(self) -> dict[str, Any]:
        return {
            "norms": self.norms.to_json(),
            "rel_fro": [self.rel_fro[0], self.rel_fro[1]],
            "numel": self.numel,
            "method_class": self.method_class,
            "compute_dtype": self.compute_dtype,
        }

    @classmethod
    def from_json(cls, d: object) -> ExactError:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.CanonicalFormError`."""
        if not isinstance(d, Mapping) or set(d) != _EXACT_ERROR_KEYS:
            raise CanonicalFormError(
                f"ExactError JSON requires exact keys {sorted(_EXACT_ERROR_KEYS)}, got {d!r:.200}",
                code="compress.error",
            )
        norms = ExactNorms.from_json(d["norms"])
        raw_rel = d["rel_fro"]
        if type(raw_rel) is not list or len(raw_rel) != 2:
            raise CanonicalFormError(
                f"ExactError.rel_fro must be a 2-element list of floats, got {raw_rel!r:.100}",
                code="compress.error",
            )
        lo = _check_rel_bound(raw_rel[0], "ExactError.rel_fro[0]", strict_json=True)
        hi = _check_rel_bound(raw_rel[1], "ExactError.rel_fro[1]", strict_json=True)
        numel = d["numel"]
        if type(numel) is not int or numel < 0:
            raise CanonicalFormError(
                f"ExactError.numel must be a non-negative int, got {numel!r:.100}",
                code="compress.error",
            )
        mc = d["method_class"]
        if type(mc) is not str or mc not in _METHOD_CLASSES:
            raise CanonicalFormError(
                f"ExactError.method_class must be one of {sorted(_METHOD_CLASSES)}, "
                f"got {mc!r:.100}",
                code="compress.error",
            )
        cd = _normalize_dtype_choice(
            d["compute_dtype"],
            _COMPUTE_DTYPES,
            "ExactError.compute_dtype",
            allow_none=True,
            strict_json=True,
        )
        try:
            return cls(
                norms=norms,
                rel_fro=(lo, hi),
                numel=numel,
                method_class=mc,  # type: ignore[arg-type]
                compute_dtype=cd,
            )
        except CompressionError as exc:
            raise CanonicalFormError(str(exc), code="compress.error") from None


# --------------------------------------------------------------------------------------
# Exact norms from unevaluated exact float64 expansions (no intermediate rounding)


def _accumulate_expansion_tile(
    exp: list[torch.Tensor],
    r0: int,
    c0: int,
    row_acc: _Accumulator | None,
    col_acc: _Accumulator | None,
    fro_acc: _Accumulator | None,
    row_extra: dict[int, Dyadic],
    col_extra: dict[int, Dyadic],
    fro_extra: list[Dyadic],
    max_abs_ref: list[Dyadic],
    *,
    track_fro_and_max: bool,
) -> None:
    """Accumulate exact norms of one 2-D tile whose exact entrywise value is ``sum(exp)``.

    Every layer in ``exp`` is a finite float64 tensor of shape ``(ti, tj)``. Runs a
    TwoSum sweep, isolates any cancelling elements into exact Python ``Dyadic`` sums, and
    feeds the provably sign-dominated elements into exact int64 digit accumulators.
    """
    exp = _sweep_expansion(exp)
    for layer in exp:
        if not bool(layer.isfinite().all()):
            raise _err(
                "exact_error: difference expansion overflows float64",
                "compress.overflow",
            )

    ti, tj = exp[-1].shape
    if ti == 0 or tj == 0:
        return

    top = exp[-1]
    rest = exp[:-1]
    if rest:
        rest_abs = torch.zeros_like(top)
        for layer in rest:
            rest_abs = rest_abs + layer.abs()
        safe = (top.abs() > 2.0 * rest_abs) | ((top == 0) & (rest_abs == 0))
    else:
        rest_abs = None
        safe = None

    if safe is not None and not bool(safe.all()):
        unsafe_coords = (~safe).nonzero().tolist()
        exp = [layer.clone() for layer in exp]
        top = exp[-1]
        rest = exp[:-1]
        for lr, lc in unsafe_coords:
            d = _ZERO
            for layer in exp:
                v = float(layer[lr, lc].item())
                if v != 0.0:
                    d = d + Dyadic.from_float(v)
                layer[lr, lc] = 0.0
            ad = abs(d)
            if not ad.is_zero():
                if row_acc is not None:
                    row_extra[r0 + lr] = row_extra.get(r0 + lr, _ZERO) + ad
                if col_acc is not None:
                    col_extra[c0 + lc] = col_extra.get(c0 + lc, _ZERO) + ad
                if track_fro_and_max:
                    fro_extra[0] = fro_extra[0] + d * d
                    if ad > max_abs_ref[0]:
                        max_abs_ref[0] = ad
        assert rest_abs is not None
        rest_abs = rest_abs.masked_fill(~safe, 0.0)

    # Every remaining entry is provably sign-dominated by top: sign(sum(exp)) == sign(top).
    flat_layers = [layer.reshape(-1) for layer in exp]
    top_flat = flat_layers[-1]
    sign_neg = top_flat < 0
    n = top_flat.numel()
    local = torch.arange(n, dtype=torch.int64)
    g_row = torch.div(local, tj, rounding_mode="floor") + r0
    g_col = (local % tj) + c0

    if row_acc is not None or col_acc is not None:
        for lf in flat_layers:
            nz = (lf != 0).nonzero().view(-1)
            if nz.numel() == 0:
                continue
            neg_l, m_l, f_l, _ = _decode(lf[nz], None, "exact_error")
            limbs = _float_limbs(m_l)
            place = _place(f_l, neg_l ^ sign_neg[nz])
            if row_acc is not None:
                row_acc.add(limbs, place, g_row[nz])
            if col_acc is not None:
                col_acc.add(limbs, place, g_col[nz])

    if not track_fro_and_max:
        return

    assert fro_acc is not None
    # Exact D**2 = sum_a L_a**2 + 2 * sum_{a < b} L_a * L_b
    p = len(flat_layers)
    for a in range(p):
        la = flat_layers[a]
        nz_a = (la != 0).nonzero().view(-1)
        if nz_a.numel() == 0:
            continue
        _, m_a, f_a, _ = _decode(la[nz_a], None, "exact_error")
        limbs_a = _float_limbs(m_a)
        fro_acc.add(_product_digits(limbs_a, None), _place(2 * f_a, None), None)
        for b in range(a + 1, p):
            lb = flat_layers[b]
            nz_ab = ((la != 0) & (lb != 0)).nonzero().view(-1)
            if nz_ab.numel() == 0:
                continue
            neg_a, ma, fa, _ = _decode(la[nz_ab], None, "exact_error")
            neg_b, mb, fb, _ = _decode(lb[nz_ab], None, "exact_error")
            fro_acc.add(
                _product_digits(_float_limbs(ma), _float_limbs(mb)),
                _place(fa + fb + 1, neg_a ^ neg_b),
                None,
            )

    # Exact max |D| over remaining safe entries.
    top_abs = top_flat.abs()
    if rest_abs is None:
        cand_max = float(top_abs.max().item())
        if cand_max > 0.0:
            d_cand = Dyadic.from_float(cand_max)
            if d_cand > max_abs_ref[0]:
                max_abs_ref[0] = d_cand
        return

    rest_flat = rest_abs.reshape(-1)
    lo_bound = (top_abs - 2.0 * rest_flat).clamp(min=0.0)
    hi_bound = top_abs + 2.0 * rest_flat
    best_lo = lo_bound.max()
    contenders = (hi_bound >= best_lo) & (hi_bound > 0.0)
    for pos in contenders.nonzero().view(-1).tolist():
        d = _ZERO
        for lf in flat_layers:
            v = float(lf[pos].item())
            if v != 0.0:
                d = d + Dyadic.from_float(v)
        ad = abs(d)
        if ad > max_abs_ref[0]:
            max_abs_ref[0] = ad


def _exact_diff_norms_split(ref: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor) -> ExactNorms:
    """Exact norms of ``D = (hi + lo) - ref`` with zero intermediate rounding."""
    rows, cols = _matrix_shape(tuple(ref.shape))
    if rows == 0 or cols == 0:
        return ExactNorms.from_norms(_ZERO, _ZERO, _ZERO, _ZERO)
    r64 = ref.to(torch.float64).reshape(rows, cols)
    h2 = hi.reshape(rows, cols)
    l2 = lo.reshape(rows, cols)
    device = torch.device("cpu")
    fro_acc = _Accumulator(1, _PRODUCT_POSITIONS, _PRODUCT_EXP, device)
    fro_extra = [_ZERO]
    max_abs_ref = [_ZERO]
    hold_cols = cols <= GROUP_LIMIT
    col_acc = _Accumulator(cols, _SINGLE_POSITIONS, _SINGLE_EXP, device) if hold_cols else None
    col_extra: dict[int, Dyadic] = {}
    max_row = _ZERO
    max_col = _ZERO

    with exact_fp(user_code=False):
        r_block = min(GROUP_LIMIT, rows)
        for rb0 in range(0, rows, r_block):
            rb1 = min(rows, rb0 + r_block)
            row_acc = _Accumulator(rb1 - rb0, _SINGLE_POSITIONS, _SINGLE_EXP, device)
            row_extra: dict[int, Dyadic] = {}
            for r0 in range(rb0, rb1, _SPLIT_ROW_TILE):
                r1 = min(rb1, r0 + _SPLIT_ROW_TILE)
                s, e = _two_diff(h2[r0:r1], r64[r0:r1])
                _accumulate_expansion_tile(
                    [l2[r0:r1], e, s],
                    r0 - rb0,
                    0,
                    row_acc,
                    col_acc,
                    fro_acc,
                    row_extra,
                    col_extra,
                    fro_extra,
                    max_abs_ref,
                    track_fro_and_max=True,
                )
            row_sums = row_acc.results()
            for idx, val in enumerate(row_sums):
                total = val + row_extra.get(idx, _ZERO)
                if total > max_row:
                    max_row = total

        if col_acc is not None:
            col_sums = col_acc.results()
            for idx, val in enumerate(col_sums):
                total = val + col_extra.get(idx, _ZERO)
                if total > max_col:
                    max_col = total
        else:
            for cb0 in range(0, cols, GROUP_LIMIT):
                cb1 = min(cols, cb0 + GROUP_LIMIT)
                c_acc = _Accumulator(cb1 - cb0, _SINGLE_POSITIONS, _SINGLE_EXP, device)
                c_extra: dict[int, Dyadic] = {}
                for r0 in range(0, rows, _SPLIT_ROW_TILE):
                    r1 = min(rows, r0 + _SPLIT_ROW_TILE)
                    s, e = _two_diff(h2[r0:r1, cb0:cb1], r64[r0:r1, cb0:cb1])
                    _accumulate_expansion_tile(
                        [l2[r0:r1, cb0:cb1], e, s],
                        0,
                        0,
                        None,
                        c_acc,
                        None,
                        {},
                        c_extra,
                        fro_extra,
                        max_abs_ref,
                        track_fro_and_max=False,
                    )
                for idx, val in enumerate(c_acc.results()):
                    total = val + c_extra.get(idx, _ZERO)
                    if total > max_col:
                        max_col = total

    fro_sq = fro_acc.results()[0] + fro_extra[0]
    return ExactNorms.from_norms(fro_sq, max_abs_ref[0], max_col, max_row)


def _exact_diff_norms_bf16_lowrank(
    ref: torch.Tensor, u_bf16: torch.Tensor, v_bf16: torch.Tensor
) -> ExactNorms:
    """Exact norms of ``D = (U @ V) - ref`` for bfloat16 factors, streamed in tiles."""
    m, n = ref.shape
    if m == 0 or n == 0:
        return ExactNorms.from_norms(_ZERO, _ZERO, _ZERO, _ZERO)
    _refuse_nonfinite_tensor(u_bf16, "exact_error (u)")
    _refuse_nonfinite_tensor(v_bf16, "exact_error (v)")
    r64 = ref.to(torch.float64)
    u64 = u_bf16.to(torch.float64)
    v64 = v_bf16.to(torch.float64)
    device = torch.device("cpu")
    fro_acc = _Accumulator(1, _PRODUCT_POSITIONS, _PRODUCT_EXP, device)
    fro_extra = [_ZERO]
    max_abs_ref = [_ZERO]
    hold_cols = n <= GROUP_LIMIT
    col_acc = _Accumulator(n, _SINGLE_POSITIONS, _SINGLE_EXP, device) if hold_cols else None
    col_extra: dict[int, Dyadic] = {}
    max_row = _ZERO
    max_col = _ZERO
    tile = _BF16_MATMUL_TILE

    with exact_fp(user_code=False):
        r_block = min(GROUP_LIMIT, m)
        for rb0 in range(0, m, r_block):
            rb1 = min(m, rb0 + r_block)
            row_acc = _Accumulator(rb1 - rb0, _SINGLE_POSITIONS, _SINGLE_EXP, device)
            row_extra: dict[int, Dyadic] = {}
            for i0 in range(rb0, rb1, tile):
                i1 = min(rb1, i0 + tile)
                for j0 in range(0, n, tile):
                    j1 = min(n, j0 + tile)
                    exp = _matmul_exact_bf16_tile(u64[i0:i1], v64[:, j0:j1])
                    exp.append(-r64[i0:i1, j0:j1])
                    _accumulate_expansion_tile(
                        exp,
                        i0 - rb0,
                        j0,
                        row_acc,
                        col_acc,
                        fro_acc,
                        row_extra,
                        col_extra,
                        fro_extra,
                        max_abs_ref,
                        track_fro_and_max=True,
                    )
            for idx, val in enumerate(row_acc.results()):
                total = val + row_extra.get(idx, _ZERO)
                if total > max_row:
                    max_row = total

        if col_acc is not None:
            for idx, val in enumerate(col_acc.results()):
                total = val + col_extra.get(idx, _ZERO)
                if total > max_col:
                    max_col = total
        else:
            for cb0 in range(0, n, GROUP_LIMIT):
                cb1 = min(n, cb0 + GROUP_LIMIT)
                c_acc = _Accumulator(cb1 - cb0, _SINGLE_POSITIONS, _SINGLE_EXP, device)
                c_extra: dict[int, Dyadic] = {}
                for i0 in range(0, m, tile):
                    i1 = min(m, i0 + tile)
                    for j0 in range(cb0, cb1, tile):
                        j1 = min(cb1, j0 + tile)
                        exp = _matmul_exact_bf16_tile(u64[i0:i1], v64[:, j0:j1])
                        exp.append(-r64[i0:i1, j0:j1])
                        _accumulate_expansion_tile(
                            exp,
                            0,
                            j0 - cb0,
                            None,
                            c_acc,
                            None,
                            {},
                            c_extra,
                            fro_extra,
                            max_abs_ref,
                            track_fro_and_max=False,
                        )
                for idx, val in enumerate(c_acc.results()):
                    total = val + c_extra.get(idx, _ZERO)
                    if total > max_col:
                        max_col = total

    fro_sq = fro_acc.results()[0] + fro_extra[0]
    return ExactNorms.from_norms(fro_sq, max_abs_ref[0], max_col, max_row)


# --------------------------------------------------------------------------------------
# Public exact_error


def _rel_fro_enclosure(err_fro_sq: Dyadic, ref_fro_sq: Dyadic) -> tuple[float, float]:
    if err_fro_sq.is_zero():
        return (0.0, 0.0)
    if ref_fro_sq.is_zero():
        return (math.inf, math.inf)
    return (
        sqrt_ratio(err_fro_sq, ref_fro_sq, "down"),
        sqrt_ratio(err_fro_sq, ref_fro_sq, "up"),
    )


def exact_error(donor_tensor: torch.Tensor, fmt: TensorFormat, packed: PackedTensors) -> ExactError:
    """Compute the exact compression error of ``packed`` against ``donor_tensor`` under ``fmt``.

    Follows Amendment A: when ``fmt.compute_dtype`` is set, the error is measured against
    the ``compute_dtype``-rounded runtime weight; when ``fmt.compute_dtype`` is ``None``,
    the error is measured against the exact unrounded reconstruction (using ``(hi, lo)``
    directly for :class:`LowRank` and asymmetric :class:`Int4Group`).
    """
    fmt = _check_format(fmt)
    if not isinstance(packed, PackedTensors):
        raise _err(
            f"exact_error needs a PackedTensors, got {type(packed).__name__}",
            "compress.input",
        )
    if isinstance(fmt, Keep):
        donor = _check_keep_tensor(
            donor_tensor, "exact_error (donor_tensor)", compute_dtype=fmt.compute_dtype
        )
        donor_cpu = donor.to("cpu")
        spec = TensorSpec(tuple(donor_cpu.shape), donor_cpu.dtype)
        if not donor_cpu.dtype.is_floating_point:
            if set(packed) != {"weight"}:
                raise _err(
                    f"Keep expects packed key 'weight', got {sorted(packed)}",
                    "compress.input",
                )
            w = packed._borrow("weight")
            if tuple(w.shape) != spec.shape or w.dtype != spec.dtype:
                raise _err(
                    f"Keep packed weight has {dtype_name(w.dtype)}{tuple(w.shape)}, "
                    f"expected {dtype_name(spec.dtype)}{spec.shape}",
                    "compress.input",
                )
            if not torch.equal(w, donor_cpu):
                raise _err(
                    f"exact_error(Keep): packed {dtype_name(w.dtype)} tensor does not match "
                    "donor tensor exactly",
                    "compress.packed",
                )
            return ExactError(
                norms=ExactNorms.from_norms(_ZERO, _ZERO, _ZERO, _ZERO),
                rel_fro=(0.0, 0.0),
                numel=donor_cpu.numel(),
                method_class=fmt.method_class,
                compute_dtype=None,
            )
    else:
        donor = _check_real_float_tensor(donor_tensor, "exact_error (donor_tensor)")
        donor_cpu = donor.to("cpu")
        _refuse_nonfinite_tensor(donor_cpu, "exact_error (donor_tensor)")
        spec = TensorSpec(tuple(donor_cpu.shape), donor_cpu.dtype)
    ref_fro_sq = exact_sum_sq(donor_cpu)

    if isinstance(fmt, AliasOf):
        if len(packed) != 0:
            raise _err(
                f"AliasOf expects empty PackedTensors, got keys {sorted(packed)}",
                "compress.input",
            )
        if fmt.compute_dtype is None:
            norms = ExactNorms.from_norms(_ZERO, _ZERO, _ZERO, _ZERO)
        else:
            approx = unpack(
                Keep(compute_dtype=fmt.compute_dtype), PackedTensors({"weight": donor_cpu}), spec
            )
            norms = exact_diff_norms(donor_cpu, approx)
    elif isinstance(fmt, Drop):
        if len(packed) != 0:
            raise _err(
                f"Drop expects empty PackedTensors, got keys {sorted(packed)}",
                "compress.input",
            )
        norms = exact_diff_norms(donor_cpu, torch.zeros_like(donor_cpu))
    elif isinstance(fmt, Keep):
        if fmt.compute_dtype is None:
            if set(packed) != {"weight"}:
                raise _err(
                    f"Keep expects packed key 'weight', got {sorted(packed)}",
                    "compress.input",
                )
            w = packed._borrow("weight")
            if tuple(w.shape) != spec.shape or w.dtype != spec.dtype:
                raise _err(
                    f"Keep packed weight has {dtype_name(w.dtype)}{tuple(w.shape)}, "
                    f"expected {dtype_name(spec.dtype)}{spec.shape}",
                    "compress.input",
                )
            _refuse_nonfinite_tensor(w, "exact_error (Keep)")
            if torch.equal(w, donor_cpu):
                norms = ExactNorms.from_norms(_ZERO, _ZERO, _ZERO, _ZERO)
            else:
                norms = exact_diff_norms(donor_cpu, w)
        else:
            approx = unpack(fmt, packed, spec)
            norms = exact_diff_norms(donor_cpu, approx)
    elif isinstance(fmt, Cast):
        approx = unpack(fmt, packed, spec)
        norms = exact_diff_norms(donor_cpu, approx)
    elif isinstance(fmt, (Int8Channel, Int8Group, Int4Group)):
        if fmt.compute_dtype is None and isinstance(fmt, Int4Group) and not fmt.sym:
            if set(packed) != {"q", "scale", "zero_point"}:
                raise _err(
                    f"Int4Group(sym=False) expects keys ['q', 'scale', 'zero_point'], "
                    f"got {sorted(packed)}",
                    "compress.input",
                )
            with exact_fp(user_code=False):
                hi, lo = _dequantize_split(
                    fmt,
                    packed._borrow("q"),
                    packed._borrow("scale"),
                    packed._borrow("zero_point"),
                    spec.shape,
                )
            if lo is None:
                norms = exact_diff_norms(donor_cpu, hi)
            else:
                norms = _exact_diff_norms_split(donor_cpu, hi, lo)
        else:
            approx = unpack(fmt, packed, spec)
            norms = exact_diff_norms(donor_cpu, approx)
    elif isinstance(fmt, LowRank):
        if set(packed) != {"u", "v"}:
            raise _err(
                f"LowRank expects packed keys ['u', 'v'], got {sorted(packed)}",
                "compress.input",
            )
        if len(spec.shape) != 2:
            raise _err(f"LowRank requires a 2-D tensor, got shape {spec.shape}", "compress.format")
        m, n = spec.shape
        if fmt.rank > min(m, n):
            raise _err(
                f"LowRank rank {fmt.rank} exceeds min(shape)={min(m, n)} for shape {spec.shape}",
                "compress.format",
            )
        ft = dtype_from_name(fmt.factor_dtype)
        u = packed._borrow("u")
        v = packed._borrow("v")
        if (
            u.dtype != ft
            or v.dtype != ft
            or tuple(u.shape) != (m, fmt.rank)
            or tuple(v.shape) != (fmt.rank, n)
        ):
            raise _err(
                f"LowRank(rank={fmt.rank}, factor_dtype={fmt.factor_dtype!r}) expects u "
                f"{fmt.factor_dtype}{(m, fmt.rank)} and v {fmt.factor_dtype}{(fmt.rank, n)}, "
                f"got {dtype_name(u.dtype)}{tuple(u.shape)} and "
                f"{dtype_name(v.dtype)}{tuple(v.shape)}",
                "compress.input",
            )
        if fmt.compute_dtype is None:
            if u.dtype == torch.float16:
                hi, lo = matmul_exact(u, v)
                norms = _exact_diff_norms_split(donor_cpu, hi, lo)
            else:
                norms = _exact_diff_norms_bf16_lowrank(donor_cpu, u, v)
        else:
            approx = unpack(fmt, packed, spec)
            norms = exact_diff_norms(donor_cpu, approx)
    else:
        raise AssertionError(f"unhandled TensorFormat {fmt!r}")  # pragma: no cover

    return ExactError(
        norms=norms,
        rel_fro=_rel_fro_enclosure(norms.fro_sq, ref_fro_sq),
        numel=donor_cpu.numel(),
        method_class=fmt.method_class,
        compute_dtype=fmt.compute_dtype,
    )


# --------------------------------------------------------------------------------------
# Amendment A half-step error-ceiling diagnostic


@dataclass(frozen=True, slots=True)
class HalfStepViolation:
    """One channel or group whose exact quantization error exceeds ``0.5 * scale`` or whose
    nonzero scale underflowed into subnormals / zero in ``scale_dtype``."""

    index: tuple[int, ...]
    max_err: Dyadic
    half_step: Dyadic
    scale: Dyadic
    amax: Dyadic
    subnormal_scale: bool


def half_step_violations(
    donor_tensor: torch.Tensor, fmt: QuantScheme, packed: PackedTensors
) -> tuple[HalfStepViolation, ...]:
    """Check the Amendment A half-step error ceiling ``max |W - W_hat| <= 0.5 * scale`` and
    subnormal/zero scale underflow per channel (``Int8Channel``) or per group (``Int8Group``,
    ``Int4Group``).

    Returns a tuple of :class:`HalfStepViolation` entries (empty when every channel/group
    keeps a normal or exact-zero scale and satisfies ``max |W - W_hat| <= 0.5 * scale``).
    """
    if not isinstance(fmt, (Int8Channel, Int8Group, Int4Group)):
        raise _err(
            f"half_step_violations applies to Int8Channel, Int8Group, or Int4Group, "
            f"got {type(fmt).__name__}",
            "compress.format",
        )
    if not isinstance(packed, PackedTensors):
        raise _err(
            f"half_step_violations needs a PackedTensors, got {type(packed).__name__}",
            "compress.input",
        )
    donor = _check_real_float_tensor(donor_tensor, "half_step_violations").to("cpu")
    _refuse_nonfinite_tensor(donor, "half_step_violations")
    spec = TensorSpec(tuple(donor.shape), donor.dtype)
    lo_split: torch.Tensor | None = None
    if isinstance(fmt, Int4Group) and not fmt.sym and fmt.compute_dtype is None:
        if set(packed) != {"q", "scale", "zero_point"}:
            raise _err(
                f"Int4Group(sym=False) expects keys ['q', 'scale', 'zero_point'], "
                f"got {sorted(packed)}",
                "compress.input",
            )
        with exact_fp(user_code=False):
            approx, lo_split = _dequantize_split(
                fmt,
                packed._borrow("q"),
                packed._borrow("scale"),
                packed._borrow("zero_point"),
                spec.shape,
            )
    else:
        approx = unpack(fmt, packed, spec).to(torch.float64)
    donor64 = donor.to(torch.float64)
    scale = packed._borrow("scale")
    smallest_normal = Dyadic.from_float(
        float(torch.finfo(dtype_from_name(fmt.scale_dtype)).smallest_normal)
    )
    violations: list[HalfStepViolation] = []

    if isinstance(fmt, Int8Channel):
        c_len = donor64.shape[fmt.axis]
        for idx in range(c_len):
            ref_sl = donor64.select(fmt.axis, idx)
            app_sl = approx.select(fmt.axis, idx)
            s_val = Dyadic.from_float(float(scale[idx].to(torch.float64).item()))
            amax_val = exact_max_abs(ref_sl)
            max_err = exact_max_abs_diff(ref_sl, app_sl)
            half_step = s_val * _HALF
            subnormal = (not amax_val.is_zero()) and (s_val < smallest_normal)
            if subnormal or max_err > half_step:
                violations.append(
                    HalfStepViolation(
                        index=(idx,),
                        max_err=max_err,
                        half_step=half_step,
                        scale=s_val,
                        amax=amax_val,
                        subnormal_scale=subnormal,
                    )
                )
        return tuple(violations)

    # Int8Group or Int4Group: iterate over leading indices and groups along dim=-1.
    leading = donor64.shape[:-1]
    d = donor64.shape[-1]
    g = fmt.group
    n_groups = (d + g - 1) // g
    n_lead = math.prod(leading)
    ref_2d = donor64.reshape(n_lead, d)
    app_2d = approx.reshape(n_lead, d)
    lo_2d = None if lo_split is None else lo_split.reshape(n_lead, d)
    s_2d = scale.reshape(n_lead, n_groups)

    for li in range(n_lead):
        lead_coord: tuple[int, ...] = ()
        if leading:
            rem = li
            coords: list[int] = []
            for dim_sz in reversed(leading):
                coords.append(rem % dim_sz)
                rem //= dim_sz
            lead_coord = tuple(reversed(coords))
        for gi in range(n_groups):
            lo_c = gi * g
            hi_c = min(d, lo_c + g)
            ref_sl = ref_2d[li, lo_c:hi_c]
            app_sl = app_2d[li, lo_c:hi_c]
            s_val = Dyadic.from_float(float(s_2d[li, gi].to(torch.float64).item()))
            amax_val = exact_max_abs(ref_sl)
            if lo_2d is not None:
                max_err = _exact_diff_norms_split(ref_sl, app_sl, lo_2d[li, lo_c:hi_c]).max_abs
            else:
                max_err = exact_max_abs_diff(ref_sl, app_sl)
            half_step = s_val * _HALF
            if isinstance(fmt, Int4Group) and not fmt.sym:
                span_val = Dyadic.from_float(float(ref_sl.max().item())) - Dyadic.from_float(
                    float(ref_sl.min().item())
                )
                subnormal = (not span_val.is_zero()) and (s_val < smallest_normal)
            else:
                subnormal = (not amax_val.is_zero()) and (s_val < smallest_normal)
            if subnormal or max_err > half_step:
                violations.append(
                    HalfStepViolation(
                        index=(*lead_coord, gi),
                        max_err=max_err,
                        half_step=half_step,
                        scale=s_val,
                        amax=amax_val,
                        subnormal_scale=subnormal,
                    )
                )
    return tuple(violations)


# --------------------------------------------------------------------------------------
# Exact closed-form Hessian, outlier MSE inflation, and codebook pigeonhole barriers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _as_nonneg_float_list(values: object, what: str) -> list[float]:
    if isinstance(values, torch.Tensor):
        if values.ndim != 1 or values.numel() == 0:
            raise _err(
                f"{what} tensor must be non-empty 1-D, got shape {tuple(values.shape)}",
                "compress.hessian",
            )
        if values.dtype == torch.bool or values.is_complex():
            raise _err(f"{what} must be real numeric, got {values.dtype}", "compress.hessian")
        raw_seq: Sequence[Any] = values.detach().to("cpu", dtype=torch.float64).tolist()
    elif isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise _err(
            f"{what} must be a non-empty 1-D sequence or tensor of finite non-negative numbers, "
            f"got {type(values).__name__}",
            "compress.hessian",
        )
    else:
        raw_seq = values
        if len(raw_seq) == 0:
            raise _err(f"{what} must be non-empty", "compress.hessian")
    out: list[float] = []
    for i, item in enumerate(raw_seq):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise _err(
                f"{what}[{i}] must be a real number (not bool), got {type(item).__name__}",
                "compress.hessian",
            )
        try:
            v = float(item)
        except OverflowError as exc:
            raise _err(f"{what}[{i}] overflows float64", "compress.hessian") from exc
        if not math.isfinite(v) or v < 0.0:
            raise _err(
                f"{what}[{i}] must be finite and >= 0, got {item!r}",
                "compress.hessian",
            )
        out.append(_canon_zero(v))
    return out


@dataclass(frozen=True, slots=True)
class DiagonalHessianQuantBound:
    """Exact diagonal-Hessian second-order quantization ceiling ``(1/8) * sum(h_i * s_i^2)``.

    Under round-to-nearest quantization ``|delta_i| <= s_i / 2``, the second-order loss
    perturbation satisfies ``(1/2) * sum(h_i * delta_i^2) <= (1/8) * sum(h_i * s_i^2)``.
    Each additional bit halves every step size ``s_i``, reducing the ceiling by an exact
    factor of ``1/4 = 0.25``.
    """

    worst_case_loss_ceiling: float
    uniform_expected_loss: float
    per_bit_scaling_factor: float
    per_coordinate_ceilings: tuple[float, ...]
    n_coords: int
    max_coordinate_ceiling: float

    def ceiling_at_delta_bits(self, delta_bits: float) -> float:
        """Exact scaled worst-case ceiling after changing bitwidth by ``delta_bits``."""
        if isinstance(delta_bits, bool) or not isinstance(delta_bits, (int, float)):
            raise _err(
                f"delta_bits must be a finite real number, got {type(delta_bits).__name__}",
                "compress.hessian",
            )
        try:
            db = float(delta_bits)
        except OverflowError as exc:
            raise _err("delta_bits overflowed float64", "compress.overflow") from exc
        if not math.isfinite(db):
            raise _err(f"delta_bits must be finite, got {delta_bits!r}", "compress.hessian")
        try:
            scale = 0.25**db
        except OverflowError as exc:
            raise _err("ceiling_at_delta_bits overflowed float64", "compress.overflow") from exc
        val = self.worst_case_loss_ceiling * scale
        if not math.isfinite(scale) or not math.isfinite(val):
            raise _err("ceiling_at_delta_bits overflowed float64", "compress.overflow")
        return _canon_zero(val)

    def to_json(self) -> dict[str, Any]:
        return {
            "max_coordinate_ceiling": self.max_coordinate_ceiling,
            "n_coords": self.n_coords,
            "per_bit_scaling_factor": self.per_bit_scaling_factor,
            "per_coordinate_ceilings": list(self.per_coordinate_ceilings),
            "uniform_expected_loss": self.uniform_expected_loss,
            "worst_case_loss_ceiling": self.worst_case_loss_ceiling,
        }


def diagonal_hessian_quant_ceiling(
    hessian_diag: Sequence[float] | torch.Tensor,
    step_sizes: Sequence[float] | torch.Tensor,
) -> DiagonalHessianQuantBound:
    """Compute exact diagonal-Hessian quantization ceiling ``(1/8) * sum(h_i * s_i^2)``."""
    hs = _as_nonneg_float_list(hessian_diag, "hessian_diag")
    ss = _as_nonneg_float_list(step_sizes, "step_sizes")
    if len(hs) != len(ss):
        raise _err(
            f"hessian_diag length ({len(hs)}) must equal step_sizes length ({len(ss)})",
            "compress.hessian",
        )
    terms: list[float] = []
    for i, (h, s) in enumerate(zip(hs, ss, strict=True)):
        t = 0.125 * h * s * s
        if not math.isfinite(t):
            raise _err(f"coordinate {i} ceiling overflowed float64", "compress.overflow")
        terms.append(_canon_zero(t))
    try:
        worst = math.fsum(terms)
    except OverflowError as exc:
        raise _err("diagonal Hessian ceiling overflowed float64", "compress.overflow") from exc
    if not math.isfinite(worst):
        raise _err("diagonal Hessian ceiling overflowed float64", "compress.overflow")
    worst = _canon_zero(worst)
    expected = _canon_zero(worst / 3.0)
    return DiagonalHessianQuantBound(
        worst_case_loss_ceiling=worst,
        uniform_expected_loss=expected,
        per_bit_scaling_factor=0.25,
        per_coordinate_ceilings=tuple(terms),
        n_coords=len(terms),
        max_coordinate_ceiling=_canon_zero(max(terms)),
    )


@dataclass(frozen=True, slots=True)
class OutlierInflationResult:
    """Exact bulk MSE inflation wall ``(M / sigma)^2`` caused by an unmitigated outlier."""

    outlier_max: float
    bulk_std: float
    amplitude_ratio: float
    mse_inflation_factor: float
    wasted_bits: float

    def to_json(self) -> dict[str, Any]:
        return {
            "amplitude_ratio": self.amplitude_ratio,
            "bulk_std": self.bulk_std,
            "mse_inflation_factor": self.mse_inflation_factor,
            "outlier_max": self.outlier_max,
            "wasted_bits": self.wasted_bits,
        }


def outlier_mse_inflation_wall(
    outlier_max: float,
    bulk_std: float,
) -> OutlierInflationResult:
    """Compute exact squared bulk MSE inflation wall ``(outlier_max / bulk_std)^2``."""
    if isinstance(outlier_max, bool) or not isinstance(outlier_max, (int, float)):
        raise _err(
            f"outlier_max must be a finite real number >= 0, got {type(outlier_max).__name__}",
            "compress.hessian",
        )
    if isinstance(bulk_std, bool) or not isinstance(bulk_std, (int, float)):
        raise _err(
            f"bulk_std must be a finite real number > 0, got {type(bulk_std).__name__}",
            "compress.hessian",
        )
    try:
        m_val = float(outlier_max)
        s_val = float(bulk_std)
    except OverflowError as exc:
        raise _err(
            "outlier_mse_inflation_wall input overflowed float64", "compress.overflow"
        ) from exc
    if not math.isfinite(m_val) or m_val < 0.0:
        raise _err(f"outlier_max must be finite and >= 0, got {outlier_max!r}", "compress.hessian")
    if not math.isfinite(s_val) or s_val <= 0.0:
        raise _err(f"bulk_std must be finite and > 0, got {bulk_std!r}", "compress.hessian")
    ratio = m_val / s_val
    infl = ratio * ratio
    if not math.isfinite(ratio) or not math.isfinite(infl):
        raise _err("outlier MSE inflation overflowed float64", "compress.overflow")
    wasted = max(0.0, math.log2(ratio)) if ratio > 1.0 else 0.0
    return OutlierInflationResult(
        outlier_max=_canon_zero(m_val),
        bulk_std=_canon_zero(s_val),
        amplitude_ratio=_canon_zero(ratio),
        mse_inflation_factor=_canon_zero(infl),
        wasted_bits=_canon_zero(wasted),
    )


def codebook_pigeonhole_floor(
    min_pairwise_sep: float,
    n_points: int,
    n_codewords: int,
) -> float:
    """Exact pigeonhole worst-case reconstruction floor ``min_pairwise_sep / 2`` when
    ``n_codewords < n_points``, else ``0.0``."""
    if isinstance(min_pairwise_sep, bool) or not isinstance(min_pairwise_sep, (int, float)):
        raise _err(
            f"min_pairwise_sep must be a finite real number >= 0, "
            f"got {type(min_pairwise_sep).__name__}",
            "compress.hessian",
        )
    try:
        sep = float(min_pairwise_sep)
    except OverflowError as exc:
        raise _err("min_pairwise_sep overflowed float64", "compress.overflow") from exc
    if not math.isfinite(sep) or sep < 0.0:
        raise _err(
            f"min_pairwise_sep must be finite and >= 0, got {min_pairwise_sep!r}",
            "compress.hessian",
        )
    if type(n_points) is not int or n_points < 1:
        raise _err(f"n_points must be an int >= 1, got {n_points!r}", "compress.hessian")
    if type(n_codewords) is not int or n_codewords < 1:
        raise _err(f"n_codewords must be an int >= 1, got {n_codewords!r}", "compress.hessian")
    if n_codewords >= n_points:
        return 0.0
    return _canon_zero(sep / 2.0)


# --------------------------------------------------------------------------------------
# Exact 2*delta top-1 argmax preservation, Sterbenz exactness, and cancellation audit

_F64_EPS = 2.220446049250313e-16
_HALF_MAX_F64 = 0.5 * sys.float_info.max
_LOG_MAX_F64 = math.log(sys.float_info.max)
_MAX_AT_RISK_INDICES = 256
_CANCELLATION_RISK_THRESHOLD = 1e6


def _pow2_scale_f64(max_abs: float) -> float:
    _, exp = math.frexp(max_abs)
    clamped = max(-1022, min(1023, exp - 1))
    return math.ldexp(1.0, clamped)


def _contains_bool_compress(obj: object) -> bool:
    if isinstance(obj, bool | np.bool_):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_contains_bool_compress(x) for x in obj.ravel().tolist())
        )
    if isinstance(obj, torch.Tensor):
        return bool(obj.dtype == torch.bool)
    if isinstance(obj, str | bytes | bytearray):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool_compress(x) for x in obj)
    return False


def _to_f64_numpy_array(values: object, what: str) -> NDArray[np.float64]:
    if isinstance(values, str | bytes | bytearray):
        raise _err(
            f"{what} must be a numeric array, sequence, or tensor, got {type(values).__name__}",
            "compress.invalid",
        )
    if _contains_bool_compress(values):
        raise _err(f"{what} must not contain bool values", "compress.invalid")
    if isinstance(values, torch.Tensor):
        t = values.detach().cpu()
        if t.dtype == torch.bool or t.is_complex():
            raise _err(
                f"{what} must be real numeric (not bool/complex), got {t.dtype}",
                "compress.invalid",
            )
        if t.ndim == 0:
            raise _err(f"{what} must not be a 0-D scalar tensor", "compress.invalid")
        arr = t.to(torch.float64).numpy().copy()
    else:
        try:
            raw = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise _err(
                f"{what} could not be converted to a numeric array: {exc}",
                "compress.invalid",
            ) from exc
        if raw.ndim == 0:
            raise _err(f"{what} must not be a 0-D scalar", "compress.invalid")
        if raw.dtype.kind not in {"i", "u", "f"}:
            raise _err(
                f"{what} must contain finite real numeric values, got dtype {raw.dtype}",
                "compress.invalid",
            )
        try:
            arr = raw.astype(np.float64, copy=True)
        except (TypeError, ValueError, OverflowError) as exc:
            raise _err(
                f"{what} overflows or cannot convert to float64: {exc}",
                "compress.overflow",
            ) from exc
    if arr.size == 0:
        raise _err(f"{what} must be non-empty", "compress.invalid")
    if not bool(np.all(np.isfinite(arr))):
        raise _err(f"{what} contains non-finite values (NaN or Inf)", "compress.invalid")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _req_nonneg_scalar_compress(value: object, what: str, *, strict_pos: bool = False) -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise _err(
            f"{what} must be a finite real number (not bool), got {type(value).__name__}",
            "compress.invalid",
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise _err(f"{what} overflowed float64", "compress.overflow") from exc
    if not math.isfinite(out):
        raise _err(f"{what} must be finite, got {value!r}", "compress.invalid")
    if strict_pos and out <= 0.0:
        raise _err(f"{what} must be strictly > 0, got {out!r}", "compress.invalid")
    if not strict_pos and out < 0.0:
        raise _err(f"{what} must be >= 0, got {out!r}", "compress.invalid")
    return _canon_zero(out)


def _is_sterbenz_exact(z1: float, z2: float) -> bool:
    """Bit-exact scale-invariant Sterbenz Lemma check: same sign and ``0.5 <= |z2|/|z1| <= 2``."""
    if not ((z1 > 0.0 and z2 > 0.0) or (z1 < 0.0 and z2 < 0.0)):
        return False
    a = abs(z1)
    b = abs(z2)
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    if abs(ea - eb) > 2:
        return False
    e_min = ea if ea < eb else eb
    a_s = math.ldexp(ma, ea - e_min)
    b_s = math.ldexp(mb, eb - e_min)
    return (a_s <= 2.0 * b_s) and (b_s <= 2.0 * a_s)


@dataclass(frozen=True, slots=True)
class ArgmaxMarginReport:
    """Exact ``2*delta`` top-1 argmax preservation, Sterbenz exactness, and cancellation report."""

    n_samples: int
    n_classes: int
    max_logit_error_inf: float
    min_margin: float
    median_margin: float
    certified_fraction: float
    all_certified: bool
    min_safety_ratio: float | None
    critical_flip_budget: float
    n_certified: int
    n_at_risk: int
    at_risk_indices: tuple[int, ...]
    at_risk_indices_truncated: bool
    sterbenz_exact_fraction: float
    fp_half_ulp_ceiling: float
    quant_step: float | None
    quant_half_step_ceiling: float | None
    half_ulp_rounding_ceiling: float
    max_cancellation_cond: float | None
    cancellation_risk_fraction: float
    empirical_flip_count: int | None
    empirical_flip_rate: float | None
    empirical_max_error_inf: float | None
    bound_respected: bool | None
    digest: str = ""

    def __post_init__(self) -> None:
        if not self.digest:
            object.__setattr__(self, "digest", canonical_digest(self._digest_payload()))

    def _digest_payload(self) -> dict[str, Any]:
        return {
            "all_certified": self.all_certified,
            "at_risk_indices": list(self.at_risk_indices),
            "at_risk_indices_truncated": self.at_risk_indices_truncated,
            "bound_respected": self.bound_respected,
            "cancellation_risk_fraction": _canon_zero(self.cancellation_risk_fraction),
            "certified_fraction": _canon_zero(self.certified_fraction),
            "critical_flip_budget": _canon_zero(self.critical_flip_budget),
            "empirical_flip_count": self.empirical_flip_count,
            "empirical_flip_rate": (
                None if self.empirical_flip_rate is None else _canon_zero(self.empirical_flip_rate)
            ),
            "empirical_max_error_inf": (
                None
                if self.empirical_max_error_inf is None
                else _canon_zero(self.empirical_max_error_inf)
            ),
            "fp_half_ulp_ceiling": _canon_zero(self.fp_half_ulp_ceiling),
            "half_ulp_rounding_ceiling": _canon_zero(self.half_ulp_rounding_ceiling),
            "max_cancellation_cond": (
                None
                if self.max_cancellation_cond is None
                else _canon_zero(self.max_cancellation_cond)
            ),
            "max_logit_error_inf": _canon_zero(self.max_logit_error_inf),
            "median_margin": _canon_zero(self.median_margin),
            "min_margin": _canon_zero(self.min_margin),
            "min_safety_ratio": (
                None if self.min_safety_ratio is None else _canon_zero(self.min_safety_ratio)
            ),
            "n_at_risk": self.n_at_risk,
            "n_certified": self.n_certified,
            "n_classes": self.n_classes,
            "n_samples": self.n_samples,
            "quant_half_step_ceiling": (
                None
                if self.quant_half_step_ceiling is None
                else _canon_zero(self.quant_half_step_ceiling)
            ),
            "quant_step": None if self.quant_step is None else _canon_zero(self.quant_step),
            "sterbenz_exact_fraction": _canon_zero(self.sterbenz_exact_fraction),
        }

    def to_json(self) -> dict[str, Any]:
        out = self._digest_payload()
        out["digest"] = self.digest
        return out

    def canonical_digest(self) -> str:
        return self.digest


def quantization_argmax_margin_certificate(
    logits: Any,
    max_logit_error_inf: Any = None,
    *,
    quant_step: float | None = None,
    reference_logits: Any | None = None,
) -> ArgmaxMarginReport:
    """Certify exact top-1 argmax preservation under bounded ``l_inf`` logit quantization error.

    Pure-NumPy + stdlib certificate verifying:
    1. **Exact ``2*delta`` top-1 argmax preservation:**
       sample ``i`` preserves ``argmax`` for every perturbation ``||z_hat_i - z_i||_inf <= delta_i``
       whenever top-2 margin ``m_i = z_{i,(1)} - z_{i,(2)} > 2 * delta_i``.
    2. **Sterbenz Lemma exact-difference check:**
       fraction of samples whose top-2 logits share the same sign and satisfy
       ``0.5 <= |z_{i,(2)}| / |z_{i,(1)}| <= 2``, guaranteeing zero rounding error in
       ``fl(z_{i,(1)} - z_{i,(2)})``.
    3. **Half-ULP rounding ceiling & catastrophic cancellation condition floor:**
       exact ``0.5 * max_i ulp(|z_{i,(1)}|)`` (plus ``quant_step / 2`` if given) and
       scale-invariant subtraction condition ``kappa_sub = (|z_(1)| + |z_(2)|) / |z_(1) - z_(2)|``.
    4. **Empirical verification** (when ``reference_logits`` is supplied):
       exact flip count, flip rate, empirical ``l_inf`` error, and bound adherence.
    """
    z_raw = _to_f64_numpy_array(logits, "logits")
    if z_raw.ndim == 1:
        z_2d = z_raw.reshape(1, -1)
    elif z_raw.ndim == 2:
        z_2d = z_raw
    else:
        raise _err(
            f"logits must be 1-D (C,) or 2-D (N, C), got shape {z_raw.shape}",
            "compress.invalid",
        )
    n_samples, n_classes = int(z_2d.shape[0]), int(z_2d.shape[1])
    if n_classes < 2:
        raise _err(
            f"logits must have at least 2 classes (C >= 2), got C={n_classes}",
            "compress.invalid",
        )

    q_step_val: float | None = None
    q_half_step: float | None = None
    if quant_step is not None:
        q_step_val = _req_nonneg_scalar_compress(quant_step, "quant_step", strict_pos=True)
        q_half_step = _canon_zero(0.5 * q_step_val)

    if max_logit_error_inf is None:
        if q_half_step is None:
            raise _err(
                "must provide max_logit_error_inf or quant_step",
                "compress.invalid",
            )
        delta_vec = np.full(n_samples, q_half_step, dtype=np.float64)
    elif isinstance(
        max_logit_error_inf,
        int | float | np.integer | np.floating | bool | np.bool_ | complex | np.complexfloating,
    ):
        d_scalar = _req_nonneg_scalar_compress(max_logit_error_inf, "max_logit_error_inf")
        delta_vec = np.full(n_samples, d_scalar, dtype=np.float64)
    else:
        d_arr = _to_f64_numpy_array(max_logit_error_inf, "max_logit_error_inf")
        if d_arr.ndim != 1 or int(d_arr.shape[0]) != n_samples:
            raise _err(
                f"max_logit_error_inf vector must have shape ({n_samples},), got {d_arr.shape}",
                "compress.invalid",
            )
        if bool(np.any(d_arr < 0.0)):
            raise _err("max_logit_error_inf entries must be >= 0", "compress.invalid")
        delta_vec = np.where(d_arr == 0.0, 0.0, d_arr)

    # Extract top-2 logits per sample in O(N * C)
    if n_classes == 2:
        z1_arr = np.maximum(z_2d[:, 0], z_2d[:, 1])
        z2_arr = np.minimum(z_2d[:, 0], z_2d[:, 1])
    else:
        top2 = np.partition(z_2d, -2, axis=1)[:, -2:]
        z1_arr = np.maximum(top2[:, 0], top2[:, 1])
        z2_arr = np.minimum(top2[:, 0], top2[:, 1])

    margins = np.empty(n_samples, dtype=np.float64)
    certified_count = 0
    at_risk_list: list[int] = []
    sterbenz_count = 0
    fp_half_ulp_max = 0.0
    min_safety: float | None = None
    any_zero_margin_cancel = False
    max_cancel_cond: float | None = 0.0
    cancel_risk_count = 0

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        for i in range(n_samples):
            z1 = float(z1_arr[i])
            z2 = float(z2_arr[i])
            delta_i = float(delta_vec[i])

            # Exact power-of-2 scaled margin to avoid spurious overflow/warnings
            s_max = max(abs(z1), abs(z2))
            if s_max == 0.0:
                margin_i = 0.0
                z1_u = 0.0
                z2_u = 0.0
                diff_u = 0.0
            else:
                sc = _pow2_scale_f64(s_max)
                z1_u = z1 / sc
                z2_u = z2 / sc
                diff_u = z1_u - z2_u
                if diff_u < 0.0:
                    diff_u = 0.0
                if diff_u == 0.0:
                    margin_i = 0.0
                else:
                    log_m = math.log(diff_u) + math.log(sc)
                    if log_m > _LOG_MAX_F64:
                        raise _err(
                            f"top-2 logit margin at sample {i} overflowed float64",
                            "compress.overflow",
                        )
                    margin_i = diff_u * sc
                    if not math.isfinite(margin_i):
                        raise _err(
                            f"top-2 logit margin at sample {i} overflowed float64",
                            "compress.overflow",
                        )
            margin_i = _canon_zero(margin_i)
            margins[i] = margin_i

            # Exact 2*delta check without overflow on 2 * delta_i
            if delta_i == 0.0:
                is_cert = margin_i > 0.0
            elif delta_i <= _HALF_MAX_F64:
                is_cert = margin_i > 2.0 * delta_i
            else:
                is_cert = False

            if is_cert:
                certified_count += 1
            else:
                if len(at_risk_list) < _MAX_AT_RISK_INDICES:
                    at_risk_list.append(i)

            # Scale-safe safety ratio m_i / (2 * delta_i) when delta_i > 0
            if delta_i > 0.0:
                if margin_i == 0.0:
                    ratio_i: float | None = 0.0
                else:
                    mm, em = math.frexp(margin_i)
                    md, ed = math.frexp(delta_i)
                    try:
                        raw_ratio = math.ldexp(mm / md, em - ed - 1)
                    except OverflowError:
                        ratio_i = None
                    else:
                        ratio_i = _canon_zero(raw_ratio) if math.isfinite(raw_ratio) else None
                if ratio_i is not None and (min_safety is None or ratio_i < min_safety):
                    min_safety = ratio_i

            # Bit-exact Sterbenz Lemma check
            if _is_sterbenz_exact(z1, z2):
                sterbenz_count += 1

            # Exact floating-point half-ULP at top logit
            half_ulp_i = 0.5 * math.ulp(abs(z1))
            if half_ulp_i > fp_half_ulp_max:
                fp_half_ulp_max = half_ulp_i

            # Scale-invariant subtraction condition number kappa_sub = (|z1| + |z2|) / |z1 - z2|
            if diff_u == 0.0:
                any_zero_margin_cancel = True
                if s_max > 0.0:
                    cancel_risk_count += 1
            else:
                kappa_i = (abs(z1_u) + abs(z2_u)) / diff_u
                if not math.isfinite(kappa_i):
                    any_zero_margin_cancel = True
                    cancel_risk_count += 1
                else:
                    if kappa_i > _CANCELLATION_RISK_THRESHOLD:
                        cancel_risk_count += 1
                    if max_cancel_cond is not None and kappa_i > max_cancel_cond:
                        max_cancel_cond = kappa_i

    sorted_margins = np.sort(margins)
    min_margin = _canon_zero(float(sorted_margins[0]))
    mid = n_samples // 2
    if n_samples % 2 == 1:
        median_margin = _canon_zero(float(sorted_margins[mid]))
    else:
        median_margin = _canon_zero(
            0.5 * float(sorted_margins[mid - 1]) + 0.5 * float(sorted_margins[mid])
        )

    n_at_risk = n_samples - certified_count
    cert_frac = _canon_zero(float(certified_count) / float(n_samples))
    all_cert = certified_count == n_samples
    crit_budget = _canon_zero(0.5 * min_margin)
    sterbenz_frac = _canon_zero(float(sterbenz_count) / float(n_samples))
    fp_half_ulp = _canon_zero(fp_half_ulp_max)

    if q_half_step is None:
        half_ulp_total = fp_half_ulp
    else:
        half_ulp_total = fp_half_ulp + q_half_step
        if not math.isfinite(half_ulp_total):
            raise _err("half_ulp_rounding_ceiling overflowed float64", "compress.overflow")
        half_ulp_total = _canon_zero(half_ulp_total)

    final_max_cancel: float | None = (
        None if any_zero_margin_cancel else _canon_zero(float(max_cancel_cond or 0.0))
    )
    cancel_risk_frac = _canon_zero(float(cancel_risk_count) / float(n_samples))

    # Optional empirical check against reference quantized logits
    emp_flip_count: int | None = None
    emp_flip_rate: float | None = None
    emp_max_err: float | None = None
    bound_ok: bool | None = None
    if reference_logits is not None:
        ref_raw = _to_f64_numpy_array(reference_logits, "reference_logits")
        if ref_raw.shape != z_raw.shape:
            raise _err(
                f"reference_logits shape {ref_raw.shape} must match logits shape {z_raw.shape}",
                "compress.invalid",
            )
        ref_2d = ref_raw.reshape(n_samples, n_classes)
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            diff = np.abs(ref_2d - z_2d)
        if not bool(np.all(np.isfinite(diff))):
            raise _err(
                "empirical difference |reference_logits - logits| overflowed float64",
                "compress.overflow",
            )
        emp_per_sample = np.max(diff, axis=1)
        emp_max_err = _canon_zero(float(np.max(emp_per_sample)))
        orig_pred = np.argmax(z_2d, axis=1)
        ref_pred = np.argmax(ref_2d, axis=1)
        emp_flip_count = int(np.sum(orig_pred != ref_pred))
        emp_flip_rate = _canon_zero(float(emp_flip_count) / float(n_samples))

        if bool(np.any(emp_per_sample > delta_vec)):
            bound_ok = False
        else:
            bound_ok = True
            zero_delta = delta_vec == 0.0
            if bool(np.any(zero_delta)) and not bool(
                np.all(ref_2d[zero_delta] == z_2d[zero_delta])
            ):
                bound_ok = False
            if bound_ok:
                pos_mask = ~zero_delta
                if bool(np.any(pos_mask)):
                    with np.errstate(over="ignore", under="ignore"):
                        thresh = delta_vec[:, None] * (1.0 - 4.0 * _F64_EPS)
                    near_i, near_j = np.nonzero(pos_mask[:, None] & (diff >= thresh))
                    last_i = -1
                    delta_frac = Fraction(0)
                    for idx_k in range(int(near_i.size)):
                        ii = int(near_i[idx_k])
                        jj = int(near_j[idx_k])
                        if ii != last_i:
                            delta_frac = Fraction(float(delta_vec[ii]))
                            last_i = ii
                        if (
                            abs(Fraction(float(ref_2d[ii, jj])) - Fraction(float(z_2d[ii, jj])))
                            > delta_frac
                        ):
                            bound_ok = False
                            break

    return ArgmaxMarginReport(
        n_samples=n_samples,
        n_classes=n_classes,
        max_logit_error_inf=_canon_zero(float(np.max(delta_vec))),
        min_margin=min_margin,
        median_margin=median_margin,
        certified_fraction=cert_frac,
        all_certified=all_cert,
        min_safety_ratio=min_safety,
        critical_flip_budget=crit_budget,
        n_certified=certified_count,
        n_at_risk=n_at_risk,
        at_risk_indices=tuple(at_risk_list),
        at_risk_indices_truncated=n_at_risk > _MAX_AT_RISK_INDICES,
        sterbenz_exact_fraction=sterbenz_frac,
        fp_half_ulp_ceiling=fp_half_ulp,
        quant_step=q_step_val,
        quant_half_step_ceiling=q_half_step,
        half_ulp_rounding_ceiling=half_ulp_total,
        max_cancellation_cond=final_max_cancel,
        cancellation_risk_fraction=cancel_risk_frac,
        empirical_flip_count=emp_flip_count,
        empirical_flip_rate=emp_flip_rate,
        empirical_max_error_inf=emp_max_err,
        bound_respected=bound_ok,
    )
