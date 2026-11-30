"""Comprehensive tests for arah.compress.formats and arah.compress.error (INH 7a Task 8)."""

from __future__ import annotations

import math
import subprocess
import sys
from fractions import Fraction
from typing import Any

import pytest
import torch

from arah._canonical import canonical_dumps, canonical_loads
from arah._exact import Dyadic, ExactNorms, matmul_exact
from arah.compress import (
    AliasOf,
    Cast,
    Dequant,
    Drop,
    ExactError,
    Int4Group,
    Int8Channel,
    Int8Group,
    Keep,
    LowRank,
    LowRankConstruction,
    PackedTensors,
    QuantRTN,
    bytes_of,
    exact_error,
    format_from_json,
    half_step_violations,
    pack,
    unpack,
)
from arah.errors import BudgetError, CanonicalFormError, CompressionError, RecipeError
from arah.recipe import EvalBudget, Recipe, from_json, imported, registered_kinds, to_json
from arah.recipe._cast import cast_exact
from arah.tensor_id import TensorSpec, dtype_from_name

# --------------------------------------------------------------------------------------
# Exact Fraction test oracle


def _fraction_matrix(t: torch.Tensor) -> list[list[Fraction]]:
    t64 = t.detach().to("cpu", dtype=torch.float64)
    if t64.ndim == 0:
        return [[Fraction(float(t64.item()))]]
    if t64.ndim == 1:
        return [[Fraction(float(x))] for x in t64.tolist()]
    rows = t64.shape[0]
    cols = math.prod(t64.shape[1:])
    mat = t64.reshape(rows, cols).tolist()
    return [[Fraction(float(v)) for v in row] for row in mat]


def _fraction_norms(diff: list[list[Fraction]]) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    rows = len(diff)
    cols = len(diff[0]) if rows else 0
    fro_sq = Fraction(0)
    max_abs = Fraction(0)
    row_sums = [Fraction(0)] * rows
    col_sums = [Fraction(0)] * cols
    for i, row in enumerate(diff):
        for j, d in enumerate(row):
            ad = abs(d)
            fro_sq += d * d
            if ad > max_abs:
                max_abs = ad
            row_sums[i] += ad
            col_sums[j] += ad
    l1 = max(col_sums, default=Fraction(0))
    linf = max(row_sums, default=Fraction(0))
    return fro_sq, max_abs, l1, linf


def _assert_norms_match_fraction(
    err: ExactError, ref: torch.Tensor, approx_frac: list[list[Fraction]]
) -> None:
    ref_frac = _fraction_matrix(ref)
    assert len(ref_frac) == len(approx_frac)
    diff = [
        [a - r for a, r in zip(arow, rrow, strict=True)]
        for arow, rrow in zip(approx_frac, ref_frac, strict=True)
    ]
    fro_sq, max_abs, l1, linf = _fraction_norms(diff)
    assert err.norms.fro_sq.to_fraction() == fro_sq
    assert err.norms.max_abs.to_fraction() == max_abs
    assert err.norms.l1.to_fraction() == l1
    assert err.norms.linf.to_fraction() == linf

    # spectral_upper is min(ceil_sqrt(l1 * linf), ceil_sqrt(fro_sq))
    spec_sq = err.norms.spectral_upper.to_fraction() ** 2
    assert spec_sq >= min(l1 * linf, fro_sq)
    if fro_sq == 0:
        assert err.norms.spectral_upper == 0
        assert err.rel_fro == (0.0, 0.0)
    else:
        ref_fro_sq = sum((x * x for row in ref_frac for x in row), Fraction(0))
        lo, hi = err.rel_fro
        assert 0.0 <= lo <= hi
        if ref_fro_sq == 0:
            assert math.isinf(lo)
            assert math.isinf(hi)
        else:
            ratio = fro_sq / ref_fro_sq
            assert Fraction(lo) ** 2 <= ratio <= Fraction(hi) ** 2
            # Tightness: at most 1 ULP wide (when finite).
            if math.isfinite(lo) and lo > 0.0:
                assert hi <= math.nextafter(lo, math.inf)


def _assert_bit_equal(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    if a.numel() == 0:
        return
    assert torch.equal(
        a.contiguous().view(-1).view(torch.uint8),
        b.contiguous().view(-1).view(torch.uint8),
    )


def _resolver_for(blobs: dict[str, torch.Tensor]) -> Any:
    def resolve(dg: str) -> torch.Tensor:
        return blobs[dg].clone()

    return resolve


# --------------------------------------------------------------------------------------
# 1. Required tests from task-8-brief.md


def test_rtn_int8_matches_baseline_formula() -> None:
    """Per-channel and group-wise Int8Group(64), including zero rows, ties, and subnormal scales."""
    gen = torch.Generator().manual_seed(12345)
    w = torch.randn(6, 128, generator=gen, dtype=torch.float32) * 0.5
    # Row 0: exact zero row (must give scale=0, q=0, no NaN).
    w[0] = 0.0
    # Row 1: exact round-half-to-even ties
    # (scale = 127/127 = 1.0 -> 0.5->0, 1.5->2, 2.5->2, -1.5->-2)
    w[1] = 0.0
    w[1, 0] = 127.0
    w[1, 1] = 0.5
    w[1, 2] = 1.5
    w[1, 3] = 2.5
    w[1, 4] = -0.5
    w[1, 5] = -1.5
    w[1, 6] = -2.5
    # Row 2: tiny subnormal fp16 scale (~1e-4 / 127 ~ 7.87e-7, fp16 subnormal)
    w[2] = torch.linspace(-1e-4, 1e-4, 128, dtype=torch.float32)
    # Row 3: ultra-tiny row whose scale underflows completely to 0.0 in fp16 (< 3.78e-6)
    w[3] = torch.linspace(-1e-7, 1e-7, 128, dtype=torch.float32)

    # --- Per-channel Int8Channel(axis=0, scale_dtype="float16") ---
    fmt_ch = Int8Channel(axis=0, scale_dtype="float16")
    packed_ch = pack(fmt_ch, w)
    w64 = w.to(torch.float64)
    expected_scale = cast_exact(w64.abs().amax(-1) / 127.0, torch.float16)
    s_b = expected_scale.to(torch.float64).unsqueeze(-1)
    nz = s_b != 0
    expected_q = (
        torch.round(torch.where(nz, w64 / torch.where(nz, s_b, 1.0), 0.0))
        .clamp(-127.0, 127.0)
        .to(torch.int8)
    )
    _assert_bit_equal(packed_ch["scale"], expected_scale)
    _assert_bit_equal(packed_ch["q"], expected_q)
    assert not packed_ch["scale"].isnan().any()
    assert packed_ch["scale"][0].item() == 0.0
    assert (packed_ch["q"][0] == 0).all()
    assert packed_ch["scale"][3].item() == 0.0
    assert (packed_ch["q"][3] == 0).all()
    # Verify round-half-even ties on row 1.
    assert packed_ch["q"][1, :7].tolist() == [127, 0, 2, 2, 0, -2, -2]

    unpacked_ch = unpack(fmt_ch, packed_ch, TensorSpec(tuple(w.shape), w.dtype))
    _assert_bit_equal(unpacked_ch, expected_q.to(torch.float64) * s_b)
    assert not unpacked_ch.isnan().any()

    # --- Group-wise Int8Group(group=64, scale_dtype="float16") ---
    fmt_grp = Int8Group(group=64, scale_dtype="float16")
    packed_grp = pack(fmt_grp, w)
    w_g = w64.reshape(6, 2, 64)
    exp_s_g = cast_exact(w_g.abs().amax(-1) / 127.0, torch.float16)
    s_g_b = exp_s_g.to(torch.float64).unsqueeze(-1)
    nz_g = s_g_b != 0
    exp_q_g = (
        torch.round(torch.where(nz_g, w_g / torch.where(nz_g, s_g_b, 1.0), 0.0))
        .clamp(-127.0, 127.0)
        .to(torch.int8)
        .reshape(6, 128)
    )
    _assert_bit_equal(packed_grp["scale"], exp_s_g)
    _assert_bit_equal(packed_grp["q"], exp_q_g)
    unpacked_grp = unpack(fmt_grp, packed_grp, TensorSpec(tuple(w.shape), w.dtype))
    _assert_bit_equal(
        unpacked_grp, (exp_q_g.reshape(6, 2, 64).to(torch.float64) * s_g_b).reshape(6, 128)
    )


def test_rtn_rebuild_bit_identical_twice_and_from_json() -> None:
    """QuantRTN is portable, not transcendental, and bit-identical across runs & JSON."""
    gen = torch.Generator().manual_seed(42)
    w = torch.randn(5, 70, generator=gen, dtype=torch.float32)
    src = imported(w, "donor:test")
    resolve = _resolver_for({src.tensor_digest: w})

    schemes = [
        Keep(),
        Keep(compute_dtype="bfloat16"),
        Cast("float16"),
        Cast("bfloat16", compute_dtype="float16"),
        Int8Channel(axis=0, scale_dtype="float16"),
        Int8Channel(axis=1, scale_dtype="float32", compute_dtype="bfloat16"),
        Int8Group(group=32, scale_dtype="float16"),
        Int8Group(group=64, scale_dtype="bfloat16", compute_dtype="float16"),
        Int4Group(group=32, sym=True, scale_dtype="float16"),
        Int4Group(group=64, sym=False, scale_dtype="float32", compute_dtype="bfloat16"),
    ]
    for scheme in schemes:
        node = QuantRTN(src, scheme)
        assert node.portable is True
        assert node.contains_transcendental is False
        assert node.contains_user_code is False
        assert node.shape(None) == (5, 70)

        v1 = node.evaluate((5, 70))
        v2 = node.evaluate((5, 70))
        _assert_bit_equal(v1, v2)

        raw_json = to_json(node)
        text = canonical_dumps(raw_json)
        rebuilt = from_json(canonical_loads(text), resolve_import=resolve)
        assert rebuilt == node
        assert hash(rebuilt) == hash(node)
        assert canonical_dumps(to_json(rebuilt)) == text
        v3 = rebuilt.evaluate((5, 70))
        _assert_bit_equal(v1, v3)


@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.parametrize("shape", [(7,), (4, 5), (4, 6), (3, 65), (2, 128), (2, 3, 19)])
@pytest.mark.parametrize("group", [32, 64, 128])
def test_int4_pack_roundtrip_and_bytes(sym: bool, shape: tuple[int, ...], group: int) -> None:
    """INT4 pack/unpack round-trips nibbles (low nibble first) for sym/asym, odd/even, ND."""
    gen = torch.Generator().manual_seed(777 + shape[-1] + group)
    w = torch.randn(shape, generator=gen, dtype=torch.float32) * 2.0 + (3.0 if not sym else 0.0)
    spec = TensorSpec(shape, w.dtype)
    fmt = Int4Group(group=group, sym=sym, scale_dtype="float16")  # type: ignore[arg-type]
    packed = pack(fmt, w)

    # Exact storage byte count matches bytes_of.
    assert packed.nbytes == bytes_of(fmt, spec)
    expected_packed_d = (shape[-1] + 1) // 2
    expected_groups = (shape[-1] + group - 1) // group
    assert packed["q"].dtype == torch.uint8
    assert tuple(packed["q"].shape) == (*shape[:-1], expected_packed_d)
    assert tuple(packed["scale"].shape) == (*shape[:-1], expected_groups)
    if sym:
        assert set(packed) == {"q", "scale"}
    else:
        assert set(packed) == {"q", "scale", "zero_point"}
        assert tuple(packed["zero_point"].shape) == (*shape[:-1], expected_groups)

    # Odd last dimension: unused high nibble in the last byte is zero.
    if shape[-1] % 2 == 1:
        assert ((packed["q"][..., -1] >> 4) == 0).all()

    # Verify unpacked tensor dtype, shape, and exact error against Fraction oracle.
    deq = unpack(fmt, packed, spec)
    assert deq.dtype == torch.float64
    assert tuple(deq.shape) == shape
    # Verify exact error against Fraction oracle on unpacked values.
    err = exact_error(w, fmt, packed)
    _assert_norms_match_fraction(err, w, _fraction_matrix(deq))


def test_int4_low_nibble_first_explicit_layout() -> None:
    """Explicitly check low nibble = even index, high nibble = odd index."""
    # Choose values so scale = 1.0 exactly:
    # sym=True: amax = 7.0 -> scale = 1.0; [7, -7, 3, -1, 0] -> nibbles [7, 9, 3, 15, 0]
    w_sym = torch.tensor([[7.0, -7.0, 3.0, -1.0, 0.0]], dtype=torch.float32)
    p_sym = pack(Int4Group(group=32, sym=True, scale_dtype="float16"), w_sym)
    q_bytes = p_sym["q"][0].tolist()
    assert q_bytes == [7 | (9 << 4), 3 | (15 << 4), 0 | (0 << 4)]
    u_sym = unpack(
        Int4Group(group=32, sym=True, scale_dtype="float16"),
        p_sym,
        TensorSpec((1, 5), torch.float32),
    )
    assert u_sym[0].tolist() == [7.0, -7.0, 3.0, -1.0, 0.0]

    # sym=False: min=10, max=25 -> span=15 -> scale=1.0, zp=10.0;
    # values [10, 25, 13, 20, 17] -> q=[0, 15, 3, 10, 7]
    w_asym = torch.tensor([[10.0, 25.0, 13.0, 20.0, 17.0]], dtype=torch.float32)
    p_asym = pack(Int4Group(group=32, sym=False, scale_dtype="float16"), w_asym)
    assert p_asym["q"][0].tolist() == [0 | (15 << 4), 3 | (10 << 4), 7 | (0 << 4)]
    u_asym = unpack(
        Int4Group(group=32, sym=False, scale_dtype="float16"),
        p_asym,
        TensorSpec((1, 5), torch.float32),
    )
    assert u_asym[0].tolist() == [10.0, 25.0, 13.0, 20.0, 17.0]


@pytest.mark.parametrize("compute_dtype", [None, "float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("shape", [(4, 64), (5, 67)])
def test_dequant_equals_quant_rtn(compute_dtype: str | None, shape: tuple[int, ...]) -> None:
    """Dequant equals QuantRTN and unpack bit-for-bit across schemes and compute_dtypes."""
    gen = torch.Generator().manual_seed(99 + shape[-1])
    w = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.8
    spec = TensorSpec(shape, w.dtype)
    src = imported(w, "donor:w")

    schemes: list[Int8Channel | Int8Group | Int4Group] = [
        Int8Channel(axis=0, scale_dtype="float16", compute_dtype=compute_dtype),  # type: ignore[arg-type]
        Int8Channel(axis=1, scale_dtype="bfloat16", compute_dtype=compute_dtype),  # type: ignore[arg-type]
        Int8Group(group=32, scale_dtype="float16", compute_dtype=compute_dtype),  # type: ignore[arg-type]
        Int8Group(group=64, scale_dtype="float32", compute_dtype=compute_dtype),  # type: ignore[arg-type]
        Int4Group(group=32, sym=True, scale_dtype="float16", compute_dtype=compute_dtype),  # type: ignore[arg-type]
        Int4Group(group=64, sym=False, scale_dtype="float16", compute_dtype=compute_dtype),  # type: ignore[arg-type]
    ]
    for scheme in schemes:
        packed = pack(scheme, w)
        q_imp = imported(packed["q"], "packed:q")
        s_imp = imported(packed["scale"], "packed:scale")
        zp_imp = imported(packed["zero_point"], "packed:zp") if "zero_point" in packed else None
        ts = shape if (isinstance(scheme, Int4Group) and shape[-1] % 2 == 1) else None
        deq_node = Dequant(q_imp, s_imp, scheme, zp_imp, target_shape=ts)
        rtn_node = QuantRTN(src, scheme)

        v_deq = deq_node.evaluate(shape)
        v_rtn = rtn_node.evaluate(shape)
        v_unpack = unpack(scheme, packed, spec)
        expected_unpack_dtype = (
            torch.float64 if compute_dtype is None else dtype_from_name(compute_dtype)
        )
        assert v_unpack.dtype == expected_unpack_dtype
        _assert_bit_equal(v_deq, v_rtn)
        _assert_bit_equal(v_deq, v_unpack.to(torch.float64))

        # Also check JSON round-trip of Dequant.
        blobs = {q_imp.tensor_digest: packed["q"], s_imp.tensor_digest: packed["scale"]}
        if zp_imp is not None:
            blobs[zp_imp.tensor_digest] = packed["zero_point"]
        rebuilt = from_json(
            canonical_loads(canonical_dumps(to_json(deq_node))),
            resolve_import=_resolver_for(blobs),
        )
        assert rebuilt == deq_node
        _assert_bit_equal(rebuilt.evaluate(shape), v_deq)


@pytest.mark.parametrize("factor_dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("compute_dtype", [None, "float16", "bfloat16"])
def test_lowrank_exact_error_vs_fraction(factor_dtype: str, compute_dtype: str | None) -> None:
    """LowRank exact_error and LowRankConstruction match exact Fraction oracle bit-for-bit."""
    gen = torch.Generator().manual_seed(2026)
    w = torch.randn(5, 4, generator=gen, dtype=torch.float32) * 3.0
    fmt = LowRank(rank=2, factor_dtype=factor_dtype, compute_dtype=compute_dtype)  # type: ignore[arg-type]
    packed = pack(fmt, w)
    err = exact_error(w, fmt, packed)

    u_frac = _fraction_matrix(packed["u"])
    v_frac = _fraction_matrix(packed["v"])
    m, r = len(u_frac), len(u_frac[0])
    n = len(v_frac[0])
    uv_exact = [
        [sum((u_frac[i][k] * v_frac[k][j] for k in range(r)), Fraction(0)) for j in range(n)]
        for i in range(m)
    ]

    if compute_dtype is None:
        _assert_norms_match_fraction(err, w, uv_exact)
    else:
        approx_t = unpack(fmt, packed, TensorSpec((m, n), w.dtype))
        assert approx_t.dtype == dtype_from_name(compute_dtype)
        # Verify each entry is the exact single-rounded value of uv_exact into compute_dtype.
        target_td = dtype_from_name(compute_dtype)
        for i in range(m):
            for j in range(n):
                val = uv_exact[i][j]
                # Dyadic exact single rounding via exact float64 + cast_exact check:
                # For small r=2, uv_exact is exact in float64? Check with Dyadic!
                num, den = val.numerator, val.denominator
                exp2 = -(den.bit_length() - 1)
                assert den == (1 << -exp2)
                dy = Dyadic(num, exp2)
                hi_f = dy.round_nearest()
                rem = dy - Dyadic.from_float(hi_f)
                # Round-to-odd in float64 -> cast_exact to target_td
                if not rem.is_zero():
                    bits = torch.tensor([hi_f], dtype=torch.float64).view(torch.int64).item()
                    if (bits & 1) == 0:
                        hi_f = math.nextafter(hi_f, math.inf if rem.num > 0 else -math.inf)
                want = float(
                    cast_exact(torch.tensor([hi_f], dtype=torch.float64), target_td).item()
                )
                assert float(approx_t[i, j].item()) == want
        _assert_norms_match_fraction(err, w, _fraction_matrix(approx_t))

    # Verify LowRankConstruction agrees with unpack bit-for-bit.
    u_imp = imported(packed["u"], "lr:u")
    v_imp = imported(packed["v"], "lr:v")
    node = LowRankConstruction(u_imp, v_imp, compute_dtype=compute_dtype)  # type: ignore[arg-type]
    assert node.portable is True
    _assert_bit_equal(
        node.evaluate((m, n)),
        unpack(fmt, packed, TensorSpec((m, n), w.dtype)).to(torch.float64),
    )


def test_lowrank_fp16_uses_hi_lo_directly_without_f64_rounding() -> None:
    """When U@V has >53 bits (lo != 0), exact_error uses (hi, lo) directly without rounding."""
    # Construct fp16 factors where U[0,0]*V[0,0] = 65504*65504 (~2^32) and
    # U[0,1]*V[1,0] = 2^-24 * 2^-24 = 2^-48 -> span = 80 bits > 53 bits!
    f16_max = 65504.0
    f16_sub = 2.0**-24
    u = torch.tensor([[f16_max, f16_sub], [0.0, 0.0]], dtype=torch.float16)
    v = torch.tensor([[f16_max, 0.0], [f16_sub, 0.0]], dtype=torch.float16)
    hi, lo = matmul_exact(u, v)
    assert lo[0, 0].item() != 0.0  # confirms >53-bit product where hi alone loses lo!
    # Choose donor tensor ref == hi so the true exact difference (U@V) - ref == lo != 0!
    ref = hi.clone()
    fmt = LowRank(rank=2, factor_dtype="float16", compute_dtype=None)
    packed = PackedTensors({"u": u, "v": v})
    err = exact_error(ref, fmt, packed)
    expected_diff = Fraction(f16_sub) * Fraction(f16_sub)  # 2^-48
    assert err.norms.max_abs.to_fraction() == expected_diff
    assert err.norms.fro_sq.to_fraction() == expected_diff * expected_diff
    assert err.norms.l1.to_fraction() == expected_diff
    assert err.norms.linf.to_fraction() == expected_diff


def test_error_zero_for_keep_and_alias() -> None:
    """Keep() and AliasOf(...) with compute_dtype=None produce exact zero error."""
    gen = torch.Generator().manual_seed(7)
    w = torch.randn(4, 6, generator=gen, dtype=torch.float32)

    fmt_keep = Keep()
    p_keep = pack(fmt_keep, w)
    err_keep = exact_error(w, fmt_keep, p_keep)
    assert err_keep.norms.fro_sq == 0
    assert err_keep.norms.max_abs == 0
    assert err_keep.norms.l1 == 0
    assert err_keep.norms.linf == 0
    assert err_keep.norms.spectral_upper == 0
    assert err_keep.rel_fro == (0.0, 0.0)
    assert err_keep.numel == w.numel()
    assert err_keep.method_class == "closed_form"
    assert err_keep.compute_dtype is None

    fmt_alias = AliasOf("embed.weight")
    p_alias = pack(fmt_alias, w)
    assert len(p_alias) == 0
    err_alias = exact_error(w, fmt_alias, p_alias)
    assert err_alias.norms.fro_sq == 0
    assert err_alias.norms.max_abs == 0
    assert err_alias.norms.l1 == 0
    assert err_alias.norms.linf == 0
    assert err_alias.norms.spectral_upper == 0
    assert err_alias.rel_fro == (0.0, 0.0)
    assert err_alias.method_class == "closed_form"

    # With compute_dtype="float16" on float32, Keep and AliasOf measure the cast error.
    fmt_keep_f16 = Keep(compute_dtype="float16")
    err_keep_f16 = exact_error(w, fmt_keep_f16, pack(fmt_keep_f16, w))
    err_alias_f16 = exact_error(
        w, AliasOf("embed.weight", compute_dtype="float16"), PackedTensors({})
    )
    assert err_keep_f16 == err_alias_f16
    assert err_keep_f16.norms.fro_sq > Dyadic(0, 0)
    assert err_keep_f16.compute_dtype == "float16"


@pytest.mark.parametrize("target", ["float16", "bfloat16"])
def test_cast_error_exact(target: str) -> None:
    """Cast(fp16) and Cast(bf16) match exact Fraction oracle on fp32 inputs."""
    gen = torch.Generator().manual_seed(101 if target == "float16" else 202)
    w = torch.randn(7, 9, generator=gen, dtype=torch.float32) * 5.0
    # Include a float32 value that triggers double-rounding if cast naively, plus subnormals.
    w[0, 0] = 1.0004883  # near fp16 midpoint
    w[0, 1] = 2.0**-20
    fmt = Cast(dtype=target)  # type: ignore[arg-type]
    packed = pack(fmt, w)
    assert packed["weight"].dtype == dtype_from_name(target)
    err = exact_error(w, fmt, packed)
    _assert_norms_match_fraction(err, w, _fraction_matrix(packed["weight"]))
    # Strict JSON round-trip of ExactError.
    text = canonical_dumps(err.to_json())
    assert ExactError.from_json(canonical_loads(text)) == err


def test_bytes_of_exact() -> None:
    """bytes_of matches actual pack(fmt, w).nbytes across every format and shape."""
    shapes_and_fmts: list[tuple[tuple[int, ...], torch.dtype, Any]] = [
        ((4, 6), torch.float32, Keep()),
        ((4, 6), torch.bfloat16, Keep()),
        ((4, 6), torch.float32, Cast("float16")),
        ((4, 6), torch.float32, Cast("bfloat16")),
        ((5, 13), torch.float32, Int8Channel(axis=0, scale_dtype="float16")),
        ((5, 13), torch.float32, Int8Channel(axis=1, scale_dtype="float32")),
        ((2, 3, 7), torch.float32, Int8Channel(axis=1, scale_dtype="bfloat16")),
        ((10,), torch.float32, Int8Group(group=32, scale_dtype="float16")),
        ((5, 64), torch.float32, Int8Group(group=64, scale_dtype="float16")),
        ((5, 65), torch.float32, Int8Group(group=64, scale_dtype="float32")),
        ((2, 3, 130), torch.float32, Int8Group(group=128, scale_dtype="bfloat16")),
        ((7,), torch.float32, Int4Group(group=32, sym=True, scale_dtype="float16")),
        ((5, 65), torch.float32, Int4Group(group=64, sym=True, scale_dtype="float16")),
        ((5, 65), torch.float32, Int4Group(group=64, sym=False, scale_dtype="float16")),
        ((5, 128), torch.float32, Int4Group(group=64, sym=False, scale_dtype="float32")),
        ((2, 3, 33), torch.float32, Int4Group(group=32, sym=False, scale_dtype="bfloat16")),
        ((6, 8), torch.float32, LowRank(rank=3, factor_dtype="float16")),
        ((6, 8), torch.float32, LowRank(rank=4, factor_dtype="bfloat16")),
        ((4, 6), torch.float32, Drop()),
        ((4, 6), torch.float32, AliasOf("canonical.w")),
        # Zero-sized dimensions
        ((0, 8), torch.float32, Int8Channel(axis=0, scale_dtype="float16")),
        ((4, 0), torch.float32, Int8Channel(axis=0, scale_dtype="float16")),
        ((4, 0), torch.float32, Int8Group(group=64, scale_dtype="float16")),
        ((4, 0), torch.float32, Int4Group(group=64, sym=False, scale_dtype="float16")),
        ((0, 65), torch.float32, Int4Group(group=64, sym=False, scale_dtype="float16")),
    ]
    gen = torch.Generator().manual_seed(55)
    for shape, dtype, fmt in shapes_and_fmts:
        w = (
            torch.empty(shape, dtype=dtype)
            if math.prod(shape) == 0
            else torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
        )
        spec = TensorSpec(shape, dtype)
        packed = pack(fmt, w)
        assert bytes_of(fmt, spec) == packed.nbytes, f"mismatch for {fmt} on {spec}"


def test_lowrank_marked_fitted_and_pinned() -> None:
    """LowRank is marked fitted and pinned; factors are hash-pinned Imported blobs."""
    fmt = LowRank(rank=2, factor_dtype="float16")
    assert fmt.method_class == "fitted"
    assert fmt.pinned is True
    for closed in (
        Keep(),
        Cast("float16"),
        Int8Channel(),
        Int8Group(),
        Int4Group(),
        Drop(),
        AliasOf("x"),
    ):
        assert closed.method_class == "closed_form"
        assert closed.pinned is False

    w = torch.randn(6, 5, dtype=torch.float32)
    packed = pack(fmt, w)
    err = exact_error(w, fmt, packed)
    assert err.method_class == "fitted"

    # QuantRTN refuses LowRank (fitted, not closed-form RTN).
    with pytest.raises(RecipeError, match="QuantRTN scheme"):
        QuantRTN(imported(w, "src"), fmt)  # type: ignore[arg-type]

    # LowRankConstruction pins u and v by digest and detects tampered blobs on load.
    u_imp = imported(packed["u"], "lr:u")
    v_imp = imported(packed["v"], "lr:v")
    node = LowRankConstruction(u_imp, v_imp)
    d = to_json(node)
    assert d["kind"] == "low_rank"
    assert d["params"]["u"]["kind"] == "imported"
    assert d["params"]["v"]["kind"] == "imported"
    tampered_u = packed["u"].clone()
    tampered_u[0, 0] = tampered_u[0, 0] + 1.0
    with pytest.raises(RecipeError, match="digest"):
        from_json(
            d,
            resolve_import=_resolver_for(
                {u_imp.tensor_digest: tampered_u, v_imp.tensor_digest: packed["v"]}
            ),
        )


def test_amendment_a_compute_dtype_and_half_step_ceiling() -> None:
    """Amendment A: catches fp16 subnormal/zero scale underflow below ~7.8e-3 AND proves
    compute_dtype=bf16/fp16 error differs from float64 q*s and matches runtime weights bit-for-bit.
    """
    # Part 1: Half-step error-ceiling test (quantization_and_widening).
    # Row 0: normal fp16 scale (amax = 1.0 >= 7.8e-3) -> MUST pass half-step ceiling.
    # Row 1: exact zero row (amax = 0) -> MUST pass (scale=0, err=0).
    # Row 2: fp16 subnormal scale (amax = 1e-4 < 7.8e-3; 1e-4/127 ~ 7.87e-7 < 2^-14) -> caught!
    # Row 3: fp16 scale underflows to 0.0 (amax = 1e-6 < 3.78e-6) -> caught!
    w = torch.zeros(4, 64, dtype=torch.float32)
    w[0] = torch.linspace(-1.0, 1.0, 64, dtype=torch.float32)
    w[1] = 0.0
    w[2] = torch.linspace(-1e-4, 1e-4, 64, dtype=torch.float32)
    w[3] = torch.linspace(-1e-6, 1e-6, 64, dtype=torch.float32)

    fmt_f16s = Int8Channel(axis=0, scale_dtype="float16", compute_dtype=None)
    packed_f16s = pack(fmt_f16s, w)
    viols = half_step_violations(w, fmt_f16s, packed_f16s)
    viol_rows = {v.index[0]: v for v in viols}
    assert 0 not in viol_rows
    assert 1 not in viol_rows
    assert 2 in viol_rows
    assert viol_rows[2].subnormal_scale is True
    assert viol_rows[2].max_err > viol_rows[2].half_step  # subnormal rounding breaks 0.5*s ceiling!
    assert 3 in viol_rows
    assert viol_rows[3].subnormal_scale is True
    assert viol_rows[3].scale == 0
    assert viol_rows[3].max_err > viol_rows[3].half_step

    # Same tensor with scale_dtype="float32": all scales are normal -> zero violations!
    fmt_f32s = Int8Channel(axis=0, scale_dtype="float32", compute_dtype=None)
    packed_f32s = pack(fmt_f32s, w)
    assert half_step_violations(w, fmt_f32s, packed_f32s) == ()

    # Part 2: compute_dtype=bf16/fp16 rounds q*s (up to 18 bits) and changes exact error.
    gen = torch.Generator().manual_seed(31415)
    w_norm = torch.randn(8, 64, generator=gen, dtype=torch.float32) * 1.5
    spec = TensorSpec(tuple(w_norm.shape), w_norm.dtype)

    fmt_exact = Int8Channel(axis=0, scale_dtype="float16", compute_dtype=None)
    fmt_bf16 = Int8Channel(axis=0, scale_dtype="float16", compute_dtype="bfloat16")
    fmt_fp16 = Int8Channel(axis=0, scale_dtype="float16", compute_dtype="float16")

    p_exact = pack(fmt_exact, w_norm)
    p_bf16 = pack(fmt_bf16, w_norm)
    p_fp16 = pack(fmt_fp16, w_norm)
    # Packed storage (q, scale) is identical regardless of compute_dtype.
    assert p_exact == p_bf16 == p_fp16

    err_exact = exact_error(w_norm, fmt_exact, p_exact)
    err_bf16 = exact_error(w_norm, fmt_bf16, p_bf16)
    err_fp16 = exact_error(w_norm, fmt_fp16, p_fp16)

    # Rounding q*s into bf16 (8-bit mantissa) or fp16 (11-bit mantissa) changes the exact error!
    assert err_bf16.norms.fro_sq != err_exact.norms.fro_sq
    assert err_fp16.norms.fro_sq != err_exact.norms.fro_sq
    assert err_bf16.compute_dtype == "bfloat16"
    assert err_fp16.compute_dtype == "float16"
    assert err_exact.compute_dtype is None

    # Runtime weight is bit-identical to cast_exact(q.f64 * scale.f64, compute_dtype).
    q_s_f64 = p_exact["q"].to(torch.float64) * p_exact["scale"].to(torch.float64).unsqueeze(-1)
    rt_bf16 = cast_exact(q_s_f64, torch.bfloat16)
    rt_fp16 = cast_exact(q_s_f64, torch.float16)
    _assert_bit_equal(unpack(fmt_bf16, p_bf16, spec), rt_bf16)
    _assert_bit_equal(unpack(fmt_fp16, p_fp16, spec), rt_fp16)

    # Exact error matches Fraction reference against the rounded runtime weight bit-for-bit!
    _assert_norms_match_fraction(err_bf16, w_norm, _fraction_matrix(rt_bf16))
    _assert_norms_match_fraction(err_fp16, w_norm, _fraction_matrix(rt_fp16))
    _assert_norms_match_fraction(err_exact, w_norm, _fraction_matrix(q_s_f64))

    # QuantRTN and Dequant evaluate to the exact upcast of the runtime weight bit-for-bit!
    src = imported(w_norm, "donor:w_norm")
    for fmt_c, rt_c in ((fmt_bf16, rt_bf16), (fmt_fp16, rt_fp16)):
        _assert_bit_equal(QuantRTN(src, fmt_c).evaluate(spec.shape), rt_c.to(torch.float64))
        deq = Dequant(imported(p_exact["q"], "q"), imported(p_exact["scale"], "s"), fmt_c)
        _assert_bit_equal(deq.evaluate(spec.shape), rt_c.to(torch.float64))


# --------------------------------------------------------------------------------------
# 2. Registration & off-POSIX import hygiene


def test_fresh_process_registration_and_off_posix_safe() -> None:
    """Fresh process simulating a non-POSIX host (no fcntl, no POSIX O_* flags) importing
    ONLY `arah` registers quant_rtn, dequant, low_rank without importing `arah.store` or
    `arah.donor.handle`."""
    script = """
import os
import sys

sys.modules["fcntl"] = None
for attr in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC", "O_DIRECTORY"):
    if hasattr(os, attr):
        delattr(os, attr)

import torch
import arah
from arah._canonical import canonical_dumps, canonical_loads

kinds = arah.recipe.registered_kinds()
for k in ("quant_rtn", "dequant", "low_rank"):
    assert k in kinds, f"{k} missing from {kinds}"

for forbidden in ("arah.store", "arah.donor.handle"):
    assert forbidden not in sys.modules, f"{forbidden} was eagerly imported!"

# Round-trip a QuantRTN JSON payload without explicitly importing arah.compress.
w = torch.tensor([[1.0, -2.0, 3.0, -4.0]], dtype=torch.float32)
imp = arah.recipe.imported(w, "probe")
payload = {
    "kind": "quant_rtn",
    "params": {
        "src": arah.recipe.to_json(imp),
        "scheme": {
            "kind": "int8_group",
            "group": 64,
            "scale_dtype": "float16",
            "compute_dtype": "bfloat16",
        },
    },
}
c = arah.recipe.from_json(
    canonical_loads(canonical_dumps(payload)),
    resolve_import=lambda dg: w.clone(),
)
assert c.kind == "quant_rtn"
out = c.evaluate((1, 4))
assert out.shape == (1, 4) and out.dtype == torch.float64
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


# --------------------------------------------------------------------------------------
# 3. Non-divisible groups, zero tensors, extreme gaps, and bf16 cancellation


def test_non_divisible_group_dims_and_asym_tail_isolation() -> None:
    """Tail groups in Int8Group and Int4Group(sym=False) ignore zero-padding."""
    # Last dim = 65 with group = 64 -> tail group has 1 element = [100.0].
    # If zero-padding leaked into w_min, asym zero_point would wrongly become 0 instead of 100!
    w = torch.ones(2, 65, dtype=torch.float32) * 5.0
    w[:, 64] = 100.0
    fmt_asym = Int4Group(group=64, sym=False, scale_dtype="float16")
    packed = pack(fmt_asym, w)
    assert packed["zero_point"][0, 1].item() == 100.0
    assert packed["scale"][0, 1].item() == 0.0
    deq = unpack(fmt_asym, packed, TensorSpec((2, 65), torch.float32))
    assert deq[0, 64].item() == 100.0
    assert deq[1, 64].item() == 100.0
    # Zero error on constant groups!
    err = exact_error(w, fmt_asym, packed)
    assert err.norms.fro_sq == 0
    assert err.rel_fro == (0.0, 0.0)


def test_all_zero_tensor_and_drop_semantics() -> None:
    """All-zero tensors produce zero error cleanly; Drop refuses unpack and reports ||W||."""
    z = torch.zeros(4, 33, dtype=torch.float32)
    spec = TensorSpec((4, 33), torch.float32)
    for fmt in (
        Keep(),
        Cast("float16"),
        Int8Channel(),
        Int8Group(32),
        Int4Group(32, sym=True),
        Int4Group(32, sym=False),
        LowRank(rank=2, factor_dtype="float16"),
        LowRank(rank=2, factor_dtype="bfloat16"),
        Drop(),
        AliasOf("other"),
    ):
        p = pack(fmt, z)
        err = exact_error(z, fmt, p)
        assert err.norms.fro_sq == 0
        assert err.rel_fro == (0.0, 0.0)

    # Nonzero tensor with Drop: unpack refuses, exact_error gives ||W|| and rel_fro=(1,1).
    w = torch.tensor([[3.0, 4.0]], dtype=torch.float32)
    p_drop = pack(Drop(), w)
    assert len(p_drop) == 0
    assert bytes_of(Drop(), TensorSpec((1, 2), torch.float32)) == 0
    with pytest.raises(CompressionError) as ei:
        unpack(Drop(), p_drop, TensorSpec((1, 2), torch.float32))
    assert ei.value.code == "compress.dropped"
    err_drop = exact_error(w, Drop(), p_drop)
    assert err_drop.norms.fro_sq == 25
    assert err_drop.rel_fro == (1.0, 1.0)

    # AliasOf refuses unpack directly.
    with pytest.raises(CompressionError) as ei_al:
        unpack(AliasOf("target"), PackedTensors({}), spec)
    assert ei_al.value.code == "compress.alias"

    # Nonzero error against an all-zero donor reports rel_fro = (inf, inf).
    nonzero_p = PackedTensors({"weight": torch.ones(4, 33, dtype=torch.float32)})
    err_inf = exact_error(z, Keep(), nonzero_p)
    assert err_inf.norms.fro_sq == 4 * 33
    assert err_inf.rel_fro == (math.inf, math.inf)


def test_int4_asym_extreme_gap_split_exact_vs_fraction() -> None:
    """Int4Group(sym=False, scale_dtype=float32) with wide scale/zp separation stays exact."""
    # zero_point = 2^60 (exact in float32), scale = 2^-30 (exact in float32), q = 1..15:
    # q * scale + zp spans 90 bits > 53 bits in float64, so TwoSum split is required!
    zp_t = torch.tensor([[2.0**60]], dtype=torch.float32)
    sc_t = torch.tensor([[2.0**-30]], dtype=torch.float32)
    # Packed byte: q[0] = 3 (low nibble), q[1] = 5 (high nibble)
    q_t = torch.tensor([[3 | (5 << 4)]], dtype=torch.uint8)
    packed = PackedTensors({"q": q_t, "scale": sc_t, "zero_point": zp_t})
    fmt = Int4Group(group=32, sym=False, scale_dtype="float32", compute_dtype=None)
    # Donor equals zero_point, so exact difference is q * scale = [3 * 2^-30, 5 * 2^-30]!
    ref = torch.tensor([[2.0**60, 2.0**60]], dtype=torch.float32)
    err = exact_error(ref, fmt, packed)
    approx_frac = [
        [
            Fraction(3) * Fraction(1, 1 << 30) + Fraction(1 << 60),
            Fraction(5) * Fraction(1, 1 << 30) + Fraction(1 << 60),
        ]
    ]
    _assert_norms_match_fraction(err, ref, approx_frac)


def test_lowrank_bf16_cancellation_exact_vs_fraction() -> None:
    """bfloat16 LowRank with extreme exponent cancellation matches exact Fraction oracle."""
    # Row 0 dot product: 2^60 * 2^60 + (-2^60) * 2^60 + 2^-40 * 2^-40 = 2^-80!
    u = torch.tensor(
        [[2.0**60, -(2.0**60), 2.0**-40], [1.5, -0.5, 2.0], [0.0, 1.0, -1.0]],
        dtype=torch.bfloat16,
    )
    v = torch.tensor(
        [[2.0**60, 1.0, 0.0], [2.0**60, 1.0, 0.5], [2.0**-40, 3.0, -0.5]],
        dtype=torch.bfloat16,
    )
    fmt = LowRank(rank=3, factor_dtype="bfloat16", compute_dtype=None)
    packed = PackedTensors({"u": u, "v": v})
    ref = torch.tensor([[0.0, 2.0, 0.0], [1.0, 7.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)

    err = exact_error(ref, fmt, packed)
    u_f = _fraction_matrix(u)
    v_f = _fraction_matrix(v)
    uv = [
        [sum((u_f[i][k] * v_f[k][j] for k in range(3)), Fraction(0)) for j in range(3)]
        for i in range(3)
    ]
    _assert_norms_match_fraction(err, ref, uv)

    # LowRankConstruction evaluation also recovers exact 2^-80 at [0, 0] (no catastrophic loss!).
    node = LowRankConstruction(imported(u, "u"), imported(v, "v"))
    out = node.evaluate((3, 3))
    assert out[0, 0].item() == 2.0**-80


# --------------------------------------------------------------------------------------
# 4. Non-finite refusal, overflow, hostile JSON, EvalBudget, PackedTensors, torch.dtype


def test_nonfinite_and_overflow_refused() -> None:
    """NaN/inf inputs and fp16 scale overflow are refused with CompressionError."""
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        w = torch.tensor([[1.0, bad_val]], dtype=torch.float32)
        for fmt in (
            Keep(),
            Cast("float16"),
            Int8Channel(),
            Int8Group(32),
            Int4Group(32),
            LowRank(1),
        ):
            with pytest.raises(CompressionError) as ei:
                pack(fmt, w)
            assert ei.value.code == "compress.nonfinite"
        with pytest.raises(CompressionError) as ei_err:
            exact_error(w, AliasOf("x"), PackedTensors({}))
        assert ei_err.value.code == "compress.nonfinite"

    # Overflow when casting large float32 values to float16.
    huge = torch.tensor([[1e6, -1e6]], dtype=torch.float32)
    with pytest.raises(CompressionError) as ei_ov:
        pack(Cast("float16"), huge)
    assert ei_ov.value.code == "compress.overflow"

    # Overflow in Int8Channel fp16 scale (amax / 127 > 65520 -> amax > ~8.32e6).
    huge_row = torch.tensor([[1e8, 0.0]], dtype=torch.float32)
    with pytest.raises(CompressionError) as ei_sc:
        pack(Int8Channel(scale_dtype="float16"), huge_row)
    assert ei_sc.value.code == "compress.overflow"

    # Negative or NaN scale in hand-crafted PackedTensors refused by unpack.
    neg_scale = PackedTensors(
        {
            "q": torch.zeros(2, 4, dtype=torch.int8),
            "scale": torch.tensor([-1.0, 1.0], dtype=torch.float16),
        }
    )
    with pytest.raises(CompressionError):
        unpack(Int8Channel(), neg_scale, TensorSpec((2, 4), torch.float32))


def test_hostile_json_rejected() -> None:
    """Strict deserialization rejects unknown keys, wrong types, bad ranges, and tampering."""
    bad_formats: list[object] = [
        "keep",
        {},
        {"kind": 123},
        {"kind": "unknown_fmt"},
        {"kind": "keep"},  # missing compute_dtype
        {"kind": "keep", "compute_dtype": None, "extra": 1},
        {"kind": "keep", "compute_dtype": "int8"},
        {"kind": "cast", "dtype": "float32", "compute_dtype": None},
        {"kind": "int8_channel", "axis": True, "scale_dtype": "float16", "compute_dtype": None},
        {"kind": "int8_channel", "axis": -1, "scale_dtype": "float16", "compute_dtype": None},
        {"kind": "int8_group", "group": 48, "scale_dtype": "float16", "compute_dtype": None},
        {"kind": "int8_group", "group": True, "scale_dtype": "float16", "compute_dtype": None},
        {
            "kind": "int4_group",
            "group": 64,
            "sym": 1,
            "scale_dtype": "float16",
            "compute_dtype": None,
        },
        {"kind": "low_rank", "rank": 0, "factor_dtype": "float16", "compute_dtype": None},
        {"kind": "low_rank", "rank": True, "factor_dtype": "float16", "compute_dtype": None},
        {"kind": "drop", "reason": "other", "compute_dtype": None},
        {"kind": "alias_of", "name": "", "compute_dtype": None},
        {"kind": "alias_of", "name": "a\x00b", "compute_dtype": None},
        {"kind": "alias_of", "name": "\ud800", "compute_dtype": None},
    ]
    for payload in bad_formats:
        with pytest.raises(CanonicalFormError):
            format_from_json(payload)

    # Variant-specific from_json rejects another variant's valid JSON.
    with pytest.raises(CanonicalFormError):
        Cast.from_json(Keep().to_json())

    # Valid round-trip for every variant.
    valid_fmts = [
        Keep(),
        Keep(compute_dtype="float32"),
        Cast("float16"),
        Cast("bfloat16", compute_dtype="float16"),
        Int8Channel(axis=0, scale_dtype="float16", compute_dtype="bfloat16"),
        Int8Group(group=128, scale_dtype="float32", compute_dtype="float16"),
        Int4Group(group=32, sym=False, scale_dtype="bfloat16", compute_dtype="float32"),
        LowRank(rank=8, factor_dtype="bfloat16", compute_dtype="float16"),
        Drop(),
        AliasOf("tok_embeddings.weight"),
    ]
    for fmt in valid_fmts:
        d = fmt.to_json()
        text = canonical_dumps(d)
        back = format_from_json(canonical_loads(text))
        assert back == fmt
        assert type(fmt).from_json(canonical_loads(text)) == fmt

    # Hostile ExactError payloads.
    good_norms = ExactNorms.from_norms(
        Dyadic(4, 0), Dyadic(2, 0), Dyadic(2, 0), Dyadic(2, 0)
    ).to_json()
    zero_norms = ExactNorms.from_norms(
        Dyadic(0, 0), Dyadic(0, 0), Dyadic(0, 0), Dyadic(0, 0)
    ).to_json()
    bad_errors: list[object] = [
        {},
        {"norms": good_norms, "rel_fro": [0.5, 0.5], "numel": 4, "method_class": "closed_form"},
        {
            "norms": good_norms,
            "rel_fro": [0.6, 0.5],  # lo > hi
            "numel": 4,
            "method_class": "closed_form",
            "compute_dtype": None,
        },
        {
            "norms": good_norms,
            "rel_fro": [float("nan"), 0.5],
            "numel": 4,
            "method_class": "closed_form",
            "compute_dtype": None,
        },
        {
            "norms": good_norms,
            "rel_fro": [-0.0, 0.5],
            "numel": 4,
            "method_class": "closed_form",
            "compute_dtype": None,
        },
        {
            "norms": good_norms,
            "rel_fro": [0, 1],  # ints instead of floats
            "numel": 4,
            "method_class": "closed_form",
            "compute_dtype": None,
        },
        {
            "norms": zero_norms,
            "rel_fro": [0.1, 0.1],  # zero fro_sq with nonzero rel_fro
            "numel": 4,
            "method_class": "closed_form",
            "compute_dtype": None,
        },
        {
            "norms": good_norms,
            "rel_fro": [0.5, 0.5],
            "numel": True,
            "method_class": "closed_form",
            "compute_dtype": None,
        },
        {
            "norms": good_norms,
            "rel_fro": [0.5, 0.5],
            "numel": 4,
            "method_class": "magic",
            "compute_dtype": None,
        },
    ]
    for payload in bad_errors:
        with pytest.raises(CanonicalFormError):
            ExactError.from_json(payload)


def test_eval_budget_enforced() -> None:
    """EvalBudget checks static _cost() and refuses before evaluating."""
    w = torch.randn(32, 64, dtype=torch.float32)
    src = imported(w, "donor:w")
    fmt_q = Int8Group(group=32, scale_dtype="float16")
    packed_q = pack(fmt_q, w)
    fmt_lr = LowRank(rank=4, factor_dtype="float16")
    packed_lr = pack(fmt_lr, w)

    nodes = [
        QuantRTN(src, fmt_q),
        Dequant(imported(packed_q["q"], "q"), imported(packed_q["scale"], "s"), fmt_q),
        LowRankConstruction(imported(packed_lr["u"], "u"), imported(packed_lr["v"], "v")),
    ]
    for node in nodes:
        rec = Recipe.of(node, why="budget test", author="tester")
        # Default budget passes.
        out = rec.materialize()
        assert out.shape == (32, 64)
        # Tiny peak_bytes budget raises BudgetError before evaluation.
        with pytest.raises(BudgetError):
            rec.materialize(budget=EvalBudget(peak_bytes=16))


def test_packed_tensors_immutability_and_torch_dtype_normalization() -> None:
    """PackedTensors clones on ingress/egress and torch.dtype inputs normalize cleanly."""
    t = torch.tensor([1.0, 2.0], dtype=torch.float32)
    pt = PackedTensors({"weight": t})
    t[0] = 999.0
    assert pt["weight"][0].item() == 1.0
    got = pt["weight"]
    got[0] = -999.0
    assert pt["weight"][0].item() == 1.0
    assert pt.specs == {"weight": TensorSpec((2,), torch.float32)}
    with pytest.raises(TypeError):
        pt["weight"] = t  # type: ignore[index]

    # torch.dtype constructor arguments normalize to canonical strings.
    assert Cast(torch.float16, compute_dtype=torch.bfloat16) == Cast(  # type: ignore[arg-type]
        "float16", compute_dtype="bfloat16"
    )
    assert Int8Group(64, scale_dtype=torch.float16, compute_dtype=torch.float32) == Int8Group(  # type: ignore[arg-type]
        64, scale_dtype="float16", compute_dtype="float32"
    )
    assert LowRank(4, factor_dtype=torch.bfloat16, compute_dtype=torch.float16) == LowRank(  # type: ignore[arg-type]
        4, factor_dtype="bfloat16", compute_dtype="float16"
    )
    assert "quant_rtn" in registered_kinds()
    assert "dequant" in registered_kinds()
    assert "low_rank" in registered_kinds()


# --------------------------------------------------------------------------------------
# 5. Adversarial & mathematical regression tests (Fix Round 1)


def test_lowrank_overflow_and_linalg_error_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding 1: pack(LowRank, w) never emits inf/nan factors and wraps LinAlgError."""
    from arah.compress.formats import _cast_exact_compress

    # Direct guard inside _cast_exact_compress on non-finite float64 inputs.
    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(CompressionError) as ei:
            _cast_exact_compress(torch.tensor([bad], dtype=torch.float64), torch.float16, "probe")
        assert ei.value.code == "compress.overflow"

    # Large finite float64 matrices where SVD singular values overflow float64 or factor_dtype.
    for w in (
        torch.full((2, 2), 1e308, dtype=torch.float64),
        torch.tensor([[1e308, 1e308], [0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[1e200, 0.0], [0.0, 1e200]], dtype=torch.float64),
    ):
        for fd in ("float16", "bfloat16"):
            with pytest.raises(CompressionError) as ei:
                pack(LowRank(rank=1, factor_dtype=fd), w)  # type: ignore[arg-type]
            assert ei.value.code == "compress.overflow"

    # torch.linalg.svd raising LinAlgError (RuntimeError subclass) is wrapped as compress.svd.
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise torch._C._LinAlgError("synthetic LAPACK gesdd failure")

    monkeypatch.setattr(torch.linalg, "svd", _boom)
    with pytest.raises(CompressionError) as ei_svd:
        pack(LowRank(rank=1), torch.eye(2, dtype=torch.float32))
    assert ei_svd.value.code == "compress.svd"


def test_half_step_violations_asym_int4_exact_split() -> None:
    """Finding 2: half_step_violations keeps the exact TwoSum lo term for asym Int4Group."""
    fmt = Int4Group(group=32, sym=False, scale_dtype="float32", compute_dtype=None)

    # PoC 1: zp=2**60, scale=2**-30, q=3|(5<<4) -> 10x violation with exact Dyadic(5, -30).
    zp_t = torch.tensor([[2.0**60]], dtype=torch.float32)
    sc_t = torch.tensor([[2.0**-30]], dtype=torch.float32)
    q_t = torch.tensor([[3 | (5 << 4)]], dtype=torch.uint8)
    packed = PackedTensors({"q": q_t, "scale": sc_t, "zero_point": zp_t})
    ref = torch.tensor([[2.0**60, 2.0**60]], dtype=torch.float32)
    viols = half_step_violations(ref, fmt, packed)
    assert len(viols) == 1
    assert viols[0].index == (0, 0)
    assert viols[0].max_err == Dyadic(5, -30)
    assert viols[0].half_step == Dyadic(1, -31)
    assert viols[0].subnormal_scale is False
    assert viols[0].max_err == exact_error(ref, fmt, packed).norms.max_abs

    # PoC 2: freshly packed float64 tensor whose zp + q*scale needs hi+lo split.
    w = torch.tensor([[2.0**30 + 2.0**-22, 2.0**30 + 2.0 * 2.0**-22]], dtype=torch.float64)
    p2 = pack(fmt, w)
    e2 = exact_error(w, fmt, p2)
    v2 = half_step_violations(w, fmt, p2)
    assert len(v2) == 1
    assert v2[0].max_err == e2.norms.max_abs
    assert v2[0].max_err > v2[0].half_step


def test_tampered_quant_packed_blobs_rejected() -> None:
    """Finding 3: reject odd-length padding nibbles, symmetric -128/-8, and -0.0 scales."""
    # 1. Odd-length Int4Group with non-zero padding high nibble.
    for sym in (True, False):
        fmt4 = Int4Group(group=32, sym=sym, scale_dtype="float16")
        blobs: dict[str, torch.Tensor] = {
            "q": torch.tensor([[0x00, 0x10]], dtype=torch.uint8),  # d=3 -> hi nibble of byte 1 = 1
            "scale": torch.tensor([[1.0]], dtype=torch.float16),
        }
        if not sym:
            blobs["zero_point"] = torch.tensor([[0.0]], dtype=torch.float16)
        p_pad = PackedTensors(blobs)
        ref = torch.zeros(1, 3, dtype=torch.float32)
        spec = TensorSpec((1, 3), torch.float32)
        with pytest.raises(CompressionError) as ei:
            unpack(fmt4, p_pad, spec)
        assert ei.value.code == "compress.packed"
        with pytest.raises(CompressionError) as ei:
            exact_error(ref, fmt4, p_pad)
        assert ei.value.code == "compress.packed"
        with pytest.raises(CompressionError) as ei:
            half_step_violations(ref, fmt4, p_pad)
        assert ei.value.code == "compress.packed"
        deq = Dequant(
            imported(blobs["q"], "q"),
            imported(blobs["scale"], "s"),
            fmt4,
            None if sym else imported(blobs["zero_point"], "zp"),
            target_shape=(1, 3),
        )
        with pytest.raises(CompressionError) as ei:
            deq.evaluate((1, 3))
        assert ei.value.code == "compress.packed"

    # 2. Out-of-range symmetric quantized values: -128 for Int8Channel/Int8Group, 0x8 for Int4 sym.
    p_i8_ch = PackedTensors(
        {
            "q": torch.tensor([[0, -128, 1, 2]], dtype=torch.int8),
            "scale": torch.tensor([1.0], dtype=torch.float16),
        }
    )
    with pytest.raises(CompressionError) as ei:
        unpack(Int8Channel(), p_i8_ch, TensorSpec((1, 4), torch.float32))
    assert ei.value.code == "compress.packed"

    p_i8_grp = PackedTensors(
        {
            "q": torch.tensor([[0, -128, 1, 2]], dtype=torch.int8),
            "scale": torch.tensor([[1.0]], dtype=torch.float16),
        }
    )
    with pytest.raises(CompressionError) as ei:
        unpack(Int8Group(group=32), p_i8_grp, TensorSpec((1, 4), torch.float32))
    assert ei.value.code == "compress.packed"

    for bad_byte, d in ((0x08, 1), (0x08, 2), (0x80, 2)):
        p_i4_sym = PackedTensors(
            {
                "q": torch.tensor([[bad_byte]], dtype=torch.uint8),
                "scale": torch.tensor([[1.0]], dtype=torch.float16),
            }
        )
        with pytest.raises(CompressionError) as ei:
            unpack(Int4Group(group=32, sym=True), p_i4_sym, TensorSpec((1, d), torch.float32))
        assert ei.value.code == "compress.packed"

    # Asymmetric Int4Group still allows unsigned nibble 8 (0x08 / 0x80).
    p_i4_asym_ok = PackedTensors(
        {
            "q": torch.tensor([[0x88]], dtype=torch.uint8),
            "scale": torch.tensor([[1.0]], dtype=torch.float16),
            "zero_point": torch.tensor([[-0.0]], dtype=torch.float16),
        }
    )
    out_asym = unpack(
        Int4Group(group=32, sym=False), p_i4_asym_ok, TensorSpec((1, 2), torch.float32)
    )
    assert out_asym.tolist() == [[8.0, 8.0]]

    # 3. Negative zero -0.0 and negative scales rejected with compress.packed.
    for bad_scale in (-0.0, -1.0):
        s_ch = torch.tensor([bad_scale], dtype=torch.float16)
        p_s_ch = PackedTensors({"q": torch.zeros(1, 4, dtype=torch.int8), "scale": s_ch})
        with pytest.raises(CompressionError) as ei:
            unpack(Int8Channel(), p_s_ch, TensorSpec((1, 4), torch.float32))
        assert ei.value.code == "compress.packed"

        s_grp = torch.tensor([[bad_scale]], dtype=torch.float32)
        p_s_grp = PackedTensors({"q": torch.zeros(1, 4, dtype=torch.int8), "scale": s_grp})
        with pytest.raises(CompressionError) as ei:
            unpack(
                Int8Group(group=32, scale_dtype="float32"),
                p_s_grp,
                TensorSpec((1, 4), torch.float32),
            )
        assert ei.value.code == "compress.packed"

        p_s_i4 = PackedTensors({"q": torch.zeros(1, 2, dtype=torch.uint8), "scale": s_grp})
        with pytest.raises(CompressionError) as ei:
            unpack(
                Int4Group(group=32, sym=True, scale_dtype="float32"),
                p_s_i4,
                TensorSpec((1, 4), torch.float32),
            )
        assert ei.value.code == "compress.packed"


def test_round_expansion_nearest_and_sticky_headroom_and_f64_max() -> None:
    """Finding 4: 23-term lower-midpoint PoC, |top| == F64_MAX, and subnormal/zero top."""
    from arah.compress.formats import _round_expansion_nearest_and_sticky

    # 23-term PoC: rest_abs underestimates true sum(|rest|) across 20 absorbed terms,
    # pushing 1.0 + sum(rest) strictly below the lower midpoint 1.0 - 0.25*ulp(1.0).
    t0 = torch.tensor([-(2.0**-56)], dtype=torch.float64)
    absorbed = [torch.tensor([-(2.0**-110)], dtype=torch.float64) for _ in range(20)]
    t21 = torch.tensor([-(3.0 * 2.0**-56 - 2.0**-107)], dtype=torch.float64)
    top = torch.tensor([1.0], dtype=torch.float64)
    exp23 = [t0, *absorbed, t21, top]
    assert len(exp23) == 23
    hi, sticky = _round_expansion_nearest_and_sticky(exp23)
    assert hi.item() == math.nextafter(1.0, 0.0)
    assert sticky.item() == 1.0

    # |top| == F64_MAX where nextafter(|top|, +inf) hits +inf (non-finite ulp_est).
    fmax = sys.float_info.max
    ulp_fmax = fmax - math.nextafter(fmax, 0.0)
    hi_ov, sticky_ov = _round_expansion_nearest_and_sticky(
        [torch.tensor([ulp_fmax], dtype=torch.float64), torch.tensor([fmax], dtype=torch.float64)]
    )
    assert hi_ov.item() == math.inf
    assert sticky_ov.item() == 0.0

    hi_neg_ov, sticky_neg_ov = _round_expansion_nearest_and_sticky(
        [
            torch.tensor([-ulp_fmax], dtype=torch.float64),
            torch.tensor([-fmax], dtype=torch.float64),
        ]
    )
    assert hi_neg_ov.item() == -math.inf
    assert sticky_neg_ov.item() == 0.0

    # Tie at F64_MAX - 0.5*ulp(F64_MAX) rounds to even neighbour nextafter(F64_MAX, 0.0).
    hi_tie, sticky_tie = _round_expansion_nearest_and_sticky(
        [
            torch.tensor([-0.5 * ulp_fmax], dtype=torch.float64),
            torch.tensor([fmax], dtype=torch.float64),
        ]
    )
    assert hi_tie.item() == math.nextafter(fmax, 0.0)
    assert sticky_tie.item() == 1.0

    # Subnormal top and zero top fall back cleanly to exact Dyadic.
    sub = math.nextafter(0.0, 1.0)  # 2^-1074
    hi_sub, sticky_sub = _round_expansion_nearest_and_sticky(
        [torch.tensor([sub], dtype=torch.float64), torch.tensor([sub], dtype=torch.float64)]
    )
    assert hi_sub.item() == 2.0 * sub
    assert sticky_sub.item() == 0.0

    hi_zero, sticky_zero = _round_expansion_nearest_and_sticky(
        [
            torch.tensor([sub], dtype=torch.float64),
            torch.tensor([sub], dtype=torch.float64),
            torch.tensor([0.0], dtype=torch.float64),
        ]
    )
    assert hi_zero.item() == 2.0 * sub
    assert sticky_zero.item() == 0.0


def test_keep_non_floating_point_consistency() -> None:
    """Finding 5: Keep(compute_dtype=None) preserves int/bool buffers; compute_dtype refuses."""
    # Exact int64 buffer (including values > 2^53 that float64 cannot represent!) and bool mask.
    int_buf = torch.tensor([(1 << 60) + 7, 0, -42], dtype=torch.int64)
    bool_buf = torch.tensor([[True, False], [False, True]], dtype=torch.bool)

    for buf in (int_buf, bool_buf):
        spec = TensorSpec(tuple(buf.shape), buf.dtype)
        fmt = Keep(compute_dtype=None)
        p = pack(fmt, buf)
        assert bytes_of(fmt, spec) == p.nbytes
        unpacked = unpack(fmt, p, spec)
        assert unpacked.dtype == buf.dtype
        assert torch.equal(unpacked, buf)
        err = exact_error(buf, fmt, p)
        assert err.norms.fro_sq == 0
        assert err.norms.max_abs == 0
        assert err.rel_fro == (0.0, 0.0)
        assert err.numel == buf.numel()
        assert err.compute_dtype is None

    # Tampered int64 buffer fails exact_error with compress.packed.
    tampered = PackedTensors({"weight": int_buf + 1})
    with pytest.raises(CompressionError) as ei:
        exact_error(int_buf, Keep(), tampered)
    assert ei.value.code == "compress.packed"

    # Keep(compute_dtype=...) refuses non-floating-point tensors across all 4 entry points.
    spec_i64 = TensorSpec(tuple(int_buf.shape), torch.int64)
    p_i64 = PackedTensors({"weight": int_buf})
    for cd in ("float16", "float64"):
        fmt_cd = Keep(compute_dtype=cd)  # type: ignore[arg-type]
        with pytest.raises(CompressionError) as ei:
            bytes_of(fmt_cd, spec_i64)
        assert ei.value.code == "compress.input"
        with pytest.raises(CompressionError) as ei:
            pack(fmt_cd, int_buf)
        assert ei.value.code == "compress.input"
        with pytest.raises(CompressionError) as ei:
            unpack(fmt_cd, p_i64, spec_i64)
        assert ei.value.code == "compress.input"
        with pytest.raises(CompressionError) as ei:
            exact_error(int_buf, fmt_cd, p_i64)
        assert ei.value.code == "compress.input"

    # Complex tensors refused consistently across bytes_of, pack, unpack, exact_error.
    c64 = torch.tensor([1.0 + 2.0j], dtype=torch.complex64)
    spec_c = TensorSpec((1,), torch.complex64)
    p_c = PackedTensors({"weight": c64})
    for fn in (
        lambda: bytes_of(Keep(), spec_c),
        lambda: pack(Keep(), c64),
        lambda: unpack(Keep(), p_c, spec_c),
        lambda: exact_error(c64, Keep(), p_c),
    ):
        with pytest.raises(CompressionError) as ei:
            fn()
        assert ei.value.code == "compress.input"


def test_lowrank_rank_exceeds_min_dim_consistent() -> None:
    """Finding 6: LowRank rank > min(m, n) refused with compress.format everywhere."""
    fmt = LowRank(rank=3, factor_dtype="float16")
    w = torch.randn(2, 4, dtype=torch.float32)
    spec = TensorSpec((2, 4), torch.float32)
    p = PackedTensors(
        {
            "u": torch.zeros(2, 3, dtype=torch.float16),
            "v": torch.zeros(3, 4, dtype=torch.float16),
        }
    )
    for fn in (
        lambda: bytes_of(fmt, spec),
        lambda: pack(fmt, w),
        lambda: unpack(fmt, p, spec),
        lambda: exact_error(w, fmt, p),
    ):
        with pytest.raises(CompressionError) as ei:
            fn()
        assert ei.value.code == "compress.format"
