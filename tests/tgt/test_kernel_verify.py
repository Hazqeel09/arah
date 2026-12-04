"""Comprehensive tests for ``arah.tgt.kernel_verify``.

Covers:
1. Parametric floating-point format algebra and kernel numeric certification
   (all 10 built-in formats, Higham gamma composition, E8M0 scale upcast partitions,
   softmax-scale underflow, masked-tile NaN risk, and exact fp32(log2(e)) error bounds).
2. Symbolic 32-bit / 64-bit index-arithmetic overflow, ceil_div/tile-loop wrap,
   launch-grid bounds, and zero-extent / divide-by-zero disproofs.
3. Exact tile memory-footprint, vector alignment, vector tail overrun, stride legality,
   and grouped-GEMM cross-group write-write disjointness verification.
4. Formal pipeline synchronization, DRF, DLF, async-proxy fence, TMEM/bulk waits,
   commit discipline, mbarrier init/tx, cluster barrier nesting, wait-for cycles,
   and uninitialized scratchpad read detection.
5. Unified ``ArchSpec`` -> kernel readiness bridge across BERT, MLA+SwiGLU+RMSNorm,
   and MoE+retrieval DAGs.
6. Strict JSON canonicality, deterministic SHA-256 digests, and isolated off-POSIX /
   zero-eager-torch execution.
"""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from arah.arch import (
    ArchSpec,
    BlockSpec,
    ModalitySpec,
    make_bert_encoder_spec,
    propose_better_bert_spec,
)
from arah.claim.two_layer import double_rounding_bound, higham_gamma
from arah.errors import TargetError
from arah.tgt.kernel_verify import (
    FORMAT_SPECS,
    ArchKernelReadinessReport,
    FloatFormatSpec,
    IndexRange,
    KernelGeometrySpec,
    TileAction,
    TileMemorySpec,
    audit_arch_kernel_readiness,
    certify_index_arithmetic,
    certify_kernel_numerics,
    certify_tile_memory_footprint,
    resolve_float_format,
    verify_pipeline_drf_dlf,
)
from arah.tgt.profile import get_target_preset


def _assert_strict_json(payload: dict[str, Any]) -> None:
    text = json.dumps(payload, allow_nan=False)
    decoded = json.loads(text)
    assert isinstance(decoded, dict)

    def _check_no_neg_zero(obj: Any) -> None:
        if isinstance(obj, float):
            assert math.isfinite(obj)
            assert not math.copysign(1.0, obj) < 0.0 or obj != 0.0
        elif isinstance(obj, dict):
            for v in obj.values():
                _check_no_neg_zero(v)
        elif isinstance(obj, list):
            for v in obj:
                _check_no_neg_zero(v)

    _check_no_neg_zero(decoded)


# --------------------------------------------------------------------------- Engine 1 Tests


class TestFloatFormatAlgebraAndNumerics:
    def test_all_ten_builtin_formats_exact_constants(self) -> None:
        expected_names = {
            "fp64",
            "fp32",
            "tf32",
            "fp16",
            "bf16",
            "fp8_e4m3fn",
            "fp8_e4m3fnuz",
            "fp8_e5m2",
            "fp4_e2m1",
            "e8m0",
        }
        assert set(FORMAT_SPECS) == expected_names

        # Exact max_finite_exact, min_normal_exact, min_subnormal_exact, unit_roundoff, bit widths
        fp64 = FORMAT_SPECS["fp64"]
        assert fp64.total_bits == 64
        assert fp64.precision_bits == 53
        assert fp64.unit_roundoff == Fraction(1, 1 << 53)
        assert fp64.min_normal_exp == -1022
        assert fp64.max_finite_exp == 1023
        assert fp64.max_finite_exact == Fraction((1 << 53) - 1, 1) * Fraction(1 << (1023 - 52), 1)
        assert fp64.max_finite_float == sys.float_info.max
        assert fp64.min_subnormal_exact == Fraction(1, 1 << 1074)

        fp32 = FORMAT_SPECS["fp32"]
        assert fp32.total_bits == 32
        assert fp32.precision_bits == 24
        assert fp32.unit_roundoff == Fraction(1, 1 << 24)
        assert fp32.min_normal_exact == Fraction(1, 1 << 126)
        assert fp32.min_subnormal_exact == Fraction(1, 1 << 149)
        assert fp32.max_finite_exact == Fraction((1 << 24) - 1, 1) * Fraction(1 << 104, 1)

        tf32 = FORMAT_SPECS["tf32"]
        assert tf32.total_bits == 19
        assert tf32.storage_bytes == 4
        assert tf32.precision_bits == 11
        assert tf32.unit_roundoff == Fraction(1, 1 << 11)
        assert tf32.min_normal_exact == Fraction(1, 1 << 126)
        assert tf32.max_finite_exact == Fraction(2047 << 117, 1)

        fp16 = FORMAT_SPECS["fp16"]
        assert fp16.total_bits == 16
        assert fp16.unit_roundoff == Fraction(1, 1 << 11)
        assert fp16.min_normal_exact == Fraction(1, 1 << 14)
        assert fp16.min_subnormal_exact == Fraction(1, 1 << 24)
        assert fp16.max_finite_exact == Fraction(65504, 1)
        assert fp16.max_finite_float == 65504.0

        bf16 = FORMAT_SPECS["bf16"]
        assert bf16.total_bits == 16
        assert bf16.unit_roundoff == Fraction(1, 1 << 8)
        assert bf16.min_normal_exact == Fraction(1, 1 << 126)
        assert bf16.min_subnormal_exact == Fraction(1, 1 << 133)
        assert bf16.max_finite_exact == Fraction(255 << 120, 1)

        e4m3fn = FORMAT_SPECS["fp8_e4m3fn"]
        assert e4m3fn.total_bits == 8
        assert e4m3fn.precision_bits == 4
        assert e4m3fn.unit_roundoff == Fraction(1, 16)
        assert e4m3fn.min_normal_exact == Fraction(1, 64)
        assert e4m3fn.min_subnormal_exact == Fraction(1, 512)
        assert e4m3fn.max_finite_exact == Fraction(448, 1)
        assert e4m3fn.max_finite_float == 448.0

        e4m3fnuz = FORMAT_SPECS["fp8_e4m3fnuz"]
        assert e4m3fnuz.total_bits == 8
        assert e4m3fnuz.unit_roundoff == Fraction(1, 16)
        assert e4m3fnuz.min_normal_exact == Fraction(1, 128)
        assert e4m3fnuz.min_subnormal_exact == Fraction(1, 1024)
        assert e4m3fnuz.max_finite_exact == Fraction(240, 1)
        assert e4m3fnuz.max_finite_float == 240.0

        e5m2 = FORMAT_SPECS["fp8_e5m2"]
        assert e5m2.total_bits == 8
        assert e5m2.unit_roundoff == Fraction(1, 8)
        assert e5m2.min_normal_exact == Fraction(1, 1 << 14)
        assert e5m2.min_subnormal_exact == Fraction(1, 1 << 16)
        assert e5m2.max_finite_exact == Fraction(57344, 1)
        assert e5m2.max_finite_float == 57344.0

        fp4 = FORMAT_SPECS["fp4_e2m1"]
        assert fp4.total_bits == 4
        assert fp4.precision_bits == 2
        assert fp4.unit_roundoff == Fraction(1, 4)
        assert fp4.min_normal_exact == Fraction(1, 1)
        assert fp4.min_subnormal_exact == Fraction(1, 2)
        assert fp4.max_finite_exact == Fraction(6, 1)
        assert fp4.max_finite_float == 6.0

        e8m0 = FORMAT_SPECS["e8m0"]
        assert e8m0.total_bits == 8
        assert e8m0.has_sign is False
        assert e8m0.precision_bits == 1
        assert e8m0.min_normal_exp == -127
        assert e8m0.max_finite_exp == 127
        assert e8m0.min_normal_exact == Fraction(1, 1 << 127)
        assert e8m0.min_subnormal_exact == Fraction(1, 1 << 127)
        assert e8m0.max_finite_exact == Fraction(1 << 127, 1)

        for spec in FORMAT_SPECS.values():
            _assert_strict_json(spec.to_json())

    def test_custom_format_exceeding_float64_has_none_max_float(self) -> None:
        fp128 = FloatFormatSpec("fp128", 15, 112, 16383, "ieee", True)
        assert fp128.total_bits == 128
        assert fp128.max_finite_exp == 16383
        assert fp128.max_finite_float is None
        _assert_strict_json(fp128.to_json())

    def test_format_validation_errors(self) -> None:
        with pytest.raises(TargetError, match="mbits == 0"):
            FloatFormatSpec("bad_scale", 8, 2, 127, "scale_only", False)
        with pytest.raises(TargetError, match="has_sign == False"):
            FloatFormatSpec("bad_scale_sign", 8, 0, 127, "scale_only", True)
        with pytest.raises(TargetError, match="has_sign == True"):
            FloatFormatSpec("bad_fnuz", 4, 3, 8, "fnuz", False)
        with pytest.raises(TargetError, match="unknown"):
            resolve_float_format("not_a_real_dtype")

    def test_e8m0_upcast_to_fp16_exact_partition_and_witnesses(self) -> None:
        cert = certify_kernel_numerics(
            input_format="fp4_e2m1",
            accum_format="fp32",
            output_format="fp16",
            inner_dim_k=128,
            tile_k=32,
            operand_max_abs=1.0,
            scale_format="e8m0",
            scale_code_range=(0, 254),
        )
        assert cert.all_safe is False
        audit = cert.scale_upcast_audit
        assert audit is not None
        assert audit.all_safe is False
        assert audit.safe_normal_code_range == (113, 142)
        assert audit.subnormal_code_range == (103, 112)
        assert audit.underflow_code_range == (0, 102)
        assert audit.overflow_code_range == (143, 254)
        assert audit.e_underflow_witness == 102
        assert audit.e_overflow_witness == 143
        assert audit.has_subnormal_ftz_risk is True

        rule_ids = {v.rule_id for v in cert.violations}
        assert "numerics.scale_upcast_overflow" in rule_ids
        assert "numerics.scale_upcast_underflow_zero" in rule_ids
        _assert_strict_json(cert.to_json())

        # Restricting e8m0 codes strictly to [113, 142] certifies completely safe for fp16
        safe_cert = certify_kernel_numerics(
            input_format="fp4_e2m1",
            accum_format="fp32",
            output_format="fp16",
            inner_dim_k=128,
            tile_k=32,
            operand_max_abs=1.0,
            scale_format="e8m0",
            scale_code_range=(113, 142),
        )
        assert safe_cert.all_safe is True
        assert safe_cert.scale_upcast_audit is not None
        assert safe_cert.scale_upcast_audit.safe_normal_code_range == (113, 142)
        assert safe_cert.scale_upcast_audit.subnormal_code_range is None
        assert safe_cert.scale_upcast_audit.underflow_code_range is None
        assert safe_cert.scale_upcast_audit.overflow_code_range is None

    def test_e8m0_upcast_to_bf16_fp32_and_nan_code_detection(self) -> None:
        bf16_cert = certify_kernel_numerics(
            input_format="fp8_e4m3fn",
            accum_format="fp32",
            output_format="bf16",
            inner_dim_k=256,
            tile_k=64,
            operand_max_abs=1.0,
            scale_format="e8m0",
            scale_code_range=(0, 254),
        )
        assert bf16_cert.all_safe is True
        assert bf16_cert.scale_upcast_audit is not None
        assert bf16_cert.scale_upcast_audit.safe_normal_code_range == (1, 254)
        assert bf16_cert.scale_upcast_audit.subnormal_code_range == (0, 0)
        assert bf16_cert.scale_upcast_audit.underflow_code_range is None
        assert bf16_cert.scale_upcast_audit.overflow_code_range is None

        nan_cert = certify_kernel_numerics(
            input_format="fp8_e4m3fn",
            accum_format="fp32",
            output_format="fp32",
            inner_dim_k=256,
            scale_format="e8m0",
            scale_code_range=(0, 255),
        )
        assert nan_cert.all_safe is False
        assert nan_cert.scale_upcast_audit is not None
        assert nan_cert.scale_upcast_audit.nan_code == 255
        assert nan_cert.scale_upcast_audit.nan_code_in_range is True
        assert any(v.rule_id == "numerics.scale_nan_code" for v in nan_cert.violations)

    @pytest.mark.parametrize(
        "target_name",
        [
            "fp64",
            "fp32",
            "tf32",
            "fp16",
            "bf16",
            "fp8_e4m3fn",
            "fp8_e4m3fnuz",
            "fp8_e5m2",
            "fp4_e2m1",
        ],
    )
    def test_e8m0_exhaustive_all_255_codes_match_exact_rational_oracle(
        self, target_name: str
    ) -> None:
        cert = certify_kernel_numerics(
            input_format="fp4_e2m1",
            accum_format="fp32",
            output_format=target_name,
            inner_dim_k=1,
            operand_max_abs=1.0,
            scale_format="e8m0",
            scale_code_range=(0, 254),
        )
        audit = cert.scale_upcast_audit
        assert audit is not None
        tgt = FORMAT_SPECS[target_name]

        expected_under: list[int] = []
        expected_sub: list[int] = []
        expected_norm: list[int] = []
        expected_over: list[int] = []
        for code in range(255):
            exp = code - 127
            val = Fraction(1 << exp, 1) if exp >= 0 else Fraction(1, 1 << (-exp))
            if val < tgt.min_subnormal_exact:
                expected_under.append(code)
            elif val < tgt.min_normal_exact:
                expected_sub.append(code)
            elif val <= tgt.max_finite_exact:
                expected_norm.append(code)
            else:
                expected_over.append(code)

        def _as_range(items: list[int]) -> tuple[int, int] | None:
            return None if not items else (items[0], items[-1])

        assert audit.underflow_code_range == _as_range(expected_under)
        assert audit.subnormal_code_range == _as_range(expected_sub)
        assert audit.safe_normal_code_range == _as_range(expected_norm)
        assert audit.overflow_code_range == _as_range(expected_over)
        assert audit.e_underflow_witness == (None if not expected_under else expected_under[-1])
        assert audit.e_overflow_witness == (None if not expected_over else expected_over[0])

    def test_softmax_scale_underflow_nonpositive_and_masked_first_tile_nan(self) -> None:
        # 1e-40 drops below fp32 min_normal / log2(e) ~= 8.15e-39 -> NaN hazard on masked keys
        under = certify_kernel_numerics(
            input_format="bf16",
            accum_format="fp32",
            inner_dim_k=128,
            softmax_scale=1e-40,
        )
        assert under.all_safe is False
        assert under.softmax_scale_safe is False
        assert under.softmax_scale_safe_floor is not None
        assert 8.1e-39 < under.softmax_scale_safe_floor < 8.2e-39
        assert any(v.rule_id == "numerics.softmax_scale_underflow" for v in under.violations)

        nonpos = certify_kernel_numerics(
            input_format="bf16",
            accum_format="fp32",
            inner_dim_k=128,
            softmax_scale=0.0,
        )
        assert nonpos.all_safe is False
        assert nonpos.softmax_scale_safe is False
        assert any(v.rule_id == "numerics.softmax_scale_nonpositive" for v in nonpos.violations)

        masked = certify_kernel_numerics(
            input_format="bf16",
            accum_format="fp32",
            inner_dim_k=128,
            softmax_scale=1.0 / math.sqrt(128),
            allow_all_masked_first_tile=True,
        )
        assert masked.all_safe is False
        assert masked.softmax_scale_safe is True
        assert masked.all_masked_first_tile_nan_risk is True
        assert any(v.rule_id == "numerics.all_masked_first_tile_nan" for v in masked.violations)

    def test_fast_exp2_log2e_constant_exact_error_bound(self) -> None:
        cert = certify_kernel_numerics(
            input_format="bf16",
            accum_format="fp32",
            inner_dim_k=128,
            softmax_scale=1.0 / math.sqrt(128),
            uses_fast_exp2_log2e=True,
        )
        assert cert.all_safe is True
        assert cert.fast_exp2_log2e_hex == "0x3FB8AA3B"
        assert cert.fast_exp2_log2e_exact == "12102203/8388608"
        assert cert.fast_exp2_log2e_rel_error_bound is not None
        assert 0.0 < cert.fast_exp2_log2e_rel_error_bound < 1.5e-8
        # Verify independently against 50-digit mpmath exact ln(2)
        import mpmath as mp

        with mp.workdps(50):
            true_rel_err = float(abs((mp.mpf(12102203) / mp.mpf(1 << 23)) * mp.log(2) - mp.mpf(1)))
        assert cert.fast_exp2_log2e_rel_error_bound >= true_rel_err
        assert cert.fast_exp2_log2e_rel_error_bound - true_rel_err < 1e-22
        _assert_strict_json(cert.to_json())

    def test_input_product_output_and_softmax_overflow_detection(self) -> None:
        in_ov = certify_kernel_numerics(
            input_format="fp4_e2m1",
            accum_format="fp32",
            inner_dim_k=16,
            operand_max_abs=10.0,
        )
        assert in_ov.all_safe is False
        assert in_ov.overflow_safe is False
        assert any(v.rule_id == "numerics.input_overflow" for v in in_ov.violations)

        out_ov = certify_kernel_numerics(
            input_format="fp8_e4m3fn",
            accum_format="fp32",
            output_format="fp8_e4m3fn",
            inner_dim_k=1024,
            operand_max_abs=1.0,
        )
        assert out_ov.all_safe is False
        assert out_ov.overflow_safe is False
        assert any(v.rule_id == "numerics.output_overflow" for v in out_ov.violations)

        sm_ov = certify_kernel_numerics(
            input_format="fp16",
            accum_format="fp16",
            inner_dim_k=16,
            operand_max_abs=1.0,
            softmax_scale=60000.0,
        )
        assert sm_ov.all_safe is False
        assert sm_ov.softmax_scale_safe is False
        assert any(v.rule_id == "numerics.softmax_scale_overflow" for v in sm_ov.violations)

    def test_tiled_gemm_higham_gamma_composition_and_overflow_detection(self) -> None:
        tiled = certify_kernel_numerics(
            input_format="bf16",
            accum_format="fp32",
            output_format="bf16",
            inner_dim_k=4096,
            tile_k=64,
            operand_max_abs=1.5,
        )
        assert tiled.all_safe is True
        assert tiled.num_tiles == 64
        # Exact bit-for-bit match against arah.claim.two_layer.higham_gamma
        u_fp32 = float(FORMAT_SPECS["fp32"].unit_roundoff)
        assert tiled.intra_tile_gamma == higham_gamma(64, u_fp32)
        assert tiled.inter_tile_gamma == higham_gamma(63, u_fp32)
        # Verify cast error is consistent with double_rounding_bound spacing geometry
        u_bf16 = float(FORMAT_SPECS["bf16"].unit_roundoff)
        assert tiled.output_cast_error == u_bf16
        assert double_rounding_bound(2.0 * u_bf16, 2.0 * u_fp32) > u_bf16

        untiled = certify_kernel_numerics(
            input_format="bf16",
            accum_format="fp32",
            output_format="bf16",
            inner_dim_k=4096,
            tile_k=4096,
            operand_max_abs=1.5,
        )
        assert tiled.accum_relative_error_bound is not None
        assert untiled.accum_relative_error_bound is not None
        # Tiled reduction depth (64 + 63 = 127) is strictly tighter than untiled (4096)
        assert tiled.accum_relative_error_bound < untiled.accum_relative_error_bound

        # fp16 accumulator overflow: 4096 * 5^2 = 102400 > 65504
        ov = certify_kernel_numerics(
            input_format="fp16",
            accum_format="fp16",
            inner_dim_k=4096,
            tile_k=64,
            operand_max_abs=5.0,
        )
        assert ov.all_safe is False
        assert ov.overflow_safe is False
        assert ov.worst_case_accum_magnitude_exact == "102400"
        assert any(v.rule_id == "numerics.accum_overflow" for v in ov.violations)

        # Higham gamma divergence when K * u_acc >= 1 (fp8_e4m3fn u = 1/16, tile_k = 16)
        div = certify_kernel_numerics(
            input_format="fp8_e4m3fn",
            accum_format="fp8_e4m3fn",
            inner_dim_k=16,
            tile_k=16,
            operand_max_abs=1.0,
        )
        assert div.all_safe is False
        assert div.gamma_diverged is True
        assert div.intra_tile_gamma is None
        assert any(v.rule_id == "numerics.gamma_divergent" for v in div.violations)
        _assert_strict_json(div.to_json())

    def test_negative_bias_softmax_floor_overflow_and_ebits_cap(self) -> None:
        neg_bias_fmt = FloatFormatSpec("custom_neg_bias", 8, 7, -2000, "ieee", True)
        cert = certify_kernel_numerics(
            input_format="bf16",
            accum_format=neg_bias_fmt,
            inner_dim_k=16,
            softmax_scale=1.0,
        )
        assert cert.all_safe is False
        assert cert.softmax_scale_safe is False
        assert cert.softmax_scale_safe_floor is None
        assert any(v.rule_id == "numerics.softmax_scale_underflow" for v in cert.violations)
        _assert_strict_json(cert.to_json())

        # fp256 (ebits=19) and custom ebits=20 materialize cleanly; ebits > 20 rejected
        fp256 = FloatFormatSpec("fp256", 19, 236, 262143, "ieee", True)
        assert fp256.max_finite_float is None
        _assert_strict_json(fp256.to_json())

        e20 = FloatFormatSpec("custom_e20", 20, 4, 524287, "ieee", True)
        assert e20.max_finite_float is None
        _assert_strict_json(e20.to_json())

        with pytest.raises(TargetError, match="<= 20") as exc_info:
            FloatFormatSpec("too_wide_exp", 21, 4, 0, "ieee", True)
        assert exc_info.value.code == "tgt.invalid"

    def test_scale_upcast_requires_scale_only_format(self) -> None:
        for bad_scale in ("fp8_e4m3fn", "fp16", "fp32"):
            with pytest.raises(TargetError, match="scale_only") as exc_info:
                certify_kernel_numerics(
                    input_format="fp4_e2m1",
                    accum_format="fp32",
                    output_format="fp16",
                    inner_dim_k=64,
                    scale_format=bad_scale,
                    scale_code_range=(0, 14),
                )
            assert exc_info.value.code == "tgt.invalid"

        e4m0 = FloatFormatSpec("e4m0", 4, 0, 7, "scale_only", False)
        ok = certify_kernel_numerics(
            input_format="fp4_e2m1",
            accum_format="fp32",
            output_format="fp16",
            inner_dim_k=64,
            scale_format=e4m0,
            scale_code_range=(0, 14),
        )
        assert ok.all_safe is True
        assert ok.scale_upcast_audit is not None
        assert ok.scale_upcast_audit.safe_normal_code_range == (0, 14)


# --------------------------------------------------------------------------- Engine 2 Tests


class TestIndexArithmeticDisprover:
    def test_paged_kv_total_keys_exact_int32_boundary(self) -> None:
        # 2^31 = 131072 * 16384 -> overflows signed int32 max (2^31 - 1)
        bad = KernelGeometrySpec(
            batch=1,
            heads=8,
            seqlen_q=128,
            seqlen_k=128,
            head_dim=64,
            page_size=16384,
            page_table_cols=IndexRange(1, 131072),
            index_bits=32,
        )
        cert_bad = certify_index_arithmetic(bad)
        assert cert_bad.all_safe is False
        assert cert_bad.recommended_index_bits == 64
        v_map = {v.rule_id: v for v in cert_bad.violations}
        assert "index.paged_kv_total_keys_overflow" in v_map
        pv = v_map["index.paged_kv_total_keys_overflow"]
        assert pv.computed_max == (1 << 31)
        assert pv.limit == (1 << 31) - 1
        assert pv.counterexample["page_table_cols"] * pv.counterexample["page_size"] > pv.limit

        # Just below boundary: 131071 * 16384 < 2^31 - 1 -> safe!
        good = KernelGeometrySpec(
            batch=1,
            heads=8,
            seqlen_q=128,
            seqlen_k=128,
            head_dim=64,
            page_size=16384,
            page_table_cols=IndexRange(1, 131071),
            index_bits=32,
        )
        assert certify_index_arithmetic(good).all_safe is True

    def test_ceil_div_and_tile_loop_non_terminating_wrap_exact_boundaries(self) -> None:
        int32_max = (1 << 31) - 1

        # Exact boundary for block_n = 64:
        # ceil_div(x, 64) = (x + 63) // 64 wraps at x = 2^31 - 63 (x + 63 = 2^31)
        # tile loop `for i in range(0, x, 64)` also wraps at x = 2^31 - 63!
        wrap_spec = KernelGeometrySpec(
            batch=1,
            heads=1,
            seqlen_q=128,
            seqlen_k=IndexRange(1, int32_max - 62),  # 2^31 - 63
            head_dim=1,
            block_n=64,
            index_bits=32,
        )
        cert_wrap = certify_index_arithmetic(wrap_spec)
        assert cert_wrap.all_safe is False
        v_map = {v.rule_id: v for v in cert_wrap.violations}
        assert "index.ceil_div_seqlen_k_wrap" in v_map
        assert "index.tile_loop_seqlen_k_wrap" in v_map
        assert v_map["index.tile_loop_seqlen_k_wrap"].counterexample["seqlen_k"] == (1 << 31) - 63

        # Exactly 1 below: x = 2^31 - 64 -> x + 63 = 2^31 - 1 <= int32_max, loop ends cleanly
        safe_spec = KernelGeometrySpec(
            batch=1,
            heads=1,
            seqlen_q=128,
            seqlen_k=IndexRange(1, (1 << 31) - 64),
            head_dim=1,
            block_n=64,
            index_bits=32,
        )
        cert_safe = certify_index_arithmetic(safe_spec)
        assert cert_safe.all_safe is True

        # Non-power-of-2 block_n = 100: int32_max // 100 * 100 = 2147483600; wraps at 2147483601
        non_pow2_wrap = KernelGeometrySpec(
            batch=1,
            heads=1,
            seqlen_q=128,
            seqlen_k=IndexRange(1, 2147483601),
            head_dim=1,
            block_n=100,
            index_bits=32,
        )
        cert_np2 = certify_index_arithmetic(non_pow2_wrap)
        v_np2 = {v.rule_id: v for v in cert_np2.violations}
        assert "index.tile_loop_seqlen_k_wrap" in v_np2
        assert v_np2["index.tile_loop_seqlen_k_wrap"].counterexample["seqlen_k"] == 2147483601

        non_pow2_ok = KernelGeometrySpec(
            batch=1,
            heads=1,
            seqlen_q=128,
            seqlen_k=IndexRange(1, 2147483600),
            head_dim=1,
            block_n=100,
            index_bits=32,
        )
        v_ok_ids = {v.rule_id for v in certify_index_arithmetic(non_pow2_ok).violations}
        assert "index.tile_loop_seqlen_k_wrap" not in v_ok_ids

    def test_batch_heads_seqlen_int32_wrap_vs_int64_safe_and_uint32_boundary(self) -> None:
        spec32 = KernelGeometrySpec(
            batch=IndexRange(1, 64),
            heads=32,
            seqlen_q=IndexRange(1, 131072),
            seqlen_k=IndexRange(1, 131072),
            head_dim=128,
            hidden_dim=4096,
            vocab_size=128256,
            num_experts=8,
            num_splits=IndexRange(2, 4),
            index_bits=32,
        )
        c32 = certify_index_arithmetic(spec32)
        assert c32.all_safe is False
        assert c32.recommended_index_bits == 64
        v_map = {v.rule_id: v for v in c32.violations}
        assert "index.attn_output_offset_overflow" in v_map
        assert "index.vocab_logit_offset_overflow" in v_map
        assert "index.moe_token_expert_hidden_overflow" in v_map
        assert "index.split_output_offset_overflow" in v_map
        # Check minimal counterexample: batch=4, heads=32, seqlen_q=131072, head_dim=128 -> 2^31
        ce = v_map["index.attn_output_offset_overflow"].counterexample
        assert ce["batch"] * ce["heads"] * ce["seqlen_q"] * ce["head_dim"] == (1 << 31)

        # Promoting to 64-bit certifies completely safe!
        spec64 = KernelGeometrySpec(
            batch=IndexRange(1, 64),
            heads=32,
            seqlen_q=IndexRange(1, 131072),
            seqlen_k=IndexRange(1, 131072),
            head_dim=128,
            hidden_dim=4096,
            vocab_size=128256,
            num_experts=8,
            num_splits=IndexRange(2, 4),
            index_bits=64,
        )
        c64 = certify_index_arithmetic(spec64)
        assert c64.all_safe is True
        assert c64.recommended_index_bits == 64

        # Unsigned uint32 boundary: 2^31 fits in uint32, 2^32 overflows uint32
        u32_ok = KernelGeometrySpec(
            batch=4,
            heads=32,
            seqlen_q=131072,
            seqlen_k=131072,
            head_dim=128,
            index_bits=32,
            signed_index=False,
        )
        assert certify_index_arithmetic(u32_ok).all_safe is True

        u32_bad = KernelGeometrySpec(
            batch=8,
            heads=32,
            seqlen_q=131072,
            seqlen_k=131072,
            head_dim=128,
            index_bits=32,
            signed_index=False,
        )
        cu32 = certify_index_arithmetic(u32_bad)
        assert cu32.all_safe is False
        assert cu32.index_max == (1 << 32) - 1

    def test_launch_grid_overflow_and_zero_extent_div_by_zero_edge_cases(self) -> None:
        # grid_y = batch > 65535 silent launch failure
        grid_bad = KernelGeometrySpec(
            batch=65536,
            heads=8,
            seqlen_q=16,
            seqlen_k=16,
            head_dim=32,
            index_bits=64,
        )
        cg = certify_index_arithmetic(grid_bad)
        assert cg.all_safe is False
        assert any(v.rule_id == "index.grid_y_overflow" for v in cg.violations)

        # Zero-extent, varlen div-by-zero, empty page table, and dynamic split-combine edge
        edge = KernelGeometrySpec(
            batch=IndexRange(0, 4),
            heads=IndexRange(0, 8),
            seqlen_q=IndexRange(0, 128),
            seqlen_k=IndexRange(0, 128),
            head_dim=IndexRange(0, 64),
            page_size=IndexRange(0, 16),
            page_table_cols=IndexRange(0, 8),
            num_splits=IndexRange(1, 4),
            uses_varlen_div=True,
            allows_zero_context=True,
        )
        ce = certify_index_arithmetic(edge)
        assert ce.all_safe is False
        rids = {v.rule_id for v in ce.violations}
        assert {
            "index.grid_launch_zero",
            "index.zero_seqlen_q",
            "index.varlen_div_by_zero_seqlen_k",
            "index.zero_head_dim",
            "index.zero_batch",
            "index.zero_heads",
            "index.empty_page_table",
            "index.split_combine_single_split_edge",
        } <= rids
        _assert_strict_json(ce.to_json())

        # Zero context allowed when NOT using varlen div
        zero_ctx_ok = KernelGeometrySpec(
            batch=2,
            heads=4,
            seqlen_q=128,
            seqlen_k=IndexRange(0, 128),
            head_dim=64,
            uses_varlen_div=False,
            allows_zero_context=True,
        )
        assert certify_index_arithmetic(zero_ctx_ok).all_safe is True

    def test_huge_arbitrary_precision_range_serializes_cleanly(self) -> None:
        huge = KernelGeometrySpec(
            batch=1,
            heads=1,
            seqlen_q=IndexRange(1, 10**4500),
            seqlen_k=128,
            head_dim=64,
            index_bits=64,
        )
        cert = certify_index_arithmetic(huge)
        assert cert.all_safe is False
        assert cert.recommended_index_bits == 128
        _assert_strict_json(cert.to_json())

    def test_hidden_dim_and_page_size_ceil_div_wrap_and_optional_zero_extents(self) -> None:
        hidden_wrap = KernelGeometrySpec(
            batch=1,
            heads=1,
            seqlen_q=1,
            seqlen_k=1,
            head_dim=1,
            hidden_dim=IndexRange(1, (1 << 31) - 63),
            block_k=64,
            index_bits=32,
        )
        ch = certify_index_arithmetic(hidden_wrap)
        assert ch.all_safe is False
        vh = {v.rule_id: v for v in ch.violations}
        assert "index.ceil_div_hidden_wrap" in vh
        assert vh["index.ceil_div_hidden_wrap"].counterexample["hidden_dim"] == (1 << 31) - 63

        hidden_ok = KernelGeometrySpec(
            batch=1,
            heads=1,
            seqlen_q=1,
            seqlen_k=1,
            head_dim=1,
            hidden_dim=IndexRange(1, (1 << 31) - 64),
            block_k=64,
            index_bits=32,
        )
        assert certify_index_arithmetic(hidden_ok).all_safe is True

        page_wrap = KernelGeometrySpec(
            batch=1,
            heads=1,
            seqlen_q=1,
            seqlen_k=IndexRange(1, (1 << 31) - 16383),
            head_dim=1,
            page_size=16384,
            block_n=1,
            index_bits=32,
        )
        cp = certify_index_arithmetic(page_wrap)
        assert cp.all_safe is False
        vp = {v.rule_id: v for v in cp.violations}
        assert "index.ceil_div_seqlen_k_page_wrap" in vp
        assert (
            vp["index.ceil_div_seqlen_k_page_wrap"].counterexample["seqlen_k"] == (1 << 31) - 16383
        )

        page_ok = KernelGeometrySpec(
            batch=1,
            heads=1,
            seqlen_q=1,
            seqlen_k=IndexRange(1, (1 << 31) - 16384),
            head_dim=1,
            page_size=16384,
            block_n=1,
            index_bits=32,
        )
        assert certify_index_arithmetic(page_ok).all_safe is True

        opt_zero = KernelGeometrySpec(
            batch=1,
            heads=1,
            seqlen_q=16,
            seqlen_k=16,
            head_dim=32,
            hidden_dim=IndexRange(0, 64),
            vocab_size=IndexRange(0, 1024),
            num_experts=IndexRange(0, 8),
        )
        cz = certify_index_arithmetic(opt_zero)
        assert cz.all_safe is False
        zrids = {v.rule_id for v in cz.violations}
        assert {
            "index.zero_hidden_dim",
            "index.zero_vocab_size",
            "index.zero_num_experts",
        } <= zrids


# --------------------------------------------------------------------------- Engine 3 Tests


class TestTileMemoryFootprintVerifier:
    def test_clean_aligned_predicated_buffers_certify_safe(self) -> None:
        cert2d = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(256, 128),
                elem_bytes=2,
                base_ptr_offset_bytes=0,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=True,
            )
        )
        assert cert2d.all_safe is True
        assert cert2d.alignment_safe is True
        assert cert2d.bounds_safe is True
        assert cert2d.disjoint_writes_safe is True
        assert cert2d.min_byte_accessed == 0
        assert cert2d.max_byte_accessed == 256 * 128 * 2
        assert cert2d.buffer_bytes == 256 * 128 * 2
        _assert_strict_json(cert2d.to_json())

        cert3d = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(4, 128, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                predicated_tail=False,
            )
        )
        assert cert3d.all_safe is True
        assert cert3d.max_byte_accessed == 4 * 128 * 64 * 2

    def test_misaligned_base_pointer_and_row_stride_disproved(self) -> None:
        base_bad = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(128, 64),
                elem_bytes=2,
                base_ptr_offset_bytes=4,
                vector_align_bytes=16,
            )
        )
        assert base_bad.all_safe is False
        assert base_bad.alignment_safe is False
        assert any(v.rule_id == "footprint.base_ptr_misaligned" for v in base_bad.violations)

        row_bad = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(128, 65),
                elem_bytes=2,
                base_ptr_offset_bytes=0,
                vector_align_bytes=16,
            )
        )
        assert row_bad.all_safe is False
        assert row_bad.alignment_safe is False
        assert any(v.rule_id == "footprint.row_stride_misaligned" for v in row_bad.violations)

    def test_unpredicated_partial_tile_oob_and_padding_relief(self) -> None:
        oob = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(130, 80),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
            )
        )
        assert oob.all_safe is False
        assert oob.bounds_safe is False
        rids = {v.rule_id for v in oob.violations}
        assert "footprint.unpredicated_tile_m_oob" in rids
        assert "footprint.unpredicated_tile_n_oob" in rids
        assert oob.max_byte_accessed > oob.buffer_bytes
        _assert_strict_json(oob.to_json())

        # Exact padding on M when N is a multiple of tile_n makes unpredicated M-tail safe
        padded_ok = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(130, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=(256 - 130) * 64,
            )
        )
        assert padded_ok.all_safe is True
        assert padded_ok.bounds_safe is True

    def test_predicated_vector_tail_12_byte_overrun(self) -> None:
        # seq_len = 13, fp32 (4B), 16B float4 vector load -> 13 % 4 == 1 -> 3 elems = 12B overrun!
        cert = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(128, 13),
                elem_bytes=4,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=True,
            )
        )
        assert cert.all_safe is False
        assert cert.bounds_safe is False
        v_map = {v.rule_id: v for v in cert.violations}
        assert "footprint.vector_tail_overrun" in v_map
        wit = v_map["footprint.vector_tail_overrun"].witness
        assert wit["vector_elems"] == 4
        assert wit["overrun_elems"] == 3
        assert wit["overrun_bytes"] == 12
        assert cert.max_byte_accessed - cert.buffer_bytes == 12

    def test_grouped_gemm_cross_group_write_overlap_vs_clean_predicated(self) -> None:
        # Unpredicated group 0 (100 rows) writes [0, 128), corrupting group 1 [100, 228)
        bad_grp = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(256, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                group_row_counts=(100, 128),
            )
        )
        assert bad_grp.all_safe is False
        assert bad_grp.disjoint_writes_safe is False
        v_map = {v.rule_id: v for v in bad_grp.violations}
        assert "footprint.grouped_write_overlap" in v_map
        wit = v_map["footprint.grouped_write_overlap"].witness
        assert wit["group_a"] == 0
        assert wit["group_b"] == 1
        assert wit["overlap_row_start"] == 100
        assert wit["overlap_row_end"] == 128

        # Also skips empty middle group (100, 0, 128) and catches overlap between group 0 and 2!
        skip_empty = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(256, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                group_row_counts=(100, 0, 128),
            )
        )
        assert skip_empty.disjoint_writes_safe is False
        ov_v = next(
            v for v in skip_empty.violations if v.rule_id == "footprint.grouped_write_overlap"
        )
        assert ov_v.witness["group_a"] == 0
        assert ov_v.witness["group_b"] == 2

        # Enabling predicated_tail=True certifies disjoint writes and full safety!
        ok_grp = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(256, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=True,
                group_row_counts=(100, 128),
            )
        )
        assert ok_grp.all_safe is True
        assert ok_grp.disjoint_writes_safe is True

    def test_zero_element_negative_stride_and_overlapping_strides(self) -> None:
        z = certify_tile_memory_footprint(TileMemorySpec(buffer_shape=(0, 64), elem_bytes=2))
        assert z.all_safe is False
        assert z.bounds_safe is False
        assert any(v.rule_id == "footprint.zero_element_buffer" for v in z.violations)

        neg = certify_tile_memory_footprint(
            TileMemorySpec(buffer_shape=(8, 8), buffer_strides=(-8, 1), elem_bytes=2)
        )
        assert neg.all_safe is False
        assert neg.min_byte_accessed < 0
        assert any(v.rule_id == "footprint.negative_stride" for v in neg.violations)

        ov = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(4, 8),
                buffer_strides=(4, 1),
                elem_bytes=2,
                vector_align_bytes=2,
                is_write=True,
            )
        )
        assert ov.all_safe is False
        assert ov.disjoint_writes_safe is False
        assert any(v.rule_id == "footprint.overlapping_strides" for v in ov.violations)

    def test_unpredicated_tile_n_last_column_oob_and_write_disjointness(self) -> None:
        # 1-row buffer with 1 padding element still overruns at col 14..15 for tile_n=16
        c1 = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(1, 13),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=1,
                tile_n=16,
                is_write=True,
                predicated_tail=False,
                padding_elements=1,
            )
        )
        assert c1.bounds_safe is False
        assert c1.all_safe is False
        assert any(v.rule_id == "footprint.unpredicated_tile_n_oob" for v in c1.violations)

        # Strided 2-row buffer (row_stride=16) with 1 padding element still overruns row 1 tail
        c2 = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 13),
                buffer_strides=(16, 1),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=2,
                tile_n=16,
                is_write=True,
                predicated_tail=False,
                padding_elements=1,
            )
        )
        assert c2.bounds_safe is False
        assert c2.all_safe is False
        assert any(v.rule_id == "footprint.unpredicated_tile_n_oob" for v in c2.violations)

        # Full 3-element trailing padding covers cols 13..15 on row 1 cleanly
        c2_ok = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 13),
                buffer_strides=(16, 1),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=2,
                tile_n=16,
                is_write=True,
                predicated_tail=False,
                padding_elements=3,
            )
        )
        assert c2_ok.all_safe is True

        # Row-spill on write marks disjoint_writes_safe=False even with huge trailing padding
        spill = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 13),
                buffer_strides=(13, 1),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=2,
                tile_n=16,
                is_write=True,
                predicated_tail=False,
                padding_elements=100,
            )
        )
        assert spill.bounds_safe is False
        assert spill.disjoint_writes_safe is False
        assert spill.all_safe is False
        nv = next(v for v in spill.violations if v.rule_id == "footprint.unpredicated_tile_n_oob")
        assert nv.witness["row"] == 0

    def test_outer_slice_spill_col_major_spill_and_3d_grouped_spill(self) -> None:
        # 3-D unpredicated M-tile spills slice 0 into slice 1 despite trailing padding
        s3d_m = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 130, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=(256 - 130) * 64,
            )
        )
        assert s3d_m.all_safe is False
        assert s3d_m.disjoint_writes_safe is False
        assert any(v.rule_id == "footprint.outer_slice_spill" for v in s3d_m.violations)

        # Read mode marks bounds_safe=False on outer-slice spill
        s3d_m_read = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 130, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=False,
                predicated_tail=False,
                padding_elements=(256 - 130) * 64,
            )
        )
        assert s3d_m_read.all_safe is False
        assert s3d_m_read.bounds_safe is False

        # Column-major M-tile spills col 0 into col 1 despite trailing padding
        col_maj = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(130, 64),
                buffer_strides=(1, 130),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=126,
            )
        )
        assert col_maj.all_safe is False
        assert col_maj.disjoint_writes_safe is False
        assert any(v.rule_id == "footprint.col_major_tile_m_spill" for v in col_maj.violations)

        # 3-D single-row N-tile spills slice 0 into slice 1 despite trailing padding
        s3d_n = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 1, 70),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=1,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=58,
            )
        )
        assert s3d_n.all_safe is False
        assert s3d_n.disjoint_writes_safe is False
        assert any(v.rule_id == "footprint.outer_slice_spill" for v in s3d_n.violations)

        # 3-D grouped GEMM last group spills slice 0 into slice 1 despite trailing padding
        s3d_grp = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 356, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                group_row_counts=(128, 128, 100),
                padding_elements=28 * 64,
            )
        )
        assert s3d_grp.all_safe is False
        assert s3d_grp.disjoint_writes_safe is False
        assert any(v.rule_id == "footprint.outer_slice_spill" for v in s3d_grp.violations)

        # Properly padded outer stride certifies completely safe
        s3d_ok = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 130, 64),
                buffer_strides=(256 * 64, 64, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=(256 - 130) * 64,
            )
        )
        assert s3d_ok.all_safe is True

    def test_exact_overlapping_stride_collision_proof_and_injective_views(self) -> None:
        # Injective (2, 3) with strides (3, 2) maps to {0, 2, 4, 3, 5, 7}: zero false positive
        inj_2d = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 3),
                buffer_strides=(3, 2),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=2,
                tile_n=3,
                is_write=True,
                predicated_tail=True,
            )
        )
        assert inj_2d.all_safe is True
        assert inj_2d.disjoint_writes_safe is True

        # Colliding (3, 4) with strides (3, 2): exact witness (0, 3) vs (2, 0) at offset 6
        col_2d = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(3, 4),
                buffer_strides=(3, 2),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=3,
                tile_n=4,
                is_write=True,
                predicated_tail=True,
            )
        )
        assert col_2d.all_safe is False
        assert col_2d.disjoint_writes_safe is False
        ov_v = next(v for v in col_2d.violations if v.rule_id == "footprint.overlapping_strides")
        assert ov_v.witness["coord_a"] == (0, 3)
        assert ov_v.witness["coord_b"] == (2, 0)
        assert ov_v.witness["linear_offset"] == 6

        # Injective 3-D (2, 2, 2) with strides (4, 3, 2): all 8 offsets distinct
        inj_3d = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 2, 2),
                buffer_strides=(4, 3, 2),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=2,
                tile_n=2,
                is_write=True,
                predicated_tail=True,
            )
        )
        assert inj_3d.all_safe is True

        # Multi-axis 3-D collisions without any pairwise collision
        for shape_3d, strides_3d in (
            ((2, 2, 2), (3, 2, 1)),
            ((3, 3, 3), (5, 4, 3)),
            ((100, 100, 100), (10003, 10001, 2)),
        ):
            col_3d = certify_tile_memory_footprint(
                TileMemorySpec(
                    buffer_shape=shape_3d,
                    buffer_strides=strides_3d,
                    elem_bytes=2,
                    vector_align_bytes=2,
                    tile_m=shape_3d[-2],
                    tile_n=shape_3d[-1],
                    is_write=True,
                    predicated_tail=True,
                )
            )
            assert col_3d.all_safe is False
            v3 = next(v for v in col_3d.violations if v.rule_id == "footprint.overlapping_strides")
            ca = v3.witness["coord_a"]
            cb = v3.witness["coord_b"]
            assert ca != cb
            off_a = sum(c * s for c, s in zip(ca, strides_3d, strict=True))
            off_b = sum(c * s for c, s in zip(cb, strides_3d, strict=True))
            assert off_a == off_b == v3.witness["linear_offset"]

    def test_accurate_vector_tail_row_stride_witnesses_and_grouped_separation(self) -> None:
        # Spill-only vector tail overrun reports row=0 and disjoint_writes_safe=False
        vec_spill = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 13),
                elem_bytes=4,
                vector_align_bytes=16,
                tile_m=2,
                tile_n=16,
                is_write=True,
                predicated_tail=True,
                padding_elements=16,
            )
        )
        assert vec_spill.all_safe is False
        assert vec_spill.bounds_safe is False
        assert vec_spill.disjoint_writes_safe is False
        vv = next(v for v in vec_spill.violations if v.rule_id == "footprint.vector_tail_overrun")
        assert vv.witness["row"] == 0
        assert vv.witness["col"] == 13

        # Misaligned row 0 (byte_addr=4) with aligned row 1 (byte_addr=16) reports row=0
        row_mis = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 3),
                elem_bytes=4,
                base_ptr_offset_bytes=4,
                vector_align_bytes=16,
                predicated_tail=True,
            )
        )
        assert row_mis.alignment_safe is False
        rv = next(v for v in row_mis.violations if v.rule_id == "footprint.row_stride_misaligned")
        assert rv.witness["row"] == 0
        assert rv.witness["byte_addr"] == 4

        # Grouped GEMM skips ungrouped M-tile expansion/check
        grp_subset = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(200, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                group_row_counts=(128,),
            )
        )
        assert grp_subset.all_safe is True
        assert grp_subset.max_byte_accessed == 200 * 64 * 2

        grp_oob = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(356, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                group_row_counts=(128, 128, 100),
            )
        )
        grp_rids = {v.rule_id for v in grp_oob.violations}
        assert "footprint.grouped_last_tile_oob" in grp_rids
        assert "footprint.unpredicated_tile_m_oob" not in grp_rids

    def test_cumulative_4d_outer_slice_spill_and_clean_4d_layouts(self) -> None:
        # 4-D cumulative M-tile spill: slice (0, 1) at 16384 reaches 32767 >= 24704 (slice (1, 0))
        spill_4d_m = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 2, 130, 64),
                buffer_strides=(24704, 16384, 64, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=8064,
            )
        )
        assert spill_4d_m.all_safe is False
        assert spill_4d_m.disjoint_writes_safe is False
        v_m = next(v for v in spill_4d_m.violations if v.rule_id == "footprint.outer_slice_spill")
        assert v_m.witness["outer_axis"] == 0
        assert v_m.witness["source_outer_coords"] == (0, 1)
        assert v_m.witness["target_outer_coords"] == (1, 0)
        assert v_m.witness["cumulative_max_elem"] == 32767
        assert v_m.witness["spill_elems"] == 8064
        _assert_strict_json(spill_4d_m.to_json())

        # Read mode marks bounds_safe=False on cumulative 4-D outer-slice spill
        spill_4d_m_read = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 2, 130, 64),
                buffer_strides=(24704, 16384, 64, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=False,
                predicated_tail=False,
                padding_elements=8064,
            )
        )
        assert spill_4d_m_read.all_safe is False
        assert spill_4d_m_read.bounds_safe is False
        assert any(v.rule_id == "footprint.outer_slice_spill" for v in spill_4d_m_read.violations)

        # 4-D cumulative N-tile spill: slice (0, 1) at 128 reaches 255 >= 200 (slice (1, 0))
        spill_4d_n = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 2, 1, 70),
                buffer_strides=(200, 128, 128, 1),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=1,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=58,
            )
        )
        assert spill_4d_n.all_safe is False
        assert spill_4d_n.disjoint_writes_safe is False
        v_n = next(v for v in spill_4d_n.violations if v.rule_id == "footprint.outer_slice_spill")
        assert v_n.witness["outer_axis"] == 0
        assert v_n.witness["source_outer_coords"] == (0, 1)
        assert v_n.witness["target_outer_coords"] == (1, 0)
        assert v_n.witness["cumulative_max_elem"] == 255

        # Transposed outer axes (axis 0 smaller stride than axis 1) still caught accurately
        spill_4d_transposed = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 2, 130, 64),
                buffer_strides=(16384, 24704, 64, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=8064,
            )
        )
        assert spill_4d_transposed.all_safe is False
        assert spill_4d_transposed.disjoint_writes_safe is False
        v_t = next(
            v for v in spill_4d_transposed.violations if v.rule_id == "footprint.outer_slice_spill"
        )
        assert v_t.witness["outer_axis"] == 1
        assert v_t.witness["source_outer_coords"] == (1, 0)
        assert v_t.witness["target_outer_coords"] == (0, 1)

        # Clean non-spilling 4-D layouts certify completely safe
        clean_4d = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 2, 128, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
            )
        )
        assert clean_4d.all_safe is True
        assert clean_4d.disjoint_writes_safe is True
        assert clean_4d.bounds_safe is True

        clean_4d_padded = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 2, 130, 64),
                buffer_strides=(32768, 16384, 64, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=8064,
            )
        )
        assert clean_4d_padded.all_safe is True

    def test_3axis_linear_diophantine_exact_stride_collision_witness(self) -> None:
        # 37 * 101 + 37 * 97 == 7326 -> exact witness [0, 37, 37] vs [1, 0, 0]
        cert = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(80, 80, 80),
                buffer_strides=(7326, 101, 97),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=80,
                tile_n=80,
                is_write=True,
                predicated_tail=True,
            )
        )
        assert cert.all_safe is False
        assert cert.disjoint_writes_safe is False
        v = next(v for v in cert.violations if v.rule_id == "footprint.overlapping_strides")
        assert v.witness["coord_a"] == (0, 37, 37)
        assert v.witness["coord_b"] == (1, 0, 0)
        assert v.witness["linear_offset"] == 7326
        _assert_strict_json(cert.to_json())

        # Non-coprime inner strides requiring step_c > 1 and opposite-sign 3-axis collision
        for shape_3d, strides_3d in (
            ((80, 80, 80), (21981, 606, 582)),
            ((80, 80, 80), (148, 101, 97)),
        ):
            c3 = certify_tile_memory_footprint(
                TileMemorySpec(
                    buffer_shape=shape_3d,
                    buffer_strides=strides_3d,
                    elem_bytes=2,
                    vector_align_bytes=2,
                    tile_m=shape_3d[-2],
                    tile_n=shape_3d[-1],
                    is_write=True,
                    predicated_tail=True,
                )
            )
            assert c3.all_safe is False
            assert c3.disjoint_writes_safe is False
            v3 = next(v for v in c3.violations if v.rule_id == "footprint.overlapping_strides")
            ca = v3.witness["coord_a"]
            cb = v3.witness["coord_b"]
            assert ca != cb
            off_a = sum(cv * st for cv, st in zip(ca, strides_3d, strict=True))
            off_b = sum(cv * st for cv, st in zip(cb, strides_3d, strict=True))
            assert off_a == off_b == v3.witness["linear_offset"]

        # Large truly injective non-contiguous 3-D layout must not false-alarm
        inj_big = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 400, 400),
                buffer_strides=(2001, 1000, 2),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=400,
                tile_n=400,
                is_write=True,
                predicated_tail=True,
            )
        )
        assert inj_big.all_safe is True

    def test_exact_last_element_stride_spill_boundary_no_false_positives(self) -> None:
        # Row 0 last element (16 - 1) * 2 == 30 < row_stride 31: disjoint and safe
        ok_n = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 13),
                buffer_strides=(31, 2),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=2,
                tile_n=16,
                is_write=True,
                predicated_tail=False,
                padding_elements=64,
            )
        )
        assert ok_n.all_safe is True
        assert ok_n.disjoint_writes_safe is True
        assert ok_n.bounds_safe is True

        # Exact touching boundary: (16 - 1) * 2 == 30 >= row_stride 30 spills into row 1
        spill_n = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 13),
                buffer_strides=(30, 2),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=2,
                tile_n=16,
                is_write=True,
                predicated_tail=False,
                padding_elements=64,
            )
        )
        assert spill_n.all_safe is False
        assert spill_n.disjoint_writes_safe is False
        assert any(v.rule_id == "footprint.unpredicated_tile_n_oob" for v in spill_n.violations)

        # Column-major col 0 last element (128 - 1) * 2 == 254 < col_stride 255: disjoint and safe
        ok_cm = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(127, 2),
                buffer_strides=(2, 255),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=128,
                tile_n=2,
                is_write=True,
                predicated_tail=False,
                padding_elements=100,
            )
        )
        assert ok_cm.all_safe is True
        assert ok_cm.disjoint_writes_safe is True
        assert ok_cm.bounds_safe is True

        # Exact touching boundary: (128 - 1) * 2 == 254 >= col_stride 254 spills into col 1
        spill_cm = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(127, 2),
                buffer_strides=(2, 254),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=128,
                tile_n=2,
                is_write=True,
                predicated_tail=False,
                padding_elements=100,
            )
        )
        assert spill_cm.all_safe is False
        assert spill_cm.disjoint_writes_safe is False
        assert any(v.rule_id == "footprint.col_major_tile_m_spill" for v in spill_cm.violations)

        # Predicated vector tail boundary: (8 - 1) * 2 == 14 < 15 does not trigger vector overrun
        ok_vec_bound = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 5),
                buffer_strides=(15, 2),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=2,
                tile_n=8,
                is_write=True,
                predicated_tail=True,
                padding_elements=32,
            )
        )
        assert not any(
            v.rule_id == "footprint.vector_tail_overrun" for v in ok_vec_bound.violations
        )
        spill_vec_bound = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 5),
                buffer_strides=(14, 2),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=2,
                tile_n=8,
                is_write=True,
                predicated_tail=True,
                padding_elements=32,
            )
        )
        assert any(v.rule_id == "footprint.vector_tail_overrun" for v in spill_vec_bound.violations)

    def test_unpredicated_tile_m_oob_accurate_first_oob_witness_under_partial_padding(
        self,
    ) -> None:
        # 10 rows of padding push the first OOB element from row 130 to row 140, col 0
        cert = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(130, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=10 * 64,
            )
        )
        assert cert.all_safe is False
        assert cert.bounds_safe is False
        v = next(v for v in cert.violations if v.rule_id == "footprint.unpredicated_tile_m_oob")
        assert v.witness["row"] == 140
        assert v.witness["col"] == 0
        assert v.witness["byte_addr"] == 17920
        assert v.witness["buffer_bytes"] == 17920
        assert v.witness["byte_addr"] >= v.witness["buffer_bytes"]
        _assert_strict_json(cert.to_json())

        # Sub-row partial padding of 10 elements puts first OOB at row 130, col 10
        sub_row = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(130, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=10,
            )
        )
        assert sub_row.all_safe is False
        vs = next(v for v in sub_row.violations if v.rule_id == "footprint.unpredicated_tile_m_oob")
        assert vs.witness["row"] == 130
        assert vs.witness["col"] == 10
        assert vs.witness["byte_addr"] == (130 * 64 + 10) * 2
        assert vs.witness["byte_addr"] == vs.witness["buffer_bytes"]

    def test_interleaved_bshd_hsd_padded_safe_and_exact_spill_witnesses(self) -> None:
        # 4-D BSHD layout padded along D with predicated vector tail is disjoint and safe
        bshd_pad_d = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 8, 128, 65),
                buffer_strides=(73728, 72, 576, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=True,
                padding_elements=7,
            )
        )
        assert bshd_pad_d.all_safe is True
        assert bshd_pad_d.disjoint_writes_safe is True
        assert bshd_pad_d.bounds_safe is True
        assert bshd_pad_d.alignment_safe is True

        # 4-D BSHD layout padded along S for unpredicated M-tiles is disjoint and safe
        bshd_pad_s = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 8, 130, 64),
                buffer_strides=(131072, 64, 512, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=126 * 512,
            )
        )
        assert bshd_pad_s.all_safe is True
        assert bshd_pad_s.disjoint_writes_safe is True

        # 3-D HSD layout padded along S for unpredicated M-tiles is safe
        hsd_pad_s = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 130, 64),
                buffer_strides=(64, 128, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=126 * 128,
            )
        )
        assert hsd_pad_s.all_safe is True
        assert hsd_pad_s.disjoint_writes_safe is True

        # Real BSHD D -> H spill reports exact inner witness without outer row inflation
        bshd_spill = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 8, 128, 65),
                buffer_strides=(66560, 65, 520, 1),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=1000,
            )
        )
        assert bshd_spill.all_safe is False
        assert bshd_spill.disjoint_writes_safe is False
        v_head = next(
            v
            for v in bshd_spill.violations
            if v.rule_id == "footprint.outer_slice_spill" and v.witness.get("outer_axis") == 1
        )
        assert v_head.witness["cumulative_max_elem"] == 127
        assert v_head.witness["spill_elems"] == 63
        assert v_head.witness["source_outer_coords"] == (0, 0)
        assert v_head.witness["target_outer_coords"] == (0, 1)
        _assert_strict_json(bshd_spill.to_json())

        # Interleaved (outer, col) -> row spill: 7 * 72 + 71 = 575 >= 570 (spill_elems == 6)
        interleaved_row = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(8, 2, 65),
                buffer_strides=(72, 570, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=2,
                tile_n=64,
                is_write=True,
                predicated_tail=True,
                padding_elements=100,
            )
        )
        assert interleaved_row.all_safe is False
        assert interleaved_row.disjoint_writes_safe is False
        v_row = next(
            v
            for v in interleaved_row.violations
            if v.rule_id == "footprint.outer_slice_spill" and v.witness.get("row_stride") == 570
        )
        assert v_row.witness["cumulative_max_elem"] == 575
        assert v_row.witness["spill_elems"] == 6
        assert v_row.witness["source_outer_coords"] == (7,)
        assert v_row.witness["target_outer_coords"] == (0,)
        _assert_strict_json(interleaved_row.to_json())

        # Read mode on interleaved (outer, col) -> row spill marks bounds_safe=False
        interleaved_row_read = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(8, 2, 65),
                buffer_strides=(72, 570, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=2,
                tile_n=64,
                is_write=False,
                predicated_tail=True,
                padding_elements=100,
            )
        )
        assert interleaved_row_read.all_safe is False
        assert interleaved_row_read.bounds_safe is False
        assert any(
            v.rule_id == "footprint.outer_slice_spill" and v.witness.get("spill_elems") == 6
            for v in interleaved_row_read.violations
        )

        # Aligned interleaved (outer, col) -> row spill fails disjointness even when aligned
        aligned_interleaved = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(9, 2, 65),
                buffer_strides=(72, 640, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=2,
                tile_n=64,
                is_write=True,
                predicated_tail=True,
                padding_elements=100,
            )
        )
        assert aligned_interleaved.alignment_safe is True
        assert aligned_interleaved.all_safe is False
        assert aligned_interleaved.disjoint_writes_safe is False
        v_aligned = next(
            v for v in aligned_interleaved.violations if v.rule_id == "footprint.outer_slice_spill"
        )
        assert v_aligned.witness["cumulative_max_elem"] == 647
        assert v_aligned.witness["spill_elems"] == 8

        # Interleaved column-major (row, outer) -> col spill: 3 * 256 + 255 = 1023 >= 1000
        interleaved_cm = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(4, 130, 64),
                buffer_strides=(256, 1, 1000),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=2000,
            )
        )
        assert interleaved_cm.all_safe is False
        assert interleaved_cm.disjoint_writes_safe is False
        v_cm = next(
            v for v in interleaved_cm.violations if v.rule_id == "footprint.col_major_tile_m_spill"
        )
        assert v_cm.witness["cumulative_max_elem"] == 1023
        assert v_cm.witness["spill_elems"] == 24

        # Expanded unit-row axis colliding with equal-stride column axis is caught
        unit_row_collide = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 3, 1, 5),
                buffer_strides=(1, 2, 6, 6),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=4,
                tile_n=4,
                is_write=True,
                predicated_tail=False,
                padding_elements=100,
            )
        )
        assert unit_row_collide.all_safe is False
        assert unit_row_collide.disjoint_writes_safe is False
        assert any(v.rule_id == "footprint.outer_slice_spill" for v in unit_row_collide.violations)

    def test_grouped_single_active_row_unpredicated_tile_n_spill(self) -> None:
        # Group 0 (1 active row) unpredicated N-tile writes cols 0..15, spilling into row 1
        grp_spill = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 13),
                buffer_strides=(13, 1),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=1,
                tile_n=16,
                is_write=True,
                predicated_tail=False,
                group_row_counts=(1, 0),
                padding_elements=0,
            )
        )
        assert grp_spill.all_safe is False
        assert grp_spill.bounds_safe is False
        assert grp_spill.disjoint_writes_safe is False
        v_grp = next(
            v for v in grp_spill.violations if v.rule_id == "footprint.unpredicated_tile_n_oob"
        )
        assert v_grp.witness["row"] == 0
        assert v_grp.witness["col"] == 13
        _assert_strict_json(grp_spill.to_json())

        # Read mode also marks bounds_safe=False when spilling across row stride
        grp_spill_read = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 13),
                buffer_strides=(13, 1),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=1,
                tile_n=16,
                is_write=False,
                predicated_tail=False,
                group_row_counts=(1, 0),
                padding_elements=0,
            )
        )
        assert grp_spill_read.all_safe is False
        assert grp_spill_read.bounds_safe is False
        assert any(
            v.rule_id == "footprint.unpredicated_tile_n_oob" for v in grp_spill_read.violations
        )

        # Padded row stride (16) prevents spill into row 1 and certifies safe
        grp_padded_ok = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 13),
                buffer_strides=(16, 1),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=1,
                tile_n=16,
                is_write=True,
                predicated_tail=False,
                group_row_counts=(1, 0),
                padding_elements=0,
            )
        )
        assert grp_padded_ok.all_safe is True
        assert grp_padded_ok.bounds_safe is True
        assert grp_padded_ok.disjoint_writes_safe is True

    def test_expanded_tile_effective_shape_stride_collisions_and_clean_padded_decode(
        self,
    ) -> None:
        # All five expanded-tile collision patterns fail disjointness on write and bounds on read
        # with an exact verified (coord_a, coord_b, linear_offset) alias witness.
        alias_cases: list[tuple[str, TileMemorySpec]] = [
            (
                "bshd_single_token_decode",
                TileMemorySpec(
                    buffer_shape=(2, 8, 1, 64),
                    buffer_strides=(1024, 64, 128, 1),
                    elem_bytes=2,
                    vector_align_bytes=16,
                    tile_m=4,
                    tile_n=64,
                    is_write=True,
                    predicated_tail=False,
                    padding_elements=2000,
                ),
            ),
            (
                "hsd_single_token_decode",
                TileMemorySpec(
                    buffer_shape=(8, 1, 64),
                    buffer_strides=(64, 128, 1),
                    elem_bytes=2,
                    vector_align_bytes=16,
                    tile_m=16,
                    tile_n=64,
                    is_write=True,
                    predicated_tail=False,
                    padding_elements=0,
                ),
            ),
            (
                "2d_unit_row_sub_n_stride",
                TileMemorySpec(
                    buffer_shape=(1, 64),
                    buffer_strides=(32, 1),
                    elem_bytes=2,
                    vector_align_bytes=16,
                    tile_m=16,
                    tile_n=64,
                    is_write=True,
                    predicated_tail=False,
                    padding_elements=1000,
                ),
            ),
            (
                "zero_stride_broadcast_row",
                TileMemorySpec(
                    buffer_shape=(1, 64),
                    buffer_strides=(0, 1),
                    elem_bytes=2,
                    vector_align_bytes=16,
                    tile_m=4,
                    tile_n=64,
                    is_write=True,
                    predicated_tail=False,
                ),
            ),
            (
                "zero_stride_broadcast_col",
                TileMemorySpec(
                    buffer_shape=(4, 1),
                    buffer_strides=(1, 0),
                    elem_bytes=2,
                    vector_align_bytes=2,
                    tile_m=4,
                    tile_n=4,
                    is_write=True,
                    predicated_tail=False,
                ),
            ),
            (
                "col_major_unit_col_expansion",
                TileMemorySpec(
                    buffer_shape=(4, 1),
                    buffer_strides=(1, 2),
                    elem_bytes=2,
                    vector_align_bytes=2,
                    tile_m=4,
                    tile_n=2,
                    is_write=True,
                    predicated_tail=False,
                    padding_elements=100,
                ),
            ),
            (
                "interleaved_3d_multi_axis_expansion",
                TileMemorySpec(
                    buffer_shape=(2, 2, 4),
                    buffer_strides=(2, 5, 4),
                    elem_bytes=2,
                    vector_align_bytes=2,
                    tile_m=4,
                    tile_n=4,
                    is_write=True,
                    predicated_tail=False,
                    padding_elements=100,
                ),
            ),
            (
                "1d_zero_stride_expansion",
                TileMemorySpec(
                    buffer_shape=(1,),
                    buffer_strides=(0,),
                    elem_bytes=2,
                    vector_align_bytes=2,
                    tile_m=1,
                    tile_n=4,
                    is_write=True,
                    predicated_tail=False,
                ),
            ),
        ]

        for label, w_spec in alias_cases:
            w_cert = certify_tile_memory_footprint(w_spec)
            assert w_cert.all_safe is False, label
            assert w_cert.disjoint_writes_safe is False, label
            v = next(v for v in w_cert.violations if v.rule_id == "footprint.expanded_tile_alias")
            ca = v.witness["coord_a"]
            cb = v.witness["coord_b"]
            eff_shape = v.witness["effective_shape"]
            assert ca != cb, label
            assert len(ca) == len(eff_shape), label
            assert len(cb) == len(eff_shape), label
            assert all(0 <= c < d for c, d in zip(ca, eff_shape, strict=True)), label
            assert all(0 <= c < d for c, d in zip(cb, eff_shape, strict=True)), label
            assert w_spec.buffer_strides is not None
            off_a = sum(c * s for c, s in zip(ca, w_spec.buffer_strides, strict=True))
            off_b = sum(c * s for c, s in zip(cb, w_spec.buffer_strides, strict=True))
            assert off_a == off_b == v.witness["linear_offset"], label
            _assert_strict_json(w_cert.to_json())

            r_spec = TileMemorySpec(
                buffer_shape=w_spec.buffer_shape,
                buffer_strides=w_spec.buffer_strides,
                elem_bytes=w_spec.elem_bytes,
                vector_align_bytes=w_spec.vector_align_bytes,
                tile_m=w_spec.tile_m,
                tile_n=w_spec.tile_n,
                is_write=False,
                predicated_tail=w_spec.predicated_tail,
                padding_elements=w_spec.padding_elements,
            )
            r_cert = certify_tile_memory_footprint(r_spec)
            assert r_cert.all_safe is False, f"{label}_read"
            assert r_cert.bounds_safe is False, f"{label}_read"
            assert any(rv.rule_id == "footprint.expanded_tile_alias" for rv in r_cert.violations), (
                f"{label}_read"
            )

        # Clean padded single-token BSHD, HSD, and grouped layouts still certify completely safe
        clean_bshd_decode = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 8, 1, 64),
                buffer_strides=(2048, 64, 512, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=4,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=3 * 512,
            )
        )
        assert clean_bshd_decode.all_safe is True
        assert clean_bshd_decode.disjoint_writes_safe is True

        clean_hsd_decode = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(8, 1, 64),
                buffer_strides=(64, 512, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=16,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=15 * 512,
            )
        )
        assert clean_hsd_decode.all_safe is True
        assert clean_hsd_decode.disjoint_writes_safe is True

    def test_unit_extent_effective_alignment_row_stride_and_vector_axis(self) -> None:
        # Unpredicated tile_m=4 over m_dim=1 accesses rows 0..3; misaligned row_stride fails
        row_bad = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(1, 64),
                buffer_strides=(65, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=4,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
                padding_elements=1000,
            )
        )
        assert row_bad.all_safe is False
        assert row_bad.alignment_safe is False
        v_row = next(
            v for v in row_bad.violations if v.rule_id == "footprint.row_stride_misaligned"
        )
        assert v_row.witness["row"] == 1
        assert v_row.witness["byte_addr"] == 130
        _assert_strict_json(row_bad.to_json())

        # Predicated tail over m_dim=1 accesses only row 0 (aligned at byte 0), certifying safe
        row_pred_ok = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(1, 64),
                buffer_strides=(65, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=4,
                tile_n=64,
                is_write=True,
                predicated_tail=True,
                padding_elements=1000,
            )
        )
        assert row_pred_ok.all_safe is True
        assert row_pred_ok.alignment_safe is True

        # Vectorized access (16B = 8 elems) over n_dim=1 with col_stride=2 flags non-contiguous
        col_bad = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 1),
                buffer_strides=(16, 2),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=2,
                tile_n=1,
                is_write=True,
                predicated_tail=True,
                padding_elements=100,
            )
        )
        assert col_bad.all_safe is False
        assert col_bad.alignment_safe is False
        v_col = next(
            v for v in col_bad.violations if v.rule_id == "footprint.non_contiguous_vector_axis"
        )
        assert v_col.witness["col_stride"] == 2
        assert v_col.witness["vector_align_bytes"] == 16
        _assert_strict_json(col_bad.to_json())

        # Scalar alignment (vector_align_bytes == elem_bytes) or unit col_stride certifies safe
        col_scalar_ok = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 1),
                buffer_strides=(16, 2),
                elem_bytes=2,
                vector_align_bytes=2,
                tile_m=2,
                tile_n=1,
                is_write=True,
                predicated_tail=True,
                padding_elements=100,
            )
        )
        assert col_scalar_ok.all_safe is True
        assert col_scalar_ok.alignment_safe is True

        col_unit_ok = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(2, 1),
                buffer_strides=(16, 1),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=2,
                tile_n=1,
                is_write=True,
                predicated_tail=True,
                padding_elements=100,
            )
        )
        assert col_unit_ok.all_safe is True
        assert col_unit_ok.alignment_safe is True


# --------------------------------------------------------------------------- Engine 4 Tests


def _clean_producer_mma_epilogue_actions() -> list[TileAction]:
    parts = ("producer_warp", "mma_warp", "epilogue_warp")
    return [
        TileAction(
            step_id="init_mb_k",
            actor="producer_warp",
            kind="mbarrier_init",
            memory_space="barrier",
            barrier_id="k_full",
            elect_one=True,
        ),
        TileAction(
            step_id="init_mb_o",
            actor="producer_warp",
            kind="mbarrier_init",
            memory_space="barrier",
            barrier_id="o_full",
            elect_one=True,
        ),
        TileAction(
            step_id="bar_init_p",
            actor="producer_warp",
            kind="bar_sync",
            memory_space="barrier",
            barrier_id="cta_init",
            participants=parts,
        ),
        TileAction(
            step_id="bar_init_m",
            actor="mma_warp",
            kind="bar_sync",
            memory_space="barrier",
            barrier_id="cta_init",
            participants=parts,
        ),
        TileAction(
            step_id="bar_init_e",
            actor="epilogue_warp",
            kind="bar_sync",
            memory_space="barrier",
            barrier_id="cta_init",
            participants=parts,
        ),
        TileAction(
            step_id="prod_copy_k",
            actor="producer_warp",
            kind="async_copy",
            buffer="smem_k",
            memory_space="shared",
            offset_range=(0, 4096),
        ),
        TileAction(
            step_id="prod_fence",
            actor="producer_warp",
            kind="fence_async_proxy",
            buffer="smem_k",
            memory_space="shared",
        ),
        TileAction(
            step_id="prod_arrive_k",
            actor="producer_warp",
            kind="mbarrier_arrive",
            memory_space="barrier",
            barrier_id="k_full",
            phase=0,
            expect_tx_bytes=4096,
        ),
        TileAction(
            step_id="mma_wait_k",
            actor="mma_warp",
            kind="mbarrier_wait",
            memory_space="barrier",
            barrier_id="k_full",
            phase=0,
        ),
        TileAction(
            step_id="mma_consume_k",
            actor="mma_warp",
            kind="mma_consume",
            buffer="smem_k",
            memory_space="shared",
            offset_range=(0, 4096),
        ),
        TileAction(
            step_id="mma_tmem_store",
            actor="mma_warp",
            kind="tensor_store",
            buffer="tmem_o",
            memory_space="tmem",
            offset_range=(0, 2048),
        ),
        TileAction(
            step_id="mma_tmem_wait_store",
            actor="mma_warp",
            kind="wait_async_store",
            buffer="tmem_o",
            memory_space="tmem",
        ),
        TileAction(
            step_id="mma_arrive_o",
            actor="mma_warp",
            kind="mbarrier_arrive",
            memory_space="barrier",
            barrier_id="o_full",
            phase=0,
        ),
        TileAction(
            step_id="epi_wait_o",
            actor="epilogue_warp",
            kind="mbarrier_wait",
            memory_space="barrier",
            barrier_id="o_full",
            phase=0,
        ),
        TileAction(
            step_id="epi_tmem_load",
            actor="epilogue_warp",
            kind="tensor_load",
            buffer="tmem_o",
            memory_space="tmem",
            offset_range=(0, 2048),
        ),
        TileAction(
            step_id="epi_tmem_wait_load",
            actor="epilogue_warp",
            kind="wait_async_load",
            buffer="tmem_o",
            memory_space="tmem",
        ),
        TileAction(
            step_id="epi_bulk_store",
            actor="epilogue_warp",
            kind="bulk_store",
            buffer="gmem_out",
            memory_space="global",
            offset_range=(0, 2048),
        ),
        TileAction(
            step_id="epi_wait_bulk",
            actor="epilogue_warp",
            kind="wait_async_store",
            buffer="gmem_out",
            memory_space="global",
        ),
    ]


class TestPipelineDRFDLFVerifier:
    def test_clean_producer_mma_epilogue_and_disjoint_ranges_certify_safe(self) -> None:
        cert = verify_pipeline_drf_dlf(_clean_producer_mma_epilogue_actions())
        assert cert.all_safe is True
        assert cert.drf_certified is True
        assert cert.dlf_certified is True
        assert cert.init_safe is True
        assert cert.n_actors == 3
        assert cert.n_actions == 18
        _assert_strict_json(cert.to_json())

        # Concurrent disjoint sub-tiles on same buffer must NOT false-alarm
        disjoint = verify_pipeline_drf_dlf(
            [
                TileAction("w0", "warp_0", "write", "smem", "shared", (0, 64)),
                TileAction("w1", "warp_1", "write", "smem", "shared", (64, 128)),
                TileAction("r0", "warp_0", "read", "smem", "shared", (0, 64)),
                TileAction("r1", "warp_1", "read", "smem", "shared", (64, 128)),
            ]
        )
        assert disjoint.all_safe is True

        # Empty schedule is trivially safe
        empty = verify_pipeline_drf_dlf(())
        assert empty.all_safe is True
        assert empty.n_actions == 0

    def test_missing_async_proxy_fence_caught_even_with_mbarrier(self) -> None:
        actions = [a for a in _clean_producer_mma_epilogue_actions() if a.step_id != "prod_fence"]
        cert = verify_pipeline_drf_dlf(actions)
        assert cert.all_safe is False
        assert cert.drf_certified is False
        assert cert.dlf_certified is True
        assert any(v.rule_id == "pipeline.missing_async_proxy_fence" for v in cert.violations)

        # Placing the fence on the consumer side after mbarrier_wait restores safety
        idx_mma = next(i for i, a in enumerate(actions) if a.step_id == "mma_consume_k")
        fixed = [
            *actions[:idx_mma],
            TileAction("mma_fence", "mma_warp", "fence_async_proxy", "smem_k", "shared"),
            *actions[idx_mma:],
        ]
        assert verify_pipeline_drf_dlf(fixed).all_safe is True

    def test_tmem_missing_wait_load_and_store_disproved(self) -> None:
        no_store_wait = [
            a for a in _clean_producer_mma_epilogue_actions() if a.step_id != "mma_tmem_wait_store"
        ]
        c1 = verify_pipeline_drf_dlf(no_store_wait)
        assert c1.all_safe is False
        assert c1.drf_certified is False
        assert any(
            v.rule_id == "pipeline.tmem_missing_wait"
            and v.witness.get("required_wait") == "wait_async_store"
            for v in c1.violations
        )

        no_load_wait = [
            a for a in _clean_producer_mma_epilogue_actions() if a.step_id != "epi_tmem_wait_load"
        ]
        c2 = verify_pipeline_drf_dlf(no_load_wait)
        assert c2.all_safe is False
        assert c2.drf_certified is False
        assert any(
            v.rule_id == "pipeline.tmem_missing_wait"
            and v.witness.get("required_wait") == "wait_async_load"
            for v in c2.violations
        )

    def test_bulk_store_missing_bar_sync_vs_synchronized_bar_sync(self) -> None:
        # Unwaited bulk_store + mbarrier-ordered read still lacks wait_async_store/bar_sync
        bad_bulk = verify_pipeline_drf_dlf(
            [
                TileAction("bs", "writer", "bulk_store", "smem_out", "shared", (0, 512)),
                TileAction("arr", "writer", "mbarrier_arrive", barrier_id="b0", phase=0),
                TileAction("wt", "reader", "mbarrier_wait", barrier_id="b0", phase=0),
                TileAction("rd", "reader", "read", "smem_out", "shared", (0, 512)),
            ]
        )
        assert bad_bulk.all_safe is False
        assert bad_bulk.drf_certified is False
        assert any(v.rule_id == "pipeline.bulk_store_missing_wait" for v in bad_bulk.violations)

        # Synchronizing with collective bar_sync across writer and reader certifies safe!
        good_bulk = verify_pipeline_drf_dlf(
            [
                TileAction("bs", "writer", "bulk_store", "smem_out", "shared", (0, 512)),
                TileAction(
                    "bar_w",
                    "writer",
                    "bar_sync",
                    memory_space="barrier",
                    barrier_id="cta",
                    participants=("writer", "reader"),
                ),
                TileAction(
                    "bar_r",
                    "reader",
                    "bar_sync",
                    memory_space="barrier",
                    barrier_id="cta",
                    participants=("writer", "reader"),
                ),
                TileAction("rd", "reader", "read", "smem_out", "shared", (0, 512)),
            ]
        )
        assert good_bulk.all_safe is True

    def test_mbarrier_init_not_elect_one_and_dangling_expect_tx_early_exit(self) -> None:
        bad_init = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "init_bad",
                    "producer",
                    "mbarrier_init",
                    memory_space="barrier",
                    barrier_id="mb0",
                    elect_one=False,
                ),
            ]
        )
        assert bad_init.all_safe is False
        assert bad_init.init_safe is False
        assert bad_init.drf_certified is False
        assert any(v.rule_id == "pipeline.mbarrier_init_not_elect_one" for v in bad_init.violations)

        dangling_early = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "arr_early",
                    "producer",
                    "mbarrier_arrive",
                    memory_space="barrier",
                    barrier_id="mb_k",
                    phase=0,
                    expect_tx_bytes=4096,
                    in_early_exit=True,
                ),
            ]
        )
        assert dangling_early.all_safe is False
        assert dangling_early.dlf_certified is False
        assert any(
            v.rule_id == "pipeline.dangling_expect_tx_early_exit" for v in dangling_early.violations
        )

    def test_nested_cluster_barrier_and_cyclic_deadlock_wait_for_graph(self) -> None:
        nested = verify_pipeline_drf_dlf(
            [
                TileAction("cb1", "cta_0", "cluster_barrier_arrive", barrier_id="cl", phase=0),
                TileAction("cb2", "cta_0", "cluster_barrier_arrive", barrier_id="cl", phase=1),
                TileAction("cw1", "cta_0", "cluster_barrier_wait", barrier_id="cl", phase=0),
            ]
        )
        assert nested.all_safe is False
        assert nested.dlf_certified is False
        assert any(v.rule_id == "pipeline.nested_cluster_barrier" for v in nested.violations)

        # Classic cyclic deadlock: A waits on b1 then arrives b2; B waits on b2 then arrives b1
        cyclic = verify_pipeline_drf_dlf(
            [
                TileAction("a_wait_b1", "actor_a", "mbarrier_wait", barrier_id="b1", phase=0),
                TileAction("a_arr_b2", "actor_a", "mbarrier_arrive", barrier_id="b2", phase=0),
                TileAction("b_wait_b2", "actor_b", "mbarrier_wait", barrier_id="b2", phase=0),
                TileAction("b_arr_b1", "actor_b", "mbarrier_arrive", barrier_id="b1", phase=0),
            ]
        )
        assert cyclic.all_safe is False
        assert cyclic.dlf_certified is False
        cyc_v = next(v for v in cyclic.violations if v.rule_id == "pipeline.deadlock_cycle")
        cycle_steps = cyc_v.witness["cycle_steps"]
        assert set(cycle_steps) == {"a_wait_b1", "a_arr_b2", "b_wait_b2", "b_arr_b1"}
        _assert_strict_json(cyclic.to_json())

    def test_uninitialized_shared_read_data_race_and_uncommitted_async_copy(self) -> None:
        # Partial initialization: writes [0, 64), reads [0, 128) -> uncovered [64, 128)
        uninit = verify_pipeline_drf_dlf(
            [
                TileAction("w_half", "w0", "write", "smem_a", "shared", (0, 64)),
                TileAction("r_full", "w0", "read", "smem_a", "shared", (0, 128)),
            ]
        )
        assert uninit.all_safe is False
        assert uninit.init_safe is False
        uv = next(v for v in uninit.violations if v.rule_id == "pipeline.uninitialized_read")
        assert uv.witness["uncovered_range"] == (64, 128)
        assert uv.to_json()["witness"]["uncovered_range"] == [64, 128]

        # Cross-actor data race
        race = verify_pipeline_drf_dlf(
            [
                TileAction("w_a", "warp_a", "write", "gmem_x", "global", (0, 128)),
                TileAction("r_b", "warp_b", "read", "gmem_x", "global", (64, 192)),
            ]
        )
        assert race.all_safe is False
        assert race.drf_certified is False
        rv = next(v for v in race.violations if v.rule_id == "pipeline.data_race")
        assert rv.witness["overlap_range"] == (64, 128)

        # Uncommitted async_copy on actor using commit_async
        uncommitted = verify_pipeline_drf_dlf(
            [
                TileAction("cp0", "loader", "async_copy", "smem", "shared", (0, 64)),
                TileAction("cm0", "loader", "commit_async", memory_space="shared"),
                TileAction("cp1", "loader", "async_copy", "smem", "shared", (64, 128)),
                TileAction("wt0", "loader", "wait_async_load", "smem", "shared"),
            ]
        )
        assert uncommitted.all_safe is False
        assert uncommitted.drf_certified is False
        assert any(v.rule_id == "pipeline.uncommitted_async_copy" for v in uncommitted.violations)

    def test_barrier_inversion_missing_arrive_and_duplicate_step_id(self) -> None:
        # Barrier inversion deadlock: A hits b1 then b2; B hits b2 then b1
        inv = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "a1",
                    "actor_a",
                    "bar_sync",
                    barrier_id="b1",
                    participants=("actor_a", "actor_b"),
                ),
                TileAction(
                    "a2",
                    "actor_a",
                    "bar_sync",
                    barrier_id="b2",
                    participants=("actor_a", "actor_b"),
                ),
                TileAction(
                    "b2",
                    "actor_b",
                    "bar_sync",
                    barrier_id="b2",
                    participants=("actor_a", "actor_b"),
                ),
                TileAction(
                    "b1",
                    "actor_b",
                    "bar_sync",
                    barrier_id="b1",
                    participants=("actor_a", "actor_b"),
                ),
            ]
        )
        assert inv.all_safe is False
        assert inv.dlf_certified is False
        assert any(v.rule_id == "pipeline.deadlock_cycle" for v in inv.violations)

        # Missing mbarrier_arrive for mbarrier_wait
        stall = verify_pipeline_drf_dlf(
            [
                TileAction("w_only", "mma", "mbarrier_wait", barrier_id="never", phase=0),
            ]
        )
        assert stall.all_safe is False
        assert stall.dlf_certified is False
        assert any(v.rule_id == "pipeline.mbarrier_missing_arrive" for v in stall.violations)

        # Missing bar_sync participant (only 1 of 2 actors reaches bar_sync)
        div_bar = verify_pipeline_drf_dlf(
            [
                TileAction("w0", "actor_a", "write", "gmem", "global", (0, 64)),
                TileAction("b0", "actor_a", "bar_sync", barrier_id="cta"),
                TileAction("w1", "actor_b", "write", "gmem", "global", (64, 128)),
            ]
        )
        assert div_bar.all_safe is False
        assert div_bar.dlf_certified is False
        assert any(v.rule_id == "pipeline.bar_sync_missing_participant" for v in div_bar.violations)

        # Duplicate step_id rejected with TargetError
        with pytest.raises(TargetError, match="duplicate"):
            verify_pipeline_drf_dlf(
                [
                    TileAction("dup", "a0", "write", "g", "global", (0, 8)),
                    TileAction("dup", "a0", "read", "g", "global", (0, 8)),
                ]
            )

    def test_tmem_store_load_and_load_store_overlap_without_wait(self) -> None:
        # RAW hazard: tensor_store -> overlapping tensor_load without wait_async_store
        raw_cert = verify_pipeline_drf_dlf(
            [
                TileAction("st0", "w0", "tensor_store", "tmem_o", "tmem", (0, 1024)),
                TileAction("ld0", "w0", "tensor_load", "tmem_o", "tmem", (0, 1024)),
                TileAction("wst", "w0", "wait_async_store", "tmem_o", "tmem"),
                TileAction("wld", "w0", "wait_async_load", "tmem_o", "tmem"),
            ]
        )
        assert raw_cert.drf_certified is False
        assert raw_cert.all_safe is False
        assert any(
            v.rule_id == "pipeline.tmem_missing_wait"
            and v.witness.get("required_wait") == "wait_async_store"
            for v in raw_cert.violations
        )

        # WAR hazard: tensor_load -> overlapping tensor_store without wait_async_load
        war_cert = verify_pipeline_drf_dlf(
            [
                TileAction("st_init", "w0", "tensor_store", "tmem_o", "tmem", (0, 1024)),
                TileAction("wst_init", "w0", "wait_async_store", "tmem_o", "tmem"),
                TileAction("ld0", "w0", "tensor_load", "tmem_o", "tmem", (0, 1024)),
                TileAction("st1", "w0", "tensor_store", "tmem_o", "tmem", (0, 1024)),
                TileAction("wld0", "w0", "wait_async_load", "tmem_o", "tmem"),
                TileAction("wst1", "w0", "wait_async_store", "tmem_o", "tmem"),
            ]
        )
        assert war_cert.drf_certified is False
        assert war_cert.all_safe is False
        assert any(
            v.rule_id == "pipeline.tmem_missing_wait"
            and v.witness.get("required_wait") == "wait_async_load"
            for v in war_cert.violations
        )

        # Back-to-back overlapping tensor_loads on initialized TMEM are read-only and safe
        rar_ok = verify_pipeline_drf_dlf(
            [
                TileAction("st_init", "w0", "tensor_store", "tmem_o", "tmem", (0, 1024)),
                TileAction("wst_init", "w0", "wait_async_store", "tmem_o", "tmem"),
                TileAction("ld0", "w0", "tensor_load", "tmem_o", "tmem", (0, 1024)),
                TileAction("ld1", "w0", "tensor_load", "tmem_o", "tmem", (0, 1024)),
                TileAction("wld", "w0", "wait_async_load", "tmem_o", "tmem"),
            ]
        )
        assert rar_ok.all_safe is True

    def test_cluster_barrier_key_mismatch_and_participant_balance(self) -> None:
        mismatch = verify_pipeline_drf_dlf(
            [
                TileAction("cb_arr", "cta0", "cluster_barrier_arrive", barrier_id="cl_A", phase=0),
                TileAction("cb_wt", "cta0", "cluster_barrier_wait", barrier_id="cl_B", phase=99),
            ]
        )
        assert mismatch.dlf_certified is False
        assert mismatch.all_safe is False
        mrids = {v.rule_id for v in mismatch.violations}
        assert "pipeline.cluster_barrier_missing_arrive" in mrids
        assert "pipeline.cluster_barrier_key_mismatch" in mrids
        assert "pipeline.unwaited_cluster_arrive" in mrids

        missing_cta = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "arr0",
                    "cta0",
                    "cluster_barrier_arrive",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
                TileAction(
                    "wt0",
                    "cta0",
                    "cluster_barrier_wait",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
            ]
        )
        assert missing_cta.dlf_certified is False
        assert missing_cta.all_safe is False
        assert any(
            v.rule_id == "pipeline.cluster_barrier_missing_participant"
            for v in missing_cta.violations
        )

        clean_cb = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "arr0",
                    "cta0",
                    "cluster_barrier_arrive",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
                TileAction(
                    "wt0",
                    "cta0",
                    "cluster_barrier_wait",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
                TileAction(
                    "arr1",
                    "cta1",
                    "cluster_barrier_arrive",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
                TileAction(
                    "wt1",
                    "cta1",
                    "cluster_barrier_wait",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
            ]
        )
        assert clean_cb.dlf_certified is True
        assert clean_cb.all_safe is True

    def test_cluster_barrier_wait_without_arrive_and_strict_participant_arrive_wait(self) -> None:
        # cta0 arrives & waits, cta1 ONLY waits (with declared participants)
        wait_only_declared = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "arr0",
                    "cta0",
                    "cluster_barrier_arrive",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
                TileAction(
                    "wt0",
                    "cta0",
                    "cluster_barrier_wait",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
                TileAction(
                    "wt1",
                    "cta1",
                    "cluster_barrier_wait",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
            ]
        )
        assert wait_only_declared.dlf_certified is False
        assert wait_only_declared.all_safe is False
        rids_decl = {v.rule_id for v in wait_only_declared.violations}
        assert "pipeline.cluster_barrier_wait_without_arrive" in rids_decl
        assert "pipeline.cluster_barrier_missing_participant" in rids_decl
        mp_v = next(
            v
            for v in wait_only_declared.violations
            if v.rule_id == "pipeline.cluster_barrier_missing_participant"
        )
        assert mp_v.witness["missing_arrive_participants"] == ("cta1",)
        assert mp_v.witness["missing_wait_participants"] == ()
        _assert_strict_json(wait_only_declared.to_json())

        # Same bug with participants=() omitted must still fail DLF via same-actor check
        wait_only_omitted = verify_pipeline_drf_dlf(
            [
                TileAction("arr0", "cta0", "cluster_barrier_arrive", barrier_id="cl", phase=0),
                TileAction("wt0", "cta0", "cluster_barrier_wait", barrier_id="cl", phase=0),
                TileAction("wt1", "cta1", "cluster_barrier_wait", barrier_id="cl", phase=0),
            ]
        )
        assert wait_only_omitted.dlf_certified is False
        assert wait_only_omitted.all_safe is False
        assert any(
            v.rule_id == "pipeline.cluster_barrier_wait_without_arrive"
            for v in wait_only_omitted.violations
        )

        # Symmetric bug: cta1 ONLY arrives without waiting -> fails both checks
        arrive_only = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "arr0",
                    "cta0",
                    "cluster_barrier_arrive",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
                TileAction(
                    "wt0",
                    "cta0",
                    "cluster_barrier_wait",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
                TileAction(
                    "arr1",
                    "cta1",
                    "cluster_barrier_arrive",
                    barrier_id="cl",
                    phase=0,
                    participants=("cta0", "cta1"),
                ),
            ]
        )
        assert arrive_only.dlf_certified is False
        assert arrive_only.all_safe is False
        rids_arr = {v.rule_id for v in arrive_only.violations}
        assert "pipeline.unwaited_cluster_arrive" in rids_arr
        assert "pipeline.cluster_barrier_missing_participant" in rids_arr
        mp_arr = next(
            v
            for v in arrive_only.violations
            if v.rule_id == "pipeline.cluster_barrier_missing_participant"
        )
        assert mp_arr.witness["missing_arrive_participants"] == ()
        assert mp_arr.witness["missing_wait_participants"] == ("cta1",)

    def test_async_copy_mandatory_completion_wait_and_actor_scoped_bulk_store(self) -> None:
        # Cross-actor async_copy + fence + bar_sync without wait_async_load or expect_tx
        unwaited_cross = verify_pipeline_drf_dlf(
            [
                TileAction("cp", "prod", "async_copy", "smem", "shared", (0, 1024)),
                TileAction("fn", "prod", "fence_async_proxy", "smem", "shared"),
                TileAction(
                    "bp",
                    "prod",
                    "bar_sync",
                    memory_space="barrier",
                    barrier_id="cta",
                    participants=("prod", "mma"),
                ),
                TileAction(
                    "bm",
                    "mma",
                    "bar_sync",
                    memory_space="barrier",
                    barrier_id="cta",
                    participants=("prod", "mma"),
                ),
                TileAction("mc", "mma", "mma_consume", "smem", "shared", (0, 1024)),
            ]
        )
        assert unwaited_cross.drf_certified is False
        assert unwaited_cross.all_safe is False
        assert any(
            v.rule_id == "pipeline.async_copy_unwaited_hazard" for v in unwaited_cross.violations
        )

        # Same-actor bare bar_sync does not satisfy async_copy completion wait
        unwaited_same = verify_pipeline_drf_dlf(
            [
                TileAction("cp", "w0", "async_copy", "smem", "shared", (0, 1024)),
                TileAction("b0", "w0", "bar_sync", memory_space="barrier", barrier_id="cta"),
                TileAction("rd", "w0", "read", "smem", "shared", (0, 1024)),
            ]
        )
        assert unwaited_same.drf_certified is False
        assert unwaited_same.all_safe is False
        assert any(
            v.rule_id == "pipeline.async_copy_unwaited_hazard" for v in unwaited_same.violations
        )

        # bulk_store awaited only by a DIFFERENT actor's wait_async_store must fail
        wrong_actor_store_wait = verify_pipeline_drf_dlf(
            [
                TileAction("bs", "writer", "bulk_store", "gmem", "global", (0, 512)),
                TileAction("arr", "writer", "mbarrier_arrive", barrier_id="b0", phase=0),
                TileAction("wt", "other", "mbarrier_wait", barrier_id="b0", phase=0),
                TileAction("ws", "other", "wait_async_store", "gmem", "global"),
                TileAction("rd", "other", "read", "gmem", "global", (0, 512)),
            ]
        )
        assert wrong_actor_store_wait.drf_certified is False
        assert wrong_actor_store_wait.all_safe is False
        assert any(
            v.rule_id == "pipeline.bulk_store_missing_wait"
            for v in wrong_actor_store_wait.violations
        )

        # bulk_store followed only by unrelated actors' bar_sync must fail
        unrelated_bar = verify_pipeline_drf_dlf(
            [
                TileAction("bs", "writer", "bulk_store", "gmem", "global", (0, 512)),
                TileAction("arr", "writer", "mbarrier_arrive", barrier_id="b0", phase=0),
                TileAction("wt", "peer_b", "mbarrier_wait", barrier_id="b0", phase=0),
                TileAction(
                    "bar_b",
                    "peer_b",
                    "bar_sync",
                    memory_space="barrier",
                    barrier_id="sub",
                    participants=("peer_b", "peer_c"),
                ),
                TileAction(
                    "bar_c",
                    "peer_c",
                    "bar_sync",
                    memory_space="barrier",
                    barrier_id="sub",
                    participants=("peer_b", "peer_c"),
                ),
                TileAction("rd", "peer_c", "read", "gmem", "global", (0, 512)),
            ]
        )
        assert unrelated_bar.drf_certified is False
        assert unrelated_bar.all_safe is False
        assert any(
            v.rule_id == "pipeline.bulk_store_missing_wait" for v in unrelated_bar.violations
        )

    def test_mbarrier_init_happens_before_and_participant_balance(self) -> None:
        # Removing the init bar_sync leaves cons's mbarrier_wait unsynchronized with init
        no_init_sync = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "init_mb",
                    "prod",
                    "mbarrier_init",
                    memory_space="barrier",
                    barrier_id="mb0",
                    elect_one=True,
                ),
                TileAction("arr", "prod", "mbarrier_arrive", barrier_id="mb0", phase=0),
                TileAction("wt", "cons", "mbarrier_wait", barrier_id="mb0", phase=0),
            ]
        )
        assert no_init_sync.init_safe is False
        assert no_init_sync.all_safe is False
        assert any(
            v.rule_id == "pipeline.mbarrier_init_unsynchronized" for v in no_init_sync.violations
        )

        # Adding init bar_sync restores full safety
        with_init_sync = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "init_mb",
                    "prod",
                    "mbarrier_init",
                    memory_space="barrier",
                    barrier_id="mb0",
                    elect_one=True,
                    participants=("prod", "cons"),
                ),
                TileAction(
                    "bp",
                    "prod",
                    "bar_sync",
                    memory_space="barrier",
                    barrier_id="init_cta",
                    participants=("prod", "cons"),
                ),
                TileAction(
                    "bc",
                    "cons",
                    "bar_sync",
                    memory_space="barrier",
                    barrier_id="init_cta",
                    participants=("prod", "cons"),
                ),
                TileAction("arr", "prod", "mbarrier_arrive", barrier_id="mb0", phase=0),
                TileAction("wt", "cons", "mbarrier_wait", barrier_id="mb0", phase=0),
            ]
        )
        assert with_init_sync.init_safe is True
        assert with_init_sync.all_safe is True

        # Declared mbarrier_init.participants missing an actor fails DLF balance
        missing_init_part = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "init_mb",
                    "prod",
                    "mbarrier_init",
                    memory_space="barrier",
                    barrier_id="mb0",
                    elect_one=True,
                    participants=("prod", "cons", "ghost"),
                ),
                TileAction(
                    "bp",
                    "prod",
                    "bar_sync",
                    memory_space="barrier",
                    barrier_id="init_cta",
                    participants=("prod", "cons"),
                ),
                TileAction(
                    "bc",
                    "cons",
                    "bar_sync",
                    memory_space="barrier",
                    barrier_id="init_cta",
                    participants=("prod", "cons"),
                ),
                TileAction("arr", "prod", "mbarrier_arrive", barrier_id="mb0", phase=0),
                TileAction("wt", "cons", "mbarrier_wait", barrier_id="mb0", phase=0),
            ]
        )
        assert missing_init_part.dlf_certified is False
        assert missing_init_part.all_safe is False
        assert any(
            v.rule_id == "pipeline.mbarrier_missing_participant"
            for v in missing_init_part.violations
        )


# --------------------------------------------------------------------------- Engine 5 Tests


class TestArchKernelReadinessBridge:
    def test_bert_and_modern_bert_clean_readiness_across_targets(self) -> None:
        bert = make_bert_encoder_spec(d_model=128, n_layers=2, n_heads=4, d_ff=256)
        modern = propose_better_bert_spec(bert)

        for spec in (bert, modern):
            for target_ref in (
                "datacenter_h100_80gb",
                "h100_sxm",
                "rtx_3090",
                "cpu_generic",
                get_target_preset("rtx_5060_8gb_16gb_ram"),
            ):
                rep = audit_arch_kernel_readiness(
                    spec,
                    target=target_ref,
                    batch=IndexRange(1, 8),
                    seqlen_q=IndexRange(1, 2048),
                    input_format="bf16",
                    accum_format="fp32",
                    output_format="bf16",
                    tile_shape=(128, 64, 64),
                    index_bits=32,
                )
                assert isinstance(rep, ArchKernelReadinessReport)
                assert rep.ready_for_deployment is True
                assert rep.total_violations == 0
                assert rep.critical_violations == 0
                assert rep.numerics_cert.all_safe is True
                assert rep.index_cert.all_safe is True
                assert all(c.all_safe for c in rep.footprint_certs.values())
                assert rep.pipeline_cert.all_safe is True
                _assert_strict_json(rep.to_json())

    def test_moe_mla_retrieval_arch_clean_and_unsafe_int32_512k_and_e8m0_fp16(self) -> None:
        moe_mla = ArchSpec(
            name="moe_mla_retrieval",
            modalities=(ModalitySpec("tokens", 512, "sequence"),),
            nodes=(
                BlockSpec(
                    "attn_mla",
                    "mla",
                    ("tokens",),
                    512,
                    512,
                    {"n_heads": 8, "latent_dim_dc": 128, "kv_dim": 512, "bias": True},
                ),
                BlockSpec(
                    "mem_ret",
                    "retrieval_memory",
                    ("attn_mla",),
                    512,
                    512,
                    {"n_heads": 8, "memory_dim": 512, "memory_slots": 64, "bias": True},
                ),
                BlockSpec(
                    "moe_glu",
                    "glu",
                    ("mem_ret",),
                    512,
                    512,
                    {"hidden_dim": 2048, "activation": "silu", "bias": False, "num_experts": 16},
                ),
            ),
            output_node="moe_glu",
        )

        # 1. Unsafe 512K-token int32 deployment triggers index overflow counterexamples & repairs
        unsafe_idx = audit_arch_kernel_readiness(
            moe_mla,
            target="h100_sxm",
            batch=IndexRange(1, 8),
            seqlen_q=IndexRange(1, 524288),
            input_format="bf16",
            accum_format="fp32",
            output_format="bf16",
            index_bits=32,
        )
        assert unsafe_idx.ready_for_deployment is False
        assert unsafe_idx.index_cert.all_safe is False
        assert unsafe_idx.index_cert.recommended_index_bits == 64
        assert unsafe_idx.critical_violations >= 1
        assert len(unsafe_idx.counterexamples) >= 1
        assert len(unsafe_idx.repair_actions) >= 1
        _assert_strict_json(unsafe_idx.to_json())

        # 2. Promoting to int64 fixes deployment readiness cleanly
        safe_idx64 = audit_arch_kernel_readiness(
            moe_mla,
            target="h100_sxm",
            batch=IndexRange(1, 8),
            seqlen_q=IndexRange(1, 524288),
            input_format="bf16",
            accum_format="fp32",
            output_format="bf16",
            index_bits=64,
        )
        assert safe_idx64.ready_for_deployment is True
        assert safe_idx64.total_violations == 0

        # 3. Unsafe e8m0 -> fp16 scale upcast on modern BERT fails with exact scale witnesses
        modern = propose_better_bert_spec(make_bert_encoder_spec())
        unsafe_scale = audit_arch_kernel_readiness(
            modern,
            target="datacenter_h100_80gb",
            batch=4,
            seqlen_q=1024,
            input_format="fp4_e2m1",
            accum_format="fp32",
            output_format="fp16",
            scale_format="e8m0",
            scale_code_range=(0, 254),
        )
        assert unsafe_scale.ready_for_deployment is False
        assert unsafe_scale.numerics_cert.all_safe is False
        assert unsafe_scale.numerics_cert.scale_upcast_audit is not None
        assert unsafe_scale.numerics_cert.scale_upcast_audit.e_overflow_witness == 143
        assert unsafe_scale.numerics_cert.scale_upcast_audit.e_underflow_witness == 102
        assert len(unsafe_scale.repair_actions) >= 1
        _assert_strict_json(unsafe_scale.to_json())

    def test_custom_buggy_pipeline_misaligned_arch_and_unknown_target(self) -> None:
        bert = make_bert_encoder_spec(d_model=128, n_layers=1, n_heads=4, d_ff=256)
        buggy_pipe = [
            TileAction("cp", "prod", "async_copy", "smem", "shared", (0, 1024)),
            TileAction("arr", "prod", "mbarrier_arrive", barrier_id="b0", phase=0),
            TileAction("wt", "mma", "mbarrier_wait", barrier_id="b0", phase=0),
            TileAction("mma", "mma", "mma_consume", "smem", "shared", (0, 1024)),
        ]
        rep = audit_arch_kernel_readiness(bert, pipeline_actions=buggy_pipe)
        assert rep.ready_for_deployment is False
        assert rep.pipeline_cert.all_safe is False
        assert any(
            ce["rule_id"] == "pipeline.missing_async_proxy_fence" for ce in rep.counterexamples
        )

        misaligned = ArchSpec(
            name="odd_width_arch",
            modalities=(ModalitySpec("x", 130, "sequence"),),
            nodes=(BlockSpec("proj", "linear", ("x",), 130, 130),),
            output_node="proj",
        )
        rep_mis = audit_arch_kernel_readiness(
            misaligned,
            input_format="bf16",
            accum_format="fp32",
            output_format="bf16",
            vector_align_bytes=16,
        )
        assert rep_mis.ready_for_deployment is False
        assert rep_mis.footprint_certs["proj"].alignment_safe is False

        with pytest.raises(TargetError, match="unknown target preset"):
            audit_arch_kernel_readiness(bert, target="nonexistent_gpu_xyz")

    def test_unpredicated_range_m_witness_catches_nonmultiple_tail_overrun(self) -> None:
        bert = make_bert_encoder_spec(d_model=128, n_layers=1, n_heads=4, d_ff=256)

        # (1..2) x (1..128) has max M=256 (multiple of 128), but M=1 overruns by 127 rows
        rep_lo = audit_arch_kernel_readiness(
            bert,
            batch=IndexRange(1, 2),
            seqlen_q=IndexRange(1, 128),
            tile_shape=(128, 64, 64),
            predicated_tail=False,
        )
        assert rep_lo.ready_for_deployment is False
        assert any(
            ce["rule_id"] == "footprint.unpredicated_tile_m_oob"
            and ce["witness"]["overrun_rows"] == 127
            for ce in rep_lo.counterexamples
        )
        _assert_strict_json(rep_lo.to_json())

        # Even when both lo*lo=128 and hi*hi=512 are multiples of 128, (1, 129) -> M=129 fails
        rep_mid = audit_arch_kernel_readiness(
            bert,
            batch=IndexRange(1, 2),
            seqlen_q=IndexRange(128, 256),
            tile_shape=(128, 64, 64),
            predicated_tail=False,
        )
        assert rep_mid.ready_for_deployment is False
        assert any(
            ce["rule_id"] == "footprint.unpredicated_tile_m_oob"
            and ce["witness"]["overrun_rows"] == 127
            for ce in rep_mid.counterexamples
        )

        # When every achievable b*s is a multiple of tile_m, unpredicated M-tail is safe
        rep_all_mult = audit_arch_kernel_readiness(
            bert,
            batch=128,
            seqlen_q=IndexRange(1, 4),
            tile_shape=(128, 64, 64),
            predicated_tail=False,
        )
        assert rep_all_mult.ready_for_deployment is True


# --------------------------------------------------------------------------- Isolation & Digests


class TestSerializationDeterminismAndIsolation:
    def test_deterministic_digests_and_canonical_neg_zero(self) -> None:
        c1 = certify_kernel_numerics(
            input_format="bf16",
            accum_format="fp32",
            inner_dim_k=128,
            operand_max_abs=-0.0,
        )
        c2 = certify_kernel_numerics(
            input_format="bf16",
            accum_format="fp32",
            inner_dim_k=128,
            operand_max_abs=0.0,
        )
        assert c1.digest == c2.digest
        assert len(c1.digest) == 64
        assert c1.operand_max_abs == 0.0
        _assert_strict_json(c1.to_json())

    def test_arbitrary_precision_5000_digit_inputs_serialize_strict_json(self) -> None:
        huge = 10**5000

        num_untiled = certify_kernel_numerics(
            input_format="bf16",
            accum_format="fp32",
            inner_dim_k=huge,
        )
        assert num_untiled.all_safe is False
        assert num_untiled.gamma_diverged is True
        _assert_strict_json(num_untiled.to_json())

        num_tiled = certify_kernel_numerics(
            input_format="bf16",
            accum_format="fp32",
            inner_dim_k=huge,
            tile_k=64,
        )
        assert num_tiled.all_safe is False
        assert num_tiled.gamma_diverged is True
        _assert_strict_json(num_tiled.to_json())

        idx_cert = certify_index_arithmetic(
            KernelGeometrySpec(
                batch=1,
                heads=1,
                seqlen_q=128,
                seqlen_k=128,
                head_dim=64,
                block_m=huge,
                index_bits=64,
            )
        )
        assert idx_cert.all_safe is False
        _assert_strict_json(idx_cert.to_json())

        fp_cert = certify_tile_memory_footprint(
            TileMemorySpec(
                buffer_shape=(huge + 1, 64),
                elem_bytes=2,
                vector_align_bytes=16,
                tile_m=128,
                tile_n=64,
                is_write=True,
                predicated_tail=False,
            )
        )
        assert fp_cert.all_safe is False
        assert fp_cert.bounds_safe is False
        _assert_strict_json(fp_cert.to_json())

        pipe_cert = verify_pipeline_drf_dlf(
            [
                TileAction(
                    "arr_huge",
                    "prod",
                    "mbarrier_arrive",
                    barrier_id="mb",
                    stage=huge,
                    phase=huge,
                    expect_tx_bytes=huge,
                ),
                TileAction(
                    "rd_huge",
                    "cons",
                    "read",
                    buffer="smem",
                    memory_space="shared",
                    offset_range=(0, huge),
                ),
            ]
        )
        assert pipe_cert.all_safe is False
        _assert_strict_json(pipe_cert.to_json())

    def test_off_posix_and_zero_eager_torch_subprocess_isolation(self) -> None:
        src_root = Path(__file__).resolve().parents[2] / "src"
        code = (
            "import json, sys, types\n"
            f"src_root = {str(src_root)!r}\n"
            "sys.path.insert(0, src_root)\n"
            "sys.modules['fcntl'] = None\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['scipy'] = None\n"
            "arah_pkg = types.ModuleType('arah')\n"
            "arah_pkg.__path__ = [src_root + '/arah']\n"
            "sys.modules['arah'] = arah_pkg\n"
            "from arah.arch.shootout import make_bert_encoder_spec, propose_better_bert_spec\n"
            "from arah.tgt import kernel_verify as kv\n"
            "for forbidden in ('arah.store', 'arah.claim.two_layer'):\n"
            "    assert forbidden not in sys.modules, f'unexpected import: {forbidden}'\n"
            "num = kv.certify_kernel_numerics(\n"
            "    input_format='bf16', accum_format='fp32', output_format='fp16',\n"
            "    inner_dim_k=1024, tile_k=64, scale_format='e8m0', uses_fast_exp2_log2e=True\n"
            ")\n"
            "assert num.all_safe is False\n"
            "assert num.scale_upcast_audit.e_overflow_witness == 143\n"
            "idx = kv.certify_index_arithmetic(\n"
            "    kv.KernelGeometrySpec(\n"
            "        batch=8, heads=32, seqlen_q=131072, seqlen_k=131072, head_dim=128\n"
            "    )\n"
            ")\n"
            "assert idx.all_safe is False and idx.recommended_index_bits == 64\n"
            "fp = kv.certify_tile_memory_footprint(\n"
            "    kv.TileMemorySpec(buffer_shape=(128, 13), elem_bytes=4, vector_align_bytes=16)\n"
            ")\n"
            "assert fp.all_safe is False and fp.max_byte_accessed - fp.buffer_bytes == 12\n"
            "pl = kv.verify_pipeline_drf_dlf([\n"
            "    kv.TileAction('w', 'a0', 'write', 's', 'shared', (0, 64)),\n"
            "    kv.TileAction('r', 'a0', 'read', 's', 'shared', (0, 64)),\n"
            "])\n"
            "assert pl.all_safe is True\n"
            "spec = propose_better_bert_spec(make_bert_encoder_spec())\n"
            "rep = kv.audit_arch_kernel_readiness(spec, target='h100_sxm')\n"
            "assert rep.ready_for_deployment is True\n"
            "json.dumps(rep.to_json(), allow_nan=False)\n"
            "assert sys.modules.get('fcntl') is None\n"
            "assert sys.modules.get('torch') is None\n"
            "assert sys.modules.get('scipy') is None\n"
            "assert 'arah.store' not in sys.modules\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    def test_ast_zero_forbidden_imports_in_kernel_verify(self) -> None:
        src_path = Path(__file__).resolve().parents[2] / "src" / "arah" / "tgt" / "kernel_verify.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("fcntl", "torch", "scipy", "arah.store")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod not in ("fcntl", "torch", "scipy", "arah.store")
                assert not mod.startswith(("torch.", "scipy.", "arah.store."))
