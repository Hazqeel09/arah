"""Tests for arah.donor.inspect: bounded, deterministic, descriptive donor inspection."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import safetensors.torch as st_torch
import torch

import arah.donor
from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah.donor import (
    InspectionRecord,
    UnitStats,
    UnitSummary,
    fused_qkv,
    gate_up_glu,
    inspect,
    moe_expert_stack,
)
from arah.errors import DonorError, ResidentBudgetError


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    st_torch.save_file(tensors, str(path))
    return path


def _collect_all_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_all_keys(item))
    return keys


# --------------------------------------------------------------------------- required tests


def test_bounded_markdown(tmp_path: Path) -> None:
    """A 1,000-unit synthetic donor yields <= max_rows rows, <= max_chars, and omission footer."""
    tensors = {f"layer.{i:04d}.weight": torch.full((2, 2), float(i + 1)) for i in range(1000)}
    path = _write_safetensors(tmp_path / "thousand.safetensors", tensors)

    with arah.donor.open(path, budget_bytes=1024 * 1024) as donor:
        rec = inspect(donor, spectrum="none", seed=7, max_rows=200)
        assert len(rec.units) == 200
        assert rec.omitted_units == 800

        md = rec.to_markdown(max_rows=200, max_chars=20_000)
        assert len(md) <= 20_000
        assert "\x1b" not in md
        lines = md.splitlines()
        # 5 header lines (title, meta, blank, col header, sep) + data rows + 1 footer line.
        data_rows = [ln for ln in lines[5:] if ln.startswith("| ")]
        assert len(data_rows) <= 200
        expected_omitted = 1000 - len(data_rows)
        assert md.endswith(f"... ({expected_omitted} more units omitted)")

        # Stricter max_rows cap
        md_50 = rec.to_markdown(max_rows=50, max_chars=20_000)
        assert len(md_50) <= 20_000
        data_rows_50 = [ln for ln in md_50.splitlines()[5:] if ln.startswith("| ")]
        assert len(data_rows_50) == 50
        assert md_50.endswith("... (950 more units omitted)")

        # Sweep max_chars down to tiny values: bound ALWAYS holds cleanly.
        for cap in (0, 1, 10, 20, 35, 50, 100, 300, 1000, 5000):
            bounded = rec.to_markdown(max_rows=200, max_chars=cap)
            assert len(bounded) <= cap
            assert "\x1b" not in bounded
            if cap >= 40:
                assert "more units omitted)" in bounded
                assert bounded.endswith("more units omitted)")

        # max_rows=0 omits everything cleanly.
        md_zero = rec.to_markdown(max_rows=0, max_chars=20_000)
        assert md_zero.endswith("... (1000 more units omitted)")


def test_shuffled_baseline_differs_for_lowrank(tmp_path: Path) -> None:
    """Rank-2 matrix has stable rank ~2, while entry-shuffled baseline is much higher."""
    gen = torch.Generator().manual_seed(123)
    u_raw = torch.randn(64, 2, generator=gen, dtype=torch.float64)
    v_raw = torch.randn(64, 2, generator=gen, dtype=torch.float64)
    u, _ = torch.linalg.qr(u_raw, mode="reduced")
    v, _ = torch.linalg.qr(v_raw, mode="reduced")
    w = (u * torch.tensor([10.0, 10.0], dtype=torch.float64)) @ v.T

    path = _write_safetensors(tmp_path / "lowrank.safetensors", {"lowrank.weight": w})
    with arah.donor.open(path, budget_bytes=1024 * 1024) as donor:
        rec = inspect(donor, spectrum="full", seed=42)
        assert len(rec.units) == 1
        unit = rec.units[0]

        assert unit.method["svd_kind"] == "exact"
        assert unit.stats.stable_rank is not None
        assert unit.stats.effective_rank is not None
        assert unit.shuffled.stable_rank is not None
        assert unit.shuffled.effective_rank is not None

        assert abs(unit.stats.stable_rank - 2.0) < 1e-6
        assert abs(unit.stats.effective_rank - 2.0) < 1e-6
        # Rank is 2 (< 10 positive eigenvalues after numerical tolerance) -> None.
        assert unit.stats.power_law_alpha is None

        # Shuffling destroys rank-2 structure -> Marchenko-Pastur bulk with much higher rank.
        assert unit.shuffled.stable_rank > 10.0
        assert unit.shuffled.effective_rank > 20.0

        # Entry permutation preserves exact whole-tensor norms & sparsity.
        assert unit.shuffled.fro_norm == unit.stats.fro_norm
        assert unit.shuffled.rms == unit.stats.rms
        assert unit.shuffled.max_abs == unit.stats.max_abs
        assert unit.shuffled.zero_fraction == unit.stats.zero_fraction
        assert unit.shuffled.nonfinite_count == 0


def test_deterministic_given_seed(tmp_path: Path) -> None:
    """Identical to_json(), digest, and to_markdown() regardless of global torch RNG or order."""
    gen = torch.Generator().manual_seed(99)
    tensors = {
        "a.weight": torch.randn(140, 140, generator=gen),  # triggers randomized SVD for k=8
        "b.weight": torch.randn(32, 24, generator=gen),  # exact SVD
        "c.bias": torch.randn(32, generator=gen),
    }
    path = _write_safetensors(tmp_path / "det.safetensors", tensors)

    with arah.donor.open(path, budget_bytes=4 * 1024 * 1024) as donor:
        torch.manual_seed(1)
        _ = torch.randn(100)
        rec1 = inspect(donor, spectrum="topk", k=8, seed=2026)

        torch.manual_seed(999999)
        _ = torch.randn(500)
        rec2 = inspect(donor, spectrum="topk", k=8, seed=2026)

        assert rec1 == rec2
        assert rec1.to_json() == rec2.to_json()
        assert rec1.digest == rec2.digest
        assert rec1.to_markdown() == rec2.to_markdown()

        # Per-unit summaries are independent of unit inspection order.
        rec_ab = inspect(donor, units=["a.weight", "b.weight"], spectrum="topk", k=8, seed=2026)
        rec_ba = inspect(donor, units=["b.weight", "a.weight"], spectrum="topk", k=8, seed=2026)
        by_name_ab = {u.name: u for u in rec_ab.units}
        by_name_ba = {u.name: u for u in rec_ba.units}
        assert by_name_ab["a.weight"] == by_name_ba["a.weight"]
        assert by_name_ab["b.weight"] == by_name_ba["b.weight"]

        # Different seed changes the shuffled baseline and record digest.
        rec_other = inspect(donor, spectrum="topk", k=8, seed=2027)
        assert rec_other.digest != rec1.digest
        assert rec_other.units[1].shuffled != rec1.units[1].shuffled

        # Negative seeds work deterministically and round-trip.
        rec_neg = inspect(donor, spectrum="topk", k=8, seed=-42)
        assert rec_neg.seed == -42
        assert InspectionRecord.from_json(rec_neg.to_json()) == rec_neg


def test_record_digest_stable(tmp_path: Path) -> None:
    """Digest equals canonical_digest(to_json()) and survives strict canonical round-trip."""
    gen = torch.Generator().manual_seed(5)
    tensors = {
        "m.weight": torch.randn(24, 16, generator=gen),
        "m.bias": torch.randn(24, generator=gen),
    }
    path = _write_safetensors(tmp_path / "digest.safetensors", tensors)

    with arah.donor.open(path, budget_bytes=1024 * 1024) as donor:
        rec = inspect(donor, spectrum="full", seed=17)
        js = rec.to_json()
        assert len(rec.digest) == 64
        assert rec.digest == canonical_digest(js)

        encoded = canonical_dumps(js)
        decoded = canonical_loads(encoded)
        assert decoded == js

        rebuilt = InspectionRecord.from_json(decoded)
        assert rebuilt == rec
        assert rebuilt.digest == rec.digest
        assert rebuilt.to_markdown() == rec.to_markdown()

        # Mutating caller's JSON output does not affect rec.
        js["units"][1]["method"]["svd_kind"] = "tampered"
        assert rec.units[1].name == "m.weight"
        assert rec.units[1].method["svd_kind"] == "exact"


def test_budget_respected(tmp_path: Path) -> None:
    """Tight budget_bytes inspects many tensors one by one; exceeding raises and cleans up."""
    gen = torch.Generator().manual_seed(11)
    # 20 tensors of (32, 32) float32 = 4096 bytes each (80 KiB total).
    tensors = {f"w{i:02d}": torch.randn(32, 32, generator=gen) for i in range(20)}
    path = _write_safetensors(tmp_path / "budget.safetensors", tensors)

    # Budget holds strictly ONE tensor at a time (4096 bytes).
    with arah.donor.open(path, budget_bytes=4096) as donor:
        rec = inspect(donor, spectrum="topk", k=4, seed=0)
        assert len(rec.units) == 20
        assert donor.resident_bytes() == 0

    # Budget too small for one tensor -> ResidentBudgetError and resident_bytes returns to 0.
    with arah.donor.open(path, budget_bytes=2048) as donor:
        with pytest.raises(ResidentBudgetError) as exc_info:
            inspect(donor, spectrum="topk", k=4, seed=0)
        assert isinstance(exc_info.value, DonorError)
        assert donor.resident_bytes() == 0

    # Mixed sizes: first two fit under budget, third exceeds -> cleans up to 0 on error.
    mixed = {
        "a_small": torch.randn(8, 8, generator=gen),  # 256 bytes
        "b_small": torch.randn(8, 8, generator=gen),  # 256 bytes
        "c_big": torch.randn(64, 64, generator=gen),  # 16384 bytes
    }
    mixed_path = _write_safetensors(tmp_path / "mixed_budget.safetensors", mixed)
    with arah.donor.open(mixed_path, budget_bytes=1024) as donor:
        with pytest.raises(ResidentBudgetError):
            inspect(donor, seed=0)
        assert donor.resident_bytes() == 0


def test_labels_descriptive_no_claim_fields(tmp_path: Path) -> None:
    """forward_passes_used == 0, 'descriptive' always set, zero claim/status keys anywhere."""
    gen = torch.Generator().manual_seed(3)
    tensors = {
        "small.weight": torch.randn(16, 16, generator=gen),
        "large.weight": torch.randn(150, 150, generator=gen),
    }
    path = _write_safetensors(tmp_path / "labels.safetensors", tensors)

    forbidden = {
        "claim",
        "claims",
        "status",
        "verdict",
        "certified",
        "accuracy",
        "pass",
        "fail",
        "capability",
    }

    with arah.donor.open(path, budget_bytes=4 * 1024 * 1024) as donor:
        rec = inspect(donor, spectrum="topk", k=8, seed=1)
        assert rec.forward_passes_used == 0
        assert "descriptive" in rec.labels
        assert "approximate" in rec.labels  # because large.weight used randomized SVD
        for u in rec.units:
            assert "descriptive" in u.labels

        all_keys = _collect_all_keys(rec.to_json())
        assert all_keys.isdisjoint(forbidden)


def test_outlier_channels_and_1d_zero_nonfinite_edge_cases(tmp_path: Path) -> None:
    """Covers outlier channel cap/ranking, 0D/1D/3D/4D, empty, zero, and NaN/Inf tensors."""
    # Matrix with 20 outlier rows (> 6x median) and 2 outlier cols.
    mat = torch.ones((64, 32), dtype=torch.float32)
    outlier_rows_in = list(range(0, 40, 2))  # 20 rows: 0, 2, 4, ..., 38
    for rank_i, r in enumerate(outlier_rows_in):
        # Strictly increasing magnitudes so top-16 are indices 38, 36, ..., 8.
        mat[r, :] = 10.0 + float(rank_i)
    mat_col = torch.ones((32, 64), dtype=torch.float32)
    mat_col[:, 7] = 50.0
    mat_col[:, 19] = 25.0

    # Mostly-zero matrix (median row norm == 0) -> no outliers reported.
    sparse_zero_med = torch.zeros((10, 8), dtype=torch.float32)
    sparse_zero_med[0, :] = 100.0

    # Non-finite tensor with exact zeros, NaN, +Inf, -Inf.
    nf = torch.tensor(
        [[0.0, float("nan"), 1.0], [float("inf"), -float("inf"), 0.0]],
        dtype=torch.float32,
    )

    tensors = {
        "out_rows.weight": mat,
        "out_cols.weight": mat_col,
        "sparse_zero_med.weight": sparse_zero_med,
        "scalar": torch.tensor(3.5, dtype=torch.float32),
        "layer.bias": torch.tensor([0.0, 3.0, -4.0], dtype=torch.float32),
        "layer.layernorm.weight": torch.ones(16, dtype=torch.float32),
        "vec": torch.arange(8, dtype=torch.float32),
        "conv.weight": torch.randn(12, 4, 3, 3),
        "moe.weight": torch.randn(4, 8, 6),
        "empty_1d": torch.empty(0, dtype=torch.float32),
        "empty_2d": torch.empty(0, 4, dtype=torch.float32),
        "zeros_2d": torch.zeros(8, 8, dtype=torch.float32),
        "nonfinite": nf,
    }
    path = _write_safetensors(tmp_path / "edges.safetensors", tensors)

    with arah.donor.open(path, budget_bytes=4 * 1024 * 1024) as donor:
        rec = inspect(donor, spectrum="topk", k=8, seed=9)
        by_name = {u.name: u for u in rec.units}

        # Outlier rows capped at 16, ranked by descending norm.
        u_rows = by_name["out_rows.weight"]
        assert len(u_rows.stats.row_outlier_channels) == 16
        assert u_rows.stats.row_outlier_channels == tuple(reversed(outlier_rows_in[-16:]))
        assert u_rows.stats.row_norm_quantiles is not None
        assert set(u_rows.stats.row_norm_quantiles) == {"p0", "p50", "p90", "p99", "p100"}

        # Outlier cols ranked descending: col 7 (norm larger) before col 19.
        u_cols = by_name["out_cols.weight"]
        assert u_cols.stats.col_outlier_channels == (7, 19)

        # Median == 0 -> no outliers flagged.
        u_zm = by_name["sparse_zero_med.weight"]
        assert u_zm.stats.row_norm_quantiles is not None
        assert u_zm.stats.row_norm_quantiles["p50"] == 0.0
        assert u_zm.stats.row_outlier_channels == ()

        # 0D scalar
        u_sc = by_name["scalar"]
        assert u_sc.kind == "scalar"
        assert u_sc.shape == ()
        assert u_sc.n_params == 1
        assert u_sc.stats.fro_norm == 3.5
        assert u_sc.stats.rms == 3.5
        assert u_sc.stats.max_abs == 3.5
        assert u_sc.stats.row_norm_quantiles is None
        assert u_sc.stats.singular_values == ()
        assert u_sc.method["svd_kind"] == "none"

        # 1D bias, norm, vector
        u_b = by_name["layer.bias"]
        assert u_b.kind == "bias"
        assert math.isclose(u_b.stats.zero_fraction, 1.0 / 3.0, rel_tol=1e-12)
        assert u_b.stats.fro_norm == 5.0
        assert u_b.stats.max_abs == 4.0
        assert u_b.stats.row_norm_quantiles is None
        assert by_name["layer.layernorm.weight"].kind == "norm"
        assert by_name["vec"].kind == "vector"

        # 4D conv and 3D tensor flattened cleanly to (out, in)
        u_conv = by_name["conv.weight"]
        assert u_conv.kind == "conv"
        assert u_conv.stats.row_norm_quantiles is not None
        assert u_conv.stats.col_norm_quantiles is not None
        assert len(u_conv.stats.singular_values) == 8

        u_moe = by_name["moe.weight"]
        assert u_moe.kind == "tensor"
        assert len(u_moe.stats.singular_values) == 4  # min(4, 48) == 4

        # Empty tensors
        for ename in ("empty_1d", "empty_2d"):
            ue = by_name[ename]
            assert ue.n_params == 0
            assert ue.stats.zero_fraction == 0.0
            assert ue.stats.nonfinite_count == 0
            assert ue.stats.fro_norm is None
            assert ue.stats.rms is None
            assert ue.stats.max_abs is None
            assert ue.stats.row_norm_quantiles is None
            assert ue.stats.singular_values == ()
            assert ue.method["svd_kind"] == "none"

        # All-zero 2D tensor
        uz = by_name["zeros_2d"]
        assert uz.stats.zero_fraction == 1.0
        assert uz.stats.fro_norm == 0.0
        assert uz.stats.rms == 0.0
        assert uz.stats.max_abs == 0.0
        assert uz.stats.row_norm_quantiles == {
            "p0": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "p99": 0.0,
            "p100": 0.0,
        }
        assert uz.stats.row_outlier_channels == ()
        assert uz.stats.singular_values == (0.0,) * 8
        assert uz.stats.stable_rank is None
        assert uz.stats.effective_rank is None
        assert uz.stats.power_law_alpha is None

        # Non-finite tensor: exact counts, None norms/spectrum, canonical JSON round-trips!
        unf = by_name["nonfinite"]
        assert unf.stats.nonfinite_count == 3
        assert math.isclose(unf.stats.zero_fraction, 2.0 / 6.0, rel_tol=1e-12)
        assert unf.stats.fro_norm is None
        assert unf.stats.rms is None
        assert unf.stats.max_abs is None
        assert unf.stats.row_norm_quantiles is None
        assert unf.stats.singular_values == ()
        assert unf.method["svd_kind"] == "none"

        # Entire record including NaN/Inf/empty/zero round-trips through canonical JSON cleanly.
        encoded = canonical_dumps(rec.to_json())
        assert InspectionRecord.from_json(canonical_loads(encoded)) == rec


# --------------------------------------------------------------------------- additional rigor tests


def test_power_law_alpha_synthetic_and_degenerate(tmp_path: Path) -> None:
    """Clauset MLE recovers synthetic Pareto alpha and returns None on flat/small spectra."""
    gen = torch.Generator().manual_seed(77)

    def _make_pareto_matrix(n: int, alpha_true: float) -> torch.Tensor:
        u_q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
        v_q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
        u_rand = torch.rand(n, generator=gen, dtype=torch.float64).clamp(min=1e-9, max=1.0 - 1e-9)
        eigs = (1.0 - u_rand).pow(-1.0 / (alpha_true - 1.0))
        sv = torch.sqrt(eigs)
        return (u_q * sv) @ v_q.T

    tensors = {
        "pl_2_2": _make_pareto_matrix(160, 2.2),
        "pl_3_5": _make_pareto_matrix(160, 3.5),
        "identity": torch.eye(64, dtype=torch.float64),
        "tiny": torch.randn(8, 8, generator=gen, dtype=torch.float64),
    }
    path = _write_safetensors(tmp_path / "pl.safetensors", tensors)

    with arah.donor.open(path, budget_bytes=8 * 1024 * 1024) as donor:
        rec = inspect(donor, spectrum="full", seed=5)
        by_name = {u.name: u for u in rec.units}

        a22 = by_name["pl_2_2"].stats.power_law_alpha
        a35 = by_name["pl_3_5"].stats.power_law_alpha
        assert a22 is not None
        assert a35 is not None
        assert abs(a22 - 2.2) < 0.35
        assert abs(a35 - 3.5) < 0.55
        assert a35 > a22

        # Identity has flat spectrum -> None (no 1e16 blowup), stable & effective rank == 64.
        uid = by_name["identity"]
        assert uid.stats.power_law_alpha is None
        assert uid.stats.stable_rank is not None
        assert abs(uid.stats.stable_rank - 64.0) < 1e-6
        assert uid.stats.effective_rank is not None
        assert abs(uid.stats.effective_rank - 64.0) < 1e-6

        # Tiny 8x8 has < 10 eigenvalues -> None.
        assert by_name["tiny"].stats.power_law_alpha is None


def test_randomized_vs_exact_svd_labeling_and_accuracy(tmp_path: Path) -> None:
    """Large topk uses HMT randomized SVD labelled 'approximate'; full uses exact SVD."""
    gen = torch.Generator().manual_seed(19)
    # 160x160 matrix with clear decaying spectrum (rank 4 signal + small noise).
    u, _ = torch.linalg.qr(torch.randn(160, 4, generator=gen, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(160, 4, generator=gen, dtype=torch.float64))
    signal = (u * torch.tensor([20.0, 12.0, 6.0, 3.0], dtype=torch.float64)) @ v.T
    w = signal + 0.01 * torch.randn(160, 160, generator=gen, dtype=torch.float64)

    path = _write_safetensors(tmp_path / "svd.safetensors", {"big.weight": w})
    with arah.donor.open(path, budget_bytes=8 * 1024 * 1024) as donor:
        rec_rand = inspect(donor, spectrum="topk", k=8, seed=101)
        rec_full = inspect(donor, spectrum="full", k=8, seed=101)
        rec_none = inspect(donor, spectrum="none", k=8, seed=101)

        ur = rec_rand.units[0]
        uf = rec_full.units[0]
        un = rec_none.units[0]

        assert ur.method["svd_kind"] == "randomized"
        assert ur.method["oversampling"] > 0
        assert ur.method["n_iter"] > 0
        assert ur.method["dtype"] == "float64"
        assert ur.labels == ("descriptive", "approximate")
        assert rec_rand.labels == ("descriptive", "approximate")
        assert len(ur.stats.singular_values) == 8
        assert ur.stats.effective_rank is None
        assert ur.stats.power_law_alpha is None

        assert uf.method["svd_kind"] == "exact"
        assert uf.method["oversampling"] == 0
        assert uf.method["n_iter"] == 0
        assert uf.method["dtype"] == "float64"
        assert uf.labels == ("descriptive",)
        assert rec_full.labels == ("descriptive",)
        assert len(uf.stats.singular_values) == 160
        assert uf.stats.effective_rank is not None

        # Top-4 singular values from randomized SVD match exact SVD tightly.
        for s_r, s_f in zip(
            ur.stats.singular_values[:4], uf.stats.singular_values[:4], strict=True
        ):
            assert math.isclose(s_r, s_f, rel_tol=1e-4)
        assert ur.stats.stable_rank is not None
        assert uf.stats.stable_rank is not None
        assert math.isclose(ur.stats.stable_rank, uf.stats.stable_rank, rel_tol=1e-4)

        assert un.method["svd_kind"] == "none"
        assert un.method["dtype"] is None
        assert un.stats.singular_values == ()
        assert un.labels == ("descriptive",)
        assert rec_none.labels == ("descriptive",)


def test_dtypes_and_extreme_scales(tmp_path: Path) -> None:
    """Inspect handles fp16, bf16, fp8, ints, bool, complex64/128, and 1e308/1e-300 scales."""
    gen = torch.Generator().manual_seed(31)
    # Use torch.save (zip checkpoint) so complex64/complex128 are also tested directly!
    sd = {
        "fp16": torch.randn(16, 12, generator=gen).to(torch.float16),
        "bf16": torch.randn(16, 12, generator=gen).to(torch.bfloat16),
        "fp8": torch.randn(16, 12, generator=gen).to(torch.float8_e4m3fn),
        "i8": torch.randint(-100, 100, (16, 12), dtype=torch.int8, generator=gen),
        "i64": torch.randint(-1000, 1000, (12, 12), dtype=torch.int64, generator=gen),
        "u8": torch.randint(0, 255, (12, 12), dtype=torch.uint8, generator=gen),
        "b": torch.tensor([[True, False], [False, True]], dtype=torch.bool),
        "c64": torch.complex(
            torch.randn(12, 10, generator=gen), torch.randn(12, 10, generator=gen)
        ).to(torch.complex64),
        "c128": torch.complex(
            torch.randn(12, 10, generator=gen, dtype=torch.float64),
            torch.randn(12, 10, generator=gen, dtype=torch.float64),
        ),
        "tiny_scale": torch.full((4, 4), 1e-300, dtype=torch.float64),
        "huge_scale": torch.full((4, 4), 1e308, dtype=torch.float64),
    }
    ckpt = tmp_path / "dtypes.pt"
    torch.save(sd, ckpt)

    with arah.donor.open(ckpt, budget_bytes=4 * 1024 * 1024) as donor:
        rec = inspect(donor, spectrum="full", seed=13)
        by_name = {u.name: u for u in rec.units}

        assert by_name["c64"].method["dtype"] == "complex128"
        assert by_name["c128"].method["dtype"] == "complex128"
        assert by_name["c128"].stats.stable_rank is not None
        assert by_name["c128"].stats.effective_rank is not None

        assert by_name["b"].stats.zero_fraction == 0.5
        assert by_name["b"].stats.fro_norm == math.sqrt(2.0)

        # Extreme scales do not crash, underflow, or overflow stable_rank!
        u_tiny = by_name["tiny_scale"]
        assert u_tiny.stats.stable_rank is not None
        assert abs(u_tiny.stats.stable_rank - 1.0) < 1e-9

        u_huge = by_name["huge_scale"]
        assert u_huge.stats.stable_rank is not None
        assert abs(u_huge.stats.stable_rank - 1.0) < 1e-9

        # Full record including inf fro_norm of huge_scale round-trips bit-exactly!
        encoded = canonical_dumps(rec.to_json())
        assert InspectionRecord.from_json(canonical_loads(encoded)) == rec


def test_layout_logical_units_and_exposed_representations(tmp_path: Path) -> None:
    """inspect() works on layout-wrapped logical units and records representation hints."""
    gen = torch.Generator().manual_seed(44)
    tensors = {
        "layers.0.self_attn.qkv.weight": torch.randn(48, 16, generator=gen),  # 4h * 4d * 3
        "layers.0.mlp.gate_up.weight": torch.randn(32, 16, generator=gen),
        "layers.0.moe.experts.weight": torch.randn(4, 16, 16, generator=gen),
        "evoformer.pair_proj.weight": torch.randn(16, 16, generator=gen),
        "tok_embeddings.weight": torch.randn(64, 16, generator=gen),
    }
    path = _write_safetensors(tmp_path / "layout.safetensors", tensors)

    with arah.donor.open(path, budget_bytes=2 * 1024 * 1024) as base:
        donor = base.with_layout(
            fused_qkv("*.qkv.weight", heads=4, head_dim=4),
            gate_up_glu("*.gate_up.weight"),
            moe_expert_stack("*.experts.weight", n_experts=4),
        )
        chosen = [
            "layers.0.self_attn.qkv.weight#q",
            "layers.0.self_attn.qkv.weight#k.h1",
            "layers.0.mlp.gate_up.weight#gate",
            "layers.0.moe.experts.weight#expert2",
            "evoformer.pair_proj.weight",
            "tok_embeddings.weight",
        ]
        rec = inspect(donor, units=chosen, spectrum="topk", k=8, seed=7)
        assert donor.resident_bytes() == 0
        by_name = {u.name: u for u in rec.units}

        uq = by_name["layers.0.self_attn.qkv.weight#q"]
        assert uq.shape == (16, 16)
        assert "attention_query" in uq.exposed_representations

        uk1 = by_name["layers.0.self_attn.qkv.weight#k.h1"]
        assert uk1.shape == (4, 16)
        assert "attention_key" in uk1.exposed_representations

        ug = by_name["layers.0.mlp.gate_up.weight#gate"]
        assert ug.shape == (16, 16)
        assert "glu_gate" in ug.exposed_representations

        ue2 = by_name["layers.0.moe.experts.weight#expert2"]
        assert ue2.shape == (1, 16, 16)
        assert "moe_expert" in ue2.exposed_representations

        assert "pair_2d" in by_name["evoformer.pair_proj.weight"].exposed_representations
        assert by_name["tok_embeddings.weight"].kind == "embedding"
        assert "token_1d" in by_name["tok_embeddings.weight"].exposed_representations


def test_markdown_sanitization_hostile_names(tmp_path: Path) -> None:
    """Control chars, ANSI escapes, newlines, and Markdown pipes in names are sanitized."""
    hostile = "bad|name\n|injected|row|\r\t\x1b[31mRED\x1b[0m`tick`\x00end"
    path = _write_safetensors(tmp_path / "hostile.safetensors", {hostile: torch.ones(4, 4)})

    with arah.donor.open(path, budget_bytes=1024 * 1024) as donor:
        rec = inspect(donor, spectrum="none", seed=0)
        md = rec.to_markdown()
        assert "\x1b" not in md
        assert "\x00" not in md
        assert "\r" not in md
        assert "\t" not in md
        # Exactly 5 header lines + 1 data row (no injected line breaks!).
        lines = md.splitlines()
        assert len(lines) == 6
        assert lines[5].startswith("| ")
        assert "\\|" in lines[5]
        assert "\\x1b" in lines[5]
        assert "\\x0a" in lines[5]


def test_invalid_arguments_and_closed_donor(tmp_path: Path) -> None:
    """All invalid arguments and closed donors raise DonorError."""
    path = _write_safetensors(tmp_path / "small.safetensors", {"w": torch.ones(4, 4)})

    with pytest.raises(DonorError):
        inspect("not-a-donor", seed=0)  # type: ignore[arg-type]

    donor = arah.donor.open(path, budget_bytes=1024 * 1024)
    try:
        with pytest.raises(DonorError):
            inspect(donor, spectrum="invalid", seed=0)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            inspect(donor, k=0, seed=0)
        with pytest.raises(DonorError):
            inspect(donor, k=True, seed=0)
        with pytest.raises(DonorError):
            inspect(donor, seed=True)
        with pytest.raises(DonorError):
            inspect(donor, seed=1.5)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            inspect(donor, seed="0")  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            inspect(donor, seed=0, max_rows=-1)
        with pytest.raises(DonorError):
            inspect(donor, seed=0, max_rows=True)
        with pytest.raises(DonorError):
            inspect(donor, units="w", seed=0)
        with pytest.raises(DonorError):
            inspect(donor, units=[123], seed=0)  # type: ignore[list-item]
        with pytest.raises(DonorError):
            inspect(donor, units=["missing"], seed=0)
        with pytest.raises(DonorError):
            inspect(donor, units=["w", "w"], seed=0)

        # Empty units sequence is valid.
        empty_rec = inspect(donor, units=[], seed=0)
        assert empty_rec.units == ()
        assert empty_rec.omitted_units == 0
        assert empty_rec.forward_passes_used == 0
        assert empty_rec.labels == ("descriptive",)

        with pytest.raises(DonorError):
            empty_rec.to_markdown(max_rows=-1)
        with pytest.raises(DonorError):
            empty_rec.to_markdown(max_chars=-1)
        with pytest.raises(DonorError):
            empty_rec.to_markdown(max_chars=True)
    finally:
        donor.close()

    with pytest.raises(DonorError) as exc_info:
        inspect(donor, seed=0)
    assert exc_info.value.code == "donor.closed"


def test_from_json_strict_hostile_payloads(tmp_path: Path) -> None:
    """from_json strictly rejects unknown keys, wrong types, non-zero forwards, bad labels, NaN."""
    path = _write_safetensors(tmp_path / "ok.safetensors", {"w": torch.randn(8, 8)})
    with arah.donor.open(path, budget_bytes=1024 * 1024) as donor:
        base_js = inspect(donor, spectrum="full", seed=0).to_json()

    def _mutate(fn: Any) -> dict[str, Any]:
        d = copy.deepcopy(base_js)
        fn(d)
        return d

    hostile_cases: list[Any] = [
        "not-a-dict",
        _mutate(lambda d: d.__setitem__("status", "ok")),
        _mutate(lambda d: d.__setitem__("claim", "good")),
        _mutate(lambda d: d.pop("omitted_units")),
        _mutate(lambda d: d.__setitem__("forward_passes_used", 1)),
        _mutate(lambda d: d.__setitem__("forward_passes_used", False)),
        _mutate(lambda d: d.__setitem__("seed", True)),
        _mutate(lambda d: d.__setitem__("k", 0)),
        _mutate(lambda d: d.__setitem__("spectrum", "all")),
        _mutate(lambda d: d.__setitem__("labels", [])),
        _mutate(lambda d: d.__setitem__("labels", ["descriptive", "approximate"])),
        _mutate(lambda d: d["units"][0].__setitem__("labels", ["other"])),
        _mutate(lambda d: d["units"][0].__setitem__("labels", ["descriptive", "approximate"])),
        _mutate(lambda d: d["units"][0].__setitem__("n_params", 999)),
        _mutate(lambda d: d["units"][0].__setitem__("dtype", "float99")),
        _mutate(lambda d: d["units"][0]["stats"].__setitem__("fro_norm", float("nan"))),
        _mutate(lambda d: d["units"][0]["stats"].__setitem__("fro_norm", -1.0)),
        _mutate(lambda d: d["units"][0]["stats"].__setitem__("zero_fraction", 1.5)),
        _mutate(lambda d: d["units"][0]["stats"].__setitem__("nonfinite_count", True)),
        _mutate(lambda d: d["units"][0]["stats"].__setitem__("singular_values", [1.0, 2.0])),
        _mutate(
            lambda d: d["units"][0]["stats"].__setitem__("row_outlier_channels", list(range(17)))
        ),
        _mutate(lambda d: d["units"][0]["stats"].__setitem__("row_outlier_channels", [1, 1])),
        _mutate(
            lambda d: d["units"][0]["stats"]["row_norm_quantiles"].__setitem__("p50", 999999.0)
        ),
        _mutate(lambda d: d["units"][0]["method"].__setitem__("svd_kind", "magic")),
        _mutate(lambda d: d["units"][0]["method"].__setitem__("extra", 1)),
        _mutate(lambda d: d["units"].append(copy.deepcopy(d["units"][0]))),  # duplicate unit
    ]

    for payload in hostile_cases:
        with pytest.raises(DonorError):
            InspectionRecord.from_json(payload)

    # Direct dataclass validation also raises DonorError on bad inputs.
    with pytest.raises(DonorError):
        UnitStats.from_json({})
    with pytest.raises(DonorError):
        UnitSummary.from_json({})


def test_randomized_svd_rectangular_and_complex_and_roundtrip(tmp_path: Path) -> None:
    """Randomized SVD handles tall, wide, and complex matrices and strict JSON round-trip."""
    gen = torch.Generator().manual_seed(55)
    # Wide (140, 180) and tall (180, 140) real + (140, 160) complex64 matrices (> max(4*8, 64)).
    u_w, _ = torch.linalg.qr(torch.randn(140, 3, generator=gen, dtype=torch.float64))
    v_w, _ = torch.linalg.qr(torch.randn(180, 3, generator=gen, dtype=torch.float64))
    wide = (u_w * torch.tensor([15.0, 9.0, 4.0], dtype=torch.float64)) @ v_w.T
    tall = wide.T.contiguous()

    u_c_re = torch.randn(140, 2, generator=gen)
    u_c_im = torch.randn(140, 2, generator=gen)
    v_c_re = torch.randn(160, 2, generator=gen)
    v_c_im = torch.randn(160, 2, generator=gen)
    cmat = torch.complex(u_c_re, u_c_im) @ torch.complex(v_c_re, v_c_im).mH

    ckpt = tmp_path / "rect_complex.pt"
    torch.save({"wide": wide, "tall": tall, "cmat": cmat}, ckpt)

    with arah.donor.open(ckpt, budget_bytes=8 * 1024 * 1024) as donor:
        rec = inspect(donor, spectrum="topk", k=8, seed=21)
        assert rec.labels == ("descriptive", "approximate")
        by_name = {u.name: u for u in rec.units}

        for name in ("wide", "tall"):
            u = by_name[name]
            assert u.method["svd_kind"] == "randomized"
            assert u.labels == ("descriptive", "approximate")
            assert math.isclose(u.stats.singular_values[0], 15.0, rel_tol=1e-4)
            assert math.isclose(u.stats.singular_values[1], 9.0, rel_tol=1e-4)
            assert math.isclose(u.stats.singular_values[2], 4.0, rel_tol=1e-4)

        uc = by_name["cmat"]
        assert uc.method["svd_kind"] == "randomized"
        assert uc.method["dtype"] == "complex128"
        assert uc.stats.stable_rank is not None
        assert uc.stats.stable_rank <= 2.5

        # Randomized record round-trips cleanly; stripping 'approximate' is rejected!
        js = rec.to_json()
        assert InspectionRecord.from_json(canonical_loads(canonical_dumps(js))) == rec

        bad_no_approx = copy.deepcopy(js)
        bad_no_approx["units"][0]["labels"] = ["descriptive"]
        with pytest.raises(DonorError):
            InspectionRecord.from_json(bad_no_approx)

        bad_no_dtype = copy.deepcopy(js)
        bad_no_dtype["units"][0]["method"]["dtype"] = None
        with pytest.raises(DonorError):
            InspectionRecord.from_json(bad_no_dtype)


def test_strided_shared_state_dict_and_untruncated_markdown(tmp_path: Path) -> None:
    """inspect() handles non-contiguous, transposed, zero-stride, and exotic dtypes in zip."""
    from tests.donor.fixtures import shared_state_dict

    ckpt = tmp_path / "shared.pt"
    torch.save(shared_state_dict(), ckpt)

    with arah.donor.open(ckpt, budget_bytes=1024 * 1024) as donor:
        rec = inspect(donor, spectrum="topk", k=4, seed=3)
        assert donor.resident_bytes() == 0
        assert len(rec.units) == 12
        assert rec.omitted_units == 0

        # Untruncated markdown does NOT include omitted footer.
        md_full = rec.to_markdown(max_rows=200, max_chars=20_000)
        assert "more units omitted" not in md_full

        # Character-budget truncation omits remaining units cleanly with exact count.
        md_cut = rec.to_markdown(max_rows=200, max_chars=600)
        assert len(md_cut) <= 600
        shown = [ln for ln in md_cut.splitlines()[5:] if ln.startswith("| ")]
        assert len(shown) < 12
        assert md_cut.endswith(f"... ({12 - len(shown)} more units omitted)")

        # Base and alias have identical stats; transposed swaps row/col quantiles cleanly.
        by_name = {u.name: u for u in rec.units}
        assert by_name["base"].stats == by_name["alias"].stats
        assert (
            by_name["base"].stats.row_norm_quantiles
            == by_name["transposed"].stats.col_norm_quantiles
        )
        assert (
            by_name["base"].stats.col_norm_quantiles
            == by_name["transposed"].stats.row_norm_quantiles
        )


def test_power_law_alpha_large_spectrum_grid_refinement() -> None:
    """Large-N spectrum (> 512 eigenvalues) exercises coarse grid + local exact refinement."""
    from arah.donor.inspect import _power_law_alpha

    gen = torch.Generator().manual_seed(88)
    u = torch.rand(700, generator=gen, dtype=torch.float64).clamp(min=1e-9, max=1.0 - 1e-9)
    true_alpha = 2.6
    eigs = (1.0 - u).pow(-1.0 / (true_alpha - 1.0))
    sv = torch.sqrt(eigs)
    est = _power_law_alpha(sv, 700)
    assert est is not None
    assert abs(est - true_alpha) < 0.25
