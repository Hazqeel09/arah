"""Tests for typed ArchOp mutations and CertifiedShortcutRouter."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest
import torch

from arah.arch.ops import (
    CertifiedShortcutRouter,
    add_ridge_skip,
    attach_exact_branch,
    attach_retrieval_memory_track,
    evaluate_certified_shortcut,
    ffn_to_glu,
    insert_pocs_circuit,
    kq_svd_compress,
    matched_random_arch_op,
    mha_to_mla,
)
from arah.arch.spec import ArchSpec, BlockSpec, ModalitySpec, build_module
from arah.errors import ArchError


def _simple_spec() -> ArchSpec:
    return ArchSpec(
        name="base_net",
        modalities=(ModalitySpec("x", 16, "generic"),),
        nodes=(
            BlockSpec("enc", "linear", ("x",), 16, 16),
            BlockSpec("mid", "mlp", ("enc",), 16, 16, config={"hidden_dim": 24}),
            BlockSpec("head", "linear", ("mid",), 16, 8),
        ),
        output_node="head",
    )


class TestWeightFactorizationOps:
    def test_kq_svd_compress_exact_and_truncated(self) -> None:
        rng = np.random.default_rng(7)
        w_q = rng.standard_normal((12, 16))
        w_k = rng.standard_normal((12, 14))
        prod = w_q.T @ w_k
        svals = np.linalg.svd(prod, compute_uv=False)

        full = kq_svd_compress(w_q, w_k, rank=14)
        assert full.frobenius_error == pytest.approx(0.0, abs=1e-11)
        assert full.spectral_error == pytest.approx(0.0, abs=1e-11)
        assert full.retained_energy_ratio == pytest.approx(1.0, abs=1e-11)
        assert np.allclose(full.w_q_compressed.T @ full.w_k_compressed, prod, atol=1e-10)
        assert not full.w_q_compressed.flags.writeable

        trunc = kq_svd_compress(w_q, w_k, rank=5)
        recon = trunc.w_q_compressed.T @ trunc.w_k_compressed
        actual_frob = float(np.linalg.norm(prod - recon, ord="fro"))
        actual_spec = float(np.linalg.norm(prod - recon, ord=2))
        expected_frob = float(np.linalg.norm(svals[5:]))
        assert trunc.frobenius_error == pytest.approx(expected_frob, rel=1e-10)
        assert actual_frob == pytest.approx(trunc.frobenius_error, rel=1e-10)
        assert trunc.spectral_error == pytest.approx(float(svals[5]), rel=1e-10)
        assert actual_spec == pytest.approx(trunc.spectral_error, rel=1e-10)
        assert trunc.compression_ratio > 1.0
        json.dumps(trunc.to_json(), allow_nan=False)

    def test_kq_svd_compress_extreme_scales_no_warnings(self) -> None:
        rng = np.random.default_rng(11)
        base_q = rng.standard_normal((8, 10))
        base_k = rng.standard_normal((8, 10))

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res_cancel = kq_svd_compress(base_q * 1e200, base_k * 1e-200, rank=4)
            ref = kq_svd_compress(base_q, base_k, rank=4)
            assert res_cancel.frobenius_error == pytest.approx(ref.frobenius_error, rel=1e-10)
            assert res_cancel.relative_frobenius_error == pytest.approx(
                ref.relative_frobenius_error, rel=1e-10
            )

            res_small = kq_svd_compress(base_q * 1e-200, base_k * 1.0, rank=4)
            assert res_small.relative_frobenius_error == pytest.approx(
                ref.relative_frobenius_error, rel=1e-10
            )

            # Rank-1 at 1e308 has exact zero truncation error
            u = np.ones((4, 6), dtype=np.float64) * 1e307
            v = np.ones((4, 6), dtype=np.float64)
            res_huge = kq_svd_compress(u, v, rank=1)
            assert res_huge.frobenius_error <= 1e-10 * 1e308

    def test_mha_to_mla_exact_ratio_and_errors(self) -> None:
        rng = np.random.default_rng(19)
        w_k = rng.standard_normal((32, 48))
        w_v = rng.standard_normal((32, 48))

        res = mha_to_mla(w_k, w_v, latent_dim_dc=8)
        assert res.w_dkv.shape == (8, 48)
        assert res.w_uk.shape == (32, 8)
        assert res.w_uv.shape == (32, 8)
        assert res.kv_cache_compression_ratio == pytest.approx((2 * 32) / 8)

        k_err = float(np.linalg.norm(w_k - res.w_uk @ res.w_dkv, ord="fro"))
        v_err = float(np.linalg.norm(w_v - res.w_uv @ res.w_dkv, ord="fro"))
        assert res.k_frobenius_error == pytest.approx(k_err, rel=1e-10)
        assert res.v_frobenius_error == pytest.approx(v_err, rel=1e-10)
        assert math.hypot(k_err, v_err) == pytest.approx(res.joint_frobenius_error, rel=1e-10)
        assert not res.w_dkv.flags.writeable
        json.dumps(res.to_json(), allow_nan=False)

        # Extreme scales without RuntimeWarning
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res_hi = mha_to_mla(w_k * 1e200, w_v * 1e200, latent_dim_dc=8)
            assert res_hi.relative_frobenius_error == pytest.approx(
                res.relative_frobenius_error, rel=1e-10
            )
            res_lo = mha_to_mla(w_k * 1e-200, w_v * 1e-200, latent_dim_dc=8)
            assert res_lo.relative_frobenius_error == pytest.approx(
                res.relative_frobenius_error, rel=1e-10
            )
            res_308 = mha_to_mla(
                np.ones((4, 6), dtype=np.float64) * 1e307,
                np.ones((4, 6), dtype=np.float64) * 1e307,
                latent_dim_dc=1,
            )
            assert np.isfinite(res_308.w_dkv).all()
            assert np.isfinite(res_308.w_uk).all()

    @pytest.mark.parametrize("activation", ["silu", "gelu", "relu"])
    def test_ffn_to_glu_exact_zero_error(self, activation: str) -> None:
        rng = np.random.default_rng(23)
        w_in = rng.standard_normal((20, 12))
        w_out = rng.standard_normal((12, 20))
        b_in = rng.standard_normal((20,))
        b_out = rng.standard_normal((12,))
        probes = rng.standard_normal((16, 12))

        res = ffn_to_glu(
            w_in,
            w_out,
            b_in=b_in,
            b_out=b_out,
            activation=activation,  # type: ignore[arg-type]
            probe_inputs=probes,
        )
        assert res.max_abs_err == 0.0
        assert res.exact_equivalent is True
        assert np.array_equal(res.w_gate, w_in)
        assert np.array_equal(res.w_up, np.zeros_like(w_in))
        assert np.array_equal(res.b_up, np.ones((20,)))
        assert np.array_equal(res.w_down, w_out)
        json.dumps(res.to_json(), allow_nan=False)

    def test_factorization_validation_rejections(self) -> None:
        a = np.ones((4, 6))
        b = np.ones((5, 6))
        with pytest.raises(ArchError) as e1:
            kq_svd_compress(a, b, rank=2)
        assert e1.value.code == "arch.dim_mismatch"
        with pytest.raises(ArchError):
            kq_svd_compress(a, a, rank=0)
        with pytest.raises(ArchError):
            kq_svd_compress(a, a, rank=True)  # type: ignore[arg-type]
        with pytest.raises(ArchError):
            mha_to_mla(np.ones((4, 6)), np.ones((4, 5)), latent_dim_dc=2)
        with pytest.raises(ArchError):
            ffn_to_glu(np.ones((4, 6)), np.ones((6, 5)))
        with pytest.raises(ArchError):
            ffn_to_glu(np.array([[float("nan"), 1.0]]), np.ones((2, 1)))


class TestGraphArchOps:
    def test_add_ridge_skip_preserves_initial_output(self) -> None:
        base = _simple_spec()
        mut = add_ridge_skip(base, "mid", new_node_id="mid_ridge", hidden_dim=12)
        assert mut.digest != base.digest
        assert mut.total_params() > base.total_params()

        m_base = build_module(base, seed=0)
        m_mut = build_module(mut, seed=0)
        # Copy shared blocks so only the zero-init ridge skip differs
        for nid in ("enc", "mid", "head"):
            m_mut.blocks[nid].load_state_dict(m_base.blocks[nid].state_dict())

        x = torch.randn(4, 16)
        with torch.no_grad():
            assert torch.equal(m_mut(x), m_base(x))

    def test_attach_exact_branch_bit_identical_when_gate_zero(self) -> None:
        base = _simple_spec()
        mut = attach_exact_branch(base, "mid", branch_node_id="mid_exact", gate_init=0.0)
        m_base = build_module(base, seed=5)
        m_mut = build_module(mut, seed=5)
        for nid in ("enc", "mid", "head"):
            m_mut.blocks[nid].load_state_dict(m_base.blocks[nid].state_dict())

        x = torch.randn(4, 16)
        with torch.no_grad():
            y_base = m_base(x)
            y_zero = m_mut(x)
            assert torch.equal(y_zero, y_base)

            # Opening gate changes output
            m_mut.blocks["mid_exact"].gate.fill_(0.5)
            y_open = m_mut(x)
            assert not torch.allclose(y_open, y_base)

    def test_insert_pocs_circuit_zero_added_params(self) -> None:
        base = _simple_spec()
        mut = insert_pocs_circuit(
            base,
            "head",
            circuit_node_id="head_pocs",
            n_iters=6,
            box_low=-0.25,
            box_high=0.25,
        )
        assert mut.total_params() == base.total_params()
        assert mut.output_node == "head_pocs"
        mod = build_module(mut, seed=1)
        assert sum(p.numel() for p in mod.parameters()) == base.total_params()
        y = mod(torch.randn(5, 16) * 20.0)
        assert float(y.abs().max().item()) <= 0.25 + 1e-6

    def test_attach_retrieval_memory_track(self) -> None:
        base = _simple_spec()
        mut = attach_retrieval_memory_track(
            base,
            "mid",
            memory_node_id="mem_track",
            memory_dim=20,
            n_heads=4,
            memory_slots=32,
        )
        mod = build_module(mut, seed=2)
        assert sum(p.numel() for p in mod.parameters()) == mut.total_params()
        # Corpus slots live in external buffer, not trainable reasoning parameters
        mut_big_corpus = attach_retrieval_memory_track(
            base,
            "mid",
            memory_node_id="mem_track",
            memory_dim=20,
            n_heads=4,
            memory_slots=512,
        )
        assert mut_big_corpus.total_params() == mut.total_params()
        y = mod(torch.randn(2, 3, 16))
        assert y.shape == (2, 3, 8)

    def test_matched_random_arch_op(self) -> None:
        base = _simple_spec()
        ctrl0 = matched_random_arch_op(base, seed=0)
        ctrl1 = matched_random_arch_op(base, seed=1)
        assert ctrl0.digest != base.digest
        assert ctrl0.total_params() <= math.ceil(base.total_params() * 1.10)
        assert ctrl0 == matched_random_arch_op(base, seed=0)
        # Executable on identical inputs
        m = build_module(ctrl0, seed=0)
        assert m(torch.randn(2, 16)).shape == (2, 8)
        assert ctrl1.digest != base.digest

        # Minimal linear-only spec also produces a distinct matched control
        minimal = ArchSpec(
            name="tiny",
            modalities=(ModalitySpec("x", 4),),
            nodes=(BlockSpec("lin", "linear", ("x",), 4, 4),),
            output_node="lin",
        )
        ctrl_min = matched_random_arch_op(minimal, seed=0)
        assert ctrl_min.digest != minimal.digest
        assert ctrl_min.total_params() == minimal.total_params()


class TestCertifiedShortcutRouter:
    def test_certified_routing_economics_and_honest_accounting(self) -> None:
        torch.manual_seed(0)
        # Create a clean separate fast model that doesn't share parameters with ref
        fast_only = torch.nn.Linear(8, 4)

        class _IndependentFast(torch.nn.Module):
            def __init__(self, lin: torch.nn.Linear, ref_w: torch.Tensor, ref_b: torch.Tensor):
                super().__init__()
                self.lin = lin
                self.register_buffer("ref_w", ref_w.clone())
                self.register_buffer("ref_b", ref_b.clone())

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.linear(x, self.ref_w, self.ref_b) + 0.10 * torch.tanh(
                    self.lin(x)
                )

        ref_lin = torch.nn.Linear(8, 4)
        with torch.no_grad():
            ref_lin.weight.copy_(torch.eye(4, 8))
            ref_lin.bias.zero_()
        fast = _IndependentFast(fast_only, ref_lin.weight, ref_lin.bias)

        # Build inputs: half high-margin (> 0.30 -> fast path), half near-tie (< 0.30 -> fallback)
        high_margin = torch.zeros(6, 8)
        for i in range(6):
            high_margin[i, i % 4] = 5.0
        low_margin = torch.zeros(4, 8)
        for i in range(4):
            low_margin[i, 0] = 1.0
            low_margin[i, 1] = 0.95
        batch = torch.cat([high_margin, low_margin], dim=0)

        router = CertifiedShortcutRouter(fast, ref_lin, delta_output_bound=0.15, k=1)
        report = evaluate_certified_shortcut(router, batch)

        assert report.certifies == "reference_agreement_only"
        assert report.n_inputs == 10
        assert report.fast_path_count == 6
        assert report.fallback_count == 4
        assert report.fast_path_coverage == pytest.approx(0.6)
        assert report.fallback_rate == pytest.approx(0.4)
        assert report.reference_agreement_rate == 1.0
        assert report.mean_total_ms == pytest.approx(
            report.mean_fast_ms + report.mean_cert_ms + report.mean_fallback_ms,
            rel=1e-9,
            abs=1e-9,
        )
        # Honest parameter accounting MUST include fallback model parameters!
        assert report.fast_params == sum(p.numel() for p in fast.parameters())
        assert report.fallback_params == sum(p.numel() for p in ref_lin.parameters())
        assert report.parameter_accounting.total_runtime_params == (
            report.fast_params + report.fallback_params
        )
        assert report.parameter_accounting.is_truly_standalone is False
        json.dumps(report.to_json(), allow_nan=False)

        # Unsound delta_output_bound=0.0 on class-permuted model honestly catches disagreement
        opposite = torch.nn.Linear(8, 4)
        with torch.no_grad():
            opposite.weight.copy_(torch.roll(ref_lin.weight, shifts=1, dims=0))
            opposite.bias.zero_()
        bad_router = CertifiedShortcutRouter(opposite, ref_lin, delta_output_bound=0.0, k=1)
        bad_report = evaluate_certified_shortcut(bad_router, high_margin)
        assert bad_report.fast_path_coverage == 1.0
        assert bad_report.reference_agreement_rate == 0.0

    def test_shortcut_router_validation(self) -> None:
        lin = torch.nn.Linear(4, 3)
        with pytest.raises(ArchError):
            CertifiedShortcutRouter("not_a_module", lin, 0.1)
        with pytest.raises(ArchError):
            CertifiedShortcutRouter(lin, "not_a_module", 0.1)
        with pytest.raises(ArchError):
            CertifiedShortcutRouter(lin, lin, -0.1)
        with pytest.raises(ArchError):
            CertifiedShortcutRouter(lin, lin, float("nan"))
        with pytest.raises(ArchError):
            CertifiedShortcutRouter(lin, lin, 0.1, k=True)  # type: ignore[arg-type]

    def test_shortcut_router_single_sample_and_ref_out_validation(self) -> None:
        class _ConstModel(torch.nn.Module):
            def __init__(self, out: torch.Tensor) -> None:
                super().__init__()
                self.register_buffer("out", out)

            def forward(self, _x: torch.Tensor) -> torch.Tensor:
                return self.out

        dummy_x = torch.zeros(1, 4)
        ok_hi = _ConstModel(torch.tensor([[10.0, 0.0, 0.0, 0.0]]))
        ok_lo = _ConstModel(torch.tensor([[1.0, 0.99, 0.0, 0.0]]))
        ok_1d = _ConstModel(torch.tensor([10.0, 0.0, 0.0, 0.0]))

        # Single-sample 1-D (C,) and (1, C) are accepted
        assert CertifiedShortcutRouter(ok_1d, ok_1d, 0.1).route_one(dummy_x).used_fast_path is True
        assert CertifiedShortcutRouter(ok_hi, ok_hi, 0.1).route_one(dummy_x).used_fast_path is True

        # Multi-sample (2, 4), 3-D (2, 3, 4), 1-class (1, 1), and NaN fast_out rejected
        for bad_fast_out in (
            torch.zeros(2, 4),
            torch.zeros(2, 3, 4),
            torch.zeros(1, 1),
            torch.tensor([[float("nan"), 0.0, 0.0, 0.0]]),
            torch.tensor([[float("inf"), 0.0, 0.0, 0.0]]),
        ):
            r = CertifiedShortcutRouter(_ConstModel(bad_fast_out), ok_hi, 0.1)
            with pytest.raises(ArchError) as exc:
                r.route_one(dummy_x)
            assert exc.value.code == "arch.invalid"

        # Mismatched shape or NaN/Inf in ref_out rejected on BOTH fallback AND fast-path audit
        bad_ref_outputs = (
            (torch.zeros(1, 5), "arch.dim_mismatch"),
            (torch.zeros(4), "arch.dim_mismatch"),
            (torch.zeros(2, 4), "arch.invalid"),
            (torch.tensor([[float("nan"), 0.0, 0.0, 0.0]]), "arch.invalid"),
            (torch.tensor([[float("inf"), 0.0, 0.0, 0.0]]), "arch.invalid"),
        )
        for bad_ref_out, expected_code in bad_ref_outputs:
            # Fallback path (route_one)
            r_fb = CertifiedShortcutRouter(ok_lo, _ConstModel(bad_ref_out), 0.1)
            with pytest.raises(ArchError) as exc_fb:
                r_fb.route_one(dummy_x)
            assert exc_fb.value.code == expected_code

            # Agreement audit path (evaluate_certified_shortcut when fast path triggers)
            r_fast = CertifiedShortcutRouter(ok_hi, _ConstModel(bad_ref_out), 0.1)
            with pytest.raises(ArchError) as exc_audit:
                evaluate_certified_shortcut(r_fast, [dummy_x])
            assert exc_audit.value.code == expected_code

    def test_mha_to_mla_mixed_extreme_scales_exact_residual(self) -> None:
        rng = np.random.default_rng(19)
        wk = rng.standard_normal((4, 8)) * 1e200
        wv = rng.standard_normal((4, 8)) * 1e-200
        expected_v_norm = float(np.linalg.norm(wv / 1e-200, ord="fro")) * 1e-200
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = mha_to_mla(wk, wv, latent_dim_dc=2)
        assert res.v_frobenius_error > 0.0
        assert res.v_frobenius_error == pytest.approx(expected_v_norm, rel=1e-12)
        assert math.isfinite(res.k_frobenius_error)
        assert res.k_frobenius_error > 0.0
