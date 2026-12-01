"""Tests for INH.5 function-preserving growth with exact IEEE-754 float-level preconditions."""

from __future__ import annotations

import pytest
import torch

from arah._canonical import canonical_dumps, canonical_loads
from arah.donor.growth import (
    GrowthResult,
    IdentityBlock,
    IdentityBlockResult,
    IdentityProbeCheckResult,
    PermutationResult,
    insert_identity_block,
    permute_units,
    verify_on_probes,
    widen_replicate,
)
from arah.errors import DonorError


class TestWidenReplicate:
    @pytest.mark.parametrize("split_factor", [1, 2, 4, 8])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16])
    def test_dyadic_paired_widening_is_float_exact(
        self, split_factor: int, dtype: torch.dtype
    ) -> None:
        torch.manual_seed(0)
        # Normal-range values so dyadic division stays normal in all dtypes
        w_in = torch.randn(4, 3, dtype=dtype)
        w_out = torch.randn(2, 4, dtype=dtype)
        res = widen_replicate(w_in, w_out, split_factor=split_factor, axis=0)
        assert isinstance(res, GrowthResult)
        assert res.float_exact is True
        assert res.subnormal_underflow_detected is False
        assert res.weight_gap.max_abs == 0.0
        assert res.weight_gap.frobenius == 0.0
        assert res.weight.shape == (4 * split_factor, 3)
        assert res.paired_weight is not None
        assert res.paired_weight.shape == (2, 4 * split_factor)
        assert res.weight.dtype == dtype
        assert res.paired_weight.dtype == dtype

        # Functional preservation check in exact float64
        x = torch.randn(3, dtype=torch.float64)
        y_orig = w_out.to(torch.float64) @ torch.relu(w_in.to(torch.float64) @ x)
        y_wide = res.paired_weight.to(torch.float64) @ torch.relu(res.weight.to(torch.float64) @ x)
        assert torch.allclose(y_orig, y_wide, atol=1e-12, rtol=1e-12)
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

    def test_single_tensor_in_and_out_roles(self) -> None:
        w = torch.tensor([[1.5, -2.25], [3.0, 0.5]], dtype=torch.float32)
        # "out" (output dim / incoming layer): replicated verbatim
        res_out = widen_replicate(w, "out", split_factor=2, axis=0)
        assert res_out.float_exact is True
        assert res_out.weight.shape == (4, 2)
        assert res_out.paired_weight is None
        assert torch.equal(res_out.weight[0], w[0])
        assert torch.equal(res_out.weight[1], w[0])
        assert res_out.weight_gap.max_abs == 0.0

        # "in" (input dim / outgoing layer): replicated and divided by split_factor
        res_in = widen_replicate(w, "in", split_factor=4, axis=1)
        assert res_in.float_exact is True
        assert res_in.weight.shape == (2, 8)
        assert torch.equal(res_in.weight[:, 0], w[:, 0] / 4.0)
        assert res_in.weight_gap.max_abs == 0.0

    @pytest.mark.parametrize("bad_split", [0, -2, 3, 5, 6, 7, 10, True, False, 2.0, "2"])
    def test_non_dyadic_split_factor_raises_donor_error(self, bad_split: object) -> None:
        w = torch.ones(2, 2, dtype=torch.float32)
        with pytest.raises(DonorError) as exc:
            widen_replicate(w, "in", split_factor=bad_split, axis=1)  # type: ignore[arg-type]
        assert exc.value.code == "donor.growth_non_dyadic"

    def test_subnormal_underflow_explicitly_detected(self) -> None:
        # Smallest positive float32 subnormal: dividing by 2 underflows to 0.0!
        tiny = torch.tensor([[1.4012985e-45, 1.0]], dtype=torch.float32)
        assert float(tiny[0, 0].item()) > 0.0
        with pytest.raises(DonorError) as exc:
            widen_replicate(tiny, "in", split_factor=2, axis=1)
        assert exc.value.code == "donor.growth_subnormal_underflow"

        # With allow_subnormal_loss=True, reports float_exact=False and exact non-zero weight gap
        res = widen_replicate(tiny, "in", split_factor=2, axis=1, allow_subnormal_loss=True)
        assert res.float_exact is False
        assert res.subnormal_underflow_detected is True
        assert res.weight_gap.max_abs > 0.0

    def test_rejects_nonfinite_and_invalid_inputs(self) -> None:
        bad_w = torch.tensor([[float("nan"), 1.0]], dtype=torch.float32)
        with pytest.raises(DonorError):
            widen_replicate(bad_w, "in", split_factor=2, axis=1)
        with pytest.raises(DonorError):
            widen_replicate(torch.ones(2, 2), "invalid_role", split_factor=2)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            widen_replicate(torch.ones(2, 2), "in", split_factor=2, axis=5)
        with pytest.raises(DonorError):
            widen_replicate(torch.ones(2, 3), torch.ones(4, 5), split_factor=2, axis=0)

    @pytest.mark.parametrize("huge_split", [1 << 21, 1 << 30, 1 << 63])
    def test_huge_power_of_two_split_factor_raises_donor_error(self, huge_split: int) -> None:
        w = torch.ones(2, 2, dtype=torch.float32)
        for role in ("in", "out"):
            with pytest.raises(DonorError) as exc:
                widen_replicate(w, role, split_factor=huge_split, axis=0)  # type: ignore[arg-type]
            assert exc.value.code == "donor.growth_invalid"
        with pytest.raises(DonorError) as exc_pair:
            widen_replicate(w, torch.ones(2, 2, dtype=torch.float32), split_factor=huge_split)
        assert exc_pair.value.code == "donor.growth_invalid"

    def test_huge_widened_element_count_rejected_before_allocation(self) -> None:
        # 256 * 256 = 65536 elements; * (1 << 11) = 134,217,728 > _MAX_WIDENED_ELEMENTS (1 << 26)
        w = torch.ones(256, 256, dtype=torch.float32)
        with pytest.raises(DonorError) as exc:
            widen_replicate(w, "out", split_factor=1 << 11, axis=0)
        assert exc.value.code == "donor.growth_invalid"


class TestInsertIdentityBlock:
    def test_identity_block_preconditions_and_finite_probes(self) -> None:
        res = insert_identity_block(4, dtype=torch.float32)
        assert isinstance(res, IdentityBlockResult)
        assert isinstance(res.block, IdentityBlock)
        assert res.value_exact is True
        assert res.bit_exact is False
        assert res.requires_finite_activations is True
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

        probes = [torch.randn(3, 4, dtype=torch.float32) for _ in range(4)]
        check = verify_on_probes(res.block, probes)
        assert isinstance(check, IdentityProbeCheckResult)
        assert check.passed is True
        assert check.value_exact is True
        assert check.max_abs_diff == 0.0
        assert check.n_probes == 4
        # Method delegation on IdentityBlockResult also works
        check2 = res.verify_on_probes(probes)
        assert check2.passed is True

    def test_signed_zero_flips_bits_proving_not_bit_exact(self) -> None:
        res = insert_identity_block(2, dtype=torch.float32)
        neg_zero = torch.tensor([[-0.0, 1.5]], dtype=torch.float32)
        check = verify_on_probes(res.block, [neg_zero])
        assert check.passed is True
        assert check.value_exact is True
        assert check.bit_exact_on_probes is False
        assert check.signed_zero_flips == 1

    def test_nonfinite_probe_activations_rejected_and_demonstrate_zero_times_inf_nan(self) -> None:
        res = insert_identity_block(2, dtype=torch.float32)
        inf_probe = torch.tensor([[float("inf"), 1.0]], dtype=torch.float32)
        # Raw forward actually yields NaN due to 0.0 * inf == nan!
        raw_out = res.block(inf_probe)
        assert bool(torch.isnan(raw_out).any().item())

        # verify_on_probes explicitly refuses non-finite probes!
        with pytest.raises(DonorError) as exc:
            verify_on_probes(res.block, [inf_probe])
        assert exc.value.code == "donor.growth_nonfinite_activation"

        nan_probe = torch.tensor([[float("nan"), 1.0]], dtype=torch.float32)
        with pytest.raises(DonorError) as exc2:
            verify_on_probes(res.block, [nan_probe])
        assert exc2.value.code == "donor.growth_nonfinite_activation"

    def test_rejects_invalid_dim_or_dtype(self) -> None:
        for bad_dim in (0, -1, True, False, 1.5, "4"):
            with pytest.raises(DonorError):
                insert_identity_block(bad_dim)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            insert_identity_block(4, dtype=torch.int64)
        with pytest.raises(DonorError):
            verify_on_probes(insert_identity_block(2).block, [])

    def test_verify_on_probes_rejects_empty_and_mismatched_shape_or_dtype(self) -> None:
        res = insert_identity_block(4, dtype=torch.float32)
        # Empty probe tensors must raise DonorError(code="donor.growth_invalid")
        for empty_probe in (torch.empty(0, 4), torch.empty(2, 0), torch.empty(0)):
            with pytest.raises(DonorError) as exc:
                verify_on_probes(res.block, [empty_probe])
            assert exc.value.code == "donor.growth_invalid"

        # Wrong feature dimension / 0-D scalar / wrong dtype must raise DonorError, not RuntimeError
        for bad_probe in (
            torch.randn(2, 5, dtype=torch.float32),
            torch.tensor(1.0, dtype=torch.float32),
            torch.randn(2, 4, dtype=torch.float64),
        ):
            with pytest.raises(DonorError) as exc:
                verify_on_probes(res.block, [bad_probe])
            assert exc.value.code == "donor.growth_invalid"

        # Arbitrary nn.Module raising RuntimeError during forward is also wrapped cleanly
        class _BoomMod(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                raise RuntimeError("shape mismatch in custom module")

        with pytest.raises(DonorError) as exc_boom:
            verify_on_probes(_BoomMod(), [torch.randn(2, 4)])
        assert exc_boom.value.code == "donor.growth_invalid"

    def test_identity_block_result_enforces_invariants_and_utf8(self) -> None:
        block = IdentityBlock(4, dtype=torch.float32)
        with pytest.raises(DonorError) as exc1:
            IdentityBlockResult(
                block=block,
                dim=4,
                hidden_dim=4,
                dtype="float32",
                value_exact=False,  # type: ignore[arg-type]
            )
        assert exc1.value.code == "donor.growth_invalid"

        with pytest.raises(DonorError) as exc2:
            IdentityBlockResult(
                block=block,
                dim=4,
                hidden_dim=4,
                dtype="float32",
                bit_exact=True,  # type: ignore[arg-type]
            )
        assert exc2.value.code == "donor.growth_invalid"

        with pytest.raises(DonorError) as exc3:
            IdentityBlockResult(
                block=block,
                dim=4,
                hidden_dim=4,
                dtype="float32",
                requires_finite_activations=False,  # type: ignore[arg-type]
            )
        assert exc3.value.code == "donor.growth_invalid"

        with pytest.raises(DonorError):
            IdentityBlockResult(block=block, dim=4, hidden_dim=4, dtype="float32\ud800")


class TestPermuteUnits:
    def test_elementwise_permutation_is_bit_exact(self) -> None:
        torch.manual_seed(1)
        w_in = torch.randn(5, 3, dtype=torch.float32)
        b_in = torch.randn(5, dtype=torch.float32)
        w_out = torch.randn(2, 5, dtype=torch.float32)
        perm = [2, 0, 4, 1, 3]

        res = permute_units(w_in, w_out, perm, b_in=b_in, elementwise_activation=True)
        assert isinstance(res, PermutationResult)
        assert res.bit_exact is True
        assert res.elementwise_activation is True
        assert res.perm == (2, 0, 4, 1, 3)
        assert res.roundtrip_in_gap.max_abs == 0.0
        assert res.roundtrip_out_gap.max_abs == 0.0
        assert res.b_in is not None

        # Verify hidden activations are bit-for-bit permuted
        x = torch.randn(3, dtype=torch.float32)
        h_orig = torch.relu(w_in @ x + b_in)
        h_perm = torch.relu(res.w_in @ x + res.b_in)
        assert torch.equal(h_perm, h_orig[torch.tensor(perm)])
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

    def test_non_elementwise_activation_refuses_bit_exact_claim(self) -> None:
        torch.manual_seed(2)
        w_in = torch.randn(4, 3, dtype=torch.float32)
        w_out = torch.randn(2, 4, dtype=torch.float32)
        res = permute_units(w_in, w_out, [3, 1, 0, 2], elementwise_activation=False)
        assert res.elementwise_activation is False
        assert res.bit_exact is False

    @pytest.mark.parametrize(
        "bad_perm",
        [
            [0, 0, 1, 2],  # duplicate
            [0, 1, 2, 4],  # out of range
            [-1, 0, 1, 2],  # negative
            [0, 1, 2],  # wrong length
            [True, False, 2, 3],  # bool
            [0.0, 1.0, 2.0, 3.0],  # float
            [],  # empty
        ],
    )
    def test_rejects_invalid_permutations(self, bad_perm: object) -> None:
        w_in = torch.randn(4, 3)
        w_out = torch.randn(2, 4)
        with pytest.raises(DonorError) as exc:
            permute_units(w_in, w_out, bad_perm)  # type: ignore[arg-type]
        assert exc.value.code == "donor.growth_invalid_permutation"

    def test_rejects_shape_and_type_mismatches(self) -> None:
        w_in = torch.randn(4, 3)
        w_out = torch.randn(2, 5)
        with pytest.raises(DonorError):
            permute_units(w_in, w_out, [0, 1, 2, 3])
        with pytest.raises(DonorError):
            permute_units(w_in, torch.randn(2, 4), [0, 1, 2, 3], b_in=torch.randn(5))
        with pytest.raises(DonorError):
            permute_units(w_in, torch.randn(2, 4), [0, 1, 2, 3], elementwise_activation=1)  # type: ignore[arg-type]
