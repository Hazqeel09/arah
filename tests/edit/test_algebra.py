"""Tests for rebuildable typed weight-edit algebra and behavioral patch composition."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps
from arah.claim.two_layer import WeightGapCertificate
from arah.edit.algebra import (
    AddOp,
    BehavioralPatch,
    CompositionResult,
    ConflictDiagnosis,
    EditOp,
    ProjectOutOp,
    PruneMaskOp,
    Rank1UpdateOp,
    ScaleOp,
    WriteKeyOp,
    apply_edit_op,
    apply_edit_op_certified,
    compile_edit_recipe,
    compose_patches,
    edit_op_from_json,
)
from arah.errors import TransactionError
from arah.recipe import Literal
from arah.region import Region
from arah.tensor_id import TensorSpec


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    a_bytes = a.detach().contiguous().view(torch.uint8)
    b_bytes = b.detach().contiguous().view(torch.uint8)
    return bool(torch.equal(a_bytes, b_bytes))


class _TwoLayerNet(nn.Module):
    def __init__(self, w1: torch.Tensor, w2: torch.Tensor) -> None:
        super().__init__()
        self.fc1 = nn.Linear(w1.shape[1], w1.shape[0], bias=False, dtype=w1.dtype)
        self.fc2 = nn.Linear(w2.shape[1], w2.shape[0], bias=False, dtype=w2.dtype)
        self.register_buffer("running_tag", torch.tensor([-0.0, 1.5, -2.25], dtype=torch.float64))
        with torch.no_grad():
            self.fc1.weight.copy_(w1)
            self.fc2.weight.copy_(w2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


class _TanhMLP(nn.Module):
    def __init__(self, w1: torch.Tensor, w2: torch.Tensor) -> None:
        super().__init__()
        self.fc1 = nn.Linear(w1.shape[1], w1.shape[0], bias=False)
        self.fc2 = nn.Linear(w2.shape[1], w2.shape[0], bias=False)
        self.register_buffer("buf", torch.tensor([0.0, -0.0, 3.0], dtype=torch.float32))
        with torch.no_grad():
            self.fc1.weight.copy_(w1)
            self.fc2.weight.copy_(w2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


# --------------------------------------------------------------------------- Op math & semantics


class TestEditOpsMath:
    def test_add_op_scalar_and_tensor_and_region(self) -> None:
        w = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
        orig = w.clone()

        op_scalar = AddOp("w", 0.5)
        out_scalar = apply_edit_op(w, op_scalar)
        assert _bit_equal(w, orig)  # pure, non-mutating
        assert out_scalar.dtype == torch.float32
        assert torch.allclose(out_scalar, w + 0.5)

        reg = Region.parse((slice(0, 1), slice(1, 3)), tuple(w.shape))
        op_reg = AddOp("w", [[10.0, 20.0]], region=reg)
        out_reg = apply_edit_op(w, op_reg)
        expected = torch.tensor([[1.0, 12.0, 23.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
        assert torch.equal(out_reg, expected)
        assert op_reg.region_reach(tuple(w.shape)) == reg

        # Exact algebraic inverse restores original in float64
        w64 = w.to(torch.float64)
        inv = op_reg.inverse()
        assert inv is not None
        assert torch.equal(apply_edit_op(apply_edit_op(w64, op_reg), inv), w64)

    def test_scale_op_and_inverse(self) -> None:
        w = torch.tensor([[2.0, -4.0], [6.0, 8.0]], dtype=torch.float64)
        reg = Region.parse((slice(1, 2), slice(None)), tuple(w.shape))
        op = ScaleOp("w", 0.5, region=reg)
        out = apply_edit_op(w, op)
        expected = torch.tensor([[2.0, -4.0], [3.0, 4.0]], dtype=torch.float64)
        assert torch.equal(out, expected)

        inv = op.inverse()
        assert inv is not None
        assert torch.equal(apply_edit_op(out, inv), w)

        zero_op = ScaleOp("w", 0.0)
        assert zero_op.inverse() is None
        assert zero_op.rollback_metadata()["invertible"] is False
        assert torch.equal(apply_edit_op(w, zero_op), torch.zeros_like(w))

    def test_rank1_update_op(self) -> None:
        w = torch.zeros((3, 4), dtype=torch.float64)
        u = [1.0, -2.0, 3.0]
        v = [0.5, 1.0, -1.5, 2.0]
        op = Rank1UpdateOp("w", u=u, v=v, alpha=2.5)
        out = apply_edit_op(w, op)
        expected = 2.5 * torch.outer(
            torch.tensor(u, dtype=torch.float64), torch.tensor(v, dtype=torch.float64)
        )
        assert torch.allclose(out, expected, atol=1e-14, rtol=0.0)

        inv = op.inverse()
        assert inv is not None
        assert torch.allclose(apply_edit_op(out, inv), w, atol=1e-14, rtol=0.0)

    def test_project_out_op_both_axes_and_rank_deficient_basis(self) -> None:
        rng = np.random.default_rng(7)
        w = torch.tensor(rng.normal(size=(5, 4)), dtype=torch.float64)
        # Rank-deficient basis with a duplicate collinear column
        b0 = np.array([1.0, 2.0, -1.0, 0.5, 1.5], dtype=np.float64)
        b1 = np.array([-1.0, 0.5, 2.0, 1.0, -0.5], dtype=np.float64)
        basis = np.column_stack([b0, 3.0 * b0, b1])  # rank 2, 3 columns

        op0 = ProjectOutOp("w", basis=basis, axis=0)
        out0 = apply_edit_op(w, op0)
        # B^T @ out0 == 0
        assert torch.allclose(
            torch.tensor(basis.T, dtype=torch.float64) @ out0,
            torch.zeros((3, 4), dtype=torch.float64),
            atol=1e-12,
        )
        # Idempotent: applying twice gives identical result
        out0_twice = apply_edit_op(out0, op0)
        assert torch.allclose(out0_twice, out0, atol=1e-13)
        assert op0.inverse() is None

        # Axis 1 projection: out1 @ B1 == 0
        basis1 = np.array([[1.0], [-1.0], [2.0], [0.5]], dtype=np.float64)
        op1 = ProjectOutOp("w", basis=basis1, axis=1)
        out1 = apply_edit_op(w, op1)
        assert torch.allclose(
            out1 @ torch.tensor(basis1, dtype=torch.float64),
            torch.zeros((5, 1), dtype=torch.float64),
            atol=1e-12,
        )

    def test_write_key_op_exact_and_orthogonal_preservation(self) -> None:
        w = torch.tensor([[1.0, 0.5, -1.0], [0.2, -0.3, 0.7]], dtype=torch.float64)
        k = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64)
        v = torch.tensor([5.0, -3.0], dtype=torch.float64)
        # Vector orthogonal to k: [2, -1, 0] -> dot = 0
        u_orth = torch.tensor([2.0, -1.0, 0.0], dtype=torch.float64)
        assert float(torch.dot(k, u_orth)) == 0.0

        # Exact write with lam = 0.0
        op_exact = WriteKeyOp("w", key=k, value=v, lam=0.0)
        w_new = apply_edit_op(w, op_exact)
        assert torch.allclose(w_new @ k, v, atol=1e-13)
        assert torch.allclose(w_new @ u_orth, w @ u_orth, atol=1e-13)

        # Regularized write with lam = 1e-4
        op_reg = WriteKeyOp("w", key=k, value=v, lam=1e-4)
        w_reg = apply_edit_op(w, op_reg)
        k_sq = float(torch.dot(k, k))
        expected_vk = (k_sq / (k_sq + 1e-4)) * v + (1e-4 / (k_sq + 1e-4)) * (w @ k)
        assert torch.allclose(w_reg @ k, expected_vk, atol=1e-13)
        assert torch.allclose(w_reg @ u_orth, w @ u_orth, atol=1e-13)

    @pytest.mark.parametrize("scale", [1e200, 1e-200])
    def test_write_key_op_extreme_scales_no_overflow_or_underflow(self, scale: float) -> None:
        w = torch.eye(2, dtype=torch.float64)
        op = WriteKeyOp("w", key=[scale, 0.0], value=[2.0 * scale, 0.0], lam=0.0)
        out = apply_edit_op(w, op)
        expected = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
        assert torch.allclose(out, expected, atol=1e-15, rtol=0.0)

    def test_write_key_op_tiny_key_with_positive_lam_is_stable(self) -> None:
        w = torch.eye(2, dtype=torch.float64)
        op = WriteKeyOp("w", key=[1e-200, 0.0], value=[2e-200, 0.0], lam=1e-4)
        out = apply_edit_op(w, op)
        assert _bit_equal(out, w)

    def test_prune_mask_op(self) -> None:
        w = torch.tensor([[1.0, -2.0], [3.0, -4.0]], dtype=torch.float32)
        mask = [[True, False], [False, True]]
        op = PruneMaskOp("w", mask=mask)
        out = apply_edit_op(w, op)
        expected = torch.tensor([[1.0, 0.0], [0.0, -4.0]], dtype=torch.float32)
        assert _bit_equal(out, expected)
        assert op.inverse() is None

        all_true = PruneMaskOp("w", mask=torch.ones((2, 2), dtype=torch.bool))
        assert all_true.inverse() == all_true

    def test_single_round_bf16_and_weight_gap_certificate(self) -> None:
        w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
        op = AddOp("w", 0.001)
        res = apply_edit_op_certified(w, op)
        assert res.tensor.dtype == torch.bfloat16
        assert isinstance(res.weight_gap, WeightGapCertificate)
        assert res.weight_gap.reference_dtype == "float64"
        assert res.weight_gap.realized_dtype == "bfloat16"
        assert res.weight_gap.frobenius > 0.0
        assert res.op_digest == op.content_digest
        # Canonical JSON serialization works cleanly
        assert canonical_dumps(res.to_json())


# --------------------------------------------------------------------------- Serialization & Recipe


class TestSerializationAndRecipe:
    def test_canonical_json_roundtrip_and_digest_stability(self) -> None:
        reg = Region.parse((slice(0, 2), slice(0, 2)), (3, 3))
        ops: list[EditOp] = [
            AddOp("p", [[1.0, -0.0], [2.5, 3.0]], region=reg),
            ScaleOp("p", -0.0, region=reg),
            Rank1UpdateOp("p", u=[1.0, -0.0], v=[2.0, 3.0], alpha=0.5, region=reg),
            ProjectOutOp("p", basis=[[1.0, 0.0], [0.0, 1.0]], axis=0, region=reg),
            WriteKeyOp("p", key=[1.0, 2.0], value=[3.0, -0.0], lam=1e-4, region=reg),
            PruneMaskOp("p", mask=[[True, False], [False, True]], region=reg),
        ]
        for op in ops:
            js = op.to_json()
            rebuilt = edit_op_from_json(js)
            assert rebuilt == op
            assert rebuilt.content_digest == op.content_digest
            assert canonical_dumps(rebuilt.to_json()) == canonical_dumps(js)
            spec = op.compile_spec()
            assert spec["digest"] == op.content_digest
            assert canonical_dumps(spec)

    def test_negative_zero_canonicalized_in_ops(self) -> None:
        a = ScaleOp("w", -0.0)
        b = ScaleOp("w", 0.0)
        assert a.factor == 0.0
        assert not math.copysign(1.0, a.factor) < 0
        assert a == b
        assert a.content_digest == b.content_digest

        add_a = AddOp("w", -0.0)
        add_b = AddOp("w", 0.0)
        assert add_a == add_b
        assert add_a.content_digest == add_b.content_digest

    def test_compile_edit_recipe_materializes_bit_identically(self) -> None:
        base_vals = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        base = Literal(base_vals)
        spec = TensorSpec(shape=(2, 3), dtype=torch.float32)
        ops: list[EditOp] = [
            ScaleOp("w", 0.5),
            AddOp("w", 1.25),
            Rank1UpdateOp("w", u=[1.0, -1.0], v=[0.5, 0.25, -0.5], alpha=2.0),
            WriteKeyOp("w", key=[1.0, 0.0, -1.0], value=[2.0, -2.0], lam=1e-3),
            ProjectOutOp("w", basis=[[1.0], [1.0]], axis=0),
            PruneMaskOp("w", mask=[[True, True, False], [True, False, True]]),
        ]
        recipe = compile_edit_recipe(base, spec, ops, why="algebra test", author="tester")
        mat = recipe.materialize()

        # Compare against sequential float64 application + single final cast
        w_seq = torch.tensor(base_vals, dtype=torch.float64)
        for op in ops:
            w_seq = apply_edit_op(w_seq, op)
        # Final single cast from float64 to float32
        expected = apply_edit_op(w_seq.to(torch.float32), ScaleOp("w", 1.0))
        assert mat.dtype == torch.float32
        assert torch.allclose(mat, expected, atol=1e-6)

        # Single-op direct comparison is bit-identical
        for single in ops:
            r1 = compile_edit_recipe(base, spec, [single], why="single", author="tester")
            m1 = r1.materialize()
            w0 = torch.tensor(base_vals, dtype=torch.float32)
            assert _bit_equal(m1, apply_edit_op(w0, single))

    @pytest.mark.parametrize(
        "dtype",
        [torch.float64, torch.float32, torch.float16, torch.bfloat16],
    )
    def test_bit_identical_zero_sign_across_dtypes_and_all_ops(self, dtype: torch.dtype) -> None:
        base_vals = [[-1.0, 2.0], [0.0, -4.0]]
        base = Literal(base_vals)
        spec = TensorSpec(shape=(2, 2), dtype=dtype)
        w = torch.tensor(base_vals, dtype=dtype)
        ops: list[EditOp] = [
            AddOp("w", [[1.0, -2.0], [0.0, 4.0]]),
            ScaleOp("w", 0.0),
            ScaleOp("w", -1.0),
            Rank1UpdateOp("w", u=[1.0, 0.0], v=[1.0, -2.0], alpha=1.0),
            ProjectOutOp("w", basis=[[1.0], [0.0]], axis=0),
            WriteKeyOp("w", key=[1.0, 0.0], value=[0.0, 0.0], lam=0.0),
            PruneMaskOp("w", mask=[[False, True], [True, False]]),
            PruneMaskOp("w", mask=[[True, True], [True, True]]),
            PruneMaskOp("w", mask=[[False, False], [False, False]]),
        ]
        for op in ops:
            mat = compile_edit_recipe(
                base, spec, [op], why="zero-sign", author="tester"
            ).materialize()
            applied = apply_edit_op(w, op)
            assert _bit_equal(mat, applied), f"bit mismatch for {op.op_kind} in {dtype}"

    def test_compile_edit_recipe_rejects_mismatched_param_names(self) -> None:
        base = Literal([[1.0, 2.0], [3.0, 4.0]])
        spec = TensorSpec(shape=(2, 2), dtype=torch.float64)
        with pytest.raises(TransactionError, match="single parameter"):
            compile_edit_recipe(base, spec, [AddOp("w1", 1.0), ScaleOp("w2", 2.0)])


# --------------------------------------------------------------------------- Strict validation


class TestStrictValidation:
    @pytest.mark.parametrize(
        "bad_val",
        [True, False, float("nan"), float("inf"), float("-inf"), 1 + 2j, 10**400, "1.0", None],
    )
    def test_reject_bad_scalars(self, bad_val: object) -> None:
        with pytest.raises(TransactionError):
            ScaleOp("w", bad_val)  # type: ignore[arg-type]
        with pytest.raises(TransactionError):
            AddOp("w", bad_val)  # type: ignore[arg-type]
        with pytest.raises(TransactionError):
            Rank1UpdateOp("w", u=[1.0], v=[1.0], alpha=bad_val)  # type: ignore[arg-type]
        with pytest.raises(TransactionError):
            WriteKeyOp("w", key=[1.0], value=[1.0], lam=bad_val)  # type: ignore[arg-type]

    def test_reject_empty_and_invalid_structures(self) -> None:
        with pytest.raises(TransactionError):
            AddOp("", 1.0)
        with pytest.raises(TransactionError):
            AddOp("w", [])
        with pytest.raises(TransactionError):
            Rank1UpdateOp("w", u=[], v=[1.0])
        with pytest.raises(TransactionError):
            Rank1UpdateOp("w", u=[1.0], v=[True])  # type: ignore[list-item]
        with pytest.raises(TransactionError):
            ProjectOutOp("w", basis=[[0.0], [0.0]])  # zero basis
        with pytest.raises(TransactionError):
            ProjectOutOp("w", basis=[[1.0], [2.0]], axis=True)  # type: ignore[arg-type]
        with pytest.raises(TransactionError):
            ProjectOutOp("w", basis=[[1.0], [2.0]], axis=np.bool_(True))  # type: ignore[arg-type]
        with pytest.raises(TransactionError):
            ProjectOutOp("w", basis=[[1.0], [2.0]], axis=0.0)  # type: ignore[arg-type]
        with pytest.raises(TransactionError):
            ProjectOutOp("w", basis=[[1.0], [2.0]], axis=1.0)  # type: ignore[arg-type]
        with pytest.raises(TransactionError):
            ProjectOutOp("w", basis=[[1.0], [2.0]], axis=2)  # type: ignore[arg-type]
        np_axis_op = ProjectOutOp("w", basis=[[1.0], [2.0]], axis=np.int64(1))  # type: ignore[arg-type]
        assert type(np_axis_op.axis) is int
        assert np_axis_op.axis == 1
        with pytest.raises(TransactionError):
            WriteKeyOp("w", key=[0.0, 0.0], value=[1.0], lam=0.0)
        with pytest.raises(TransactionError):
            WriteKeyOp("w", key=[1.0], value=[1.0], lam=-1e-4)
        with pytest.raises(TransactionError):
            PruneMaskOp("w", mask=[[1, 0]])  # ints rejected for bool mask
        with pytest.raises(TransactionError):
            PruneMaskOp("w", mask=[])

    @pytest.mark.parametrize("bad_json", [[1, 2], None, "not-a-dict", 42])
    @pytest.mark.parametrize(
        "op_cls",
        [AddOp, ScaleOp, Rank1UpdateOp, ProjectOutOp, WriteKeyOp, PruneMaskOp],
    )
    def test_from_json_rejects_non_mapping(self, op_cls: type[Any], bad_json: object) -> None:
        with pytest.raises(TransactionError, match="mapping"):
            op_cls.from_json(bad_json)

    def test_reject_bad_weights_and_shape_mismatch(self) -> None:
        with pytest.raises(TransactionError):
            apply_edit_op(torch.tensor([1, 2], dtype=torch.int64), ScaleOp("w", 2.0))
        with pytest.raises(TransactionError):
            apply_edit_op(torch.tensor([float("nan"), 1.0]), ScaleOp("w", 2.0))
        with pytest.raises(TransactionError):
            apply_edit_op(torch.zeros((2, 3)), Rank1UpdateOp("w", u=[1.0, 2.0], v=[1.0, 2.0]))
        with pytest.raises(TransactionError):
            apply_edit_op(torch.tensor([1e4], dtype=torch.float16), ScaleOp("w", 100.0))


# --------------------------------------------------------------------------- Patch Composition


class TestBehavioralPatchComposition:
    def test_composed_clean_and_bit_identical_restoration(self) -> None:
        w1 = torch.eye(2, dtype=torch.float64)
        w2 = torch.eye(2, dtype=torch.float64)
        model = _TwoLayerNet(w1, w2)
        snap_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        snap_bufs = {n: b.detach().clone() for n, b in model.named_buffers()}

        reg0 = Region.parse((slice(0, 1), slice(0, 1)), (2, 2))
        reg1 = Region.parse((slice(1, 2), slice(1, 2)), (2, 2))
        x0 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        x1 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)

        p1 = BehavioralPatch(
            patch_id="scale_ch0",
            ops=(ScaleOp("fc1.weight", 2.0, region=reg0),),
            target_contract_fn=lambda m: bool(abs(float(m(x0)[0, 0]) - 2.0) < 1e-9),
            preserve_contract_fn=lambda m: bool(float(m(x1)[0, 1]) >= 0.99),
        )
        p2 = BehavioralPatch(
            patch_id="scale_ch1",
            ops=(ScaleOp("fc2.weight", 3.0, region=reg1),),
            target_contract_fn=lambda m: bool(abs(float(m(x1)[0, 1]) - 3.0) < 1e-9),
            preserve_contract_fn=lambda m: bool(float(m(x0)[0, 0]) >= 0.99),
        )

        res = compose_patches(model, [p1, p2])
        assert isinstance(res, CompositionResult)
        assert res.status == "composed_clean"
        assert res.chosen_order == ("scale_ch0", "scale_ch1")
        assert res.diagnosis is None
        assert canonical_dumps(res.to_json())

        # Bit-identical restoration of BOTH parameters AND buffers (including -0.0!)
        for n, p in model.named_parameters():
            assert _bit_equal(p, snap_params[n])
        for n, b in model.named_buffers():
            assert _bit_equal(b, snap_bufs[n])

    def test_disjoint_parameter_downstream_interference_conflict(self) -> None:
        # Patch A edits fc1.weight, Patch B edits fc2.weight (DISJOINT parameters!),
        # yet downstream composition W2 @ W1 interferes!
        w1 = torch.eye(2, dtype=torch.float64)
        w2 = torch.eye(2, dtype=torch.float64)
        model = _TwoLayerNet(w1, w2)
        x = torch.tensor([[1.0, 0.0]], dtype=torch.float64)

        # Patch A doubles fc1 (output becomes 2.0, contract requires output in [1.8, 2.2])
        p_a = BehavioralPatch(
            patch_id="patch_fc1",
            ops=(ScaleOp("fc1.weight", 2.0),),
            target_contract_fn=lambda m: bool(1.8 <= float(m(x)[0, 0]) <= 2.2),
            preserve_contract_fn=lambda m: bool(float(m(x)[0, 0]) <= 2.5),
        )
        # Patch B doubles fc2 (output becomes 2.0, contract requires output in [1.8, 2.2])
        # Composing A and B gives 4.0 in EITHER order -> breaks both preserve & target!
        p_b = BehavioralPatch(
            patch_id="patch_fc2",
            ops=(ScaleOp("fc2.weight", 2.0),),
            target_contract_fn=lambda m: bool(1.8 <= float(m(x)[0, 0]) <= 2.2),
            preserve_contract_fn=lambda m: bool(float(m(x)[0, 0]) <= 2.5),
        )

        res = compose_patches(model, [p_a, p_b], try_reordering=True)
        assert res.status == "conflict_requires_router_or_joint_solve"
        assert res.chosen_order is None
        assert isinstance(res.diagnosis, ConflictDiagnosis)
        assert res.diagnosis.disjoint_parameters is True
        assert res.diagnosis.downstream_behavioral_interference is True
        assert res.diagnosis.overlapping_parameters == ()
        assert len(res.diagnosis.tried_orders) == 2

    def test_order_dependent_interference_resolved_by_reorder(self) -> None:
        # On the same parameter:
        # Patch A adds +1.0 to w1; Patch B projects out [1, 0] or scales by 2.0!
        # Starting from w1 = [[1, 0], [0, 1]], w2 = I:
        #   - A alone: ScaleOp(2.0) -> w1[0,0]=2.0 (target: >= 2.0)
        #   - B alone: AddOp(+1.0) -> w1[0,0]=2.0 (target: >= 2.0)
        # Suppose A = WriteKeyOp(k=[1,0], v=[2,0], lam=0) and B = AddOp(+1.0):
        #   - A alone: W @ k = [2, 0] (target: W@k == [2,0] within 0.1)
        #   - B alone: W @ [0,1] = [1, 2]
        #   - Order A -> B: A sets col 0 to [2,0], then B adds +1 everywhere -> breaks A's target!
        #   - Order B -> A: B shifts everywhere, then A overwrites ONLY col 0 to [2,0]
        #     while preserving orthogonal key [0,1] -> BOTH A and B pass!
        w1 = torch.eye(2, dtype=torch.float64)
        w2 = torch.eye(2, dtype=torch.float64)
        model = _TwoLayerNet(w1, w2)
        k0 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        k1 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)

        p_write = BehavioralPatch(
            patch_id="write_k0",
            ops=(WriteKeyOp("fc1.weight", key=[1.0, 0.0], value=[2.0, 0.0], lam=0.0),),
            target_contract_fn=lambda m: bool(
                torch.allclose(m(k0), torch.tensor([[2.0, 0.0]], dtype=torch.float64), atol=1e-6)
            ),
            preserve_contract_fn=lambda m: bool(float(m(k1)[0, 1]) >= 0.99),
        )
        p_shift = BehavioralPatch(
            patch_id="shift_all",
            ops=(AddOp("fc1.weight", 1.0),),
            target_contract_fn=lambda m: bool(float(m(k1)[0, 1]) >= 1.99),
            preserve_contract_fn=lambda m: bool(float(m(k0)[0, 0]) >= 1.99),
        )

        # With try_reordering=False, A -> B fails
        res_no_reorder = compose_patches(model, [p_write, p_shift], try_reordering=False)
        assert res_no_reorder.status == "conflict_requires_router_or_joint_solve"

        # With try_reordering=True, B -> A succeeds!
        res_reordered = compose_patches(model, [p_write, p_shift], try_reordering=True)
        assert res_reordered.status == "resolved_by_reorder"
        assert res_reordered.chosen_order == ("shift_all", "write_k0")

    def test_individual_patch_failure_rejected(self) -> None:
        w1 = torch.eye(2, dtype=torch.float64)
        w2 = torch.eye(2, dtype=torch.float64)
        model = _TwoLayerNet(w1, w2)
        p_bad = BehavioralPatch(
            patch_id="bad_patch",
            ops=(ScaleOp("fc1.weight", 2.0),),
            target_contract_fn=lambda m: False,
            preserve_contract_fn=lambda m: True,
        )
        res = compose_patches(model, [p_bad])
        assert res.status == "rejected"
        assert res.chosen_order is None
        assert res.diagnosis is not None
        assert "bad_patch" in res.diagnosis.conflicting_patch_ids

    def test_bit_identical_restoration_even_on_exception_and_buffer_mutation(self) -> None:
        w1 = torch.tensor([[1.0, -0.0], [2.5, -3.5]], dtype=torch.float64)
        w2 = torch.eye(2, dtype=torch.float64)
        model = _TwoLayerNet(w1, w2)
        snap_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        snap_bufs = {n: b.detach().clone() for n, b in model.named_buffers()}

        def exploding_contract(m: nn.Module) -> bool:
            # Mutate both parameter and buffer before raising!
            with torch.no_grad():
                for b in m.buffers():
                    b.fill_(999.0)
                for p in m.parameters():
                    p.add_(123.0)
            raise RuntimeError("boom inside contract")

        p = BehavioralPatch(
            patch_id="boom",
            ops=(ScaleOp("fc1.weight", 5.0),),
            target_contract_fn=exploding_contract,
            preserve_contract_fn=lambda m: True,
        )
        with pytest.raises(TransactionError, match="boom inside contract"):
            compose_patches(model, [p])

        for n, param in model.named_parameters():
            assert _bit_equal(param, snap_params[n])
        for n, buf in model.named_buffers():
            assert _bit_equal(buf, snap_bufs[n])

    def test_dependency_validation_and_cycles(self) -> None:
        w1 = torch.eye(2, dtype=torch.float64)
        w2 = torch.eye(2, dtype=torch.float64)
        model = _TwoLayerNet(w1, w2)

        p1 = BehavioralPatch(
            patch_id="a",
            ops=(ScaleOp("fc1.weight", 1.0),),
            target_contract_fn=lambda m: True,
            preserve_contract_fn=lambda m: True,
            dependencies=("b",),
        )
        p2 = BehavioralPatch(
            patch_id="b",
            ops=(ScaleOp("fc2.weight", 1.0),),
            target_contract_fn=lambda m: True,
            preserve_contract_fn=lambda m: True,
            dependencies=("a",),
        )
        with pytest.raises(TransactionError, match="cycle"):
            compose_patches(model, [p1, p2])

        p_missing_dep = BehavioralPatch(
            patch_id="x",
            ops=(ScaleOp("fc1.weight", 1.0),),
            target_contract_fn=lambda m: True,
            preserve_contract_fn=lambda m: True,
            dependencies=("nonexistent",),
        )
        with pytest.raises(TransactionError, match="unknown dependency"):
            compose_patches(model, [p_missing_dep])

    def test_topological_reorder_search_works_for_n_gt_6(self) -> None:
        # N=7 reproducer: p0 depends on p1, p6 depends on p5, so BOTH requested order
        # (p0..p6) AND reversed order (p6..p0) violate dependencies!
        w1 = torch.eye(7, dtype=torch.float64)
        w2 = torch.eye(7, dtype=torch.float64)
        model = _TwoLayerNet(w1, w2)
        patches: list[BehavioralPatch] = []
        for i in range(7):
            reg = Region.parse((slice(i, i + 1), slice(i, i + 1)), (7, 7))
            deps: tuple[str, ...] = ()
            if i == 0:
                deps = ("p1",)
            elif i == 6:
                deps = ("p5",)
            idx = i
            patches.append(
                BehavioralPatch(
                    patch_id=f"p{i}",
                    ops=(ScaleOp("fc1.weight", 2.0, region=reg),),
                    target_contract_fn=lambda m, j=idx: bool(  # type: ignore[misc]
                        abs(float(m.fc1.weight[j, j]) - 2.0) < 1e-9  # type: ignore[index, union-attr]
                    ),
                    preserve_contract_fn=lambda m: True,
                    dependencies=deps,
                )
            )
        res = compose_patches(model, patches, try_reordering=True)
        assert res.status == "resolved_by_reorder"
        assert res.chosen_order is not None
        assert len(res.chosen_order) == 7
        assert res.chosen_order.index("p1") < res.chosen_order.index("p0")
        assert res.chosen_order.index("p5") < res.chosen_order.index("p6")

    def test_tied_parameters_handled_and_detected_as_overlapping(self) -> None:
        w = torch.eye(2, dtype=torch.float64)
        model = _TwoLayerNet(w, w)
        # Tie fc2.weight directly to fc1.weight (like lm_head / embed_tokens)
        model.fc2.weight = model.fc1.weight
        snap = model.fc1.weight.detach().clone()
        x = torch.tensor([[1.0, 0.0]], dtype=torch.float64)

        # Patch targeting tied alias fc2.weight works and restores bit-identically
        p_alias = BehavioralPatch(
            patch_id="edit_tied_alias",
            ops=(ScaleOp("fc2.weight", 2.0),),
            # fc2(fc1(x)) = (2I)(2I)x = 4x
            target_contract_fn=lambda m: bool(abs(float(m(x)[0, 0]) - 4.0) < 1e-9),
            preserve_contract_fn=lambda m: True,
        )
        res_single = compose_patches(model, [p_alias])
        assert res_single.status == "composed_clean"
        assert _bit_equal(model.fc1.weight, snap)
        assert model.fc2.weight is model.fc1.weight

        # Two conflicting patches touching fc1.weight and tied alias fc2.weight must be
        # recognized as overlapping (NOT disjoint_parameters=True!).
        p_a = BehavioralPatch(
            patch_id="p_fc1",
            ops=(ScaleOp("fc1.weight", 2.0),),
            target_contract_fn=lambda m: bool(3.5 <= float(m(x)[0, 0]) <= 4.5),
            preserve_contract_fn=lambda m: bool(float(m(x)[0, 0]) <= 5.0),
        )
        p_b = BehavioralPatch(
            patch_id="p_fc2_alias",
            ops=(ScaleOp("fc2.weight", 2.0),),
            target_contract_fn=lambda m: bool(3.5 <= float(m(x)[0, 0]) <= 4.5),
            preserve_contract_fn=lambda m: bool(float(m(x)[0, 0]) <= 5.0),
        )
        res_conflict = compose_patches(model, [p_a, p_b])
        assert res_conflict.status == "conflict_requires_router_or_joint_solve"
        assert res_conflict.diagnosis is not None
        assert res_conflict.diagnosis.disjoint_parameters is False
        assert res_conflict.diagnosis.downstream_behavioral_interference is False
        assert res_conflict.diagnosis.overlapping_parameters == ("fc1.weight", "fc2.weight")
        assert _bit_equal(model.fc1.weight, snap)
