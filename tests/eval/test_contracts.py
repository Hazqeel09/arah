"""Comprehensive tests for arah.eval.contracts (Milestone 4 Task M4.1)."""

from __future__ import annotations

import math
import sys

import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import EvalError
from arah.eval.contracts import (
    Counterexample,
    EquivarianceContract,
    EvidenceKind,
    FiniteDomain,
    HardwareEnv,
    IdentityContract,
    InvarianceContract,
    ShapeDtypeContract,
    StabilityContract,
    check_contract,
    tol_for_dtype,
)

# --------------------------------------------------------------------------- import discipline


def test_no_eager_store_import_or_global_hooks() -> None:
    """Importing arah.eval.contracts must not eagerly load arah.store or install hooks."""
    assert "arah.store" not in sys.modules
    # No active TorchDispatchMode or TorchFunctionMode left behind at import time
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    assert len(_get_current_dispatch_mode_stack()) == 0
    assert len(_get_current_function_mode_stack()) == 0


# --------------------------------------------------------------------------- HardwareEnv


def test_hardware_env_capture_and_canonical_json_roundtrip() -> None:
    env = HardwareEnv.capture(device="cpu", dtype=torch.float32)
    assert env.device == "cpu"
    assert env.python_version
    assert env.torch_version == torch.__version__
    assert env.platform
    assert env.machine
    assert env.dtype == "float32"
    assert env.dtype_bits == 32
    assert env.dtype_eps == float(torch.finfo(torch.float32).eps)
    assert isinstance(env.deterministic_algorithms, bool)
    assert isinstance(env.allow_tf32_matmul, bool)
    assert isinstance(env.allow_tf32_cudnn, bool)
    assert isinstance(env.fp16_reduced_precision, bool)
    assert isinstance(env.bf16_reduced_precision, bool)

    d = env.to_json()
    raw = canonical_dumps(d)
    loaded = HardwareEnv.from_json(canonical_loads(raw))
    assert loaded == env


def test_hardware_env_capture_integer_dtype_has_none_eps() -> None:
    env = HardwareEnv.capture(device=torch.device("cpu"), dtype=torch.int64)
    assert env.dtype == "int64"
    assert env.dtype_bits == 64
    assert env.dtype_eps is None
    assert HardwareEnv.from_json(canonical_loads(canonical_dumps(env.to_json()))) == env


def test_hardware_env_from_json_rejects_malformed() -> None:
    env = HardwareEnv.capture(device="cpu")
    bad = env.to_json()
    bad["extra"] = 1
    with pytest.raises(EvalError) as exc:
        HardwareEnv.from_json(bad)
    assert exc.value.code == "eval.invalid"

    missing = env.to_json()
    del missing["device"]
    with pytest.raises(EvalError) as exc:
        HardwareEnv.from_json(missing)
    assert exc.value.code == "eval.invalid"


# --------------------------------------------------------------------------- tol_for_dtype


def test_tol_for_dtype_monotonic_across_precisions_and_cond() -> None:
    t64 = tol_for_dtype(torch.float64, cond=1.0)
    t32 = tol_for_dtype(torch.float32, cond=1.0)
    t16 = tol_for_dtype(torch.float16, cond=1.0)
    tbf16 = tol_for_dtype(torch.bfloat16, cond=1.0)

    assert t64[0] < t32[0] < t16[0] < tbf16[0]
    assert t64[1] < t32[1] < t16[1] < tbf16[1]

    # Scales linearly with cond and factor
    t32_c10 = tol_for_dtype(torch.float32, cond=10.0)
    assert math.isclose(t32_c10[0], 10.0 * t32[0], rel_tol=1e-12)
    assert math.isclose(t32_c10[1], 10.0 * t32[1], rel_tol=1e-12)

    t32_f8 = tol_for_dtype(torch.float32, cond=1.0, factor=8.0)
    assert math.isclose(t32_f8[0], 2.0 * t32[0], rel_tol=1e-12)


@pytest.mark.parametrize(
    ("dtype", "cond", "factor"),
    [
        (torch.bool, 1.0, 4.0),
        (torch.int64, 1.0, 4.0),
        (torch.int32, 1.0, 4.0),
        (torch.float32, float("nan"), 4.0),
        (torch.float32, float("inf"), 4.0),
        (torch.float32, float("-inf"), 4.0),
        (torch.float32, 0.5, 4.0),
        (torch.float32, 0.0, 4.0),
        (torch.float32, -2.0, 4.0),
        (torch.float32, True, 4.0),
        (torch.float32, 1.0, 0.0),
        (torch.float32, 1.0, -1.0),
        (torch.float32, 1.0, float("nan")),
        (torch.float32, 1.0, float("inf")),
        (torch.float32, 1.0, True),
        ("float32", 1.0, 4.0),
    ],
)
def test_tol_for_dtype_rejects_invalid(dtype: object, cond: object, factor: object) -> None:
    with pytest.raises(EvalError) as exc:
        tol_for_dtype(dtype, cond=cond, factor=factor)  # type: ignore[arg-type]
    assert exc.value.code == "eval.invalid"


# --------------------------------------------------------------------------- ShapeDtypeContract


def test_shape_dtype_contract_pass_and_wildcard_dim() -> None:
    model = nn.Linear(4, 3, bias=False)
    contract = ShapeDtypeContract(
        name="linear_out",
        expected_shape=(None, 3),
        expected_dtype=torch.float32,
        finite_only=True,
    )
    inputs = [torch.randn(2, 4), torch.randn(5, 4)]
    verdict = check_contract(model, contract, inputs)
    assert verdict.passed is True
    assert verdict.evidence_kind is EvidenceKind.sampled
    assert verdict.n_checked == 2
    assert verdict.counterexample is None
    assert verdict.max_abs_err == 0.0
    assert len(verdict.inputs_digest) == 64


def test_shape_dtype_contract_catches_shape_dtype_none_and_nan() -> None:
    # Shape mismatch
    v_shape = check_contract(
        lambda x: x[:, :2],
        ShapeDtypeContract("s", (2, 3), torch.float32),
        [torch.ones(2, 4)],
    )
    assert not v_shape.passed
    assert v_shape.counterexample is not None
    assert v_shape.counterexample.reason == "shape_mismatch"

    # Dtype mismatch
    v_dtype = check_contract(
        lambda x: x.to(torch.float64),
        ShapeDtypeContract("d", (2, 4), torch.float32),
        [torch.ones(2, 4)],
    )
    assert not v_dtype.passed
    assert v_dtype.counterexample is not None
    assert v_dtype.counterexample.reason == "dtype_mismatch"

    # None output rejected unless allow_none=True
    v_none = check_contract(
        lambda _x: None,
        ShapeDtypeContract("n", (2, 4), torch.float32, allow_none=False),
        [torch.ones(2, 4)],
    )
    assert not v_none.passed
    assert v_none.counterexample is not None
    assert v_none.counterexample.reason == "none_output"

    v_allow_none = check_contract(
        lambda _x: None,
        ShapeDtypeContract("n_ok", (2, 4), torch.float32, allow_none=True),
        [torch.ones(2, 4)],
    )
    assert v_allow_none.passed

    # NaN / Inf rejected when finite_only=True
    v_nan = check_contract(
        lambda x: x * float("nan"),
        ShapeDtypeContract("nan", (2, 2), torch.float32, finite_only=True),
        [torch.ones(2, 2)],
    )
    assert not v_nan.passed
    assert v_nan.counterexample is not None
    assert v_nan.counterexample.reason == "non_finite_output"

    v_inf = check_contract(
        lambda x: x * float("inf"),
        ShapeDtypeContract("inf", (2, 2), torch.float32, finite_only=True),
        [torch.ones(2, 2)],
    )
    assert not v_inf.passed
    assert v_inf.counterexample is not None
    assert v_inf.counterexample.reason == "non_finite_output"


# --------------------------------------------------------------------------- Invariance & -0.0


def test_invariance_contract_pass_and_fail() -> None:
    # Even function f(x) = x^2 is invariant to negation T(x) = -x
    contract = InvarianceContract("even_sq", transform=lambda x: -x)
    inputs = [torch.tensor([1.5, -2.0, 0.25], dtype=torch.float32)]
    verdict = check_contract(lambda x: x * x, contract, inputs)
    assert verdict.passed
    assert verdict.max_abs_err == 0.0

    # Odd function f(x) = x^3 fails negation invariance
    v_fail = check_contract(lambda x: x**3, contract, inputs)
    assert not v_fail.passed
    assert v_fail.counterexample is not None
    assert v_fail.max_abs_err > 1.0


def test_bit_exact_signed_zero_nuance() -> None:
    """Bit-exact mode must distinguish -0.0 from +0.0, whereas tolerance mode accepts them."""

    # f(x) = x * 0.0 produces -0.0 when x < 0 and +0.0 when x > 0!
    def mul_zero(x: torch.Tensor) -> torch.Tensor:
        return x * 0.0

    inputs = [torch.tensor([1.0, 2.0], dtype=torch.float32)]

    # Under exact=True, f(-x) has -0.0 while f(x) has +0.0 -> MUST FAIL bit-exact!
    v_exact = check_contract(
        mul_zero,
        InvarianceContract("signed_zero_exact", transform=lambda x: -x, exact=True),
        inputs,
    )
    assert not v_exact.passed
    assert v_exact.counterexample is not None
    assert v_exact.counterexample.reason == "signed_zero_mismatch"
    assert v_exact.max_abs_err == 0.0

    # Under exact=False (numeric tolerance), |-0.0 - (+0.0)| == 0.0 <= tol -> PASSES!
    v_tol = check_contract(
        mul_zero,
        InvarianceContract("signed_zero_tol", transform=lambda x: -x, exact=False),
        inputs,
    )
    assert v_tol.passed
    assert v_tol.max_abs_err == 0.0


def test_nan_and_inf_never_pass_invariance_or_identity() -> None:
    """NaN <= tol or inf == inf must NEVER pass a numeric or bit-exact contract."""
    x = torch.tensor([1.0, 2.0], dtype=torch.float32)

    for exact in (False, True):
        v_nan = check_contract(
            lambda t: torch.full_like(t, float("nan")),
            IdentityContract(
                "nan_ref", reference=lambda t: torch.full_like(t, float("nan")), exact=exact
            ),
            [x],
        )
        assert not v_nan.passed
        assert v_nan.counterexample is not None
        assert v_nan.counterexample.reason == "non_finite_output"

        v_inf = check_contract(
            lambda t: torch.full_like(t, float("inf")),
            IdentityContract(
                "inf_ref", reference=lambda t: torch.full_like(t, float("inf")), exact=exact
            ),
            [x],
        )
        assert not v_inf.passed
        assert v_inf.counterexample is not None
        assert v_inf.counterexample.reason == "non_finite_output"


# ------------------------------------------------------------------------- Equivariance & Identity


def test_equivariance_contract_pass_and_fail() -> None:
    # Linear map without bias is scale-equivariant: f(2x) == 2 f(x)
    layer = nn.Linear(4, 3, bias=False)
    contract = EquivarianceContract(
        "scale_equiv",
        input_transform=lambda x: 2.0 * x,
        output_transform=lambda y: 2.0 * y,
        cond=4.0,
    )
    inputs = [torch.randn(3, 4), torch.randn(3, 4)]
    v_ok = check_contract(layer, contract, inputs)
    assert v_ok.passed

    # With nonzero bias, f(2x) != 2 f(x)
    biased = nn.Linear(4, 3, bias=True)
    with torch.no_grad():
        biased.bias.fill_(1.0)
    v_bad = check_contract(biased, contract, inputs)
    assert not v_bad.passed
    assert v_bad.counterexample is not None


def test_identity_contract_float16_bfloat16_cond_tolerance() -> None:
    # Low-precision model vs float64 reference
    torch.manual_seed(0)
    w64 = torch.randn(3, 4, dtype=torch.float64)
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        w = w64.to(dt)
        inputs = [torch.randn(2, 4, dtype=dt)]
        v = check_contract(
            lambda x, w=w: x @ w.T,
            IdentityContract(
                f"id_{dt}",
                reference=lambda x, w64=w64: (x.to(torch.float64) @ w64.T).to(x.dtype),
                cond=16.0,
            ),
            inputs,
        )
        assert v.passed, f"failed for {dt}: max_abs={v.max_abs_err}, tol={v.tolerance}"


# --------------------------------------------------------------------------- StabilityContract


def test_stability_contract_pass_and_fail_and_deterministic() -> None:
    # f(x) = 2 * x has exact Lipschitz constant 2.0 in every p-norm
    inputs = [torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)]

    v_pass = check_contract(
        lambda x: 2.0 * x,
        StabilityContract(
            "lip_ok", eps=1e-4, lipschitz_bound=2.01, norm="l2", seed=7, n_perturb=12
        ),
        inputs,
    )
    assert v_pass.passed

    v_fail = check_contract(
        lambda x: 2.0 * x,
        StabilityContract(
            "lip_tight", eps=1e-4, lipschitz_bound=1.5, norm="l2", seed=7, n_perturb=12
        ),
        inputs,
    )
    assert not v_fail.passed
    assert v_fail.counterexample is not None
    assert v_fail.counterexample.reason == "lipschitz_exceeded"

    # Deterministic across repeated calls
    v_fail_2 = check_contract(
        lambda x: 2.0 * x,
        StabilityContract(
            "lip_tight", eps=1e-4, lipschitz_bound=1.5, norm="l2", seed=7, n_perturb=12
        ),
        inputs,
    )
    assert v_fail.max_abs_err == v_fail_2.max_abs_err
    assert v_fail.max_rel_err == v_fail_2.max_rel_err

    # Also test l1 and linf norms
    for norm in ("l1", "linf"):
        v_norm = check_contract(
            lambda x: 3.0 * x,
            StabilityContract(
                f"lip_{norm}", eps=1e-3, lipschitz_bound=3.01, norm=norm, seed=1, n_perturb=6
            ),
            inputs,
        )
        assert v_norm.passed


# --------------------------------------------------------------------------- Exhaustive domain gate


def test_exhaustive_domain_requires_valid_exact_domain_and_no_duplicates() -> None:
    # 2-bit boolean domain: 4 distinct elements
    domain_inputs = [
        torch.tensor([0.0, 0.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([1.0, 1.0]),
    ]
    domain_digest = FiniteDomain.digest_of(domain_inputs)
    domain = FiniteDomain(name="bool2", size=4, domain_digest=domain_digest)

    verdict = check_contract(
        lambda x: x.sum().unsqueeze(0),
        ShapeDtypeContract("sum_shape", (1,), torch.float32),
        domain_inputs,
        exact_domain=domain,
        exhaustive=True,
    )
    assert verdict.passed
    assert verdict.evidence_kind is EvidenceKind.exhaustive
    assert verdict.n_checked == 4

    # Fake exhaustive=True without exact_domain -> refused
    with pytest.raises(EvalError) as exc:
        check_contract(
            lambda x: x,
            ShapeDtypeContract("s", (2,), torch.float32),
            domain_inputs,
            exhaustive=True,
        )
    assert exc.value.code == "eval.contract"

    # Size mismatch -> refused
    with pytest.raises(EvalError) as exc:
        check_contract(
            lambda x: x,
            ShapeDtypeContract("s", (2,), torch.float32),
            domain_inputs[:3],
            exact_domain=FiniteDomain(name="bool2", size=4),
            exhaustive=True,
        )
    assert exc.value.code == "eval.contract"

    # Duplicate inputs even with matching count -> refused!
    dup_inputs = [domain_inputs[0], domain_inputs[0], domain_inputs[1], domain_inputs[2]]
    with pytest.raises(EvalError) as exc:
        check_contract(
            lambda x: x,
            ShapeDtypeContract("s", (2,), torch.float32),
            dup_inputs,
            exact_domain=FiniteDomain(name="bool2", size=4),
            exhaustive=True,
        )
    assert exc.value.code == "eval.contract"

    # Digest mismatch -> refused!
    wrong_digest_domain = FiniteDomain(name="bool2", size=4, domain_digest="0" * 64)
    with pytest.raises(EvalError) as exc:
        check_contract(
            lambda x: x,
            ShapeDtypeContract("s", (2,), torch.float32),
            domain_inputs,
            exact_domain=wrong_digest_domain,
            exhaustive=True,
        )
    assert exc.value.code == "eval.contract"


# ------------------------------------------------------------------- Counterexample & Verdict JSON


def test_counterexample_replayable_and_bounded_payload_json_roundtrip() -> None:
    x_small = torch.tensor([[1.25, -0.0], [3.5, -4.75]], dtype=torch.float32)
    verdict = check_contract(
        lambda x: x + 1.0,
        IdentityContract("mismatch", reference=lambda x: x, exact=False),
        [x_small],
    )
    assert not verdict.passed
    ce = verdict.counterexample
    assert ce is not None
    assert ce.payload is not None
    assert ce.payload_truncated is False

    # Canonical JSON round-trip of full verdict and counterexample
    raw = canonical_dumps(verdict.to_json())
    restored = type(verdict).from_json(canonical_loads(raw))
    assert restored == verdict
    assert restored.counterexample == ce

    # Replay witness bit-exactly (preserving -0.0!)
    replayed = restored.counterexample.replay_input()
    assert isinstance(replayed, torch.Tensor)
    assert replayed.dtype == x_small.dtype
    assert replayed.shape == x_small.shape
    assert torch.equal(replayed.view(torch.uint8), x_small.view(torch.uint8))

    # Huge tensor respects max_payload_bytes cap and never blows up JSON
    x_huge = torch.ones(100, 100, dtype=torch.float32)  # 40,000 raw bytes > 1024 cap
    v_huge = check_contract(
        lambda x: x + 1.0,
        IdentityContract("huge_mismatch", reference=lambda x: x),
        [x_huge],
        max_payload_bytes=1024,
    )
    assert not v_huge.passed
    assert v_huge.counterexample is not None
    assert v_huge.counterexample.payload is None
    assert v_huge.counterexample.payload_truncated is True
    raw_huge = canonical_dumps(v_huge.to_json())
    assert len(raw_huge.encode("utf-8")) < 4096
    assert type(v_huge).from_json(canonical_loads(raw_huge)) == v_huge


def test_check_contract_rejects_empty_or_non_sequence_inputs() -> None:
    c = ShapeDtypeContract("s", (2,), torch.float32)
    with pytest.raises(EvalError) as exc:
        check_contract(lambda x: x, c, [])
    assert exc.value.code == "eval.invalid"

    with pytest.raises(EvalError) as exc:
        check_contract(lambda x: x, c, torch.ones(2))  # type: ignore[arg-type]
    assert exc.value.code == "eval.invalid"


def test_complex_tensor_identity_and_counterexample_replay() -> None:
    z = torch.tensor([1.0 + 2.0j, -3.5 + 0.25j], dtype=torch.complex64)
    v_ok = check_contract(
        lambda t: t.conj(),
        IdentityContract("conj_exact", reference=lambda t: torch.conj(t), exact=True),
        [z],
    )
    assert v_ok.passed
    assert v_ok.max_abs_err == 0.0

    v_bad = check_contract(
        lambda t: t + 1.0j,
        IdentityContract("conj_bad", reference=lambda t: t),
        [z],
    )
    assert not v_bad.passed
    assert v_bad.counterexample is not None
    replayed = v_bad.counterexample.replay_input()
    assert isinstance(replayed, torch.Tensor)
    assert replayed.dtype == torch.complex64
    assert torch.equal(replayed, z)


def test_stability_contract_refuses_non_float_and_underflow() -> None:
    c_int = StabilityContract("s_int", eps=1e-3, lipschitz_bound=1.0)
    with pytest.raises(EvalError) as exc:
        check_contract(lambda x: x.float(), c_int, [torch.tensor([1, 2], dtype=torch.int64)])
    assert exc.value.code == "eval.contract"

    # Perturbation eps=1e-20 underflows to 0.0 when added to 1.0 in float32
    c_uf = StabilityContract("s_uf", eps=1e-20, lipschitz_bound=1.0)
    with pytest.raises(EvalError) as exc:
        check_contract(lambda x: x, c_uf, [torch.tensor([1.0, 2.0], dtype=torch.float32)])
    assert exc.value.code == "eval.contract"


def test_exact_contract_refuses_explicit_tolerances_and_verdict_invariants() -> None:
    with pytest.raises(EvalError) as exc:
        InvarianceContract("bad_exact", transform=lambda x: x, atol=1e-5, exact=True)
    assert exc.value.code == "eval.invalid"

    with pytest.raises(EvalError) as exc:
        EquivarianceContract(
            "bad_equiv",
            input_transform=lambda x: x,
            output_transform=lambda y: y,
            rtol=1e-4,
            exact=True,
        )
    assert exc.value.code == "eval.invalid"

    # Empty & 0-d scalar tensor shape checks
    v_scalar = check_contract(
        lambda x: x.sum(),
        ShapeDtypeContract("scalar", (), torch.float32),
        [torch.tensor([1.0, 2.0])],
    )
    assert v_scalar.passed

    v_empty = check_contract(
        lambda x: x,
        IdentityContract("empty_exact", reference=lambda x: x.clone(), exact=True),
        [torch.empty(0, 3, dtype=torch.float32)],
    )
    assert v_empty.passed

    # Counterexample invariant: passed=True with counterexample or passed=False without one
    env = HardwareEnv.capture("cpu")
    hex64 = "c" * 64
    ce = Counterexample(
        index=0,
        reason="mismatch",
        inputs_digest=hex64,
        expected_summary="0",
        actual_summary="1",
        max_abs_err=1.0,
        max_rel_err=1.0,
        tolerance=(0.0, 0.0),
        dtype="float32",
        hardware_env=env,
    )
    from arah.eval.contracts import ContractVerdict

    with pytest.raises(EvalError):
        ContractVerdict(
            contract_name="c",
            passed=True,
            evidence_kind=EvidenceKind.sampled,
            n_checked=1,
            max_abs_err=0.0,
            max_rel_err=0.0,
            tolerance=None,
            counterexample=ce,
            hardware_env=env,
            inputs_digest=hex64,
        )
    with pytest.raises(EvalError):
        ContractVerdict(
            contract_name="c",
            passed=False,
            evidence_kind=EvidenceKind.sampled,
            n_checked=1,
            max_abs_err=1.0,
            max_rel_err=1.0,
            tolerance=None,
            counterexample=None,
            hardware_env=env,
            inputs_digest=hex64,
        )
