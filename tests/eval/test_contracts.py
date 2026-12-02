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
    ContractVerdict,
    Counterexample,
    EquivarianceContract,
    EvidenceKind,
    FiniteDomain,
    HardwareEnv,
    IdentityContract,
    InvarianceContract,
    ShapeDtypeContract,
    StabilityContract,
    _summarize_value,
    _tensor_norm_f64,
    check_contract,
    tol_for_dtype,
)

# --------------------------------------------------------------------------- import discipline


def test_no_eager_store_import_or_global_hooks() -> None:
    """Importing arah.eval.contracts must not eagerly load arah.store or install hooks."""
    import subprocess

    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import arah.eval.contracts; "
        "from torch.overrides import _get_current_function_mode_stack; "
        "from torch.utils._python_dispatch import _get_current_dispatch_mode_stack; "
        "assert 'arah.store' not in sys.modules; "
        "assert len(_get_current_dispatch_mode_stack()) == 0; "
        "assert len(_get_current_function_mode_stack()) == 0"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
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


# ---------------------------------------------------------------- Fix Round 1 regression tests


def test_stability_rejects_empty_nonfinite_and_overflow_perturbations() -> None:
    c = StabilityContract("stab", eps=1e-3, lipschitz_bound=2.0, seed=0, n_perturb=4)

    # Empty floating-point input -> EvalError("eval.contract")
    with pytest.raises(EvalError) as exc:
        check_contract(lambda x: x, c, [torch.empty(0, 3, dtype=torch.float32)])
    assert exc.value.code == "eval.contract"

    # Non-finite inputs (NaN, +Inf, -Inf) -> EvalError("eval.contract")
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(EvalError) as exc:
            check_contract(lambda x: x, c, [torch.tensor([1.0, bad_val], dtype=torch.float32)])
        assert exc.value.code == "eval.contract"

    # Perturbation overflow in float16 -> non-finite delta / x_pert -> EvalError("eval.contract")
    c_overflow_delta = StabilityContract("ov_d", eps=1e6, lipschitz_bound=2.0, seed=0, n_perturb=2)
    with pytest.raises(EvalError) as exc:
        check_contract(
            lambda x: x, c_overflow_delta, [torch.tensor([1.0, 2.0], dtype=torch.float16)]
        )
    assert exc.value.code == "eval.contract"

    c_overflow_xpert = StabilityContract(
        "ov_x", eps=1000.0, lipschitz_bound=2.0, seed=0, n_perturb=4
    )
    with pytest.raises(EvalError) as exc:
        check_contract(
            lambda x: x,
            c_overflow_xpert,
            [torch.tensor([65504.0, 65504.0], dtype=torch.float16)],
        )
    assert exc.value.code == "eval.contract"


def test_stability_complex_outputs_bool_rejection_and_nonfinite_allowed_never_pass() -> None:
    # _tensor_norm_f64 preserves imaginary component on complex tensors
    imag_vec = torch.tensor([0.0 + 3.0j, 0.0 + 4.0j], dtype=torch.complex64)
    assert math.isclose(_tensor_norm_f64(imag_vec, "l2"), 5.0, rel_tol=1e-6)
    assert math.isclose(_tensor_norm_f64(imag_vec, "linf"), 4.0, rel_tol=1e-6)
    assert math.isclose(_tensor_norm_f64(imag_vec, "l1"), 7.0, rel_tol=1e-6)

    # Purely imaginary linear map f(x) = 5j * x has Lipschitz constant 5.0 (must fail bound 2.0!)
    x = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    for norm in ("l2", "linf", "l1"):
        v_fail = check_contract(
            lambda t: (5.0 * t).to(torch.complex128) * 1j,
            StabilityContract(f"cplx_fail_{norm}", eps=1e-3, lipschitz_bound=2.0, norm=norm),
            [x],
        )
        assert not v_fail.passed
        assert v_fail.counterexample is not None
        assert v_fail.counterexample.reason == "lipschitz_exceeded"

        v_ok = check_contract(
            lambda t: (2.0 * t).to(torch.complex128) * 1j,
            StabilityContract(f"cplx_ok_{norm}", eps=1e-3, lipschitz_bound=2.01, norm=norm),
            [x],
        )
        assert v_ok.passed

    # torch.bool output cleanly returns type_mismatch counterexample (both on y and y_pert)
    v_bool_y = check_contract(
        lambda t: t > 0,
        StabilityContract("bool_y", eps=1e-2, lipschitz_bound=1.0),
        [x],
    )
    assert not v_bool_y.passed
    assert v_bool_y.counterexample is not None
    assert v_bool_y.counterexample.reason == "type_mismatch"

    calls = {"n": 0}

    def bool_on_pert(t: torch.Tensor) -> torch.Tensor:
        calls["n"] += 1
        return t if calls["n"] == 1 else (t > 0)

    v_bool_pert = check_contract(
        bool_on_pert,
        StabilityContract("bool_pert", eps=1e-2, lipschitz_bound=1.0, n_perturb=2),
        [x],
    )
    assert not v_bool_pert.passed
    assert v_bool_pert.counterexample is not None
    assert v_bool_pert.counterexample.reason == "type_mismatch"

    # Overflowing allowed = lipschitz_bound * delta_norm -> inf MUST NOT pass
    v_inf_allowed = check_contract(
        lambda t: t,
        StabilityContract("inf_allowed", eps=1e10, lipschitz_bound=1e308, n_perturb=2),
        [torch.tensor([1.0, 2.0], dtype=torch.float64)],
    )
    assert not v_inf_allowed.passed
    assert v_inf_allowed.counterexample is not None
    assert v_inf_allowed.counterexample.reason == "lipschitz_exceeded"


def test_int64_and_uint64_exact_difference_no_float64_precision_loss_and_summary() -> None:
    # 2**60 vs 2**60 + 1 collapses in float64, must NEVER yield max_abs_err=0.0 or pass!
    a_i64 = torch.tensor([1 << 60], dtype=torch.int64)
    b_i64 = torch.tensor([(1 << 60) + 1], dtype=torch.int64)

    v_i64_tol = check_contract(
        lambda _x: a_i64,
        IdentityContract("i64_tol", reference=lambda _x: b_i64, exact=False),
        [torch.tensor([0])],
    )
    assert not v_i64_tol.passed
    assert v_i64_tol.max_abs_err == 1.0
    assert v_i64_tol.max_rel_err > 0.0
    assert v_i64_tol.counterexample is not None
    assert v_i64_tol.counterexample.reason == "tolerance_exceeded"

    v_i64_exact = check_contract(
        lambda _x: a_i64,
        IdentityContract("i64_exact", reference=lambda _x: b_i64, exact=True),
        [torch.tensor([0])],
    )
    assert not v_i64_exact.passed
    assert v_i64_exact.max_abs_err == 1.0
    assert v_i64_exact.counterexample is not None
    # Must be bit_mismatch, NEVER signed_zero_mismatch for integer tensors!
    assert v_i64_exact.counterexample.reason == "bit_mismatch"

    # uint64: 2**63 + 1 vs 2**63 + 2
    u1 = (1 << 63) + 1
    u2 = (1 << 63) + 2
    a_u64 = torch.tensor([u1], dtype=torch.uint64)
    b_u64 = torch.tensor([u2], dtype=torch.uint64)

    v_u64_tol = check_contract(
        lambda _x: a_u64,
        IdentityContract("u64_tol", reference=lambda _x: b_u64, exact=False),
        [torch.tensor([0])],
    )
    assert not v_u64_tol.passed
    assert v_u64_tol.max_abs_err == 1.0
    assert v_u64_tol.max_rel_err > 0.0

    v_u64_exact = check_contract(
        lambda _x: a_u64,
        IdentityContract("u64_exact", reference=lambda _x: b_u64, exact=True),
        [torch.tensor([0])],
    )
    assert not v_u64_exact.passed
    assert v_u64_exact.max_abs_err == 1.0
    assert v_u64_exact.counterexample is not None
    assert v_u64_exact.counterexample.reason == "bit_mismatch"

    # Extreme signed int64 difference (-2**63 vs 2**63 - 1) without overflow
    v_extreme = check_contract(
        lambda _x: torch.tensor([-(1 << 63)], dtype=torch.int64),
        IdentityContract(
            "i64_extreme",
            reference=lambda _x: torch.tensor([(1 << 63) - 1], dtype=torch.int64),
            exact=False,
        ),
        [torch.tensor([0])],
    )
    assert not v_extreme.passed
    assert v_extreme.max_abs_err == float((1 << 64) - 1)

    # _summarize_value for uint64 must not wrap to signed int64
    summary = _summarize_value(torch.tensor([u1, u2 + 3], dtype=torch.uint64))
    assert f"min={u1}" in summary
    assert f"max={u2 + 3}" in summary
    assert "-" not in summary


def test_stability_refuses_exhaustive_true() -> None:
    domain_inputs = [
        torch.tensor([0.0, 0.0], dtype=torch.float32),
        torch.tensor([1.0, 1.0], dtype=torch.float32),
    ]
    domain = FiniteDomain("d2", 2, domain_digest=FiniteDomain.digest_of(domain_inputs))
    with pytest.raises(EvalError) as exc:
        check_contract(
            lambda x: x,
            StabilityContract("stab_exh", eps=1e-2, lipschitz_bound=2.0),
            domain_inputs,
            exact_domain=domain,
            exhaustive=True,
        )
    assert exc.value.code == "eval.contract"


def test_negative_inf_passed_nonfinite_neg_zero_counterexample_and_hw_json_hardening() -> None:
    env = HardwareEnv.capture("cpu", dtype=torch.float32)
    hex64 = "d" * 64

    # -inf rejected whenever min_value is not None (even with allow_non_finite=True)
    for bad_abs, bad_rel in [(float("-inf"), 0.0), (0.0, float("-inf"))]:
        with pytest.raises(EvalError) as exc:
            Counterexample(
                index=0,
                reason="mismatch",
                inputs_digest=hex64,
                expected_summary="a",
                actual_summary="b",
                max_abs_err=bad_abs,
                max_rel_err=bad_rel,
                tolerance=(0.0, 0.0),
                dtype="float32",
                hardware_env=env,
            )
        assert exc.value.code == "eval.invalid"

    # passed=True rejects non-finite max_abs_err or NaN max_rel_err
    for bad_abs, bad_rel in [
        (float("nan"), 0.0),
        (float("inf"), 0.0),
        (0.0, float("nan")),
        (float("-inf"), 0.0),
    ]:
        with pytest.raises(EvalError) as exc:
            ContractVerdict(
                contract_name="c",
                passed=True,
                evidence_kind=EvidenceKind.sampled,
                n_checked=1,
                max_abs_err=bad_abs,
                max_rel_err=bad_rel,
                tolerance=None,
                counterexample=None,
                hardware_env=env,
                inputs_digest=hex64,
            )
        assert exc.value.code == "eval.invalid"

    # passed=True allows finite max_abs_err with +inf max_rel_err (e.g. expected == 0)
    ok_inf_rel = ContractVerdict(
        contract_name="c",
        passed=True,
        evidence_kind=EvidenceKind.sampled,
        n_checked=1,
        max_abs_err=1e-7,
        max_rel_err=float("inf"),
        tolerance=(1e-6, 1e-6),
        counterexample=None,
        hardware_env=env,
        inputs_digest=hex64,
    )
    assert math.isinf(ok_inf_rel.max_rel_err)

    # -0.0 normalized to +0.0 so canonical JSON never emits -0x0.0p+0
    ce_zero = Counterexample(
        index=0,
        reason="mismatch",
        inputs_digest=hex64,
        expected_summary="a",
        actual_summary="b",
        max_abs_err=-0.0,
        max_rel_err=-0.0,
        tolerance=(-0.0, -0.0),
        dtype="float32",
        hardware_env=env,
    )
    assert math.copysign(1.0, ce_zero.max_abs_err) == 1.0  # type: ignore[arg-type]
    assert math.copysign(1.0, ce_zero.max_rel_err) == 1.0  # type: ignore[arg-type]
    assert "-0x0.0p+0" not in canonical_dumps(ce_zero.to_json())

    verdict_zero = ContractVerdict(
        contract_name="c",
        passed=True,
        evidence_kind=EvidenceKind.sampled,
        n_checked=1,
        max_abs_err=-0.0,
        max_rel_err=-0.0,
        tolerance=(-0.0, -0.0),
        counterexample=None,
        hardware_env=env,
        inputs_digest=hex64,
    )
    assert "-0x0.0p+0" not in canonical_dumps(verdict_zero.to_json())

    # Counterexample rejects payload_truncated=True with non-None payload
    with pytest.raises(EvalError) as exc:
        Counterexample(
            index=0,
            reason="mismatch",
            inputs_digest=hex64,
            expected_summary="a",
            actual_summary="b",
            max_abs_err=1.0,
            max_rel_err=1.0,
            tolerance=(0.0, 0.0),
            dtype="float32",
            hardware_env=env,
            payload="1",
            payload_truncated=True,
        )
    assert exc.value.code == "eval.invalid"

    # Counterexample.replay_input() wraps malformed tensor payloads into EvalError("eval.invalid")
    bad_payloads = [
        canonical_dumps({"__arah_tensor__": True}),
        canonical_dumps(
            {"__arah_tensor__": True, "dtype": "float32", "shape": [2], "data_b64": "!!!not_b64!!!"}
        ),
        canonical_dumps(
            {"__arah_tensor__": True, "dtype": "float32", "shape": [2], "data_b64": "AAAA"}
        ),
        canonical_dumps(
            {"__arah_tensor__": True, "dtype": "float32", "shape": [-1], "data_b64": ""}
        ),
        canonical_dumps(
            {"__arah_tensor__": True, "dtype": "not_a_dtype", "shape": [1], "data_b64": "AAAA"}
        ),
    ]
    for bad_p in bad_payloads:
        ce_bad = Counterexample(
            index=0,
            reason="mismatch",
            inputs_digest=hex64,
            expected_summary="a",
            actual_summary="b",
            max_abs_err=1.0,
            max_rel_err=1.0,
            tolerance=None,
            dtype="float32",
            hardware_env=env,
            payload=bad_p,
        )
        with pytest.raises(EvalError) as exc:
            ce_bad.replay_input()
        assert exc.value.code == "eval.invalid"

    # LOW #1: HardwareEnv.from_json rejects integer dtype_eps
    bad_hw = env.to_json()
    bad_hw["dtype_eps"] = 1
    with pytest.raises(EvalError) as exc:
        HardwareEnv.from_json(bad_hw)
    assert exc.value.code == "eval.invalid"


# ---------------------------------------------------------------- Fix Round 2 regression tests


@pytest.mark.parametrize("out_dtype", [torch.int64, torch.uint64, torch.int32, torch.uint8])
def test_stability_and_identity_0d_scalar_integer_outputs(out_dtype: torch.dtype) -> None:
    x = torch.tensor([0.0, 0.0], dtype=torch.float32)

    # Constant 0-D scalar integer model passes StabilityContract with 0 error
    def const_scalar(_inp: torch.Tensor) -> torch.Tensor:
        return torch.tensor(7, dtype=out_dtype)

    v_pass = check_contract(
        const_scalar,
        StabilityContract("const_0d_int", eps=1e-2, lipschitz_bound=1.0, norm="l2", n_perturb=4),
        [x],
    )
    assert v_pass.passed
    assert v_pass.max_abs_err == 0.0
    assert v_pass.max_rel_err == 0.0

    # Step-function 0-D scalar integer model fails StabilityContract cleanly (never TypeError!)
    def step_scalar(inp: torch.Tensor) -> torch.Tensor:
        val = 10 if float(inp.sum().item()) >= 0.0 else 5
        return torch.tensor(val, dtype=out_dtype)

    v_fail = check_contract(
        step_scalar,
        StabilityContract("step_0d_int", eps=1e-2, lipschitz_bound=1.0, norm="l2", n_perturb=8),
        [x],
    )
    assert not v_fail.passed
    assert v_fail.counterexample is not None
    assert v_fail.counterexample.reason == "lipschitz_exceeded"
    assert v_fail.max_abs_err > 0.0

    # IdentityContract on 0-D scalar integer tensors (both equal and differing by 1)
    v_id_eq = check_contract(
        lambda _inp: torch.tensor(42, dtype=out_dtype),
        IdentityContract("id_0d_eq", reference=lambda _inp: torch.tensor(42, dtype=out_dtype)),
        [x],
    )
    assert v_id_eq.passed
    assert v_id_eq.max_abs_err == 0.0

    v_id_diff = check_contract(
        lambda _inp: torch.tensor(43, dtype=out_dtype),
        IdentityContract("id_0d_diff", reference=lambda _inp: torch.tensor(42, dtype=out_dtype)),
        [x],
    )
    assert not v_id_diff.passed
    assert v_id_diff.max_abs_err == 1.0


# ------------------------------------------------------- LyapunovStabilityAnalysis & Contract


def test_lyapunov_stability_analysis_exact_formulas_and_strict_json() -> None:
    import json

    import numpy as np

    from arah.eval.contracts import (
        LyapunovStabilityReport,
        lyapunov_stability_analysis,
    )
    from arah.src_comp.circuits import compile_lqr_circuit

    # 1. Exact scalar analytical check
    rep = lyapunov_stability_analysis(
        [[0.5]],
        [[4.0]],
        disturbance_bound=0.2,
        disturbance_gain=1.5,
        open_loop_unstable_rate=1.25,
        u_max=2.5,
        deadzone_eps=0.1,
        step_perturbation=0.18,
    )
    assert isinstance(rep, LyapunovStabilityReport)
    assert rep.is_contracting is True
    assert rep.is_schur_stable is True
    assert rep.contraction_rate == pytest.approx(0.25, abs=1e-12)
    assert rep.sqrt_contraction_rate == pytest.approx(0.5, abs=1e-12)
    # R_ISS = (1.5 * 0.2) / (1 - 0.5) = 0.6 in P-norm
    assert rep.iss_tube_radius == pytest.approx(0.6, abs=1e-12)
    # Exact consistent Lyapunov energy bound V(x) = ||x||_P^2 <= R_ISS^2 = 0.36
    assert rep.iss_lyapunov_radius == pytest.approx(0.36, abs=1e-12)
    assert rep.iss_additive_lyapunov_radius is None
    # R_esc = 2.5 / (1.25 - 1.0) = 10.0
    assert rep.escape_wall_radius == pytest.approx(10.0, abs=1e-12)
    # Deadzone chattering threshold = 2 * 0.1 = 0.2; 0.18 <= 0.2 -> True
    assert rep.max_chattering_free_step == pytest.approx(0.2, abs=1e-12)
    assert rep.chattering_free is True
    assert json.dumps(rep.to_json(), allow_nan=False)

    # Optional additive V-energy offset c_iss = 0.3 -> c_iss / (1 - rho) = 0.3 / 0.75 = 0.4
    rep_add = lyapunov_stability_analysis([[0.5]], [[4.0]], iss_energy_offset=0.3)
    assert rep_add.iss_additive_lyapunov_radius == pytest.approx(0.4, abs=1e-12)
    assert json.dumps(rep_add.to_json(), allow_nan=False)

    # Chattering violation when step_perturbation > 2 * deadzone_eps
    rep_chat = lyapunov_stability_analysis(
        [[0.5]], [[1.0]], deadzone_eps=0.1, step_perturbation=0.25
    )
    assert rep_chat.chattering_free is False

    # Non-contracting system: ISS radii MUST be None (never math.inf!)
    rep_nc = lyapunov_stability_analysis(
        [[1.05]], [[2.0]], disturbance_bound=0.5, open_loop_unstable_rate=0.9, u_max=1.0
    )
    assert rep_nc.is_contracting is False
    assert rep_nc.iss_tube_radius is None
    assert rep_nc.iss_lyapunov_radius is None
    assert rep_nc.escape_wall_radius is None  # open_loop_unstable_rate <= 1.0
    assert json.dumps(rep_nc.to_json(), allow_nan=False)

    # Integration with compile_lqr_circuit
    a_sys = np.array([[1.0, 0.1], [0.0, 1.0]], dtype=np.float64)
    b_sys = np.array([[0.005], [0.1]], dtype=np.float64)
    lqr = compile_lqr_circuit(a_sys, b_sys, np.eye(2), [[0.5]])
    rep_lqr = lyapunov_stability_analysis(lqr.A_cl, lqr.lyapunov_P, disturbance_bound=0.05)
    assert rep_lqr.is_contracting is True
    assert rep_lqr.contraction_rate == pytest.approx(lqr.contraction_factor, abs=1e-12)
    assert rep_lqr.iss_tube_radius is not None
    assert rep_lqr.iss_tube_radius > 0.0

    # Validation rejections
    for bad_p in (
        [[1.0, 0.0], [0.0, -0.5]],
        [[0.0, 0.0], [0.0, 1.0]],
        [[1.0, 2.0], [0.0, 1.0]],
        [[float("nan"), 0.0], [0.0, 1.0]],
        [[True, False], [False, True]],
    ):
        with pytest.raises(EvalError) as exc:
            lyapunov_stability_analysis(np.eye(2) * 0.5, bad_p)
        assert exc.value.code == "eval.invalid"


def test_lyapunov_stability_contract_check_contract_and_counterexamples() -> None:
    import numpy as np

    from arah.eval.contracts import Contract, LyapunovStabilityContract
    from arah.src_comp.circuits import compile_lqr_circuit

    a_sys = np.array([[1.0, 0.1], [0.0, 1.0]], dtype=np.float64)
    b_sys = np.array([[0.005], [0.1]], dtype=np.float64)
    lqr = compile_lqr_circuit(a_sys, b_sys, np.eye(2), [[0.5]])

    # 1. Direct controller mode (dynamics_A / dynamics_B) on batched + single states
    c_ctrl = LyapunovStabilityContract(
        name="lqr_controller_decay",
        p_matrix=lqr.lyapunov_P,
        contraction_rate=lqr.contraction_factor + 1e-9,
        n_steps=5,
        dynamics_A=a_sys,
        dynamics_B=b_sys,
    )
    assert isinstance(c_ctrl, Contract)
    states = [
        torch.tensor([1.0, -0.5], dtype=torch.float64),
        torch.tensor([[2.0, 1.0], [-1.5, 0.3], [0.0, 0.0]], dtype=torch.float64),
    ]
    verdict_ok = check_contract(lqr.circuit, c_ctrl, states)
    assert verdict_ok.passed is True
    assert verdict_ok.counterexample is None
    assert ContractVerdict.from_json(verdict_ok.to_json()) == verdict_ok

    # 2. Closed-loop dynamics callable mode with FiniteDomain exhaustive=True
    finite_states = [
        torch.tensor([float(i), float(j)], dtype=torch.float64)
        for i in (-2, -1, 1, 2)
        for j in (-1, 1)
    ]
    dom = FiniteDomain(
        name="lqr_grid_8",
        size=len(finite_states),
        domain_digest=FiniteDomain.digest_of(finite_states),
    )
    c_dyn = LyapunovStabilityContract(
        name="lqr_step_exhaustive",
        p_matrix=lqr.lyapunov_P,
        contraction_rate=lqr.contraction_factor + 1e-9,
        n_steps=3,
    )
    verdict_exh = check_contract(
        lambda x: lqr.circuit.step(x, a_sys, b_sys),
        c_dyn,
        finite_states,
        exact_domain=dom,
        exhaustive=True,
    )
    assert verdict_exh.passed is True
    assert verdict_exh.evidence_kind is EvidenceKind.exhaustive

    # 3. Unstable dynamics fails with replayable Counterexample
    c_strict = LyapunovStabilityContract(
        name="must_contract",
        p_matrix=[[1.0, 0.0], [0.0, 1.0]],
        contraction_rate=0.9,
        n_steps=2,
    )
    verdict_bad = check_contract(
        lambda x: 1.2 * x,
        c_strict,
        [torch.tensor([1.0, 0.0], dtype=torch.float64)],
    )
    assert verdict_bad.passed is False
    assert verdict_bad.counterexample is not None
    assert verdict_bad.counterexample.reason == "lyapunov_decay_violated"
    replayed = verdict_bad.counterexample.replay_input()
    assert torch.equal(replayed, torch.tensor([1.0, 0.0], dtype=torch.float64))

    # 4. ISS offset allows bounded disturbance inside V(x_{t+1}) <= rho V(x_t) + c_iss
    c_iss = LyapunovStabilityContract(
        name="iss_decay",
        p_matrix=[[1.0, 0.0], [0.0, 1.0]],
        contraction_rate=0.5,
        iss_offset=0.05,
        n_steps=4,
    )
    v_iss = check_contract(
        lambda x: 0.5 * x + torch.tensor([0.05, 0.0], dtype=torch.float64),
        c_iss,
        [torch.tensor([2.0, -1.0], dtype=torch.float64)],
    )
    assert v_iss.passed is True


def test_lyapunov_spd_scale_invariance_iss_simulation_and_linalg_error_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from arah.eval.contracts import LyapunovStabilityContract, lyapunov_stability_analysis
    from arah.src_comp.circuits import compile_lqr_circuit

    # HIGH-3: Reject 100%-asymmetric small matrix and tiny negative SPD matrix
    for bad_p in (
        [[1e-9, 1e-9], [0.0, 1e-9]],
        [[-1e-11]],
        [[0.0]],
    ):
        a_dim = len(bad_p)
        with pytest.raises(EvalError) as exc_bad:
            lyapunov_stability_analysis(np.eye(a_dim) * 0.5, bad_p)
        assert exc_bad.value.code == "eval.invalid"

    # HIGH-3: Accept small-scale (1e-50) and large-scale (1e200) well-conditioned SPD P cleanly
    for p_scale in (1e-50, 1e200):
        rep_s = lyapunov_stability_analysis([[0.5]], [[p_scale]], disturbance_bound=0.1)
        assert rep_s.is_contracting is True
        assert rep_s.contraction_rate == pytest.approx(0.25, abs=1e-12)
        assert rep_s.p_cond == pytest.approx(1.0, abs=1e-12)
        assert rep_s.iss_tube_radius == pytest.approx(0.2, abs=1e-12)
        assert rep_s.iss_lyapunov_radius == pytest.approx(0.04, abs=1e-12)

    c_small_p = LyapunovStabilityContract("tiny_p", p_matrix=[[1e-50]], contraction_rate=0.5)
    assert c_small_p.p_matrix == ((1e-50,),)

    # LOW-2a: Live simulation verifying exact P-norm tube R_ISS and V-energy tube R_ISS^2
    # Scalar worst-case disturbance ||w_t||_P = 2.0 (where P = 4 => w_t = 1.0)
    # Fixed point x_inf = 2.0 => ||x_inf||_P = 4.0 == R_ISS and V(x_inf) = 16.0 == R_ISS^2
    rep_sc = lyapunov_stability_analysis(
        [[0.5]],
        [[4.0]],
        disturbance_bound=2.0,
        disturbance_gain=1.0,
        iss_energy_offset=0.6,
    )
    assert rep_sc.iss_tube_radius == pytest.approx(4.0, abs=1e-12)
    assert rep_sc.iss_lyapunov_radius == pytest.approx(16.0, abs=1e-12)
    assert rep_sc.iss_additive_lyapunov_radius == pytest.approx(0.6 / 0.75, abs=1e-12)

    x_s = 0.0
    for _ in range(100):
        x_s = 0.5 * x_s + 1.0  # ||w_t||_P = sqrt(4 * 1^2) = 2.0 == gamma * d
        v_s = 4.0 * x_s * x_s
        p_norm_s = math.sqrt(v_s)
        assert p_norm_s <= rep_sc.iss_tube_radius + 1e-12
        assert v_s <= rep_sc.iss_lyapunov_radius + 1e-12
    assert math.sqrt(4.0 * x_s * x_s) == pytest.approx(rep_sc.iss_tube_radius, abs=1e-12)
    assert 4.0 * x_s * x_s == pytest.approx(rep_sc.iss_lyapunov_radius, abs=1e-12)

    # Live simulation of additive V-energy recurrence V_{t+1} = rho * V_t + c_iss
    v_add = 0.0
    for _ in range(100):
        v_add = rep_sc.contraction_rate * v_add + 0.6
        assert rep_sc.iss_additive_lyapunov_radius is not None
        assert v_add <= rep_sc.iss_additive_lyapunov_radius + 1e-12
    assert v_add == pytest.approx(rep_sc.iss_additive_lyapunov_radius, abs=1e-12)

    # Multi-dimensional 2D LQR closed-loop live simulation with exact P-norm disturbances
    a_sys = np.array([[1.0, 0.1], [0.0, 1.0]], dtype=np.float64)
    b_sys = np.array([[0.005], [0.1]], dtype=np.float64)
    lqr = compile_lqr_circuit(a_sys, b_sys, np.eye(2), [[0.5]])
    d_bound = 0.3
    rep_2d = lyapunov_stability_analysis(lqr.A_cl, lqr.lyapunov_P, disturbance_bound=d_bound)
    assert rep_2d.iss_tube_radius is not None
    assert rep_2d.iss_lyapunov_radius is not None
    assert rep_2d.iss_lyapunov_radius == pytest.approx(rep_2d.iss_tube_radius**2, rel=1e-12)

    rng = np.random.default_rng(42)
    x_vec = np.zeros(2, dtype=np.float64)
    p_mat = np.asarray(lqr.lyapunov_P, dtype=np.float64)
    for _ in range(200):
        raw_w = rng.normal(size=2)
        w_pnorm = math.sqrt(float(raw_w @ p_mat @ raw_w))
        w_vec = raw_w * (d_bound / w_pnorm)
        x_vec = lqr.A_cl @ x_vec + w_vec
        v_cur = float(x_vec @ p_mat @ x_vec)
        assert math.sqrt(v_cur) <= rep_2d.iss_tube_radius + 1e-9
        assert v_cur <= rep_2d.iss_lyapunov_radius + 1e-9

    # LOW-2b: LinAlgError in eigh/svd/eigvals wrapped cleanly into EvalError(code="eval.invalid")
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise np.linalg.LinAlgError("synthetic LAPACK failure")

    for fn_name in ("eigh", "svd", "eigvals"):
        with monkeypatch.context() as mp:
            mp.setattr(np.linalg, fn_name, _boom)
            with pytest.raises(EvalError) as exc_la:
                lyapunov_stability_analysis([[0.5]], [[1.0]])
            assert exc_la.value.code == "eval.invalid"

    # LOW-2c: Docstring no longer claims inaccurate "pure NumPy/stdlib"
    assert "pure NumPy/stdlib" not in (lyapunov_stability_analysis.__doc__ or "")
