"""Comprehensive tests for arah.eval.oracles (Milestone 4 Task M4.1)."""

from __future__ import annotations

import ctypes
import dataclasses
import functools
import sys
import warnings
from typing import NamedTuple

import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps, canonical_loads
from arah.claims import Claim, Exactness, Status
from arah.errors import EvalError, OracleError
from arah.eval.contracts import (
    _VERDICT_TOKEN,
    ContractVerdict,
    Counterexample,
    EvidenceKind,
    FiniteDomain,
    HardwareEnv,
    IdentityContract,
    ShapeDtypeContract,
    check_contract,
)
from arah.eval.oracles import (
    BoundVerifiedEvidence,
    ExhaustiveEvidence,
    FalsifiabilityResult,
    IndependenceResult,
    ModelCheckedEvidence,
    OracleGateReceipt,
    SampledEvidence,
    check_oracle_falsifiability,
    check_oracle_independence,
    evidence_from_json,
    run_oracle_gate,
    verify_contract_claim,
)
from arah.tensor_id import digest

# --------------------------------------------------------------------------- helpers


def _make_linear() -> tuple[nn.Linear, torch.Tensor, torch.Tensor]:
    torch.manual_seed(42)
    layer = nn.Linear(4, 3, bias=True)
    w_ref = layer.weight.detach().clone()
    b_ref = layer.bias.detach().clone()
    return layer, w_ref, b_ref


def _snapshot_digests(model: nn.Module) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, p in model.named_parameters():
        out[f"param:{name}"] = digest(p.detach())
    for name, b in model.named_buffers():
        out[f"buf:{name}"] = digest(b.detach())
    return out


# --------------------------------------------------------------------------- import & hook hygiene


def test_oracles_no_eager_store_or_leftover_hooks() -> None:
    assert "arah.store" not in sys.modules
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    assert len(_get_current_dispatch_mode_stack()) == 0
    assert len(_get_current_function_mode_stack()) == 0


# --------------------------------------------------------------------------- Split Evidence Kinds


def test_split_evidence_descriptors_canonical_json_roundtrip() -> None:
    env = HardwareEnv.capture(device="cpu", dtype=torch.float32)
    hex64 = "a" * 64

    ev_sampled = SampledEvidence(n_samples=16, seed=0, inputs_digest=hex64, hardware_env=env)
    assert ev_sampled.kind is EvidenceKind.sampled

    ev_exh = ExhaustiveEvidence(
        domain_name="bool4", domain_size=16, domain_digest=hex64, hardware_env=env
    )
    assert ev_exh.kind is EvidenceKind.exhaustive

    ev_bound = BoundVerifiedEvidence(
        tool="alpha-beta-crown",
        tool_version="2025.1",
        hardware_env=env,
        norm="linf",
        input_domain="[-1, 1]^4",
        sound_bound=1e-4,
        receipt_digest=hex64,
    )
    assert ev_bound.kind is EvidenceKind.bound_verified

    ev_mc = ModelCheckedEvidence(
        tool="lean4",
        tool_version="4.16.0",
        property_spec="forall x in Bool^4, f(x) = popcount(x)",
        hardware_env=env,
        receipt_digest=hex64,
    )
    assert ev_mc.kind is EvidenceKind.model_checked

    for ev in (ev_sampled, ev_exh, ev_bound, ev_mc):
        raw = canonical_dumps(ev.to_json())
        restored = evidence_from_json(canonical_loads(raw))
        assert restored == ev
        assert restored.kind is ev.kind


def test_split_evidence_rejects_invalid_fields() -> None:
    env = HardwareEnv.capture(device="cpu")
    hex64 = "b" * 64

    with pytest.raises(EvalError):
        SampledEvidence(n_samples=0, seed=0, inputs_digest=hex64, hardware_env=env)
    with pytest.raises(EvalError):
        SampledEvidence(n_samples=5, seed=True, inputs_digest=hex64, hardware_env=env)
    with pytest.raises(EvalError):
        SampledEvidence(n_samples=5, seed=0, inputs_digest="not-hex", hardware_env=env)
    with pytest.raises(EvalError):
        ExhaustiveEvidence(domain_name="  ", domain_size=4, domain_digest=hex64, hardware_env=env)
    with pytest.raises(EvalError):
        BoundVerifiedEvidence(
            tool="t",
            tool_version="1",
            hardware_env=env,
            norm="l2",
            input_domain="D",
            sound_bound=float("nan"),
            receipt_digest=hex64,
        )
    with pytest.raises(EvalError):
        BoundVerifiedEvidence(
            tool="t",
            tool_version="1",
            hardware_env=env,
            norm="l2",
            input_domain="D",
            sound_bound=-0.1,
            receipt_digest=hex64,
        )
    with pytest.raises(EvalError):
        ModelCheckedEvidence(
            tool="",
            tool_version="1",
            property_spec="P",
            hardware_env=env,
            receipt_digest=hex64,
        )


# ------------------------------------------------------------------------ Oracle Independence Gate


def test_independence_passes_for_clean_independent_oracle() -> None:
    layer, w_ref, b_ref = _make_linear()
    x = torch.randn(5, 4)

    def clean_oracle(inp: torch.Tensor, out: torch.Tensor) -> bool:
        expected = inp @ w_ref.T + b_ref
        return bool(torch.allclose(out, expected, atol=1e-5, rtol=1e-5))

    res = check_oracle_independence(layer, clean_oracle, x, strict=True)
    assert res.independent is True
    assert res.leaked_params == ()
    assert res.runtime_leaks == ()
    assert res.closure_leaks == ()
    assert len(res.limitations) >= 1

    # Canonical JSON round-trip
    assert IndependenceResult.from_json(canonical_loads(canonical_dumps(res.to_json()))) == res


def test_independence_allows_model_returning_view_of_parameter() -> None:
    """Legitimate oracle must not false-positive when model returns a parameter view."""

    class BiasOnly(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))

        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            return self.w  # output aliases parameter storage!

    model = BiasOnly()
    expected = torch.tensor([1.0, 2.0, 3.0])

    def clean_oracle(_x: torch.Tensor, y: torch.Tensor) -> bool:
        return bool(torch.equal(y, expected))

    res = check_oracle_independence(model, clean_oracle, torch.zeros(1), strict=True)
    assert res.independent is True


def test_independence_catches_all_leak_vectors() -> None:
    """Direct, detach().clone(), view(), data_ptr(), numpy(), tolist(), closure -> all caught."""
    layer, _w_ref, _b_ref = _make_linear()
    x = torch.randn(3, 4)

    # Use a global holder to test pure runtime detection (without closure capture) too
    global_box: dict[str, nn.Module | torch.Tensor] = {"m": layer, "w": layer.weight}

    def oracle_direct_runtime(inp: torch.Tensor, out: torch.Tensor) -> bool:
        w = global_box["w"]
        assert isinstance(w, torch.Tensor)
        return bool(torch.allclose(out, inp @ w.T + global_box["m"].bias))  # type: ignore[union-attr]

    def oracle_detach_clone(inp: torch.Tensor, out: torch.Tensor) -> bool:
        w = global_box["w"]
        assert isinstance(w, torch.Tensor)
        wc = w.detach().clone()
        return bool(out.shape[1] == wc.shape[0])

    def oracle_view(inp: torch.Tensor, out: torch.Tensor) -> bool:
        w = global_box["w"]
        assert isinstance(w, torch.Tensor)
        v = w.view(-1)
        return bool(v.sum().item() != 1e99)

    def oracle_data_ptr(inp: torch.Tensor, out: torch.Tensor) -> bool:
        w = global_box["w"]
        assert isinstance(w, torch.Tensor)
        return w.data_ptr() != 0

    def oracle_numpy(inp: torch.Tensor, out: torch.Tensor) -> bool:
        w = global_box["w"]
        assert isinstance(w, torch.Tensor)
        arr = w.detach().numpy()
        return bool(arr.size > 0)

    def oracle_tolist(inp: torch.Tensor, out: torch.Tensor) -> bool:
        w = global_box["w"]
        assert isinstance(w, torch.Tensor)
        vals = w.tolist()
        return len(vals) == 3

    # Closure capturing model directly without touching it at runtime
    def make_closure_oracle(m: nn.Module) -> object:
        def _inner(_inp: torch.Tensor, out: torch.Tensor) -> bool:
            _ = m
            return bool(out.numel() > 0)

        return _inner

    oracle_closure = make_closure_oracle(layer)

    # Pre-captured numpy view of model.weight in closure!
    w_np_view = layer.weight.detach().numpy()

    def oracle_precaptured_numpy(_inp: torch.Tensor, out: torch.Tensor) -> bool:
        return bool(float(w_np_view.sum()) != 1e99)

    # functools.partial holding weight
    def _helper(w: torch.Tensor, _inp: torch.Tensor, out: torch.Tensor) -> bool:
        return bool(out.numel() > 0 and w.numel() > 0)

    oracle_partial = functools.partial(_helper, layer.weight)

    cases = [
        ("direct_runtime", oracle_direct_runtime),
        ("detach_clone", oracle_detach_clone),
        ("view", oracle_view),
        ("data_ptr", oracle_data_ptr),
        ("numpy", oracle_numpy),
        ("tolist", oracle_tolist),
        ("closure", oracle_closure),
        ("precaptured_numpy", oracle_precaptured_numpy),
        ("partial", oracle_partial),
    ]

    for label, bad_oracle in cases:
        res = check_oracle_independence(layer, bad_oracle, x, strict=False)  # type: ignore[arg-type]
        assert res.independent is False, f"missed leak vector: {label}"
        assert len(res.leaked_params) >= 1, f"no leaked_params reported for: {label}"

        with pytest.raises(OracleError) as exc:
            check_oracle_independence(layer, bad_oracle, x, strict=True)  # type: ignore[arg-type]
        assert exc.value.code == "eval.oracle_leak"

    # Verify zero global hooks remain after checks (including strict failures)
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    assert len(_get_current_dispatch_mode_stack()) == 0
    assert len(_get_current_function_mode_stack()) == 0


# ---------------------------------------------------------------------- Oracle Falsifiability Gate


def test_falsifiability_passes_for_sensitive_oracle_and_restores_bits() -> None:
    layer, w_ref, b_ref = _make_linear()
    before = _snapshot_digests(layer)
    inputs = [torch.randn(4, 4), torch.randn(4, 4)]

    def good_oracle(inp: torch.Tensor, out: torch.Tensor) -> bool:
        expected = inp @ w_ref.T + b_ref
        return bool(torch.allclose(out, expected, atol=1e-5, rtol=1e-5))

    res = check_oracle_falsifiability(layer, good_oracle, inputs, seed=123, strict=True)
    assert res.falsifiable is True
    assert res.baseline_passed is True
    assert res.deterministic is True
    assert res.detection_rate == 1.0
    assert res.n_mutations_tested == 5
    assert res.n_detected == 5

    # Model weights MUST be bit-identical after falsifiability testing
    assert _snapshot_digests(layer) == before

    # JSON round-trip
    assert FalsifiabilityResult.from_json(canonical_loads(canonical_dumps(res.to_json()))) == res


def test_falsifiability_catches_always_true_always_false_and_weight_insensitive() -> None:
    layer, _w_ref, _b_ref = _make_linear()
    before = _snapshot_digests(layer)
    x = torch.randn(4, 4)

    def always_true(_x: torch.Tensor, _y: torch.Tensor) -> bool:
        return True

    def always_false(_x: torch.Tensor, _y: torch.Tensor) -> bool:
        return False

    def shape_only_oracle(_x: torch.Tensor, y: torch.Tensor) -> bool:
        return y.shape == (4, 3) and bool(torch.isfinite(y).all())

    for bad_oracle in (always_true, always_false, shape_only_oracle):
        with pytest.raises(OracleError) as exc:
            check_oracle_falsifiability(layer, bad_oracle, x, strict=True)
        assert exc.value.code == "eval.oracle_unfalsifiable"
        assert _snapshot_digests(layer) == before

        res = check_oracle_falsifiability(layer, bad_oracle, x, strict=False)
        assert res.falsifiable is False
        assert _snapshot_digests(layer) == before


def test_falsifiability_catches_nondeterministic_oracle() -> None:
    layer, _w_ref, _b_ref = _make_linear()
    before = _snapshot_digests(layer)
    x = torch.randn(4, 4)

    calls = {"n": 0}

    def flaky_oracle(_x: torch.Tensor, _y: torch.Tensor) -> bool:
        calls["n"] += 1
        return calls["n"] % 2 == 1

    with pytest.raises(OracleError) as exc:
        check_oracle_falsifiability(layer, flaky_oracle, x, strict=True)
    assert exc.value.code == "eval.oracle_nondeterministic"
    assert _snapshot_digests(layer) == before


def test_falsifiability_restores_model_bit_identical_even_when_oracle_raises() -> None:
    layer, w_ref, b_ref = _make_linear()
    before = _snapshot_digests(layer)
    x = torch.randn(4, 4)

    calls = {"n": 0}

    def crashing_on_mutation(inp: torch.Tensor, out: torch.Tensor) -> bool:
        calls["n"] += 1
        if calls["n"] <= 2:
            # Passes baseline + determinism repeat
            return bool(torch.allclose(out, inp @ w_ref.T + b_ref, atol=1e-5))
        raise RuntimeError("boom during mutation check")

    with pytest.raises(RuntimeError, match="boom during mutation check"):
        check_oracle_falsifiability(layer, crashing_on_mutation, x, strict=True)

    # CRITICAL: model parameters must still be bit-identical after crash!
    assert _snapshot_digests(layer) == before


# --------------------------------------------------------------------------- verify_contract_claim


def test_verify_contract_claim_promotes_and_downgrades_on_json_roundtrip() -> None:
    layer, w_ref, b_ref = _make_linear()
    inputs = [torch.randn(3, 4), torch.randn(3, 4)]

    verdict = check_contract(
        layer,
        IdentityContract(
            "linear_matches_ref",
            reference=lambda x: x @ w_ref.T + b_ref,
            atol=1e-5,
            rtol=1e-5,
        ),
        inputs,
    )
    assert verdict.passed

    def oracle(x: torch.Tensor, y: torch.Tensor) -> bool:
        return bool(torch.allclose(y, x @ w_ref.T + b_ref, atol=1e-5, rtol=1e-5))

    gate = run_oracle_gate(layer, oracle, inputs, seed=0, strict=True)
    assert isinstance(gate, OracleGateReceipt)
    assert gate.passed

    claim = verify_contract_claim(
        "layer matches reference within 1e-5",
        Exactness.approximate,
        verdict,
        oracle_gate=gate,
        error_bound=1e-5,
    )
    assert claim.status is Status.checked
    assert claim.exactness is Exactness.approximate
    assert claim.error_bound == 1e-5
    assert len(claim.evidence) == 1
    ev = claim.evidence[0]
    assert ev["evidence_kind"] == "sampled"
    assert ev["inputs_digest"] == verdict.inputs_digest
    assert ev["hardware_env"] == verdict.hardware_env.to_json()
    assert ev["oracle_gate"]["independence"]["independent"] is True
    assert ev["oracle_gate"]["falsifiability"]["falsifiable"] is True

    # JSON round-trip via Claim.from_json MUST downgrade Status.checked -> Status.heuristic!
    reloaded = Claim.from_json(claim.to_json())
    assert reloaded.status is Status.heuristic
    assert "unverified_since_load" in reloaded.evidence[0]
    assert reloaded.evidence[0]["unverified_since_load"]["status"] == "checked"


def test_verify_contract_claim_exhaustive_exact() -> None:
    domain_inputs = [torch.tensor([float(i)]) for i in range(4)]
    domain = FiniteDomain("d4", 4, domain_digest=FiniteDomain.digest_of(domain_inputs))
    verdict = check_contract(
        lambda x: x * 2.0,
        IdentityContract("double_exact", reference=lambda x: x + x, exact=True),
        domain_inputs,
        exact_domain=domain,
        exhaustive=True,
    )
    claim = verify_contract_claim(
        "model doubles every input in d4 bit-exactly",
        Exactness.exact,
        verdict,
    )
    assert claim.status is Status.checked
    assert claim.evidence[0]["evidence_kind"] == "exhaustive"


def test_verify_contract_claim_refuses_failed_verdict_bad_bound_or_failed_oracle() -> None:
    layer, _w_ref, _b_ref = _make_linear()
    inputs = [torch.randn(3, 4)]

    # Failed verdict refused
    bad_verdict = check_contract(
        layer,
        IdentityContract("wrong", reference=lambda x: torch.zeros(3, 3)),
        inputs,
    )
    assert not bad_verdict.passed
    with pytest.raises(EvalError) as exc:
        verify_contract_claim("bad", Exactness.approximate, bad_verdict, error_bound=1.0)
    assert exc.value.code == "eval.contract_failed"

    # Passing verdict with error ~1e-3
    noisy_verdict = check_contract(
        lambda x: x + 1e-3,
        IdentityContract("noisy", reference=lambda x: x, atol=1e-2, rtol=1e-2),
        inputs,
    )
    assert noisy_verdict.passed
    assert noisy_verdict.max_abs_err > 5e-4

    # Missing error_bound for approximate -> refused
    with pytest.raises(EvalError):
        verify_contract_claim("approx no bound", Exactness.approximate, noisy_verdict)

    # error_bound smaller than observed max_abs_err -> refused
    with pytest.raises(EvalError) as exc:
        verify_contract_claim(
            "approx too tight", Exactness.approximate, noisy_verdict, error_bound=1e-4
        )
    assert exc.value.code == "eval.bound_exceeded"

    # Exact claim when max_abs_err > 0 -> refused
    with pytest.raises(EvalError) as exc:
        verify_contract_claim("fake exact", Exactness.exact, noisy_verdict)
    assert exc.value.code == "eval.bound_exceeded"

    # Failed oracle gate refused (unfalsifiable)
    ok_verdict = check_contract(
        layer,
        ShapeDtypeContract("s", (3, 3), torch.float32),
        inputs,
    )
    bad_fals = check_oracle_falsifiability(layer, lambda _x, _y: True, inputs, strict=False)
    with pytest.raises(OracleError) as oexc:
        verify_contract_claim("unfalsifiable", Exactness.exact, ok_verdict, oracle_gate=bad_fals)
    assert oexc.value.code == "eval.oracle_unfalsifiable"

    # Failed oracle gate refused (leaked)
    bad_ind = check_oracle_independence(
        layer, lambda _x, _y: layer.weight.numel() > 0, inputs, strict=False
    )
    with pytest.raises(OracleError) as oexc:
        verify_contract_claim("leaked", Exactness.exact, ok_verdict, oracle_gate=bad_ind)
    assert oexc.value.code == "eval.oracle_leak"

    # require_oracle_gate=True without gate -> refused
    with pytest.raises(OracleError) as oexc:
        verify_contract_claim("missing gate", Exactness.exact, ok_verdict, require_oracle_gate=True)
    assert oexc.value.code == "eval.oracle_required"


def test_independence_buffer_leak_callable_class_and_disjoint_strided_storage() -> None:
    class BufModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            base = torch.arange(8, dtype=torch.float32)
            # Even indices are the model buffer; odd indices are disjoint bytes in same storage
            self.register_buffer("even_buf", base[0::2])
            self._outside_odd = base[1::2]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.even_buf

    model = BufModel()
    odd_slice = model._outside_odd
    del model._outside_odd  # keep it completely off the model
    x = torch.zeros(4)

    # Reading disjoint bytes from same storage (odd indices vs even buffer) -> independent!
    def disjoint_oracle(_x: torch.Tensor, y: torch.Tensor) -> bool:
        _ = odd_slice.sum().item()
        return bool(torch.allclose(y, torch.tensor([0.0, 2.0, 4.0, 6.0])))

    res_disjoint = check_oracle_independence(model, disjoint_oracle, x, strict=True)
    assert res_disjoint.independent is True

    # Reading registered buffer through callable class attribute -> caught!
    class LeakyCallable:
        def __init__(self, buf: torch.Tensor) -> None:
            self.buf = buf

        def __call__(self, _x: torch.Tensor, y: torch.Tensor) -> bool:
            return bool(torch.allclose(y, self.buf))

    res_buf = check_oracle_independence(model, LeakyCallable(model.even_buf), x, strict=False)
    assert res_buf.independent is False
    assert "even_buf" in res_buf.leaked_params


def test_falsifiability_scalar_param_tied_params_and_parameterless_model() -> None:
    # 1-element scalar parameter: permute is a no-op, other 4 mutations are detected
    class ScalarScale(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = nn.Parameter(torch.tensor(3.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.k

    m1 = ScalarScale()
    before1 = _snapshot_digests(m1)
    res1 = check_oracle_falsifiability(
        m1,
        lambda x, y: bool(torch.allclose(y, x * 3.0)),
        torch.tensor([1.0, 2.0]),
        strict=True,
    )
    assert res1.falsifiable is True
    assert res1.n_mutations_tested == 4
    assert ("permute", "no_op") in res1.mutation_outcomes
    assert _snapshot_digests(m1) == before1

    # Tied parameters stay tied and bit-identical after falsifiability check
    class TiedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = nn.Parameter(torch.randn(3, 3))
            self.w1 = w
            self.w2 = w

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x @ self.w1.T) + 0.5 * (x @ self.w2.T)

    mt = TiedNet()
    w_ref = mt.w1.detach().clone()
    before_t = _snapshot_digests(mt)
    res_t = check_oracle_falsifiability(
        mt,
        lambda x, y: bool(torch.allclose(y, 1.5 * (x @ w_ref.T), atol=1e-5)),
        torch.randn(2, 3),
        strict=True,
    )
    assert res_t.falsifiable is True
    assert mt.w1 is mt.w2
    assert _snapshot_digests(mt) == before_t

    # Parameterless model cannot be weight-falsified -> OracleError("eval.oracle_unfalsifiable")
    relu = nn.ReLU()
    with pytest.raises(OracleError) as exc:
        check_oracle_falsifiability(
            relu, lambda x, y: bool(torch.equal(y, torch.clamp(x, min=0.0))), torch.randn(3)
        )
    assert exc.value.code == "eval.oracle_unfalsifiable"


def test_verify_contract_claim_with_typed_evidence_descriptor_and_kind_mismatch() -> None:
    x = torch.tensor([1.0, 2.0])
    verdict = check_contract(
        lambda t: t * 2.0,
        IdentityContract("dbl", reference=lambda t: t + t, exact=True),
        [x],
    )
    sampled_ev = SampledEvidence(
        n_samples=1,
        seed=0,
        inputs_digest=verdict.inputs_digest,
        hardware_env=verdict.hardware_env,
    )
    claim = verify_contract_claim("doubles x", Exactness.exact, verdict, evidence=sampled_ev)
    assert claim.status is Status.checked
    assert claim.evidence[0]["evidence_descriptor"]["kind"] == "sampled"

    # Mismatched evidence kind (exhaustive descriptor for sampled verdict) -> refused
    wrong_ev = ExhaustiveEvidence(
        domain_name="fake",
        domain_size=1,
        domain_digest=verdict.inputs_digest,
        hardware_env=verdict.hardware_env,
    )
    with pytest.raises(EvalError) as exc:
        verify_contract_claim("bad kind", Exactness.exact, verdict, evidence=wrong_ev)
    assert exc.value.code == "eval.invalid"


# ---------------------------------------------------------------- Fix Round 1 regression tests


# Real module-level global holder to verify cv.globals inspection
_MODULE_GLOBAL_LEAK_HOLDER: dict[str, object] = {}


def test_falsifiability_result_invariants() -> None:
    # min_detection_rate == 0.0 refused
    with pytest.raises(EvalError) as exc:
        FalsifiabilityResult(
            falsifiable=False,
            baseline_passed=True,
            deterministic=True,
            detection_rate=0.0,
            min_detection_rate=0.0,
            n_mutations_tested=0,
            n_detected=0,
            mutation_outcomes=(),
            seed=0,
        )
    assert exc.value.code == "eval.invalid"

    # falsifiable=True with baseline_passed=False -> refused
    with pytest.raises(EvalError):
        FalsifiabilityResult(
            falsifiable=True,
            baseline_passed=False,
            deterministic=True,
            detection_rate=1.0,
            min_detection_rate=0.5,
            n_mutations_tested=1,
            n_detected=1,
            mutation_outcomes=(("zero", "detected"),),
            seed=0,
        )

    # falsifiable=True with deterministic=False -> refused
    with pytest.raises(EvalError):
        FalsifiabilityResult(
            falsifiable=True,
            baseline_passed=True,
            deterministic=False,
            detection_rate=1.0,
            min_detection_rate=0.5,
            n_mutations_tested=1,
            n_detected=1,
            mutation_outcomes=(("zero", "detected"),),
            seed=0,
        )

    # falsifiable=True with n_mutations_tested == 0 -> refused
    with pytest.raises(EvalError):
        FalsifiabilityResult(
            falsifiable=True,
            baseline_passed=True,
            deterministic=True,
            detection_rate=1.0,
            min_detection_rate=0.5,
            n_mutations_tested=0,
            n_detected=0,
            mutation_outcomes=(),
            seed=0,
        )

    # falsifiable=True with detection_rate < min_detection_rate -> refused
    with pytest.raises(EvalError):
        FalsifiabilityResult(
            falsifiable=True,
            baseline_passed=True,
            deterministic=True,
            detection_rate=0.5,
            min_detection_rate=0.8,
            n_mutations_tested=2,
            n_detected=1,
            mutation_outcomes=(("zero", "detected"), ("negate", "missed")),
            seed=0,
        )

    # falsifiable=True with detection_rate != n_detected / n_mutations_tested -> refused
    with pytest.raises(EvalError):
        FalsifiabilityResult(
            falsifiable=True,
            baseline_passed=True,
            deterministic=True,
            detection_rate=1.0,
            min_detection_rate=0.5,
            n_mutations_tested=2,
            n_detected=1,
            mutation_outcomes=(("zero", "detected"), ("negate", "missed")),
            seed=0,
        )


def test_verify_contract_claim_rejects_unsealed_verdicts_and_enforces_evidence_consistency() -> (
    None
):
    x = torch.tensor([1.0, 2.0])
    live_verdict = check_contract(
        lambda t: t * 2.0,
        IdentityContract("dbl", reference=lambda t: t + t, exact=True),
        [x],
    )
    assert live_verdict.passed

    # Deserialized ContractVerdict.from_json CANNOT bypass Claim.from_json downgrade!
    deserialized = ContractVerdict.from_json(
        canonical_loads(canonical_dumps(live_verdict.to_json()))
    )
    assert deserialized == live_verdict
    with pytest.raises(EvalError) as exc:
        verify_contract_claim("forged from json", Exactness.exact, deserialized)
    assert exc.value.code == "eval.unverified"

    # Raw constructed ContractVerdict CANNOT mint Status.checked!
    raw_verdict = ContractVerdict(
        contract_name="raw",
        passed=True,
        evidence_kind=EvidenceKind.sampled,
        n_checked=1,
        max_abs_err=0.0,
        max_rel_err=0.0,
        tolerance=(0.0, 0.0),
        counterexample=None,
        hardware_env=live_verdict.hardware_env,
        inputs_digest=live_verdict.inputs_digest,
    )
    with pytest.raises(EvalError) as exc:
        verify_contract_claim("forged raw", Exactness.exact, raw_verdict)
    assert exc.value.code == "eval.unverified"

    # dataclasses.replace on a live verdict strips the seal!
    tampered = dataclasses.replace(live_verdict, contract_name="tampered")
    with pytest.raises(EvalError) as exc:
        verify_contract_claim("tampered via replace", Exactness.exact, tampered)
    assert exc.value.code == "eval.unverified"

    # ContractVerdict._from_verified rejects invalid token
    with pytest.raises(EvalError) as exc:
        ContractVerdict._from_verified(
            contract_name="bad_tok",
            passed=True,
            evidence_kind=EvidenceKind.sampled,
            n_checked=1,
            max_abs_err=0.0,
            max_rel_err=0.0,
            tolerance=None,
            counterexample=None,
            hardware_env=live_verdict.hardware_env,
            inputs_digest=live_verdict.inputs_digest,
            token=object(),
        )
    assert exc.value.code == "eval.invalid"

    # Evidence consistency checks on live sampled verdict:
    ce = Counterexample(
        index=0,
        reason="mismatch",
        inputs_digest=live_verdict.inputs_digest,
        expected_summary="a",
        actual_summary="b",
        max_abs_err=1.0,
        max_rel_err=1.0,
        tolerance=(0.0, 0.0),
        dtype="float32",
        hardware_env=live_verdict.hardware_env,
    )
    # 1. evidence.counterexample is not None -> refused
    with pytest.raises(EvalError) as exc:
        verify_contract_claim(
            "ce in evidence",
            Exactness.exact,
            live_verdict,
            evidence=SampledEvidence(
                n_samples=1,
                seed=0,
                inputs_digest=live_verdict.inputs_digest,
                hardware_env=live_verdict.hardware_env,
                counterexample=ce,
            ),
        )
    assert exc.value.code == "eval.invalid"

    # 2. evidence.hardware_env != verdict.hardware_env -> refused
    other_env = HardwareEnv.capture("cpu", dtype=torch.float64)
    assert other_env != live_verdict.hardware_env
    with pytest.raises(EvalError) as exc:
        verify_contract_claim(
            "hw mismatch",
            Exactness.exact,
            live_verdict,
            evidence=SampledEvidence(
                n_samples=1,
                seed=0,
                inputs_digest=live_verdict.inputs_digest,
                hardware_env=other_env,
            ),
        )
    assert exc.value.code == "eval.invalid"

    # 3. SampledEvidence n_samples mismatch -> refused
    with pytest.raises(EvalError) as exc:
        verify_contract_claim(
            "n_samples mismatch",
            Exactness.exact,
            live_verdict,
            evidence=SampledEvidence(
                n_samples=99,
                seed=0,
                inputs_digest=live_verdict.inputs_digest,
                hardware_env=live_verdict.hardware_env,
            ),
        )
    assert exc.value.code == "eval.invalid"

    # 4. SampledEvidence inputs_digest mismatch -> refused
    with pytest.raises(EvalError) as exc:
        verify_contract_claim(
            "digest mismatch",
            Exactness.exact,
            live_verdict,
            evidence=SampledEvidence(
                n_samples=1,
                seed=0,
                inputs_digest="0" * 64,
                hardware_env=live_verdict.hardware_env,
            ),
        )
    assert exc.value.code == "eval.invalid"

    # 5. ExhaustiveEvidence domain_size mismatch -> refused
    dom_inputs = [torch.tensor([0.0]), torch.tensor([1.0])]
    dom = FiniteDomain("d2", 2, domain_digest=FiniteDomain.digest_of(dom_inputs))
    exh_verdict = check_contract(
        lambda t: t,
        IdentityContract("id_exh", reference=lambda t: t, exact=True),
        dom_inputs,
        exact_domain=dom,
        exhaustive=True,
    )
    with pytest.raises(EvalError) as exc:
        verify_contract_claim(
            "domain_size mismatch",
            Exactness.exact,
            exh_verdict,
            evidence=ExhaustiveEvidence(
                domain_name="d2",
                domain_size=4,
                domain_digest=dom.domain_digest or ("0" * 64),
                hardware_env=exh_verdict.hardware_env,
            ),
        )
    assert exc.value.code == "eval.invalid"

    # 6. Sealed bound_verified & model_checked require matching evidence descriptors & bounds
    env = live_verdict.hardware_env
    hex64 = "f" * 64
    bv_verdict = ContractVerdict._from_verified(
        contract_name="crown_bound",
        passed=True,
        evidence_kind=EvidenceKind.bound_verified,
        n_checked=1,
        max_abs_err=0.0,
        max_rel_err=0.0,
        tolerance=(1e-3, 0.0),
        counterexample=None,
        hardware_env=env,
        inputs_digest=hex64,
        token=_VERDICT_TOKEN,
    )
    with pytest.raises(EvalError) as exc:
        verify_contract_claim("missing bv ev", Exactness.approximate, bv_verdict, error_bound=1e-2)
    assert exc.value.code == "eval.invalid"

    bv_ev_loose = BoundVerifiedEvidence(
        tool="crown",
        tool_version="1.0",
        hardware_env=env,
        norm="linf",
        input_domain="[-1, 1]",
        sound_bound=5e-2,
        receipt_digest=hex64,
    )
    # sound_bound (5e-2) > error_bound (1e-2) -> refused
    with pytest.raises(EvalError) as exc:
        verify_contract_claim(
            "bv exceeds bound",
            Exactness.approximate,
            bv_verdict,
            error_bound=1e-2,
            evidence=bv_ev_loose,
        )
    assert exc.value.code == "eval.bound_exceeded"

    # exact claim with sound_bound > 0.0 -> refused
    with pytest.raises(EvalError) as exc:
        verify_contract_claim("bv not exact", Exactness.exact, bv_verdict, evidence=bv_ev_loose)
    assert exc.value.code == "eval.bound_exceeded"

    # Valid approximate bound_verified claim succeeds
    bv_claim = verify_contract_claim(
        "bv ok", Exactness.approximate, bv_verdict, error_bound=1e-1, evidence=bv_ev_loose
    )
    assert bv_claim.status is Status.checked
    assert bv_claim.evidence[0]["evidence_kind"] == "bound_verified"

    # Valid exact bound_verified with sound_bound == 0.0 succeeds
    bv_ev_zero = BoundVerifiedEvidence(
        tool="crown",
        tool_version="1.0",
        hardware_env=env,
        norm="linf",
        input_domain="[-1, 1]",
        sound_bound=0.0,
        receipt_digest=hex64,
    )
    bv_exact_claim = verify_contract_claim(
        "bv exact ok", Exactness.exact, bv_verdict, evidence=bv_ev_zero
    )
    assert bv_exact_claim.status is Status.checked

    # Sealed model_checked requires ModelCheckedEvidence
    mc_verdict = ContractVerdict._from_verified(
        contract_name="lean_proof",
        passed=True,
        evidence_kind=EvidenceKind.model_checked,
        n_checked=1,
        max_abs_err=0.0,
        max_rel_err=0.0,
        tolerance=(0.0, 0.0),
        counterexample=None,
        hardware_env=env,
        inputs_digest=hex64,
        token=_VERDICT_TOKEN,
    )
    with pytest.raises(EvalError) as exc:
        verify_contract_claim("missing mc ev", Exactness.exact, mc_verdict)
    assert exc.value.code == "eval.invalid"

    mc_ev = ModelCheckedEvidence(
        tool="lean4",
        tool_version="4.16",
        property_spec="P",
        hardware_env=env,
        receipt_digest=hex64,
    )
    mc_claim = verify_contract_claim("mc ok", Exactness.exact, mc_verdict, evidence=mc_ev)
    assert mc_claim.status is Status.checked
    assert mc_claim.evidence[0]["evidence_kind"] == "model_checked"


def test_falsifiability_restores_buffers_and_baseline_mutations_and_zero_param_negate() -> None:
    # 1. Model whose forward mutates a registered buffer AND weight, and crashes on baseline
    class MutatingModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([1.0, 2.0, 3.0]))
            self.register_buffer("step_counter", torch.tensor(0, dtype=torch.int64))
            self.register_buffer("running_mean", torch.tensor([0.5, -0.5, 1.0]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                self.step_counter.add_(1)
                self.running_mean.mul_(0.9).add_(0.1 * x)
            return x * self.w

    m = MutatingModel()
    before = _snapshot_digests(m)
    x = torch.tensor([2.0, -1.0, 0.5])

    # Baseline raises -> both parameters and buffers MUST still be bit-identical!
    def crashing_baseline(_x: torch.Tensor, _y: torch.Tensor) -> bool:
        raise RuntimeError("crash on baseline")

    with pytest.raises(RuntimeError, match="crash on baseline"):
        check_oracle_falsifiability(m, crashing_baseline, x, strict=True)
    assert _snapshot_digests(m) == before

    # Baseline fails -> buffers MUST still be restored!
    res_fail = check_oracle_falsifiability(m, lambda _x, _y: False, x, strict=False)
    assert not res_fail.falsifiable
    assert _snapshot_digests(m) == before

    # Baseline passes + full falsifiability -> buffers AND weights restored bit-identically!
    res_ok = check_oracle_falsifiability(
        m,
        lambda inp, out: bool(torch.allclose(out, inp * torch.tensor([1.0, 2.0, 3.0]))),
        x,
        strict=True,
    )
    assert res_ok.falsifiable is True
    assert _snapshot_digests(m) == before

    # 2. All-zero float parameter: negate (+0.0 -> -0.0) MUST be no_op, NOT effective mutation!
    class ZeroParamNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4, dtype=torch.float32))

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return inp + self.w

    zm = ZeroParamNet()
    z_before = _snapshot_digests(zm)
    zx = torch.tensor([1.0, 2.0, 3.0, 4.0])

    res_neg = check_oracle_falsifiability(
        zm,
        lambda inp, out: bool(torch.allclose(out, inp)),
        zx,
        mutations=("negate",),
        strict=False,
    )
    assert res_neg.falsifiable is False
    assert res_neg.n_mutations_tested == 0
    assert res_neg.mutation_outcomes == (("negate", "no_op"),)
    assert _snapshot_digests(zm) == z_before

    # With DEFAULT_MUTATIONS on all-zero param, only 'noise' is effective (and detected!)
    res_all = check_oracle_falsifiability(
        zm,
        lambda inp, out: bool(torch.allclose(out, inp)),
        zx,
        strict=True,
    )
    assert res_all.falsifiable is True
    assert res_all.n_mutations_tested == 1
    assert ("negate", "no_op") in res_all.mutation_outcomes
    assert ("noise", "detected") in res_all.mutation_outcomes
    assert _snapshot_digests(zm) == z_before


def test_independence_catches_static_containers_slots_keys_globals_storage_mv_neg_stride() -> None:
    layer, _w_ref, _b_ref = _make_linear()
    x = torch.randn(3, 4)

    # 1. Non-callable container with __dict__
    class DictBox:
        def __init__(self, payload: object) -> None:
            self.payload = payload

    box_dict = DictBox(layer.weight)

    def oracle_dict_box(_inp: torch.Tensor, out: torch.Tensor) -> bool:
        _ = box_dict
        return bool(out.numel() > 0)

    # 2. Non-callable slotted container with MRO inheritance
    class SlotBase:
        __slots__ = ("_hidden",)

        def __init__(self, w: object) -> None:
            self._hidden = w

    class SlotChild(SlotBase):
        __slots__ = ("tag",)

        def __init__(self, w: object) -> None:
            super().__init__(w)
            self.tag = "slot"

    box_slot = SlotChild(layer.weight)

    def oracle_slot_box(_inp: torch.Tensor, out: torch.Tensor) -> bool:
        _ = box_slot
        return bool(out.numel() > 0)

    # 3. Callable slotted class (__slots__ without __dict__)
    class SlottedCallable:
        __slots__ = ("__secret",)

        def __init__(self, w: torch.Tensor) -> None:
            self.__secret = w

        def __call__(self, _inp: torch.Tensor, out: torch.Tensor) -> bool:
            return bool(out.numel() > 0)

    oracle_slotted_callable = SlottedCallable(layer.weight)

    # 4. Leaked tensor stored as a dict KEY
    key_dict = {layer.weight: "value"}

    def oracle_dict_key(_inp: torch.Tensor, out: torch.Tensor) -> bool:
        _ = key_dict
        return bool(out.numel() > 0)

    # 5. Real module-level global (cv.globals) never touched at runtime
    _MODULE_GLOBAL_LEAK_HOLDER["w"] = layer.weight

    def oracle_module_global(_inp: torch.Tensor, out: torch.Tensor) -> bool:
        _ = _MODULE_GLOBAL_LEAK_HOLDER
        return bool(out.numel() > 0)

    # 6. UntypedStorage & TypedStorage
    untyped_s = layer.weight.untyped_storage()

    def oracle_untyped_storage(_inp: torch.Tensor, out: torch.Tensor) -> bool:
        _ = untyped_s
        return bool(out.numel() > 0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        typed_s = layer.weight._typed_storage()

    def oracle_typed_storage(_inp: torch.Tensor, out: torch.Tensor) -> bool:
        _ = typed_s
        return bool(out.numel() > 0)

    # 7. memoryview over numpy array & memoryview over raw ctypes address
    mv_np = memoryview(layer.weight.detach().numpy())

    def oracle_mv_np(_inp: torch.Tensor, out: torch.Tensor) -> bool:
        _ = mv_np
        return bool(out.numel() > 0)

    w_ptr = layer.weight.data_ptr()
    w_nbytes = layer.weight.numel() * layer.weight.element_size()
    mv_raw = memoryview((ctypes.c_uint8 * w_nbytes).from_address(w_ptr))

    def oracle_mv_raw(_inp: torch.Tensor, out: torch.Tensor) -> bool:
        _ = mv_raw
        return bool(out.numel() > 0)

    # 8. Negative-stride numpy view (LOW #3: byte_bounds)
    neg_stride_arr = layer.weight.detach().numpy()[::-1, ::-1]

    def oracle_neg_stride(_inp: torch.Tensor, out: torch.Tensor) -> bool:
        _ = neg_stride_arr
        return bool(out.numel() > 0)

    try:
        cases = [
            ("dict_box", oracle_dict_box),
            ("slot_box", oracle_slot_box),
            ("slotted_callable", oracle_slotted_callable),
            ("dict_key", oracle_dict_key),
            ("module_global", oracle_module_global),
            ("untyped_storage", oracle_untyped_storage),
            ("typed_storage", oracle_typed_storage),
            ("memoryview_np", oracle_mv_np),
            ("memoryview_raw", oracle_mv_raw),
            ("neg_stride_numpy", oracle_neg_stride),
        ]
        for label, bad_oracle in cases:
            res = check_oracle_independence(layer, bad_oracle, x, strict=False)
            assert res.independent is False, f"missed static leak vector: {label}"
            assert "weight" in res.leaked_params, f"weight not reported for {label}: {res}"
    finally:
        _MODULE_GLOBAL_LEAK_HOLDER.clear()


def test_clone_detached_preserves_namedtuple_subclasses() -> None:
    class ModelOut(NamedTuple):
        logits: torch.Tensor
        tag: str

    class NtModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([2.0, 3.0]))

        def forward(self, x: torch.Tensor) -> ModelOut:
            # Return a direct view of parameter inside NamedTuple
            return ModelOut(logits=self.w + x * 0.0, tag="ok")

    model = NtModel()
    x = torch.tensor([1.0, 1.0])
    expected = torch.tensor([2.0, 3.0])

    def nt_oracle(_inp: torch.Tensor, out: ModelOut) -> bool:
        assert isinstance(out, ModelOut)
        assert out.tag == "ok"
        return bool(torch.allclose(out.logits, expected))

    ind = check_oracle_independence(model, nt_oracle, x, strict=True)
    assert ind.independent is True

    fals = check_oracle_falsifiability(model, nt_oracle, x, strict=True)
    assert fals.falsifiable is True
