"""Comprehensive tests for arah.eval.oracles (Milestone 4 Task M4.1)."""

from __future__ import annotations

import functools
import sys

import pytest
import torch
from torch import nn

from arah._canonical import canonical_dumps, canonical_loads
from arah.claims import Claim, Exactness, Status
from arah.errors import EvalError, OracleError
from arah.eval.contracts import (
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
