"""certify_training_free: a measured certificate of whether a run trained the model."""

from __future__ import annotations

import dataclasses
import inspect
import threading
from pathlib import Path

import pytest
import torch
import torch.autograd.graph as autograd_graph
import torch.optim.optimizer as optim_mod
from torch import nn
from torch.func import functional_call
from torch.func import grad as func_grad
from torch.nn.utils import parametrize

import arah
from arah import training_free, weight
from arah.edit.tracking import gradient_info, track, untrack
from arah.errors import ArahError, CertificationError
from arah.recipe import eye, zeros
from arah.store import Store
from arah.training_free import (
    BLIND_SPOTS,
    TrainingFreeVerdict,
    certify_training_free,
)


class Net(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(eye(3), why="identity", author="a")
        self.b = weight(zeros([3]), why="no offset", author="a")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w + self.b


X = torch.arange(6.0).reshape(2, 3)


def hook_counts(p: torch.Tensor) -> tuple[int, int]:
    acc = p._post_accumulate_grad_hooks
    tensor = p._backward_hooks
    return (len(acc) if acc else 0, len(tensor) if tensor else 0)


ENGINE = autograd_graph._engine_run_backward  # torch's own, captured at import


def global_state() -> tuple[int, int, bool, bool]:
    """(global optimizer step pre-hooks, torch-function modes on this thread's stack, and
    whether both engine entry slots hold torch's own function)."""
    return (
        len(optim_mod._global_optimizer_pre_hooks),
        torch._C._len_torch_function_stack(),
        torch.autograd._engine_run_backward is ENGINE,
        autograd_graph._engine_run_backward is ENGINE,
    )


# --------------------------------------------------------------------------- verdicts


def test_adam_loop_trained() -> None:
    m = Net()
    opt = torch.optim.Adam(m.parameters(), lr=0.1)

    def run() -> None:
        for _ in range(3):
            opt.zero_grad()
            m(X).pow(2).sum().backward()
            opt.step()

    v = certify_training_free(run, model=m)
    assert v.verdict == "trained"
    assert v.optimizer_steps == 3
    assert v.backward_calls == 3
    assert v.grad_calls == 0
    assert v.weights_changed == ("b", "w")
    assert v.hook_events == 6  # one per parameter per backward (tracking's measure)
    assert v.gradient_label == "detected"
    assert v.blind_spots == BLIND_SPOTS


def test_lbfgs_fitted_at_inference() -> None:
    m = Net()
    m.requires_grad_(False)
    z = torch.zeros(2, 3, requires_grad=True)  # a fitted input, not a stored weight
    opt = torch.optim.LBFGS([z], max_iter=5)
    target = torch.ones(2, 3)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = (m(z) - target).pow(2).sum()
        loss.backward()
        return loss

    v = certify_training_free(lambda: opt.step(closure), model=m)
    assert v.verdict == "fitted-at-inference"
    assert v.optimizer_steps == 1
    assert v.model_optimizer_steps == 0  # the optimizer holds no model tensor
    assert v.backward_calls >= 1
    assert v.weights_changed == ()
    assert v.hook_events == 0  # no stored weight received a gradient
    assert v.gradient_label == "detected"
    assert float((m(z) - target).detach().abs().max()) < 1e-3


def test_fitted_at_inference_with_weight_gradients_but_no_update() -> None:
    m = Net()

    def run() -> None:
        m(X).sum().backward()  # gradients reach the weights, nothing writes them

    v = certify_training_free(run, model=m)
    assert v.verdict == "fitted-at-inference"
    assert v.hook_events == 2
    assert v.grads_changed == ("b", "w")


def test_manual_autograd_grad_loop_detected() -> None:
    m = Net()
    params = list(m.parameters())

    def run() -> None:
        for _ in range(4):
            grads = torch.autograd.grad(m(X).pow(2).sum(), params)
            with torch.no_grad():
                for p, g in zip(params, grads, strict=True):
                    p.sub_(0.01 * g)

    v = certify_training_free(run, model=m)
    assert v.verdict == "trained"
    assert (v.optimizer_steps, v.backward_calls, v.grad_calls) == (0, 0, 4)
    assert v.hook_events == 8  # tensor hooks fire for autograd.grad too
    assert v.grads_changed == ()  # autograd.grad accumulates nothing
    assert v.weights_changed == ("b", "w")


def test_inplace_edit_modified() -> None:
    m = Net()

    def run() -> None:
        with torch.no_grad():
            m.w.add_(1.0)

    v = certify_training_free(run, model=m)
    assert v.verdict == "modified-without-gradient"
    assert v.weights_changed == ("w",)
    assert (v.optimizer_steps, v.backward_calls, v.grad_calls, v.hook_events) == (0, 0, 0, 0)
    assert v.gradient_label == "unknown"


def test_data_write_and_buffer_change_modified() -> None:
    m = nn.BatchNorm1d(3)  # a plain torch module: running stats move in a train forward

    def run() -> None:
        m.weight.data.mul_(2.0)
        with torch.no_grad():
            m(X)

    v = certify_training_free(run, model=m)
    assert v.verdict == "modified-without-gradient"
    assert v.weights_changed == (
        "num_batches_tracked",
        "running_mean",
        "running_var",
        "weight",
    )


def test_replaced_with_equal_value_is_not_a_change() -> None:
    m = nn.Linear(3, 3)

    def run() -> None:
        m.bias = nn.Parameter(m.bias.detach().clone())  # a new object, the same value

    v = certify_training_free(run, model=m)
    assert v.weights_changed == ()
    assert v.verdict == "no-training-observed"


def test_deleted_weight_is_a_change() -> None:
    m = nn.Linear(3, 3)

    def run() -> None:
        del m.bias
        m.bias = None  # type: ignore[assignment]

    v = certify_training_free(run, model=m)
    assert v.weights_changed == ("bias",)
    assert v.verdict == "modified-without-gradient"


def test_clean_forward_no_training() -> None:
    m = Net()

    def run() -> None:
        with torch.no_grad():
            m(X)
        m(X)  # a grad-enabled forward builds a graph but runs no backward

    v = certify_training_free(run, model=m)
    assert v.verdict == "no-training-observed"
    assert (v.optimizer_steps, v.backward_calls, v.grad_calls, v.hook_events) == (0, 0, 0, 0)
    assert v.weights_changed == ()
    assert v.grads_changed == ()
    # Absence of evidence is tracking's ``unknown``, never "clean".
    assert v.gradient_label == "unknown"


# --------------------------------------------------------------------------- what the meter sees


def test_each_entry_point_counted() -> None:
    m = Net()
    m.requires_grad_(False)
    z = torch.ones(3, requires_grad=True)

    v = certify_training_free(lambda: m(z).sum().backward(), model=m)
    assert (v.backward_calls, v.grad_calls) == (1, 0)
    v = certify_training_free(lambda: torch.autograd.backward(m(z).sum()), model=m)
    assert (v.backward_calls, v.grad_calls) == (1, 0)
    v = certify_training_free(lambda: torch.autograd.grad(m(z).sum(), z), model=m)
    assert (v.backward_calls, v.grad_calls) == (0, 1)
    assert v.verdict == "fitted-at-inference"


def test_torch_func_grad_detected_or_listed() -> None:
    m = Net()

    def run() -> None:
        func_grad(lambda ps: functional_call(m, ps, (X,)).sum())(dict(m.named_parameters()))

    v = certify_training_free(run, model=m)
    seen = v.grad_calls > 0
    listed = any("torch.func" in s for s in v.blind_spots)
    assert seen or listed
    # torch 2.15: torch.func.grad/vjp/jacrev reach torch.autograd.grad, which the mode sees,
    # while tracking's per-parameter hooks stay silent (functorch wrappers are other tensors).
    assert v.grad_calls == 1
    assert v.hook_events == 0
    assert v.verdict == "fitted-at-inference"


def test_forward_mode_ad_is_listed_and_unseen() -> None:
    m = Net()

    def run() -> None:
        torch.func.jvp(lambda x: m(x), (X,), (torch.ones_like(X),))

    v = certify_training_free(run, model=m)
    assert (v.backward_calls, v.grad_calls, v.hook_events) == (0, 0, 0)
    assert any("forward-mode" in s and "torch.func.jvp" in s for s in v.blind_spots)


def test_backward_in_another_thread_caught_by_parameter_hooks() -> None:
    m = Net()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)

    def work() -> None:
        m(X).sum().backward()
        opt.step()

    def run() -> None:
        t = threading.Thread(target=work)
        t.start()
        t.join()

    v = certify_training_free(run, model=m)
    assert v.backward_calls == 0  # the mode is per thread
    assert (v.engine_calls, v.engine_calls_other_threads) == (1, 1)  # the engine is not
    assert v.optimizer_steps == v.model_optimizer_steps == 1  # the pre-hook is process-wide
    assert v.hook_events == 2  # the parameter hooks fire on any thread
    assert v.verdict == "trained"


def _in_thread(work: object) -> None:
    t = threading.Thread(target=work)  # type: ignore[arg-type]
    t.start()
    t.join()


def test_thread_functorch_then_copy_is_trained() -> None:
    m = Net()

    def work() -> None:
        ps = {k: v.detach() for k, v in m.named_parameters()}
        g = func_grad(lambda q: functional_call(m, q, (X,)).pow(2).sum())(ps)
        with torch.no_grad():
            for k, p in m.named_parameters():
                p.copy_(p - 0.1 * g[k])

    v = certify_training_free(lambda: _in_thread(work), model=m)
    assert (v.backward_calls, v.grad_calls, v.hook_events, v.optimizer_steps) == (0, 0, 0, 0)
    assert v.engine_calls == v.engine_calls_other_threads == 1
    assert v.weights_changed == ("b", "w")
    assert v.verdict == "trained"


def test_thread_clone_backward_then_copy_is_trained() -> None:
    m = Net()

    def work() -> None:
        w = m.w.detach().clone().requires_grad_(True)
        (X @ w).pow(2).sum().backward()
        assert w.grad is not None
        with torch.no_grad():
            m.w.copy_(w - 0.1 * w.grad)

    v = certify_training_free(lambda: _in_thread(work), model=m)
    assert (v.backward_calls, v.hook_events, v.grads_changed) == (0, 0, ())
    assert v.engine_calls_other_threads == 1
    assert v.weights_changed == ("w",)
    assert v.verdict == "trained"


def test_direct_engine_call_is_listed() -> None:
    m = Net()
    m.requires_grad_(False)
    z = torch.ones(3, requires_grad=True)

    def run() -> None:
        torch.autograd.Variable._execution_engine.run_backward(  # type: ignore[attr-defined]
            (m(z).sum(),),
            (torch.tensor(1.0),),
            False,
            False,
            (),
            allow_unreachable=True,
            accumulate_grad=True,
        )

    v = certify_training_free(run, model=m)
    assert (v.backward_calls, v.grad_calls, v.engine_calls) == (0, 0, 0)
    assert any("run_backward" in s for s in v.blind_spots)
    assert v.verdict == "no-training-observed"  # honest: listed, unseen


def test_disabled_torch_function_caught_by_parameter_hooks() -> None:
    m = Net()

    def run() -> None:
        with torch._C.DisableTorchFunction():
            m(X).sum().backward()

    v = certify_training_free(run, model=m)
    assert v.backward_calls == 0  # the mode is bypassed ...
    assert v.engine_calls == 1  # ... the engine wrapper is not
    assert v.hook_events == 2
    assert v.verdict == "fitted-at-inference"


def test_manual_grad_assignment_is_evidence_but_stale_grad_is_not() -> None:
    m = Net()
    m.w.grad = torch.ones(3, 3)  # stale, from before the run
    v = certify_training_free(lambda: None, model=m)
    assert v.verdict == "no-training-observed"
    assert v.grads_changed == ()

    def run() -> None:
        m.b.grad = torch.ones(3)

    v = certify_training_free(run, model=m)
    assert v.grads_changed == ("b",)
    assert v.verdict == "fitted-at-inference"


def test_agrees_with_tracking(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    m = Net()
    t = track(m, Store.init(project))
    try:
        v = certify_training_free(lambda: m(X).sum().backward(), model=m)
        info = gradient_info(t, m, declared_note=None)
        assert v.gradient_label == info.label == "detected"
        assert v.hook_events == t.hook_events == 2
        assert hook_counts(m.w) == (1, 1)  # tracking's hooks stay, certify's are gone
    finally:
        untrack(m)


# --------------------------------------------------------------------------- scoping


def test_hooks_removed() -> None:
    m = Net()
    before = global_state()
    params_before = [hook_counts(p) for p in m.parameters()]

    certify_training_free(lambda: m(X).sum().backward(), model=m)
    assert global_state() == before
    assert [hook_counts(p) for p in m.parameters()] == params_before

    def boom() -> None:
        m(X).sum().backward()
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        certify_training_free(boom, model=m)
    assert global_state() == before
    assert [hook_counts(p) for p in m.parameters()] == params_before

    def interrupt() -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        certify_training_free(interrupt, model=m)
    assert global_state() == before
    assert [hook_counts(p) for p in m.parameters()] == params_before

    # After the call, nothing counts: an optimizer step and a backward go unseen.
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    m(X).sum().backward()
    opt.step()
    assert global_state() == before


def test_nested_calls_both_count() -> None:
    m = Net()
    before = global_state()
    inner: list[TrainingFreeVerdict] = []

    def run() -> None:
        inner.append(certify_training_free(lambda: m(X).sum().backward(), model=m))

    outer = certify_training_free(run, model=m)
    assert inner[0].backward_calls == outer.backward_calls == 1
    assert inner[0].engine_calls == outer.engine_calls == 1
    assert inner[0].hook_events == outer.hook_events == 2
    assert global_state() == before
    assert hook_counts(m.w) == (0, 0)


def test_concurrent_calls_keep_their_counts_and_restore() -> None:
    before = global_state()
    models = [Net(), Net()]
    barrier = threading.Barrier(2)
    out: dict[int, TrainingFreeVerdict] = {}
    errors: list[BaseException] = []

    def certify(i: int) -> None:
        m = models[i]

        def run() -> None:
            barrier.wait()  # both certifications are active now
            m(X).sum().backward()
            barrier.wait()  # both backwards are done before either call ends

        try:
            out[i] = certify_training_free(run, model=m)
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=certify, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for i in range(2):
        # its own backward on its own thread, the other's seen process-wide
        assert out[i].engine_calls == 2
        assert out[i].engine_calls_other_threads == 1
        assert out[i].backward_calls == 1
        assert out[i].hook_events == 2
    assert global_state() == before
    assert training_free._ENGINE_ACTIVE == []


def test_keyboard_interrupt_restores_the_engine() -> None:
    m = Net()

    def run() -> None:
        assert not global_state()[2]  # installed during the run
        m(X).sum().backward()
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        certify_training_free(run, model=m)
    assert global_state()[2:] == (True, True)
    assert training_free._ENGINE_ACTIVE == []


def test_foreign_patch_is_never_clobbered() -> None:
    m = Net()
    seen: list[int] = []

    def foreign(*args: object, **kwargs: object) -> object:
        seen.append(1)
        return inner(*args, **kwargs)

    def run() -> None:
        nonlocal inner
        inner = torch.autograd._engine_run_backward
        torch.autograd._engine_run_backward = foreign
        m(X).sum().backward()

    inner = ENGINE
    try:
        v = certify_training_free(run, model=m)
        # Restoring would have dropped the foreign patch: it is left in place.
        assert torch.autograd._engine_run_backward is foreign
        assert v.engine_calls == 1
        assert seen == [1]
    finally:
        torch.autograd._engine_run_backward = inner  # the foreign owner restores ...
    # ... to arah's wrapper, now inert: it counts nothing and the next call reuses it.
    m(X).sum().backward()
    v = certify_training_free(lambda: m(X).sum().backward(), model=m)
    assert v.engine_calls == 1
    torch.autograd._engine_run_backward = ENGINE
    assert global_state()[2:] == (True, True)


def test_engine_symbol_missing_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    m = Net()
    before = global_state()
    monkeypatch.delattr(torch.autograd.graph, "_engine_run_backward")
    with pytest.raises(CertificationError, match="_engine_run_backward") as e:
        certify_training_free(lambda: None, model=m)
    assert e.value.code == "training_free.torch_changed"
    monkeypatch.undo()
    assert global_state() == before
    assert hook_counts(m.w) == (0, 0)


def test_optimizer_hook_registration_interrupt_is_cleaned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = global_state()

    def register_then_interrupt(hook: object) -> object:
        optim_mod.register_optimizer_step_pre_hook(hook)  # type: ignore[arg-type]
        raise KeyboardInterrupt  # before the handle reaches the caller

    monkeypatch.setattr(training_free, "register_optimizer_step_pre_hook", register_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        certify_training_free(lambda: None, model=Net())
    assert global_state() == before


# --------------------------------------------------------------------------- what is stored


class Scaled(nn.Module):
    """The reviewer's case: a plain tensor attribute, trained, that forward uses."""

    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 3)
        self.scale = torch.ones(3, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) * self.scale


def test_trained_plain_tensor_attribute_is_trained() -> None:
    m = Scaled()
    m.lin.requires_grad_(False)
    opt = torch.optim.Adam([m.scale], lr=0.1)

    def run() -> None:
        for _ in range(2):
            opt.zero_grad()
            m(X).pow(2).sum().backward()
            opt.step()

    v = certify_training_free(run, model=m)
    assert arah.audit(m).unchecked_state == ["scale"]
    assert v.weights_changed == ("scale",)
    assert v.verdict == "trained"
    assert v.model_optimizer_steps == 2  # the plain attribute counts as the model's


def test_model_optimizer_steps_filtered() -> None:
    m = nn.Linear(3, 3)
    parametrize.register_parametrization(m, "weight", nn.Identity())
    original = m.parametrizations.weight.original
    own = torch.optim.SGD([original], lr=0.1)
    z = torch.zeros(3, requires_grad=True)
    other = torch.optim.SGD([z], lr=0.1)

    def run() -> None:
        m(X).sum().backward()
        own.step()
        z.sum().backward()
        other.step()

    v = certify_training_free(run, model=m)
    assert (v.optimizer_steps, v.model_optimizer_steps) == (2, 1)
    assert v.verdict == "trained"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_graph_replay_is_listed_and_seen_only_by_digests() -> None:
    m = nn.Linear(8, 8).cuda()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    x = torch.randn(4, 8, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            m(x).pow(2).sum().backward()
            opt.step()
    torch.cuda.current_stream().wait_stream(s)
    opt.zero_grad(set_to_none=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        m(x).pow(2).sum().backward()
        opt.step()

    def run() -> None:
        g.replay()
        torch.cuda.synchronize()

    v = certify_training_free(run, model=m)
    # Replay runs captured kernels: no engine call, no step() call, no hook, no new .grad.
    assert (v.engine_calls, v.optimizer_steps, v.hook_events, v.grads_changed) == (0, 0, 0, ())
    assert v.weights_changed == ("bias", "weight")
    assert v.verdict == "modified-without-gradient"  # the honest verdict: only digests see it
    assert any("CUDA graph" in s for s in v.blind_spots)


# --------------------------------------------------------------------------- the certificate


def test_verdict_is_frozen_and_blind_spots_not_settable() -> None:
    v = certify_training_free(lambda: None, model=Net())
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.blind_spots = ()  # type: ignore[misc]
    assert set(inspect.signature(certify_training_free).parameters) == {"run", "model", "fast_hash"}
    assert "blind_spots" not in inspect.signature(certify_training_free).parameters
    assert any("C++ extension" in s for s in v.blind_spots)


def test_evidence_digest_deterministic_and_sensitive() -> None:
    m = Net()
    a = certify_training_free(lambda: None, model=m)
    b = certify_training_free(lambda: None, model=m)
    assert a.evidence_digest == b.evidence_digest
    assert len(a.evidence_digest) == 64
    c = certify_training_free(lambda: m(X).sum().backward(), model=m)
    assert c.evidence_digest != a.evidence_digest
    with torch.no_grad():
        m.w.add_(1.0)
    d = certify_training_free(lambda: None, model=m)  # same events, other weights
    assert d.evidence_digest != a.evidence_digest


def test_bad_arguments() -> None:
    with pytest.raises(CertificationError, match="callable") as e:
        certify_training_free(42, model=Net())  # type: ignore[arg-type]
    assert isinstance(e.value, ArahError)
    assert e.value.code == "training_free.invalid"
    with pytest.raises(CertificationError, match=r"nn\.Module"):
        certify_training_free(lambda: None, model="m")  # type: ignore[arg-type]


def test_run_result_ignored() -> None:
    # run's return value is ignored; the verdict is the only result.
    v = certify_training_free(lambda: 123, model=Net())
    assert isinstance(v, TrainingFreeVerdict)


def test_fast_hash_lossless_blake2b_interior_mutation_reallocation_and_noncontig(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib as _hashlib

    from arah import tensor_id
    from arah.recipe import full

    class LargeNet(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            # 1000 x 1000 float32 = 4_000_000 bytes (4 MB)
            self.big = weight(full(1.0, (1000, 1000)), why="large weight", author="alice")
            self.small = weight(zeros([4]), why="small bias", author="alice")
            # Non-contiguous plain tensor attribute (1000 x 1000 transposed)
            self.noncontig = torch.arange(1_000_000.0).reshape(1000, 1000).t()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.big[:, :4] + self.small

    m = LargeNet()

    # Default fast_hash=False uses exact BLIND_SPOTS and omits fast_hash from evidence.
    v_exact = certify_training_free(lambda: None, model=m)
    assert v_exact.fast_hash is False
    assert v_exact.blind_spots == BLIND_SPOTS
    assert v_exact.verdict == "no-training-observed"

    # Under fast_hash=True: uses full-buffer hashlib.blake2b (never training_free.digest
    # for snapshot digests) and adds ZERO blind spots.
    digest_calls = 0
    blake2b_calls = 0
    real_digest = training_free.digest
    real_blake2b = _hashlib.blake2b

    def spy_digest(t: torch.Tensor) -> str:
        nonlocal digest_calls
        digest_calls += 1
        return real_digest(t)

    def spy_blake2b(*args: object, **kwargs: object) -> object:
        nonlocal blake2b_calls
        blake2b_calls += 1
        return real_blake2b(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(training_free, "digest", spy_digest)
    monkeypatch.setattr(training_free.hashlib, "blake2b", spy_blake2b)

    plain_m = nn.Linear(1000, 1000)
    v_fast_plain = certify_training_free(lambda: None, model=plain_m, fast_hash=True)
    assert v_fast_plain.fast_hash is True
    assert v_fast_plain.verdict == "no-training-observed"
    assert v_fast_plain.weights_changed == ()
    assert v_fast_plain.blind_spots == BLIND_SPOTS
    assert digest_calls == 0
    assert blake2b_calls >= 4  # weight + bias before and after
    # fast_hash=True includes "fast_hash": True in evidence (distinct digest from default).
    v_exact_plain = certify_training_free(lambda: None, model=plain_m, fast_hash=False)
    assert v_fast_plain.evidence_digest != v_exact_plain.evidence_digest

    # H1(a): Surgical interior .data mutation at index 1025 of a 1000x1000 tensor (no
    # _version bump!) MUST be caught as modified-without-gradient under fast_hash=True.
    def mutate_interior_data() -> None:
        plain_m.weight.data.view(-1)[1025] += 1.0

    v_interior = certify_training_free(mutate_interior_data, model=plain_m, fast_hash=True)
    assert v_interior.verdict == "modified-without-gradient"
    assert v_interior.weights_changed == ("weight",)
    assert v_interior.blind_spots == BLIND_SPOTS

    # H1(b): Identical-content reallocation (new data_ptr, same bytes) MUST NOT false-positive.
    def reallocate_identical() -> None:
        plain_m.weight.data = plain_m.weight.data.clone()

    v_realloc = certify_training_free(reallocate_identical, model=plain_m, fast_hash=True)
    assert v_realloc.verdict == "no-training-observed"
    assert v_realloc.weights_changed == ()

    # Non-contiguous 1000x1000 interior-row mutation via .data is caught losslessly, and
    # _fast_digest is stride-invariant and chunk-size-invariant.
    contig_ref = m.noncontig.contiguous()
    assert training_free._fast_digest(m.noncontig) == training_free._fast_digest(contig_ref)
    with monkeypatch.context() as mp:
        mp.setattr(tensor_id, "CHUNK_BYTES", 8192)
        assert training_free._fast_digest(m.noncontig) == training_free._fast_digest(contig_ref)

    def mutate_noncontig_interior() -> None:
        m.noncontig.data[337, 511] += 2.5

    v_nc = certify_training_free(mutate_noncontig_interior, model=m, fast_hash=True)
    assert v_nc.verdict == "modified-without-gradient"
    assert v_nc.weights_changed == ("noncontig",)

    # Recorded arah.Module tensor: interior .data mutation is caught AND _drift_report stays
    # full=True (zero false drift on clean arah.Module; value drift caught on .data write).
    v_clean_arah = certify_training_free(lambda: None, model=m, fast_hash=True)
    assert v_clean_arah.verdict == "no-training-observed"
    assert v_clean_arah.weights_changed == ()

    def mutate_arah_interior_data() -> None:
        m.big.data.view(-1)[1025] += 3.0

    v_arah_mut = certify_training_free(mutate_arah_interior_data, model=m, fast_hash=True)
    assert v_arah_mut.verdict == "modified-without-gradient"
    assert v_arah_mut.weights_changed == ("big",)

    # Actual training step is caught as "trained".
    opt = torch.optim.SGD([m.big, m.small], lr=0.01)
    x = torch.ones(2, 1000)

    def train_step() -> None:
        opt.zero_grad()
        m(x).pow(2).sum().backward()
        opt.step()

    v_train = certify_training_free(train_step, model=m, fast_hash=True)
    assert v_train.verdict == "trained"
    assert v_train.optimizer_steps == 1
    assert "big" in v_train.weights_changed

    # Non-bool fast_hash is rejected with CertificationError.
    with pytest.raises(CertificationError, match="fast_hash") as exc_bad:
        certify_training_free(lambda: None, model=m, fast_hash=1)  # type: ignore[arg-type]
    assert exc_bad.value.code == "training_free.invalid"
    assert exc_bad.value.path == "fast_hash"
