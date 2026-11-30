"""certify_training_free: a measured certificate of whether a run trained the model."""

from __future__ import annotations

import dataclasses
import inspect
import threading
from pathlib import Path

import pytest
import torch
import torch.optim.optimizer as optim_mod
from torch import nn

import arah
from arah import weight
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


def global_state() -> tuple[int, int]:
    """(global optimizer step pre-hooks, torch-function modes on this thread's stack)."""
    return (len(optim_mod._global_optimizer_pre_hooks), torch._C._len_torch_function_stack())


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
    from torch.func import functional_call
    from torch.func import grad as func_grad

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
    assert any("thread" in s for s in v.blind_spots)
    assert v.optimizer_steps == 1  # the step pre-hook is process-wide
    assert v.hook_events == 2  # the parameter hooks fire on any thread
    assert v.verdict == "trained"


def test_disabled_torch_function_caught_by_parameter_hooks() -> None:
    m = Net()

    def run() -> None:
        with torch._C.DisableTorchFunction():
            m(X).sum().backward()

    v = certify_training_free(run, model=m)
    assert v.backward_calls == 0
    assert any("DisableTorchFunction" in s for s in v.blind_spots)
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
    assert inner[0].hook_events == outer.hook_events == 2
    assert global_state() == before
    assert hook_counts(m.w) == (0, 0)


# --------------------------------------------------------------------------- the certificate


def test_verdict_is_frozen_and_blind_spots_not_settable() -> None:
    v = certify_training_free(lambda: None, model=Net())
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.blind_spots = ()  # type: ignore[misc]
    assert set(inspect.signature(certify_training_free).parameters) == {"run", "model"}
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
