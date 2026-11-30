"""A measured certificate of whether a run trained a model.

Weights in arah are written, not trained. Training is allowed, but it must be labelled
honestly. :func:`certify_training_free` runs a callable and reports what it measured:
how many optimizer steps and backward passes ran, which stored tensors changed, and
the paths the meter cannot see. It never asserts "no training". When it sees nothing,
the verdict is ``no-training-observed``.

**One detection model.** The gradient evidence on the model's own parameters is
:mod:`arah.edit.tracking`'s, built from the same helpers. For the duration of the call,
every ``nn.Parameter`` that requires grad gets tracking's two hooks (a tensor hook and a
post-accumulate-grad hook, :func:`arah.edit.tracking._install`) feeding tracking's
counter (:class:`arah.edit.tracking._GradCounts`). ``.grad`` presence is read with
tracking's helper as well. The definition of gradient activity is the same: *a hook
fired, or a parameter has a ``.grad``*. There is one difference. Tracking counts a
``.grad`` that is present at any time. A certificate covers one run, so it counts only a
``.grad`` that appeared or changed during the run (:attr:`TrainingFreeVerdict.grads_changed`).
A stale ``.grad`` from earlier work is not evidence about this run.

Two meters that are scoped to this call (process-wide state, installed on entry and
removed in a ``finally`` on every exit, ``KeyboardInterrupt`` included) add evidence that
per-parameter hooks cannot give:

* ``torch.optim.optimizer.register_optimizer_step_pre_hook`` counts ``step()`` calls of
  every :class:`torch.optim.Optimizer` subclass in the process. This includes steps on
  tensors that are not the model's, such as a fitted input, and steps run on other
  threads. Counting too much errs toward detection.
* a :class:`torch.overrides.TorchFunctionMode` counts ``Tensor.backward`` and
  ``torch.autograd.backward`` (``backward_calls``) and ``torch.autograd.grad``
  (``grad_calls``) on the calling thread. These are calls on *any* tensors, not only the
  model's. Probed on torch 2.15, the mode sees all three entry points. It also sees
  ``torch.func.grad``, ``vjp``, ``jacrev`` and ``hessian``, which reach
  ``torch.autograd.grad``. Those are exactly the functorch paths tracking's hooks miss.

Before and after the run, the call takes :func:`arah.drift_report` with ``full=True``
and a content digest (:func:`arah.digest`) of every parameter and buffer, from
``named_parameters()`` and ``named_buffers()``. ``weights_changed`` lists the names whose
digest changed, that appeared or disappeared, or that newly drifted from their recipe.
A replaced tensor that holds the same value is not a change.

**Verdicts**:

* ``trained``: a stored tensor changed, and gradient or optimizer events happened during
  the run. The meter cannot prove that the gradient caused the change, so any change in a
  run with gradient activity is labelled ``trained``. This errs toward training;
* ``fitted-at-inference``: gradient or optimizer events happened, but no stored tensor
  changed (for example, a fitted input, or gradients that nothing applied);
* ``modified-without-gradient``: a stored tensor changed, and no event of any kind was
  seen. Examples are an in-place edit under ``torch.no_grad()``, a ``.data`` write,
  ``load_state_dict``, or a batch-norm forward in train mode moving its running
  statistics. A path in :data:`BLIND_SPOTS` can also end up here;
* ``no-training-observed``: nothing changed and nothing was seen.

**Relation to tracking's label.** :attr:`TrainingFreeVerdict.gradient_label` maps a
verdict onto tracking's vocabulary. ``trained`` and ``fitted-at-inference`` map to
``detected``. ``modified-without-gradient`` and ``no-training-observed`` map to
``unknown``: absence of evidence is not proof, which is why that label is never "clean".
A certificate never gives ``declared``, because it takes no declaration. A declaration
belongs to an edit's note. The meters see strictly more than tracking (the functorch
paths above), so a run that tracking labels ``unknown`` can certify as
``fitted-at-inference`` or ``trained``. The reverse cannot happen: every hook event that
tracking would count is counted here too.

**Blind spots.** :data:`BLIND_SPOTS` is always reported in full. It is not settable, and
each entry is covered by a test.

**Sources** (verified against the installed torch 2.15 source and by runtime probes in
``tests/test_training_free.py``):

* ``torch/optim/optimizer.py``: ``register_optimizer_step_pre_hook(hook)`` stores
  ``hook(optimizer, args, kwargs)`` in a module-level ordered dict and returns a
  ``RemovableHandle``. ``Optimizer`` wraps each subclass's ``step`` so that it runs these
  hooks. Public docs (not re-fetched here): https://docs.pytorch.org/docs/stable/optim.html.
* ``torch/overrides.py``: ``TorchFunctionMode`` overrides every
  ``__torch_function__``-overridable function within a dynamic scope (``with mode:``).
  The mode stack is thread-local. ``Tensor.backward`` (``torch/_tensor.py``),
  ``torch.autograd.backward`` and ``torch.autograd.grad`` (``torch/autograd/__init__.py``)
  each dispatch through ``handle_torch_function``. Public docs (not re-fetched here):
  https://docs.pytorch.org/docs/stable/notes/extending.html.
"""

from __future__ import annotations

import hashlib
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn
from torch.optim.optimizer import register_optimizer_step_pre_hook
from torch.overrides import TorchFunctionMode
from torch.utils.hooks import RemovableHandle

from arah._canonical import canonical_dumps
from arah.drift import drift_report
from arah.edit.tracking import (
    _Entries,
    _GradCounts,
    _hook_entries,
    _install,
    _present_grads,
    _remove_entries,
)
from arah.errors import CertificationError
from arah.module import _unwrap
from arah.tensor_id import digest

__all__ = ["BLIND_SPOTS", "TrainingFreeVerdict", "Verdict", "certify_training_free"]

Verdict = Literal[
    "trained", "fitted-at-inference", "modified-without-gradient", "no-training-observed"
]

_EVIDENCE_VERSION = "arah-training-free-v1"

BLIND_SPOTS: tuple[str, ...] = (
    "C++ extensions and custom kernels that compute gradients or update tensors outside "
    "autograd and torch.optim: only the before/after digests see their writes",
    "torch.autograd.backward, Tensor.backward and torch.autograd.grad on another thread: the "
    "TorchFunctionMode is per thread (the parameter hooks and the process-wide optimizer "
    "step pre-hook still fire there)",
    "code under torch._C.DisableTorchFunction, and direct calls into the autograd engine "
    "(Variable._execution_engine.run_backward): they bypass the TorchFunctionMode (the "
    "parameter hooks still fire for the model's own parameters)",
    "forward-mode AD (torch.func.jvp, torch.func.jacfwd, torch.autograd.forward_ad): no "
    "backward entry point runs (torch.func.grad, vjp, jacrev and hessian are seen as "
    "torch.autograd.grad calls)",
    "optimizers that do not subclass torch.optim.Optimizer, and functional updates "
    "(torch.optim._functional, hand-written steps): no step pre-hook fires",
    "a parameter added, or given requires_grad, during the run carries no parameter hook "
    "(as in arah.edit.tracking); its .grad is still checked after the run",
    "net change only: a tensor changed and restored within the run, or a .grad set and "
    "cleared again, leaves no trace",
    "work in another process, or on a copy of the model",
)
"""What :func:`certify_training_free` cannot see. Always reported in full."""


@dataclass(frozen=True)
class TrainingFreeVerdict:
    """What :func:`certify_training_free` measured over one run (see the module docstring).

    * ``verdict``: one of the four :data:`Verdict` values;
    * ``optimizer_steps``: ``torch.optim.Optimizer.step`` calls (process-wide);
    * ``backward_calls``: ``Tensor.backward`` and ``torch.autograd.backward`` calls on the
      calling thread; ``grad_calls``: ``torch.autograd.grad`` calls on the calling thread;
    * ``weights_changed``: sorted names of parameters and buffers whose value changed,
      or that appeared, disappeared or newly drifted;
    * ``blind_spots``: always :data:`BLIND_SPOTS`;
    * ``evidence_digest``: sha256 over the canonical JSON of all the evidence, including the
      before and after digests per tensor;
    * ``hook_events``: tracking's measure, the tensor-hook calls on the model's own
      parameters (one per parameter per gradient computation);
    * ``grads_changed``: sorted names of parameters whose ``.grad`` appeared or changed.
    """

    verdict: Verdict
    optimizer_steps: int
    backward_calls: int
    grad_calls: int
    weights_changed: tuple[str, ...]
    blind_spots: tuple[str, ...]
    evidence_digest: str
    hook_events: int
    grads_changed: tuple[str, ...]

    @property
    def gradient_label(self) -> Literal["detected", "unknown"]:
        """This run's label in tracking's vocabulary. It is ``detected`` when any gradient
        or optimizer event was seen, and ``unknown`` otherwise (never "clean")."""
        if self.verdict in ("trained", "fitted-at-inference"):
            return "detected"
        return "unknown"


_TENSOR_BACKWARD = torch.Tensor.backward
_AUTOGRAD_BACKWARD = torch.autograd.backward
_AUTOGRAD_GRAD = torch.autograd.grad


class _Meter(TorchFunctionMode):
    """Counts the backward entry points called on this thread while it is on the mode
    stack, and calls every function unchanged."""

    def __init__(self) -> None:
        super().__init__()
        self.backward_calls = 0
        self.grad_calls = 0

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func is _TENSOR_BACKWARD or func is _AUTOGRAD_BACKWARD:
            self.backward_calls += 1
        elif func is _AUTOGRAD_GRAD:
            self.grad_calls += 1
        return func(*args, **(kwargs or {}))


class _StepCounter:
    """The optimizer step pre-hook. It may be called from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.steps = 0

    def __call__(self, _optimizer: object, _args: object, _kwargs: object) -> None:
        with self._lock:
            self.steps += 1


@dataclass(frozen=True)
class _Snapshot:
    digests: dict[str, str]
    drift: dict[str, str]
    grads: dict[str, tuple[torch.Tensor, int]]


def _snapshot(model: nn.Module) -> _Snapshot:
    tensors = [*model.named_parameters(), *model.named_buffers()]
    digests = {n: digest(t) for n, t in tensors}
    drift: dict[str, str] = {e.name: e.reason for e in drift_report(model, full=True)}
    params = dict(model.named_parameters())
    grads: dict[str, tuple[torch.Tensor, int]] = {}
    for n in _present_grads(model):
        g = params[n].grad
        assert g is not None
        grads[n] = (g, g._version)
    return _Snapshot(digests, drift, grads)


def _hook_params(model: nn.Module, counts: _GradCounts, entries: _Entries) -> None:
    """Hook every ``nn.Parameter`` of ``model`` that requires grad, as tracking does."""
    ref: weakref.ref[_GradCounts] = weakref.ref(counts)
    for p in model.parameters():
        if not isinstance(p, nn.Parameter) or not p.requires_grad or id(p) in entries:
            continue
        handles = _install(p, ref)
        try:
            entries[id(p)] = _hook_entries(p, handles)
        except BaseException:
            for h in handles:
                h.remove()
            raise


def certify_training_free(run: Callable[[], object], *, model: nn.Module) -> TrainingFreeVerdict:
    """Run ``run()`` once and certify, from measurements, whether it trained ``model``.

    The hooks are installed only for the duration of the call and removed on every exit.
    An exception from ``run``, ``KeyboardInterrupt`` included, propagates unchanged, and no
    verdict is returned. ``run``'s return value is ignored. ``torch.compile`` wrappers are
    unwrapped. See the module docstring for what is measured, the verdicts and
    :data:`BLIND_SPOTS`.
    """
    if not callable(run):
        raise CertificationError(
            f"run must be a callable taking no arguments, got {type(run).__name__}",
            path="run",
            hint="pass the training or inference loop as a function, e.g. lambda: loop()",
        )
    if not isinstance(model, nn.Module):
        raise CertificationError(
            f"model must be a torch nn.Module, got {type(model).__name__}",
            path="model",
            hint="pass the model whose stored weights the run may change",
        )
    model = _unwrap(model)
    before = _snapshot(model)

    counts = _GradCounts()
    entries: _Entries = {}
    steps = _StepCounter()
    meter = _Meter()
    handle: RemovableHandle | None = None
    try:
        handle = register_optimizer_step_pre_hook(steps)
        _hook_params(model, counts, entries)
        with meter:
            run()
    finally:
        _remove_entries(entries)
        if handle is not None:
            handle.remove()

    after = _snapshot(model)
    return _verdict(model, before, after, steps.steps, meter, counts.tensor_hook_events)


def _verdict(
    model: nn.Module,
    before: _Snapshot,
    after: _Snapshot,
    optimizer_steps: int,
    meter: _Meter,
    hook_events: int,
) -> TrainingFreeVerdict:
    names = set(before.digests) | set(after.digests)
    changed = {n for n in names if before.digests.get(n) != after.digests.get(n)}
    changed |= {n for n in after.drift if before.drift.get(n) != after.drift[n]}
    weights_changed = tuple(sorted(changed))

    grads_changed = tuple(
        n
        for n, (g, version) in sorted(after.grads.items())
        if n not in before.grads or before.grads[n][0] is not g or before.grads[n][1] != version
    )

    events = (
        optimizer_steps + meter.backward_calls + meter.grad_calls + hook_events + len(grads_changed)
    )
    verdict: Verdict
    if weights_changed:
        verdict = "trained" if events else "modified-without-gradient"
    else:
        verdict = "fitted-at-inference" if events else "no-training-observed"

    evidence = {
        "version": _EVIDENCE_VERSION,
        "torch": torch.__version__,
        "model": type(model).__qualname__,
        "verdict": verdict,
        "optimizer_steps": optimizer_steps,
        "backward_calls": meter.backward_calls,
        "grad_calls": meter.grad_calls,
        "hook_events": hook_events,
        "grads_changed": list(grads_changed),
        "weights_changed": list(weights_changed),
        "blind_spots": list(BLIND_SPOTS),
        "before": {"digests": before.digests, "drift": before.drift},
        "after": {"digests": after.digests, "drift": after.drift},
    }
    evidence_digest = hashlib.sha256(canonical_dumps(evidence).encode("utf-8")).hexdigest()
    return TrainingFreeVerdict(
        verdict,
        optimizer_steps,
        meter.backward_calls,
        meter.grad_calls,
        weights_changed,
        BLIND_SPOTS,
        evidence_digest,
        hook_events,
        grads_changed,
    )
