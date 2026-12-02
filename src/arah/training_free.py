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

Three meters cover what per-parameter hooks cannot see. They are process-wide state, so
they exist only for the duration of the call, and a ``finally`` removes them on every
exit, ``KeyboardInterrupt`` included:

* **the autograd engine.** ``torch.autograd.backward`` and ``torch.autograd.grad`` hand
  every backward pass to ``torch.autograd._engine_run_backward``. ``Tensor.backward``,
  ``torch.func.grad``, ``vjp``, ``jacrev`` and ``hessian`` all reach that function too.
  For the duration of the call it is wrapped, in both of the slots torch reads it from
  (``torch.autograd`` and ``torch.autograd.graph``, the pair ``torch.compiler`` itself
  patches). The wrapper counts each call and whether it came from another thread, then
  delegates unchanged. It sees every thread. One wrapper serves all certifications that
  are active at once, each with its own counter. The first call to start installs it.
  The last call to finish restores torch's function, and only if the slot still holds
  arah's wrapper. A patch that another library put on top of it is never clobbered: the
  wrapper is then left underneath, inert (it counts nothing while no certification is
  active), and the next certification reuses it. All private access goes through
  :func:`_engine_slots`, which raises ``training_free.torch_changed`` if torch renames the
  symbol;
* ``torch.optim.optimizer.register_optimizer_step_pre_hook`` counts ``step()`` calls of
  every :class:`torch.optim.Optimizer` subclass in the process (``optimizer_steps``).
  ``model_optimizer_steps`` counts only the steps of optimizers whose ``param_groups``
  hold a tensor of the model, matched by identity. That includes parametrization
  originals and the plain tensor attributes the run snapshots. The verdict uses the
  unfiltered count, which is the conservative one. Steps of other optimizers in the
  process, and of concurrent certifications, count toward it;
* a :class:`torch.overrides.TorchFunctionMode` counts ``Tensor.backward`` and
  ``torch.autograd.backward`` (``backward_calls``) and ``torch.autograd.grad``
  (``grad_calls``) on the calling thread. It is kept for this breakdown by entry point.
  The engine wrapper is what sees other threads and code under
  ``torch._C.DisableTorchFunction``.

The engine and optimizer counters are process-wide. Concurrent certifications therefore
each count the other's backward passes and steps, and unrelated concurrent training on
another model or thread in the same process counts toward the verdict and can flip it to
``trained`` (if a stored tensor also changed) or ``fitted-at-inference``. This errs toward
detection; run certification in a quiet process with no concurrent training.

**What is snapshotted.** Before and after the run, the call takes a content digest
(:func:`arah.digest`) of every parameter, every buffer, and every plain tensor attribute
that :func:`arah.audit` reports under ``unchecked_state`` (the same discovery code). Each
tensor is hashed once per snapshot. :func:`arah.drift_report` with ``full=True`` is
derived from those digests rather than hashing again. ``weights_changed`` lists the names
whose digest changed, that appeared or disappeared, or that newly drifted from their
recipe. A replaced tensor that holds the same value is not a change.

**Verdicts**:

* ``trained``: a stored tensor changed, and gradient or optimizer events happened during
  the run. The meter cannot prove that the gradient caused the change, so any change in a
  run with gradient activity is labelled ``trained``. This errs toward training;
* ``fitted-at-inference``: gradient or optimizer events happened, but no stored tensor
  changed (for example, a fitted input, or gradients that nothing applied);
* ``modified-without-gradient``: a stored tensor changed, and no event of any kind was
  seen. Examples are an in-place edit under ``torch.no_grad()``, a ``.data`` write,
  ``load_state_dict``, or a batch-norm forward in train mode moving its running
  statistics. A path in :data:`BLIND_SPOTS`, such as CUDA graph replay, can also end up
  here;
* ``no-training-observed``: nothing changed and nothing was seen.

**Relation to tracking's label.** :attr:`TrainingFreeVerdict.gradient_label` maps a
verdict onto tracking's vocabulary. ``trained`` and ``fitted-at-inference`` map to
``detected``. ``modified-without-gradient`` and ``no-training-observed`` map to
``unknown``: absence of evidence is not proof, which is why that label is never "clean".
A certificate never gives ``declared``, because it takes no declaration. A declaration
belongs to an edit's note. The meters see strictly more than tracking (functorch, clones,
other threads), so a run that tracking labels ``unknown`` can certify as
``fitted-at-inference`` or ``trained``. The reverse cannot happen: every hook event that
tracking would count is counted here too.

**Blind spots.** :data:`BLIND_SPOTS` is always reported in full. It is not settable, and
its entries are covered by tests.

**Sources** (verified against the installed torch 2.15 source and by runtime probes in
``tests/test_training_free.py``):

* ``torch/autograd/__init__.py``: ``backward`` and ``grad`` call the module-global
  ``_engine_run_backward``, imported from ``torch/autograd/graph.py``, which calls
  ``Variable._execution_engine.run_backward``. ``torch/compiler/__init__.py`` patches and
  restores the same two slots.
* ``torch/optim/optimizer.py``: ``register_optimizer_step_pre_hook(hook)`` stores
  ``hook(optimizer, args, kwargs)`` in the module-level ordered dict
  ``_global_optimizer_pre_hooks`` and returns a ``RemovableHandle``. ``Optimizer`` wraps
  each subclass's ``step`` so that it runs these hooks. Public docs (not re-fetched
  here): https://docs.pytorch.org/docs/stable/optim.html.
* ``torch/overrides.py``: ``TorchFunctionMode`` overrides every
  ``__torch_function__``-overridable function within a dynamic scope (``with mode:``).
  The mode stack is thread-local. ``Tensor.backward`` (``torch/_tensor.py``),
  ``torch.autograd.backward`` and ``torch.autograd.grad`` each dispatch through
  ``handle_torch_function``. Public docs (not re-fetched here):
  https://docs.pytorch.org/docs/stable/notes/extending.html.
"""

from __future__ import annotations

import hashlib
import threading
import types
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.autograd.graph
import torch.optim.optimizer as _optim
from torch import nn
from torch.optim.optimizer import register_optimizer_step_pre_hook
from torch.overrides import TorchFunctionMode
from torch.utils.hooks import RemovableHandle

from arah._canonical import canonical_dumps
from arah.drift import _drift_report
from arah.edit.tracking import (
    _Entries,
    _GradCounts,
    _hook_entries,
    _install,
    _present_grads,
    _remove_entries,
)
from arah.errors import CertificationError
from arah.module import _loose_tensor_items, _unwrap
from arah.tensor_id import _check_supported, digest, dtype_name

__all__ = ["BLIND_SPOTS", "TrainingFreeVerdict", "Verdict", "certify_training_free"]

Verdict = Literal[
    "trained", "fitted-at-inference", "modified-without-gradient", "no-training-observed"
]

_EVIDENCE_VERSION = "arah-training-free-v2"
_FAST_HASH_EXACT_BYTES = 65_536
_FAST_HASH_EDGE_ELEMS = 1024
_FAST_HASH_STRIDE_ELEMS = 2048
_FAST_HASH_BLIND_SPOT = (
    "fast_hash=True uses storage version, storage metadata, and bounded chunked sampling "
    "instead of a full-tensor SHA-256: a surgical mutation through .data to unsampled elements "
    "without bumping _version may go unseen (use default fast_hash=False for full SHA-256)"
)

BLIND_SPOTS: tuple[str, ...] = (
    "C++ extensions and custom kernels that compute gradients or update tensors outside "
    "autograd and torch.optim, and C++ code or Python code that calls the autograd engine "
    "directly (torch::autograd::backward, Variable._execution_engine.run_backward): no "
    "Python entry point runs, so only the model's parameter hooks and the before/after "
    "digests can see them",
    "forward-mode AD (torch.func.jvp, torch.func.jacfwd, torch.autograd.forward_ad): no "
    "backward pass runs (torch.func.grad, vjp, jacrev and hessian are seen through the "
    "autograd engine)",
    "CUDA graph replay (torch.cuda.CUDAGraph.replay, torch.compile mode='reduce-overhead'): "
    "captured backward and optimizer kernels run with no engine call, no step() call and "
    "no hook; only the digests see the change, labelled modified-without-gradient",
    "optimizers that do not subclass torch.optim.Optimizer, and functional updates "
    "(torch.optim._functional, hand-written steps): no step pre-hook fires (gradients "
    "computed through autograd are still counted)",
    "a parameter added, or given requires_grad, during the run carries no parameter hook "
    "(as in arah.edit.tracking); the engine wrapper and the .grad check still see it",
    "tensors nested more than one level deep in a list, tuple or dict attribute, or held "
    "outside the model: not snapshotted (audit's unchecked_state discovery)",
    "net change only: a tensor changed and restored within the run, or a .grad set and "
    "cleared again, leaves no trace",
    "another library replacing torch.autograd._engine_run_backward during the run without "
    "calling through to what it replaced: engine calls go uncounted until it is removed",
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
    * ``weights_changed``: sorted names of the snapshotted tensors (parameters, buffers,
      plain tensor attributes) whose value changed, or that appeared, disappeared or
      newly drifted;
    * ``blind_spots``: always :data:`BLIND_SPOTS`;
    * ``evidence_digest``: sha256 over the canonical JSON of all the evidence, including the
      before and after digests per tensor;
    * ``hook_events``: tracking's measure, the tensor-hook calls on the model's own
      parameters (one per parameter per gradient computation);
    * ``grads_changed``: sorted names of parameters whose ``.grad`` appeared or changed;
    * ``engine_calls``: backward passes the autograd engine ran, on any thread, through
      ``torch.autograd._engine_run_backward``; ``engine_calls_other_threads``: how many of
      them ran on a thread other than the caller's;
    * ``model_optimizer_steps``: the steps of optimizers that hold a tensor of the model.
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
    engine_calls: int
    engine_calls_other_threads: int
    model_optimizer_steps: int
    fast_hash: bool = False

    @property
    def gradient_label(self) -> Literal["detected", "unknown"]:
        """This run's label in tracking's vocabulary. It is ``detected`` when any gradient
        or optimizer event was seen, and ``unknown`` otherwise (never "clean")."""
        if self.verdict in ("trained", "fitted-at-inference"):
            return "detected"
        return "unknown"


# --------------------------------------------------------------------------- the meters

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

    def __init__(self, model_ids: frozenset[int]) -> None:
        self._lock = threading.Lock()
        self._model_ids = model_ids
        self.steps = 0
        self.model_steps = 0

    def __call__(self, optimizer: torch.optim.Optimizer, _args: object, _kwargs: object) -> None:
        ids = self._model_ids
        own = any(id(p) in ids for g in optimizer.param_groups for p in g["params"])
        with self._lock:
            self.steps += 1
            self.model_steps += own


def _drop_step_hook(hook: _StepCounter) -> None:
    """Remove ``hook`` from torch's global step pre-hooks by identity: this also covers a
    registration whose handle never reached the caller (an interrupt in between)."""
    hooks = _optim._global_optimizer_pre_hooks
    for key, value in list(hooks.items()):
        if value is hook:
            hooks.pop(key, None)


class _EngineCounter:
    """One certification's view of the engine wrapper. It may be bumped from any thread."""

    def __init__(self, owner: int) -> None:
        self._lock = threading.Lock()
        self._owner = owner
        self.calls = 0
        self.other_threads = 0

    def bump(self, thread: int) -> None:
        with self._lock:
            self.calls += 1
            self.other_threads += thread != self._owner


_ENGINE_NAME = "_engine_run_backward"
_ENGINE_MODULES: tuple[tuple[str, types.ModuleType], ...] = (
    ("torch.autograd", torch.autograd),
    ("torch.autograd.graph", torch.autograd.graph),
)
"""The slots torch reads its engine entry from (named here, read only by the helpers
below: :func:`_engine_slots` checks them, :func:`_engine_release` restores them)."""
_ENGINE_LOCK = threading.Lock()
_ENGINE_ACTIVE: list[_EngineCounter] = []
"""The active certifications' counters (the registry the one wrapper feeds)."""
_ENGINE_ORIGINAL: dict[str, Callable[..., Any]] = {}
"""Per slot, the function arah's wrapper replaced and delegates to (kept while a remnant
wrapper may still sit under another library's patch)."""
_ENGINE_WRAPPER: dict[str, Callable[..., Any]] = {}
_ENGINE_INSTALLED: dict[str, bool] = {}


def _engine_slots() -> list[tuple[str, types.ModuleType]]:
    """``[(slot name, module)]`` holding ``_engine_run_backward``: the only place arah reads
    torch's private engine entry. A change in torch raises here, before anything is
    installed, never silently."""
    out: list[tuple[str, types.ModuleType]] = []
    for name, mod in _ENGINE_MODULES:
        if not callable(getattr(mod, _ENGINE_NAME, None)):
            raise CertificationError(
                f"torch {torch.__version__} has no callable {name}.{_ENGINE_NAME}, the "
                "autograd engine entry arah counts backward passes at",
                code="training_free.torch_changed",
                hint="use a torch version arah supports, or report this to arah",
            )
        out.append((name, mod))
    return out


def _wrapper(slot: str) -> Callable[..., Any]:
    """arah's wrapper for ``slot`` (created once, so its identity is stable)."""
    w = _ENGINE_WRAPPER.get(slot)
    if w is None:

        def engine_run_backward(*args: Any, **kwargs: Any) -> Any:
            with _ENGINE_LOCK:
                active = tuple(_ENGINE_ACTIVE)
                original = _ENGINE_ORIGINAL[slot]
            if active:
                thread = threading.get_ident()
                for c in active:
                    c.bump(thread)
            return original(*args, **kwargs)

        w = _ENGINE_WRAPPER[slot] = engine_run_backward
    return w


def _engine_acquire(counter: _EngineCounter) -> None:
    """Register ``counter``; the first active certification installs the wrapper."""
    slots = _engine_slots()
    with _ENGINE_LOCK:
        _ENGINE_ACTIVE.append(counter)
        for name, mod in slots:
            w = _wrapper(name)
            current = getattr(mod, _ENGINE_NAME)
            # Installed already, possibly under another library's patch: never stack a
            # second copy on top (it would delegate back into itself).
            if current is w or _ENGINE_INSTALLED.get(name):
                continue
            _ENGINE_ORIGINAL[name] = current
            setattr(mod, _ENGINE_NAME, w)
            _ENGINE_INSTALLED[name] = True


def _engine_release(counter: _EngineCounter) -> None:
    """Unregister ``counter`` (a no-op if it never registered); the last active
    certification restores torch's function in each slot that still holds the wrapper."""
    with _ENGINE_LOCK:
        for i, c in enumerate(_ENGINE_ACTIVE):
            if c is counter:
                del _ENGINE_ACTIVE[i]
                break
        if _ENGINE_ACTIVE:
            return
        for name, mod in _ENGINE_MODULES:
            w = _ENGINE_WRAPPER.get(name)
            if _ENGINE_INSTALLED.get(name) and getattr(mod, _ENGINE_NAME, None) is w:
                setattr(mod, _ENGINE_NAME, _ENGINE_ORIGINAL[name])
                _ENGINE_INSTALLED[name] = False


# --------------------------------------------------------------------------- snapshots


@dataclass(frozen=True)
class _Snapshot:
    digests: dict[str, str]
    drift: dict[str, str]
    grads: dict[str, tuple[torch.Tensor, int]]
    ids: frozenset[int]


def _stored_tensors(model: nn.Module) -> list[tuple[str, torch.Tensor]]:
    """Parameters, buffers, and audit's plain tensor attributes, by name."""
    out: list[tuple[str, torch.Tensor]] = [*model.named_parameters(), *model.named_buffers()]
    for prefix, mod in model.named_modules():
        out.extend(_loose_tensor_items(prefix, mod))
    return out


def _fast_sample_bytes(chunk: torch.Tensor) -> bytes:
    c = chunk.detach().to("cpu")
    if c.is_conj():
        c = c.resolve_conj()
    if c.is_neg():
        c = c.resolve_neg()
    c = c.contiguous()
    if c.is_complex():
        c = torch.view_as_real(c)
    return memoryview(c.view(torch.uint8).numpy()).tobytes()


def _fast_fingerprint(t: torch.Tensor) -> str:
    """Fast storage-version + bounded chunked sampling fingerprint for large tensors.

    Small tensors (``<= 64 KiB``) fall back to full exact :func:`~arah.tensor_id.digest`.
    Large tensors hash tensor metadata (dtype, shape, device, ``_version``, storage offset,
    ``data_ptr``, storage nbytes) plus bounded head, tail, and strided samples copied to CPU
    (<= ~32 KiB per tensor), avoiding multi-GB GPU->CPU streaming copies.
    """
    _check_supported(t)
    nbytes = t.numel() * t.element_size()
    if nbytes <= _FAST_HASH_EXACT_BYTES:
        return digest(t)
    st = t.untyped_storage()
    header = canonical_dumps(
        [
            "arah-fast-hash-v1",
            dtype_name(t.dtype),
            list(t.shape),
            str(t.device),
            int(t._version),
            int(t.storage_offset()),
            int(st.data_ptr()),
            int(st.nbytes()),
        ]
    )
    h = hashlib.sha256()
    h.update(header.encode("utf-8"))
    h.update(b"\n")
    x = t.detach()
    with torch.no_grad():
        if x.is_contiguous():
            flat = x.view(-1)
            n = flat.numel()
            h.update(_fast_sample_bytes(flat[:_FAST_HASH_EDGE_ELEMS]))
            h.update(_fast_sample_bytes(flat[-_FAST_HASH_EDGE_ELEMS:]))
            stride = max(1, n // _FAST_HASH_STRIDE_ELEMS)
            h.update(_fast_sample_bytes(flat[::stride][:_FAST_HASH_STRIDE_ELEMS]))
        else:
            # Non-contiguous large tensor: sample bounded slices along axis 0 without copying all.
            n0 = x.shape[0]
            idxs = sorted({0, n0 // 2, n0 - 1})
            for idx in idxs:
                sl = x[idx].reshape(-1)
                h.update(_fast_sample_bytes(sl[:_FAST_HASH_EDGE_ELEMS]))
                if sl.numel() > _FAST_HASH_EDGE_ELEMS:
                    h.update(_fast_sample_bytes(sl[-_FAST_HASH_EDGE_ELEMS:]))
    return h.hexdigest()


def _snapshot(model: nn.Module, *, fast_hash: bool = False) -> _Snapshot:
    """One digest pass over the stored tensors; drift is derived from the same digests."""
    tensors = _stored_tensors(model)
    digests: dict[str, str] = {}
    by_id: dict[int, str] = {}
    hasher = _fast_fingerprint if fast_hash else digest
    for n, t in tensors:
        d = by_id.get(id(t))
        if d is None:
            d = by_id[id(t)] = hasher(t)
        digests[n] = d
    if fast_hash:
        drift: dict[str, str] = {
            e.name: e.reason for e in _drift_report(model, full=False, digests=None)
        }
    else:
        drift = {e.name: e.reason for e in _drift_report(model, full=True, digests=by_id)}
    params = dict(model.named_parameters())
    grads: dict[str, tuple[torch.Tensor, int]] = {}
    for n in _present_grads(model):
        g = params[n].grad
        assert g is not None
        grads[n] = (g, g._version)
    return _Snapshot(digests, drift, grads, frozenset(by_id))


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


# --------------------------------------------------------------------------- certify


def certify_training_free(
    run: Callable[[], object],
    *,
    model: nn.Module,
    fast_hash: bool = False,
) -> TrainingFreeVerdict:
    """Run ``run()`` once and certify, from measurements, whether it trained ``model``.

    The meters are installed only for the duration of the call and removed on every exit.
    Because the autograd engine and optimizer-step meters are process-wide, unrelated
    concurrent training in the same process counts toward the verdict and can flip it to
    ``trained`` (or ``fitted-at-inference``); run certification in a quiet process.
    An exception from ``run``, ``KeyboardInterrupt`` included, propagates unchanged, and no
    verdict is returned. ``run``'s return value is ignored. ``torch.compile`` wrappers are
    unwrapped. ``training_free.torch_changed`` is raised, before ``run`` is called, if the
    installed torch no longer has the engine entry arah wraps.

    By default (``fast_hash=False``), before/after snapshots stream a full SHA-256
    :func:`~arah.tensor_id.digest` over every stored tensor. Opting into ``fast_hash=True``
    uses storage-version metadata plus bounded chunked sampling on large tensors (> 64 KiB)
    to avoid streaming multi-GB GPU weights twice to CPU, and appends an explicit blind-spot
    note to :attr:`TrainingFreeVerdict.blind_spots`.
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
    if type(fast_hash) is not bool:
        raise CertificationError(
            f"fast_hash must be a bool, got {fast_hash!r}",
            path="fast_hash",
        )
    model = _unwrap(model)
    before = _snapshot(model, fast_hash=fast_hash)

    counts = _GradCounts()
    entries: _Entries = {}
    steps = _StepCounter(before.ids)
    engine = _EngineCounter(threading.get_ident())
    meter = _Meter()
    handle: RemovableHandle | None = None
    try:
        _engine_acquire(engine)
        handle = register_optimizer_step_pre_hook(steps)
        _hook_params(model, counts, entries)
        with meter:
            run()
    finally:
        _remove_entries(entries)
        if handle is not None:
            handle.remove()
        _drop_step_hook(steps)
        _engine_release(engine)

    after = _snapshot(model, fast_hash=fast_hash)
    return _verdict(
        model,
        before,
        after,
        steps,
        meter,
        engine,
        counts.tensor_hook_events,
        fast_hash=fast_hash,
    )


def _verdict(
    model: nn.Module,
    before: _Snapshot,
    after: _Snapshot,
    steps: _StepCounter,
    meter: _Meter,
    engine: _EngineCounter,
    hook_events: int,
    *,
    fast_hash: bool = False,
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
        steps.steps
        + meter.backward_calls
        + meter.grad_calls
        + engine.calls
        + hook_events
        + len(grads_changed)
    )
    verdict: Verdict
    if weights_changed:
        verdict = "trained" if events else "modified-without-gradient"
    else:
        verdict = "fitted-at-inference" if events else "no-training-observed"

    blind_spots = (*BLIND_SPOTS, _FAST_HASH_BLIND_SPOT) if fast_hash else BLIND_SPOTS
    evidence: dict[str, Any] = {
        "version": _EVIDENCE_VERSION,
        "torch": torch.__version__,
        "model": type(model).__qualname__,
        "verdict": verdict,
        "optimizer_steps": steps.steps,
        "model_optimizer_steps": steps.model_steps,
        "backward_calls": meter.backward_calls,
        "grad_calls": meter.grad_calls,
        "engine_calls": engine.calls,
        "engine_calls_other_threads": engine.other_threads,
        "hook_events": hook_events,
        "grads_changed": list(grads_changed),
        "weights_changed": list(weights_changed),
        "blind_spots": list(blind_spots),
        "before": {"digests": before.digests, "drift": before.drift},
        "after": {"digests": after.digests, "drift": after.drift},
    }
    if fast_hash:
        evidence["fast_hash"] = True
    evidence_digest = hashlib.sha256(canonical_dumps(evidence).encode("utf-8")).hexdigest()
    return TrainingFreeVerdict(
        verdict,
        steps.steps,
        meter.backward_calls,
        meter.grad_calls,
        weights_changed,
        blind_spots,
        evidence_digest,
        hook_events,
        grads_changed,
        engine.calls,
        engine.other_threads,
        steps.model_steps,
        fast_hash,
    )
