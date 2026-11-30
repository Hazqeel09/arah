"""Floating-point environment probe: refuse to compute when subnormals are flushed to zero.

arah's values are exact only under IEEE 754 gradual underflow. With flush-to-zero /
denormals-are-zero enabled (``torch.set_flush_denormal(True)``, or a third-party extension
compiled with ``-Ofast``/``-ffast-math`` that sets the FTZ/DAZ bits when it loads), float32
and float64 subnormal results silently become 0 and correctly rounded casts break.

FTZ/DAZ are per-thread CPU flags, and torch computes large elementwise ops on its intra-op
thread pool. A pool thread keeps the flags it had when torch created it, so a process that
enabled FTZ while the pool started, then disabled it, still flushes on the pool. The probe
therefore checks both the calling thread (a one-element product) and the pool (a product of
``torch.get_num_threads() * 65536`` subnormals, large enough that every pool thread computes
a share; about a millisecond).

The pool probe costs about a millisecond (more with more threads), so authoring weight by
weight pays it per weight; to write many weights, use the batch form of
:func:`arah.author`, which probes once for the whole batch.

:func:`exact_fp` guards a computation: it probes once on entry to the *outermost* guarded
call and once on its successful exit, and not at all in nested calls (nesting is tracked
with a ``ContextVar``). The exit probe re-checks the pool only when user code ran (in the
guard or in any call nested in it), so a weight function that enables FTZ mid-way is still
caught.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from arah.errors import UnsupportedPlatformError

__all__ = ["POOL_PROBE_PER_THREAD", "check_gradual_underflow", "exact_fp", "gradual_underflow"]

POOL_PROBE_PER_THREAD = 65536
"""Subnormal products per intra-op thread in the pool probe (enough to engage every thread)."""

_F32_SUB = 2.0**-140
_F64_SUB = 2.0**-1060


def _thread_ok() -> bool:
    f32 = (torch.tensor([_F32_SUB], dtype=torch.float32, device="cpu") * 1.5).item() != 0
    f64 = (torch.tensor([_F64_SUB], dtype=torch.float64, device="cpu") * 1.5).item() != 0
    return bool(f32 and f64)


def _pool_ok() -> bool:
    n = max(1, torch.get_num_threads()) * POOL_PROBE_PER_THREAD
    for value, dtype in ((_F32_SUB, torch.float32), (_F64_SUB, torch.float64)):
        products = torch.full((n,), value, dtype=dtype, device="cpu") * 1.5
        if not bool((products != 0).all()):
            return False
    return True


def gradual_underflow() -> bool:
    """True if float32 and float64 subnormal products survive on this thread and on every
    thread of torch's intra-op pool."""
    return _thread_ok() and _pool_ok()


def check_gradual_underflow(*, pool: bool = True) -> None:
    """Raise :class:`~arah.errors.UnsupportedPlatformError` if subnormals are flushed.

    ``pool=False`` checks the calling thread only (the cheap probe).
    """
    if gradual_underflow() if pool else _thread_ok():
        return
    if not _thread_ok():
        raise UnsupportedPlatformError(
            "subnormal floats are flushed to zero on this thread, so arah cannot compute "
            "exact values",
            code="fp.flush_to_zero",
            hint="call torch.set_flush_denormal(False). If you did not enable it, a "
            "third-party extension built with -Ofast/-ffast-math may have set the FTZ/DAZ "
            "flags when it was imported, or a weight function enabled it",
        )
    raise UnsupportedPlatformError(
        "subnormal floats are flushed to zero on torch's intra-op worker threads, so arah "
        "cannot compute exact values. Each worker thread keeps the floating-point mode it had "
        "when torch created the pool, so torch.set_flush_denormal(False) now does not reach "
        "them",
        code="fp.flush_to_zero",
        hint="restart the process, and keep flush-to-zero off (torch.set_flush_denormal(False)) "
        "before torch creates its threads, that is before its first parallel operation",
    )


class _Guard:
    """One outermost :func:`exact_fp` call: whether user code may run inside it."""

    __slots__ = ("user_code",)

    def __init__(self, user_code: bool) -> None:
        self.user_code = user_code


_ACTIVE: ContextVar[_Guard | None] = ContextVar("arah_exact_fp_guard", default=None)


def _after_fork_in_child() -> None:
    """Reset any inherited exact_fp guard in a forked child so it probes its own thread
    and worker pool afresh."""
    _ACTIVE.set(None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


@contextmanager
def exact_fp(*, user_code: bool = True) -> Iterator[None]:
    """Guard an exact computation: probe on the outermost entry and on its successful exit.

    The entry probe checks the calling thread and the worker pool. The exit probe always
    checks the calling thread; it re-checks the pool only when ``user_code`` is True (the
    guarded work may run user functions). Pool threads keep the mode they were created
    with and run only torch kernels, so without user code nothing in between can change
    them. No verdict is ever cached across calls: every outermost guard probes afresh.

    **Re-entrant.** A call inside an active guard of the same thread (of the same
    ``contextvars`` context: a new thread starts outside every guard) probes nothing, so a
    caller that runs many guarded steps (a commit's statistics over 80,000 tensors) wraps
    them in one guard and pays one pool probe. A nested ``user_code=True`` call marks the
    outermost guard, whose exit probe then re-checks the pool as if it had been given
    ``user_code=True`` itself. A failed body skips the exit probe (the error propagates).
    """
    outer = _ACTIVE.get()
    if outer is not None:
        if user_code:
            outer.user_code = True
        yield
        return
    check_gradual_underflow()
    guard = _Guard(user_code)
    token = _ACTIVE.set(guard)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
    check_gradual_underflow(pool=guard.user_code)
