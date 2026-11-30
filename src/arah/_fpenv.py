"""Floating-point environment probe: refuse to compute when subnormals are flushed to zero.

arah's values are exact only under IEEE 754 gradual underflow. With flush-to-zero /
denormals-are-zero enabled (``torch.set_flush_denormal(True)``, or a third-party extension
compiled with ``-Ofast``/``-ffast-math`` that sets the FTZ/DAZ bits when it loads), float32
and float64 subnormal results silently become 0 and correctly rounded casts break.

:func:`exact_fp` guards a computation: it probes once on entry to the *outermost* guarded
call and once on its successful exit (so a user callback that enables FTZ mid-way is still
caught), and not at all in nested calls. Nesting is tracked with a ``ContextVar``; the probe
checks the floating-point state of the *calling thread only*, matching FTZ/DAZ, which are
per-thread CPU flags (a worker thread that set them elsewhere is not detected).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from arah.errors import UnsupportedPlatformError

__all__ = ["check_gradual_underflow", "exact_fp", "gradual_underflow"]

_DEPTH: ContextVar[int] = ContextVar("arah_exact_fp_depth", default=0)


def gradual_underflow() -> bool:
    """True if float32 and float64 subnormal products survive on this thread."""
    f32 = (torch.tensor([2.0**-140], dtype=torch.float32, device="cpu") * 1.5).item() != 0
    f64 = (torch.tensor([2.0**-1060], dtype=torch.float64, device="cpu") * 1.5).item() != 0
    return bool(f32 and f64)


def check_gradual_underflow() -> None:
    """Raise :class:`~arah.errors.UnsupportedPlatformError` if subnormals are flushed."""
    if not gradual_underflow():
        raise UnsupportedPlatformError(
            "subnormal floats are flushed to zero on this thread, so arah cannot compute "
            "exact values; call torch.set_flush_denormal(False). If you did not enable it, a "
            "third-party extension built with -Ofast/-ffast-math may have set the FTZ/DAZ "
            "flags when it was imported, or a weight function enabled it"
        )


@contextmanager
def exact_fp() -> Iterator[None]:
    """Guard an exact computation (probe on outermost entry and on its successful exit)."""
    depth = _DEPTH.get()
    if depth == 0:
        check_gradual_underflow()
    token = _DEPTH.set(depth + 1)
    try:
        yield
    finally:
        _DEPTH.reset(token)
    if depth == 0:
        check_gradual_underflow()
