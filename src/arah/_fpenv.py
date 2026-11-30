"""Floating-point environment probe: refuse to compute when subnormals are flushed to zero.

arah's values are exact only under IEEE 754 gradual underflow. With flush-to-zero /
denormals-are-zero enabled (``torch.set_flush_denormal(True)``, or a third-party extension
compiled with ``-Ofast``/``-ffast-math`` that sets the FTZ/DAZ bits when it loads), float32
and float64 subnormal results silently become 0 and correctly rounded casts break.

The probe checks the floating-point control state of the *calling thread only*: FTZ/DAZ
are per-thread CPU flags, so a worker thread that set them elsewhere is not detected.
"""

from __future__ import annotations

import torch

from arah.errors import UnsupportedPlatformError

__all__ = ["check_gradual_underflow", "gradual_underflow"]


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
            "flags when it was imported"
        )
