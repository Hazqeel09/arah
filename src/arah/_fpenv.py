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

**Matrix products.** The same class of hazard hides in BLAS: a GEMM whose precision is set
by the environment rather than by the code. arah records the results of exactly one kind of
matrix product, float64 GEMMs on integers (:func:`arah._exact.matmul_exact`), which are
exact only if the DGEMM is a true IEEE float64 GEMM. cuBLAS 13 can silently replace DGEMM by
a fixed-point emulation (``CUBLAS_EMULATE_DOUBLE_PRECISION``, ``CUBLAS_EMULATION_STRATEGY``,
``CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT``), which loses low-order bits without any
error. :func:`dgemm` therefore runs :func:`check_dgemm` first: on CUDA it refuses at once
if any such variable is set (a fast path only), and on every device it runs a self-check of
exact integer products once per (process, device), cached, which stays authoritative
because future libraries may add new switches. Lower-precision GEMMs (TF32, reduced
precision reductions) do not affect float64; :func:`check_low_precision_matmul` refuses
them for float32/16 products whose results would be recorded.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from arah.errors import UnsupportedPlatformError

__all__ = [
    "DGEMM_EMULATION_ENV_PREFIXES",
    "POOL_PROBE_PER_THREAD",
    "check_dgemm",
    "check_gradual_underflow",
    "check_low_precision_matmul",
    "dgemm",
    "exact_fp",
    "gradual_underflow",
]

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


# --------------------------------------------------------------------------------------
# Matrix products

DGEMM_EMULATION_ENV_PREFIXES = ("CUBLAS_EMULATE_", "CUBLAS_EMULATION_", "CUBLAS_FIXEDPOINT_")
"""Environment variable prefixes that switch cuBLAS float64 GEMMs to an emulation."""

_DGEMM_HINT = (
    "unset CUBLAS_EMULATE_DOUBLE_PRECISION, CUBLAS_EMULATION_STRATEGY, "
    "CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT and any other CUBLAS_EMULATE_*, "
    "CUBLAS_EMULATION_* or CUBLAS_FIXEDPOINT_* variable, then restart the process (cuBLAS "
    "reads them when it starts); on CPU, use a BLAS whose float64 GEMM is IEEE (no reduced "
    "precision mode)"
)

DGEMM_PROBE_TILE = (512, 1024, 512)
"""(rows, inner, columns) of the production-shape probe: the tile shape of
:func:`arah._exact.matmul_exact`, so an emulation that a library enables only for larger
shapes is still caught at the shape arah uses."""

_DGEMM_OK: set[tuple[int, str]] = set()  # (pid, device) pairs whose self-check passed


def _raw_dgemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The float64 GEMM under test (a separate function so tests can replace it)."""
    return a @ b


def _device_key(device: torch.device | str) -> tuple[int, str]:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return os.getpid(), str(dev)


def _refuse_emulation_env() -> None:
    names = sorted(k for k in os.environ if k.startswith(DGEMM_EMULATION_ENV_PREFIXES))
    if names:
        raise UnsupportedPlatformError(
            f"cuBLAS float64 GEMM emulation may be enabled ({', '.join(names)} set), so float64 "
            "matrix products are not exact",
            code="fp.dgemm_emulation",
            hint=_DGEMM_HINT,
        )


def _dgemm_cases() -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """(a, b, exact a @ b) on CPU; every product and partial sum is an integer below 2**53,
    so an IEEE DGEMM computes each exactly, in any order, with or without FMA."""
    f64 = torch.float64
    cases = [
        # 53 bits: (2**52 + 1) + 1 - 2**52 needs every significand bit
        (torch.tensor([[2.0**52 + 1, 1.0, -(2.0**52)]], dtype=f64), torch.ones(3, 1, dtype=f64)),
        # mixed magnitudes: 2**52 + 21 - 2**52 + 55
        (
            torch.tensor([[2.0**30, 3.0, -(2.0**30), 5.0]], dtype=f64),
            torch.tensor([[2.0**22], [7.0], [2.0**22], [11.0]], dtype=f64),
        ),
    ]
    k, lim = 1 << 13, (1 << 20) - 1  # the largest slice arah's exact matmul uses
    gen = torch.Generator().manual_seed(20261130)
    x = torch.randint(-lim, lim + 1, (8, k), generator=gen, dtype=torch.int64)
    y = torch.randint(-lim, lim + 1, (k, 8), generator=gen, dtype=torch.int64)
    x[0], y[:, 0] = lim, lim  # one entry at the bound: 2**13 (2**20 - 1)**2 < 2**53
    x[1], y[:, 1] = lim, -lim
    out = [(a, b, a @ b) for a, b in cases]
    out.append((x.to(f64), y.to(f64), (x @ y).to(f64)))  # int64 matmul: exact
    # production tile shape, every entry needing all 53 bits: 2**52 (from 2**26 * 2**26),
    # plus an odd unit term, plus limb products summing below 2**50 in magnitude; every
    # partial sum, in any order, stays below 2**52 + 2**50 + 1 < 2**53
    rows, inner, cols = DGEMM_PROBE_TILE
    x = torch.randint(-lim, lim + 1, (rows, inner), generator=gen, dtype=torch.int64)
    y = torch.randint(-lim, lim + 1, (inner, cols), generator=gen, dtype=torch.int64)
    x[:, 0], y[0, :] = 1 << 26, 1 << 26
    x[:, 1] = 1
    y[1, :] = torch.randint(0, 2, (cols,), generator=gen, dtype=torch.int64) * 2 - 1
    x[:, 2:4], y[2:4, :] = 0, 0  # keep the random part's sum below 2**50
    out.append((x.to(f64), y.to(f64), (x @ y).to(f64)))
    return out


def check_dgemm(device: torch.device | str) -> None:
    """Raise :class:`~arah.errors.UnsupportedPlatformError` unless float64 GEMMs on
    ``device`` are exact on integer data (``fp.dgemm_emulation``, ``fp.dgemm_not_ieee``).

    The self-check runs once per (process, device) and is cached when it passes; the CUDA
    environment fast path is checked on every call.
    """
    dev = torch.device(device)
    if dev.type == "cuda":
        _refuse_emulation_env()
    key = _device_key(dev)
    if key in _DGEMM_OK:
        return
    for a, b, want in _dgemm_cases():
        got = _raw_dgemm(a.to(dev), b.to(dev)).cpu()
        if not torch.equal(got, want):
            worst = float((got - want).abs().max())
            raise UnsupportedPlatformError(
                f"float64 matrix products on {key[1]} are not IEEE-exact (an integer GEMM that "
                f"must be exact is off by up to {worst!r}), so arah cannot compute exact "
                "products",
                code="fp.dgemm_not_ieee",
                hint=_DGEMM_HINT,
            )
    _DGEMM_OK.add(key)


def dgemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` for float64 matrices on one device, after :func:`check_dgemm`."""
    check_dgemm(a.device)
    return _raw_dgemm(a, b)


def check_low_precision_matmul(dtype: torch.dtype) -> None:
    """Refuse (``fp.low_precision_matmul``) if torch is set to compute ``dtype`` matrix
    products or convolutions in lower precision: TF32 for float32
    (``torch.backends.cuda.matmul.allow_tf32``, ``torch.backends.cudnn.allow_tf32``,
    ``torch.set_float32_matmul_precision`` other than ``"highest"``), or reduced-precision
    reductions for float16/bfloat16. Call it before a product whose result is recorded:
    the LowRank and other format evaluations of the donor compiler (Task 9) when they do
    not go through :func:`arah._exact.matmul_exact`, and every recorded float32
    convolution (``torch.backends.cudnn.allow_tf32`` defaults to True, so such code must
    turn it off first). float64 is unaffected by these flags (see :func:`check_dgemm`).
    """
    flags: list[str] = []
    if dtype == torch.float32:
        if torch.backends.cuda.matmul.allow_tf32:
            flags.append("torch.backends.cuda.matmul.allow_tf32")
        if torch.backends.cudnn.allow_tf32:
            flags.append("torch.backends.cudnn.allow_tf32")
        if torch.get_float32_matmul_precision() != "highest":
            flags.append(f"float32 matmul precision {torch.get_float32_matmul_precision()!r}")
    elif dtype in (torch.float16, torch.bfloat16):
        name = "fp16" if dtype == torch.float16 else "bf16"
        attr = f"allow_{name}_reduced_precision_reduction"
        if getattr(torch.backends.cuda.matmul, attr):
            flags.append(f"torch.backends.cuda.matmul.{attr}")
    if flags:
        raise UnsupportedPlatformError(
            f"{dtype} matrix products are set to lower precision ({', '.join(flags)}), so a "
            "recorded product would depend on that setting",
            code="fp.low_precision_matmul",
            hint="around the computation set torch.backends.cuda.matmul.allow_tf32 = False, "
            "torch.backends.cudnn.allow_tf32 = False, "
            "torch.set_float32_matmul_precision('highest'), "
            "torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False and "
            "torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False",
        )
