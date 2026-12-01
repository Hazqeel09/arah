"""Overhead of :func:`arah.reach.trace_reach` (CPU).

Run: ``python benchmarks/reach_overhead.py``. For models of 50 ``Linear`` layers (100
parameter tensors) and of 150 (300 tensors), prints the median time of a plain forward, a
trace without ablation and a full trace with ablation, plus how many full digest passes
over the snapshot one call makes (the snapshot itself is one more) and how many
per-tensor digests it computes.
"""

from __future__ import annotations

import statistics
import sys
import time
from collections.abc import Callable

import torch
from torch import nn

import arah.reach as reach
from arah.reach import trace_reach

_COUNTS = {"full": 0, "digest": 0}


def _install_counters() -> None:
    full, dig = reach._Watch.full_check, reach.digest

    def counting_full(self: reach._Watch, where: str) -> None:
        _COUNTS["full"] += 1
        full(self, where)

    def counting_digest(t: torch.Tensor) -> str:
        _COUNTS["digest"] += 1
        return dig(t)

    reach._Watch.full_check = counting_full  # type: ignore[method-assign]
    reach.digest = counting_digest


def _median(f: Callable[[], object], n: int) -> float:
    f()
    times = []
    for _ in range(n):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def _counted(f: Callable[[], object]) -> str:
    _COUNTS.update(full=0, digest=0)
    f()
    return f"full passes={_COUNTS['full']} digests={_COUNTS['digest']}"


def bench(layers: int, width: int, batch: int, *, ablate_runs: int) -> str:
    """One block of results for ``layers`` ``Linear(width, width)`` layers."""
    m = nn.Sequential(*[nn.Linear(width, width) for _ in range(layers)]).eval()
    x = torch.randn(batch, width)

    def run() -> torch.Tensor:
        return m(x)

    def traced() -> object:
        return trace_reach(m, run, ablate=False, max_ablations=0)

    def ablated() -> object:
        return trace_reach(m, run, max_ablations=4 * layers + 4)

    with torch.no_grad():
        plain = _median(run, 200)
        t_trace = _median(traced, 30)
        t_ablate = _median(ablated, ablate_runs)
        c_trace, c_ablate = _counted(traced), _counted(ablated)
    return (
        f"{layers}xLinear({width},{width}) tensors={2 * layers}: plain={plain * 1e6:.0f}us\n"
        f"  trace   {t_trace * 1e3:8.2f}ms ({t_trace / plain:5.1f}x)  {c_trace}\n"
        f"  ablate  {t_ablate * 1e3:8.1f}ms ({t_ablate / plain:5.0f}x)  {c_ablate}"
    )


def sandwich_overhead(layers: int = 150, width: int = 16, runs: int = 3) -> str:
    """Full ablation of ``2 * layers`` groups with the baseline re-run every 16 ablation
    forwards, against re-running it only once at the end."""
    m = nn.Sequential(*[nn.Linear(width, width) for _ in range(layers)]).eval()
    x = torch.randn(8, width)

    def run() -> torch.Tensor:
        return m(x)

    def with_every(k: int) -> float:
        return _median(
            lambda: trace_reach(m, run, max_ablations=4 * layers + 4, sandwich_every=k), runs
        )

    with torch.no_grad():
        t16, t_end = with_every(16), with_every(10**9)
    return (
        f"sandwich on {2 * layers} groups: every 16 = {t16 * 1e3:.0f}ms, end only = "
        f"{t_end * 1e3:.0f}ms, overhead {100 * (t16 / t_end - 1):+.1f}%"
    )


def container_overhead(items: int = 90_000, runs: int = 5) -> str:
    """A model holding a plain list of ``items`` ints, traced with ablation, against the
    same model without it."""

    class Holder(nn.Module):
        def __init__(self, n: int) -> None:
            super().__init__()
            self.lin = nn.Linear(2, 2)
            self.big = list(range(n))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    x = torch.ones(1, 2)
    times = []
    for n in (items, 0):
        m = Holder(n).eval()
        times.append(_median(lambda m=m: trace_reach(m, lambda: m(x), max_ablations=8), runs))
    return (
        f"{items}-item list: trace_reach {times[0] * 1e3:.0f}ms against {times[1] * 1e3:.0f}ms "
        "without it (one deep freeze at the snapshot, an identity scan per forward)"
    )


def large_sample_overhead(n: int = 50, mib: int = 64) -> str:
    """Per-ablation cost of re-hashing ``_LARGE_SAMPLE`` large tensors, on ``n`` buffers of
    ``mib`` MiB each (snapshot copies off, so they are digested). Needs about ``n * mib``
    MiB of memory."""
    m = nn.Module()
    m.lin = nn.Linear(4, 4)
    for i in range(n):
        m.register_buffer(f"big{i}", torch.randn(mib * (1 << 20) // 4))
    x = torch.randn(2, 4)

    def run() -> torch.Tensor:
        return m.lin(x)

    checks: list[float] = []
    real = reach._Watch.ablation_check

    def timed(self: reach._Watch, where: str, ablated: object, seed: str) -> None:
        start = time.perf_counter()
        real(self, where, ablated, seed)  # type: ignore[arg-type]
        checks.append(time.perf_counter() - start)

    reach._Watch.ablation_check = timed  # type: ignore[method-assign]
    try:
        start = time.perf_counter()
        rep = trace_reach(
            m, run, max_ablations=20, groups=["lin.weight", "lin.bias"], snapshot_bytes=0
        )
        total = time.perf_counter() - start
    finally:
        reach._Watch.ablation_check = real  # type: ignore[method-assign]
    fwd = _median(run, 50)
    per = statistics.median(checks)
    return (
        f"{n} x {mib} MiB large tensors: trace_reach {total:.1f}s, {len(checks)} ablation "
        f"checks, each {per * 1e3:.0f}ms (sample of {rep.large_sample}) against a "
        f"{fwd * 1e6:.0f}us forward"
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    _install_counters()
    print(bench(50, 1, 8, ablate_runs=5))
    print(bench(50, 16, 8, ablate_runs=5))
    print(bench(150, 16, 8, ablate_runs=3))
    print(sandwich_overhead())
    print(container_overhead())
    if "--large" in sys.argv:
        print(large_sample_overhead())
