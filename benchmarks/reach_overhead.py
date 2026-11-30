"""Overhead of :func:`arah.reach.trace_reach` (CPU).

Run: ``python benchmarks/reach_overhead.py``. For models of 50 ``Linear`` layers (100
parameter tensors) and of 150 (300 tensors), prints the median time of a plain forward, a
trace without ablation and a full trace with ablation, plus how many full digest passes
over the snapshot one call makes (the snapshot itself is one more) and how many
per-tensor digests it computes.
"""

from __future__ import annotations

import statistics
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


if __name__ == "__main__":
    torch.manual_seed(0)
    _install_counters()
    print(bench(50, 1, 8, ablate_runs=5))
    print(bench(50, 16, 8, ablate_runs=5))
    print(bench(150, 16, 8, ablate_runs=3))
    print(sandwich_overhead())
