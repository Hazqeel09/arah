"""Overhead of :func:`arah.reach.trace_reach` on models with 100 parameter tensors (CPU).

Run: ``python benchmarks/reach_overhead.py``. Prints the median time of a plain forward,
a trace without ablation, and a full trace with ablation, for three widths.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable

import torch
from torch import nn

from arah.reach import trace_reach


def _median(f: Callable[[], object], n: int) -> float:
    f()
    times = []
    for _ in range(n):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def bench(width: int, batch: int) -> str:
    """One line of results for 50 ``Linear(width, width)`` layers (100 tensors)."""
    m = nn.Sequential(*[nn.Linear(width, width) for _ in range(50)])
    x = torch.randn(batch, width)

    def run() -> torch.Tensor:
        return m(x)

    with torch.no_grad():
        plain = _median(run, 200)
        traced = _median(lambda: trace_reach(m, run, ablate=False, max_ablations=0), 30)
        ablated = _median(lambda: trace_reach(m, run, max_ablations=400), 5)
    elements = sum(p.numel() for p in m.parameters())
    return (
        f"50xLinear({width},{width}) tensors=100 elements={elements}: plain={plain * 1e6:.0f}us "
        f"trace={traced * 1e3:.2f}ms ({traced / plain:.1f}x) "
        f"ablate={ablated * 1e3:.0f}ms ({ablated / plain:.0f}x)"
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    for width, batch in ((1, 8), (16, 8), (256, 64)):
        print(bench(width, batch))
