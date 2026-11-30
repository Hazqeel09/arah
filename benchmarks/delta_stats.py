"""Throughput of :func:`arah.edit.stats.delta_stats` (CPU, and CUDA when available).

Run: ``python benchmarks/delta_stats.py [case ...]``. Cases (all by default):

* ``f32``: a pair of 1e8-element float32 tensors with a sparse edit;
* ``c128``: 1e7 complex128 values and the same values rotated in phase (every element
  changes, so the exact complex max does real work);
* ``i64``: a pair of 1e8-element int64 tensors with a sparse edit;
* ``commit``: one commit of 80,000 small tensors (64 float32 elements each):
  :func:`delta_stats` per tensor, :func:`modified_change`, then :func:`build_changes`;
* ``cuda``: the ``f32`` and ``c128`` cases with both tensors on the GPU.

Prints the best of three wall-clock times per case, in seconds.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable

import torch

from arah._fpenv import exact_fp
from arah.edit.stats import build_changes, delta_stats, modified_change

_NO_OVERLAYS = {"kept": 0, "added": 0, "removed": 0}


def _best(fn: Callable[[], object], repeat: int = 3) -> float:
    best = math.inf
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def _f32(device: str = "cpu") -> Callable[[], object]:
    g = torch.Generator().manual_seed(0)
    old = torch.randn(100_000_000, generator=g)
    new = old.clone()
    new[::1_000_003] += 3.0
    old, new = old.to(device), new.to(device)
    return lambda: delta_stats(old, new)


def _c128(device: str = "cpu") -> Callable[[], object]:
    g = torch.Generator().manual_seed(1)
    n = 10_000_000
    phase = torch.rand(n, generator=g, dtype=torch.float64) * 2 * math.pi
    old = torch.polar(torch.ones(n, dtype=torch.float64), phase)
    new = old * torch.tensor(complex(math.cos(0.3), math.sin(0.3)), dtype=torch.complex128)
    old, new = old.to(device), new.to(device)
    return lambda: delta_stats(old, new)


def _i64() -> Callable[[], object]:
    g = torch.Generator().manual_seed(2)
    old = torch.randint(-(2**62), 2**62, (100_000_000,), generator=g, dtype=torch.int64)
    new = old.clone()
    new[::1_000_003] += 12345
    return lambda: delta_stats(old, new)


def _commit() -> Callable[[], object]:
    g = torch.Generator().manual_seed(3)
    pairs = []
    for _ in range(80_000):
        old = torch.randn(64, generator=g)
        new = old.clone()
        new[5] += 1.0
        pairs.append((old, new))

    def run() -> object:
        with exact_fp(user_code=False):
            changes = {
                f"model.layers.{i}.weight": modified_change(
                    delta_stats(o, n), alarm=False, overlays=_NO_OVERLAYS
                )
                for i, (o, n) in enumerate(pairs)
            }
            return build_changes(changes)

    return run


def main(argv: list[str]) -> None:
    cases: dict[str, Callable[[], Callable[[], object]]] = {
        "f32": _f32,
        "c128": _c128,
        "i64": _i64,
        "commit": _commit,
    }
    if torch.cuda.is_available():
        cases["cuda_f32"] = lambda: _f32("cuda")
        cases["cuda_c128"] = lambda: _c128("cuda")
    chosen = argv or list(cases)
    for name in chosen:
        names = [n for n in cases if n.startswith("cuda_")] if name == "cuda" else [name]
        for n in names:
            run = cases[n]()
            print(f"{n:10s} {_best(run):8.3f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
