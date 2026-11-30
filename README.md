<p align="center">
  <img src="assets/brand/arah-social.png" alt="arah: Create AI with LLMs. Zero training needed. A PyTorch toolkit for writing and editing model weights, line by line." width="100%">
</p>

# Arah

**Arah is a layer on PyTorch for building and editing models by writing their weights.** An LLM, a
person or a mathematical derivation decides what each weight is and why, instead of a training loop.

PyTorch made *training* a solved engineering problem. Arah aims to do the same for weights that are
*written*: every weight is reproducible, its origin can be traced, and every claim about it has to
be backed by evidence. A training loop fits weights to data. Arah's loop is
**inspect → propose an edit (with a reason) → check → evaluate against controls → commit or reject.**

> **Status: early, in active development.** Phase 1 (the core) is partly done; see
> [what works today](#what-works-today) and the [roadmap](docs/roadmap.md). APIs will change. Not yet on PyPI.

## Why

LLMs can now read and write neural-network weights directly ("weight-space programming"). Doing that
by hand keeps producing the same failures:

- docstrings that claim exactness the code doesn't deliver;
- constants with no recorded reason;
- `load_state_dict(strict=False)` silently skipping weights;
- "zero training" stated rather than measured;
- edits that, under controls, turn out no better than random noise.

Arah makes the correct path the easy one.

## What works today

```python
import torch
from arah.recipe import Overlay, Recipe, block, eye, full
from arah.region import Region
from arah.tensor_id import digest

# A 6x6 weight: identity on the first 4 features, a written 2x2 block for the rest.
w = Recipe.of(
    block([[eye(4), 0], [0, 0.5 * eye(2)]]),
    why="pass features 0-3 through; damp features 4-5 by half",
    author="you",
    dtype=torch.float32,
)

# An authored edit to one region, with its own reason.
w = w.with_overlay(
    Overlay(
        region=Region.parse((slice(4, 6), slice(0, 2)), (6, 6)),
        construction=full(0.25, (2, 2)),
        why="let features 4-5 read a quarter of features 0-1",
        author="claude",
    )
)

t = w.materialize()  # float64 evaluation, one correctly rounded cast
w.blame((5, 0)).why  # -> "let features 4-5 read a quarter of features 0-1"
digest(t) == digest(
    Recipe.from_json(w.to_json()).materialize()
)  # -> True: rebuilds bit-identically
```

- **Weights are recipes.** Each weight is built from small, readable constructions: `eye`, `one_hot`, `permutation`, `diag`, `block`, `kron`, `givens`, `dft`, `literal`, `full`, arithmetic, plus `imported` tensors pinned by hash and `@weight_function` user code. Write structured statements, not thousand-number dumps.
- **Edits are recorded.** Each edit is an overlay on an exact region with a reason and an author. `blame` tells you who set any element and why; dead edits (fully overwritten by later ones) are detected.
- **Rebuilds are bit-identical on any machine.**
  - Constructions evaluate in float64 using exact operations.
  - Sine and cosine are **correctly rounded** in pure Python. NumPy and PyTorch results vary by CPU.
  - Casts to fp16, bf16 and fp8 are **correctly rounded**: PyTorch's own cast rounds twice through float32, so Arah uses round-to-odd.
  - NaN bits are pinned for every dtype and device.
  - Silent overflow, flush-to-zero and inexact integer casts are refused, not hidden.
- **Content digests** cover dtype, shape and byte order, are streamed in 16 MiB chunks, and are bounded in memory.
- **Strict canonical JSON** stores every float exactly. Loading never imports or runs code named in a file.
- **Claims follow a status ladder** taken from mathematical practice: `speculative`, `heuristic`, `checked`, `formal`, `withdrawn`. `checked` and `formal` can only be granted by verifiers, never self-declared, and are re-verified when loaded.

## What's next

`arah.Module` (recipe-bound `nn.Parameter`s, audit, hidden-training detection), self-verifying
checkpoints, then:

- edit transactions and history;
- contracts with independent, falsifiable oracles;
- honest evaluation (matched controls, anytime-valid commit gates, holdout guard);
- theorem links to Lean;
- inheriting knowledge from pretrained donor models by reasoning rather than training;
- cross-model transfer that can be folded into the weights exactly.

The full plan, with the research behind each item, is in [`docs/roadmap.md`](docs/roadmap.md).

## Development

```sh
uv sync
uv run pytest            # 547 tests: property-based, shuffled order, CUDA tests when available
uv run ruff check . && uv run ruff format --check . && uv run mypy src
```

Python ≥ 3.12, PyTorch ≥ 2.9. Runtime dependencies: `torch`, `numpy`, `safetensors`.

## Prior work

Networks writing other networks' weights go back to Schmidhuber's 1991 fast weight programmers.
Programs have been compiled into weights by Tracr and ALTA, and LLMs have recently been shown to edit
weights directly. Arah does not claim the idea. Its contribution is the **accountability layer**:
provenance, evidence-gated claims, exact reproducibility and honest evaluation. See the roadmap for
citations.

## License

[MIT](LICENSE)
