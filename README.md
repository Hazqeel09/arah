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

> **Status: early, in active development.** Phase 1 (the core) is done and later phases are planned; see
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

A weight is a recipe with a reason. Write it, materialize it, ask who set an element, audit it:

```python
import torch
import arah
from arah.recipe import eye, full

edit = arah.Overlay(
    arah.Region.parse((0, slice(1, 2)), (3, 3)), full(0.5, (1, 1)), "read feature 1", "you"
)
r = arah.Recipe.of(
    eye(3), why="pass features through", author="you", dtype=torch.float32
).with_overlay(edit)
net = arah.Module()
net.w = arah.weight(r, why=r.why, author=r.author)  # declared on the module: now a tracked weight
assert arah.records(net)["w"].recipe.blame((0, 1)).why == "read feature 1"  # who set it, and why
assert net.w[0, 1] == 0.5 and arah.audit(net).ok
```


The full workflow, with a two-layer network that computes XOR, written by hand and carrying its reasons.
A checkpoint is a directory (a manifest plus a weights file), so `save` writes `xor.arah/`:

```python
import torch
from torch import nn

import arah
from arah import Basis, audit, author, drift, load, save, verify, weight
from arah.recipe import full, literal, zeros

DERIVATION = "XOR(a, b) = (a + b) - 2 * relu(a + b - 1) on {0, 1}"


class Xor(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(2, 2)
        self.out = nn.Linear(2, 1)
        author(
            self,
            {
                "hidden.weight": weight(
                    full(1.0, (2, 2)),
                    why="both hidden units read a + b",
                    author="you",
                    basis=Basis.derived,
                    derivation=DERIVATION,
                ),
                "hidden.bias": weight(
                    literal([0.0, -1.0]),
                    why="unit 2 fires only when both inputs are 1",
                    author="you",
                    basis=Basis.derived,
                    derivation=DERIVATION,
                ),
                "out.weight": weight(
                    literal([[1.0, -2.0]]),
                    why="sum minus twice the both-on detector",
                    author="you",
                    basis=Basis.derived,
                    derivation=DERIVATION,
                ),
                "out.bias": weight(zeros(), why="no offset", author="you", shape=(1,)),
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.hidden(x)))


model = Xor()
x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
assert model(x).flatten().tolist() == [0.0, 1.0, 1.0, 0.0]  # exact, no training
assert audit(model).ok

save(model, "xor.arah", overwrite=True)  # a directory; refuses if any weight drifted
fresh = Xor()
load(fresh, "xor.arah")  # strict: schema, recipes and digests must all match
assert verify(fresh).ok  # rebuilds every recipe and compares with the live tensors

model.out.weight.data += 1  # any hidden edit, training included, is detected
assert drift(model) == ["out.weight"]
```

Edits to one region carry their own reason, and `blame` says who set any element:

```python
import torch

from arah import Overlay, Recipe, Region, digest
from arah.recipe import eye, full

w = Recipe.of(eye(4), why="start from identity", author="you", dtype=torch.float32)
w = w.with_overlay(
    Overlay(
        region=Region.parse((slice(2, 4), slice(0, 2)), (4, 4)),
        construction=full(0.25, (2, 2)),
        why="let features 2-3 read a quarter of features 0-1",
        author="claude",
    )
)
assert w.blame((3, 0)).why == "let features 2-3 read a quarter of features 0-1"
assert digest(w.materialize()) == digest(type(w).from_json(w.to_json()).materialize())
```

- **Weights are recipes.** Each weight is built from small, readable constructions: `eye`, `one_hot`, `permutation`, `diag`, `block`, `kron`, `givens`, `dft`, `literal`, `full`, arithmetic, plus `imported` tensors pinned by hash and `@weight_function` user code. Write structured statements, not thousand-number dumps.
- **Every weight has a basis**: `published_constant` (needs a citation), `derived` (needs a derivation) or `author_choice` (the default). `audit` counts them, lists the author choices, and flags state that affects `forward` but escapes checkpoints.
- **Edits are recorded.** Each edit is an overlay on an exact region with a reason and an author. `blame` tells you who set any element; dead edits (fully overwritten by later ones) are detected.
- **Rebuilds are bit-identical on any machine.**
  - Constructions evaluate in float64 using exact operations.
  - Sine and cosine are **correctly rounded** in pure Python. NumPy and PyTorch results vary by CPU.
  - Casts to fp16, bf16 and fp8 are **correctly rounded**: PyTorch's own cast rounds twice through float32, so Arah uses round-to-odd.
  - NaN bits are pinned for every dtype and device.
  - Silent overflow, flush-to-zero and inexact integer casts are refused, not hidden.
- **Checkpoints are self-verifying.** `save` refuses a drifted model, `load` is strict, `verify` rebuilds every recipe. Content digests cover dtype, shape and byte order and are streamed in 16 MiB chunks.
- **Strict canonical JSON** stores every float exactly. Loading never imports or runs code named in a file.
- **Claims follow a status ladder** taken from mathematical practice: `speculative`, `heuristic`, `checked`, `formal`, `withdrawn`. `checked` and `formal` can only be granted by verifiers, never self-declared, and are re-verified when loaded.

## What arah does not claim

- Rebuild determinism covers the weights, not forward kernels: the same weights can give different outputs on different hardware or library versions.
- Recipes with user code or transcendental constructions are flagged as not portable.
- The holdout guard planned for a later phase is bookkeeping, not security.

## What's next

Phases 2 to 4 are planned, not built:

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
uv run pytest            # property-based, shuffled order, CUDA tests when available
uv run ruff check . && uv run ruff format --check . && uv run mypy src
uv run pytest tests/test_e2e.py tests/test_readme.py   # the end-to-end and README checks alone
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
