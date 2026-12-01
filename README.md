<p align="center">
  <img src="https://raw.githubusercontent.com/Hazqeel09/arah/main/assets/brand/arah-social.png" alt="arah: Create AI with LLMs. Zero training needed. A PyTorch toolkit for writing and editing model weights, line by line." width="100%">
</p>

# Arah

**Arah is a layer on PyTorch for building and editing models by writing their weights.** An LLM, a
person or a mathematical derivation decides what each weight is and why, instead of a training loop.

PyTorch made *training* a solved engineering problem. Arah aims to do the same for weights that are
*written*: every weight is reproducible, its origin can be traced, and every claim about it has to
be backed by evidence. A training loop fits weights to data. Arah's loop is
**inspect → propose an edit (with a reason) → check → evaluate against controls → commit or reject.**

> **Status: early, in active development.** Phase 1 (the core), Phase 2a (edit history), INH 7a
> (the donor compiler), Phase 3 + CLAIM 1–5 (contracts, honest evaluation, and evidence-gated
> claims), and Phase 8 / 8b + CAP (located feedback, capacity diagnostics, and the authoring
> runner) are done; later phases are planned. See [what works today](#what-works-today)
> and the [roadmap](docs/roadmap.md). APIs will change. Not yet on PyPI.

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
import arah
from arah.recipe import eye, full

r = arah.Recipe.of(eye(3), why="pass features through", author="you").overlay(
    (0, slice(1, 2)), full(0.5), why="read feature 1", author="you"
)
net = arah.Module()
net.w = arah.weight(r)  # declared on the module: now a tracked weight
position, edit = arah.records(net)["w"].recipe.blame((0, 1))  # who set it, and why
assert edit.why == "read feature 1"
assert net.w[0, 1] == 0.5 and arah.audit(net).ok
```


The full workflow, with a two-layer network that computes XOR, written by hand and carrying its reasons.
A checkpoint is a directory (a manifest plus a weights file), so `save` writes `xor.arah/`:

```python
import torch
from torch import nn

import arah
from arah import Basis, Recipe, audit, author, drift, load, save, verify, weight
from arah.recipe import full, literal, zeros

DERIVATION = "XOR(a, b) = (a + b) - 2 * relu(a + b - 1) on {0, 1}"
BIAS = Recipe.of(zeros(), why="units start at zero", author="you", shape=(2,)).overlay(
    1, full(-1.0), why="unit 2 fires only when both inputs are 1", author="you"
)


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
                "hidden.bias": weight(BIAS, basis=Basis.derived, derivation=DERIVATION),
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

Edits to one region carry their own reason and operation (`set`, `add` or `mul`), and `blame`
says which edit last touched any element:

```python
from arah import Recipe, digest
from arah.recipe import eye, full

w = Recipe.of(eye(4), why="start from identity", author="you")
w = w.overlay(
    (slice(2, 4), slice(0, 2)),
    full(0.25),
    why="let features 2-3 read a quarter of features 0-1",
    author="claude",
)
w = w.overlay((3, 3), full(0.5), op="mul", why="halve feature 3's self-connection", author="claude")
position, edit = w.blame((3, 0))
assert (position, edit.author) == (0, "claude")
assert [p for p, _ in w.blame_chain((3, 3))] == [1]  # base value, then the mul edit
assert w.materialize()[3, 3] == 0.5
assert digest(w.materialize()) == digest(type(w).from_json(w.to_json()).materialize())
```

### History

Every edit can run as an atomic transaction backed by a content-addressed store under `.arah/`.
Failed checks or concurrent branch conflicts roll the live model back in place (keeping parameter
objects intact); history can be inspected from Python or the `arah` CLI (`arah log | show | diff |
blame | checkout | verify | fsck`):

```python
import arah
from arah.recipe import eye, full

net = arah.Module()
net.w = arah.weight(eye(3), why="start from identity", author="you")

with arah.Store.init(".") as store:
    arah.track(net, store)
    with net.edit("initial weights", author="you"):
        pass  # root commit records the full model state
    with net.edit("strengthen feature 1", author="you") as tx:
        tx.overlay("w", (0, 1), full(0.5), why="read feature 1")
    assert store.blame("w", (0, 1)).introduced_by == tx.commit_id
    arah.revert(net, tx.commit_id, "undo feature 1 tweak", author="you")
    assert net.w[0, 1] == 0.0 and store.fsck().ok
```

### Donor compiler

Pretrained third-party checkpoints can be opened lazily without executing pickle code, pinned by
content digest, inspected descriptively, streamed to safetensors, compressed into a certified
partition artifact, loaded into a meta-built runtime, checked for reach and training-free execution,
and committed to `.arah/`:

```python
import json
from pathlib import Path
import torch
from torch import nn

import arah
from arah.compress import (
    CompressionPlan,
    Int8Channel,
    Keep,
    build_runtime,
    certify,
    commit_compiled,
    read_compiled,
    verify_runtime_effective,
    write_compiled,
)


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 16)
        self.out = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.proj(x)))


torch.manual_seed(0)
src_ckpt = Path("donor.pt")
torch.save({"state_dict": TinyNet().state_dict()}, src_ckpt)

BUDGET = 16 * 1024 * 1024
with arah.donor.open(src_ckpt, digest=None, budget_bytes=BUDGET) as unpinned:
    pin = unpinned.pin()

with arah.donor.open(src_ckpt, digest=pin, budget_bytes=BUDGET, root="state_dict") as donor:
    summary = arah.donor.inspect(donor, seed=0)
    assert summary.forward_passes_used == 0 and "descriptive" in summary.labels

    st_path = arah.donor.convert(donor, Path("donor.safetensors"), to="safetensors")
    sidecar = json.loads(st_path.with_suffix(".arah-convert.json").read_text())

with arah.donor.open(st_path, digest=sidecar["dest_sha256"], budget_bytes=BUDGET) as st_donor:
    plan = CompressionPlan(st_donor).dedup_exact()
    plan.assign("proj.weight", Int8Channel(compute_dtype="float32"), why="quantize hidden layer")
    plan.assign(
        lambda _n, _i: True,
        Keep(),
        why="keep remaining tensors exact",
        rule_text="remaining tensors",
    )
    cert, packed = certify(plan)
    assert cert.partition_exact and cert.unaccounted == ()

    write_compiled(plan, cert, Path("compiled.arah"), packed=packed)
    artifact = read_compiled(Path("compiled.arah"), verify="full")
    runtime = build_runtime(TinyNet, artifact, device="cpu")
    assert verify_runtime_effective(runtime, artifact)

    x = torch.randn(2, 16)
    verdict = arah.certify_training_free(lambda: runtime(x), model=runtime)
    reach = arah.trace_reach(runtime, lambda: runtime(x), max_ablations=32)
    assert verdict.verdict == "no-training-observed" and "proj.qweight" in reach.reached

    with arah.Store.init(".") as store:
        commit_id = commit_compiled(store, artifact, "compile donor", author="you")
        assert "inh.compile" in store.commit(commit_id).extensions and store.fsck().ok
```

### Evaluation & claims

Contracts verify exact or tolerance-bounded identities behind independent, falsifiable oracle
gates; edits are compared against matched random, inference-only, and mechanical controls under
anytime-valid e-processes; and `ReportGuard` renders every reported number directly from
verifier-sealed ledger records:

```python
import torch
from torch import nn

import arah
from arah.claim import LedgerRecord
from arah.eval import (
    IdentityContract,
    evaluate_edit_against_controls,
    run_oracle_gate,
)
from arah.recipe import literal, zeros


class DoubleFirst(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 1)
        arah.author(
            self,
            {
                "proj.weight": arah.weight(literal([[2.0, 0.0]]), why="double x[0]", author="you"),
                "proj.bias": arah.weight(zeros(), why="zero offset", author="you", shape=(1,)),
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


model = DoubleFirst()
xs = [torch.tensor([[1.0, 3.0]]), torch.tensor([[-2.5, 4.0]])]


def ref(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * x[:, :1]


verdict = arah.check_contract(model, IdentityContract("double_x0", reference=ref, exact=True), xs)
gate = run_oracle_gate(model, lambda x, y: bool(torch.allclose(y, ref(x))), xs[0], seed=0)
claim = arah.verify_contract_claim(
    "proj doubles x[0] exactly", arah.Exactness.exact, verdict, oracle_gate=gate
)
assert claim.status is arah.Status.checked

base = [0.50] * 32
edited = [0.80] * 32
ctrl = evaluate_edit_against_controls(
    baseline_scores=base,
    edit_scores=edited,
    matched_control_scores={"matched_random": [0.51] * 32},
    inference_only_scores=[0.55] * 32,
    mechanical_edit_scores=[0.52] * 32,
)
assert ctrl.beats_all_controls

rec = LedgerRecord.from_verified_claim(
    "double_eval",
    claim,
    values={"gain": round(ctrl.mean_gain_over_baseline, 2)},
    exposure_label="fresh-to-author",
    artifact_digest=arah.digest(model.proj.weight.detach()),
)
report = arah.ReportGuard([rec]).render(
    "Verified gain {{record:double_eval.gain}} over matched controls on fresh-to-author items.",
    declared_claims=("double_eval",),
)
assert "0.3" in report.text
```

### Located feedback & authoring loop

Instead of backpropagating gradients, Arah locates causal faults with forward-only ablation and
1-ULP stability probes, solves closed-form updates (Woodbury/PRESS ridge, AlphaEdit null-space
projection preserving anchor behavior, and exact dyadic-rational solves), previews edits
counterfactually, diagnoses capacity within a declared probe class, and gates commits in an
epoch-like `AuthoringRun` under matched controls and online `e-gai`:

```python
import torch
from torch import nn

import arah
from arah.recipe import literal
from arah.run import build_epoch_brief


class AnchorTaskHead(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(4, 2, bias=False)
        arah.author(
            self,
            {
                "head.weight": arah.weight(
                    literal([[2.0, -1.0, -1.5, 1.0], [-2.0, 1.0, 1.5, -1.0]]),
                    why="dims 0..1 preserve anchors; dims 2..3 carry a deliberate sign fault",
                    author="you",
                ),
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


w_true = torch.tensor([[2.0, -1.0, 2.0, -1.5], [-2.0, 1.0, -2.0, 1.5]])
torch.manual_seed(0)
x_prac = torch.cat([0.1 * torch.randn(48, 2), torch.randn(48, 2)], dim=1)
y_prac = x_prac @ w_true.T
x_anchor = torch.cat([torch.randn(16, 2), torch.zeros(16, 2)], dim=1)
y_anchor = x_anchor @ w_true.T

net = AnchorTaskHead()
loc = arah.locate_causal_regions(net, lambda m: ((m(x_prac) - y_prac) ** 2).mean(), seed=0)
ulp = arah.ulp_stability_spectrum(net, lambda m: m(x_prac), seed=0)
assert loc.causal_ranking[0] == "head.weight" and len(ulp.entries) == 1

# AlphaEdit null-space solve updates task dims 2..3 while leaving anchors (dims 0..1) untouched
nsf = arah.null_space_fit(x_prac.T, (y_prac - net(x_prac)).T, x_anchor.T, lam=10.0)
assert nsf.used_exact_null_projection and nsf.preserve_drift_fro < 1e-10

# Exact dyadic-rational ridge solve is bit-identical across runs
q_fit = arah.exact_rational_ridge_fit(x_prac[:12], y_prac[:12], lam=0.25)
assert torch.equal(
    q_fit.weights, arah.exact_rational_ridge_fit(x_prac[:12], y_prac[:12], lam=0.25).weights
)

# Counterfactual preview before touching weights + scoped capacity diagnosis
prev = arah.preview_edit(
    net,
    lambda m: -float(((m(x_prac) - y_prac) ** 2).mean()),
    "head.weight",
    nsf.delta_w.to(torch.float32),
    preserve_fn=lambda m: float(((m(x_anchor) - y_anchor) ** 2).mean()),
)
assert prev.predicted_gain > 5.0 and abs(prev.preservation_delta or 0.0) < 1e-6

diag = arah.diagnose_capacity(train_loss=0.01, val_loss=0.02, n_eff=48.0, dof_count=4.0)
assert diag.probe_class_scope == "linear-ridge-probe"

# Gate the edit in an epoch-like AuthoringRun with matched + WSP-12 controls and online e-gai
run = arah.AuthoringRun(arah.RunLimits(max_epochs=4, max_forward_passes=200), gate_threshold=0.75)
rec = run.record_epoch(
    edit_family="null_space_fit",
    practice_metric=1.0,
    baseline_gate_scores=[0.15] * 48,
    edit_gate_scores=[0.98] * 48,
    matched_control_scores={"matched_random": [0.20] * 48},
    inference_only_scores=[0.22] * 48,
    mechanical_edit_scores=[0.18] * 48,
    forward_passes=4,
)
brief = build_epoch_brief(run, capacity_diagnosis=diag.verdict.value)
assert rec.committed and "Epoch 1 Brief" in brief.to_markdown(max_chars=2000)
assert run.close_search(reason="target_met").n_committed == 1
```

- **Weights are recipes.** Each weight is built from small, readable constructions: `eye`, `one_hot`, `permutation`, `diag`, `block`, `kron`, `givens`, `dft`, `literal`, `full`, arithmetic, plus `imported` tensors pinned by hash and `@weight_function` user code. Write structured statements, not thousand-number dumps.
- **Every weight and every edit has a basis**: `published_constant` (needs a citation), `derived` (needs a derivation) or `author_choice` (the default). `audit` counts them and lists the author choices. State that affects `forward` but has no recipe (plain tensor attributes, non-persistent buffers) fails `audit`, and `save` refuses it unless you name it in `allow_unchecked=`, which the manifest records.
- **Edits are recorded.** Each edit is an overlay on an exact region with a reason, an author and an operation: `set`, or `add` and `mul` for deltas and scalings (one float64 rounding each, in order). `blame` tells you which edit last touched any element and `blame_chain` every edit its value depends on; dead edits (fully overwritten by later `set`s) are detected.
- **Rebuilds are bit-identical on any machine.**
  - Constructions evaluate in float64 using exact operations.
  - Sine and cosine are **correctly rounded** in pure Python. NumPy and PyTorch results vary by CPU.
  - Casts to fp16, bf16 and fp8 are **correctly rounded**: PyTorch's own cast rounds twice through float32, so Arah uses round-to-odd.
  - NaN bits are pinned for every dtype and device.
  - Silent overflow and inexact integer casts are refused, not hidden.
  - Flush-to-zero is detected, on the calling thread and on PyTorch's worker threads, and evaluation is refused. A worker pool started with flush-to-zero on keeps it, so the fix is to restart the process with it off.
- **Checkpoints are self-verifying.** `save` refuses a drifted model, `load` is strict, `verify` rebuilds every recipe. Content digests cover dtype, shape and byte order and are streamed in 16 MiB chunks.
- **Evaluation is budgeted.** Every recipe's peak memory and work are estimated from its structure, and `load`, `verify` and `materialize` refuse one over budget before evaluating anything, so a hostile manifest cannot exhaust memory. Raise the limit with `budget=EvalBudget(...)`.
- **Strict canonical JSON** stores every float exactly. Loading never imports or runs code named in a file.
- **Claims follow a status ladder** taken from mathematical practice: `speculative`, `heuristic`, `checked`, `formal`, `withdrawn`. `checked` and `formal` can only be granted by verifiers, never self-declared. A file cannot grant them either: when loaded, they are downgraded to `heuristic`, with the stored evidence kept as unverified.
- **Edit transactions and history.** Track a model against a content-addressed `.arah/` store with `track` and `with model.edit(why, author=...) as tx:`. Every commit records its parent, tree, rationale, measured gradient label (`detected`, `declared`, or `unknown`), harness record, checks and sparse high-magnitude diff alarms. Ref updates use compare-and-swap under `flock`, failed transactions roll back atomically in place, and history is inspectable via `log`, `show`, `diff`, `blame`, `checkout`, `switch`, `revert`, `verify_commit`, `fsck` and the `arah` CLI.
- **Donor compiler (INH 7a).** Open safetensors, sharded checkpoints, torch zip archives and TorchScript archives lazily with `arah.donor.open` (never executing pickle code), pin by SHA-256, inspect descriptively with shuffled baselines (`arah.donor.inspect`), stream-convert to safetensors (`arah.donor.convert`), search per-tensor compression formats on a measured Pareto frontier with oracle and random controls (`arah.compress`), certify exact dyadic weight errors and parameter partitions (`certify`), build verified low-memory runtimes (`build_runtime`, `verify_runtime_effective`), meter forward passes and dataset exposure (`arah.with_budget`), trace reach (`arah.trace_reach`), certify training-free runs by measurement (`arah.certify_training_free`), and commit compiled artifacts into `.arah/` (`commit_compiled`).
- **Evaluation & evidence-gated claims (EVAL + CLAIM 1–5).** Verify exact/numeric contracts behind independent, falsifiable oracle gates (`arah.check_contract`, `arah.eval.run_oracle_gate`, `arah.verify_contract_claim`); isolate practice/gate/calibration/holdout tiers with cluster-aware splits, LOFO/LOGO, and store-backed decision-only `arah.HoldoutGuard`; detect covariate shift, Kish-ESS conformal barriers, surrogate paradoxes, Goodhart bounds, and linear-smoother null $R^2$ floors (`arah.eval`); gate edits against matched random, inference-only, and mechanical controls with GRAPA/empirical-Bernstein e-processes and online e-GAI/e-LOND/e-closure controllers; refuse confounded multi-factor or self-judging comparisons (`arah.compare_arms`); bind claims to artifact/config digests and reach traces (`arah.claim`), certify exact dyadic weight gaps and $2\delta$ margins (`TwoLayerClaim`), apply e-BH family certification, track maturity with executable `AssumptionSpec` revalidation (`arah.CapabilityRegistry`), and render WSP-12-audited reports without hand-typed numbers (`arah.ReportGuard`).
- **Located feedback, capacity diagnostics & authoring runner (FB, CAP, RUN).** Locate causal faults without gradients via `arah.locate_causal_regions`, 2×2 location × construction decomposition (`arah.fb.decompose_location_construction`), counterfactual `arah.preview_edit`, and 1-ULP stability spectra (`arah.ulp_stability_spectrum`); compute closed-form updates with Woodbury/PRESS LOO ridge (`arah.ridge_fit`), AlphaEdit null-space projection (`arah.null_space_fit`), and bit-identical dyadic-rational solves (`arah.exact_rational_ridge_fit`), plus Walsh–Hadamard epistasis, Kiefer–Wolfowitz D-optimal probes, correlated hit-portfolio bounds, and e-BH finding selection (`arah.fb`); diagnose capacity strictly scoped to the tested probe class (`arah.diagnose_capacity`), analyze controlled capacity-vs-data scaling, and plan competing-hypothesis experiments by Shannon mutual information and Smith cascade order (`arah.cap`); orchestrate epoch-like authoring with `arah.AuthoringRun`, `arah.RunLimits`, exploratory multi-edit branches, Hedge edit-family priors, deterministic bounded epoch briefs (`arah.run.build_epoch_brief`), and `O(log N)` e-value-gated behavioral `git-bisect` (`arah.bisect_regression`, `arah.run.bisect_store_commits`).

## What arah does not claim

- Rebuild determinism covers the weights, not forward kernels: the same weights can give different outputs on different hardware or library versions.
- Recipes with user code or transcendental constructions are flagged as not portable.
- The holdout guard is bookkeeping, not security.

## What's next

Remaining phases are planned, not yet built:

- Phase 2b edit-shape constructions and value-relative overlays;
- inheriting, selecting, transplanting, growing, and out-of-core dissecting donor parts (INH 7b);
- target-aware profiling and typed architecture search (TGT, ARCH);
- theorem links to Lean and provenance interop (CLAIM 6–7);
- cross-model trajectory alignment and null-space weight imprinting (XFER);
- compiled recipe sources and MCP agent harness (SRC, BENCH).

The full plan, with the research behind each item, is in [`docs/roadmap.md`](docs/roadmap.md).

## Development

```sh
uv sync
uv run pytest            # property-based, shuffled order, CUDA tests when available
uv run ruff check . && uv run ruff format --check . && uv run mypy src
uv run pytest tests/test_e2e.py tests/test_readme.py   # the end-to-end and README checks alone
```

Python ≥ 3.12, PyTorch ≥ 2.9; tested on Python 3.13 and PyTorch 2.15. Runtime dependencies: `torch`,
`numpy`, `safetensors`.

## Prior work

Networks writing other networks' weights go back to Schmidhuber's 1991 fast weight programmers.
Programs have been compiled into weights by Tracr and ALTA, and LLMs have recently been shown to edit
weights directly. Arah does not claim the idea. Its contribution is the **accountability layer**:
provenance, evidence-gated claims, exact reproducibility and honest evaluation. See the roadmap for
citations.

## License

[MIT](LICENSE)
