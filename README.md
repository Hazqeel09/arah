<p align="center">
  <img src="https://raw.githubusercontent.com/Hazqeel09/arah/main/assets/brand/arah-social.png" alt="arah: Create AI with LLMs. Zero training needed. A PyTorch toolkit for writing and editing model weights, line by line." width="100%">
</p>

# Arah

**A PyTorch-layer toolkit for authoring, editing, compressing, transferring, and verifying neural network weights directly — without relying solely on GPU gradient descent.**

PyTorch made *training* a solved engineering problem. Arah brings the same discipline to weights that are **written, repaired, or compiled** by an LLM, a researcher, or a closed-form solver. Every change runs through an accountable loop:

> **inspect → propose an edit (with a reason) → check → evaluate against controls → commit or reject**

By offloading exact linear algebra, null-space preservation, hardware profiling, and anytime-valid controls into deterministic local tools, Arah enables even mid-tier LLMs (such as DeepSeek, local Ollama models, or small frontier models) to produce verified, hardware-efficient models with full provenance.

## Installation

Requires **Python ≥ 3.12** and **PyTorch ≥ 2.9** (`torch`, `numpy`, `safetensors`):

```sh
uv add "arah @ git+https://github.com/Hazqeel09/arah.git"   # or: pip install "arah @ git+https://github.com/Hazqeel09/arah.git"
```

## Quick Start — Plug in Any LLM

Arah separates **decision-making** (your LLM or policy) from **numerical execution and verification** (local solvers, matched controls, and protocol verification).

### 1. Automated Authoring Loop (`run_authoring_loop`)

`run_authoring_loop` builds a bounded `EpochBrief`, enriches it with matched procedures from `ProcedureLibrary`, asks `author_fn(brief)` for the next action, gates edits against controls, and verifies the full run transcript against a `ProtocolSpec`:

```python
import arah
from arah import claim as cl

proto = cl.ProtocolSpec(
    cl.ProtocolKind.decision_only_reuse,
    cl.GuaranteeType.online_fdr,
    "candidate <= baseline",
    0.05,
    "independent_paired_trials",
    max_gate_decisions=4,
)
library = arah.ProcedureLibrary()


def author_fn(brief: arah.run.EpochBrief) -> dict[str, str]:
    # Plug in DeepSeek, OpenAI, Anthropic, or Ollama here:
    #   return json.loads(llm_client.complete(brief.to_markdown(max_chars=2000)))
    if brief.epoch == 0:
        return {"action": "edit", "edit_family": "null_space_fit"}
    return {"action": "stop"}


def execute_local(action: dict[str, str], _brief: arah.run.EpochBrief) -> dict[str, object]:
    return {
        "edit_family": action["edit_family"],
        "practice_metric": 0.96,
        "baseline_gate_scores": [0.30] * 32,
        "edit_gate_scores": [0.92] * 32,
        "matched_control_scores": {"matched_random": [0.32] * 32},
        "inference_only_scores": [0.35] * 32,
        "mechanical_edit_scores": [0.33] * 32,
        "forward_passes": 2,
    }


run = arah.AuthoringRun(arah.RunLimits(max_epochs=3, max_forward_passes=50), gate_threshold=0.75)
summary = arah.run_authoring_loop(
    run, author_fn, execute_local, procedure_library=library, protocol_spec=proto
)
assert summary.n_committed == 1 and summary.search_closed
```

### 2. Sandboxed MCP Agent Server (`ArahMCPServer`)

Expose 12 built-in scientific tools over strict JSON-RPC 2.0 — with default-deny parameter validation, finite-number checks, and zero `eval`/`exec` or shell access:

```python
import json
import arah

mcp = arah.ArahMCPServer()
tools = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
args = {"X": [[1.0], [2.0], [3.0]], "Y": [[2.0], [4.0], [6.0]], "lambdas": 1e-8}
call = {
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/call",
    "params": {"name": "arah_ridge_fit", "arguments": args},
}
resp = mcp.handle_request(call)
assert len(tools["result"]["tools"]) == 12
assert abs(json.loads(resp["result"]["content"][0]["text"])["weights"][0][0] - 2.0) < 1e-4
```

## Core Capabilities

| Area | Key APIs | What it does |
| --- | --- | --- |
| **Deterministic Recipes & Checkpoints** | `arah.recipe`, `arah.author`, `arah.save`/`load`/`verify` | Bit-identical float64 weight recipes with reasons, bases, `blame`, drift detection, and budgeted verification. |
| **Transactional History & Bisect** | `arah.edit`, `arah.Store`, `arah` CLI, `bisect_store_commits` | Atomic edit transactions in a content-addressed `.arah/` store with rollback, blame, revert, and `O(log N)` bisect. |
| **Out-of-Core Donor Compiler** | `arah.donor`, `arah.compress`, `stream_layers`, `stream_moe_block`, `certify_standalone_subprocess` | Lazy zero-pickle checkpoint loading, RAM/VRAM-budgeted streaming, exact partition certificates, and standalone checks. |
| **Forward-Only Feedback & Solvers** | `locate_causal_regions`, `ridge_fit`, `null_space_fit`, `exact_rational_ridge_fit`, `preview_edit` | Gradient-free causal fault localization, counterfactual preview, Woodbury ridge, AlphaEdit null-space, and exact rational solves. |
| **3-Axis Capacity & Noise Scaling** | `diagnose_capacity`, `analyze_scaling`, `probe_noise_scaling`, `diagnose_three_axis_bottleneck` | Attribute error across model capacity, data volume, and measurement SNR within a declared probe class. |
| **Isolated Evaluation & Protocols** | `HoldoutGuard`, `grapa_eprocess`, `evaluate_edit_against_controls`, `compile_and_verify_protocol` | Tier isolation, matched random/inference-only/mechanical controls, anytime-valid e-processes, and protocol verification. |
| **Claims, Theorems & Provenance** | `TwoLayerClaim`, `ReportGuard`, `LeanTheoremAdapter`, `export_cyclonedx_ml_bom`, `export_in_toto_statement` | Evidence-gated claims, Lean 4 / TorchLean proof linking, audited reports, CycloneDX 1.7 ML-BOMs, and in-toto/DSSE export. |
| **Architecture Editing & Shortcuts** | `ArchSpec`, `mha_to_mla`, `ffn_to_glu`, `run_architecture_shootout`, `ParetoArchive`, `CertifiedShortcutRouter` | Typed multimodal DAG edits, matched-capacity shootouts, verification-stratified Pareto archives, and certified shortcuts. |
| **Cross-Model Transfer & Dark Folding** | `fit_procrustes_map`, `fit_causal_interface`, `imprint_trajectory_into_layers`, `diagnose_readout_vs_reasoning`, `fold_self_gated_amplification` | Trajectory alignment, null-space imprinting, readout vs. reasoning diagnosis, and permanent zero-hook rank-1 folding. |
| **Exact Circuits, Inverse Compiler & CEGIS** | `SE3FrameCircuit`, `POCSProjectionLayer`, `decompile_mod_add_circuit`, `run_cegis` | Zero-parameter exact circuits, symbolic IR decompilation/recompilation, and McShane–Whitney Statistical CEGIS repair. |
| **Target Profiling & Scheduling** | `profile_model_on_target`, `roofline_analysis`, `minimum_live_buffer_schedule`, `plan_step_aware_precision` | Hardware preset profiling, roofline classification, exact minimum live-buffer DAG ordering, and mixed-precision plans. |
| **Pre-Registered Benchmarks** | `PreRegisteredScorecard`, `run_benchmark_suite` | Holdout-isolated harness evaluation against immutable pre-registered scorecards. |

## Examples

### 1. Recipes, Self-Verifying Checkpoints & Transactional History

Author exact weights with derivations, verify round-trip serialization, and commit region edits to `.arah/`:

```python
import torch
from torch import nn
import arah
from arah.history import verify_commit
from arah.recipe import full, literal, zeros


class Xor(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden, self.out = nn.Linear(2, 2), nn.Linear(2, 1)
        bias = arah.Recipe.of(zeros(), why="zero", author="agent", shape=(2,)).overlay(
            1, full(-1.0), why="fires iff a=b=1", author="agent"
        )
        d, w, bd = "XOR(a, b) = (a + b) - 2*relu(a + b - 1)", arah.weight, arah.Basis.derived
        arah.author(
            self,
            {
                "hidden.weight": w(
                    full(1.0, (2, 2)), why="a+b", author="agent", basis=bd, derivation=d
                ),
                "hidden.bias": w(bias, basis=bd, derivation=d),
                "out.weight": w(
                    literal([[1.0, -2.0]]), why="xor", author="agent", basis=bd, derivation=d
                ),
                "out.bias": w(zeros(), why="zero", author="agent", shape=(1,)),
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.hidden(x)))


model = Xor()
x = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
assert model(x).flatten().tolist() == [0.0, 1.0, 1.0, 0.0] and arah.audit(model).ok
arah.save(model, "xor.arah", overwrite=True)
fresh = Xor()
arah.load(fresh, "xor.arah")
assert arah.verify(fresh).ok
with arah.Store.init(".") as store:
    arah.track(fresh, store)
    with fresh.edit("initial xor weights", author="agent"):
        pass
    with fresh.edit("pin unit 0 gain", author="agent") as tx:
        tx.overlay("out.weight", (0, 0), full(1.0), why="pin unit 0 gain")
    assert store.blame("out.weight", (0, 0)).introduced_by == tx.commit_id
    assert verify_commit(store, tx.commit_id).ok
```

### 2. Located Feedback & Closed-Form Null-Space Repair

Locate causal faults without gradients, repair faulty dimensions while preserving anchor inputs via AlphaEdit null-space projection, and preview the edit before touching live weights:

```python
import torch
from torch import nn
import arah
from arah.recipe import literal

torch.manual_seed(0)
net = nn.Linear(4, 2, bias=False)
w0 = literal([[2.0, -1.0, -1.5, 1.0], [-2.0, 1.0, 1.5, -1.0]])
arah.author(net, {"weight": arah.weight(w0, why="sign fault in dims 2..3", author="agent")})
w_true = torch.tensor([[2.0, -1.0, 2.0, -1.5], [-2.0, 1.0, -2.0, 1.5]])
x_prac = torch.cat([0.1 * torch.randn(48, 2), torch.randn(48, 2)], dim=1)
y_prac = x_prac @ w_true.T
x_anc = torch.cat([torch.randn(16, 2), torch.zeros(16, 2)], dim=1)
y_anc = x_anc @ w_true.T

loc = arah.locate_causal_regions(net, lambda m: ((m(x_prac) - y_prac) ** 2).mean(), seed=0)
nsf = arah.null_space_fit(x_prac.T, (y_prac - net(x_prac)).T, x_anc.T, lam=10.0)
q_fit = arah.exact_rational_ridge_fit(x_prac[:12], y_prac[:12], lam=0.25)
prev = arah.preview_edit(
    net,
    lambda m: -float(((m(x_prac) - y_prac) ** 2).mean()),
    "weight",
    nsf.delta_w.to(torch.float32),
    preserve_fn=lambda m: float(((m(x_anc) - y_anc) ** 2).mean()),
)
assert loc.causal_ranking[0] == "weight" and nsf.preserve_drift_fro < 1e-10
assert torch.equal(
    q_fit.weights, arah.exact_rational_ridge_fit(x_prac[:12], y_prac[:12], lam=0.25).weights
)
assert prev.predicted_gain > 5.0 and abs(prev.preservation_delta or 0.0) < 1e-6
```

### 3. Out-of-Core Donor Compilation, Target Profiling & Standalone Verification

Open checkpoints lazily without executing pickle, certify an exact compression partition, schedule minimum live buffers on a hardware preset, and verify standalone execution in an isolated subprocess:

```python
from pathlib import Path
import torch
from torch import nn
import arah
from arah import compress as cmp
from arah.tgt import DAGNode, get_target_preset


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj, self.out = nn.Linear(16, 16), nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.proj(x)))


torch.manual_seed(0)
ckpt = Path("donor.pt")
torch.save({"state_dict": TinyNet().state_dict()}, ckpt)
budget = 16 * 1024 * 1024
with arah.donor.open(ckpt, digest=None, budget_bytes=budget) as unpinned:
    pin = unpinned.pin()

with arah.donor.open(ckpt, digest=pin, budget_bytes=budget, root="state_dict") as donor:
    plan = cmp.CompressionPlan(donor).dedup_exact()
    plan.assign("proj.weight", cmp.Int8Channel(compute_dtype="float32"), why="quantize hidden")
    plan.assign(lambda _n, _i: True, cmp.Keep(), why="keep rest", rule_text="remaining")
    cert, packed = cmp.certify(plan)
    cmp.write_compiled(plan, cert, Path("compiled.arah"), packed=packed)
    art = cmp.read_compiled(Path("compiled.arah"), verify="full")
    rt = cmp.build_runtime(TinyNet, art, device="cpu")
    assert cert.partition_exact and cmp.verify_runtime_effective(rt, art)

rtx = get_target_preset("rtx_5060_8gb_16gb_ram")
prof = arah.profile_model_on_target(rt, torch.randn(2, 16), target=rtx, n_warmup=1, n_runs=2)
nodes = (
    DAGNode("a", ("x",), 100_000_000),
    DAGNode("b", ("x",), 100_000_000),
    DAGNode("join", ("a", "b"), 2_000_000),
)
sched = arah.minimum_live_buffer_schedule(
    nodes, seed_inputs={"x": 4_000_000}, keep_outputs=("join",), target=rtx
)
standalone = arah.certify_standalone_subprocess("print('ok')", blocked_packages=("transformers",))
assert prof.fits_in_vram and sched.exact_optimal and standalone.passed
```

### 4. Architecture Shootouts, 3-Axis Noise Scaling & Zero-Hook Dark Folding

Compare typed architecture proposals under matched parameter budgets, attribute the measurement-SNR scaling axis, and fold rank-1 amplification permanently into weights with zero runtime hooks:

```python
import hashlib
import numpy as np
import arah
from arah.arch import make_bert_encoder_spec, propose_better_bert_spec

bert = make_bert_encoder_spec(d_model=32, n_layers=2, n_heads=4, d_ff=64)
better = propose_better_bert_spec(bert, latent_dim_dc=16, use_glu=True, use_rmsnorm=True)
target_id = hashlib.sha256(better.canonical_json().encode()).hexdigest()


def score(spec: arah.ArchSpec) -> list[float]:
    d = hashlib.sha256(spec.canonical_json().encode()).hexdigest()
    return [0.86] * 40 if d == target_id else [0.68] * 40


shootout = arah.run_architecture_shootout(
    bert, better, score, max_param_ratio=1.15, score_low=0.0, score_high=1.0
)
rng = np.random.default_rng(0)
x_clean = rng.normal(size=(64, 8))
y_clean = x_clean @ rng.normal(size=(8, 2))
nfit = arah.probe_noise_scaling(lambda x: x, x_clean, y_clean, operating_snr=1.0, seed=0)
axis = arah.diagnose_three_axis_bottleneck(
    nfit, operating_snr=1.0, capacity_gain_per_2x=0.01, data_gain_per_2x=0.01
)
u = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
folded = arah.fold_self_gated_amplification(np.eye(6), u, gamma=2.0)
assert shootout.verdict == "candidate_wins" and nfit.fit_r2 > 0.9
assert axis.noise_gain_per_2x > 0.0 and not folded.requires_runtime_hooks
```

### 5. Formal Claims, Experimental Protocol Compiler & Supply-Chain Interop

Verify an exact contract behind a falsifiable oracle gate, compile and trace-check an experimental protocol, render numbers through `ReportGuard`, and emit CycloneDX 1.7 ML-BOM and in-toto v1 provenance artifacts:

```python
import torch
from torch import nn
import arah
from arah import claim as cl
from arah.eval import IdentityContract, run_oracle_gate
from arah.recipe import literal

model = nn.Linear(2, 1, bias=False)
arah.author(
    model, {"weight": arah.weight(literal([[2.0, 0.0]]), why="double x[0]", author="agent")}
)
xs = [torch.tensor([[1.0, 3.0]]), torch.tensor([[-2.5, 4.0]])]
ref = lambda x: 2.0 * x[:, :1]  # noqa: E731
verdict = arah.check_contract(model, IdentityContract("double_x0", reference=ref, exact=True), xs)
gate = run_oracle_gate(model, lambda x, y: bool(torch.allclose(y, ref(x))), xs[0], seed=0)
claim = arah.verify_contract_claim("doubles x[0]", arah.Exactness.exact, verdict, oracle_gate=gate)

proto = cl.ProtocolSpec(
    cl.ProtocolKind.decision_only_reuse,
    cl.GuaranteeType.online_fdr,
    "candidate <= baseline",
    0.05,
    "independent_paired_trials",
    max_gate_decisions=4,
)
p1 = cl.ProtocolStep("p1", cl.ActorRole.author, "propose", reads=(cl.InfoChannel.practice,))
g1 = cl.ProtocolStep(
    "g1",
    cl.ActorRole.evaluator,
    "gate",
    reads=(cl.InfoChannel.gate_raw,),
    writes=(cl.InfoChannel.gate_decision,),
)
cert = arah.compile_and_verify_protocol(proto, (p1, g1))
dig = arah.digest(model.weight.detach())
rec = cl.LedgerRecord.from_verified_claim(
    "eval", claim, values={"err": 0.0}, exposure_label="fresh-to-author", artifact_digest=dig
)
rep = arah.ReportGuard([rec]).render("err={{record:eval.err}}", declared_claims=("eval",))
bom = arah.export_cyclonedx_ml_bom("double-first", "1.0.0", dig)
stmt = arah.export_in_toto_statement(
    "double-first", dig, manifest_payload={"weights": "weight"}, claims=(claim,)
)
assert cert.passed and rep.text == "err=0" and bom["specVersion"] == "1.7"
assert stmt["_type"].endswith("/v1")
```

## CLI Reference

```sh
arah log [--max-commits 20]                 # Commit history with rationales and measured gradient labels
arah show <rev>                             # Commit metadata, tree, and check records
arah diff <rev_a> <rev_b> [--no-values]     # Recipe and tensor diff between revisions
arah blame <tensor> <index> [--rev HEAD]    # Commit and overlay responsible for a weight element
arah checkout <rev>                         # Switch HEAD to a branch or detached commit
arah verify [rev] [--import pkg.mod]        # Rebuild and verify every recipe in a commit
arah fsck [--quick]                         # Check content-addressed store integrity
```

## Design Guarantees & Scope

- **Bit-identical weight rebuilds across machines:** Recipes evaluate in float64 with pure-Python correctly rounded `sin`/`cos`, round-to-odd casts to fp16/bf16/fp8 (avoiding double rounding), pinned NaN payloads, explicit overflow/inexact-cast refusal, and flush-to-zero detection on calling and worker threads.
- **Weight determinism vs. forward determinism:** Rebuild determinism covers the *weights*, not third-party GPU/CPU forward kernels; identical weights can still differ by ULP noise across hardware or library versions.
- **Safe, budgeted loading:** Canonical JSON stores floats exactly without executing code, and `load`/`verify`/`materialize` enforce structural memory and work budgets before evaluating any recipe (`EvalBudget`). Recipes with `@weight_function` user code or transcendental ops are flagged as non-portable.
- **Evidence-gated claims:** Claims follow `speculative → heuristic → checked → formal → withdrawn`. Only verifiers and audited formal proof receipts can grant `checked` or `formal`; serialized claims loaded from disk are downgraded to `heuristic` until re-verified.
- **Honest isolation scope:** `HoldoutGuard` enforces disciplined bookkeeping and audit trails for evaluation tiers; it is a research integrity guard, not a cryptographic security boundary.

## Development

```sh
uv sync && uv run pytest                                 # Install and run full test suite
uv run ruff check . && uv run ruff format --check .      # Lint and format checks
uv run mypy src && uv run pytest tests/test_readme.py    # Strict type check + README verification
```

## License

[MIT](LICENSE)
