<p align="center">
  <img src="https://raw.githubusercontent.com/Hazqeel09/arah/main/assets/brand/arah-social.png" alt="arah: Create AI with LLMs. Zero training needed. A PyTorch toolkit for writing and editing model weights, line by line." width="100%">
</p>

# Arah

**An active architecture & closed-form weight Copilot, Autopilot, and rigorous verifier on PyTorch — for neural networks whose structure and weights are synthesized, edited, compressed, transferred, and certified directly.**

PyTorch made *gradient training* a solved engineering problem. Arah brings the same engineering discipline to models that are **constructed, repaired, or compiled** without relying solely on GPU gradient descent. Every change flows through an accountable loop:

> **diagnose → synthesize structure or solve weights in closed form → verify against controls → commit or reject**

By offloading exact linear algebra, null-space preservation, active architecture synthesis, quantization compensation, hardware budgeting, and anytime-valid statistical gates into deterministic local tools, Arah works in two complementary ways:

- **Copilot + Autopilot:** Guides mid-tier LLMs (such as DeepSeek or local Ollama models) through leak-screened `EpochBrief` prompts and 24 sandboxed MCP tools — or runs autonomously (`author_fn=None`) using `ProcedureLibrary.default_library()`, negative guardrails, and `UCB1EditPrior`.
- **Rigorous Verifier:** Enforces training-free certification, matched random/inference-only/mechanical controls, Pareto multi-objective gating, anytime-valid e-processes, Lyapunov stability contracts, sealed holdout exposure ledgers, and supply-chain provenance.

## Installation

Requires **Python ≥ 3.12** and **PyTorch ≥ 2.9** (`torch`, `numpy`, `safetensors`):

```sh
uv add "arah @ git+https://github.com/Hazqeel09/arah.git"   # or: pip install "arah @ git+https://github.com/Hazqeel09/arah.git"
```

## Quick Start

Arah separates **decision-making** (an LLM copilot or autonomous policy) from **closed-form numerical execution and verification**.

### 1. Copilot & Autonomous Autopilot Loop (`run_authoring_loop`)

Run `run_authoring_loop` either with an LLM callback (`author_fn`) receiving bounded, leak-screened `EpochBrief` prompts (including failure-analysis and architecture bottleneck summaries), or in **Autopilot mode** (`author_fn=None`) backed by `ProcedureLibrary.default_library()`, negative guardrails, `UCB1EditPrior`, and training-free certification:

```python
import torch
from torch import nn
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
model = nn.Linear(4, 2)


def execute_local(action: dict[str, object], _brief: arah.run.EpochBrief) -> dict[str, object]:
    with torch.no_grad():
        _ = model(torch.ones(2, 4))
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


# Autonomous Autopilot (author_fn=None): guardrails block ridge_fit on data-starved classification
# and select rlda_fit first while certifying zero hidden autograd/optimizer steps.
prior = arah.UCB1EditPrior(("ridge_fit", "rlda_fit", "multinomial_irls_fit"))
run = arah.AuthoringRun(
    arah.RunLimits(max_epochs=3, max_forward_passes=50, target_metric=0.92),
    prior=prior,
    gate_threshold=0.75,
)
summary = arah.run_authoring_loop(
    run,
    None,  # Or pass author_fn(brief) -> json.loads(llm.complete(brief.render_prompt(2000)))
    execute_local,
    procedure_library=arah.ProcedureLibrary.default_library(),
    diagnostic_signature={"fault_pattern": "data_starved_classification"},
    protocol_spec=proto,
    model=model,
    fast_hash=True,
)
assert summary.n_committed == 1 and summary.search_closed
assert summary.epochs[0].edit_family == "rlda_fit"
```

### 2. Sandboxed 24-Tool MCP Server (`ArahMCPServer`)

Expose 24 built-in scientific, solver, evaluation, control, and architecture-synthesis tools over strict JSON-RPC 2.0 — with default-deny parameter validation, finite-number checks, server-side DoS caps, and zero `eval`/`exec` or shell access:

```python
import json
import arah
from arah.arch import make_bert_encoder_spec

mcp = arah.ArahMCPServer(procedure_library=arah.ProcedureLibrary.default_library())
tools = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})

# Closed-form ridge solve over JSON-RPC
ridge_resp = mcp.handle_request(
    {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "arah_ridge_fit",
            "arguments": {"X": [[1.0], [2.0], [3.0]], "Y": [[2.0], [4.0], [6.0]], "lambdas": 1e-8},
        },
    }
)

# Active architecture bottleneck diagnosis + concrete mutation synthesis over JSON-RPC
bert = make_bert_encoder_spec(d_model=16, n_layers=1, n_heads=2, d_ff=32)
arch_resp = mcp.handle_request(
    {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "arah_propose_architecture_mutations",
            "arguments": {"spec": bert.to_json(), "max_proposals": 3},
        },
    }
)
assert len(tools["result"]["tools"]) == 24
assert abs(json.loads(ridge_resp["result"]["content"][0]["text"])["weights"][0][0] - 2.0) < 1e-4
assert arch_resp["result"]["structuredContent"]["n_proposals"] >= 1
```

## Core Capabilities

| Area | Key APIs | What it does |
| --- | --- | --- |
| **Deterministic Recipes & Checkpoints** | `arah.recipe`, `arah.author`, `arah.save`/`load`/`verify` | Bit-identical float64 weight recipes with reasons, bases, `blame`, drift detection, and budgeted verification. |
| **Transactional History & Edit Algebra** | `arah.edit`, `arah.Store`, `LowRankUpdateOp`, `compose_patches`, `bisect_regression` | Atomic edit transactions in a content-addressed `.arah/` store with rollback, blame, revert, and `O(log N)` bisect. |
| **Closed-Form Solvers, Constructors & Failure Analysis** | `stream_ridge_fit`, `rlda_fit`, `multinomial_irls_fit`, `null_space_fit`, `solve_residual_block`, `construct_whitened_patch_filters`, `analyze_failures` | Streaming Chan-TSQR ridge, exact RLDA, Böhning MM-IRLS, AlphaEdit null-space projection, 2D/3D whitened filters, and automated failure slicing. |
| **Active Architecture Synthesis & Recurrence** | `ArchSpec`, `diagnose_architecture_bottlenecks`, `propose_architecture_mutations`, `carve_sublayers`, `TRMPBlock`, `ssm_stability_diagnostic`, `LosslessSpeculativeDecoder` | Quantitative bottleneck diagnosis, runnable candidate DAG synthesis, compute-normalized carving, equivariant TRMP blocks, SSM stability, and lossless speculative decoding. |
| **Out-of-Core Donor Compiler & Compression** | `arah.donor`, `arah.compress`, `gptq_compensate_block`, `water_filling_bit_allocation`, `write_composite`, `export_plain_safetensors`, `fit_bezier_simplex`, `moe_routing_capacity_audit` | Lazy zero-pickle loading, `O(T)` runtime verification, FP32 `Int8ChannelLinear`, GPTQ compensation, water-filling bits, composite artifacts, plain safetensors export, and Bezier weight manifolds. |
| **Cross-Model Transfer & Concept Manifolds** | `build_concept_manifold`, `spectral_initialize_student`, `fit_procrustes_map`, `fit_shared_canonical_probe`, `imprint_trajectory_into_layers`, `fold_self_gated_amplification` | Structured concept manifolds, cross-width spectral init, subspace/SO(3) Kabsch Procrustes, zero-shot shared probes, null-space imprinting, and zero-hook rank-1 folding. |
| **Robotics Control, Circuits & Tracing** | `compile_lqr_circuit`, `LyapunovStabilityContract`, `SE3FrameCircuit`, `decompile_mod_add_circuit`, `run_cegis`, `trace_calls` | Zero-training DARE LQR feedback controllers with Lyapunov stability certificates, exact geometric circuits, symbolic IR decompilation, CEGIS repair, and zero-overhead call tracing. |
| **Capacity, Sampling & Hardware Budgeting** | `diagnose_capacity`, `diagnose_three_axis_bottleneck`, `diagnose_stochastic_sampling`, `compute_multiplier_report`, `preflight_budget`, `speculative_decoding_plan`, `profile_model_on_target` | 3-axis capacity/data/SNR attribution, best-of-k stochastic diagnosis, compute multipliers, wall-time/VRAM preflight checks, roofline ceilings, and exact live-buffer scheduling. |
| **Isolated Evaluation, Calibration & Protocols** | `HoldoutGuard`, `LadderGate`, `self_normalized_eprocess`, `fit_temperature_oof`, `stress_test_regimes`, `fit_bradley_terry`, `compile_and_verify_protocol` | Tier isolation, LadderGate public-test protection, Catoni/GRAPA e-processes, OOF temperature calibration, regime stress tests, Bradley-Terry rankings, and protocol verification. |
| **Claims, Theorems & Supply-Chain Interop** | `TwoLayerClaim`, `check_artifact_claim`, `ReportGuard`, `LeanTheoremAdapter`, `export_cyclonedx_ml_bom`, `export_in_toto_statement` | Evidence-gated claims, sealed `exposure_verified` reporting, Lean 4 / TorchLean proof linking, CycloneDX 1.7 ML-BOMs, and in-toto/DSSE provenance export. |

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

### 2. Closed-Form Solvers, Residual Blocks, Calibration & Failure Analysis

Fit linear and nonlinear blocks without gradients, calibrate probabilities with leak-free OOF temperature scaling, stress-test inductive invariance, and slice failures automatically:

```python
import numpy as np
import torch
import arah

rng = np.random.default_rng(0)
x_reg = rng.normal(size=(64, 6))
w_true = rng.normal(size=(6, 2))
y_reg = x_reg @ w_true + 0.05 * rng.normal(size=(64, 2))

# Streaming Chan-TSQR ridge matches full-batch ridge_fit
s_fit = arah.stream_ridge_fit(
    lambda: [(x_reg[i : i + 16], y_reg[i : i + 16]) for i in range(0, 64, 16)],
    lambdas=[1e-2, 1e-1, 1.0],
    fit_intercept=True,
)
b_fit = arah.ridge_fit(x_reg, y_reg, lambdas=[1e-2, 1e-1, 1.0], fit_intercept=True)
assert torch.allclose(s_fit.weights, b_fit.weights, atol=1e-6)

# Closed-form nonlinear residual block + RLDA + MM-IRLS + OOF temperature calibration
resid = np.maximum(0.0, x_reg[:, :2]) * 2.0 - np.abs(x_reg[:, 2:4])
res_blk = arah.solve_residual_block(x_reg, resid, hidden_dim=48, activation="silu", seed=0)
assert res_blk.after_mse < 0.4 * res_blk.before_mse

centers = np.array([[2.2, 0.0, 0.0], [-2.2, 0.0, 0.0], [0.0, 2.2, 0.0]])
x_clf = np.vstack([c + 0.6 * rng.normal(size=(24, 3)) for c in centers])
y_clf = np.repeat(np.arange(3), 24)
rlda = arah.rlda_fit(x_clf, y_clf, auto_loo=True)
irls = arah.multinomial_irls_fit(x_clf, y_clf, lam=0.5)
logits = (x_clf @ irls.weights.numpy() + irls.bias.numpy()) * 6.0
y_noisy = y_clf.copy()
y_noisy[::7] = (y_noisy[::7] + 1) % 3
cal = arah.fit_temperature_oof(logits, y_noisy, n_splits=3)
fa = arah.analyze_failures(np.asarray(cal.oof_probabilities), y_noisy, features=x_clf)
assert rlda.loo_accuracy is not None and rlda.loo_accuracy > 0.9
assert cal.temperature > 1.0 and cal.nll_after_oof < cal.nll_before
assert len(fa.prescribed_levers) >= 1
```

### 3. Active Architecture Synthesis, Equivariant Recurrence & Robotics Control

Diagnose structural bottlenecks, synthesize runnable candidate DAGs, verify permutation-equivariant `TRMPBlock` execution, and compile an exact discrete-time LQR controller backed by a `LyapunovStabilityContract`:

```python
import numpy as np
import torch
import arah
from arah.arch import build_module, make_bert_encoder_spec

rng = np.random.default_rng(1)
bert = make_bert_encoder_spec(d_model=16, n_layers=2, n_heads=2, d_ff=32)
x_feat = rng.normal(size=(40, 6))
resid = np.maximum(0.0, x_feat[:, 0]) * 2.5 + np.abs(x_feat[:, 1])
ssm_bad = arah.ssm_stability_diagnostic([-25.0, -4.0], dt=0.2, discretization="euler")
bn = arah.diagnose_architecture_bottlenecks(
    bert, features=x_feat, residuals=resid, ssm_report=ssm_bad
)
proposals = arah.propose_architecture_mutations(bert, bn, max_proposals=4)
cand_mod = build_module(proposals[0].candidate_spec, seed=0)
assert torch.isfinite(cand_mod({"tokens": torch.randn(2, 4, 16)})).all()

# Exact permutation-equivariant adaptive-halting TRMP block
trmp = arah.TRMPBlock(d_model=8, hidden_dim=12, max_steps=4, seed=0)
x_nodes = torch.randn(2, 4, 8)
perm = torch.tensor([2, 0, 3, 1])
assert torch.allclose(trmp(x_nodes[:, perm, :]), trmp(x_nodes)[:, perm, :], atol=1e-5)

# Zero-training robotics LQR controller + formal Lyapunov contraction check
a_mat = np.array([[1.0, 0.1], [0.0, 1.0]])
b_mat = np.array([[0.005], [0.1]])
lqr = arah.compile_lqr_circuit(a_mat, b_mat, np.eye(2), np.array([[0.1]]))
lyap = arah.lyapunov_stability_analysis(lqr.A_cl, lqr.P)
contract = arah.LyapunovStabilityContract(
    "lqr_stable",
    p_matrix=lqr.P,
    contraction_rate=min(0.9999, lyap.contraction_rate + 1e-4),
    dynamics_A=a_mat,
    dynamics_B=b_mat,
)
verdict = arah.check_contract(
    lqr.circuit, contract, [torch.tensor([[1.0, -0.5]], dtype=torch.float64)]
)
assert lqr.spectral_radius < 1.0 and lyap.is_schur_stable and verdict.passed
```

### 4. Out-of-Core Donor Compilation, GPTQ, Water-Filling & Target Preflight

Compile checkpoints lazily without executing pickle, verify runtimes in `O(T)` header reads, allocate optimal mixed-precision bits, compensate quantization error with GPTQ, export plain safetensors, and check wall-time budgets:

```python
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
import arah
from arah import compress as cmp
from arah.tgt import get_target_preset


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

# Quantized compiled runtime with FP32 Int8ChannelLinear + O(T) verification
with arah.donor.open(ckpt, digest=pin, budget_bytes=budget, root="state_dict") as donor:
    plan = cmp.CompressionPlan(donor).dedup_exact()
    plan.assign("proj.weight", cmp.Int8Channel(compute_dtype="float32"), why="int8 hidden")
    plan.assign(lambda _n, _i: True, cmp.Keep(), why="keep rest", rule_text="remaining")
    cert, packed = cmp.certify(plan)
    cmp.write_compiled(plan, cert, Path("compiled.arah"), packed=packed)
    art = cmp.read_compiled(Path("compiled.arah"), verify="full")
    rt = cmp.build_runtime(TinyNet, art, device="cpu")
    assert cert.partition_exact and cmp.verify_runtime_effective(rt, art)

# Keep/Cast plain safetensors export + GPTQ block compensation + water-filling bits
with arah.donor.open(ckpt, digest=pin, budget_bytes=budget, root="state_dict") as donor:
    p_cast = cmp.CompressionPlan(donor).dedup_exact()
    p_cast.assign("proj.weight", cmp.Cast("float16"), why="fp16 hidden")
    p_cast.assign(lambda _n, _i: True, cmp.Keep(), why="keep rest", rule_text="remaining")
    c_cast, pk_cast = cmp.certify(p_cast)
    cmp.write_compiled(p_cast, c_cast, Path("cast.arah"), packed=pk_cast)
    plain = arah.export_plain_safetensors(
        cmp.read_compiled(Path("cast.arah")), Path("plain.safetensors")
    )
    assert "proj.weight" in load_file(str(plain))

w_blk = torch.randn(8, 16, dtype=torch.float64)
h_mat = torch.eye(16, dtype=torch.float64) * 0.5 + 0.1
gptq = arah.gptq_compensate_block(w_blk, torch.linalg.cholesky(torch.linalg.inv(h_mat)), 0.25)
wf = arah.water_filling_bit_allocation({"attn": 10.0, "mlp": 2.0, "norm": 0.2}, avg_bits=6.0)
prof = arah.profile_model_on_target(
    rt, torch.randn(2, 16), target=get_target_preset("rtx_5060_8gb_16gb_ram"), n_warmup=1, n_runs=2
)
pf = arah.preflight_budget(lambda: rt(torch.randn(2, 16)), total_steps=5, time_budget_s=10.0)
assert gptq.gptq_quadratic_loss <= gptq.rtn_quadratic_loss + 1e-9
assert (
    wf.bits_by_layer["attn"] > wf.bits_by_layer["norm"]
    and prof.fits_in_vram
    and pf.fits_time_budget
)
```

### 5. Concept Manifolds, Zero-Hook Folding, Claims & Supply-Chain Provenance

Construct structured concept manifolds, initialize wider students spectrally, fold rank-1 amplification permanently into PyTorch tensors with zero runtime hooks, verify formal contracts and protocols, and emit CycloneDX 1.7 ML-BOM and in-toto v1 artifacts:

```python
import numpy as np
import torch
from torch import nn
import arah
from arah import claim as cl
from arah.eval import IdentityContract, run_oracle_gate
from arah.recipe import literal

# Concept manifold projection + cross-width spectral init + zero-hook dark folding
cm = arah.build_concept_manifold("circle", n_concepts=8, dim=6, radius=1.5, seed=0)
proj = arah.project_to_concept_manifold(cm.points + 0.02, cm, mode="orthogonal")
init = arah.spectral_initialize_student(np.eye(8), target_dim=12, mode="isometric_pad", seed=0)
folded = arah.fold_self_gated_amplification(np.eye(6), np.array([1.0, 0, 0, 0, 0, 0]), gamma=2.0)
w_folded = folded.to_torch(dtype=torch.float32)["new_weight"]
assert proj.relative_distortion < 0.1 and init.student_matrix.shape == (8, 12)
assert w_folded is not None and not folded.requires_runtime_hooks

# Evidence-gated contract claim, protocol check, ReportGuard, CycloneDX 1.7 & in-toto v1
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
- **Honest isolation scope:** `HoldoutGuard`, `ExposureLedger`, and `LadderGate` enforce disciplined bookkeeping and audit trails for evaluation tiers; they are research integrity guards, not cryptographic security boundaries.

## Development

```sh
uv sync && uv run pytest                                 # Install and run full test suite
uv run ruff check . && uv run ruff format --check .      # Lint and format checks
uv run mypy src && uv run pytest tests/test_readme.py    # Strict type check + README verification
```

## License

[MIT](LICENSE)
