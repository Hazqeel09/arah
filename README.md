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

> **Status: Arah v1 complete (all 8 milestones / 16 pillars shipped).** Core deterministic recipes
> and self-verifying checkpoints (`CORE 1/2b`), transactional edit history (`HIST`), out-of-core
> donor compiler and dissection (`INH 7a/7b`), contracts, isolated tiers, and evidence-gated claims
> (`EVAL`, `CLAIM 1–7`, Experimental Protocol Compiler), forward-only located feedback, 3-axis
> capacity/data/noise diagnostics, and the epoch runner (`FB`, `CAP`, `RUN`), pre-registered
> benchmarks and hardware target profiling (`BENCH`, `TGT`), typed multimodal architecture search
> and certified shortcuts (`ARCH`), cross-model trajectory alignment, null-space imprinting, and
> zero-hook dark folding (`XFER`), and compiled/decompiled exact circuits, Statistical CEGIS,
> reusable repair procedures, turnkey `run_authoring_loop`, and a sandboxed 12-tool JSON-RPC 2.0
> `ArahMCPServer` (`SRC`) are all implemented and verified. See
> [what works today](#what-works-today) and the [roadmap](docs/roadmap.md). Not yet on PyPI.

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

### Streaming dissection, edit algebra, benchmarks & hardware targets

Donors larger than VRAM can be streamed block by block with `resident_bytes() == 0` between blocks,
dissected statically with zero forward passes, grown with float-exact transforms, and certified
standalone in an isolated subprocess; edits compile into bit-identical recipes and compose with
conflict detection; harnesses are evaluated against immutable pre-registered scorecards on
holdout-isolated tasks; and models are profiled against hardware targets with exact DAG memory
and mixed-precision scheduling:

```python
from pathlib import Path
import safetensors.torch as st
import torch
from torch import nn

import arah
from arah.bench import (
    GateCriterion,
    HarnessOutput,
    make_null_noise_task,
    make_repairable_linear_task,
)
from arah.donor import (
    StreamBlockSpec,
    StreamBudget,
    VirtualCircuitSpec,
    dissect_static_circuits,
    insert_identity_block,
    widen_replicate,
)
from arah.edit import AddOp, BehavioralPatch, ScaleOp, apply_edit_op, compile_edit_recipe
from arah.recipe import literal
from arah.tensor_id import TensorSpec
from arah.tgt import DAGNode, StepPrecisionSpec, get_target_preset, roofline_analysis

# 1. Out-of-core streaming, zero-forward dissection, float-exact growth & standalone cert (INH 7b)
torch.manual_seed(0)
w_q, w_k = torch.randn(4, 4), torch.randn(4, 4)
ckpt = Path("mini_donor.safetensors")
st.save_file({"w_q": w_q, "w_k": w_k}, str(ckpt))
with arah.donor.open(ckpt, digest=None, budget_bytes=4 * 1024 * 1024) as u:
    pin = u.pin()
rtx = get_target_preset("rtx_5060_8gb_16gb_ram")
with arah.donor.open(ckpt, digest=pin, budget_bytes=4 * 1024 * 1024) as donor:
    s_res = arah.stream_layers(
        donor,
        (StreamBlockSpec(0, ("w_q",), lambda x, ld: x @ ld["w_q"].T),),
        torch.randn(3, 4),
        budget=StreamBudget(rtx.host_ram_bytes, rtx.vram_bytes, cache_dir=Path("act_cache")),
    )
    stat = dissect_static_circuits(
        donor, circuits=(VirtualCircuitSpec("qk", "qk", "w_q", "w_k", transpose_left=True),)
    )
    assert (
        donor.resident_bytes() == 0
        and stat.forward_passes_used == 0
        and s_res.output.shape == (3, 4)
    )

grown = widen_replicate(torch.tensor([[1.0, -0.5], [0.5, 2.0]]), "in", split_factor=2)
ident = insert_identity_block(dim=4)
cert = arah.certify_standalone_subprocess("print('standalone')", blocked_packages=("transformers",))
assert grown.float_exact and ident.value_exact and cert.passed

# 2. Rebuildable typed edit algebra & behavioral patch composition (CORE 2b)
w0 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
ops = (AddOp("w", delta=0.5), ScaleOp("w", factor=2.0))
recipe = compile_edit_recipe(literal(w0.tolist()), TensorSpec((2, 2), torch.float64), ops)
assert torch.equal(recipe.materialize(), apply_edit_op(apply_edit_op(w0, ops[0]), ops[1]))

m = nn.Sequential(nn.Linear(2, 2, bias=False))
with torch.no_grad():
    m[0].weight.copy_(torch.eye(2))
p_add = BehavioralPatch(
    "add",
    (AddOp("0.weight", delta=((1.0, 0.0), (0.0, 0.0))),),
    target_contract_fn=lambda mod: float(mod[0].weight[0, 0]) >= 2.0,
    preserve_contract_fn=lambda mod: float(mod[0].weight[1, 1]) >= 1.0,
)
p_scale = BehavioralPatch(
    "scale",
    (ScaleOp("0.weight", factor=2.0),),
    target_contract_fn=lambda mod: (
        float(mod[0].weight[0, 0]) >= 2.0 and abs(float(mod[0].weight[0, 0]) % 2.0) < 1e-6
    ),
    preserve_contract_fn=lambda mod: float(mod[0].weight[1, 1]) >= 1.0,
)
assert arah.compose_patches(m, (p_scale, p_add)).status == "resolved_by_reorder"

# 3. Pre-registered scorecard & holdout-isolated benchmark suite (BENCH)
scorecard = arah.PreRegisteredScorecard(
    "readme-demo",
    (
        GateCriterion(
            "g_null",
            "No false commits on null tasks",
            "null_false_commit_rate",
            0.0,
            "<=",
            "fresh_sealed",
        ),
    ),
)


def demo_harness(task):
    assert task.holdout_inputs is None  # HoldoutGuard keeps holdout isolated from the harness
    model = task.build_model()
    if task.category == "null_noise":
        return HarnessOutput(
            task.task_id, edited_model=model, committed=False, diagnosis="no_commit"
        )
    fit = arah.ridge_fit(task.practice_inputs, task.practice_targets, lambdas=1e-4)
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.shape == fit.weights.T.shape:
                p.copy_(fit.weights.T.to(p.dtype))
                break
    return HarnessOutput(task.task_id, edited_model=model, committed=True, proposed_edits=1)


bench_rep = arah.run_benchmark_suite(
    (make_null_noise_task(seed=0), make_repairable_linear_task(seed=0)),
    demo_harness,
    scorecard=scorecard,
)
assert bench_rep.scorecard_report is not None and bench_rep.scorecard_report.all_passed

# 4. Target profiling, roofline, exact DAG memory & step-aware precision scheduling (TGT)
prof = arah.profile_model_on_target(m, torch.randn(2, 2), target=rtx, n_warmup=1, n_runs=2)
roof = roofline_analysis(flops_w=1e9, bytes_q=1e9, target=rtx, dtype="bf16")
sched = arah.minimum_live_buffer_schedule(
    (
        DAGNode("a", ("x",), 100_000_000),
        DAGNode("b", ("x",), 100_000_000),
        DAGNode("a2", ("a",), 1_000_000),
        DAGNode("join", ("a2", "b"), 2_000_000),
    ),
    seed_inputs={"x": 4_000_000},
    keep_outputs=("join",),
    target=rtx,
)
prec = arah.plan_step_aware_precision(
    StepPrecisionSpec((1.1, 1.2, 1.5), (1.0, 1.0, 1.0), stage1_err=1e-5, max_allowed_drift=0.05),
    target=rtx,
)
assert (
    prof.fits_in_vram
    and roof.bottleneck == "memory_bound"
    and sched.exact_optimal
    and prec.feasible
)
```

### Architecture search, cross-model transfer, 3-axis noise, formal interop & agent loop

Arah v1 completes the full stack with multimodal DAG specs and matched-capacity Better-BERT
shootouts (`ARCH`), 3-axis measurement-noise scaling (`CAP`), cross-model causal interfaces,
null-space weight imprinting, and zero-hook rank-1 readout folding (`XFER`), experimental protocol
verification and supply-chain provenance (`CLAIM 6–7`), and exact circuit decompilation,
reusable repair procedures, turnkey `run_authoring_loop`, and a sandboxed 12-tool
`ArahMCPServer` ready for DeepSeek or any LLM client (`SRC`):

```python
import hashlib
import json
import numpy as np
import torch

import arah
from arah.arch import make_bert_encoder_spec, propose_better_bert_spec
from arah.claim import (
    ActorRole,
    GuaranteeType,
    InfoChannel,
    ProtocolKind,
    ProtocolSpec,
    ProtocolStep,
)
from arah.src_comp import FourierModAddCircuit, decompile_to_symbolic_ir, recompile_portable

# 1. Better-BERT matched-capacity shootout (ARCH)
bert = make_bert_encoder_spec(d_model=32, n_layers=2, n_heads=4, d_ff=64)
better = propose_better_bert_spec(bert, latent_dim_dc=16, use_glu=True, use_rmsnorm=True)
better_digest = hashlib.sha256(better.canonical_json().encode()).hexdigest()


def score_spec(spec: arah.ArchSpec) -> list[float]:
    d = hashlib.sha256(spec.canonical_json().encode()).hexdigest()
    return [0.85] * 40 if d == better_digest else [0.68] * 40


shootout = arah.run_architecture_shootout(
    bert, better, score_spec, max_param_ratio=1.15, score_low=0.0, score_high=1.0
)
assert shootout.verdict == "candidate_wins"

# 2. 3-axis measurement-noise scaling & bottleneck attribution (CAP)
rng = np.random.default_rng(0)
x_clean = rng.normal(size=(64, 8))
y_clean = x_clean @ rng.normal(size=(8, 2))
noise_fit = arah.probe_noise_scaling(lambda x: x, x_clean, y_clean, operating_snr=1.0, seed=0)
three_axis = arah.diagnose_three_axis_bottleneck(
    noise_fit, operating_snr=1.0, capacity_gain_per_2x=0.01, data_gain_per_2x=0.01
)
assert noise_fit.fit_r2 > 0.9 and three_axis.noise_gain_per_2x > 0.0

# 3. Cross-model causal interface & permanent zero-hook readout folding (XFER)
q_orth, _ = np.linalg.qr(rng.normal(size=(6, 6)))
canon = rng.normal(size=(48, 6))
iface = arah.fit_causal_interface(canon @ q_orth, canon, interface_id="demo-abi")
u_dir = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
folded = arah.fold_self_gated_amplification(np.eye(6), u_dir, gamma=2.0)
assert iface.roundtrip_r2 > 0.999 and not folded.requires_runtime_hooks

# 4. Experimental Protocol Compiler & supply-chain provenance (CLAIM 6-7)
proto = ProtocolSpec(
    ProtocolKind.decision_only_reuse,
    GuaranteeType.online_fdr,
    "candidate <= baseline",
    0.05,
    "independent_paired_trials",
    max_gate_decisions=4,
)
cert = arah.compile_and_verify_protocol(
    proto,
    (
        ProtocolStep("p1", ActorRole.author, "propose", reads=(InfoChannel.practice,)),
        ProtocolStep(
            "g1",
            ActorRole.evaluator,
            "gate",
            reads=(InfoChannel.gate_raw,),
            writes=(InfoChannel.gate_decision,),
        ),
    ),
)
bom = arah.export_cyclonedx_ml_bom("arah-v1-demo", "1.0.0", "a" * 64)
assert cert.passed and bom["specVersion"] == "1.7"

# 5. Exact inverse compiler + turnkey authoring loop + 12-tool MCP server (SRC)
mod7 = FourierModAddCircuit(modulus_p=7)
ir = decompile_to_symbolic_ir(mod7, "mod_add_fourier", modulus_p=7)
recompiled = recompile_portable(ir, target="python")
assert recompiled.callable_program(5, 4) == 2

run = arah.AuthoringRun(arah.RunLimits(max_epochs=2, max_forward_passes=50), gate_threshold=0.75)
summary = arah.run_authoring_loop(
    run,
    lambda b: (
        {"action": "edit", "edit_family": "ridge_fit"} if b.epoch == 0 else {"action": "stop"}
    ),
    lambda a, _b: {
        "edit_family": a["edit_family"],
        "practice_metric": 0.95,
        "baseline_gate_scores": [0.30] * 32,
        "edit_gate_scores": [0.92] * 32,
        "matched_control_scores": {"matched_random": [0.32] * 32},
        "inference_only_scores": [0.35] * 32,
        "mechanical_edit_scores": [0.33] * 32,
        "forward_passes": 2,
    },
    protocol_spec=proto,
)
mcp = arah.ArahMCPServer()
resp = mcp.handle_request(
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "arah_ridge_fit",
            "arguments": {"X": [[1.0], [2.0], [3.0]], "Y": [[2.0], [4.0], [6.0]], "lambdas": 1e-8},
        },
    }
)
assert summary.n_committed == 1 and len(mcp.list_tools()) == 12
assert abs(json.loads(resp["result"]["content"][0]["text"])["weights"][0][0] - 2.0) < 1e-4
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
- **Out-of-core dissection, transplants, growth & merging (INH 7b).** Stream donor layers and sparse MoE blocks through strict RAM/VRAM staging budgets (`arah.stream_layers`, `arah.stream_moe_block`) with zero resident weight retention between blocks; dissect virtual QK/OV circuits, Schur spectral bounds, MoE router geometry, and Cheeger modularity with zero forward passes (`arah.donor.dissect_static_circuits`); ground and compare cross-family donor representations with Bayes-conflict routing (`arah.ground_donors`, `arah.compare_donors`); select units under grounded `Rationale` and matched controls (`arah.donor.select_donor_units`), verify local-equivalence transplants and surgical pruning ladders (`arah.donor.transplant`), grow networks with float-exact `widen_replicate`, `insert_identity_block`, and `permute_units` (`arah.donor.growth`), merge parents under Krogh–Vedelsby ambiguity checks (`arah.donor.merge`), and certify zero-donor standalone execution in an isolated `sys.meta_path` subprocess (`arah.certify_standalone_subprocess`).
- **Rebuildable edit algebra & benchmark harness (CORE 2b, BENCH).** Represent typed edits (`AddOp`, `ScaleOp`, `Rank1UpdateOp`, `ProjectOutOp`, `PruneMaskOp`, `WriteKeyOp`) that compile to bit-identical `Recipe`s (`arah.edit.compile_edit_recipe`) and compose multi-patch updates with automatic dependency-respecting reordering and conflict diagnosis (`arah.compose_patches`); evaluate authoring harnesses across built-in and external WSP tasks under single-use `HoldoutGuard` isolation and immutable `arah.PreRegisteredScorecard`s (`arah.run_benchmark_suite`).
- **Hardware target profiling, roofline & scheduling (TGT).** Profile models against named local/edge/datacenter presets (`arah.profile_model_on_target`), bound acceleration and compute/memory/PCIe regimes (`arah.tgt.amdahl_speedup_bound`, `arah.tgt.roofline_analysis`, `arah.tgt.successive_halving_budget`), compute exact minimum live-buffer DAG execution orders (`arah.minimum_live_buffer_schedule`), and certify step-aware mixed-precision switch schedules (`arah.plan_step_aware_precision`).
- **Architecture search, 3-axis noise & certified shortcuts (ARCH, CAP).** Declare multimodal `arah.ArchSpec` DAGs with typed structural operations (`ffn_to_glu`, `kq_svd_compress`, `mha_to_mla`, `add_ridge_skip`, `attach_exact_branch`, `insert_pocs_circuit`, `matched_random_arch_op`), diagnose attention-geometry barriers (`dobrushin_rank_collapse_diagnostic`, `linear_attention_rank_wall`, `sliding_window_truncation_bound`, `lse_lipschitz_check`), run matched-capacity shootouts (`arah.run_architecture_shootout`), partition Pareto frontiers strictly by verification equivalence class (`arah.ParetoArchive`), deploy margin-certified fast-path shortcuts (`arah.CertifiedShortcutRouter`), and quantify the 3rd scaling axis — measurement SNR — via `arah.probe_noise_scaling`, `compare_architecture_noise_robustness`, and `arah.diagnose_three_axis_bottleneck`.
- **Cross-model alignment, null-space imprinting & zero-hook dark folding (XFER).** Preflight representation geometry and attention-sink collapse (`audit_geometric_cleanliness`), align multi-layer trajectories with auto-whitened Procrustes (`arah.fit_procrustes_map`, `fit_trajectory_maps`) and reusable multi-capability causal interfaces (`arah.fit_causal_interface`, `compose_via_causal_interface`), imprint trajectories into recipient layers with Woodbury null-space protection and post-freeze strict-absence controls (`arah.imprint_trajectory_into_layers`, `preservation_plasticity_curve`, `imprint_multi_donor_joint_null_space`, `verify_strict_absence_transfer`), rotate RMSNorm residual blocks exactly (`arah.rotate_residual_block`), diagnose readout vs. reasoning bottlenecks (`arah.diagnose_readout_vs_reasoning`, `transfer_linear_probe`), and fold rank-1 self-gated amplification permanently into weights with zero runtime hooks (`arah.fold_self_gated_amplification`).
- **Formal theorems, protocol compiler & provenance interop (CLAIM 6–7).** Compile and trace-verify experimental evaluation transcripts against statistical protocols (`arah.compile_and_verify_protocol`), link Lean 4 and TorchLean proofs with axiom and staleness audits (`arah.LeanTheoremAdapter`, `TorchLeanAdapter`, `promote_formal_claim`), and export in-toto statements wrapped in DSSE envelopes (`arah.export_in_toto_statement`, `wrap_dsse_envelope`), CycloneDX 1.7 ML-BOMs without license fabrication (`arah.export_cyclonedx_ml_bom`), `ReportGuard`-backed Hugging Face model cards, and structured claim graphs.
- **Compiled/decompiled circuits, Statistical CEGIS, repair procedures & MCP agent harness (SRC).** Build exact zero-parameter geometric/constraint/Fourier circuits (`SE3FrameCircuit`, `POCSProjectionLayer`, `FourierModAddCircuit`), decompile circuits to compact `SymbolicProgramIR` and recompile portably (`arah.decompile_mod_add_circuit`, `decompile_to_symbolic_ir`, `recompile_portable`), repair contract counterexamples via McShane–Whitney Statistical CEGIS (`arah.run_cegis`), mine and transfer model-agnostic repair procedures across families (`arah.ProcedureLibrary`), and drive LLM-authored weight engineering through protocol-checked `arah.run_authoring_loop` and the sandboxed 12-tool JSON-RPC 2.0 `arah.ArahMCPServer`.

## What arah does not claim

- Rebuild determinism covers the weights, not forward kernels: the same weights can give different outputs on different hardware or library versions.
- Recipes with user code or transcendental constructions are flagged as not portable.
- The holdout guard is bookkeeping, not security.

## Roadmap

All 8 milestones and 16 pillars of **Arah v1** are shipped. The full architectural map, guarantees, and research references are in [`docs/roadmap.md`](docs/roadmap.md).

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
