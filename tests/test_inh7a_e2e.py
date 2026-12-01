"""End-to-end INH 7a donor compiler tests and off-POSIX lazy export verification."""

from __future__ import annotations

import dataclasses
import gc
import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import arah
from arah.compress import (
    AliasOf,
    Allocation,
    ArmOutcome,
    CandidateTable,
    Cast,
    CompressionPlan,
    Int4Group,
    Int8Channel,
    Keep,
    build_runtime,
    candidate_table,
    certify,
    commit_compiled,
    frontier,
    measure,
    random_allocation,
    read_compiled,
    select,
    verify_runtime_effective,
    write_compiled,
)
from arah.meter import DatasetRef, DoFLedger, ExposureLedger, item_digest, items_digest

# --------------------------------------------------------------------------- synthetic donor model

VOCAB_SIZE = 32
D_MODEL = 32
D_FF = 64
N_HEADS = 2
N_LAYERS = 3
BUDGET_BYTES = 16 * 1024 * 1024


class _TransformerBlock(nn.Module):
    def __init__(self, d_model: int = D_MODEL, d_ff: int = D_FF, n_heads: int = N_HEADS) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.o_proj(ctx)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class _SyntheticTransformer(nn.Module):
    """3-layer synthetic transformer with:
    - tied embeddings (``embed.weight`` and ``lm_head.weight`` share storage);
    - independent equal-content duplicates under unrelated names
      (``residual_gate.weight`` and ``output_scale.weight``, separate storages, identical bytes);
    - a read-without-effect parameter (``diag_probe``);
    - a never-read parameter (``unused_aux``).
    """

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.blocks = nn.ModuleList(
            [_TransformerBlock(D_MODEL, D_FF, N_HEADS) for _ in range(N_LAYERS)]
        )
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.residual_gate = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.output_scale = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.lm_head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.embed.weight  # shared-storage tie
        self.diag_probe = nn.Parameter(torch.zeros(D_MODEL))
        self.unused_aux = nn.Parameter(torch.zeros(D_MODEL))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        x = x + 0.1 * self.residual_gate(x) + 0.1 * self.output_scale(x)
        # Read diag_probe values through an ATen op whose result does not alter output bits.
        _ = self.diag_probe.sum()
        return self.lm_head(x)


def _make_seeded_reference() -> _SyntheticTransformer:
    g = torch.Generator(device="cpu").manual_seed(2026)
    model = _SyntheticTransformer()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name == "lm_head.weight":
                continue  # tied to embed.weight
            vals = torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.2
            p.copy_(vals)
        # Make block 0 FFN sensitive with a strong outlier row so Pareto allocation
        # clearly outperforms a matched-bytes random allocation on evaluation probes.
        model.blocks[0].fc1.weight.mul_(4.0)
        model.blocks[0].fc1.weight[0, 0] = 25.0
        model.blocks[0].fc2.weight.mul_(3.0)
        # Independent equal-content duplicate: separate storage, exact same bytes.
        model.output_scale.weight.copy_(model.residual_gate.weight.detach().clone())
        # Keep diag_probe non-zero so zero/bit-flip ablations genuinely change its values.
        model.diag_probe.copy_(torch.linspace(0.5, 1.5, D_MODEL))
        model.unused_aux.copy_(torch.linspace(-1.0, 1.0, D_MODEL))
    assert model.lm_head.weight is model.embed.weight
    assert model.output_scale.weight is not model.residual_gate.weight
    assert model.output_scale.weight.data_ptr() != model.residual_gate.weight.data_ptr()
    assert torch.equal(model.output_scale.weight, model.residual_gate.weight)
    model.eval()
    return model


def _build_plan_from_alloc(
    donor: arah.donor.Donor,
    alloc: Allocation,
    *,
    exclude: dict[str, str],
) -> CompressionPlan:
    plan = CompressionPlan(donor, root="state_dict", exclude=exclude).dedup_exact()
    for name, fmt in sorted(alloc.assignments.items()):
        if name in plan.assignments:
            continue  # preserve AliasOf from dedup_exact
        plan.assign(name, fmt, why=f"allocation {alloc.config_digest[:12]}")
    return plan


# --------------------------------------------------------------------------- full E2E test


def test_e2e_synthetic_donor(tmp_path: Path) -> None:
    """Full 9-step INH 7a donor compiler pipeline on a 3-layer synthetic transformer."""
    ref_model = _make_seeded_reference()
    ref_sd = ref_model.state_dict()
    assert ref_sd["lm_head.weight"].untyped_storage().data_ptr() == (
        ref_sd["embed.weight"].untyped_storage().data_ptr()
    )
    assert ref_sd["output_scale.weight"].untyped_storage().data_ptr() != (
        ref_sd["residual_gate.weight"].untyped_storage().data_ptr()
    )

    ckpt_path = tmp_path / "lightning_donor.ckpt"
    torch.save(
        {
            "state_dict": ref_sd,
            "ema": {
                "blocks.0.q_proj.weight": ref_model.blocks[0].q_proj.weight.detach().clone(),
                "blocks.1.q_proj.weight": ref_model.blocks[1].q_proj.weight.detach().clone(),
            },
            "optimizer_states": [
                {"step": torch.tensor(42, dtype=torch.int64), "exp_avg": torch.ones(8, 8)}
            ],
        },
        ckpt_path,
    )

    # ------------------------------------------------------------------ 1. Open unpinned -> pin
    with arah.donor.open(ckpt_path, digest=None, budget_bytes=BUDGET_BYTES) as unpinned:
        assert not unpinned.pinned
        roots = unpinned.roots()
        assert {"state_dict", "ema", "optimizer_states"} <= set(roots)
        pin = unpinned.pin()
        assert len(pin) == 64

    exclude_reasons = {
        "ema": "EMA shadow weights not used at runtime",
        "optimizer_states": "optimizer state not used at runtime",
    }

    with arah.donor.open(ckpt_path, digest=pin, budget_bytes=BUDGET_BYTES) as donor:
        assert donor.pinned
        assert donor.digest == pin

        # -------------------------------------------------------------- 2. Inspect + aliases
        with arah.donor.open(
            ckpt_path, digest=pin, budget_bytes=BUDGET_BYTES, root="state_dict"
        ) as scoped_donor:
            record = arah.donor.inspect(scoped_donor, seed=0)
            md = record.to_markdown()
            assert 0 < len(md) < 100_000
            assert "descriptive" in record.labels
            assert record.forward_passes_used == 0
            assert len(record.units) == len(scoped_donor.names())

            alias_report = scoped_donor.aliases()
            shared_groups = [g for g in alias_report.groups if g.kind == "shared_storage"]
            equal_groups = [g for g in alias_report.groups if g.kind == "equal_content"]
            assert any(
                set(g.members) == {"embed.weight", "lm_head.weight"} for g in shared_groups
            ), shared_groups
            assert any(
                set(g.members) == {"output_scale.weight", "residual_gate.weight"}
                for g in equal_groups
            ), equal_groups
            # Shared-storage ties must NOT be mislabelled equal_content, and vice versa.
            assert not any(
                "embed.weight" in g.members and "lm_head.weight" in g.members for g in equal_groups
            )
            assert not any(
                "output_scale.weight" in g.members and "residual_gate.weight" in g.members
                for g in shared_groups
            )
            gc.collect()
            assert scoped_donor.resident_bytes() == 0

        # -------------------------------------------------------------- 3. Convert to safetensors
        st_path = arah.donor.convert(
            donor, tmp_path / "donor_state.safetensors", to="safetensors", root="state_dict"
        )
        sidecar_path = st_path.with_suffix(".arah-convert.json")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert sidecar["source_digest"] == pin
        assert "ema" in sidecar["excluded_roots"]
        assert "optimizer_states" in sidecar["excluded_roots"]
        assert sidecar["aliases"] == {"embed.weight": ["embed.weight", "lm_head.weight"]}

        with arah.donor.open(
            st_path, digest=sidecar["dest_sha256"], budget_bytes=BUDGET_BYTES
        ) as st_donor:
            assert st_donor.pinned
            st_aliases = st_donor.aliases()
            assert any(
                g.kind == "equal_content"
                and set(g.members) == {"output_scale.weight", "residual_gate.weight"}
                for g in st_aliases.groups
            )
            assert "lm_head.weight" not in st_donor.names()
            gc.collect()
            assert st_donor.resident_bytes() == 0

        # -------------------------------------------------------------- 4. Pareto format search
        base_plan = CompressionPlan(donor, root="state_dict", exclude=exclude_reasons).dedup_exact()
        assert base_plan.assignments["state_dict.lm_head.weight"].kind == "alias_of"
        assert base_plan.assignments["state_dict.residual_gate.weight"].kind == "alias_of"

        cand_formats = [
            Keep(),
            Cast("bfloat16", compute_dtype="bfloat16"),
            Int8Channel(compute_dtype="float32"),
            Int4Group(group=32, compute_dtype="float32"),
        ]
        raw_table = candidate_table(base_plan, cand_formats)
        # Runtime compressed modules swap nn.Linear weights (excluding the tied embedding).
        linear_weight_names = {
            f"state_dict.{mod_path}.weight"
            for mod_path, submod in ref_model.named_modules()
            if isinstance(submod, nn.Linear) and mod_path != "lm_head"
        }
        filtered_rows = tuple(
            r
            for r in raw_table.rows
            if r.name in linear_weight_names or isinstance(r.fmt, (Keep, Cast, AliasOf))
        )
        table = CandidateTable(donor_digest=raw_table.donor_digest, rows=filtered_rows)
        front = frontier(table, points=5, include_replica=True)
        assert len(front) >= 2

        # Identify baseline replica (matching CompressionPlan.baseline_replica logic: all-Keep
        # or max-bytes / replica_plan). Build an explicit replica plan for clarity.
        replica_plan = CompressionPlan(
            donor, root="state_dict", exclude=exclude_reasons
        ).dedup_exact()
        for name in replica_plan.active_names:
            if name in replica_plan.assignments:
                continue
            info = donor.info(name)
            if len(info.shape) == 2 and name != "state_dict.embed.weight":
                replica_plan.assign(
                    name, Int8Channel(compute_dtype="float32"), why="baseline int8 replica"
                )
            else:
                replica_plan.assign(name, Keep(), why="baseline keep non-linear")
        front = frontier(table, points=5, include_replica=True, replica_plan=replica_plan)
        replica_alloc = next(
            a
            for a in front
            if all(a.assignments[n] == replica_plan.assignments[n] for n in a.assignments)
        )
        # Pick a compressed frontier point as the byte-matched template for the random arm.
        non_rep = [a for a in front if a.config_digest != replica_alloc.config_digest]
        target_like = min(non_rep, key=lambda a: abs(a.total_bytes - replica_alloc.total_bytes))
        rand_alloc = random_allocation(table, like=target_like, seed=11)

        # Build disjoint selection and evaluation probe datasets (with 4 eval clusters).
        probe_gen = torch.Generator(device="cpu").manual_seed(77)
        sel_tokens = torch.randint(0, VOCAB_SIZE, (4, 6), generator=probe_gen)
        eval_clusters = {
            f"c{i}": torch.randint(0, VOCAB_SIZE, (2, 6), generator=probe_gen) for i in range(4)
        }
        sel_bytes = [sel_tokens[i].numpy().tobytes() for i in range(sel_tokens.shape[0])]
        eval_bytes = [
            f"{k}:".encode() + t.numpy().tobytes() for k, t in sorted(eval_clusters.items())
        ]
        sel_ids = frozenset(item_digest(b) for b in sel_bytes)
        eval_ids = frozenset(item_digest(b) for b in eval_bytes)
        assert sel_ids.isdisjoint(eval_ids)

        probe_sel = DatasetRef("sel_probes", "selection", items_digest(sel_ids), len(sel_ids))
        probe_eval = DatasetRef("eval_probes", "evaluation", items_digest(eval_ids), len(eval_ids))

        # Save & reload ExposureLedger so label() yields "fresh-to-author" (not session-unverified).
        ledger_path = tmp_path / "exposure.json"
        init_ledger = ExposureLedger()
        init_ledger.register(probe_sel, sel_ids)
        init_ledger.register(probe_eval, eval_ids)
        init_ledger.save(ledger_path)
        ledger = ExposureLedger.load(ledger_path)

        with torch.no_grad():
            ref_sel_out = ref_model(sel_tokens)
            ref_eval_out = {k: ref_model(tok) for k, tok in eval_clusters.items()}

        def _fidelity_metric(model: nn.Module, ref: DatasetRef) -> float | dict[str, float]:
            with torch.no_grad():
                if ref.name == probe_sel.name:
                    y = model(sel_tokens)
                    err = float((y - ref_sel_out).pow(2).mean().item())
                    return 1.0 / (1.0 + err)
                out: dict[str, float] = {}
                for ck, tok in sorted(eval_clusters.items()):
                    y = model(tok)
                    err = float((y - ref_eval_out[ck]).pow(2).mean().item())
                    out[ck] = 1.0 / (1.0 + err)
                return out

        arm_counter = 0

        def _build_arm_runtime(alloc: Allocation) -> nn.Module:
            nonlocal arm_counter
            arm_counter += 1
            p = _build_plan_from_alloc(donor, alloc, exclude=exclude_reasons)
            c, pk = certify(p)
            d = tmp_path / f"arm_{arm_counter}"
            art = write_compiled(p, c, d, packed=pk)
            return build_runtime(_SyntheticTransformer, art, device="cpu")

        # Meter every arm's root forward passes via arah.with_budget.
        anchor = nn.Identity()
        arms: list[ArmOutcome] = []
        with arah.with_budget(anchor, forward=200) as meter:
            arms.append(
                measure(
                    replica_alloc,
                    name="replica",
                    build=_build_arm_runtime,
                    probe_sel=probe_sel,
                    probe_eval=probe_eval,
                    metric=_fidelity_metric,
                    meter=meter,
                    ledger=ledger,
                )
            )
            for idx, alloc in enumerate(non_rep):
                arms.append(
                    measure(
                        alloc,
                        name=f"frontier_{idx}",
                        build=_build_arm_runtime,
                        probe_sel=probe_sel,
                        probe_eval=probe_eval,
                        metric=_fidelity_metric,
                        meter=meter,
                        ledger=ledger,
                    )
                )
            arms.append(
                measure(
                    rand_alloc,
                    name="random",
                    build=_build_arm_runtime,
                    probe_sel=probe_sel,
                    probe_eval=probe_eval,
                    metric=_fidelity_metric,
                    meter=meter,
                    ledger=ledger,
                )
            )
            assert meter.count == len(arms) * (1 + len(eval_clusters))

        role_label = ledger.label(probe_eval, donor.exposure)
        assert role_label.label == "fresh-to-author"

        dof = DoFLedger()
        dof.author_choice("points", 5, "number of Pareto frontier vertices evaluated")
        selection = select(
            arms,
            rule="min_bytes_no_worse_than_replica",
            noise_units=1e-4,
            seed=0,
            n_boot=200,
            dof=dof,
            exposure_label=role_label.label,
        )
        assert selection.capture_fraction is not None
        assert selection.exposure_label == "fresh-to-author"
        assert selection.config_digest == selection.picked.alloc_digest

        # ------------------------------------------------------ 5. Certify, write, load, verify
        alloc_by_digest = {a.config_digest: a for a in (*front, rand_alloc)}
        picked_alloc = alloc_by_digest[selection.config_digest]
        final_plan = _build_plan_from_alloc(donor, picked_alloc, exclude=exclude_reasons)
        cert_raw, packed = certify(final_plan)
        assert cert_raw.unaccounted == ()
        assert cert_raw.partition_exact is True
        assert cert_raw.donor_total_params == cert_raw.accounted_params
        assert cert_raw.runtime_effective is False

        art_dir = tmp_path / "compiled_raw"
        write_compiled(final_plan, cert_raw, art_dir, packed=packed)
        artifact = read_compiled(art_dir, verify="full")
        runtime = build_runtime(_SyntheticTransformer, artifact, device="cpu")
        assert verify_runtime_effective(runtime, artifact) is True
        assert runtime.lm_head.weight is runtime.embed.weight

        # Record runtime_effective=True on the certificate after bit-for-bit verification.
        cert = dataclasses.replace(cert_raw, runtime_effective=True)
        verified_dir = tmp_path / "compiled_verified"
        write_compiled(final_plan, cert, verified_dir, packed=packed)
        verified_artifact = read_compiled(verified_dir, verify="full")
        assert verified_artifact.certificate.runtime_effective is True
        assert verified_artifact.certificate.unaccounted == ()
        assert verified_artifact.certificate.partition_exact is True

        # -------------------------------------------------------------- 6. certify_training_free
        probe_input = eval_clusters["c0"]

        def _load_and_forward() -> torch.Tensor:
            reloaded = read_compiled(verified_dir, verify="full")
            rt_local = build_runtime(_SyntheticTransformer, reloaded, device="cpu")
            with torch.no_grad():
                _ = rt_local(probe_input)
                return runtime(probe_input)

        tf_verdict = arah.certify_training_free(_load_and_forward, model=runtime)
        assert tf_verdict.verdict == "no-training-observed"
        assert tf_verdict.optimizer_steps == 0
        assert tf_verdict.backward_calls == 0
        assert tf_verdict.grad_calls == 0
        assert tf_verdict.weights_changed == ()

        # -------------------------------------------------------------- 7. trace_reach
        reach = arah.trace_reach(
            runtime, lambda: runtime(probe_input), max_ablations=200, deterministic=True
        )
        assert "embed.weight" in reach.reached
        assert any(name.startswith("blocks.0.") for name in reach.reached)
        assert "diag_probe" in reach.read_without_effect
        assert "unused_aux" in reach.never_read

        # -------------------------------------------------------------- 8. commit_compiled
        store_dir = tmp_path / "arah_store"
        store_dir.mkdir()
        with arah.Store.init(store_dir) as store:
            commit_id = commit_compiled(
                store,
                verified_artifact,
                "compile 3-layer synthetic transformer donor",
                author="alice",
            )
            commit_obj = store.commit(commit_id)
            assert "inh.compile" in commit_obj.extensions
            assert len(commit_obj.extensions["inh.compile"]) == 64
            assert store.fsck(full=True).ok

        # -------------------------------------------------------------- 9. Final invariants
        gc.collect()
        assert cert.unaccounted == ()
        assert cert.partition_exact is True
        assert cert.runtime_effective is True
        assert selection.capture_fraction is not None
        assert selection.exposure_label == "fresh-to-author"
        assert donor.resident_bytes() == 0


# --------------------------------------------------------------------------- off-POSIX lazy exports


def test_off_posix_lazy_exports_and_public_surface() -> None:
    """``import arah`` works off-POSIX (no fcntl, no POSIX O_* flags) with zero side effects
    and exposes ``donor``, ``compress``, ``with_budget``, ``trace_reach``, and
    ``certify_training_free`` lazily."""
    code_off_posix = """
import os, sys
import torch.nn.modules.module as M

sys.modules["fcntl"] = None
for attr in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC", "O_DIRECTORY"):
    if hasattr(os, attr):
        delattr(os, attr)

hook_names = [n for n in dir(M) if n.startswith("_global_") and n.endswith("_hooks")]
hooks_before = {n: len(getattr(M, n)) for n in hook_names}

import arah

hooks_after = {n: len(getattr(M, n)) for n in hook_names}
assert hooks_before == hooks_after, (hooks_before, hooks_after)

forbidden = (
    "arah.store",
    "arah.store.repo",
    "arah.edit",
    "arah.history",
    "arah.donor.handle",
    "arah.donor.convert",
    "arah.donor.inspect",
    "arah.compress.artifact",
    "arah.compress.certificate",
    "arah.compress.plan",
    "arah.compress.runtime",
    "arah.compress.pareto",
    "arah.meter",
    "arah.reach",
    "arah.training_free",
)
loaded_bad = [m for m in forbidden if m in sys.modules]
assert not loaded_bad, loaded_bad

for name in ("donor", "compress", "with_budget", "trace_reach", "certify_training_free"):
    assert name in arah.__all__, name
    assert name in dir(arah), name

# Platform-neutral lazy exports succeed off-POSIX.
from arah import compress, donor, trace_reach, with_budget
assert arah.donor is donor
assert arah.compress is compress
assert arah.with_budget is with_budget
assert arah.trace_reach is trace_reach

# Accessing POSIX-only entry points raises UnsupportedPlatformError cleanly.
for getter in (
    lambda: arah.Store,
    lambda: arah.certify_training_free,
    lambda: arah.compress.write_compiled,
):
    try:
        getter()
    except arah.errors.UnsupportedPlatformError:
        pass
    else:
        raise AssertionError("expected UnsupportedPlatformError")

print("ok")
"""
    res = subprocess.run(
        [sys.executable, "-c", code_off_posix],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res.returncode == 0, (res.stdout, res.stderr)
    assert res.stdout.strip() == "ok"

    # Normal POSIX process: all five new exports import cleanly via `from arah import ...`.
    code_posix = """
from arah import certify_training_free, compress, donor, trace_reach, with_budget
import arah

assert arah.donor is donor
assert arah.compress is compress
assert arah.with_budget is with_budget
assert arah.trace_reach is trace_reach
assert arah.certify_training_free is certify_training_free
assert callable(with_budget)
assert callable(trace_reach)
assert callable(certify_training_free)
assert callable(donor.open)
assert callable(compress.certify)
print("ok")
"""
    res2 = subprocess.run(
        [sys.executable, "-c", code_posix],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res2.returncode == 0, (res2.stdout, res2.stderr)
    assert res2.stdout.strip() == "ok"
