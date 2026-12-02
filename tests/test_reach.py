"""Reach tracing: which weights a forward pass reads, and which of those change its output."""

from __future__ import annotations

import threading
import time
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import fx, nn
from torch.overrides import TorchFunctionMode, _get_current_function_mode_stack
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

import arah
from arah import digest, drift, records, weight
from arah.errors import ArahError, ReachError
from arah.reach import ReachRatio, ReachReport, authored_to_inherited, trace_reach
from arah.recipe import eye, full, imported

X = torch.tensor([[1.0, -2.0, 3.0], [0.5, 0.25, -1.0]])
LOG: list[float] = []


def _digests(m: nn.Module) -> dict[str, str]:
    named = [*m.named_parameters(remove_duplicate=False), *m.named_buffers()]
    return {n: digest(t.detach()) for n, t in named}


def _versionless_clean() -> None:
    assert _get_current_function_mode_stack() == []
    assert _get_current_dispatch_mode_stack() == []


class Three(nn.Module):
    """A used branch, a logging-only buffer and an unused parameter."""

    def __init__(self) -> None:
        super().__init__()
        self.used = nn.Linear(3, 2)
        self.register_buffer("scale", torch.tensor([2.0, 3.0, 4.0]))
        self.unused = nn.Parameter(torch.ones(3))
        # the log lives outside the model: a list on it would be model state that the
        # forward mutates, which reach tracing refuses

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        LOG.append(float((x * self.scale).abs().mean()))  # read, logged, discarded
        return self.used(x)


def test_three_classes() -> None:
    m = Three()
    before = _digests(m)
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("used.weight", "used.bias")
    assert rep.read_without_effect == ("scale",)
    assert rep.never_read == ("unused",)
    assert rep.label == "measured on these inputs"
    assert len(rep.inputs_digest) == 64
    assert _digests(m) == before
    _versionless_clean()


def test_mode_stack_clean_after() -> None:
    m = Three()
    trace_reach(m, lambda: m(X), max_ablations=8)
    _versionless_clean()

    def boom() -> torch.Tensor:
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"):
        trace_reach(m, boom, max_ablations=8)
    _versionless_clean()


def test_weights_bit_identical_after_ablation() -> None:
    class Net(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(eye(3), why="identity", author="alice")
            self.b = weight(full(0.5, (3,)), why="offset", author="alice")
            self.z = weight(full(0.0, (3,)), why="silent", author="alice")

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.w + self.b + x * self.z  # z is all zero but still reached

    m = Net()
    before = _digests(m)
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("w", "b", "z")  # zeroing z changes nothing; the flip finds it
    assert _digests(m) == before
    assert drift(m) == []

    calls = 0

    def flaky() -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls == 4:  # the first ablated forward
            raise KeyboardInterrupt
        return m(X)

    with pytest.raises(KeyboardInterrupt):
        trace_reach(m, flaky, max_ablations=8)
    assert _digests(m) == before
    assert drift(m) == []
    _versionless_clean()


class Mixed(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.donor = weight(
            imported(torch.arange(12.0).reshape(4, 3), "donor table"), why="donor", author="a"
        )
        self.head = weight(eye(3), why="authored head", author="alice")
        self.skip = weight(full(1.0, (5,)), why="unused", author="alice")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.head @ self.donor.T


def test_ratio() -> None:
    m = Mixed()
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("donor", "head")
    r = authored_to_inherited(rep.reached, records(m))
    assert r == ReachRatio(authored=9, computed=0, inherited=12, unrecorded=())
    assert r.ratio == Fraction(9, 12)

    lin = nn.Linear(3, 3)
    plain = authored_to_inherited(("weight",), records(lin))
    assert plain.unrecorded == ("weight",)
    assert plain.ratio is None  # nothing reached is inherited: undefined, not zero
    with pytest.raises(ReachError):
        authored_to_inherited("donor", records(m))


# ---- precision: values read, not metadata


class Meta(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(3, 3))
        self.shape_only = nn.Parameter(torch.randn(3, 3))
        self.view_only = nn.Parameter(torch.randn(3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.shape_only.shape[0] + self.shape_only.size(1) + self.shape_only.numel()
        pad = torch.zeros_like(self.shape_only)  # metadata only
        _ = self.view_only.t()  # a view, never read
        return F.linear(x, self.w) * n + pad.sum()


def test_metadata_and_views_are_never_read() -> None:
    m = Meta()
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("w",)
    assert rep.never_read == ("shape_only", "view_only")


def test_functional_data_and_buffer_reads() -> None:
    class Fn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Parameter(torch.randn(3, 3))
            self.c = nn.Parameter(torch.randn(3))
            self.register_buffer("mask", torch.tensor([1.0, 0.0, 1.0]))
            self.register_buffer("idle", torch.ones(3), persistent=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.a) + self.c.data * self.mask

    m = Fn()
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("a", "c", "mask")
    assert rep.never_read == ("idle",)


def test_discarded_module_output_is_read_without_effect() -> None:
    class Probe(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.main = nn.Linear(3, 3)
            self.probe = nn.Linear(3, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.probe(x)  # computed, then thrown away
            return self.main(x)

    m = Probe()
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("main.weight", "main.bias")
    assert rep.read_without_effect == ("probe.weight", "probe.bias")


def test_compiled_region_is_traced() -> None:
    m = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    m.register_buffer("unused", torch.ones(2))
    compiled = torch.compile(m, backend="inductor")
    compiled(X)  # warm: the compiled graph is cached before tracing
    rep = trace_reach(m, lambda: compiled(X), max_ablations=8)
    assert rep.reached == ("0.weight", "0.bias", "2.weight", "2.bias")
    assert rep.never_read == ("unused",)


def test_tied_weights_are_one_group() -> None:
    class Tied(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(5, 3)
            self.head = nn.Linear(3, 5, bias=False)
            self.head.weight = self.emb.weight

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.head(torch.ones(ids.shape[0], 3))  # reads the tie through head only

    m = Tied()
    ids = torch.tensor([0, 1])
    rep = trace_reach(m, lambda: m(ids), max_ablations=8)
    assert rep.reached == ("emb.weight",)  # the group's first name; arah.aliases has the rest
    assert arah.aliases(m) == {"emb.weight": ("head.weight",)}


def test_packed_storage_is_resolved_by_byte_range() -> None:
    class Packed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            flat = torch.randn(18)
            self.q = nn.Parameter(flat[:9].view(3, 3))
            self.k = nn.Parameter(flat[9:].view(3, 3))  # same storage, other bytes

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.q

    m = Packed()
    assert m.q.untyped_storage().data_ptr() == m.k.untyped_storage().data_ptr()
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("q",)
    assert rep.never_read == ("k",)


class Branch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pos = nn.Linear(3, 1)
        self.neg = nn.Linear(3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pos(x) if bool(x.sum() > 0) else self.neg(x)


def test_reach_is_per_probe_set() -> None:
    m = Branch()
    up, down = torch.ones(1, 3), -torch.ones(1, 3)
    a = trace_reach(m, lambda: m(up), max_ablations=8)
    b = trace_reach(m, lambda: m(down), max_ablations=8)
    assert a.reached == ("pos.weight", "pos.bias")
    assert b.reached == ("neg.weight", "neg.bias")
    assert a.inputs_digest != b.inputs_digest
    again = trace_reach(m, lambda: m(torch.ones(1, 3)), max_ablations=8)
    assert again.inputs_digest == a.inputs_digest  # the digest is of values, not objects
    # an input made inside run (torch.tensor from Python numbers) is digested too
    c = trace_reach(m, lambda: m(torch.tensor([[1.0, 1.0, 1.0]])), max_ablations=8)
    d = trace_reach(m, lambda: m(torch.tensor([[1.0, 1.0, 2.0]])), max_ablations=8)
    assert c.inputs_digest != d.inputs_digest


def test_ablate_false_lists_every_read_tensor_as_unablated() -> None:
    m = Three()
    rep = trace_reach(m, lambda: m(X), ablate=False, max_ablations=0)
    assert rep.read_unablated == ("used.weight", "used.bias", "scale")
    assert rep.reached == ()
    assert rep.read_without_effect == ()
    assert rep.never_read == ("unused",)
    assert "not ablated" in rep.label


def test_tuple_outputs() -> None:
    m = Three()
    rep = trace_reach(m, lambda: (m(X), (m(2 * X),)), max_ablations=8)
    assert rep.reached == ("used.weight", "used.bias")
    with pytest.raises(ReachError, match="tensor"):
        trace_reach(m, lambda: (m(X), 3), max_ablations=8)  # type: ignore[arg-type,return-value]


# ---- refusals


def test_raw_reads_without_an_aten_op_are_reads() -> None:
    class Raw(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n = nn.Parameter(torch.randn(3))
            self.t = nn.Parameter(torch.randn(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            n = torch.from_numpy(self.n.detach().numpy().copy())  # no aten op reads n
            return x * n + sum(self.t.tolist())  # nor t

    m = Raw()
    rep = trace_reach(m, lambda: m(X), ablate=False, max_ablations=0)
    assert rep.read_unablated == ("n", "t")
    assert trace_reach(m, lambda: m(X), max_ablations=8).reached == ("n", "t")


def test_blind_spot_is_refused_not_misreported() -> None:
    class Threaded(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            box: list[torch.Tensor] = []
            worker = threading.Thread(target=lambda: box.append(x * self.w))
            worker.start()
            worker.join()
            return box[0]  # the read ran on another thread: the tracer is thread-local

    m = Threaded()
    # without ablation the tracer cannot know: a documented blind spot
    assert trace_reach(m, lambda: m(X), ablate=False, max_ablations=0).never_read == ("w",)
    before = _digests(m)
    with pytest.raises(ReachError) as e:
        trace_reach(m, lambda: m(X), max_ablations=8)
    assert e.value.code == "reach.blind_spot"
    assert _digests(m) == before


def test_state_mutating_run_is_refused() -> None:
    m = nn.BatchNorm1d(3)  # train mode updates running stats in place
    before = _digests(m)
    with pytest.raises(ReachError, match="in place") as e:
        trace_reach(m, lambda: m(X), max_ablations=8)
    assert e.value.code == "reach.mutated"
    assert e.value.hint is not None
    assert "eval()" in e.value.hint
    assert _digests(m) == before  # refused before the write
    m.eval()
    assert trace_reach(m, lambda: m(X), max_ablations=8).reached


def test_nondeterministic_run_is_refused() -> None:
    m = nn.Sequential(nn.Linear(3, 3), nn.Dropout(0.5))
    with pytest.raises(ReachError) as e:
        trace_reach(m, lambda: m(X), max_ablations=8)
    assert e.value.code == "reach.nondeterministic"


def test_budget_is_partial_not_all_or_nothing() -> None:
    m = Three()
    # Determinism check and blind-spot flip are internal integrity checks NOT deducted from
    # max_ablations: max_ablations=1 ablates 1 group (used.weight) and leaves the rest unablated.
    rep = trace_reach(m, lambda: m(X), max_ablations=1)
    assert rep.reached == ("used.weight",)
    assert rep.read_unablated == ("used.bias", "scale")
    assert "not ablated" in rep.label
    # max_ablations=0 with ablate=True still runs integrity checks; read groups stay unablated
    rep0 = trace_reach(m, lambda: m(X), max_ablations=0)
    assert rep0.reached == ()
    assert rep0.read_unablated == ("used.weight", "used.bias", "scale")
    # a subset of groups, named by any alias
    sub = trace_reach(m, lambda: m(X), max_ablations=8, groups=["scale"])
    assert sub.read_without_effect == ("scale",)
    assert sub.read_unablated == ("used.weight", "used.bias")
    with pytest.raises(ReachError, match="nope"):
        trace_reach(m, lambda: m(X), max_ablations=8, groups=["nope"])
    # a deadline already passed: nothing beyond the traced forward runs
    with pytest.raises(ReachError) as e:
        trace_reach(m, lambda: m(X), max_ablations=8, deadline=time.monotonic() - 1)
    assert e.value.code == "reach.budget"

    class Allowance:
        """Stands in for INH's ForwardBudget: any object with spend() -> bool."""

        def __init__(self, n: int) -> None:
            self.n = n

        def spend(self) -> bool:
            self.n -= 1
            return self.n >= 0

    # Allowance insufficient for determinism + blind-spot flip raises reach.budget
    with pytest.raises(ReachError) as e_al:
        trace_reach(m, lambda: m(X), max_ablations=8, allowance=Allowance(1))
    assert e_al.value.code == "reach.budget"

    # Allowance(3) covers 2 integrity forwards + 1 ablation forward
    a = Allowance(3)
    rep = trace_reach(m, lambda: m(X), max_ablations=8, allowance=a)
    assert rep.reached == ("used.weight",)
    assert rep.read_unablated == ("used.bias", "scale")
    assert a.n < 0


def test_max_ablations_four_on_four_groups_ablates_all_four() -> None:
    # 4 read groups (2 Linear layers: weight+bias) + 1 unused buffer (triggers blind-spot flip)
    class FourGroups(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(3, 3)
            self.l2 = nn.Linear(3, 2)
            self.register_buffer("unused_buf", torch.ones(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(self.l1(x))

    m = FourGroups()
    before = _digests(m)
    rep = trace_reach(m, lambda: m(X), max_ablations=4)
    assert rep.reached == ("l1.weight", "l1.bias", "l2.weight", "l2.bias")
    assert rep.never_read == ("unused_buf",)
    assert rep.read_unablated == ()
    assert rep.label == "measured on these inputs"
    assert _digests(m) == before


def test_hierarchical_group_depth_scales_to_many_tensors() -> None:
    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(3, 3)
            self.fc2 = nn.Linear(3, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(torch.relu(self.fc1(x))) + x

    class DeepNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # 6 active blocks (24 tensors), 1 discarded (4 tensors), 1 unused (4 tensors)
            self.blocks = nn.ModuleList([Block() for _ in range(8)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for i in range(6):
                h = self.blocks[i](h)
            _ = self.blocks[6](h)  # read, then discarded -> read_without_effect
            return h  # blocks.7 is never read

    m = DeepNet().eval()
    before = _digests(m)
    # 28 read tensors grouped at depth=2 ("blocks.0" .. "blocks.6") -> only 7 module buckets!
    # Active buckets take 1 zero-ablation each (6); discarded bucket takes zero+flip (2) => 8 total!
    rep = trace_reach(m, lambda: m(X), max_ablations=8, group_depth=2)
    assert rep.group_depth == 2
    assert rep.read_unablated == ()
    assert len(rep.reached) == 24
    assert all(name.startswith(tuple(f"blocks.{i}." for i in range(6))) for name in rep.reached)
    assert len(rep.read_without_effect) == 4
    assert all(name.startswith("blocks.6.") for name in rep.read_without_effect)
    assert len(rep.never_read) == 4
    assert all(name.startswith("blocks.7.") for name in rep.never_read)
    assert _digests(m) == before

    # Works with snapshot_bytes=0 (flip-only grouped ablation) as well
    rep_flip = trace_reach(m, lambda: m(X), max_ablations=7, group_depth=2, snapshot_bytes=0)
    assert rep_flip.reached == rep.reached
    assert rep_flip.read_without_effect == rep.read_without_effect
    assert rep_flip.never_read == rep.never_read
    assert _digests(m) == before

    # Invalid group_depth rejected
    for bad_depth in (0, -1, True, 1.5, "2"):
        with pytest.raises(ReachError):
            trace_reach(m, lambda: m(X), max_ablations=4, group_depth=bad_depth)  # type: ignore[arg-type]


def test_max_ablations_and_arguments() -> None:
    m = Three()
    for bad in (
        {"max_ablations": -1},
        {"max_ablations": True},
        {"ablate": 1},
        {"deadline": "soon"},
        {"groups": "scale"},
        {"snapshot_bytes": -1},
        {"allowance": object()},
    ):
        kw: dict[str, object] = {"max_ablations": 8, **bad}
        with pytest.raises(ReachError):
            trace_reach(m, lambda: m(X), **kw)  # type: ignore[arg-type]
    with pytest.raises(ReachError):
        trace_reach(m, "not callable", max_ablations=8)  # type: ignore[arg-type]
    with pytest.raises(ReachError):
        trace_reach("not a model", lambda: m(X), max_ablations=8)  # type: ignore[arg-type]
    with torch.device("meta"):
        meta = nn.Linear(3, 3)
    with pytest.raises(ReachError, match="meta"):
        trace_reach(meta, lambda: meta(X), max_ablations=8)
    assert issubclass(ReachError, ArahError)


def test_report_is_strict() -> None:
    d = "0" * 64
    ReachReport(("a",), ("b",), ("c",), d)
    with pytest.raises(ReachError, match="more than one"):
        ReachReport(("a",), ("a",), (), d)
    with pytest.raises(ReachError):
        ReachReport(["a"], (), (), d)  # type: ignore[arg-type]
    with pytest.raises(ReachError):
        ReachReport((), (), (), "xyz")
    with pytest.raises(ReachError):
        ReachReport((), (), (), d, label="")
    with pytest.raises(ReachError, match="more than one"):
        ReachReport(("a",), (), (), d, pointer_only=("a",))
    r = ReachReport((), (), (), d, pointer_only=("p",), read_unablated=("u",), error=("e",))
    assert (r.pointer_only, r.read_unablated, r.error) == (("p",), ("u",), ("e",))


@pytest.mark.cuda
def test_cuda_model() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    m = Three().cuda()
    x = X.cuda()
    before = _digests(m)
    rep = trace_reach(m, lambda: m(x), max_ablations=8)
    assert rep.reached == ("used.weight", "used.bias")
    assert rep.read_without_effect == ("scale",)
    assert _digests(m) == before


# ---- why a dispatch mode: what the alternatives catch (evidence for the design)


def test_mechanism_function_mode_counts_metadata_as_reads() -> None:
    m = Meta()
    seen: set[str] = set()
    ids = {id(t): n for n, t in m.named_parameters()}

    class Spy(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
            for a in [*args, *(kwargs or {}).values()]:
                if isinstance(a, torch.Tensor) and id(a) in ids:
                    seen.add(ids[id(a)])
            return func(*args, **(kwargs or {}))

    with Spy():
        m(X)
    assert seen == {"w", "shape_only", "view_only"}  # .shape/.size/zeros_like/.t() all count


def test_mechanism_module_hooks_miss_cross_module_reads() -> None:
    class Cross(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(3, 3)
            self.b = nn.Linear(3, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(self.a(x), self.b.weight)  # b's forward never runs

    m = Cross()
    ran: set[str] = set()
    for name, sub in m.named_children():
        sub.register_forward_hook(lambda mod, i, o, name=name: ran.add(name))
    m(X)
    assert ran == {"a"}
    assert trace_reach(m, lambda: m(X), max_ablations=8).reached == (
        "a.weight",
        "a.bias",
        "b.weight",
    )


def test_mechanism_fx_cannot_follow_data_dependent_branches() -> None:
    with pytest.raises(fx.proxy.TraceError):
        fx.symbolic_trace(Branch())


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_torchscript_is_traced() -> None:
    m = torch.jit.script(Three().used)  # scripted modules run through the dispatcher
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("weight", "bias")


def test_writes_and_replacements_in_run_are_refused() -> None:
    class Writes(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.w.data.mul_(1.0)  # a write through .data, even of the same values
            return x * self.w

    m = Writes()
    with pytest.raises(ReachError, match="writes w in place") as e:
        trace_reach(m, lambda: m(X), max_ablations=8)
    assert e.value.code == "reach.mutated"

    class Replaces(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.w = nn.Parameter(torch.ones(3))
            return x * self.w

    r = Replaces()
    original = r.w
    with pytest.raises(ReachError, match="w") as e:
        trace_reach(r, lambda: r(X), max_ablations=8)
    assert e.value.code == "reach.mutated"
    assert r.w is original  # the replacement is reverted before the raise
    assert list(r._parameters) == ["w"]


def test_frozen_compiled_graph_still_ablates() -> None:
    m = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    with torch._inductor.config.patch(freezing=True):
        compiled = torch.compile(m, backend="inductor")

        def run() -> torch.Tensor:
            with torch.no_grad():
                return compiled(X)

        run()  # weights now folded into the compiled graph as constants
        rep = trace_reach(m, run, max_ablations=8)
    assert rep.reached == ("0.weight", "0.bias", "2.weight", "2.bias")


def test_backward_into_the_weights_is_refused() -> None:
    m = Three()

    def train_step() -> torch.Tensor:
        out = m(X)
        out.sum().backward()
        return out.detach()

    with pytest.raises(ReachError, match=r"\.grad") as e:
        trace_reach(m, train_step, max_ablations=8)
    assert e.value.code == "reach.mutated"
    assert all(p.grad is None for p in m.parameters())  # the new .grad is taken back


# ---- the invariant: trace_reach returns the model byte-identical, or raises


def _state_of(m: nn.Module) -> dict[str, tuple[int, str]]:
    sd = m.state_dict(keep_vars=True)
    return {k: (id(v), digest(v.detach())) for k, v in sd.items()}


def test_numpy_write_is_restored_and_named() -> None:
    class NumpyWrite(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))
            self.register_buffer("c", torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.c.numpy()[0] += 1  # no aten op: only the digest check sees it
            return x * self.w

    m = NumpyWrite()
    before = _state_of(m)
    with pytest.raises(ReachError, match="'c'") as e:
        trace_reach(m, lambda: m(X), max_ablations=8)
    assert e.value.code == "reach.mutated"
    assert _state_of(m) == before

    # over the snapshot budget there is no copy to restore from: refused loudly
    m = NumpyWrite()
    with pytest.raises(ReachError, match="could not restore") as e:
        trace_reach(m, lambda: m(X), max_ablations=8, snapshot_bytes=0)
    assert e.value.code == "reach.mutated"


def test_data_assignment_is_reverted() -> None:
    class DataAssign(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.w.data = self.w.data * 2
            return x * self.w

    m = DataAssign()
    ptr = m.w.data_ptr()
    before = _state_of(m)
    with pytest.raises(ReachError, match="'w'") as e:
        trace_reach(m, lambda: m(X), max_ablations=8)
    assert e.value.code == "reach.mutated"
    assert _state_of(m) == before
    assert m.w.data_ptr() == ptr  # the original storage is back, not just its values


def test_write_only_on_the_ablated_branch_is_refused_and_restored() -> None:
    class Branchy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.g = nn.Parameter(torch.ones(3))
            self.register_buffer("cnt", torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if bool((self.g > 0).all()):
                return x * self.g
            self.cnt.add_(1)  # runs only when g is ablated
            return x * 0

    m = Branchy()
    before = _state_of(m)
    with pytest.raises(ReachError, match="cnt") as e:
        trace_reach(m, lambda: m(X), max_ablations=8)
    assert e.value.code == "reach.mutated"
    assert _state_of(m) == before


def test_plain_tensor_attribute_writes_are_refused() -> None:
    class Cache(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))
            self.cache = torch.zeros(3)  # not registered: audit's unchecked_state

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.cache.copy_(x[0])
            return x * self.w

    m = Cache()
    with pytest.raises(ReachError, match="cache") as e:
        trace_reach(m, lambda: m(X), max_ablations=8)
    assert e.value.code == "reach.mutated"
    assert torch.equal(m.cache, torch.zeros(3))

    class Rebind(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))
            self.hist = [torch.zeros(1)]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.hist.append(x.sum().reshape(1))
            return x * self.w

    r = Rebind()
    hist = r.hist
    with pytest.raises(ReachError, match="hist"):
        trace_reach(r, lambda: r(X), max_ablations=8)
    assert r.hist is hist
    assert len(hist) == 1


def test_interrupt_mid_ablation_leaves_the_model_identical() -> None:
    m = Three()
    before = _state_of(m)
    calls = 0

    def run() -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls == 5:
            raise KeyboardInterrupt
        return m(X)

    with pytest.raises(KeyboardInterrupt):
        trace_reach(m, run, max_ablations=8)
    assert _state_of(m) == before


def test_flip_only_ablation_under_a_zero_snapshot_budget() -> None:
    m = Three()
    before = _state_of(m)
    rep = trace_reach(m, lambda: m(X), max_ablations=8, snapshot_bytes=0)
    assert rep.reached == ("used.weight", "used.bias")
    assert rep.read_without_effect == ("scale",)
    assert _state_of(m) == before


# ---- precision of the read / effect / pointer split


def test_interleaved_strided_weights_are_matched_by_element() -> None:
    class Interleaved(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            flat = torch.randn(6)
            self.a = nn.Parameter(flat[0::2])
            self.b = nn.Parameter(flat[1::2])  # same storage, spans overlap, no shared byte

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.a

    m = Interleaved()
    assert m.a.untyped_storage().data_ptr() == m.b.untyped_storage().data_ptr()
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("a",)
    assert rep.never_read == ("b",)


def test_irregular_strided_overlap_is_exact() -> None:
    class Grid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            flat = torch.randn(24)
            self.cols = nn.Parameter(flat.view(4, 6)[:, 0:2])  # bytes of columns 0-1
            self.rest = nn.Parameter(flat.view(4, 6)[:, 3:6])  # columns 3-5

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x[:, :2] @ self.cols.T  # reads only cols

    m = Grid()
    rep = trace_reach(m, lambda: m(torch.ones(2, 3)), max_ablations=8)
    assert rep.reached == ("cols",)
    assert rep.never_read == ("rest",)


def test_times_zero_is_read_without_effect() -> None:
    class TimesZero(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))
            self.v = nn.Parameter(torch.ones(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.w + 0 * self.v.sum().clamp(-1, 1)

    m = TimesZero()
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("w",)
    assert rep.read_without_effect == ("v",)


def test_pointer_aliasing_check_is_pointer_only() -> None:
    class Alias(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))
            self.u = nn.Parameter(torch.ones(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert self.u.data_ptr() != self.w.data_ptr()  # an aliasing check, no values
            return x * self.w

    m = Alias()
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("w",)
    assert rep.pointer_only == ("u",)
    assert rep.read_without_effect == ()


def test_a_forward_that_raises_under_ablation_is_an_error() -> None:
    class Index(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("idx", torch.tensor([1, 1]))
            self.table = nn.Parameter(torch.randn(3, 2))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if bool((self.idx == 0).any()) or bool((self.idx < 0).any()):
                raise ValueError("bad index")
            return self.table[1]

    m = Index()
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.error == ("idx",)
    assert rep.reached == ("table",)


def test_tied_groups_are_found_under_every_alias() -> None:
    class Tied(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Linear(3, 3, bias=False)
            self.dec = nn.Linear(3, 3, bias=False)
            self.dec.weight = self.enc.weight
            arah.author(self, "enc.weight", weight(eye(3), why="tied identity", author="a"))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dec(x)

    m = Tied()
    rep = trace_reach(m, lambda: m(X), max_ablations=8, groups=["dec.weight"])
    assert rep.reached == ("enc.weight",)
    recs = {"dec.weight": records(m)["enc.weight"]}  # keyed by another alias
    r = authored_to_inherited(rep.reached, recs, aliases=arah.aliases(m))
    assert r.authored == 9
    assert r.unrecorded == ()


@pytest.mark.cuda
def test_cuda_batchnorm_write_is_refused() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    m = nn.BatchNorm1d(3).cuda().train()
    before = _state_of(m)
    with pytest.raises(ReachError) as e:
        trace_reach(m, lambda: m(torch.ones(4, 3, device="cuda")), max_ablations=8)
    assert e.value.code == "reach.mutated"
    assert _state_of(m) == before


@pytest.mark.cuda
def test_cuda_graph_replay_is_a_blind_spot_caught_by_ablation() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    lin = nn.Linear(3, 3).cuda().eval()
    static_x = torch.ones(2, 3, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(side):
        lin(static_x)  # warm up off the default stream, as capture requires
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        static_out = lin(static_x)

    def run() -> torch.Tensor:
        graph.replay()  # reads the captured weight addresses with no op dispatched
        return static_out.clone()

    before = _state_of(lin)
    # without ablation the replay's reads are invisible: a documented blind spot
    rep = trace_reach(lin, run, ablate=False, max_ablations=0)
    assert rep.never_read == ("weight", "bias")
    # with ablation the never-read flip moves the output: refused, not misreported
    with pytest.raises(ReachError) as e:
        trace_reach(lin, run, max_ablations=8)
    assert e.value.code == "reach.blind_spot"
    assert _state_of(lin) == before


# ---- structure and non-tensor state (fix round 2)


def _structure(m: nn.Module) -> list[object]:
    out: list[object] = []
    for name, mod in m.named_modules():
        out.append((name, mod.training, sorted(vars(mod))))
        out.append([(k, id(v)) for k, v in mod._modules.items()])
        out.append(
            sorted((k, repr(v)) for k, v in vars(mod).items() if isinstance(v, int | float | str))
        )
    return out


class AddsModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.extra = nn.Linear(3, 3)
        return self.lin(x)


class LazyCache(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 3)
        self.cache: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.cache = x.detach() * 2  # HF-style lazy cache: refused, warm it before tracing
        self.fresh = torch.ones(3)
        return self.lin(x)


class FlipsTraining(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 3)
        self.drop = nn.Dropout(0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.train()
        return self.lin(x)


class Counts(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 3)
        self.n = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.n += 1
        return self.lin(x) * (1 if self.n < 3 else 2)


@pytest.mark.parametrize("cls", [AddsModule, LazyCache, FlipsTraining, Counts])
def test_structure_and_python_state_changes_are_refused_and_restored(cls: type) -> None:
    m = cls().eval()
    before, structure = _state_of(m), _structure(m)
    with pytest.raises(ReachError) as e:
        trace_reach(m, lambda: m(X), max_ablations=50)
    assert e.value.code == "reach.mutated"
    assert _state_of(m) == before
    assert _structure(m) == structure


def test_full_digest_passes_only_when_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    import arah.reach as reach

    passes = 0
    real = reach._Watch.full_check

    def counting(self: reach._Watch, where: str) -> None:
        nonlocal passes
        passes += 1
        real(self, where)

    monkeypatch.setattr(reach._Watch, "full_check", counting)
    m = nn.Sequential(*[nn.Linear(4, 4) for _ in range(10)]).eval()
    trace_reach(m, lambda: m(torch.ones(1, 4)), ablate=False, max_ablations=0)
    assert passes == 1  # the final one only: no raw escape, cheap checks per forward
    passes = 0
    trace_reach(m, lambda: m(torch.ones(1, 4)), max_ablations=50)
    assert passes == 1

    class Raw(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * sum(self.w.tolist())  # a raw value escape: digest after this forward

    r = Raw()
    passes = 0
    trace_reach(r, lambda: r(X), ablate=False, max_ablations=0)
    assert passes == 1  # after the escaping forward; nothing ran since, so no final pass
    passes = 0
    trace_reach(r, lambda: r(X), max_ablations=50)
    assert passes >= 3  # every forward escapes


def test_bool_flip_inverts_raw_bytes() -> None:
    class Masked(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            raw = torch.tensor([2, 0, 1], dtype=torch.uint8)  # 2 is a non-canonical true
            self.register_buffer("mask", raw.view(torch.bool))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.where(self.mask, x, torch.zeros_like(x))

    m = Masked()
    rep = trace_reach(m, lambda: m(X), max_ablations=8, snapshot_bytes=0)  # flip only
    assert rep.reached == ("mask",)
    assert m.mask.view(torch.uint8).tolist() == [2, 0, 1]


def test_write_invisible_to_every_per_forward_check_is_caught_at_the_end() -> None:
    class ThreadWrite(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))
            self.register_buffer("c", torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            def poke() -> None:
                self.c.numpy()[0] += 1  # no op, no version bump, not this thread's modes

            worker = threading.Thread(target=poke)
            worker.start()
            worker.join()
            return x * self.w

    m = ThreadWrite()
    before = _state_of(m)
    with pytest.raises(ReachError, match="'c'") as e:
        trace_reach(m, lambda: m(X), ablate=False, max_ablations=0)
    assert e.value.code == "reach.mutated"
    assert _state_of(m) == before


# ---- fix round 3: mutable Python containers, self-reverting writes, behaviour drift


class Mutates(nn.Module):
    def __init__(self, what: str) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2)
        self.what = what
        self.cnt = [0]
        self.d: dict[str, int] = {}
        self.t: list[torch.Tensor] = []
        self.cfg = {"k": 1, "nested": [1, 2, {"deep": (3.5, None, "s")}]}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.what == "counter":
            self.cnt[0] += 1
        elif self.what == "dict":
            self.d["n"] = len(self.d)
        elif self.what == "list":
            self.t.append(x.sum())
        elif self.what == "deep":
            self.cfg["nested"][2]["deep"] = (0.0,)  # type: ignore[index]
        return self.lin(x)


@pytest.mark.parametrize("what", ["counter", "dict", "list", "deep"])
def test_mutable_container_changes_are_refused_and_restored(what: str) -> None:
    m = Mutates(what).eval()
    cnt, d, t, cfg = m.cnt, m.d, m.t, m.cfg
    with pytest.raises(ReachError) as e:
        trace_reach(m, lambda: m(torch.ones(1, 2)), max_ablations=8)
    assert e.value.code == "reach.mutated"
    assert (m.cnt, m.d, m.t, m.cfg) == (
        [0],
        {},
        [],
        {"k": 1, "nested": [1, 2, {"deep": (3.5, None, "s")}]},
    )
    assert [id(m.cnt), id(m.d), id(m.t), id(m.cfg)] == [id(cnt), id(d), id(t), id(cfg)]


def test_behaviour_changing_counter_is_refused() -> None:
    class Counter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(2, 2)
            self.cnt = [0]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.cnt[0] += 1
            return self.lin(x) * (1 if self.cnt[0] < 4 else 2)

    m = Counter().eval()
    with pytest.raises(ReachError) as e:
        trace_reach(m, lambda: m(torch.ones(1, 2)), max_ablations=5)
    assert e.value.code == "reach.mutated"
    assert m.cnt == [0]


def test_containers_of_arbitrary_objects_are_refused_up_front() -> None:
    class Opaque(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(2, 2)
            self.helpers = [object()]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise AssertionError("never run")

    m = Opaque()
    with pytest.raises(ReachError, match="helpers") as e:
        trace_reach(m, lambda: m(torch.ones(1, 2)), max_ablations=5)
    assert e.value.code == "reach.unsupported_state"
    assert e.value.hint


def test_self_reverting_numpy_write_is_refused() -> None:
    """The reviewer's probe: a numpy view taken before tracing writes ``a`` on one forward
    and reverts it on the next, so no net change survives to the end."""

    class AB(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Parameter(torch.tensor([1.0, 2.0]))
            self.b = nn.Parameter(torch.tensor([3.0, 4.0]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.a * x + self.b * x * 0

    def trial(shift: bool) -> ReachReport:
        m = AB()
        x = torch.ones(2)
        view = m.a.detach().numpy()  # taken before the trace: no escape is seen
        n = 0

        def run() -> torch.Tensor:
            nonlocal n
            n += 1
            if shift and n >= 3 and n % 2 == 1:
                view[:] += 1000.0
            if shift and n >= 4 and n % 2 == 0:
                view[:] -= 1000.0
            return m(x)

        return trace_reach(m, run, max_ablations=50)

    clean = trial(False)
    assert clean.reached == ("a",)
    assert clean.read_without_effect == ("b",)
    with pytest.raises(ReachError) as e:
        trial(True)
    # the per-ablation batched digest sees the write the forward after it happens
    assert e.value.code == "reach.mutated"


def test_behaviour_drift_outside_the_model_is_caught_by_the_baseline_sandwich() -> None:
    m = Three()
    n = 0

    def run() -> torch.Tensor:
        nonlocal n
        n += 1
        return m(X) * (2.0 if n > 6 else 1.0)  # closure state, invisible to any snapshot

    with pytest.raises(ReachError, match="between") as e:
        trace_reach(m, run, max_ablations=50)
    assert e.value.code == "reach.drift"
    n = 0
    with pytest.raises(ReachError) as e:
        trace_reach(m, run, max_ablations=50, sandwich_every=2)
    assert e.value.code == "reach.drift"


def test_checks_are_recorded_in_the_report() -> None:
    m = Three()
    rep = trace_reach(m, lambda: m(X), max_ablations=50)
    assert rep.sandwich_every == 16
    assert rep.large_sample == 0  # no tensor above the small-tensor size
    rep = trace_reach(m, lambda: m(X), max_ablations=50, sandwich_every=1)
    assert rep.sandwich_every == 1
    off = trace_reach(m, lambda: m(X), ablate=False, max_ablations=0)
    assert off.sandwich_every == 0
    with pytest.raises(ReachError):
        trace_reach(m, lambda: m(X), max_ablations=50, sandwich_every=0)


# ---- fix round 4: nondeterminism versus drift, the deterministic flag, large containers


def test_noise_on_some_calls_is_nondeterminism_not_drift() -> None:
    m = Three()
    n = 0

    def run() -> torch.Tensor:
        nonlocal n
        n += 1
        out = m(X)
        # forward 8 is the final baseline re-run, 9 and 10 its confirmations: 8 and 10
        # are noisy, 9 is clean, so the re-runs disagree among themselves
        return out + 1e-3 if n in (8, 10) else out

    with pytest.raises(ReachError) as e:
        trace_reach(m, run, max_ablations=50)
    assert e.value.code == "reach.nondeterministic"
    assert e.value.hint is not None
    assert "use_deterministic_algorithms" in e.value.hint
    assert "stateless" not in e.value.hint


def test_stable_drift_is_still_drift() -> None:
    m = Three()
    n = 0

    def run() -> torch.Tensor:
        nonlocal n
        n += 1
        return m(X) * (2.0 if n > 6 else 1.0)  # stable once it has drifted

    with pytest.raises(ReachError) as e:
        trace_reach(m, run, max_ablations=50)
    assert e.value.code == "reach.drift"


def test_deterministic_flag_is_set_and_restored() -> None:
    m = Three()
    assert not torch.are_deterministic_algorithms_enabled()
    seen: list[bool] = []

    def run() -> torch.Tensor:
        seen.append(torch.are_deterministic_algorithms_enabled())
        return m(X)

    trace_reach(m, run, max_ablations=50, deterministic=True)
    assert seen
    assert all(seen)
    assert not torch.are_deterministic_algorithms_enabled()

    def boom() -> torch.Tensor:
        raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError):
        trace_reach(m, boom, max_ablations=50, deterministic=True)
    assert not torch.are_deterministic_algorithms_enabled()

    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        trace_reach(m, lambda: m(X), max_ablations=50, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(False)
    with pytest.raises(ReachError):
        trace_reach(m, lambda: m(X), max_ablations=50, deterministic=1)  # type: ignore[arg-type]


@pytest.mark.cuda
def test_deterministic_on_cuda_needs_the_cublas_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    m = Three().cuda()
    x = X.cuda()
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(ReachError, match="CUBLAS_WORKSPACE_CONFIG") as e:
        trace_reach(m, lambda: m(x), max_ablations=50, deterministic=True)
    assert e.value.code == "reach.nondeterministic"
    assert not torch.are_deterministic_algorithms_enabled()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    assert trace_reach(m, lambda: m(x), max_ablations=50, deterministic=True).reached


class BigList(nn.Module):
    def __init__(self, what: str) -> None:
        super().__init__()
        self.lin = nn.Linear(2, 2)
        self.big = list(range(90_000))
        self.what = what

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.what == "same_length":
            self.big[45_000] = -1  # same identity, same length: still a change
        elif self.what == "equal_copy":
            self.big[89_999] = int(str(89_999))  # a distinct but equal int: no change
        return self.lin(x)


def test_large_container_in_place_change_is_caught() -> None:
    m = BigList("same_length").eval()
    with pytest.raises(ReachError, match="big") as e:
        trace_reach(m, lambda: m(torch.ones(1, 2)), max_ablations=8)
    assert e.value.code == "reach.mutated"
    assert m.big[45_000] == 45_000


def test_equal_but_distinct_scalar_is_not_a_change() -> None:
    m = BigList("equal_copy").eval()
    assert trace_reach(m, lambda: m(torch.ones(1, 2)), max_ablations=8).reached


def test_group_depth_view_alias_and_partial_overlap_do_not_cancel_flip() -> None:
    # H8: two distinct tensors in the same group_depth bucket sharing storage bytes via a view
    # (starting at all-zeros so zeroing is a no-op and bit-flipping MUST detect reach).
    class AliasNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blk = nn.Module()
            base = torch.zeros(6)
            self.blk.register_buffer("a", base)
            self.blk.register_buffer("b", base.view(2, 3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.blk.a.sum() + self.blk.b.sum()

    m = AliasNet()
    before = _state_of(m)
    x = torch.ones(2)
    rep = trace_reach(m, lambda: m(x), max_ablations=10, group_depth=1)
    assert rep.reached == ("blk.a", "blk.b")
    assert rep.read_without_effect == ()
    assert _state_of(m) == before

    # Partially overlapping slices where only the non-overlapping tail of the second slice matters
    class PartialOverlapNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blk = nn.Module()
            buf = torch.zeros(6)
            self.blk.register_buffer("p1", buf[0:4])
            self.blk.register_buffer("p2", buf[2:6])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 0.0 * self.blk.p1.sum() + self.blk.p2[2:].sum()

    pm = PartialOverlapNet()
    pm_before = _state_of(pm)
    rep_p = trace_reach(pm, lambda: pm(x), max_ablations=10, group_depth=1)
    assert rep_p.reached == ("blk.p1", "blk.p2")
    assert rep_p.read_without_effect == ()
    assert _state_of(pm) == pm_before
