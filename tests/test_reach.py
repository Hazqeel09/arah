"""Reach tracing: which weights a forward pass reads, and which of those change its output."""

from __future__ import annotations

import threading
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
        self.log: list[float] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.log.append(float((x * self.scale).abs().mean()))  # read, logged, discarded
        return self.used(x)


def test_three_classes() -> None:
    m = Three()
    before = _digests(m)
    rep = trace_reach(m, lambda: m(X), max_ablations=8)
    assert rep.reached == ("used.weight", "used.bias")
    assert rep.diagnostic_only == ("scale",)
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


def test_discarded_module_output_is_diagnostic_only() -> None:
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
    assert rep.diagnostic_only == ("probe.weight", "probe.bias")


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


def test_ablate_false_lists_every_read_tensor_as_reached() -> None:
    m = Three()
    rep = trace_reach(m, lambda: m(X), ablate=False, max_ablations=0)
    assert rep.reached == ("used.weight", "used.bias", "scale")
    assert rep.diagnostic_only == ()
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
    assert rep.reached == ("n", "t")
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
    assert e.value.code == "reach.mutates"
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


def test_max_ablations_and_arguments() -> None:
    m = Three()
    with pytest.raises(ReachError, match="max_ablations") as e:
        trace_reach(m, lambda: m(X), max_ablations=2)
    assert e.value.code == "reach.budget"
    for bad in ({"max_ablations": -1}, {"max_ablations": True}, {"ablate": 1}):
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


@pytest.mark.cuda
def test_cuda_model() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    m = Three().cuda()
    x = X.cuda()
    before = _digests(m)
    rep = trace_reach(m, lambda: m(x), max_ablations=8)
    assert rep.reached == ("used.weight", "used.bias")
    assert rep.diagnostic_only == ("scale",)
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
    assert e.value.code == "reach.mutates"

    class Replaces(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(3))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.w = nn.Parameter(torch.ones(3))
            return x * self.w

    r = Replaces()
    with pytest.raises(ReachError, match="replacing") as e:
        trace_reach(r, lambda: r(X), max_ablations=8)
    assert e.value.code == "reach.mutates"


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
    assert e.value.code == "reach.mutates"
