"""Drift detection and cast()."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import arah
from arah.drift import cast, drift
from arah.errors import DriftError, RecipeError
from arah.module import author, buffer, records, weight
from arah.recipe import eye, full, literal, zeros
from arah.tensor_id import digest


class Net(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = weight(eye(3), why="identity", author="alice")
        self.idx = buffer(literal([0.0, 2.0, 1.0]), why="order", author="alice", dtype=torch.int64)
        self.lin = nn.Linear(3, 3)
        author(self, "lin.weight", weight(eye(3), why="identity", author="alice"))
        author(self, "lin.bias", weight(zeros(), why="no offset", author="alice", shape=(3,)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x @ self.w)


def test_fresh_module_has_no_drift() -> None:
    m = Net()
    assert drift(m) == []
    assert drift(m, full=False) == []


def test_optimizer_step_is_drift() -> None:
    m = Net()
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    m(torch.ones(3)).sum().backward()
    opt.step()
    expected = ["w", "lin.weight", "lin.bias"]
    assert drift(m, full=False) == expected
    assert drift(m, full=True) == expected


def test_data_inplace_drift_caught_by_full_only() -> None:
    m = Net()
    with torch.no_grad():
        m.w.data.add_(1)
    # Pinned torch behaviour: ``.data`` has its own version counter, so an in-place write
    # through it leaves the parameter's ``_version`` and ``data_ptr`` unchanged and the fast
    # path cannot see it. If torch changes this, this assertion fails and should be revisited.
    assert drift(m, full=False) == []
    assert drift(m, full=True) == ["w"]
    # a reported drift does not refresh the baseline
    assert drift(m, full=False) == []
    assert drift(m) == ["w"]


def test_copy_under_no_grad_is_drift() -> None:
    m = Net()
    with torch.no_grad():
        m.lin.bias.copy_(torch.ones(3))
    assert drift(m, full=False) == ["lin.bias"]
    assert drift(m) == ["lin.bias"]


def test_same_value_rewrite_refreshes_baseline() -> None:
    m = Net()
    rec = m._arah_records["w"]
    with torch.no_grad():
        m.w.copy_(torch.eye(3))  # bumps _version, values unchanged
    assert m.w._version != rec._baseline.version
    assert drift(m, full=False) == []
    new = m._arah_records["w"]
    assert new._baseline.version == m.w._version
    assert new.value_digest == rec.value_digest


def test_replaced_parameter_object_is_drift() -> None:
    m = Net()
    m.lin.weight = nn.Parameter(torch.zeros(3, 3))  # nn.Linear cannot refuse this
    assert drift(m, full=False) == ["lin.weight"]


def test_removed_tensor_is_drift() -> None:
    m = Net()
    del m.lin.bias  # plain nn.Module: the record stays and must be reported
    assert drift(m) == ["lin.bias"]


def test_deepcopy_is_not_drift() -> None:
    import copy

    m = copy.deepcopy(Net())
    assert drift(m, full=False) == []
    assert drift(m) == []


def test_half_is_drift_until_cast() -> None:
    m = Net()
    m.half()
    # every floating tensor changed dtype; the int64 buffer is untouched by half()
    assert drift(m, full=False) == ["w", "lin.weight", "lin.bias"]
    assert drift(m) == ["w", "lin.weight", "lin.bias"]
    p = m.w
    cast(m, torch.float16)
    assert m.w is p
    assert m.w.dtype == torch.float16
    assert drift(m) == []
    assert drift(m, full=False) == []
    recs = records(m)
    assert recs["w"].recipe.spec.dtype == torch.float16
    assert recs["idx"].recipe.spec.dtype == torch.int64  # non-floating records untouched
    assert m.idx.dtype == torch.int64


def test_cast_rematerializes_single_rounding() -> None:
    # 1 + 2**-11 + 2**-40 is just above a float16 tie. Rounding through float32 first drops
    # the 2**-40 and lands on the tie, which goes down to 1.0; correct single rounding from
    # float64 goes up to 1 + 2**-10.
    v = 1.0 + 2.0**-11 + 2.0**-40

    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = weight(full(v), why="near a tie", author="alice", shape=(2,))

    m = M()
    assert m.w.dtype == torch.float32
    double_rounded = m.w.detach().to(torch.float16)
    assert double_rounded[0].item() == 1.0
    cast(m, torch.float16)
    assert m.w[0].item() == 1.0 + 2.0**-10
    assert records(m)["w"].value_digest == digest(m.w)
    cast(m, torch.float64)
    assert m.w[0].item() == v  # rebuilt from the recipe, not up-cast from float16


def test_cast_refuses_content_drift() -> None:
    m = Net()
    with torch.no_grad():
        m.w.data.add_(1)
    with pytest.raises(DriftError, match="w"):
        cast(m, torch.float64)
    assert m.w.dtype == torch.float32  # nothing was changed


def test_cast_is_atomic_on_overflow() -> None:
    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = weight(eye(2), why="identity", author="alice")
            self.b = weight(full(1e5), why="big", author="alice", shape=(1,))

    m = M()
    with pytest.raises(RecipeError, match="overflow"):
        cast(m, torch.float16)
    assert m.a.dtype == torch.float32
    assert m.b.dtype == torch.float32
    assert drift(m) == []


def test_cast_keeps_tied_buffers_tied() -> None:
    m = arah.Module()
    m.a = buffer(eye(2), why="identity", author="alice")
    sub = nn.Module()
    m.sub = sub
    sub.register_buffer("alias", m.a)
    cast(m, torch.float64)
    assert m.sub.alias is m.a
    assert m.a.dtype == torch.float64
    assert drift(m) == []


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_device_move_not_drift() -> None:
    m = Net()
    m.to("cuda")
    assert drift(m, full=False) == []
    assert drift(m) == []
    assert records(m)["w"]._baseline.device.type == "cuda"
    cast(m, torch.bfloat16)
    assert m.w.device.type == "cuda"
    assert m.w.dtype == torch.bfloat16
    assert drift(m) == []
    m.cpu()
    assert drift(m) == []


def test_half_then_edit_then_cast_raises() -> None:
    m = Net()
    m.half()
    with torch.no_grad():
        m.w.add_(1)
    with pytest.raises(DriftError, match="'w'"):
        cast(m, torch.float16)
    assert m.w.dtype == torch.float16
    assert m.w[0, 0].item() == 2.0


def test_drift_names_tied_tensors_like_records() -> None:
    class LM(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(3, 3)
            self.head = nn.Linear(3, 3, bias=False)
            self.head.weight = self.emb.weight
            author(self, "head.weight", weight(eye(3), why="identity", author="alice"))

    m = LM()
    assert list(records(m)) == ["emb.weight"]
    with torch.no_grad():
        m.head.weight.mul_(2)
    assert drift(m, full=False) == ["emb.weight"]
    assert drift(m) == ["emb.weight"]


def test_new_object_at_reused_address_is_checked() -> None:
    import dataclasses

    lin = nn.Linear(2, 2)
    author(lin, "weight", weight(eye(2), why="identity"))
    old = lin.weight
    rec = lin._arah_records["weight"]
    new = nn.Parameter(torch.zeros(2, 2))
    lin.weight = new
    # simulate an allocator that handed the new object the old address and version
    lin._arah_records["weight"] = dataclasses.replace(
        rec,
        _baseline=dataclasses.replace(rec._baseline, version=new._version, data_ptr=new.data_ptr()),
    )
    assert lin._arah_records["weight"]._baseline.ref is not None
    assert lin._arah_records["weight"]._baseline.ref() is old
    assert drift(lin, full=False) == ["weight"]


def test_pickle_round_trip_invalidates_fast_baseline() -> None:
    import io

    m = Net()
    buf = io.BytesIO()
    torch.save(m, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=False)
    assert all(r._baseline.ref is None for r in loaded._arah_records.values())
    with torch.no_grad():
        loaded.w.data.add_(1)  # invisible to _version
    assert drift(loaded, full=False) == ["w"]
    assert drift(loaded) == ["w"]


def test_deepcopy_invalidates_fast_baseline() -> None:
    import copy

    c = copy.deepcopy(Net())
    assert c._arah_records["w"]._baseline.ref is None
    with torch.no_grad():
        c.w.data.add_(1)
    assert drift(c, full=False) == ["w"]
    clean = copy.deepcopy(Net())
    assert drift(clean, full=False) == []
    assert clean._arah_records["w"]._baseline.ref is not None  # rebaselined after the digest check
    assert clean._arah_records["w"]._baseline.ref() is clean.w


def test_cast_after_half_overflow_is_refused() -> None:
    class M(arah.Module):
        def __init__(self) -> None:
            super().__init__()
            self.big = weight(full(1e5), why="large", author="alice", shape=(2,))

    m = M()
    m.half()
    assert torch.isinf(m.big).all()  # half() overflowed silently
    assert drift(m) == ["big"]
    # the overflow is exactly what half() produces, so the conversion check passes, and the
    # exact re-materialization then refuses to store it
    with pytest.raises(RecipeError, match="overflow"):
        cast(m, torch.float16)
    assert m.big.dtype == torch.float16
    assert records(m)["big"].recipe.spec.dtype == torch.float32  # nothing changed
    cast(m, torch.float32)  # a dtype that holds the value restores it
    assert drift(m) == []
    assert m.big[0].item() == 1e5
