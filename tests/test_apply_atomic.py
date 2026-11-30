"""Atomic batch apply with rollback: a failure at any step leaves the model as it was.

Failures are injected without any arah seam: ``torch.Tensor.copy_`` is patched for the
model's own tensors only, or a ``__torch_function__`` Parameter subclass raises on it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from torch import nn

import arah
from arah import module as module_mod
from arah.checkpoint import load, save
from arah.drift import drift
from arah.errors import AuthoringError, CheckpointError, RollbackError
from arah.module import (
    BufferDecl,
    WeightDecl,
    WeightRecord,
    _apply_batch,
    _atomic,
    _Plan,
    _plan_decl,
    _slot_index,
    _snapshot,
    audit,
    author,
    buffer,
    install_record,
    records,
    weight,
)
from arah.recipe import Recipe, eye, full
from arah.tensor_id import digest


class Net(arah.Module):
    """Authored parameters and buffers, a tie, a frozen weight and plain nn.Linears."""

    def __init__(self) -> None:
        super().__init__()
        self.a = weight(eye(3), why="identity", author="alice")
        self.b = weight(full(2.0), why="two", author="alice", shape=(3,), requires_grad=False)
        self.c = weight(full(-0.0), why="negative zero", author="alice", shape=(2, 2))
        self.scale = buffer(full(0.5), why="half", author="alice", shape=(3,))
        self.cache = buffer(full(1.0), why="cache", author="alice", shape=(2,), persistent=False)
        self.lin = nn.Linear(3, 3)
        self.head = nn.Linear(3, 3, bias=False)  # unauthored: no records dict on it
        self.head.weight = self.lin.weight  # a tie


def _decl(v: float, shape: tuple[int, ...], *, rg: bool | None = None) -> WeightDecl:
    if rg is None:
        return weight(full(v), why=f"set {v}", author="bob", shape=shape)
    return weight(full(v), why=f"set {v}", author="bob", shape=shape, requires_grad=rg)


def _batch() -> dict[str, WeightDecl | BufferDecl]:
    """Five writes: re-authored names, a tie, two requires_grad flips, a buffer."""
    return {
        "a": _decl(7.0, (3, 3), rg=False),
        "b": _decl(8.0, (3,), rg=True),
        "head.weight": _decl(9.0, (3, 3)),  # tied with lin.weight, whose record is dropped
        "lin.bias": _decl(3.0, (3,), rg=False),  # holds a NaN payload; lin has no record for it
        "scale": buffer(full(4.0), why="four", author="bob", shape=(3,)),
    }


@pytest.fixture
def net() -> Net:
    m = Net()
    author(m, "lin.weight", _decl(5.0, (3, 3)))  # a record on one alias of the tie
    with torch.no_grad():  # a non-canonical NaN payload must come back bit-exactly
        m.lin.bias.view(-1)[1] = torch.tensor(0x7FC00123, dtype=torch.int32).view(torch.float32)
        m.lin.bias.view(-1)[2] = -0.0
    return m


def _slots(m: nn.Module) -> list[tuple[str, torch.Tensor]]:
    return [
        *m.named_parameters(remove_duplicate=False),
        *m.named_buffers(remove_duplicate=False),
    ]


def _raw_records(m: nn.Module) -> list[tuple[str, bool, list[tuple[str, int]]]]:
    """Per module: whether it has a records dict, and its record objects (by identity)."""
    return [
        (
            prefix,
            "_arah_records" in mod.__dict__,
            [(k, id(r)) for k, r in mod.__dict__.get("_arah_records", {}).items()],
        )
        for prefix, mod in m.named_modules(remove_duplicate=False)
    ]


def _state(m: nn.Module) -> dict[str, Any]:
    """Everything a rollback must restore (take it before anything rebaselines records)."""
    return {
        "slots": [(n, id(t), digest(t), t.dtype, t.device, t.requires_grad) for n, t in _slots(m)],
        "raw_records": _raw_records(m),
        "records": records(m),
        "baselines": [
            (id(r), r._baseline)
            for mod in m.modules()
            for r in mod.__dict__.get("_arah_records", {}).values()
        ],
        "non_persistent": [
            (prefix, sorted(mod._non_persistent_buffers_set)) for prefix, mod in m.named_modules()
        ],
        "order": [
            (prefix, list(mod._parameters), list(mod._buffers)) for prefix, mod in m.named_modules()
        ],
    }


def _assert_restored(m: nn.Module, before: dict[str, Any], audit_before: Any) -> None:
    assert _state(m) == before
    assert audit(m) == audit_before
    assert drift(m) == []
    assert drift(m, full=False) == []


_REAL_COPY = torch.Tensor.copy_


class _CopyFails:
    """Patch ``torch.Tensor.copy_`` so that, counting only copies into ``m``'s own tensors,
    every call whose 1-based number ``fail`` accepts raises ``exc`` (other copies pass)."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        m: nn.Module,
        fail: Callable[[int], bool],
        exc: type[BaseException] = RuntimeError,
    ) -> None:
        self.calls = 0
        self.targets = {id(t) for _, t in _slots(m)}

        def copy_(t: torch.Tensor, src: torch.Tensor, non_blocking: bool = False) -> Any:
            if id(t) in self.targets:
                self.calls += 1
                if fail(self.calls):
                    raise exc(f"injected copy_ failure #{self.calls}")
            return _REAL_COPY(t, src, non_blocking)

        monkeypatch.setattr(torch.Tensor, "copy_", copy_)


def _plans(m: nn.Module, entries: dict[str, WeightDecl | BufferDecl]) -> list[_Plan]:
    index = _slot_index(m)
    plans = [_plan_decl(index, m, n, d) for n, d in entries.items()]
    for n, p in zip(entries, plans, strict=True):
        p.name = n
        p.values = p.recipe.materialize(budget=p.budget)
    return plans


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_author_batch_mid_copy_failure_restores_everything(
    monkeypatch: pytest.MonkeyPatch, net: Net, k: int
) -> None:
    m = net
    assert drift(m) == []
    audit_before = audit(m)
    before = _state(m)
    params = dict(m.named_parameters(remove_duplicate=False))
    seam = _CopyFails(monkeypatch, m, lambda n: n == k)
    with pytest.raises(RuntimeError, match=f"injected copy_ failure #{k}$"):
        author(m, _batch())
    monkeypatch.undo()
    assert seam.calls == 2 * k  # k writes (the k-th failed), then k restores
    assert all(p is params[n] for n, p in m.named_parameters(remove_duplicate=False))
    _assert_restored(m, before, audit_before)


class _FailingCopy(nn.Parameter):
    """A Parameter whose ``copy_`` raises on the calls numbered in ``fail_on``."""

    fail_on: ClassVar[set[int]] = set()
    calls: ClassVar[int] = 0

    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        if func is torch.Tensor.copy_:
            cls.calls += 1
            if cls.calls in cls.fail_on:
                raise RuntimeError(f"injected copy_ failure #{cls.calls}")
        return super().__torch_function__(func, types, args, kwargs or {})


@pytest.mark.parametrize("fail_on", [{1}, {1, 2}])
def test_torch_function_parameter_copy_failure(fail_on: set[int]) -> None:
    m = nn.Module()
    m.a = nn.Parameter(torch.zeros(3))
    m.b = _FailingCopy(torch.arange(3.0))
    m.c = nn.Parameter(torch.ones(2))
    before = _state(m)
    _FailingCopy.calls, _FailingCopy.fail_on = 0, fail_on
    entries: dict[str, WeightDecl | BufferDecl] = {
        "a": _decl(1.0, (3,)),
        "b": _decl(2.0, (3,)),
        "c": _decl(3.0, (2,)),
    }
    if fail_on == {1}:  # the apply fails on b; a is restored
        with pytest.raises(RuntimeError, match="#1"):
            author(m, entries)
        assert _state(m) == before
    else:  # b's restore fails too: only b is named, a is restored
        with pytest.raises(RollbackError) as info:
            author(m, entries)
        assert info.value.path == "b"
        assert digest(m.a) == before["slots"][0][2]
    assert records(m) == {}


def test_partly_written_tensor_is_restored(monkeypatch: pytest.MonkeyPatch, net: Net) -> None:
    """A copy that changes part of the tensor and then fails is still undone."""
    m = net
    audit_before = audit(m)
    before = _state(m)
    targets = {id(t) for _, t in _slots(m)}
    calls = [0]

    def half_copy(t: torch.Tensor, src: torch.Tensor, non_blocking: bool = False) -> Any:
        if id(t) in targets:
            calls[0] += 1
            if calls[0] == 2:
                t.view(-1)[0] = 123.0
                raise RuntimeError("CUDA out of memory (injected)")
        return _REAL_COPY(t, src, non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", half_copy)
    with pytest.raises(RuntimeError, match="out of memory"):
        author(m, _batch())
    monkeypatch.undo()
    _assert_restored(m, before, audit_before)


@pytest.mark.parametrize("step", ["make_record", "digest", "requires_grad"])
@pytest.mark.parametrize("k", [1, 3, 4])
def test_failure_at_any_commit_step_restores(
    monkeypatch: pytest.MonkeyPatch, net: Net, step: str, k: int
) -> None:
    m = net
    audit_before = audit(m)
    before = _state(m)
    calls = [0]
    armed = [True]

    def failing(real: Callable[..., Any]) -> Callable[..., Any]:
        def f(*args: Any, **kw: Any) -> Any:
            if armed[0]:
                calls[0] += 1
                if calls[0] == k:
                    armed[0] = False  # the rollback itself must work
                    raise RuntimeError(f"injected {step} failure")
            return real(*args, **kw)

        return f

    if step == "make_record":
        monkeypatch.setattr(module_mod, "_make_record", failing(module_mod._make_record))
    elif step == "digest":
        monkeypatch.setattr(module_mod, "digest", failing(module_mod.digest))
    else:
        monkeypatch.setattr(torch.Tensor, "requires_grad_", failing(torch.Tensor.requires_grad_))
    with pytest.raises(RuntimeError, match=f"injected {step} failure"):
        author(m, _batch())
    monkeypatch.undo()
    _assert_restored(m, before, audit_before)


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_keyboard_interrupt_mid_batch_rolls_back(
    monkeypatch: pytest.MonkeyPatch, net: Net, exc: type[BaseException]
) -> None:
    m = net
    audit_before = audit(m)
    before = _state(m)
    _CopyFails(monkeypatch, m, lambda n: n == 4, exc)
    with pytest.raises(exc):
        author(m, _batch())
    monkeypatch.undo()
    _assert_restored(m, before, audit_before)


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_interrupt_with_failed_rollback_stays_an_interrupt(
    monkeypatch: pytest.MonkeyPatch, net: Net, exc: type[BaseException]
) -> None:
    """An ``except Exception`` must never swallow Ctrl-C, even when the rollback fails."""
    m = net
    _CopyFails(monkeypatch, m, lambda n: n >= 3, exc)

    def guarded() -> None:
        try:
            author(m, _batch())
        except Exception:  # the point: this must not catch the interrupt
            pytest.fail("an interrupt was converted into an Exception")

    with pytest.raises(exc) as info:
        guarded()
    monkeypatch.undo()
    err = info.value
    assert str(err) == "injected copy_ failure #3"  # the original interrupt itself
    assert any("RollbackError" in n and "head.weight, b, a" in n for n in err.__notes__)
    assert isinstance(err.__context__, RollbackError)
    assert err.__context__.path == "head.weight, b, a"


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_interrupt_during_restore_ends_as_interrupt(
    monkeypatch: pytest.MonkeyPatch, net: Net, exc: type[BaseException]
) -> None:
    """A second Ctrl-C while restoring one slot: every other slot is still restored."""
    m = net
    before = {n: digest(t) for n, t in _slots(m)}
    raw = _raw_records(m)
    seen: Counter[int] = Counter()

    def copy_(t: torch.Tensor, src: torch.Tensor, non_blocking: bool = False) -> Any:
        seen[id(t)] += 1
        if t is m.lin.bias and seen[id(t)] == 1:
            raise RuntimeError("injected apply failure")
        if t is m.b and seen[id(t)] == 2:
            raise exc("interrupted while restoring")
        return _REAL_COPY(t, src, non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", copy_)
    with pytest.raises(exc) as info:
        author(m, _batch())
    monkeypatch.undo()
    err = info.value
    assert str(err) == "interrupted while restoring"
    rb = err.__cause__
    assert isinstance(rb, RollbackError)
    assert rb.path == "b"
    assert isinstance(rb.__cause__, RuntimeError)
    assert str(rb.__cause__) == "injected apply failure"
    assert any("RollbackError" in n for n in err.__notes__)
    after = {n: digest(t) for n, t in _slots(m)}
    assert {n for n in before if before[n] != after[n]} == {"b"}
    assert _raw_records(m) == raw


def test_apply_batch_with_deletes_succeeds(net: Net) -> None:
    m = net
    recs = _apply_batch(_plans(m, {"a": _decl(1.0, (3, 3))}), [(m, "b"), (m, "cache")])
    assert [r.recipe.why for r in recs] == ["set 1.0"]
    assert "b" not in m._parameters
    assert "b" not in m._arah_records
    assert "cache" not in m._buffers
    assert "cache" not in m._non_persistent_buffers_set
    assert drift(m) == []


@pytest.mark.parametrize("k", [1, 2, 3])
def test_delete_rollback_restores_order_and_object(
    monkeypatch: pytest.MonkeyPatch, net: Net, k: int
) -> None:
    m = net
    audit_before = audit(m)
    before = _state(m)
    named = [(n, id(p)) for n, p in m.named_parameters()]
    buffers = [(n, id(b)) for n, b in m.named_buffers()]
    calls = [0]
    real = module_mod._delete_slot

    def failing_delete(owner: nn.Module, local: str) -> None:
        calls[0] += 1
        if calls[0] == k:
            raise RuntimeError("injected delete failure")
        real(owner, local)

    monkeypatch.setattr(module_mod, "_delete_slot", failing_delete)
    plans = _plans(m, {"a": _decl(1.0, (3, 3)), "lin.bias": _decl(2.0, (3,))})
    deletes = [(m, "b"), (m, "cache"), (m.lin, "weight")]  # lin.weight is tied to head
    with pytest.raises(RuntimeError, match="injected delete failure"):
        _apply_batch(plans, deletes)
    monkeypatch.undo()
    assert [(n, id(p)) for n, p in m.named_parameters()] == named
    assert [(n, id(b)) for n, b in m.named_buffers()] == buffers
    _assert_restored(m, before, audit_before)


def test_apply_batch_refuses_bad_deletes_before_writing(net: Net) -> None:
    m = net
    before = _state(m)
    cases: list[tuple[list[tuple[nn.Module, str]], str]] = [
        ([(m, "nope")], "no parameter or buffer"),
        ([(m, "b"), (m, "b")], "twice"),
        ([(m, "a")], "also writes"),
    ]
    for deletes, match in cases:
        with pytest.raises(AuthoringError, match=match):
            _apply_batch(_plans(m, {"a": _decl(1.0, (3, 3))}), deletes)
        assert _state(m) == before


def test_apply_batch_refuses_two_plans_on_one_tensor(net: Net) -> None:
    m = net
    before = _state(m)
    index = _slot_index(m)
    plans = [
        _plan_decl(index, m, "lin.weight", _decl(1.0, (3, 3))),
        _plan_decl(index, m, "head.weight", _decl(2.0, (3, 3))),
    ]
    with pytest.raises(AuthoringError, match="same tensor"):
        _apply_batch(plans)
    assert _state(m) == before


def test_optimizer_still_valid_after_rollback(monkeypatch: pytest.MonkeyPatch, net: Net) -> None:
    m = net
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.5)
    for p in m.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p)
    old = {n: p.detach().clone() for n, p in m.named_parameters()}
    _CopyFails(monkeypatch, m, lambda n: n == 3)
    with pytest.raises(RuntimeError, match="injected"):
        author(m, _batch())
    monkeypatch.undo()
    opt.step()
    for n, p in m.named_parameters():
        want = old[n] - 0.5 if p.requires_grad else old[n]
        torch.testing.assert_close(p.detach(), want, rtol=0, atol=0, equal_nan=True)
    assert set(drift(m)) == {"a", "c", "lin.weight"}  # the authored ones moved, by step()


def test_rollback_failure_raises_rollback_error(monkeypatch: pytest.MonkeyPatch, net: Net) -> None:
    m = net
    _CopyFails(monkeypatch, m, lambda n: n >= 3)
    with pytest.raises(RollbackError) as info:
        author(m, _batch())
    monkeypatch.undo()
    err = info.value
    assert err.code == "edit.rollback"
    assert err.path == "head.weight, b, a"  # the started steps, undone in reverse order
    assert isinstance(err.__cause__, RuntimeError)
    assert str(err.__cause__) == "injected copy_ failure #3"
    assert "injected copy_ failure #3" in str(err)
    assert str(err).startswith("author: ")


def test_rollback_failure_restores_what_it_can(monkeypatch: pytest.MonkeyPatch, net: Net) -> None:
    """One tensor cannot be restored: every other one is, and only it is named."""
    m = net
    before = {n: digest(t) for n, t in _slots(m)}
    raw = _raw_records(m)
    seen: Counter[int] = Counter()

    def copy_(t: torch.Tensor, src: torch.Tensor, non_blocking: bool = False) -> Any:
        seen[id(t)] += 1
        if t is m.lin.bias and seen[id(t)] == 1:
            raise RuntimeError("injected apply failure")
        if t is m.b and seen[id(t)] == 2:
            raise RuntimeError("injected restore failure")
        return _REAL_COPY(t, src, non_blocking)

    monkeypatch.setattr(torch.Tensor, "copy_", copy_)
    with pytest.raises(RollbackError) as info:
        author(m, _batch())
    monkeypatch.undo()
    assert info.value.path == "b"
    assert "injected restore failure" in str(info.value)
    assert isinstance(info.value.__cause__, RuntimeError)
    assert str(info.value.__cause__) == "injected apply failure"
    after = {n: digest(t) for n, t in _slots(m)}
    assert {n for n in before if before[n] != after[n]} == {"b"}
    assert _raw_records(m) == raw  # records are restored even for the stuck tensor
    assert drift(m) == ["b"]  # and drift reports it honestly


def test_snapshot_copies_only_overwritten_tensors(net: Net) -> None:
    m = net
    plans = _plans(m, {"a": _decl(1.0, (3, 3)), "head.weight": _decl(2.0, (3, 3))})
    snaps = _snapshot(plans, [(m, "b")])
    copies = [s for s in snaps if s.old_values is not None]
    assert [s.tensor for s in copies] == [m.a, m.head.weight]
    assert all(s.old_values is not None and s.old_values.device.type == "cpu" for s in copies)
    # the alias slot (lin.weight, whose record the tie drops) and the delete copy no values
    assert len(snaps) == 4


def test_successful_batch_returns_records_and_keeps_objects(net: Net) -> None:
    m = net
    params = dict(m.named_parameters(remove_duplicate=False))
    recs = _apply_batch(_plans(m, _batch()))
    assert all(isinstance(r, WeightRecord) for r in recs)
    assert [r.recipe.why for r in recs] == ["set 7.0", "set 8.0", "set 9.0", "set 3.0", "four"]
    assert all(p is params[n] for n, p in m.named_parameters(remove_duplicate=False))
    assert m.a.requires_grad is False
    assert m.b.requires_grad is True
    assert "weight" not in m.lin._arah_records  # the tie keeps one record
    assert drift(m) == []


# ---- the _atomic context manager (the primitive transactions and checkout use)


def test_atomic_body_exception_rolls_back_after_successful_apply(net: Net) -> None:
    m = net
    audit_before = audit(m)
    before = _state(m)
    tx = _atomic(_plans(m, _batch()), [(m, "cache")], name="edit")

    def failing_check() -> None:
        with tx:
            assert tx.records[0].recipe.why == "set 7.0"
            assert digest(m.a) != before["slots"][0][2]  # applied
            raise ValueError("check failed")

    with pytest.raises(ValueError, match="check failed"):
        failing_check()
    assert tx.state == "rolled_back"
    assert tx.records == []
    _assert_restored(m, before, audit_before)


def test_atomic_explicit_rollback_with_reason(monkeypatch: pytest.MonkeyPatch, net: Net) -> None:
    m = net
    audit_before = audit(m)
    before = _state(m)
    with _atomic(_plans(m, _batch()), name="edit") as tx:
        tx.rollback("the ref moved (lost CAS)")
        assert tx.state == "rolled_back"
        tx.rollback("again")  # a second rollback is a no-op
    _assert_restored(m, before, audit_before)
    # an explicit rollback whose restore fails raises RollbackError naming the reason
    _CopyFails(monkeypatch, m, lambda n: n > 5)  # the 5 applies pass, every restore fails
    with _atomic(_plans(m, _batch()), name="edit") as tx, pytest.raises(RollbackError) as info:
        tx.rollback("audit failed")
    monkeypatch.undo()
    assert "edit: rolling back (audit failed) failed" in str(info.value)
    assert info.value.__cause__ is None
    assert info.value.path == "scale, lin.bias, head.weight, b, a"


def test_atomic_exit_and_reuse_are_safe(net: Net) -> None:
    m = net
    tx = _atomic(_plans(m, {"a": _decl(1.0, (3, 3))}), name="edit")
    with tx:
        pass
    assert tx.state == "closed"
    after = _state(m)
    tx.__exit__(None, None, None)  # a repeated exit does nothing
    tx.__exit__(ValueError, ValueError("late"), None)
    assert _state(m) == after
    with pytest.raises(AuthoringError, match="nothing to roll back"):
        tx.rollback("too late: the snapshots are gone")
    with pytest.raises(AuthoringError, match="only once"):
        tx.__enter__()
    assert _state(m) == after
    assert records(m)["a"].recipe.why == "set 1.0"


def test_atomic_keep_is_the_commit_point(net: Net) -> None:
    m = net
    tx = _atomic(_plans(m, {"a": _decl(2.0, (3, 3))}), name="edit")
    with pytest.raises(KeyboardInterrupt), tx:  # noqa: PT012
        tx.keep()
        tx.keep()  # idempotent
        assert tx.state == "closed"
        raise KeyboardInterrupt  # after the commit point nothing is rolled back
    assert tx.state == "closed"
    assert records(m)["a"].recipe.why == "set 2.0"
    assert torch.equal(m.a.detach(), torch.full((3, 3), 2.0))
    with pytest.raises(AuthoringError, match="nothing to roll back"):
        tx.rollback("too late")
    rolled = _atomic(_plans(m, {"a": _decl(3.0, (3, 3))}), name="edit")
    with rolled:
        rolled.rollback("refused")
        with pytest.raises(AuthoringError, match="nothing to keep"):
            rolled.keep()
    with pytest.raises(AuthoringError, match="nothing to keep"):
        _atomic([], name="edit").keep()


def test_install_record_is_atomic(monkeypatch: pytest.MonkeyPatch, net: Net) -> None:
    m = net
    audit_before = audit(m)
    before = _state(m)
    r = Recipe.of(full(6.0), why="six", author="bob", dtype=torch.float32, shape=(3, 3))

    def broken(*args: object) -> WeightRecord:
        raise OSError("injected")

    monkeypatch.setattr(module_mod, "_make_record", broken)
    with pytest.raises(OSError, match="injected"):  # after the copy: the values must come back
        install_record(m.head, "weight", r, (), "parameter", root=m)
    monkeypatch.undo()
    _assert_restored(m, before, audit_before)


class Small(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.x = weight(full(1.0), why="one", author="alice", shape=(2,))
        self.y = weight(full(2.0), why="two", author="alice", shape=(2,))


def test_checkpoint_load_write_failure_is_reported_partial(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    save(Small(), tmp_path / "c")
    m = Small()
    author(m, {"x": _decl(5.0, (2,)), "y": _decl(5.0, (2,))})
    _CopyFails(monkeypatch, m, lambda n: n == 2)
    with pytest.raises(CheckpointError, match="model partly loaded") as info:
        load(m, tmp_path / "c")
    monkeypatch.undo()
    assert info.value.code == "checkpoint.partial"
    assert info.value.path in {"x", "y"}
    assert isinstance(info.value.__cause__, RuntimeError)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("k", [1, 3, 5])
def test_cuda_rollback(monkeypatch: pytest.MonkeyPatch, net: Net, k: int) -> None:
    m = net.to("cuda")
    assert drift(m) == []
    audit_before = audit(m)
    before = _state(m)
    _CopyFails(monkeypatch, m, lambda n: n == k)
    with pytest.raises(RuntimeError, match="injected"):
        author(m, _batch())
    monkeypatch.undo()
    assert all(t.device.type == "cuda" for _, t in _slots(m))
    _assert_restored(m, before, audit_before)
