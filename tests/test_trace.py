"""Tests for arah.trace (lightweight diagnostic call tracer, off-POSIX, thread-safe, nestable)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from arah.errors import ArahError, FeedbackError
from arah.trace import _ACTIVE_HOOKS, TraceEvent, read_trace, trace_calls


def test_trace_zero_overhead_and_off_posix_isolation() -> None:
    import ast

    # 1. Subprocess check with fcntl=None verifying off-POSIX safety and zero eager arah.store
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys\n"
        f"sys.path.insert(0, {src_root!r})\n"
        "sys.modules['fcntl'] = None\n"
        "import arah.trace as tr\n"
        "assert 'arah.store' not in sys.modules, 'eagerly imported arah.store'\n"
        "assert sys.modules.get('fcntl') is None\n"
        "assert len(tr._ACTIVE_HOOKS) == 0\n"
        "import tempfile, types\n"
        "from pathlib import Path\n"
        "mod = types.ModuleType('dummy_pure')\n"
        "def add(a, b): return a + b\n"
        "mod.add = add\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    p = Path(td) / 'trace.jsonl'\n"
        "    with tr.trace_calls(p, targets=[(mod, 'add')]) as sess:\n"
        "        assert mod.add(2, 3) == 5\n"
        "    assert mod.add is add\n"
        "    assert len(tr._ACTIVE_HOOKS) == 0\n"
        "    evs = tr.read_trace(p)\n"
        "    assert len(evs) == 1 and evs[0].status == 'ok'\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    # 2. AST check: src/arah/trace.py itself has ZERO top-level torch, numpy, fcntl, or arah.store
    trace_src = Path(__file__).resolve().parents[1] / "src" / "arah" / "trace.py"
    tree = ast.parse(trace_src.read_text(encoding="utf-8"))
    forbidden_roots = ("torch", "numpy", "fcntl", "arah.store")
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in forbidden_roots, f"trace.py eagerly imports {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for root in forbidden_roots:
                assert mod != root, f"trace.py eagerly imports from {mod}"
                assert not mod.startswith(f"{root}."), f"trace.py eagerly imports from {mod}"


def test_trace_calls_default_entrypoints_and_lazy_parent_restoration(tmp_path: Path) -> None:
    import arah
    import arah.eval.sequential as seq_mod
    import arah.fb.solvers as solvers_mod

    orig_ridge = solvers_mod.ridge_fit
    orig_grapa = seq_mod.grapa_eprocess
    trace_file = tmp_path / "default_trace.jsonl"

    with trace_calls(trace_file) as session:
        assert session.active is True
        res = arah.ridge_fit([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [2.0, 3.0, 5.0])
        assert res.train_mse < 1e-3
        ep = seq_mod.grapa_eprocess([0.3] * 10)
        assert ep.n_obs == 10

    assert session.active is False
    # Exact restoration on BOTH submodule and lazy-export parent package!
    assert solvers_mod.ridge_fit is orig_ridge
    assert seq_mod.grapa_eprocess is orig_grapa
    assert arah.ridge_fit is orig_ridge
    assert len(_ACTIVE_HOOKS) == 0

    events = read_trace(trace_file)
    assert len(events) == 2
    assert {e.function for e in events} == {
        "arah.fb.solvers.ridge_fit",
        "arah.eval.sequential.grapa_eprocess",
    }
    assert all(e.status == "ok" and e.elapsed_ms >= 0.0 for e in events)

    summary = session.summary()
    assert summary["total_calls"] == 2
    assert summary["total_errors"] == 0
    assert summary["functions"]["arah.fb.solvers.ridge_fit"]["calls"] == 1
    assert json.dumps(summary, allow_nan=False)


def test_trace_calls_exception_restoration_errors_and_no_data_leakage(tmp_path: Path) -> None:
    import arah.fb.solvers as solvers_mod

    orig_ridge = solvers_mod.ridge_fit
    trace_file = tmp_path / "err_trace.jsonl"
    secret_value = 987654.321
    secret_tensor = torch.full((3, 2), secret_value, dtype=torch.float64)
    secret_holdout = {"holdout_secret_score": 0.99912345}

    dummy_mod = types.ModuleType("dummy_secret_mod")

    def inspect_inputs(x: Any, scores: dict[str, float], scalar: float) -> int:
        _ = (x, scores, scalar)
        return 1

    dummy_mod.inspect_inputs = inspect_inputs  # type: ignore[attr-defined]

    def _run_traced_with_error() -> Any:
        with trace_calls(
            trace_file,
            targets=[(solvers_mod, "ridge_fit"), (dummy_mod, "inspect_inputs")],
            include_shapes=True,
        ) as sess:
            session_box.append(sess)
            dummy_mod.inspect_inputs(secret_tensor, secret_holdout, secret_value)  # type: ignore[attr-defined]
            # Triggers FeedbackError (invalid empty input)
            solvers_mod.ridge_fit([], [])

    session_box: list[Any] = []
    with pytest.raises(FeedbackError):
        _run_traced_with_error()
    session = session_box[0]

    # Restored cleanly even after exception!
    assert solvers_mod.ridge_fit is orig_ridge
    assert dummy_mod.inspect_inputs is inspect_inputs  # type: ignore[attr-defined]
    assert len(_ACTIVE_HOOKS) == 0

    raw_text = trace_file.read_text(encoding="utf-8")
    # Zero raw tensor values, scalar values, or holdout dict keys/values leaked!
    assert "987654" not in raw_text
    assert "0.99912345" not in raw_text
    assert "holdout_secret_score" not in raw_text

    events = read_trace(trace_file)
    assert len(events) == 2
    assert events[0].status == "ok"
    assert events[0].input_shapes is not None
    assert events[0].input_shapes["args"][0]["shape"] == (3, 2)
    assert events[0].to_json()["input_shapes"]["args"][0]["shape"] == [3, 2]
    assert events[0].input_shapes["args"][1] == {"len": 1, "type": "dict"}
    assert events[0].input_shapes["args"][2] == {"type": "float"}

    assert events[1].status == "error"
    assert events[1].error_type == "FeedbackError"
    assert events[1].error_code is not None
    assert events[1].error_code.startswith("fb.")

    summary = session.summary()
    assert summary["total_calls"] == 2
    assert summary["total_errors"] == 1
    assert summary["functions"]["arah.fb.solvers.ridge_fit"]["errors"] == 1


def test_trace_calls_nested_reentrant_class_methods_and_threads(tmp_path: Path) -> None:
    class Worker:
        @staticmethod
        def compute(arr: np.ndarray[Any, Any]) -> float:
            return float(np.sum(arr))

        def scale(self, x: float) -> float:
            return x * 2.0

    orig_static = Worker.__dict__["compute"]
    w = Worker()
    p_outer = tmp_path / "outer.jsonl"
    p_inner = tmp_path / "inner.jsonl"
    p_mt = tmp_path / "mt.jsonl"

    # Nested contexts share one hook slot and both receive events
    with trace_calls(p_outer, targets=[(Worker, "compute"), (w, "scale")]) as s_outer:
        Worker.compute(np.ones((2, 3)))
        with trace_calls(p_inner, targets=[(Worker, "compute")]) as s_inner:
            Worker.compute(np.zeros((4,)))
            w.scale(3.5)

    assert Worker.__dict__["compute"] is orig_static
    assert "scale" not in w.__dict__
    assert len(_ACTIVE_HOOKS) == 0

    assert s_outer.summary()["total_calls"] == 3
    assert s_inner.summary()["total_calls"] == 1
    assert len(read_trace(p_outer)) == 3
    assert len(read_trace(p_inner)) == 1

    # Thread-safe concurrent tracing into one JSONL file
    mod = types.ModuleType("dummy_mt")

    def work(k: int) -> int:
        return k * k

    mod.work = work  # type: ignore[attr-defined]
    n_threads = 6
    calls_per_thread = 15

    with trace_calls(p_mt, targets=[(mod, "work")], include_shapes=False, flush=True) as s_mt:
        errors: list[BaseException] = []

        def _runner(tid: int) -> None:
            try:
                for i in range(calls_per_thread):
                    mod.work(tid * 100 + i)  # type: ignore[attr-defined]
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_runner, args=(t,)) for t in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors

    assert mod.work is work  # type: ignore[attr-defined]
    mt_events = read_trace(p_mt)
    assert len(mt_events) == n_threads * calls_per_thread
    assert all(e.input_shapes is None for e in mt_events)
    assert s_mt.summary()["total_calls"] == n_threads * calls_per_thread


def test_read_trace_and_event_validation_rejects_malformed(tmp_path: Path) -> None:
    with pytest.raises(ArahError) as exc_missing:
        read_trace(tmp_path / "does_not_exist.jsonl")
    assert exc_missing.value.code == "trace.io"

    bad_nan = tmp_path / "nan.jsonl"
    bad_nan.write_text(
        '{"call_id":"c1","elapsed_ms":NaN,"error_code":null,"error_type":null,'
        '"function":"f","status":"ok","ts_utc":"2026-01-01T00:00:00Z"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ArahError) as exc_nan:
        read_trace(bad_nan)
    assert exc_nan.value.code == "trace.invalid"

    ev = TraceEvent(
        ts_utc="2026-01-01T00:00:00Z",
        call_id="call-000001",
        function="pkg.fn",
        elapsed_ms=1.25,
        status="ok",
    )
    assert TraceEvent.from_json(ev.to_json()) == ev


def test_trace_nested_and_overlapping_pep562_no_double_wrap_or_leak(tmp_path: Path) -> None:
    # Simulate a PEP 562 lazy-export parent package + child submodule in sys.modules
    pkg_name = "_arah_test_pep562_pkg"
    sub_name = f"{pkg_name}.sub"
    pkg = types.ModuleType(pkg_name)
    sub = types.ModuleType(sub_name)

    def orig_fn(x: int) -> int:
        return x * 3

    sub.fn = orig_fn  # type: ignore[attr-defined]

    def _pkg_getattr(name: str) -> Any:
        if name == "fn":
            val = sub.fn  # type: ignore[attr-defined]
            pkg.__dict__["fn"] = val
            return val
        raise AttributeError(name)

    pkg.__getattr__ = _pkg_getattr  # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg
    sys.modules[sub_name] = sub

    try:
        # 1. Nested tracing where PEP 562 caches the outer wrapper before inner enters:
        #    MUST NOT double-wrap or double-count (1 call == total_calls == 1)!
        p1 = tmp_path / "nest1.jsonl"
        p2 = tmp_path / "nest2.jsonl"
        with trace_calls(p1, targets=[(sub, "fn")]) as s1:
            # Trigger PEP 562 lazy export while s1 is active (caches wrapper in pkg.__dict__)
            _ = pkg.fn
            with trace_calls(p2, targets=[(sub, "fn")]) as s2:
                assert pkg.fn(7) == 21
        assert s1.summary()["total_calls"] == 1
        assert s2.summary()["total_calls"] == 1
        assert sub.fn is orig_fn  # type: ignore[attr-defined]
        assert pkg.fn is orig_fn
        assert len(_ACTIVE_HOOKS) == 0

        # 2. Nested tracing when pkg.fn was ALREADY cached before outer entered:
        #    both outer and inner MUST count 1 call (neither missed nor double-counted)!
        p1b = tmp_path / "nest1b.jsonl"
        p2b = tmp_path / "nest2b.jsonl"
        assert pkg.__dict__["fn"] is orig_fn
        with (
            trace_calls(p1b, targets=[(sub, "fn")]) as s1b,
            trace_calls(p2b, targets=[(sub, "fn")]) as s2b,
        ):
            assert pkg.fn(4) == 12
        assert s1b.summary()["total_calls"] == 1
        assert s2b.summary()["total_calls"] == 1
        assert sub.fn is orig_fn  # type: ignore[attr-defined]
        assert pkg.fn is orig_fn
        assert len(_ACTIVE_HOOKS) == 0

        # 3. Overlapping non-LIFO session exit with PEP 562 cache:
        #    s_a exits FIRST, s_b exits SECOND -> pkg.fn MUST restore to orig_fn (no stale wrapper)!
        pkg.__dict__.pop("fn", None)
        pa = tmp_path / "ov_a.jsonl"
        pb = tmp_path / "ov_b.jsonl"
        sa = trace_calls(pa, targets=[(sub, "fn")])
        sb = trace_calls(pb, targets=[(pkg, "fn")])
        sa.__enter__()
        _ = pkg.fn  # caches sa's wrapper into pkg.__dict__
        sb.__enter__()
        sa.__exit__(None, None, None)  # non-LIFO: outer exits first!
        assert pkg.fn(5) == 15
        sb.__exit__(None, None, None)

        assert sub.fn is orig_fn  # type: ignore[attr-defined]
        assert pkg.fn is orig_fn
        assert len(_ACTIVE_HOOKS) == 0
        assert sa.summary()["total_calls"] == 0
        assert sb.summary()["total_calls"] == 1
    finally:
        sys.modules.pop(sub_name, None)
        sys.modules.pop(pkg_name, None)


def test_trace_inherited_descriptors_broken_shape_read_errors_and_teardown_sync(
    tmp_path: Path,
) -> None:
    # MEDIUM-3a: Inherited @classmethod and @staticmethod detected via inspect.getattr_static
    class Base:
        tag = "base"

        @classmethod
        def cls_op(cls, x: int) -> str:
            return f"{cls.tag}:{x}"

        @staticmethod
        def stat_op(x: int) -> int:
            return x + 10

    class Child(Base):
        tag = "child"

    p_inh = tmp_path / "inh.jsonl"
    with trace_calls(p_inh, targets=[(Child, "cls_op"), (Child, "stat_op")]) as s_inh:
        assert Child.cls_op(3) == "child:3"
        assert Child.stat_op(4) == 14
    assert "cls_op" not in Child.__dict__
    assert "stat_op" not in Child.__dict__
    assert Child.cls_op(1) == "child:1"
    assert Child.stat_op(1) == 11
    assert s_inh.summary()["total_calls"] == 2
    assert len(_ACTIVE_HOOKS) == 0

    # MEDIUM-3b: Broken .shape / .dtype properties never crash _describe_value_shape
    class BrokenObj:
        @property
        def shape(self) -> Any:
            raise RuntimeError("broken shape property")

        @property
        def dtype(self) -> Any:
            raise RuntimeError("broken dtype property")

    class BrokenDtypeObj:
        shape = (2, 3)

        @property
        def dtype(self) -> Any:
            raise RuntimeError("broken dtype")

    mod = types.ModuleType("dummy_broken_shape")

    def consume(a: Any, b: Any) -> int:
        _ = (a, b)
        return 42

    mod.consume = consume  # type: ignore[attr-defined]
    p_brk = tmp_path / "broken_shape.jsonl"
    with trace_calls(p_brk, targets=[(mod, "consume")], include_shapes=True) as s_brk:
        assert mod.consume(BrokenObj(), BrokenDtypeObj()) == 42  # type: ignore[attr-defined]
    evs_brk = read_trace(p_brk)
    assert len(evs_brk) == 1
    assert evs_brk[0].status == "ok"
    assert s_brk.summary()["total_calls"] == 1

    # MEDIUM-3c: read_trace catches invalid UTF-8, deep nesting, and 1e400 -> inf in input_shapes
    bad_utf8 = tmp_path / "bad_utf8.jsonl"
    bad_utf8.write_bytes(b"\xff\xfe\n")
    with pytest.raises(ArahError) as exc_utf8:
        read_trace(bad_utf8)
    assert exc_utf8.value.code == "trace.invalid"

    bad_deep = tmp_path / "bad_deep.jsonl"
    deep_arr = "[" * 2000 + "1" + "]" * 2000
    bad_deep.write_text(
        '{"call_id":"c1","elapsed_ms":0.1,"error_code":null,"error_type":null,'
        f'"function":"f","input_shapes":{{"x":{deep_arr}}},"status":"ok",'
        '"ts_utc":"2026-01-01T00:00:00Z"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ArahError) as exc_deep:
        read_trace(bad_deep)
    assert exc_deep.value.code == "trace.invalid"

    bad_inf_shape = tmp_path / "bad_inf_shape.jsonl"
    bad_inf_shape.write_text(
        '{"call_id":"c1","elapsed_ms":0.1,"error_code":null,"error_type":null,'
        '"function":"f","input_shapes":{"x":1e400},"status":"ok",'
        '"ts_utc":"2026-01-01T00:00:00Z"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ArahError) as exc_inf:
        read_trace(bad_inf_shape)
    assert exc_inf.value.code == "trace.invalid"

    with pytest.raises(ArahError) as exc_surr:
        TraceEvent(
            ts_utc="2026-01-01T00:00:00Z",
            call_id="c1",
            function="f",
            elapsed_ms=0.1,
            status="ok",
            input_shapes={"k": "bad\ud800val"},
        )
    assert exc_surr.value.code == "trace.invalid"

    # MEDIUM-4a: In-flight call finishing AFTER __exit__ MUST NOT append to _events without disk I/O
    entered = threading.Event()
    release = threading.Event()
    mod_sync = types.ModuleType("dummy_sync")

    def slow_fn() -> int:
        entered.set()
        release.wait(timeout=5.0)
        return 7

    mod_sync.slow_fn = slow_fn  # type: ignore[attr-defined]
    p_sync = tmp_path / "sync.jsonl"
    s_sync = trace_calls(p_sync, targets=[(mod_sync, "slow_fn")], append=False)
    result_box: list[int] = []

    def _worker() -> None:
        result_box.append(mod_sync.slow_fn())  # type: ignore[attr-defined]

    with s_sync:
        th = threading.Thread(target=_worker)
        th.start()
        assert entered.wait(timeout=5.0)
    # Session has now exited while slow_fn is still in flight; let slow_fn finish
    release.set()
    th.join(timeout=5.0)
    assert result_box == [7]
    assert len(s_sync.events) == len(read_trace(p_sync)) == 0
    assert mod_sync.slow_fn is slow_fn  # type: ignore[attr-defined]

    # MEDIUM-4b: Re-entering a TraceSession with append=False resets _events and _counter cleanly
    p_re = tmp_path / "reenter.jsonl"
    mod_re = types.ModuleType("dummy_re")

    def ping(v: int) -> int:
        return v

    mod_re.ping = ping  # type: ignore[attr-defined]
    s_re = trace_calls(p_re, targets=[(mod_re, "ping")], append=False)
    with s_re:
        mod_re.ping(1)  # type: ignore[attr-defined]
        mod_re.ping(2)  # type: ignore[attr-defined]
    assert len(s_re.events) == 2
    assert len(read_trace(p_re)) == 2
    with s_re:
        mod_re.ping(3)  # type: ignore[attr-defined]
    assert len(s_re.events) == 1
    assert s_re.events[0].call_id == "call-000001"
    assert len(read_trace(p_re)) == 1
    assert len(_ACTIVE_HOOKS) == 0
