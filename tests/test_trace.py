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
    code = (
        "import sys\n"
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
