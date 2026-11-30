"""The flush-to-zero probe covers torch's intra-op worker threads, not only the caller."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest
import torch

from arah import _fpenv
from arah.errors import UnsupportedPlatformError

# Reproduces the review probe: the intra-op pool is created while FTZ is on, then FTZ is
# turned off on the calling thread only. The pool threads keep flushing subnormals.
_POOL_TAINTED = textwrap.dedent(
    """
    import torch
    torch.set_num_threads(8)
    torch.set_flush_denormal(True)
    _ = torch.ones(4_000_000, dtype=torch.float64) * 1.5   # spawns the pool while FTZ is on
    torch.set_flush_denormal(False)

    import arah
    from arah import _fpenv
    from arah.errors import UnsupportedPlatformError
    from arah.recipe import full

    assert _fpenv._thread_ok(), "the calling thread is clean"
    assert not _fpenv._pool_ok(), "the pool keeps flushing"
    assert not _fpenv.gradual_underflow()
    r = arah.Recipe.of(1.5 * full(2.0**-1060), why="x", author="y", dtype=torch.float64,
                       shape=(4_000_000,))
    try:
        r.materialize()
    except UnsupportedPlatformError as e:
        assert e.code == "fp.flush_to_zero"
        assert "restart the process" in str(e), str(e)
        assert "worker threads" in str(e), str(e)
        print("REFUSED")
    else:
        print("COMPUTED")
    """
)


def test_ftz_inherited_by_worker_pool_is_refused() -> None:
    if not torch.set_flush_denormal(False):
        pytest.skip("this CPU cannot flush denormals")
    out = subprocess.run(
        [sys.executable, "-c", _POOL_TAINTED], capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "REFUSED"


def test_clean_process_passes_both_probes() -> None:
    assert _fpenv._thread_ok()
    assert _fpenv._pool_ok()
    assert _fpenv.gradual_underflow()
    _fpenv.check_gradual_underflow()


def test_pool_probe_size_scales_with_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []
    real_full = torch.full

    def spy(size: tuple[int, ...], *args: object, **kwargs: object) -> torch.Tensor:
        sizes.append(size[0])
        return real_full(size, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch, "get_num_threads", lambda: 3)
    monkeypatch.setattr(torch, "full", spy)
    assert _fpenv._pool_ok()
    assert sizes == [3 * _fpenv.POOL_PROBE_PER_THREAD] * 2  # float32 and float64


def test_calling_thread_message_names_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_fpenv, "_thread_ok", lambda: False)
    with pytest.raises(UnsupportedPlatformError, match=r"set_flush_denormal\(False\)") as e:
        _fpenv.check_gradual_underflow()
    assert e.value.code == "fp.flush_to_zero"


def test_pool_message_says_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_fpenv, "_pool_ok", lambda: False)
    with pytest.raises(UnsupportedPlatformError, match="restart the process"):
        _fpenv.check_gradual_underflow()


# --------------------------------------------------------------------------- re-entrancy


def _count_probes(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    counts = {"thread": 0, "pool": 0}
    real_thread, real_pool = _fpenv._thread_ok, _fpenv._pool_ok

    def thread() -> bool:
        counts["thread"] += 1
        return real_thread()

    def pool() -> bool:
        counts["pool"] += 1
        return real_pool()

    monkeypatch.setattr(_fpenv, "_thread_ok", thread)
    monkeypatch.setattr(_fpenv, "_pool_ok", pool)
    return counts


def test_nested_exact_fp_probes_only_at_the_outermost(monkeypatch: pytest.MonkeyPatch) -> None:
    counts = _count_probes(monkeypatch)
    with _fpenv.exact_fp(user_code=False):
        assert counts == {"thread": 1, "pool": 1}
        for _ in range(100):
            with _fpenv.exact_fp(user_code=False), _fpenv.exact_fp(user_code=False):
                pass
        assert counts == {"thread": 1, "pool": 1}
    assert counts == {"thread": 2, "pool": 1}  # exit: the thread only (no user code)


def test_nested_user_code_makes_the_outer_exit_recheck_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = _count_probes(monkeypatch)
    with _fpenv.exact_fp(user_code=False):
        with _fpenv.exact_fp(user_code=True):
            pass
        assert counts["pool"] == 1  # the nested exit probes nothing
    assert counts == {"thread": 2, "pool": 2}


def test_exact_fp_refuses_after_nested_user_code_enabled_ftz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flushed = {"pool": False}
    monkeypatch.setattr(_fpenv, "_pool_ok", lambda: not flushed["pool"])
    with (
        pytest.raises(UnsupportedPlatformError) as e,
        _fpenv.exact_fp(user_code=False),
        _fpenv.exact_fp(user_code=True),
    ):
        flushed["pool"] = True  # a weight function tainted the pool
    assert e.value.code == "fp.flush_to_zero"


def test_exact_fp_guard_is_reset_after_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    counts = _count_probes(monkeypatch)
    with pytest.raises(KeyError), _fpenv.exact_fp(user_code=False):
        raise KeyError("x")
    assert counts == {"thread": 1, "pool": 1}  # no exit probe after a failed body
    assert _fpenv._ACTIVE.get() is None
    with _fpenv.exact_fp(user_code=False):
        pass
    assert counts == {"thread": 3, "pool": 2}  # a fresh outermost guard probes again


def test_exact_fp_in_another_thread_probes_on_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    counts = _count_probes(monkeypatch)
    errors: list[BaseException] = []

    def other() -> None:
        try:
            with _fpenv.exact_fp(user_code=False):
                pass
        except BaseException as e:  # reported to the test thread
            errors.append(e)

    with _fpenv.exact_fp(user_code=False):
        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert not errors
    assert counts["pool"] == 2  # the main guard and the other thread's own guard
