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
