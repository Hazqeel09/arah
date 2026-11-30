"""Suite-wide guards: no test may leak torch global state into later tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from torch.overrides import _get_current_function_mode_stack


@pytest.fixture(autouse=True)
def _no_leaked_torch_state() -> Iterator[None]:
    yield
    assert _get_current_function_mode_stack() == [], "a test left a torch function mode active"
    assert torch.get_default_device() == torch.device("cpu"), "a test changed the default device"
    assert torch.get_default_dtype() == torch.float32, "a test changed the default dtype"
