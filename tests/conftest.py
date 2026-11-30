"""Suite-wide guards: no test may leak torch global state into later tests."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
import torch
from hypothesis import settings
from torch.overrides import _get_current_function_mode_stack

from arah._fpenv import gradual_underflow

# CI runs hypothesis derandomized (examples derived from each test, no example database),
# so a CI failure is reproducible and CI never flakes on a newly found example. Locally the
# default profile keeps exploring with random seeds. Select explicitly with
# HYPOTHESIS_PROFILE=ci|dev; CI (the CI env var, set by GitHub Actions) defaults to ci.
settings.register_profile("ci", derandomize=True, database=None, print_blob=True)
settings.register_profile("dev")
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci" if os.environ.get("CI") else "dev"))


@pytest.fixture(autouse=True)
def _no_leaked_torch_state() -> Iterator[None]:
    yield
    assert _get_current_function_mode_stack() == [], "a test left a torch function mode active"
    assert torch.get_default_device() == torch.device("cpu"), "a test changed the default device"
    assert torch.get_default_dtype() == torch.float32, "a test changed the default dtype"
    assert gradual_underflow(), "a test left subnormal flush-to-zero enabled"
