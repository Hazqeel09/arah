"""Every python block in README.md must run."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pytest

README = Path(__file__).resolve().parent.parent / "README.md"
TEXT = README.read_text(encoding="utf-8")
FENCE = re.compile(r"^([ \t]*)```[ \t]*(\w*)[^\n]*\n(.*?)^[ \t]*```[ \t]*$", re.S | re.M)
PYTHON_LABELS = {"python", "py", "python3"}
BLOCKS = [
    textwrap.dedent(m.group(3)) for m in FENCE.finditer(TEXT) if m.group(2).lower() in PYTHON_LABELS
]
_LOOKS_PYTHON = re.compile(r"^(?:import |from \w[\w.]* import |def |class |>>> )", re.M)


def test_readme_has_python_blocks() -> None:
    assert len(BLOCKS) >= 4


def test_readme_has_no_unexecuted_python_looking_fence() -> None:
    for m in FENCE.finditer(TEXT):
        label = m.group(2).lower()
        if label not in PYTHON_LABELS and (label == "" or label in {"pycon", "ipython"}):
            assert not _LOOKS_PYTHON.search(m.group(3)), (
                f"README has a python-looking fence labelled {label!r} that is not executed; "
                "label it python"
            )


@pytest.mark.parametrize("i", range(len(BLOCKS)))
def test_readme_block_runs(i: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # blocks may write checkpoints to the working directory
    exec(compile(BLOCKS[i], f"README.md[block {i}]", "exec"), {"__name__": "__readme__"})
