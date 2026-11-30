"""Shared safetensors I/O: byte identity with save_file, error hierarchy."""

from __future__ import annotations

import ast
import functools
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from arah import _io
from arah.errors import (
    ArahError,
    CheckpointError,
    RollbackError,
    StoreConflictError,
    StoreCorruptError,
    StoreError,
    TransactionError,
)
from arah.tensor_id import digest


def _ident(t: torch.Tensor) -> torch.Tensor:
    return t


def _sample(dtype: torch.dtype) -> torch.Tensor:
    base = torch.arange(6, dtype=torch.float64).reshape(2, 3) - 2
    if dtype is torch.bool:
        return base > 0
    if dtype.is_floating_point:
        return base.to(dtype)
    return (base + 2).to(dtype)


def test_io_writer_byte_identical_to_save_file(tmp_path: Path) -> None:
    tensors = {f"t_{str(d).split('.')[-1]}": _sample(d) for d in _io.ST_DTYPE}
    entries = [(k, functools.partial(_ident, t), digest(t)) for k, t in tensors.items()]
    sha = _io.write_safetensors(tmp_path / "a.safetensors", entries)
    save_file(tensors, str(tmp_path / "b.safetensors"), metadata=_io.ST_METADATA)
    a = (tmp_path / "a.safetensors").read_bytes()
    assert a == (tmp_path / "b.safetensors").read_bytes()
    assert sha == _io.file_sha256(tmp_path / "a.safetensors")
    with pytest.raises(FileExistsError):
        _io.write_safetensors(tmp_path / "a.safetensors", entries)


def test_io_helpers_round_trip(tmp_path: Path) -> None:
    t = torch.arange(4, dtype=torch.float32)
    _io.write_safetensors(tmp_path / "w", [("x", functools.partial(_ident, t), digest(t))])
    f = _io.open_safetensors(tmp_path / "w", "w")
    assert torch.equal(_io.get_tensor(f, "x", "w"), t)
    _io.write_bytes(tmp_path / "m", b"abc")
    assert (tmp_path / "m").read_bytes() == b"abc"
    _io.fsync_dir(tmp_path)
    assert set(_io.environment()) >= {"python", "torch", "arah", "byteorder"}


def test_check_name_codes_for_both_factories() -> None:
    assert _io.check_name("a.b_1", "w") == "a.b_1"
    with pytest.raises(CheckpointError) as ci:
        _io.check_name("a b", "w")
    assert ci.value.code == "checkpoint.invalid"
    assert ci.value.path == "w"
    with pytest.raises(StoreError) as si:
        _io.check_name("a b", "w", _io.fail_store)
    assert si.value.code == "store.error"
    assert si.value.path == "w"


def test_writer_failures_use_the_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    t = torch.zeros(2)
    entries = [("x", functools.partial(_ident, t), digest(t))]
    with monkeypatch.context() as mp:
        mp.setattr(_io, "ST_MAX_HEADER_BYTES", 8)
        with pytest.raises(StoreError, match="header would be"):
            _io.write_safetensors(tmp_path / "a", entries, _io.fail_store)
        with pytest.raises(CheckpointError, match="header would be") as ci:
            _io.write_safetensors(tmp_path / "b", entries)
        assert ci.value.code is None
    bad = [("x", functools.partial(_ident, t), "0" * 64)]
    with pytest.raises(StoreError, match="changed while"):
        _io.write_safetensors(tmp_path / "c", bad, _io.fail_store)
    (tmp_path / "junk").write_bytes(b"nope")
    with pytest.raises(StoreError, match="not a readable"):
        _io.open_safetensors(tmp_path / "junk", "junk", _io.fail_store)


def test_io_has_no_runtime_import_of_module() -> None:
    tree = ast.parse(Path(_io.__file__).read_text())
    runtime = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)]
    names = {getattr(n, "module", None) for n in runtime}
    assert "arah.module" not in names


def test_error_codes_and_hierarchy() -> None:
    assert issubclass(StoreError, ArahError)
    assert issubclass(StoreConflictError, StoreError)
    assert issubclass(StoreCorruptError, StoreError)
    assert issubclass(TransactionError, ArahError)
    assert issubclass(RollbackError, TransactionError)
    assert StoreError("x").code == "store.error"
    assert StoreConflictError("x").code == "store.conflict"
    assert StoreCorruptError("x").code == "store.corrupt"
    assert TransactionError("x").code == "edit.error"
    assert RollbackError("x").code == "edit.rollback"
    assert TransactionError("x", code="edit.drift").code == "edit.drift"
    assert ArahError("x").code is None
