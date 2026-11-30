"""Shared safetensors I/O: byte identity with save_file, error hierarchy."""

from __future__ import annotations

import functools
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from arah import _io
from arah.errors import (
    ArahError,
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


def test_check_name_error_class() -> None:
    assert _io.check_name("a.b_1", "w") == "a.b_1"
    with pytest.raises(StoreError):
        _io.check_name("a b", "w", StoreError)


def test_error_codes_and_hierarchy() -> None:
    assert issubclass(StoreError, ArahError)
    assert issubclass(StoreConflictError, StoreError)
    assert issubclass(StoreCorruptError, StoreError)
    assert issubclass(TransactionError, ArahError)
    assert issubclass(RollbackError, TransactionError)
    assert StoreConflictError("x", code="store.conflict").code == "store.conflict"
