"""Shared safetensors I/O: byte identity with save_file, error hierarchy."""

from __future__ import annotations

import ast
import errno
import functools
import os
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


def test_st_header_rejects_reserved_metadata_and_lone_surrogates() -> None:
    """st_header rejects '__metadata__' and lone-surrogate keys before calling getters."""
    called = 0

    def fail_if_called() -> torch.Tensor:
        nonlocal called
        called += 1
        return torch.zeros(2)

    for bad_key in ("__metadata__", "\ud800", "a.\udc80.b"):
        with pytest.raises(CheckpointError) as ci:
            _io.st_header([(bad_key, fail_if_called, None)])
        assert ci.value.code == "checkpoint.invalid"
        assert ci.value.path == repr(bad_key)

        with pytest.raises(StoreError) as si:
            _io.st_header([(bad_key, fail_if_called, None)], _io.fail_store)
        assert si.value.code == "store.error"
        assert si.value.path == repr(bad_key)

    assert called == 0


def test_write_safetensors_meta_single_pass_byte_identical(tmp_path: Path) -> None:
    """Supplying meta=(dtype, shape) calls each getter exactly once and stays byte-identical."""
    tensors = {f"t_{str(d).split('.')[-1]}": _sample(d) for d in _io.ST_DTYPE}
    calls: dict[str, int] = {k: 0 for k in tensors}

    def get_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
        calls[name] += 1
        return tensor

    entries = [(k, functools.partial(get_tensor, k, t), None) for k, t in tensors.items()]
    meta = {k: (t.dtype, tuple(t.shape)) for k, t in tensors.items()}

    out_meta = tmp_path / "with_meta.safetensors"
    out_ref = tmp_path / "ref.safetensors"
    sha = _io.write_safetensors(out_meta, entries, meta=meta)
    save_file(tensors, str(out_ref), metadata=_io.ST_METADATA)

    assert out_meta.read_bytes() == out_ref.read_bytes()
    assert sha == _io.file_sha256(out_meta)
    assert all(count == 1 for count in calls.values())


def test_write_safetensors_expected_none_rejects_mutating_getter(tmp_path: Path) -> None:
    """With expected=None, write_safetensors verifies (dtype, shape) stability vs header."""
    # Case 1: shape mutates between header pass and data pass (meta=None).
    shape_calls = 0

    def mutating_shape() -> torch.Tensor:
        nonlocal shape_calls
        shape_calls += 1
        if shape_calls == 1:
            return torch.zeros((2, 3), dtype=torch.float32)
        return torch.zeros((3, 2), dtype=torch.float32)

    with pytest.raises(CheckpointError, match="changed while"):
        _io.write_safetensors(tmp_path / "mut_shape.st", [("w", mutating_shape, None)])
    assert shape_calls == 2

    # Case 2: dtype mutates between header pass and data pass (meta=None).
    dtype_calls = 0

    def mutating_dtype() -> torch.Tensor:
        nonlocal dtype_calls
        dtype_calls += 1
        if dtype_calls == 1:
            return torch.zeros((2, 3), dtype=torch.float32)
        return torch.zeros((2, 3), dtype=torch.float16)

    with pytest.raises(StoreError, match="changed while"):
        _io.write_safetensors(
            tmp_path / "mut_dtype.st", [("w", mutating_dtype, None)], _io.fail_store
        )
    assert dtype_calls == 2

    # Case 3: single-pass meta disagrees with yielded tensor's shape/dtype.
    with pytest.raises(CheckpointError, match="changed while"):
        _io.write_safetensors(
            tmp_path / "meta_mismatch.st",
            [("w", lambda: torch.zeros((2, 4), dtype=torch.float32), None)],
            meta={"w": (torch.float32, (2, 3))},
        )


def test_file_sha256_opener_dir_fd_nofollow(tmp_path: Path) -> None:
    """file_sha256 supports opener= for dir_fd + O_NOFOLLOW pinning across directory renames."""
    work_dir = tmp_path / "orig_dir"
    work_dir.mkdir()
    target = work_dir / "blob.bin"
    target.write_bytes(b"pinned-content-12345")
    expected = _io.file_sha256(target)

    link = work_dir / "link.bin"
    os.symlink(target, link)

    dir_fd = os.open(work_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:

        def opener(name: str, flags: int) -> int:
            return os.open(
                os.path.basename(name),
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                dir_fd=dir_fd,
            )

        # Symlink refused with ELOOP via O_NOFOLLOW.
        with pytest.raises(OSError, match="Too many levels of symbolic links") as ei:
            _io.file_sha256(link, opener=opener)
        assert ei.value.errno == errno.ELOOP

        # Rename the parent directory while dir_fd is held; file_sha256 still hashes via dir_fd.
        renamed = tmp_path / "moved_dir"
        work_dir.rename(renamed)
        assert not target.exists()
        assert _io.file_sha256(target, opener=opener) == expected
    finally:
        os.close(dir_fd)
