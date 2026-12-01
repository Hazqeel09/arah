"""Compiled donor artifacts: atomic write, strict verification, and store commits.

A compiled artifact is a directory containing exactly two regular files:

* ``weights.safetensors``: streamed via :func:`arah._io.write_safetensors`, storing packed
  donor tensor blobs (``packed/<tensor>/<suffix>``), evaluated overlay blocks
  (``overlay/<tensor>/<index>``), embedded :class:`~arah.Module` tensor values
  (``embedded/<prefix>/<param>``), and any ``Imported`` blobs referenced by embedded
  module recipes (``__arah_import__/<digest>``);
* ``manifest.json``: canonical JSON (:mod:`arah._canonical`) with ``format = "arah-compiled-v1"``,
  holding the :class:`~arah.compress.certificate.PartitionCertificate`, packed blob metadata
  and digests, overlay specs, embedded module schemas and recipes, compile record,
  ``config_digest``, ``weights_sha256``, and environment metadata.

All directory and file operations use POSIX ``dir_fd`` with ``O_NOFOLLOW``, ``O_CLOEXEC``,
and ``O_NONBLOCK`` plus ``S_ISREG`` verification so symlinks, FIFOs, and existing targets are
refused without TOCTOU gaps.
"""

from __future__ import annotations

import contextlib
import copy
import errno
import functools
import hmac
import math
import os
import re
import secrets
import shutil
import stat
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import torch

import arah
from arah import _io
from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah._exact import MATMUL_MAX_INNER
from arah._fpenv import exact_fp
from arah._util import HEX64_RE, MAX_DIM
from arah.basis import Basis, check_text, text_problem
from arah.compress.certificate import (
    PackedBlobSpec,
    PartitionCertificate,
    _overlays_digest_of,
    expected_packed_keys,
    expected_packed_specs,
    overlay_values,
)
from arah.compress.formats import (
    _COMPUTE_DTYPES,
    Int4Group,
    Int8Channel,
    Int8Group,
    PackedTensors,
    _normalize_dtype_choice,
    bytes_of,
    format_from_json,
    pack,
)
from arah.compress.plan import CompressionPlan, _check_embedded_unchanged, _prefixes_collide
from arah.donor._safetensors import TensorInfo, pread_exact, read_safetensors_header
from arah.donor.handle import DonorExposure
from arah.donor.lazy import _clear_exc_frames
from arah.edit.stats import build_changes
from arah.edit.tracking import track, untrack
from arah.edit.transaction import edit
from arah.errors import (
    ArahError,
    BudgetError,
    CanonicalFormError,
    CanonicalTypeError,
    CertificateError,
    CheckpointBudgetError,
    CheckpointError,
    CompressionError,
    UnsupportedPlatformError,
)
from arah.module import (
    Module,
    WeightRecord,
    _groups,
    buffer,
    check_record_json,
    origin_summary,
)
from arah.recipe import EvalBudget, FromFunction, ImportCache, Imported, Overlay, Recipe, imported
from arah.recipe.base import MAX_DEPTH, MAX_NODES, MAX_RANK, check_shape
from arah.recipe.cost import aggregate_ops_limit
from arah.recipe.external import _allow_unverified_functions
from arah.recipe.recipe import _OVERLAY_KEYS, OVERLAY_OPS
from arah.region import Region
from arah.store.objects import (
    CheckResults,
    Commit,
    GradientInfo,
    Harness,
    RecordObject,
    TensorChange,
    TreeEntry,
    TreeObject,
    update_trees,
)
from arah.store.repo import AUTHOR_MAX, MESSAGE_MAX, Store, check_branch
from arah.tensor_id import TensorSpec, digest, dtype_from_name, dtype_name

if TYPE_CHECKING:
    from arah.donor.handle import Donor
    from arah.donor.lazy import DonorResolver

__all__ = [
    "FORMAT",
    "MANIFEST_FILE",
    "MANIFEST_MAX_BYTES",
    "WEIGHTS_FILE",
    "CompiledArtifact",
    "EmbeddedModuleSpec",
    "EmbeddedTensorMeta",
    "PackedBlobMeta",
    "commit_compiled",
    "read_compiled",
    "write_compiled",
]

FORMAT = "arah-compiled-v1"
"""Value of the compiled artifact manifest's ``format`` key."""

WEIGHTS_FILE = "weights.safetensors"
MANIFEST_FILE = "manifest.json"
MANIFEST_MAX_BYTES = 256 * 1024 * 1024
"""Largest ``manifest.json`` :func:`read_compiled` will read."""

_PACKED_PREFIX = "packed/"
_OVERLAY_PREFIX = "overlay/"
_EMBEDDED_PREFIX = "embedded/"
_IMPORT_PREFIX = "__arah_import__/"

_RULE_KEYS = frozenset({"kind", "target", "format", "why", "matched"})
_RULE_KINDS = frozenset({"dedup_exact", "name", "predicate"})
_DONOR_FORMATS = frozenset({"safetensors", "pickle_zip", "torchscript"})
_DONOR_LOADERS = frozenset({"auto", "safetensors", "torch_zip", "torchscript"})

_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)[0-9A-Za-z.+-]*")
_CLASS_RE = re.compile(r"[^\s:]+:[^\s:]+")
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_FN_KEY_RE = re.compile(rf"{_IDENT}(?:\.{_IDENT})*:{_IDENT}(?:\.{_IDENT})*")
_ENV_KEYS = frozenset({"python", "torch", "numpy", "safetensors", "arah", "platform", "byteorder"})

_BLOB_META_KEYS = frozenset({"key", "dtype", "shape", "digest"})
_EMBEDDED_TENSOR_KEYS = frozenset({"key", "digest"})
_EMBEDDED_MODULE_KEYS = frozenset(
    {
        "model_class",
        "parameter_schema",
        "records",
        "tensors",
        "imports",
        "origin_summary",
        "user_code",
    }
)
_MANIFEST_KEYS = frozenset(
    {
        "format",
        "arah_version",
        "certificate",
        "packed_tensors",
        "overlays",
        "embedded_modules",
        "compile_record",
        "config_digest",
        "weights_sha256",
        "environment",
    }
)
_COMPILE_RECORD_KEYS = frozenset(
    {
        "donor_digest",
        "donor_format",
        "donor_loader",
        "donor_pinned",
        "donor_exposure",
        "root",
        "rules",
    }
)


def _build_posix_flags() -> tuple[int, int, int, int]:
    try:
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
        dir_nofollow = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        create_extra = os.O_NOFOLLOW | os.O_CLOEXEC
        read_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    except AttributeError as exc:
        raise UnsupportedPlatformError(
            "arah compiled artifacts require POSIX open flags "
            "(O_DIRECTORY, O_NOFOLLOW, O_NONBLOCK, O_CLOEXEC); this platform is not supported"
        ) from exc
    return dir_flags, dir_nofollow, create_extra, read_flags


_DIR_FLAGS: int
_DIR_NOFOLLOW_FLAGS: int
_CREATE_EXTRA_FLAGS: int
_READ_FLAGS: int
_DIR_FLAGS, _DIR_NOFOLLOW_FLAGS, _CREATE_EXTRA_FLAGS, _READ_FLAGS = _build_posix_flags()


# --------------------------------------------------------------------------------------
# Error & POSIX helpers


def _fail_artifact(where: str, message: str) -> CheckpointError:
    if not where:
        return CheckpointError(message, code="checkpoint.invalid")
    return CheckpointError(f"{where}: {message}", code="checkpoint.invalid", path=where)


def _comp_err(
    message: str,
    *,
    code: str = "compress.artifact",
    path: str | None = None,
    hint: str | None = None,
) -> CompressionError:
    return CompressionError(message, code=code, path=path, hint=hint)


def _check_hex64(v: object, where: str) -> str:
    if type(v) is not str or not HEX64_RE.fullmatch(v):
        raise _fail_artifact(where, f"must be 64 lowercase hex characters, got {v!r}")
    return v


def _check_utf8(v: object, where: str, *, nonempty: bool = True) -> str:
    if type(v) is not str or "\x00" in v or (nonempty and not v):
        raise _fail_artifact(where, f"must be a valid string without NUL bytes, got {v!r}")
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        raise _fail_artifact(where, "contains a lone surrogate; must be valid UTF-8") from None
    return v


def _parse_dest_dir(raw: object, *, for_read: bool) -> Path:
    err_cls: type[ArahError] = CheckpointError if for_read else CompressionError
    if isinstance(raw, (bytes, bytearray)):
        raise err_cls("artifact directory path must be str or PathLike[str], not bytes")
    if not isinstance(raw, (str, os.PathLike)):
        raise err_cls(
            f"artifact directory path must be str or PathLike[str], got {type(raw).__name__}"
        )
    try:
        s = os.fspath(raw)
    except TypeError:
        raise err_cls(
            f"artifact directory path must be str or PathLike[str], got {type(raw).__name__}"
        ) from None
    if type(s) is not str or not s or "\x00" in s:
        raise err_cls(
            f"artifact directory path must be a non-empty string without NUL, got {raw!r}"
        )
    try:
        s.encode("utf-8")
        os.fsencode(s)
    except UnicodeEncodeError:
        raise err_cls(f"artifact directory path {s!r} contains a lone surrogate") from None
    p = Path(os.path.abspath(s))
    if not p.name or p.name in (".", ".."):
        raise err_cls(f"artifact directory path must name a directory, got {raw!r}")
    return p


def _dir_opener(dir_fd: int) -> _io.Opener:
    def opener(name: str, flags: int) -> int:
        return os.open(
            os.path.basename(name),
            flags | _CREATE_EXTRA_FLAGS,
            0o644,
            dir_fd=dir_fd,
        )

    return opener


def _dir_read_opener(dir_fd: int, *, expect_stat: os.stat_result | None = None) -> _io.Opener:
    def opener(name: str, flags: int) -> int:
        base = os.path.basename(name)
        fd = os.open(base, _READ_FLAGS, dir_fd=dir_fd)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise CheckpointError(
                    f"{base!r} is not a regular file",
                    code="checkpoint.invalid",
                    path=base,
                )
            if expect_stat is not None and (st.st_dev, st.st_ino, st.st_size) != (
                expect_stat.st_dev,
                expect_stat.st_ino,
                expect_stat.st_size,
            ):
                raise CheckpointError(
                    f"{base!r} was replaced or modified during verification",
                    code="checkpoint.invalid",
                    path=base,
                )
        except BaseException:
            os.close(fd)
            raise
        return fd

    return opener


def _open_reg_in_dir(dir_fd: int, name: str, what: str) -> int:
    try:
        fd = os.open(name, _READ_FLAGS, dir_fd=dir_fd)
    except FileNotFoundError:
        raise CheckpointError(
            f"missing {what}: {name!r}", code="checkpoint.invalid", path=name
        ) from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise CheckpointError(
                f"{what} {name!r} is a symbolic link (refused)",
                code="checkpoint.invalid",
                path=name,
            ) from None
        if exc.errno in (errno.EISDIR, errno.ENXIO):
            raise CheckpointError(
                f"{what} {name!r} is not a regular file",
                code="checkpoint.invalid",
                path=name,
            ) from None
        raise CheckpointError(
            f"cannot open {what} {name!r}: {exc}", code="checkpoint.invalid", path=name
        ) from None
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise CheckpointError(
            f"cannot stat {what} {name!r}: {exc}", code="checkpoint.invalid", path=name
        ) from None
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise CheckpointError(
            f"{what} {name!r} is not a regular file", code="checkpoint.invalid", path=name
        )
    return fd


def _read_fd_exact(fd: int, limit: int, what: str) -> bytes:
    """Read a regular file up to ``limit`` bytes (always closing ``fd``)."""
    try:
        st = os.fstat(fd)
        if st.st_size > limit:
            raise CheckpointError(
                f"{what} is {st.st_size} bytes, exceeding limit {limit}",
                code="checkpoint.invalid",
                path=what,
            )
        parts: list[bytes] = []
        remaining = st.st_size + 1
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            parts.append(chunk)
            remaining -= len(chunk)
        data = b"".join(parts)
    except OSError as exc:
        raise CheckpointError(
            f"cannot read {what}: {exc}", code="checkpoint.invalid", path=what
        ) from None
    finally:
        os.close(fd)
    if len(data) != st.st_size:
        raise CheckpointError(
            f"{what} changed size while being read", code="checkpoint.invalid", path=what
        )
    return data


def _read_tensor_from_fd(fd: int, info: TensorInfo, what: str) -> torch.Tensor:
    """Read one contiguous CPU tensor from an open safetensors ``fd`` using ``os.pread``."""
    if info.nbytes == 0:
        return torch.empty(info.shape, dtype=info.dtype, device="cpu")
    try:
        raw = pread_exact(fd, info.nbytes, info.offset, what)
    except ArahError as exc:
        raise CheckpointError(f"{what}: {exc}", code="checkpoint.invalid", path=info.name) from None
    buf = bytearray(raw)
    del raw
    return torch.frombuffer(buf, dtype=info.dtype).reshape(info.shape).clone()


def _refuse_existing(parent_fd: int, name: str, full_path: Path) -> None:
    try:
        st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise _comp_err(f"cannot inspect {full_path}: {exc}", path=str(full_path)) from None
    if stat.S_ISLNK(st.st_mode):
        raise _comp_err(
            f"destination {full_path} is a symbolic link (refused)",
            code="compress.unsafe_path",
            path=str(full_path),
            hint="choose a new directory path; write_compiled() never follows or replaces symlinks",
        )
    raise _comp_err(
        f"destination {full_path} already exists; write_compiled() refuses to overwrite",
        code="compress.exists",
        path=str(full_path),
        hint="remove the existing path or choose a new destination directory",
    )


def _open_artifact_dir_ro(dest_path: Path) -> int:
    try:
        return os.open(dest_path, _DIR_NOFOLLOW_FLAGS)
    except FileNotFoundError:
        raise CheckpointError(
            f"compiled artifact directory does not exist: {dest_path}",
            code="checkpoint.not_found",
            path=str(dest_path),
        ) from None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            if dest_path.is_symlink():
                raise CheckpointError(
                    f"{dest_path} is a symbolic link; read_compiled() never follows symlinks",
                    code="checkpoint.invalid",
                    path=str(dest_path),
                ) from None
            raise CheckpointError(
                f"{dest_path} is not a directory",
                code="checkpoint.invalid",
                path=str(dest_path),
            ) from None
        raise CheckpointError(
            f"cannot open compiled artifact directory {dest_path}: {exc}",
            code="checkpoint.invalid",
            path=str(dest_path),
        ) from None


def _fn_key(node: FromFunction) -> str:
    p = node.params()
    return f"{p['module']}:{p['qualname']}"


def _check_version(version: str) -> None:
    m = _VERSION_RE.fullmatch(version)
    ours = _VERSION_RE.fullmatch(arah.__version__)
    if m is None or ours is None:
        raise _fail_artifact("arah_version", f"cannot parse {version!r}")
    if (int(m.group(1)), int(m.group(2))) > (int(ours.group(1)), int(ours.group(2))):
        raise _fail_artifact(
            "arah_version",
            f"artifact was written by arah {version}, newer than this arah {arah.__version__}",
        )


def _check_user_code(keys: tuple[str, ...]) -> None:
    from arah.recipe import registered_functions

    have = set(registered_functions())
    missing = [k for k in keys if k not in have]
    if missing:
        raise _fail_artifact(
            "user_code",
            f"weight functions {missing} are not registered in this process; import their "
            "defining modules before calling read_compiled()",
        )


def _check_budgets(items: list[tuple[str, Recipe]], budget: EvalBudget | None) -> None:
    total_ops = 0
    total_numel = 0
    for path, recipe in items:
        try:
            recipe.check_budget(budget, what=path)
        except BudgetError as exc:
            raise CheckpointBudgetError(
                exc.args[0], code=exc.code, path=exc.path, hint=exc.hint
            ) from None
        total_ops += recipe.cost().element_ops
        total_numel += math.prod(recipe.spec.shape)
    if budget is not None and budget.element_ops is not None:
        return
    cap = aggregate_ops_limit(total_numel)
    if total_ops > cap:
        raise CheckpointBudgetError(
            f"embedded module recipes would take {total_ops:,} element operations, "
            f"exceeding aggregate limit {cap:,} for {total_numel:,} elements",
            code="budget.exceeded",
            path="embedded_modules",
        )


_IMPORTED_LAZY_PARAM_KEYS = frozenset({"donor", "name", "region", "digest", "spec"})
_IMPORTED_PARAM_KEYS = frozenset({"digest", "spec", "source"})
_DEQUANT_PARAM_KEYS = frozenset({"q", "scale", "scheme", "zero_point", "target_shape"})
_LOW_RANK_PARAM_KEYS = frozenset({"u", "v", "compute_dtype"})


def _validate_imported_leaf(node: object, where: str) -> TensorSpec:
    """Strictly validate a serialized ``imported`` construction node and return its TensorSpec."""
    m = _io.exact(node, frozenset({"kind", "params"}), where, _fail_artifact)
    if m["kind"] != "imported":
        raise _fail_artifact(f"{where}.kind", f"expected 'imported', got {m['kind']!r}")
    p = _io.exact(m["params"], _IMPORTED_PARAM_KEYS, f"{where}.params", _fail_artifact)
    _check_hex64(p["digest"], f"{where}.params.digest")
    raw_spec = p["spec"]
    if type(raw_spec) is not dict:
        raise _fail_artifact(f"{where}.params.spec", "must be a JSON object")
    try:
        spec = TensorSpec.from_json(raw_spec)
    except ArahError as exc:
        raise _fail_artifact(f"{where}.params.spec", str(exc)) from None
    if spec.dtype.is_complex:
        raise _fail_artifact(
            f"{where}.params.spec",
            f"complex dtype {spec.dtype} cannot be a recipe value",
        )
    if canonical_dumps(spec.to_json()) != canonical_dumps(raw_spec):
        raise _fail_artifact(f"{where}.params.spec", "not in canonical form")
    source = p["source"]
    if type(source) is not str:
        raise _fail_artifact(f"{where}.params.source", "must be a string")
    prob = text_problem(source)
    if prob is not None:
        raise _fail_artifact(f"{where}.params.source", prob)
    return spec


def _shadow_overlay_construction(
    node: object, where: str, *, depth: int, counter: list[int]
) -> object:
    """Strictly validate external construction leaves (``imported_lazy``, ``imported``,
    ``dequant``, ``low_rank``) and return a shape-equivalent shadow JSON tree suitable for
    full schema validation via :meth:`Overlay.from_json` without live donors or blobs."""
    if depth > MAX_DEPTH:
        raise _fail_artifact(where, f"construction exceeds MAX_DEPTH={MAX_DEPTH}")
    counter[0] += 1
    if counter[0] > MAX_NODES:
        raise _fail_artifact(where, f"construction exceeds MAX_NODES={MAX_NODES}")
    if type(node) is not dict or set(node) != {"kind", "params"}:
        return node
    kind = node["kind"]
    params = node["params"]
    if type(kind) is not str or type(params) is not dict:
        return node

    if kind == "imported_lazy":
        p = _io.exact(params, _IMPORTED_LAZY_PARAM_KEYS, f"{where}.params", _fail_artifact)
        _check_hex64(p["donor"], f"{where}.params.donor")
        _check_utf8(p["name"], f"{where}.params.name", nonempty=False)
        raw_reg = p["region"]
        reg: Region | None = None
        if raw_reg is not None:
            if type(raw_reg) is not dict:
                raise _fail_artifact(f"{where}.params.region", "must be a JSON object or null")
            try:
                reg = Region.from_json(raw_reg)
            except ArahError as exc:
                raise _fail_artifact(f"{where}.params.region", str(exc)) from None
        _check_hex64(p["digest"], f"{where}.params.digest")
        raw_spec = p["spec"]
        if type(raw_spec) is not dict:
            raise _fail_artifact(f"{where}.params.spec", "must be a JSON object")
        try:
            spec = TensorSpec.from_json(raw_spec)
        except ArahError as exc:
            raise _fail_artifact(f"{where}.params.spec", str(exc)) from None
        if spec.dtype.is_complex:
            raise _fail_artifact(
                f"{where}.params.spec",
                f"complex dtype {spec.dtype} cannot be a recipe value",
            )
        if reg is not None:
            reg_shape = tuple(ax.count for ax in reg.axes)
            if reg_shape != spec.shape:
                raise _fail_artifact(
                    f"{where}.params.spec",
                    f"region block shape {reg_shape} disagrees with spec shape {spec.shape}",
                )
        re_params = {
            "donor": p["donor"],
            "name": p["name"],
            "region": None if reg is None else reg.to_json(),
            "digest": p["digest"],
            "spec": spec.to_json(),
        }
        if canonical_dumps(re_params) != canonical_dumps(p):
            raise _fail_artifact(f"{where}.params", "not in canonical form")
        return {"kind": "zeros", "params": {"shape": list(spec.shape)}}

    if kind == "imported":
        spec = _validate_imported_leaf(node, where)
        return {"kind": "zeros", "params": {"shape": list(spec.shape)}}

    if kind == "dequant":
        p = _io.exact(params, _DEQUANT_PARAM_KEYS, f"{where}.params", _fail_artifact)
        q_spec = _validate_imported_leaf(p["q"], f"{where}.params.q")
        s_spec = _validate_imported_leaf(p["scale"], f"{where}.params.scale")
        try:
            scheme = format_from_json(p["scheme"])
        except ArahError as exc:
            raise _fail_artifact(f"{where}.params.scheme", str(exc)) from None
        if not isinstance(scheme, (Int8Channel, Int8Group, Int4Group)):
            raise _fail_artifact(
                f"{where}.params.scheme", f"unsupported dequant scheme {scheme.kind!r}"
            )
        raw_zp = p["zero_point"]
        zp_spec = (
            None
            if raw_zp is None
            else _validate_imported_leaf(raw_zp, f"{where}.params.zero_point")
        )
        raw_ts = p["target_shape"]
        if raw_ts is None:
            out_shape = q_spec.shape
            if isinstance(scheme, Int4Group) and len(q_spec.shape) >= 1:
                out_shape = (*q_spec.shape[:-1], q_spec.shape[-1] * 2)
        else:
            if type(raw_ts) is not list or any(type(d) is not int or d < 0 for d in raw_ts):
                raise _fail_artifact(f"{where}.params.target_shape", "must be a list of ints")
            try:
                out_shape = check_shape(raw_ts, "target_shape")
            except ArahError as exc:
                raise _fail_artifact(f"{where}.params.target_shape", str(exc)) from None
        try:
            out_ts = TensorSpec(out_shape, torch.float32)
            bytes_of(scheme, out_ts)
            want_specs = expected_packed_specs(scheme, out_ts)
        except ArahError as exc:
            raise _fail_artifact(f"{where}.params", str(exc)) from None
        if (dtype_name(q_spec.dtype), q_spec.shape) != want_specs["q"]:
            raise _fail_artifact(f"{where}.params.q", "spec disagrees with dequant scheme")
        if (dtype_name(s_spec.dtype), s_spec.shape) != want_specs["scale"]:
            raise _fail_artifact(f"{where}.params.scale", "spec disagrees with dequant scheme")
        if "zero_point" in want_specs:
            if (
                zp_spec is None
                or (dtype_name(zp_spec.dtype), zp_spec.shape) != want_specs["zero_point"]
            ):
                raise _fail_artifact(
                    f"{where}.params.zero_point", "spec disagrees with dequant scheme"
                )
        elif zp_spec is not None:
            raise _fail_artifact(f"{where}.params.zero_point", "unexpected zero_point")
        return {"kind": "zeros", "params": {"shape": list(out_shape)}}

    if kind == "low_rank":
        p = _io.exact(params, _LOW_RANK_PARAM_KEYS, f"{where}.params", _fail_artifact)
        u_spec = _validate_imported_leaf(p["u"], f"{where}.params.u")
        v_spec = _validate_imported_leaf(p["v"], f"{where}.params.v")
        try:
            _normalize_dtype_choice(
                p["compute_dtype"],
                _COMPUTE_DTYPES,
                f"{where}.params.compute_dtype",
                allow_none=True,
                strict_json=True,
            )
        except ArahError as exc:
            raise _fail_artifact(f"{where}.params.compute_dtype", str(exc)) from None
        if u_spec.dtype not in (torch.float16, torch.bfloat16) or v_spec.dtype != u_spec.dtype:
            raise _fail_artifact(f"{where}.params", "u and v must have matching fp16/bf16 dtype")
        if (
            len(u_spec.shape) != 2
            or len(v_spec.shape) != 2
            or u_spec.shape[1] != v_spec.shape[0]
            or u_spec.shape[1] < 1
            or u_spec.shape[1] > MATMUL_MAX_INNER
            or u_spec.shape[0] * v_spec.shape[1] > MAX_DIM
        ):
            raise _fail_artifact(f"{where}.params", "invalid low_rank factor shapes")
        return {"kind": "zeros", "params": {"shape": [u_spec.shape[0], v_spec.shape[1]]}}

    if kind in ("scale", "neg", "transpose") and "x" in params:
        p_copy = dict(params)
        p_copy["x"] = _shadow_overlay_construction(
            params["x"], f"{where}.params.x", depth=depth + 1, counter=counter
        )
        return {"kind": kind, "params": p_copy}

    if kind == "add" and type(params.get("terms")) is list and len(params["terms"]) <= MAX_NODES:
        p_copy = dict(params)
        p_copy["terms"] = [
            _shadow_overlay_construction(
                t, f"{where}.params.terms[{i}]", depth=depth + 1, counter=counter
            )
            for i, t in enumerate(params["terms"])
        ]
        return {"kind": kind, "params": p_copy}

    if kind == "kron" and "a" in params and "b" in params:
        p_copy = dict(params)
        p_copy["a"] = _shadow_overlay_construction(
            params["a"], f"{where}.params.a", depth=depth + 1, counter=counter
        )
        p_copy["b"] = _shadow_overlay_construction(
            params["b"], f"{where}.params.b", depth=depth + 1, counter=counter
        )
        return {"kind": kind, "params": p_copy}

    if kind == "block" and type(params.get("rows")) is list:
        p_copy = dict(params)
        new_rows: list[Any] = []
        for i, row in enumerate(params["rows"]):
            if type(row) is list and len(row) <= MAX_NODES:
                new_rows.append(
                    [
                        _shadow_overlay_construction(
                            cell,
                            f"{where}.params.rows[{i}][{j}]",
                            depth=depth + 1,
                            counter=counter,
                        )
                        for j, cell in enumerate(row)
                    ]
                )
            else:
                new_rows.append(row)
        p_copy["rows"] = new_rows
        return {"kind": kind, "params": p_copy}

    if kind == "quant_rtn" and "src" in params:
        p_copy = dict(params)
        p_copy["src"] = _shadow_overlay_construction(
            params["src"], f"{where}.params.src", depth=depth + 1, counter=counter
        )
        return {"kind": kind, "params": p_copy}

    return node


def _validate_overlay_json(
    ov_item: object,
    ov_where: str,
    tensor_shape: tuple[int, ...],
    expected_block_shape: tuple[int, ...],
) -> dict[str, Any]:
    """Strictly validate one serialized overlay dict via :meth:`Overlay.from_json`."""
    ov_m = _io.exact(ov_item, _OVERLAY_KEYS, ov_where, _fail_artifact)
    if type(ov_m["op"]) is not str or ov_m["op"] not in OVERLAY_OPS:
        raise _fail_artifact(
            f"{ov_where}.op",
            f"must be one of {list(OVERLAY_OPS)}, got {ov_m['op']!r}",
        )
    if type(ov_m["construction"]) is not dict:
        raise _fail_artifact(f"{ov_where}.construction", "must be a JSON object")
    shadow_c = _shadow_overlay_construction(
        ov_m["construction"], f"{ov_where}.construction", depth=1, counter=[0]
    )
    shadow_ov = {**ov_m, "construction": shadow_c}
    try:
        with _allow_unverified_functions():
            parsed = Overlay.from_json(shadow_ov)
        reg_shape = parsed.region.shape(tensor_shape)
        parsed.construction.shape(reg_shape)
    except ArahError as exc:
        raise _fail_artifact(ov_where, str(exc)) from None
    if reg_shape != expected_block_shape:
        raise _fail_artifact(
            f"{ov_where}.region",
            f"region shape {reg_shape} disagrees with certificate overlay_values shape "
            f"{expected_block_shape}",
        )
    return copy.deepcopy(ov_m)


# --------------------------------------------------------------------------------------
# Manifest & artifact dataclasses


@dataclass(frozen=True, slots=True)
class PackedBlobMeta:
    """Metadata and content digest of one packed tensor blob in ``weights.safetensors``."""

    key: str
    dtype: str
    shape: tuple[int, ...]
    digest: str

    def __post_init__(self) -> None:
        _check_utf8(self.key, "packed_blob.key")
        if type(self.dtype) is not str:
            raise _fail_artifact("packed_blob.dtype", f"must be str, got {self.dtype!r}")
        try:
            td = dtype_from_name(self.dtype)
            _io.st_dtype(td, "packed_blob.dtype", _fail_artifact)
        except ArahError as exc:
            raise _fail_artifact("packed_blob.dtype", str(exc)) from None
        if dtype_name(td) != self.dtype:
            raise _fail_artifact("packed_blob.dtype", f"non-canonical dtype {self.dtype!r}")
        if type(self.shape) is not tuple or len(self.shape) > MAX_RANK:
            raise _fail_artifact("packed_blob.shape", f"invalid shape {self.shape!r}")
        for d in self.shape:
            if type(d) is not int or d < 0:
                raise _fail_artifact("packed_blob.shape", f"invalid dim {d!r}")
        _check_hex64(self.digest, "packed_blob.digest")

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "digest": self.digest,
        }

    @classmethod
    def from_json(cls, d: object, where: str) -> PackedBlobMeta:
        m = _io.exact(d, _BLOB_META_KEYS, where, _fail_artifact)
        raw_shape = m["shape"]
        if type(raw_shape) is not list or len(raw_shape) > MAX_RANK:
            raise _fail_artifact(f"{where}.shape", f"must be a list of at most {MAX_RANK} ints")
        for dim in raw_shape:
            if type(dim) is not int or dim < 0:
                raise _fail_artifact(f"{where}.shape", f"invalid dim {dim!r}")
        return cls(
            key=_check_utf8(m["key"], f"{where}.key"),
            dtype=m["dtype"],
            shape=tuple(raw_shape),
            digest=_check_hex64(m["digest"], f"{where}.digest"),
        )


@dataclass(frozen=True, slots=True)
class EmbeddedTensorMeta:
    """Safetensors key and expected digest for one embedded module tensor."""

    key: str
    digest: str

    def __post_init__(self) -> None:
        _check_utf8(self.key, "embedded_tensor.key")
        _check_hex64(self.digest, "embedded_tensor.digest")

    def to_json(self) -> dict[str, Any]:
        return {"key": self.key, "digest": self.digest}

    @classmethod
    def from_json(cls, d: object, where: str) -> EmbeddedTensorMeta:
        m = _io.exact(d, _EMBEDDED_TENSOR_KEYS, where, _fail_artifact)
        return cls(
            key=_check_utf8(m["key"], f"{where}.key"),
            digest=_check_hex64(m["digest"], f"{where}.digest"),
        )


@dataclass(frozen=True, slots=True)
class EmbeddedModuleSpec:
    """Manifest metadata and recipes for one embedded :class:`~arah.Module`."""

    prefix: str
    model_class: str
    parameter_schema: Mapping[str, Mapping[str, Any]]
    records: Mapping[str, Mapping[str, Any]]
    tensors: Mapping[str, EmbeddedTensorMeta]
    imports: Mapping[str, str]
    origin_summary: str
    user_code: tuple[str, ...]

    def __post_init__(self) -> None:
        _io.check_name(self.prefix, "embedded_modules prefix", _fail_artifact)
        if type(self.model_class) is not str or not _CLASS_RE.fullmatch(self.model_class):
            raise _fail_artifact(
                f"embedded_modules[{self.prefix!r}].model_class",
                f"must be 'module:qualname', got {self.model_class!r}",
            )
        if not isinstance(self.parameter_schema, Mapping):
            raise _fail_artifact(
                f"embedded_modules[{self.prefix!r}].parameter_schema", "must be an object"
            )
        schema_copy: dict[str, dict[str, Any]] = {}
        seen_names: set[str] = set()
        for name, entry in sorted(self.parameter_schema.items()):
            _io.check_name(
                name, f"embedded_modules[{self.prefix!r}].parameter_schema", _fail_artifact
            )
            _io.check_schema_entry(name, entry, _fail_artifact)
            for n in (name, *entry["aliases"]):
                if n in seen_names:
                    raise _fail_artifact(
                        f"embedded_modules[{self.prefix!r}].parameter_schema[{name!r}]",
                        f"duplicate name {n!r}",
                    )
                seen_names.add(n)
            schema_copy[name] = copy.deepcopy(dict(entry))

        if not isinstance(self.records, Mapping) or set(self.records) != set(schema_copy):
            raise _fail_artifact(
                f"embedded_modules[{self.prefix!r}].records",
                "must match parameter_schema names exactly",
            )
        recs_copy: dict[str, dict[str, Any]] = {}
        for name, rec_json in sorted(self.records.items()):
            try:
                checked = check_record_json(rec_json)
            except ArahError as exc:
                raise _fail_artifact(
                    f"embedded_modules[{self.prefix!r}].records[{name!r}]", str(exc)
                ) from None
            if checked["kind"] != schema_copy[name]["kind"]:
                raise _fail_artifact(
                    f"embedded_modules[{self.prefix!r}].records[{name!r}].kind",
                    f"kind {checked['kind']!r} disagrees with schema {schema_copy[name]['kind']!r}",
                )
            recs_copy[name] = copy.deepcopy(checked)

        if not isinstance(self.tensors, Mapping) or set(self.tensors) != set(schema_copy):
            raise _fail_artifact(
                f"embedded_modules[{self.prefix!r}].tensors",
                "must match parameter_schema names exactly",
            )
        tensors_copy: dict[str, EmbeddedTensorMeta] = {}
        for name, tm in sorted(self.tensors.items()):
            if not isinstance(tm, EmbeddedTensorMeta):
                raise _fail_artifact(
                    f"embedded_modules[{self.prefix!r}].tensors[{name!r}]",
                    f"must be EmbeddedTensorMeta, got {type(tm).__name__}",
                )
            want_key = f"{_EMBEDDED_PREFIX}{self.prefix}/{name}"
            if tm.key != want_key:
                raise _fail_artifact(
                    f"embedded_modules[{self.prefix!r}].tensors[{name!r}].key",
                    f"expected {want_key!r}, got {tm.key!r}",
                )
            if tm.digest != recs_copy[name]["value_digest"]:
                raise _fail_artifact(
                    f"embedded_modules[{self.prefix!r}].tensors[{name!r}].digest",
                    f"digest {tm.digest} disagrees with record value_digest "
                    f"{recs_copy[name]['value_digest']}",
                )
            tensors_copy[name] = tm

        if not isinstance(self.imports, Mapping):
            raise _fail_artifact(f"embedded_modules[{self.prefix!r}].imports", "must be an object")
        imports_copy: dict[str, str] = {}
        for dg, key in sorted(self.imports.items()):
            _check_hex64(dg, f"embedded_modules[{self.prefix!r}].imports")
            if type(key) is not str or key != _IMPORT_PREFIX + dg:
                raise _fail_artifact(
                    f"embedded_modules[{self.prefix!r}].imports[{dg!r}]",
                    f"expected {_IMPORT_PREFIX + dg!r}, got {key!r}",
                )
            imports_copy[dg] = key

        want_origin = origin_summary(r["origin"] for r in recs_copy.values())
        if type(self.origin_summary) is not str or self.origin_summary != want_origin:
            raise _fail_artifact(
                f"embedded_modules[{self.prefix!r}].origin_summary",
                f"is {self.origin_summary!r}, expected {want_origin!r}",
            )
        if type(self.user_code) is not tuple:
            raise _fail_artifact(
                f"embedded_modules[{self.prefix!r}].user_code", "must be a tuple of strings"
            )
        for i, key in enumerate(self.user_code):
            if type(key) is not str or not _FN_KEY_RE.fullmatch(key):
                raise _fail_artifact(
                    f"embedded_modules[{self.prefix!r}].user_code[{i}]",
                    f"must be 'module:qualname', got {key!r}",
                )
        if list(self.user_code) != sorted(set(self.user_code)):
            raise _fail_artifact(
                f"embedded_modules[{self.prefix!r}].user_code",
                "must be sorted and unique",
            )

        object.__setattr__(self, "parameter_schema", MappingProxyType(schema_copy))
        object.__setattr__(self, "records", MappingProxyType(recs_copy))
        object.__setattr__(self, "tensors", MappingProxyType(tensors_copy))
        object.__setattr__(self, "imports", MappingProxyType(imports_copy))

    def to_json(self) -> dict[str, Any]:
        return {
            "model_class": self.model_class,
            "parameter_schema": {
                k: copy.deepcopy(dict(v)) for k, v in self.parameter_schema.items()
            },
            "records": {k: copy.deepcopy(dict(v)) for k, v in self.records.items()},
            "tensors": {k: v.to_json() for k, v in self.tensors.items()},
            "imports": dict(self.imports),
            "origin_summary": self.origin_summary,
            "user_code": list(self.user_code),
        }

    @classmethod
    def from_json(cls, prefix: str, d: object) -> EmbeddedModuleSpec:
        where = f"embedded_modules[{prefix!r}]"
        m = _io.exact(d, _EMBEDDED_MODULE_KEYS, where, _fail_artifact)
        if type(m["parameter_schema"]) is not dict:
            raise _fail_artifact(f"{where}.parameter_schema", "must be a JSON object")
        if type(m["records"]) is not dict:
            raise _fail_artifact(f"{where}.records", "must be a JSON object")
        if type(m["tensors"]) is not dict:
            raise _fail_artifact(f"{where}.tensors", "must be a JSON object")
        if type(m["imports"]) is not dict:
            raise _fail_artifact(f"{where}.imports", "must be a JSON object")
        if type(m["user_code"]) is not list:
            raise _fail_artifact(f"{where}.user_code", "must be a JSON list")
        tensors = {
            k: EmbeddedTensorMeta.from_json(v, f"{where}.tensors[{k!r}]")
            for k, v in m["tensors"].items()
        }
        return cls(
            prefix=prefix,
            model_class=m["model_class"],
            parameter_schema=m["parameter_schema"],
            records=m["records"],
            tensors=tensors,
            imports=m["imports"],
            origin_summary=m["origin_summary"],
            user_code=tuple(m["user_code"]),
        )


@dataclass(frozen=True, slots=True)
class CompiledArtifact:
    """Validated in-memory representation of a compiled donor artifact (``arah-compiled-v1``)."""

    path: Path | None
    format: str
    arah_version: str
    certificate: PartitionCertificate
    packed_tensors: Mapping[str, Mapping[str, PackedBlobMeta]]
    overlays: Mapping[str, tuple[dict[str, Any], ...]]
    embedded_modules: Mapping[str, EmbeddedModuleSpec]
    compile_record: Mapping[str, Any]
    config_digest: str
    weights_sha256: str
    environment: Mapping[str, str]
    verified: Literal["full", "header"] = "full"

    def __post_init__(self) -> None:
        if self.path is not None and not isinstance(self.path, Path):
            raise _fail_artifact("path", f"must be Path or None, got {type(self.path).__name__}")
        if type(self.format) is not str or self.format != FORMAT:
            raise _fail_artifact("format", f"must be {FORMAT!r}, got {self.format!r}")
        if type(self.arah_version) is not str or not _VERSION_RE.fullmatch(self.arah_version):
            raise _fail_artifact("arah_version", f"invalid version string {self.arah_version!r}")
        if not isinstance(self.certificate, PartitionCertificate):
            raise _fail_artifact(
                "certificate",
                f"must be PartitionCertificate, got {type(self.certificate).__name__}",
            )
        if not isinstance(self.packed_tensors, Mapping):
            raise _fail_artifact("packed_tensors", "must be a mapping")
        if set(self.packed_tensors) != set(self.certificate.per_tensor):
            raise _fail_artifact(
                "packed_tensors",
                "must list exactly the active tensor names in certificate.per_tensor",
            )
        clean_packed: dict[str, Mapping[str, PackedBlobMeta]] = {}
        for name, blobs in sorted(self.packed_tensors.items()):
            if not isinstance(blobs, Mapping):
                raise _fail_artifact(f"packed_tensors[{name!r}]", "must be a mapping")
            entry = self.certificate.per_tensor[name]
            want_suffixes = expected_packed_keys(entry.format)
            if set(blobs) != want_suffixes:
                raise _fail_artifact(
                    f"packed_tensors[{name!r}]",
                    f"expected blob keys {sorted(want_suffixes)}, got {sorted(blobs)}",
                )
            inner: dict[str, PackedBlobMeta] = {}
            for suf, bm in sorted(blobs.items()):
                if not isinstance(bm, PackedBlobMeta):
                    raise _fail_artifact(
                        f"packed_tensors[{name!r}][{suf!r}]",
                        f"must be PackedBlobMeta, got {type(bm).__name__}",
                    )
                want_key = f"{_PACKED_PREFIX}{name}/{suf}"
                if bm.key != want_key:
                    raise _fail_artifact(
                        f"packed_tensors[{name!r}][{suf!r}].key",
                        f"expected {want_key!r}, got {bm.key!r}",
                    )
                cert_spec = entry.blobs[suf]
                if (bm.dtype, bm.shape, bm.digest) != (
                    cert_spec.dtype,
                    cert_spec.shape,
                    cert_spec.digest,
                ):
                    raise _fail_artifact(
                        f"packed_tensors[{name!r}][{suf!r}]",
                        "metadata/digest disagrees with certificate.per_tensor blobs",
                    )
                inner[suf] = bm
            clean_packed[name] = MappingProxyType(inner)

        if not isinstance(self.overlays, Mapping):
            raise _fail_artifact("overlays", "must be a mapping")
        clean_ov: dict[str, tuple[dict[str, Any], ...]] = {}
        for name, ov_seq in sorted(self.overlays.items()):
            if name not in self.certificate.per_tensor:
                raise _fail_artifact(f"overlays[{name!r}]", "tensor not in certificate.per_tensor")
            if type(ov_seq) is not tuple or not ov_seq:
                raise _fail_artifact(
                    f"overlays[{name!r}]", "must be a non-empty tuple of overlay dicts"
                )
            entry = self.certificate.per_tensor[name]
            if len(ov_seq) != entry.overlays_count:
                raise _fail_artifact(
                    f"overlays[{name!r}]",
                    f"count {len(ov_seq)} disagrees with certificate.overlays_count "
                    f"{entry.overlays_count}",
                )
            checked_ovs: list[dict[str, Any]] = []
            for idx, ov_item in enumerate(ov_seq):
                ov_where = f"overlays[{name!r}][{idx}]"
                want_ov_shape = entry.overlay_values[idx].shape
                checked_ovs.append(
                    _validate_overlay_json(ov_item, ov_where, entry.shape, want_ov_shape)
                )
            got_ov_digest = canonical_digest(checked_ovs)
            if entry.overlays_digest is None or not hmac.compare_digest(
                got_ov_digest, entry.overlays_digest
            ):
                raise _fail_artifact(
                    f"overlays[{name!r}]",
                    f"overlays digest {got_ov_digest} disagrees with certificate "
                    f"overlays_digest {entry.overlays_digest!r}",
                )
            clean_ov[name] = tuple(checked_ovs)
        for name, entry in self.certificate.per_tensor.items():
            if entry.overlays_count > 0 and name not in clean_ov:
                raise _fail_artifact(
                    f"overlays[{name!r}]",
                    f"certificate records {entry.overlays_count} overlays but manifest omits them",
                )

        if not isinstance(self.embedded_modules, Mapping):
            raise _fail_artifact("embedded_modules", "must be a mapping")
        clean_emb: dict[str, EmbeddedModuleSpec] = {}
        for pref, spec in sorted(self.embedded_modules.items()):
            if not isinstance(spec, EmbeddedModuleSpec):
                raise _fail_artifact(
                    f"embedded_modules[{pref!r}]",
                    f"must be EmbeddedModuleSpec, got {type(spec).__name__}",
                )
            if spec.prefix != pref:
                raise _fail_artifact(
                    f"embedded_modules[{pref!r}]",
                    f"spec.prefix {spec.prefix!r} disagrees with key {pref!r}",
                )
            clean_emb[pref] = spec
        emb_prefixes = list(clean_emb)
        for i, pref in enumerate(emb_prefixes):
            for other in emb_prefixes[i + 1 :]:
                if _prefixes_collide(pref, other):
                    raise _fail_artifact(
                        f"embedded_modules[{pref!r}]",
                        f"embedded module prefix {pref!r} collides with {other!r}",
                    )
            for tensor_name in self.certificate.per_tensor:
                if _prefixes_collide(pref, tensor_name):
                    raise _fail_artifact(
                        f"embedded_modules[{pref!r}]",
                        f"embedded module prefix {pref!r} collides with donor tensor "
                        f"{tensor_name!r}",
                    )
            for ex_root in self.certificate.excluded_roots:
                if _prefixes_collide(pref, ex_root):
                    raise _fail_artifact(
                        f"embedded_modules[{pref!r}]",
                        f"embedded module prefix {pref!r} collides with excluded root {ex_root!r}",
                    )

        cr = _io.exact(
            dict(self.compile_record)
            if isinstance(self.compile_record, Mapping)
            else self.compile_record,
            _COMPILE_RECORD_KEYS,
            "compile_record",
            _fail_artifact,
        )
        _check_hex64(cr["donor_digest"], "compile_record.donor_digest")
        if cr["donor_digest"] not in self.certificate.sources:
            raise _fail_artifact(
                "compile_record.donor_digest",
                "must appear in certificate.sources",
            )
        if type(cr["donor_format"]) is not str or cr["donor_format"] not in _DONOR_FORMATS:
            raise _fail_artifact(
                "compile_record.donor_format",
                f"must be one of {sorted(_DONOR_FORMATS)}, got {cr['donor_format']!r}",
            )
        if type(cr["donor_loader"]) is not str or cr["donor_loader"] not in _DONOR_LOADERS:
            raise _fail_artifact(
                "compile_record.donor_loader",
                f"must be one of {sorted(_DONOR_LOADERS)}, got {cr['donor_loader']!r}",
            )
        if type(cr["donor_pinned"]) is not bool:
            raise _fail_artifact("compile_record.donor_pinned", "must be a bool")
        try:
            DonorExposure.from_json(cr["donor_exposure"])
        except ArahError as exc:
            raise _fail_artifact("compile_record.donor_exposure", str(exc)) from None
        if cr["root"] is not None:
            _check_utf8(cr["root"], "compile_record.root", nonempty=False)
        if type(cr["rules"]) is not list:
            raise _fail_artifact("compile_record.rules", "must be a list")
        for i, rule in enumerate(cr["rules"]):
            rw = f"compile_record.rules[{i}]"
            rm = _io.exact(rule, _RULE_KEYS, rw, _fail_artifact)
            if type(rm["kind"]) is not str or rm["kind"] not in _RULE_KINDS:
                raise _fail_artifact(
                    f"{rw}.kind", f"must be one of {sorted(_RULE_KINDS)}, got {rm['kind']!r}"
                )
            _check_utf8(rm["target"], f"{rw}.target", nonempty=(rm["kind"] != "name"))
            if rm["format"] is not None:
                try:
                    format_from_json(rm["format"])
                except ArahError as exc:
                    raise _fail_artifact(f"{rw}.format", str(exc)) from None
            try:
                check_text(rm["why"], f"{rw}.why")
            except ArahError as exc:
                raise _fail_artifact(f"{rw}.why", str(exc)) from None
            if type(rm["matched"]) is not int or rm["matched"] < 0:
                raise _fail_artifact(
                    f"{rw}.matched", f"must be a non-negative int, got {rm['matched']!r}"
                )

        _check_hex64(self.config_digest, "config_digest")
        _check_hex64(self.weights_sha256, "weights_sha256")
        env_raw = (
            dict(self.environment) if isinstance(self.environment, Mapping) else self.environment
        )
        env = _io.exact(env_raw, _ENV_KEYS, "environment", _fail_artifact)
        for k, v in env.items():
            if type(v) is not str:
                raise _fail_artifact(f"environment.{k}", f"must be str, got {type(v).__name__}")
        if self.verified not in ("full", "header"):
            raise _fail_artifact("verified", f"must be 'full' or 'header', got {self.verified!r}")

        object.__setattr__(self, "packed_tensors", MappingProxyType(clean_packed))
        object.__setattr__(self, "overlays", MappingProxyType(clean_ov))
        object.__setattr__(self, "embedded_modules", MappingProxyType(clean_emb))
        object.__setattr__(self, "compile_record", MappingProxyType(copy.deepcopy(cr)))
        object.__setattr__(self, "environment", MappingProxyType(dict(env)))

        try:
            canonical_dumps(self.manifest_to_json())
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise _fail_artifact("manifest", f"not canonical-JSON-able: {exc}") from None

    def manifest_to_json(self) -> dict[str, Any]:
        """Serialize the compiled artifact manifest to canonical-JSON-compatible data."""
        return {
            "format": self.format,
            "arah_version": self.arah_version,
            "certificate": self.certificate.to_json(),
            "packed_tensors": {
                name: {suf: bm.to_json() for suf, bm in blobs.items()}
                for name, blobs in self.packed_tensors.items()
            },
            "overlays": {
                name: [copy.deepcopy(ov) for ov in ovs] for name, ovs in self.overlays.items()
            },
            "embedded_modules": {
                pref: spec.to_json() for pref, spec in self.embedded_modules.items()
            },
            "compile_record": copy.deepcopy(dict(self.compile_record)),
            "config_digest": self.config_digest,
            "weights_sha256": self.weights_sha256,
            "environment": dict(self.environment),
        }

    @classmethod
    def manifest_from_json(
        cls,
        d: object,
        *,
        path: Path | None = None,
        verified: Literal["full", "header"] = "full",
    ) -> CompiledArtifact:
        """Strictly parse a ``manifest.json`` dict into a :class:`CompiledArtifact`."""
        m = _io.exact(d, _MANIFEST_KEYS, "manifest", _fail_artifact)
        if type(m["format"]) is not str or m["format"] != FORMAT:
            raise _fail_artifact("format", f"must be {FORMAT!r}, got {m['format']!r}")
        if type(m["arah_version"]) is not str or not _VERSION_RE.fullmatch(m["arah_version"]):
            raise _fail_artifact("arah_version", f"invalid version string {m['arah_version']!r}")
        _check_version(m["arah_version"])
        try:
            cert = PartitionCertificate.from_json(m["certificate"])
        except ArahError as exc:
            raise _fail_artifact("certificate", str(exc)) from None

        raw_packed = m["packed_tensors"]
        if type(raw_packed) is not dict:
            raise _fail_artifact("packed_tensors", "must be a JSON object")
        packed_tensors: dict[str, dict[str, PackedBlobMeta]] = {}
        for name, blobs in raw_packed.items():
            nm = _check_utf8(name, "packed_tensors key", nonempty=False)
            if type(blobs) is not dict:
                raise _fail_artifact(f"packed_tensors[{nm!r}]", "must be a JSON object")
            packed_tensors[nm] = {
                _check_utf8(suf, f"packed_tensors[{nm!r}] key"): PackedBlobMeta.from_json(
                    bm, f"packed_tensors[{nm!r}][{suf!r}]"
                )
                for suf, bm in blobs.items()
            }

        raw_overlays = m["overlays"]
        if type(raw_overlays) is not dict:
            raise _fail_artifact("overlays", "must be a JSON object")
        overlays: dict[str, tuple[dict[str, Any], ...]] = {}
        for name, ov_list in raw_overlays.items():
            nm = _check_utf8(name, "overlays key", nonempty=False)
            if type(ov_list) is not list:
                raise _fail_artifact(f"overlays[{nm!r}]", "must be a JSON list")
            for i, item in enumerate(ov_list):
                if type(item) is not dict:
                    raise _fail_artifact(f"overlays[{nm!r}][{i}]", "must be a JSON object")
            overlays[nm] = tuple(ov_list)

        raw_emb = m["embedded_modules"]
        if type(raw_emb) is not dict:
            raise _fail_artifact("embedded_modules", "must be a JSON object")
        embedded_modules = {
            _check_utf8(pref, "embedded_modules key"): EmbeddedModuleSpec.from_json(pref, spec)
            for pref, spec in raw_emb.items()
        }

        cr = m["compile_record"]
        if type(cr) is not dict:
            raise _fail_artifact("compile_record", "must be a JSON object")

        artifact = cls(
            path=path,
            format=m["format"],
            arah_version=m["arah_version"],
            certificate=cert,
            packed_tensors=packed_tensors,
            overlays=overlays,
            embedded_modules=embedded_modules,
            compile_record=cr,
            config_digest=m["config_digest"],
            weights_sha256=m["weights_sha256"],
            environment=m["environment"],
            verified=verified,
        )
        if canonical_dumps(artifact.manifest_to_json()) != canonical_dumps(d):
            raise _fail_artifact("manifest", "manifest JSON is not in canonical form")
        return artifact

    @property
    def manifest_digest(self) -> str:
        """SHA-256 digest of the canonical ``manifest.json``."""
        return canonical_digest(self.manifest_to_json())

    def load_packed(self, name: str, *, verify_digest: bool = True) -> PackedTensors:
        """Safely read the packed tensors for ``name`` from ``self.path / weights.safetensors``."""
        if type(verify_digest) is not bool:
            raise _comp_err(
                f"verify_digest must be a bool, got {verify_digest!r}", path="verify_digest"
            )
        if self.path is None:
            raise _comp_err("CompiledArtifact has no directory path on disk")
        if name not in self.packed_tensors:
            raise _comp_err(f"tensor {name!r} not found in compiled artifact", path=name)
        blobs_meta = self.packed_tensors[name]
        if not blobs_meta:
            return PackedTensors({})
        dir_fd = _open_artifact_dir_ro(self.path)
        try:
            wfd = _open_reg_in_dir(dir_fd, WEIGHTS_FILE, WEIGHTS_FILE)
            try:
                header = read_safetensors_header(wfd, file=0)
                loaded: dict[str, torch.Tensor] = {}
                for suf, bm in blobs_meta.items():
                    info = header.get(bm.key)
                    if info is None:
                        raise CheckpointError(
                            f"{WEIGHTS_FILE}: missing packed key {bm.key!r}",
                            code="checkpoint.invalid",
                            path=bm.key,
                        )
                    want_dt = dtype_from_name(bm.dtype)
                    if info.dtype != want_dt or info.shape != bm.shape:
                        raise CheckpointError(
                            f"{WEIGHTS_FILE}: packed blob {bm.key!r} is "
                            f"{dtype_name(info.dtype)}{info.shape}, manifest expects "
                            f"{bm.dtype}{bm.shape}",
                            code="checkpoint.invalid",
                            path=bm.key,
                        )
                    t = _read_tensor_from_fd(wfd, info, f"{WEIGHTS_FILE}[{bm.key!r}]")
                    if verify_digest:
                        got = digest(t)
                        if not hmac.compare_digest(got, bm.digest):
                            raise CheckpointError(
                                f"{WEIGHTS_FILE}: packed blob {bm.key!r} digest {got} "
                                f"does not match manifest {bm.digest}",
                                code="checkpoint.invalid",
                                path=bm.key,
                            )
                    loaded[suf] = t
                return PackedTensors(loaded)
            finally:
                os.close(wfd)
        finally:
            os.close(dir_fd)

    def load_overlays(self, name: str, *, verify_digest: bool = True) -> tuple[torch.Tensor, ...]:
        """Safely read the stored overlay blocks for ``name`` from ``weights.safetensors``."""
        if type(verify_digest) is not bool:
            raise _comp_err(
                f"verify_digest must be a bool, got {verify_digest!r}", path="verify_digest"
            )
        if self.path is None:
            raise _comp_err("CompiledArtifact has no directory path on disk")
        if name not in self.certificate.per_tensor:
            raise _comp_err(f"tensor {name!r} not found in compiled artifact", path=name)
        ov_specs = self.certificate.per_tensor[name].overlay_values
        if not ov_specs:
            return ()
        dir_fd = _open_artifact_dir_ro(self.path)
        try:
            wfd = _open_reg_in_dir(dir_fd, WEIGHTS_FILE, WEIGHTS_FILE)
            try:
                header = read_safetensors_header(wfd, file=0)
                blocks: list[torch.Tensor] = []
                for idx, spec in enumerate(ov_specs):
                    key = f"{_OVERLAY_PREFIX}{name}/{idx}"
                    info = header.get(key)
                    if info is None:
                        raise CheckpointError(
                            f"{WEIGHTS_FILE}: missing overlay key {key!r}",
                            code="checkpoint.invalid",
                            path=key,
                        )
                    if info.dtype != spec.torch_dtype or info.shape != spec.shape:
                        raise CheckpointError(
                            f"{WEIGHTS_FILE}: overlay {key!r} is "
                            f"{dtype_name(info.dtype)}{info.shape}, certificate expects "
                            f"{spec.dtype}{spec.shape}",
                            code="checkpoint.invalid",
                            path=key,
                        )
                    t = _read_tensor_from_fd(wfd, info, f"{WEIGHTS_FILE}[{key!r}]")
                    if verify_digest:
                        got = digest(t)
                        if not hmac.compare_digest(got, spec.digest):
                            raise CheckpointError(
                                f"{WEIGHTS_FILE}: overlay blob {key!r} digest {got} "
                                f"does not match certificate {spec.digest}",
                                code="checkpoint.invalid",
                                path=key,
                            )
                    blocks.append(t)
                return tuple(blocks)
            finally:
                os.close(wfd)
        finally:
            os.close(dir_fd)


# --------------------------------------------------------------------------------------
# write_compiled


def _identity(t: torch.Tensor) -> torch.Tensor:
    return t


def _embed_fail(prefix: str) -> _io.Fail:
    def fail(where: str, message: str) -> CompressionError:
        return _comp_err(f"{where}: {message}", code="compress.embed", path=prefix)

    return fail


def _validate_cert_against_plan(plan: CompressionPlan, cert: PartitionCertificate) -> None:
    """Verify ``cert`` structurally matches ``plan`` (preserving Amendment D fields)."""
    donor = plan.donor
    if cert.sources != (donor.digest,) or not cert.partition_exact or cert.unaccounted:
        raise CertificateError(
            "certificate is not valid for this plan's donor",
            code="compress.certificate",
        )
    if dict(cert.excluded_roots) != dict(plan.exclude):
        raise CertificateError(
            "certificate excluded_roots disagree with plan.exclude",
            code="compress.certificate",
            hint="re-certify after modifying plan exclusions",
        )
    if set(cert.per_tensor) != set(plan.active_names):
        raise CertificateError(
            "certificate per_tensor names disagree with plan.active_names",
            code="compress.certificate",
            hint="pass the certificate returned by certify(plan)",
        )
    assignments = plan.assignments
    for name in plan.active_names:
        entry = cert.per_tensor[name]
        if assignments.get(name) != entry.format:
            raise CertificateError(
                f"plan assignment for {name!r} disagrees with certificate format "
                f"{entry.format.kind!r}",
                code="compress.certificate",
                path=name,
                hint="re-certify after modifying plan assignments",
            )
        plan_ovs = plan.overlays_for(name)
        if len(plan_ovs) != entry.overlays_count:
            raise CertificateError(
                f"plan overlays for {name!r} ({len(plan_ovs)}) disagree with "
                f"certificate ({entry.overlays_count})",
                code="compress.certificate",
                path=name,
                hint="re-certify after modifying plan overlays",
            )
        plan_ov_digest = _overlays_digest_of(plan_ovs)
        if plan_ov_digest != entry.overlays_digest:
            raise CertificateError(
                f"plan overlays for {name!r} disagree with certificate overlays_digest",
                code="compress.certificate",
                path=name,
                hint="re-certify after modifying plan overlays",
            )
        info = donor.info(name)
        if info.shape != entry.shape or dtype_name(info.dtype) != entry.dtype:
            raise CertificateError(
                f"donor tensor {name!r} spec disagrees with certificate",
                code="compress.certificate",
                path=name,
            )


def _put_artifact_tensors_to_store(
    store: Store, artifact_path: Path, artifact: CompiledArtifact
) -> None:
    """Verify every tensor in ``artifact_path / weights.safetensors`` before persisting any
    blob into ``store`` via :meth:`~arah.store.Store.put_tensor`."""
    expected_digests: dict[str, str] = {}
    expected_meta: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {}
    for blobs in artifact.packed_tensors.values():
        for bm in blobs.values():
            expected_digests[bm.key] = bm.digest
            expected_meta[bm.key] = (dtype_from_name(bm.dtype), bm.shape)
    for name, entry in artifact.certificate.per_tensor.items():
        for idx, ov_spec in enumerate(entry.overlay_values):
            ov_key = f"{_OVERLAY_PREFIX}{name}/{idx}"
            expected_digests[ov_key] = ov_spec.digest
            expected_meta[ov_key] = (ov_spec.torch_dtype, ov_spec.shape)
    for mod_spec in artifact.embedded_modules.values():
        for param_name, tm in mod_spec.tensors.items():
            expected_digests[tm.key] = tm.digest
            s = mod_spec.parameter_schema[param_name]
            expected_meta[tm.key] = (dtype_from_name(s["dtype"]), tuple(s["shape"]))
        for dg, key in mod_spec.imports.items():
            expected_digests[key] = dg

    dir_fd = _open_artifact_dir_ro(artifact_path)
    try:
        wfd = _open_reg_in_dir(dir_fd, WEIGHTS_FILE, WEIGHTS_FILE)
        try:
            try:
                header = read_safetensors_header(wfd, file=0)
            except ArahError as exc:
                raise CheckpointError(
                    f"{WEIGHTS_FILE}: invalid safetensors header: {exc}",
                    code="checkpoint.invalid",
                    path=WEIGHTS_FILE,
                ) from None

            want_keys = set(expected_digests)
            got_keys = set(header)
            if got_keys != want_keys:
                missing = sorted(want_keys - got_keys)
                extra = sorted(got_keys - want_keys)
                raise CheckpointError(
                    f"{WEIGHTS_FILE} tensors differ from {MANIFEST_FILE}: "
                    f"missing {missing[:16]}, unexpected {extra[:16]}",
                    code="checkpoint.invalid",
                    path=WEIGHTS_FILE,
                )
            for key, (want_dt, want_shape) in expected_meta.items():
                info = header[key]
                if info.dtype != want_dt or info.shape != want_shape:
                    raise CheckpointError(
                        f"{WEIGHTS_FILE}: {key!r} is {dtype_name(info.dtype)}{info.shape}, "
                        f"manifest expects {dtype_name(want_dt)}{want_shape}",
                        code="checkpoint.invalid",
                        path=key,
                    )

            try:
                wstat = os.fstat(wfd)
                actual_sha = _io.file_sha256(
                    Path(WEIGHTS_FILE),
                    opener=_dir_read_opener(dir_fd, expect_stat=wstat),
                )
            except OSError as exc:
                raise CheckpointError(
                    f"cannot hash {WEIGHTS_FILE}: {exc}",
                    code="checkpoint.invalid",
                    path=WEIGHTS_FILE,
                ) from None
            if not hmac.compare_digest(actual_sha, artifact.weights_sha256):
                raise CheckpointError(
                    f"{WEIGHTS_FILE} sha256 {actual_sha} does not match manifest "
                    f"{artifact.weights_sha256}; file was modified or truncated",
                    code="checkpoint.invalid",
                    path="weights_sha256",
                )

            # Pass 1: verify every single tensor digest before writing ANY blob to store.
            ordered_keys = sorted(expected_digests)
            for st_key in ordered_keys:
                info = header[st_key]
                t = _read_tensor_from_fd(wfd, info, f"{WEIGHTS_FILE}[{st_key!r}]")
                got_dg = digest(t)
                del t
                want_dg = expected_digests[st_key]
                if not hmac.compare_digest(got_dg, want_dg):
                    raise CheckpointError(
                        f"{WEIGHTS_FILE}: tensor {st_key!r} hashes to {got_dg}, "
                        f"manifest expects {want_dg}",
                        code="checkpoint.invalid",
                        path=st_key,
                    )

            # Pass 2: stream verified blobs into store (re-checking before each put_tensor).
            for st_key in ordered_keys:
                info = header[st_key]
                want_dg = expected_digests[st_key]
                t = _read_tensor_from_fd(wfd, info, f"{WEIGHTS_FILE}[{st_key!r}]")
                try:
                    got_dg = digest(t)
                    if not hmac.compare_digest(got_dg, want_dg):
                        raise CheckpointError(
                            f"{WEIGHTS_FILE}: tensor {st_key!r} changed during commit",
                            code="checkpoint.invalid",
                            path=st_key,
                        )
                    blob_oid = store.put_tensor(t)
                finally:
                    del t
                if not hmac.compare_digest(blob_oid, want_dg):
                    raise CheckpointError(
                        f"{WEIGHTS_FILE}: tensor {st_key!r} hashes to {blob_oid}, "
                        f"manifest expects {want_dg}",
                        code="checkpoint.invalid",
                        path=st_key,
                    )
        finally:
            os.close(wfd)
    finally:
        os.close(dir_fd)


def write_compiled(
    plan: CompressionPlan,
    cert: PartitionCertificate,
    dest_dir: str | os.PathLike[str],
    *,
    packed: Mapping[str, PackedTensors] | None = None,
    store: Store | None = None,
) -> CompiledArtifact:
    """Write a compiled donor artifact atomically into a new directory ``dest_dir``.

    Refuses existing paths and symlinks, streams packed tensors, evaluated overlay blocks, and
    embedded module tensors via :func:`arah._io.write_safetensors`, verifies the file SHA-256
    through a ``dir_fd`` opener, writes canonical ``manifest.json``
    (``format = "arah-compiled-v1"``), fsyncs, and publishes the directory atomically without
    clobbering.

    When ``packed`` is ``None`` (for example after ``certify(plan, keep_packed=False)``),
    donor tensors are re-packed one at a time while streaming and every blob's dtype, shape,
    and digest are verified against ``cert``.

    When ``store`` is provided, every tensor blob in the published artifact is also streamed
    into ``store`` via :meth:`~arah.store.Store.put_tensor`.
    """
    if sys.byteorder != "little":
        raise UnsupportedPlatformError(
            f"arah compiled artifacts require a little-endian host; got {sys.byteorder}-endian"
        )
    if not isinstance(plan, CompressionPlan):
        raise _comp_err(f"write_compiled() requires a CompressionPlan, got {type(plan).__name__}")
    if not isinstance(cert, PartitionCertificate):
        raise _comp_err(
            f"write_compiled() requires a PartitionCertificate, got {type(cert).__name__}"
        )
    if store is not None and not isinstance(store, Store):
        raise _comp_err(f"store must be a Store or None, got {type(store).__name__}")

    donor = plan.donor
    donor._check_open()
    dest_path = _parse_dest_dir(dest_dir, for_read=False)
    _validate_cert_against_plan(plan, cert)

    packed_map: dict[str, PackedTensors] | None
    if packed is None:
        packed_map = None
    else:
        if not isinstance(packed, Mapping):
            raise _comp_err(
                f"packed must be a mapping of name -> PackedTensors, got {type(packed).__name__}"
            )
        if set(packed) != set(cert.per_tensor):
            raise CertificateError(
                "packed mapping keys must match certificate.per_tensor exactly",
                code="compress.certificate",
            )
        packed_map = {}
        for name, entry in cert.per_tensor.items():
            pt = packed[name]
            if not isinstance(pt, PackedTensors):
                raise _comp_err(
                    f"packed[{name!r}] must be PackedTensors, got {type(pt).__name__}",
                    path=name,
                )
            want_keys = expected_packed_keys(entry.format)
            if set(pt) != want_keys:
                raise _comp_err(
                    f"packed[{name!r}] has keys {sorted(pt)}, expected {sorted(want_keys)}",
                    path=name,
                )
            if pt.nbytes != entry.packed_bytes:
                raise _comp_err(
                    f"packed[{name!r}] has {pt.nbytes} bytes, certificate expects "
                    f"{entry.packed_bytes}",
                    path=name,
                )
            for suf in sorted(pt):
                got_spec = PackedBlobSpec.of(pt._borrow(suf))
                want_spec = entry.blobs[suf]
                if got_spec != want_spec:
                    raise CertificateError(
                        f"packed[{name!r}][{suf!r}] disagrees with certificate blob spec "
                        f"(got {got_spec.dtype}{got_spec.shape} {got_spec.digest[:12]}, "
                        f"expected {want_spec.dtype}{want_spec.shape} {want_spec.digest[:12]})",
                        code="compress.certificate",
                        path=name,
                    )
            packed_map[name] = pt

    # Single-entry streaming caches so packed=None and overlay writes stay O(largest tensor).
    packed_cache: list[tuple[str, PackedTensors]] = []
    overlay_cache: list[tuple[str, list[torch.Tensor]]] = []

    def _stream_packed_blob(name: str, suf: str) -> torch.Tensor:
        if packed_cache and packed_cache[0][0] == name:
            return packed_cache[0][1]._borrow(suf)
        packed_cache.clear()
        entry = cert.per_tensor[name]
        w = donor.view(name)
        try:
            pt = pack(entry.format, w)
        except BaseException as exc:
            del w
            _clear_exc_frames(exc)
            raise
        else:
            del w
        packed_cache.append((name, pt))
        return pt._borrow(suf)

    def _stream_overlay_blob(name: str, idx: int) -> torch.Tensor:
        if overlay_cache and overlay_cache[0][0] == name:
            return overlay_cache[0][1][idx]
        overlay_cache.clear()
        blocks = overlay_values(plan, name)
        overlay_cache.append((name, blocks))
        return blocks[idx]

    # Collect safetensors entries, metadata, and manifest sections.
    entries: list[_io.Entry] = []
    tensor_meta: dict[str, _io.TensorMeta] = {}
    packed_manifest: dict[str, dict[str, PackedBlobMeta]] = {}

    for name in sorted(cert.per_tensor):
        entry = cert.per_tensor[name]
        blobs_for_name: dict[str, PackedBlobMeta] = {}
        for suf, blob_spec in sorted(entry.blobs.items()):
            st_key = f"{_PACKED_PREFIX}{name}/{suf}"
            blobs_for_name[suf] = PackedBlobMeta(
                key=st_key,
                dtype=blob_spec.dtype,
                shape=blob_spec.shape,
                digest=blob_spec.digest,
            )
            if packed_map is not None:
                t = packed_map[name]._borrow(suf)
                entries.append((st_key, functools.partial(_identity, t), blob_spec.digest))
            else:
                entries.append(
                    (st_key, functools.partial(_stream_packed_blob, name, suf), blob_spec.digest)
                )
            tensor_meta[st_key] = (blob_spec.torch_dtype, blob_spec.shape)
        packed_manifest[name] = blobs_for_name

        for idx, ov_spec in enumerate(entry.overlay_values):
            st_key = f"{_OVERLAY_PREFIX}{name}/{idx}"
            entries.append(
                (st_key, functools.partial(_stream_overlay_blob, name, idx), ov_spec.digest)
            )
            tensor_meta[st_key] = (ov_spec.torch_dtype, ov_spec.shape)

    # Re-validate and collect embedded modules.
    embedded_specs: dict[str, EmbeddedModuleSpec] = {}
    import_blobs: dict[str, Imported] = {}

    for prefix, emb_entry in sorted(plan._embedded_entries().items()):
        # Re-check audit, drift, and snapshot equality so nothing changed after plan.embed().
        fresh = _check_embedded_unchanged(emb_entry)
        schema, groups = _io.model_schema(
            _groups(fresh.module),
            fail=_embed_fail(prefix),
        )
        tensors_meta: dict[str, EmbeddedTensorMeta] = {}
        mod_imports: dict[str, str] = {}
        mod_user_code: set[str] = set()
        for param_name, g in sorted(groups.items()):
            rec = g.record
            assert rec is not None
            t = g.first.tensor
            st_key = f"{_EMBEDDED_PREFIX}{prefix}/{param_name}"
            tensors_meta[param_name] = EmbeddedTensorMeta(key=st_key, digest=rec.value_digest)
            entries.append((st_key, functools.partial(_identity, t), rec.value_digest))
            tensor_meta[st_key] = (t.dtype, tuple(t.shape))
            for node in rec.recipe.nodes():
                if isinstance(node, Imported):
                    dg = node.tensor_digest
                    mod_imports[dg] = _IMPORT_PREFIX + dg
                    import_blobs.setdefault(dg, node)
                elif isinstance(node, FromFunction):
                    mod_user_code.add(_fn_key(node))
        origins = {r["origin"] for r in fresh.records.values()}
        embedded_specs[prefix] = EmbeddedModuleSpec(
            prefix=prefix,
            model_class=fresh.model_class,
            parameter_schema=schema,
            records=fresh.records,
            tensors=tensors_meta,
            imports=mod_imports,
            origin_summary=origin_summary(origins),
            user_code=tuple(sorted(mod_user_code)),
        )

    for dg in sorted(import_blobs):
        node = import_blobs[dg]
        st_key = _IMPORT_PREFIX + dg
        entries.append((st_key, node._stored, dg))
        tensor_meta[st_key] = (node.spec.dtype, node.spec.shape)

    overlays_manifest: dict[str, tuple[dict[str, Any], ...]] = {
        name: tuple(ov.to_json() for ov in ovs) for name, ovs in plan.all_overlays().items()
    }
    compile_record: dict[str, Any] = {
        "donor_digest": donor.digest,
        "donor_format": donor.format,
        "donor_loader": donor.loader,
        "donor_pinned": donor.pinned,
        "donor_exposure": donor.exposure.to_json(),
        "root": plan.root,
        "rules": [r.to_json() for r in plan.rules],
    }
    config_digest = plan.config_digest
    env = _io.environment()

    # Pre-validate manifest structure and size cap BEFORE touching the filesystem.
    probe_artifact = CompiledArtifact(
        path=None,
        format=FORMAT,
        arah_version=arah.__version__,
        certificate=cert,
        packed_tensors=packed_manifest,
        overlays=overlays_manifest,
        embedded_modules=embedded_specs,
        compile_record=compile_record,
        config_digest=config_digest,
        weights_sha256="0" * 64,
        environment=env,
        verified="full",
    )
    probe_size = len(canonical_dumps(probe_artifact.manifest_to_json()).encode("utf-8"))
    if probe_size > MANIFEST_MAX_BYTES:
        raise _comp_err(
            f"{MANIFEST_FILE} would be {probe_size} bytes, exceeding MANIFEST_MAX_BYTES="
            f"{MANIFEST_MAX_BYTES}",
            code="compress.manifest_too_large",
        )

    parent = dest_path.parent
    target_name = dest_path.name
    try:
        parent_fd = os.open(parent, _DIR_FLAGS)
    except FileNotFoundError:
        raise _comp_err(
            f"parent directory does not exist: {parent}",
            code="compress.not_found",
            path=str(parent),
        ) from None
    except NotADirectoryError:
        raise _comp_err(
            f"parent path is not a directory: {parent}",
            code="compress.invalid",
            path=str(parent),
        ) from None
    except OSError as exc:
        raise _comp_err(f"cannot open parent directory {parent}: {exc}", path=str(parent)) from None

    tmp_name = f".{target_name}.arah-compiled-tmp-{secrets.token_hex(8)}"
    tmp_path = parent / tmp_name
    tmp_created = False
    claimed = False
    any_ov_uc = any(
        ov.construction.contains_user_code
        for name in plan.active_names
        for ov in plan.overlays_for(name)
    )

    try:
        _refuse_existing(parent_fd, target_name, dest_path)
        os.mkdir(tmp_name, 0o755, dir_fd=parent_fd)
        tmp_created = True
        tmp_fd = os.open(tmp_name, _DIR_NOFOLLOW_FLAGS, dir_fd=parent_fd)
        try:
            opener = _dir_opener(tmp_fd)
            read_opener = _dir_read_opener(tmp_fd)
            with exact_fp(user_code=any_ov_uc):
                written_sha = _io.write_safetensors(
                    tmp_path / WEIGHTS_FILE,
                    entries,
                    fail=_fail_artifact,
                    opener=opener,
                    meta=tensor_meta,
                )
            read_sha = _io.file_sha256(tmp_path / WEIGHTS_FILE, opener=read_opener)
            if not hmac.compare_digest(read_sha, written_sha):
                raise _comp_err(
                    f"written {WEIGHTS_FILE} digest mismatch: streamed {written_sha}, "
                    f"read back {read_sha}",
                    path=str(dest_path),
                )

            artifact = CompiledArtifact(
                path=dest_path,
                format=FORMAT,
                arah_version=arah.__version__,
                certificate=cert,
                packed_tensors=packed_manifest,
                overlays=overlays_manifest,
                embedded_modules=embedded_specs,
                compile_record=compile_record,
                config_digest=config_digest,
                weights_sha256=read_sha,
                environment=env,
                verified="full",
            )
            manifest_bytes = canonical_dumps(artifact.manifest_to_json()).encode("utf-8")
            _io.write_bytes(tmp_path / MANIFEST_FILE, manifest_bytes, opener=opener)
            os.fsync(tmp_fd)
        finally:
            packed_cache.clear()
            overlay_cache.clear()
            os.close(tmp_fd)

        # Atomic non-clobbering directory publish: mkdir atomically claims the name (failing
        # EEXIST on any existing file, directory, or symlink), then os.replace swaps the
        # fsynced staging dir onto the empty claim.
        try:
            os.mkdir(target_name, 0o755, dir_fd=parent_fd)
        except FileExistsError:
            _refuse_existing(parent_fd, target_name, dest_path)
            raise _comp_err(
                f"destination {dest_path} already exists",
                code="compress.exists",
                path=str(dest_path),
            ) from None
        claimed = True
        os.replace(tmp_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        claimed = False
        tmp_created = False
        os.fsync(parent_fd)
    except BaseException as exc:
        if claimed:
            with contextlib.suppress(OSError):
                os.rmdir(target_name, dir_fd=parent_fd)
        if tmp_created:
            shutil.rmtree(tmp_path, ignore_errors=True)
        if isinstance(exc, OSError) and not isinstance(exc, ArahError):
            raise _comp_err(f"cannot write compiled artifact to {dest_path}: {exc}") from exc
        raise
    finally:
        os.close(parent_fd)

    if store is not None:
        _put_artifact_tensors_to_store(store, dest_path, artifact)

    return artifact


# --------------------------------------------------------------------------------------
# read_compiled


def _read_and_verify_embedded(
    wfd: int,
    header: Mapping[str, TensorInfo],
    artifact: CompiledArtifact,
    *,
    donors: DonorResolver | Mapping[str, Donor] | Sequence[Donor] | None,
    budget: EvalBudget | None,
) -> None:
    """Verify every embedded module's stored tensors AND rebuild every recipe bit-for-bit."""
    all_imports: dict[str, str] = {}
    for mod_spec in artifact.embedded_modules.values():
        _check_user_code(mod_spec.user_code)
        all_imports.update(mod_spec.imports)

    def resolve_blob(dg: str) -> torch.Tensor:
        key = all_imports.get(dg)
        if key is None:
            raise _fail_artifact("imports", f"recipe needs imported blob {dg}, which is not listed")
        info = header.get(key)
        if info is None:
            raise _fail_artifact("imports", f"{WEIGHTS_FILE} is missing imported blob {key!r}")
        blob = _read_tensor_from_fd(wfd, info, f"{WEIGHTS_FILE}[{key!r}]")
        got = digest(blob)
        if not hmac.compare_digest(got, dg):
            raise _fail_artifact(
                f"imports[{dg!r}]",
                f"imported blob {key!r} hashes to {got}, expected {dg}",
            )
        return blob

    if donors is None:
        resolver: ImportCache = ImportCache(resolve_blob)
    else:
        from arah.donor.lazy import DonorResolver as _DonorResolver

        try:
            source = donors.donors if isinstance(donors, _DonorResolver) else donors
            resolver = _DonorResolver(source, resolver=resolve_blob)
        except ArahError as exc:
            raise _fail_artifact("donors", str(exc)) from None

    to_rebuild: list[tuple[str, str, WeightRecord]] = []
    for prefix, mod_spec in artifact.embedded_modules.items():
        used_imports: set[str] = set()
        used_user_code: set[str] = set()
        for param_name, rec_json in mod_spec.records.items():
            where = f"embedded_modules[{prefix!r}].records[{param_name!r}]"
            tm = mod_spec.tensors[param_name]
            info = header.get(tm.key)
            if info is None:
                raise _fail_artifact(where, f"{WEIGHTS_FILE} is missing {tm.key!r}")
            stored = _read_tensor_from_fd(wfd, info, f"{WEIGHTS_FILE}[{tm.key!r}]")
            stored_dg = digest(stored)
            del stored
            if not hmac.compare_digest(stored_dg, rec_json["value_digest"]):
                raise _fail_artifact(
                    where,
                    f"stored tensor {tm.key!r} hashes to {stored_dg}, expected "
                    f"{rec_json['value_digest']}; weights or manifest were tampered with",
                )
            try:
                rec = WeightRecord.from_json(rec_json, resolve_import=resolver)
            except CheckpointError:
                raise
            except ArahError as exc:
                raise _fail_artifact(where, str(exc)) from None
            schema = mod_spec.parameter_schema[param_name]
            want_spec = TensorSpec(tuple(schema["shape"]), dtype_from_name(schema["dtype"]))
            if rec.recipe.spec != want_spec:
                raise _fail_artifact(
                    f"{where}.recipe",
                    f"writes {rec.recipe.spec.to_json()} but schema says {want_spec.to_json()}",
                )
            for node in rec.recipe.nodes():
                if isinstance(node, Imported):
                    used_imports.add(node.tensor_digest)
                elif isinstance(node, FromFunction):
                    used_user_code.add(_fn_key(node))
            to_rebuild.append((where, tm.key, rec))

        if used_imports != set(mod_spec.imports):
            raise _fail_artifact(
                f"embedded_modules[{prefix!r}].imports",
                f"unused imported blobs: {sorted(set(mod_spec.imports) - used_imports)}",
            )
        if used_user_code != set(mod_spec.user_code):
            raise _fail_artifact(
                f"embedded_modules[{prefix!r}].user_code",
                f"manifest lists {list(mod_spec.user_code)} but recipes use "
                f"{sorted(used_user_code)}",
            )

    _check_budgets([(f"{w}.recipe", rec.recipe) for w, _, rec in to_rebuild], budget)
    any_uc = any("user_code" in rec.recipe.flags for _, _, rec in to_rebuild)
    with exact_fp(user_code=any_uc):
        for where, _st_key, rec in to_rebuild:
            try:
                rebuilt = rec.recipe.materialize(budget=budget)
            except Exception as exc:
                raise _fail_artifact(
                    f"{where}.recipe", f"cannot be rebuilt: {type(exc).__name__}: {exc}"
                ) from exc
            got = digest(rebuilt)
            del rebuilt
            if not hmac.compare_digest(got, rec.value_digest):
                raise _fail_artifact(
                    where,
                    f"rebuilt embedded recipe hashes to {got}, expected {rec.value_digest}",
                )


def read_compiled(
    dest_dir: str | os.PathLike[str],
    *,
    verify: Literal["full", "header"] = "full",
    donors: DonorResolver | Mapping[str, Donor] | Sequence[Donor] | None = None,
    budget: EvalBudget | None = None,
) -> CompiledArtifact:
    """Read and verify a compiled donor artifact directory written by :func:`write_compiled`.

    * ``verify="header"`` validates ``manifest.json``, the :class:`PartitionCertificate`,
      and the ``weights.safetensors`` header (exact keys, dtypes, shapes, bounds) without
      reading tensor payloads.
    * ``verify="full"`` (default) additionally verifies the full ``weights.safetensors``
      SHA-256, verifies every packed tensor blob's digest against the manifest, and rebuilds
      every embedded :class:`~arah.Module` recipe bit-for-bit against its stored tensor.
    """
    if sys.byteorder != "little":
        raise UnsupportedPlatformError(
            f"arah compiled artifacts require a little-endian host; got {sys.byteorder}-endian"
        )
    if type(verify) is not str or verify not in ("full", "header"):
        raise CheckpointError(
            f"verify must be 'full' or 'header', got {verify!r}",
            code="checkpoint.invalid",
        )
    dest_path = _parse_dest_dir(dest_dir, for_read=True)
    dir_fd = _open_artifact_dir_ro(dest_path)
    try:
        try:
            with os.scandir(dir_fd) as it:
                entries = [
                    (
                        e.name,
                        e.is_symlink(),
                        e.is_file(follow_symlinks=False),
                    )
                    for e in it
                ]
        except OSError as exc:
            raise CheckpointError(
                f"cannot list compiled artifact directory {dest_path}: {exc}",
                code="checkpoint.invalid",
                path=str(dest_path),
            ) from None

        names = sorted(e[0] for e in entries)
        if names != sorted((MANIFEST_FILE, WEIGHTS_FILE)):
            missing = sorted({MANIFEST_FILE, WEIGHTS_FILE} - set(names))
            extra = sorted(set(names) - {MANIFEST_FILE, WEIGHTS_FILE})
            raise CheckpointError(
                f"{dest_path} must hold exactly {MANIFEST_FILE} and {WEIGHTS_FILE}; "
                f"missing {missing}, unexpected {extra}",
                code="checkpoint.invalid",
                path=str(dest_path),
            )
        for ename, is_link, is_reg in entries:
            if is_link or not is_reg:
                raise CheckpointError(
                    f"{dest_path / ename} must be a regular file (not a symlink)",
                    code="checkpoint.invalid",
                    path=ename,
                )

        # Read and parse manifest.json safely via dir_fd.
        mfd = _open_reg_in_dir(dir_fd, MANIFEST_FILE, MANIFEST_FILE)
        raw_manifest = _read_fd_exact(mfd, MANIFEST_MAX_BYTES, MANIFEST_FILE)
        try:
            text = raw_manifest.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CheckpointError(
                f"{MANIFEST_FILE} is not valid UTF-8: {exc}",
                code="checkpoint.invalid",
                path=MANIFEST_FILE,
            ) from None
        try:
            parsed = canonical_loads(text)
        except (CanonicalFormError, CanonicalTypeError, RecursionError, ValueError) as exc:
            raise CheckpointError(
                f"{MANIFEST_FILE} is not valid canonical JSON: {exc}",
                code="checkpoint.invalid",
                path=MANIFEST_FILE,
            ) from None

        artifact = CompiledArtifact.manifest_from_json(parsed, path=dest_path, verified=verify)

        # Inspect weights.safetensors header via dir_fd (always verified in both modes).
        wfd = _open_reg_in_dir(dir_fd, WEIGHTS_FILE, WEIGHTS_FILE)
        try:
            try:
                header = read_safetensors_header(wfd, file=0)
            except ArahError as exc:
                raise CheckpointError(
                    f"{WEIGHTS_FILE}: invalid safetensors header: {exc}",
                    code="checkpoint.invalid",
                    path=WEIGHTS_FILE,
                ) from None

            expected_meta: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {}
            for blobs in artifact.packed_tensors.values():
                for bm in blobs.values():
                    expected_meta[bm.key] = (dtype_from_name(bm.dtype), bm.shape)
            for name, entry in artifact.certificate.per_tensor.items():
                for idx, ov_spec in enumerate(entry.overlay_values):
                    expected_meta[f"{_OVERLAY_PREFIX}{name}/{idx}"] = (
                        ov_spec.torch_dtype,
                        ov_spec.shape,
                    )
            expected_import_keys: set[str] = set()
            for mod_spec in artifact.embedded_modules.values():
                for param_name, tm in mod_spec.tensors.items():
                    s = mod_spec.parameter_schema[param_name]
                    expected_meta[tm.key] = (dtype_from_name(s["dtype"]), tuple(s["shape"]))
                expected_import_keys.update(mod_spec.imports.values())

            want_keys = set(expected_meta) | expected_import_keys
            got_keys = set(header)
            if got_keys != want_keys:
                missing = sorted(want_keys - got_keys)
                extra = sorted(got_keys - want_keys)
                raise CheckpointError(
                    f"{WEIGHTS_FILE} tensors differ from {MANIFEST_FILE}: "
                    f"missing {missing[:16]}, unexpected {extra[:16]}",
                    code="checkpoint.invalid",
                    path=WEIGHTS_FILE,
                )
            for key, (want_dt, want_shape) in expected_meta.items():
                info = header[key]
                if info.dtype != want_dt or info.shape != want_shape:
                    raise CheckpointError(
                        f"{WEIGHTS_FILE}: {key!r} is {dtype_name(info.dtype)}{info.shape}, "
                        f"manifest expects {dtype_name(want_dt)}{want_shape}",
                        code="checkpoint.invalid",
                        path=key,
                    )

            if verify == "header":
                return artifact

            # Full verification: whole-file SHA-256 (pinned to wfd's inode/size), every packed
            # blob digest, every overlay block digest, and every embedded module recipe rebuilt
            # bit-for-bit.
            try:
                wstat = os.fstat(wfd)
                actual_sha = _io.file_sha256(
                    Path(WEIGHTS_FILE),
                    opener=_dir_read_opener(dir_fd, expect_stat=wstat),
                )
            except OSError as exc:
                raise CheckpointError(
                    f"cannot hash {WEIGHTS_FILE}: {exc}",
                    code="checkpoint.invalid",
                    path=WEIGHTS_FILE,
                ) from None
            if not hmac.compare_digest(actual_sha, artifact.weights_sha256):
                raise CheckpointError(
                    f"{WEIGHTS_FILE} sha256 {actual_sha} does not match manifest "
                    f"{artifact.weights_sha256}; file was modified or truncated",
                    code="checkpoint.invalid",
                    path="weights_sha256",
                )

            for name, blobs in artifact.packed_tensors.items():
                for suf, bm in blobs.items():
                    info = header[bm.key]
                    t = _read_tensor_from_fd(wfd, info, f"{WEIGHTS_FILE}[{bm.key!r}]")
                    got = digest(t)
                    del t
                    if not hmac.compare_digest(got, bm.digest):
                        raise CheckpointError(
                            f"{WEIGHTS_FILE}: packed blob {name!r}/{suf!r} hashes to {got}, "
                            f"manifest expects {bm.digest}",
                            code="checkpoint.invalid",
                            path=bm.key,
                        )

            for name, entry in artifact.certificate.per_tensor.items():
                for idx, ov_spec in enumerate(entry.overlay_values):
                    ov_key = f"{_OVERLAY_PREFIX}{name}/{idx}"
                    info = header[ov_key]
                    t = _read_tensor_from_fd(wfd, info, f"{WEIGHTS_FILE}[{ov_key!r}]")
                    got = digest(t)
                    del t
                    if not hmac.compare_digest(got, ov_spec.digest):
                        raise CheckpointError(
                            f"{WEIGHTS_FILE}: overlay blob {ov_key!r} hashes to {got}, "
                            f"certificate expects {ov_spec.digest}",
                            code="checkpoint.invalid",
                            path=ov_key,
                        )

            if artifact.embedded_modules:
                _read_and_verify_embedded(wfd, header, artifact, donors=donors, budget=budget)

            return artifact
        finally:
            os.close(wfd)
    finally:
        os.close(dir_fd)


# --------------------------------------------------------------------------------------
# commit_compiled


class _CompiledArtifactModule(Module):
    """Lightweight authored module carrying a compiled manifest buffer for Phase 2a commits."""

    def __init__(self, manifest_recipe: Recipe) -> None:
        super().__init__()
        self.compiled_manifest = buffer(manifest_recipe)


def _reflog_subject(why: str, *, root: bool) -> str:
    line = next(ln.strip() for ln in why.splitlines() if ln.strip())
    text = f"{'commit (initial)' if root else 'commit'}: {line}"
    if len(text) > MESSAGE_MAX:
        cut = " [cut: the commit holds the full text]"
        text = text[: MESSAGE_MAX - len(cut)] + cut
    return text


def commit_compiled(
    store: Store,
    artifact: CompiledArtifact,
    why: str,
    author: str,
    *,
    branch: str | None = None,
) -> str:
    """Store packed blobs & compiled manifest in ``store`` and commit with
    ``extensions["inh.compile"] = manifest_oid``.

    * Every packed tensor blob (and embedded module tensor / import blob) from ``artifact``
      is stored in ``store`` via :meth:`~arah.store.Store.put_tensor` and verified against
      the manifest digests.
    * The canonical ``manifest.json`` bytes are stored as a ``uint8`` tensor blob via
      :meth:`~arah.store.Store.put_tensor` and wrapped in a :class:`~arah.store.RecordObject`
      stored via :meth:`~arah.store.Store.put_json`, yielding ``manifest_oid``.
    * A Phase 2a commit is recorded on ``branch`` (defaulting to ``store.head().branch``)
      with ``extensions["inh.compile"] = manifest_oid``, leaving ``store.fsck(full=True).ok``
      ``True``.

    Returns the new commit's 64-hex object id.
    """
    if not isinstance(store, Store):
        raise _comp_err(f"commit_compiled() requires a Store, got {type(store).__name__}")
    if not isinstance(artifact, CompiledArtifact):
        raise _comp_err(
            f"commit_compiled() requires a CompiledArtifact, got {type(artifact).__name__}"
        )
    if artifact.path is None:
        raise _comp_err(
            "CompiledArtifact must be written to disk before calling commit_compiled()",
            code="compress.commit",
        )
    try:
        why_clean = check_text(why, "why")
        author_clean = check_text(author, "author")
    except ArahError as exc:
        raise _comp_err(str(exc), code="compress.commit") from None
    if len(author_clean) > AUTHOR_MAX:
        raise _comp_err(
            f"author must be at most {AUTHOR_MAX} characters, got {len(author_clean)}",
            code="compress.commit",
        )

    if branch is not None:
        check_branch(branch)
        target_branch = branch
    else:
        head_info = store.head()
        if head_info.branch is None:
            raise _comp_err(
                "store HEAD is detached; pass branch=... to commit_compiled()",
                code="compress.commit",
                hint="pass branch='main' or attach HEAD to a branch first",
            )
        target_branch = head_info.branch

    # 1. Read every tensor from artifact/weights.safetensors safely via dir_fd and put_tensor.
    _put_artifact_tensors_to_store(store, artifact.path, artifact)

    # 2. Store the canonical manifest JSON bytes as a tensor blob + RecordObject.
    manifest_bytes = canonical_dumps(artifact.manifest_to_json()).encode("utf-8")
    manifest_u8 = torch.frombuffer(bytearray(manifest_bytes), dtype=torch.uint8).clone()
    manifest_blob_oid = store.put_tensor(manifest_u8)
    manifest_recipe = Recipe.of(
        imported(manifest_u8, source=FORMAT),
        why=why_clean,
        author=author_clean,
    )
    manifest_rec = WeightRecord(
        recipe=manifest_recipe,
        claims=(),
        kind="buffer",
        basis=Basis.author_choice,
        citation=None,
        derivation=None,
        origin="imported",
        value_digest=manifest_blob_oid,
    )
    manifest_rec_obj = RecordObject(manifest_rec.to_json(), manifest_blob_oid)
    manifest_oid = store.put_json(manifest_rec_obj)

    # 3. Commit via Phase 2a transaction on an unborn branch, or via Phase 2a Commit + CAS
    #    on an already-born branch so arbitrary prior branch state is preserved cleanly.
    head = store.branches().get(target_branch)
    if head is None:
        mod = _CompiledArtifactModule(manifest_recipe)
        track(mod, store, branch=target_branch)
        try:
            with edit(
                mod,
                why_clean,
                author=author_clean,
                extensions={"inh.compile": manifest_oid},
                allow_empty=True,
            ) as tx:
                pass
            return tx.commit_id
        finally:
            untrack(mod)

    head_commit = store.commit(head)
    entry_name = f"inh_compile_{manifest_oid[:16]}"
    flat = store.flat_tree(head_commit.tree)
    manifest_entry = TreeEntry(
        record=manifest_oid,
        kind="buffer",
        shape=(len(manifest_bytes),),
        dtype="uint8",
        aliases=(),
        requires_grad=False,
    )
    existing_entry = flat.get(entry_name)
    if existing_entry == manifest_entry:
        new_root = head_commit.tree
        new_trees: list[TreeObject] = []
        change_parts: tuple[Any, ...] = ()
    elif existing_entry is not None:
        raise _comp_err(
            f"branch {target_branch!r} already has an incompatible tree entry {entry_name!r}",
            code="compress.commit",
            path=entry_name,
        )
    else:
        new_root, new_trees = update_trees(
            store.tree, head_commit.tree, {entry_name: manifest_entry}
        )
        tc = TensorChange(
            "added",
            len(manifest_bytes),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
            {"kept": 0, "added": 0, "removed": 0},
        )
        change_parts = build_changes({entry_name: tc})

    for tree_obj in new_trees:
        store.put_json(tree_obj)
    for part in change_parts:
        store.put_json(part)

    commit_obj = Commit(
        parents=[head],
        tree=new_root,
        model_class=f"{_CompiledArtifactModule.__module__}:{_CompiledArtifactModule.__qualname__}",
        why=why_clean,
        message=None,
        author=author_clean,
        time_ns=time.time_ns(),
        environment=_io.environment(),
        store_genesis=store.genesis,
        gradient=GradientInfo("unknown", 0, (), 0, None, False),
        harness=Harness(),
        checks=CheckResults(True, "full", (), (), "record"),
        changes=[p.oid for p in change_parts],
        unchecked_allowed=(),
        extensions={"inh.compile": manifest_oid},
    )
    commit_oid = store.put_json(commit_obj)
    store.update_ref(
        target_branch,
        commit_oid,
        expected=head,
        author=author_clean,
        message=_reflog_subject(why_clean, root=False),
    )
    return commit_oid
