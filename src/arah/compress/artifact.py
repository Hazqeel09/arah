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
from collections.abc import Callable, Mapping, Sequence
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
    AliasOf,
    Cast,
    Int4Group,
    Int8Channel,
    Int8Group,
    Keep,
    PackedTensors,
    _apply_compute_dtype,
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
    from torch import nn

    from arah.donor.handle import Donor
    from arah.donor.lazy import DonorResolver

__all__ = [
    "COMPOSITE_COMPONENTS_DIR",
    "COMPOSITE_FORMAT",
    "COMPOSITE_MANIFEST_FILE",
    "FORMAT",
    "MANIFEST_FILE",
    "MANIFEST_MAX_BYTES",
    "WEIGHTS_FILE",
    "ArtifactWeightsHandle",
    "CompiledArtifact",
    "CompositeCompiledArtifact",
    "CompositeComponentMeta",
    "EmbeddedModuleSpec",
    "EmbeddedTensorMeta",
    "PackedBlobMeta",
    "build_composite_runtime",
    "commit_compiled",
    "export_plain_safetensors",
    "read_compiled",
    "read_composite",
    "write_compiled",
    "write_composite",
]

FORMAT = "arah-compiled-v1"
"""Value of the compiled artifact manifest's ``format`` key."""

COMPOSITE_FORMAT = "arah-composite-v1"
"""Value of a composite compiled artifact manifest's ``format`` key."""

WEIGHTS_FILE = "weights.safetensors"
MANIFEST_FILE = "manifest.json"
COMPOSITE_MANIFEST_FILE = "composite_manifest.json"
COMPOSITE_COMPONENTS_DIR = "components"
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

    def open_weights(self) -> ArtifactWeightsHandle:
        """Open ``weights.safetensors`` once and parse its safetensors header once.

        Use as a context manager for batch reads across many tensors (turning ``O(T^2)``
        repeated header parsing into ``O(T)``) via :meth:`load_packed_from_handle`,
        :meth:`load_overlays_from_handle`, or the handle's own methods.
        """
        if self.path is None:
            raise _comp_err("CompiledArtifact has no directory path on disk")
        return ArtifactWeightsHandle(self)

    def load_packed_from_handle(
        self,
        handle: ArtifactWeightsHandle,
        name: str,
        *,
        verify_digest: bool = True,
    ) -> PackedTensors:
        """Read packed tensors for ``name`` from an open :class:`ArtifactWeightsHandle`."""
        if not isinstance(handle, ArtifactWeightsHandle):
            raise _comp_err(
                f"handle must be an ArtifactWeightsHandle, got {type(handle).__name__}",
                path="handle",
            )
        if handle._artifact is not self:
            raise _comp_err(
                "ArtifactWeightsHandle does not belong to this CompiledArtifact",
                path="handle",
            )
        if type(verify_digest) is not bool:
            raise _comp_err(
                f"verify_digest must be a bool, got {verify_digest!r}", path="verify_digest"
            )
        if name not in self.packed_tensors:
            raise _comp_err(f"tensor {name!r} not found in compiled artifact", path=name)
        handle._check_open()
        blobs_meta = self.packed_tensors[name]
        if not blobs_meta:
            return PackedTensors({})
        wfd = handle._wfd
        assert wfd is not None
        header = handle._header
        assert header is not None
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

    def load_overlays_from_handle(
        self,
        handle: ArtifactWeightsHandle,
        name: str,
        *,
        verify_digest: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        """Read stored overlay blocks for ``name`` from an open :class:`ArtifactWeightsHandle`."""
        if not isinstance(handle, ArtifactWeightsHandle):
            raise _comp_err(
                f"handle must be an ArtifactWeightsHandle, got {type(handle).__name__}",
                path="handle",
            )
        if handle._artifact is not self:
            raise _comp_err(
                "ArtifactWeightsHandle does not belong to this CompiledArtifact",
                path="handle",
            )
        if type(verify_digest) is not bool:
            raise _comp_err(
                f"verify_digest must be a bool, got {verify_digest!r}", path="verify_digest"
            )
        if name not in self.certificate.per_tensor:
            raise _comp_err(f"tensor {name!r} not found in compiled artifact", path=name)
        handle._check_open()
        ov_specs = self.certificate.per_tensor[name].overlay_values
        if not ov_specs:
            return ()
        wfd = handle._wfd
        assert wfd is not None
        header = handle._header
        assert header is not None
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
        if not self.packed_tensors[name]:
            return PackedTensors({})
        with self.open_weights() as handle:
            return self.load_packed_from_handle(handle, name, verify_digest=verify_digest)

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
        if not self.certificate.per_tensor[name].overlay_values:
            return ()
        with self.open_weights() as handle:
            return self.load_overlays_from_handle(handle, name, verify_digest=verify_digest)


class ArtifactWeightsHandle:
    """Context-managed batch reader over a compiled artifact's ``weights.safetensors``.

    Opens the artifact directory and ``weights.safetensors`` once and parses the safetensors
    header once on entry, serving repeated :meth:`load_packed`, :meth:`load_overlays`, and
    :meth:`read_tensor` calls in ``O(1)`` header overhead per tensor.
    """

    __slots__ = ("_artifact", "_closed", "_dir_fd", "_header", "_wfd")

    def __init__(self, artifact: CompiledArtifact) -> None:
        if not isinstance(artifact, CompiledArtifact):
            raise _comp_err(
                f"ArtifactWeightsHandle requires a CompiledArtifact, got {type(artifact).__name__}"
            )
        if artifact.path is None:
            raise _comp_err("CompiledArtifact has no directory path on disk")
        self._artifact = artifact
        self._dir_fd: int | None = None
        self._wfd: int | None = None
        self._header: Mapping[str, TensorInfo] | None = None
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise _comp_err("ArtifactWeightsHandle is closed", code="compress.artifact")
        if self._wfd is not None:
            return
        assert self._artifact.path is not None
        dir_fd = _open_artifact_dir_ro(self._artifact.path)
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
            except BaseException:
                os.close(wfd)
                raise
        except BaseException:
            os.close(dir_fd)
            raise
        self._dir_fd = dir_fd
        self._wfd = wfd
        self._header = MappingProxyType(header)

    def _check_open(self) -> None:
        if self._closed:
            raise _comp_err("ArtifactWeightsHandle is closed", code="compress.artifact")
        if self._wfd is None or self._header is None:
            self._ensure_open()

    @property
    def closed(self) -> bool:
        """Whether this weights handle has been closed."""
        return self._closed

    @property
    def header(self) -> Mapping[str, TensorInfo]:
        """Parsed read-only safetensors header mapping tensor key -> :class:`TensorInfo`."""
        self._check_open()
        assert self._header is not None
        return self._header

    def load_packed(self, name: str, *, verify_digest: bool = True) -> PackedTensors:
        """Read packed tensors for ``name`` using this open handle."""
        return self._artifact.load_packed_from_handle(self, name, verify_digest=verify_digest)

    def load_overlays(self, name: str, *, verify_digest: bool = True) -> tuple[torch.Tensor, ...]:
        """Read stored overlay blocks for ``name`` using this open handle."""
        return self._artifact.load_overlays_from_handle(self, name, verify_digest=verify_digest)

    def read_tensor(
        self,
        key: str,
        *,
        expected_dtype: torch.dtype | None = None,
        expected_shape: tuple[int, ...] | None = None,
        expected_digest: str | None = None,
    ) -> torch.Tensor:
        """Read one raw tensor by safetensors ``key`` from the open file descriptor."""
        self._check_open()
        assert self._wfd is not None
        assert self._header is not None
        info = self._header.get(key)
        if info is None:
            raise CheckpointError(
                f"{WEIGHTS_FILE}: missing tensor {key!r}",
                code="checkpoint.invalid",
                path=key,
            )
        if expected_dtype is not None and info.dtype != expected_dtype:
            raise CheckpointError(
                f"{WEIGHTS_FILE}: {key!r} has dtype {dtype_name(info.dtype)}, "
                f"expected {dtype_name(expected_dtype)}",
                code="checkpoint.invalid",
                path=key,
            )
        if expected_shape is not None and info.shape != expected_shape:
            raise CheckpointError(
                f"{WEIGHTS_FILE}: {key!r} has shape {info.shape}, expected {expected_shape}",
                code="checkpoint.invalid",
                path=key,
            )
        t = _read_tensor_from_fd(self._wfd, info, f"{WEIGHTS_FILE}[{key!r}]")
        if expected_digest is not None:
            got = digest(t)
            if not hmac.compare_digest(got, expected_digest):
                raise CheckpointError(
                    f"{WEIGHTS_FILE}: {key!r} hashes to {got}, manifest expects {expected_digest}",
                    code="checkpoint.invalid",
                    path=key,
                )
        return t

    def close(self) -> None:
        """Close the open file descriptors. Idempotent."""
        if self._closed:
            return
        self._closed = True
        wfd, self._wfd = self._wfd, None
        dir_fd, self._dir_fd = self._dir_fd, None
        self._header = None
        if wfd is not None:
            with contextlib.suppress(OSError):
                os.close(wfd)
        if dir_fd is not None:
            with contextlib.suppress(OSError):
                os.close(dir_fd)

    def __enter__(self) -> ArtifactWeightsHandle:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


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


def _parse_allow_extra_files(allow_extra_files: object) -> frozenset[str]:
    if isinstance(allow_extra_files, (str, bytes, bytearray)) or not isinstance(
        allow_extra_files, Sequence
    ):
        raise CheckpointError(
            "allow_extra_files must be a sequence of plain filenames, "
            f"got {type(allow_extra_files).__name__}",
            code="checkpoint.invalid",
            path="allow_extra_files",
        )
    out: set[str] = set()
    for i, raw in enumerate(allow_extra_files):
        if (
            type(raw) is not str
            or not raw
            or "\x00" in raw
            or "/" in raw
            or "\\" in raw
            or raw in (".", "..")
        ):
            raise CheckpointError(
                f"allow_extra_files[{i}] must be a plain filename without path separators, "
                f"got {raw!r}",
                code="checkpoint.invalid",
                path="allow_extra_files",
            )
        out.add(raw)
    return frozenset(out)


def _verify_manifest_format_in_dir(
    dir_fd: int,
    manifest_name: str,
    expected_format: str,
    dest_path: Path,
) -> None:
    """Verify ``manifest_name`` inside ``dir_fd`` is a regular JSON file with expected format."""
    try:
        mfd = os.open(manifest_name, _READ_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _comp_err(
                f"existing destination {dest_path / manifest_name} is a symlink; "
                "refusing to overwrite",
                code="compress.unsafe_path",
                path=str(dest_path),
            ) from None
        raise _comp_err(
            f"cannot inspect {dest_path / manifest_name}: {exc}; refusing to overwrite",
            code="compress.exists",
            path=str(dest_path),
        ) from None
    try:
        st = os.fstat(mfd)
        if not stat.S_ISREG(st.st_mode):
            os.close(mfd)
            raise _comp_err(
                f"existing destination {dest_path / manifest_name} is not a regular file; "
                "refusing to overwrite",
                code="compress.exists",
                path=str(dest_path),
            )
    except ArahError:
        raise
    except OSError as exc:
        os.close(mfd)
        raise _comp_err(
            f"cannot stat {dest_path / manifest_name}: {exc}; refusing to overwrite",
            code="compress.exists",
            path=str(dest_path),
        ) from None
    try:
        raw = _read_fd_exact(mfd, MANIFEST_MAX_BYTES, manifest_name)
    except CheckpointError as exc:
        raise _comp_err(
            f"existing destination {dest_path / manifest_name} is unreadable ({exc}); "
            "refusing to overwrite",
            code="compress.exists",
            path=str(dest_path),
        ) from None
    try:
        parsed = canonical_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, CanonicalFormError, CanonicalTypeError, RecursionError, ValueError):
        raise _comp_err(
            f"existing destination {dest_path / manifest_name} is not a valid arah manifest; "
            "refusing to overwrite",
            code="compress.exists",
            path=str(dest_path),
        ) from None
    if not isinstance(parsed, dict) or parsed.get("format") != expected_format:
        raise _comp_err(
            f"destination {dest_path} {manifest_name} does not declare "
            f"format={expected_format!r}; refusing to overwrite",
            code="compress.exists",
            path=str(dest_path),
        )


def _check_existing_artifact_dir(
    parent_fd: int,
    target_name: str,
    dest_path: Path,
    *,
    overwrite: bool,
    expected_entries: frozenset[str],
    expected_manifest_file: str,
    expected_format: str,
    allow_subdir: str | None = None,
) -> bool:
    """Validate an existing destination path before publish.

    Returns ``True`` iff an existing valid artifact directory exists and ``overwrite=True``.
    Always refuses symlinks, non-matching directories, manifests with wrong ``format``, and
    composite ``components/`` subtrees containing non-artifact entries or symlinks.
    """
    try:
        st = os.stat(target_name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise _comp_err(f"cannot inspect {dest_path}: {exc}", path=str(dest_path)) from None
    if stat.S_ISLNK(st.st_mode):
        raise _comp_err(
            f"destination {dest_path} is a symbolic link (refused)",
            code="compress.unsafe_path",
            path=str(dest_path),
            hint="choose a new directory path; arah never follows or replaces symlinks",
        )
    if not overwrite:
        raise _comp_err(
            f"destination {dest_path} already exists; pass overwrite=True to replace it",
            code="compress.exists",
            path=str(dest_path),
            hint="remove the existing path, pass overwrite=True, or choose a new destination",
        )
    if not stat.S_ISDIR(st.st_mode):
        raise _comp_err(
            f"destination {dest_path} exists and is not a directory; refusing to overwrite",
            code="compress.exists",
            path=str(dest_path),
        )
    try:
        existing_fd = os.open(target_name, _DIR_NOFOLLOW_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _comp_err(
                f"destination {dest_path} is a symbolic link (refused)",
                code="compress.unsafe_path",
                path=str(dest_path),
            ) from None
        raise _comp_err(
            f"cannot open existing directory {dest_path}: {exc}", path=str(dest_path)
        ) from None
    try:
        with os.scandir(existing_fd) as it:
            found = [
                (
                    e.name,
                    e.is_symlink(),
                    e.is_file(follow_symlinks=False),
                    e.is_dir(follow_symlinks=False),
                )
                for e in it
            ]
        found_names = {e[0] for e in found}
        if found_names != expected_entries:
            raise _comp_err(
                f"destination {dest_path} is not a recognized arah artifact directory "
                f"(expected {sorted(expected_entries)}, found {sorted(found_names)}); "
                "refusing to overwrite",
                code="compress.exists",
                path=str(dest_path),
            )
        for ename, is_link, is_reg, is_dir in found:
            if is_link:
                raise _comp_err(
                    f"existing destination {dest_path / ename} is a symlink; refusing to overwrite",
                    code="compress.unsafe_path",
                    path=str(dest_path),
                )
            if allow_subdir is not None and ename == allow_subdir:
                if not is_dir:
                    raise _comp_err(
                        f"existing destination {dest_path / ename} is not a directory; "
                        "refusing to overwrite",
                        code="compress.exists",
                        path=str(dest_path),
                    )
            elif not is_reg:
                raise _comp_err(
                    f"existing destination {dest_path / ename} is not a regular file; "
                    "refusing to overwrite",
                    code="compress.exists",
                    path=str(dest_path),
                )

        _verify_manifest_format_in_dir(
            existing_fd, expected_manifest_file, expected_format, dest_path
        )

        if allow_subdir == COMPOSITE_COMPONENTS_DIR:
            try:
                comps_fd = os.open(
                    COMPOSITE_COMPONENTS_DIR, _DIR_NOFOLLOW_FLAGS, dir_fd=existing_fd
                )
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise _comp_err(
                        f"existing destination {dest_path / COMPOSITE_COMPONENTS_DIR} is a "
                        "symlink; refusing to overwrite",
                        code="compress.unsafe_path",
                        path=str(dest_path),
                    ) from None
                raise _comp_err(
                    f"cannot inspect {dest_path / COMPOSITE_COMPONENTS_DIR}: {exc}; "
                    "refusing to overwrite",
                    code="compress.exists",
                    path=str(dest_path),
                ) from None
            try:
                with os.scandir(comps_fd) as it:
                    comp_entries = [
                        (e.name, e.is_symlink(), e.is_dir(follow_symlinks=False)) for e in it
                    ]
                if len(comp_entries) < 2:
                    raise _comp_err(
                        f"existing composite {dest_path / COMPOSITE_COMPONENTS_DIR} has fewer "
                        "than 2 component directories; refusing to overwrite",
                        code="compress.exists",
                        path=str(dest_path),
                    )
                sub_expected = frozenset({MANIFEST_FILE, WEIGHTS_FILE})
                for cname, c_link, c_dir in comp_entries:
                    c_path = dest_path / COMPOSITE_COMPONENTS_DIR / cname
                    if c_link:
                        raise _comp_err(
                            f"existing composite component {c_path} is a symlink; "
                            "refusing to overwrite",
                            code="compress.unsafe_path",
                            path=str(dest_path),
                        )
                    if not c_dir:
                        raise _comp_err(
                            f"existing composite entry {c_path} is not a directory; "
                            "refusing to overwrite",
                            code="compress.exists",
                            path=str(dest_path),
                        )
                    try:
                        sub_fd = os.open(cname, _DIR_NOFOLLOW_FLAGS, dir_fd=comps_fd)
                    except OSError as exc:
                        if exc.errno == errno.ELOOP:
                            raise _comp_err(
                                f"existing composite component {c_path} is a symlink; "
                                "refusing to overwrite",
                                code="compress.unsafe_path",
                                path=str(dest_path),
                            ) from None
                        raise _comp_err(
                            f"cannot inspect composite component {c_path}: {exc}; "
                            "refusing to overwrite",
                            code="compress.exists",
                            path=str(dest_path),
                        ) from None
                    try:
                        with os.scandir(sub_fd) as sub_it:
                            sub_found = [
                                (se.name, se.is_symlink(), se.is_file(follow_symlinks=False))
                                for se in sub_it
                            ]
                        sub_names = {se[0] for se in sub_found}
                        if sub_names != sub_expected:
                            raise _comp_err(
                                f"existing composite component {c_path} is not a recognized "
                                f"compiled artifact directory (found {sorted(sub_names)}); "
                                "refusing to overwrite",
                                code="compress.exists",
                                path=str(dest_path),
                            )
                        for sname, s_link, s_reg in sub_found:
                            if s_link:
                                raise _comp_err(
                                    f"existing composite file {c_path / sname} is a symlink; "
                                    "refusing to overwrite",
                                    code="compress.unsafe_path",
                                    path=str(dest_path),
                                )
                            if not s_reg:
                                raise _comp_err(
                                    f"existing composite file {c_path / sname} is not a regular "
                                    "file; refusing to overwrite",
                                    code="compress.exists",
                                    path=str(dest_path),
                                )
                        _verify_manifest_format_in_dir(sub_fd, MANIFEST_FILE, FORMAT, c_path)
                    finally:
                        os.close(sub_fd)
            finally:
                os.close(comps_fd)
    finally:
        os.close(existing_fd)
    return True


def _publish_staged_dir(
    parent_fd: int,
    parent: Path,
    tmp_name: str,
    target_name: str,
    dest_path: Path,
    *,
    overwrite: bool,
    expected_entries: frozenset[str],
    expected_manifest_file: str,
    expected_format: str,
    allow_subdir: str | None = None,
) -> None:
    """Atomically publish staged ``tmp_name`` onto ``target_name`` inside ``parent_fd``."""
    if not overwrite:
        claimed = False
        try:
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
            os.fsync(parent_fd)
        except BaseException:
            if claimed:
                with contextlib.suppress(OSError):
                    os.rmdir(target_name, dir_fd=parent_fd)
            raise
        return

    exists = _check_existing_artifact_dir(
        parent_fd,
        target_name,
        dest_path,
        overwrite=True,
        expected_entries=expected_entries,
        expected_manifest_file=expected_manifest_file,
        expected_format=expected_format,
        allow_subdir=allow_subdir,
    )
    if not exists:
        claimed = False
        try:
            try:
                os.mkdir(target_name, 0o755, dir_fd=parent_fd)
            except FileExistsError:
                exists = _check_existing_artifact_dir(
                    parent_fd,
                    target_name,
                    dest_path,
                    overwrite=True,
                    expected_entries=expected_entries,
                    expected_manifest_file=expected_manifest_file,
                    expected_format=expected_format,
                    allow_subdir=allow_subdir,
                )
            else:
                claimed = True
                os.replace(tmp_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
                claimed = False
                os.fsync(parent_fd)
                return
        except BaseException:
            if claimed:
                with contextlib.suppress(OSError):
                    os.rmdir(target_name, dir_fd=parent_fd)
            raise

    aside_name = f".{target_name}.arah-compiled-old-{secrets.token_hex(8)}"
    aside_path = parent / aside_name
    moved_aside = False
    try:
        os.rename(target_name, aside_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        moved_aside = True
        os.rename(tmp_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        os.fsync(parent_fd)
    except BaseException:
        if moved_aside:
            with contextlib.suppress(OSError):
                os.rename(aside_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        raise
    shutil.rmtree(aside_path, ignore_errors=True)


def write_compiled(
    plan: CompressionPlan,
    cert: PartitionCertificate,
    dest_dir: str | os.PathLike[str],
    *,
    packed: Mapping[str, PackedTensors] | None = None,
    store: Store | None = None,
    overwrite: bool = False,
) -> CompiledArtifact:
    """Write a compiled donor artifact atomically into a directory ``dest_dir``.

    Refuses existing paths (unless ``overwrite=True`` and ``dest_dir`` is an existing compiled
    artifact directory) and always refuses symlinks. Streams packed tensors, evaluated overlay
    blocks, and embedded module tensors via :func:`arah._io.write_safetensors`, verifies the
    file SHA-256 through a ``dir_fd`` opener, writes canonical ``manifest.json``
    (``format = "arah-compiled-v1"``), fsyncs, and publishes the directory atomically.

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
    if type(overwrite) is not bool:
        raise _comp_err(f"overwrite must be a bool, got {overwrite!r}", path="overwrite")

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
    any_ov_uc = any(
        ov.construction.contains_user_code
        for name in plan.active_names
        for ov in plan.overlays_for(name)
    )

    try:
        _check_existing_artifact_dir(
            parent_fd,
            target_name,
            dest_path,
            overwrite=overwrite,
            expected_entries=frozenset({MANIFEST_FILE, WEIGHTS_FILE}),
            expected_manifest_file=MANIFEST_FILE,
            expected_format=FORMAT,
        )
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

        _publish_staged_dir(
            parent_fd,
            parent,
            tmp_name,
            target_name,
            dest_path,
            overwrite=overwrite,
            expected_entries=frozenset({MANIFEST_FILE, WEIGHTS_FILE}),
            expected_manifest_file=MANIFEST_FILE,
            expected_format=FORMAT,
        )
        tmp_created = False
    except BaseException as exc:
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
    allow_extra_files: Sequence[str] = (),
) -> CompiledArtifact:
    """Read and verify a compiled donor artifact directory written by :func:`write_compiled`.

    * ``verify="header"`` validates ``manifest.json``, the :class:`PartitionCertificate`,
      and the ``weights.safetensors`` header (exact keys, dtypes, shapes, bounds) without
      reading tensor payloads.
    * ``verify="full"`` (default) additionally verifies the full ``weights.safetensors``
      SHA-256, verifies every packed tensor blob's digest against the manifest, and rebuilds
      every embedded :class:`~arah.Module` recipe bit-for-bit against its stored tensor.
    * ``allow_extra_files`` optionally names plain sidecar filenames (e.g. ``config.json`` or
      ``tokenizer.json``) permitted alongside ``manifest.json`` and ``weights.safetensors``.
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
    allowed_extra = _parse_allow_extra_files(allow_extra_files)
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

        required = {MANIFEST_FILE, WEIGHTS_FILE}
        found_set = {e[0] for e in entries}
        missing = sorted(required - found_set)
        extra = sorted(found_set - required - allowed_extra)
        if missing or extra:
            raise CheckpointError(
                f"{dest_path} must hold exactly {MANIFEST_FILE} and {WEIGHTS_FILE}; "
                f"missing {missing}, unexpected {extra}",
                code="checkpoint.invalid",
                path=str(dest_path),
            )
        for ename, is_link, is_reg in entries:
            if ename not in required:
                continue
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


# --------------------------------------------------------------------------------------
# export_plain_safetensors


def _resolve_canonical_for_export(artifact: CompiledArtifact, name: str) -> str:
    cur = name
    seen: set[str] = {cur}
    while True:
        fmt = artifact.certificate.per_tensor[cur].format
        if not isinstance(fmt, AliasOf):
            return cur
        nxt = fmt.name
        if nxt in seen or nxt not in artifact.certificate.per_tensor:
            raise _comp_err(
                f"invalid AliasOf chain from {name!r} to {nxt!r}",
                code="compress.export_unsupported",
                path=name,
            )
        seen.add(nxt)
        cur = nxt


def export_plain_safetensors(
    artifact: CompiledArtifact,
    out_path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> Path:
    """Export a ``Keep``/``Cast``-only :class:`CompiledArtifact` to a plain ``.safetensors`` file.

    Refuses artifacts containing quantized (``Int8Channel``, ``Int8Group``, ``Int4Group``),
    ``LowRank``, or ``Drop`` tensors (``code="compress.export_unsupported"``). Uses
    :meth:`CompiledArtifact.open_weights` to stream tensors without re-parsing the header per
    tensor, writes to a sibling temporary file, fsyncs, and publishes atomically without
    following symlinks.
    """
    if sys.byteorder != "little":
        raise UnsupportedPlatformError(
            f"arah compiled artifacts require a little-endian host; got {sys.byteorder}-endian"
        )
    if not isinstance(artifact, CompiledArtifact):
        raise _comp_err(
            f"export_plain_safetensors() requires a CompiledArtifact, got {type(artifact).__name__}"
        )
    if artifact.path is None:
        raise _comp_err("CompiledArtifact has no directory path on disk")
    if type(overwrite) is not bool:
        raise _comp_err(f"overwrite must be a bool, got {overwrite!r}", path="overwrite")

    dest_file = _parse_dest_dir(out_path, for_read=False)
    parent = dest_file.parent
    target_name = dest_file.name

    # Validate every tensor format before touching the filesystem.
    canon_of: dict[str, str] = {}
    for name in sorted(artifact.certificate.per_tensor):
        canon = _resolve_canonical_for_export(artifact, name)
        canon_fmt = artifact.certificate.per_tensor[canon].format
        if not isinstance(canon_fmt, (Keep, Cast)):
            raise _comp_err(
                f"export_plain_safetensors() supports only Keep/Cast (and AliasOf) tensors; "
                f"tensor {name!r} uses {canon_fmt.kind!r}",
                code="compress.export_unsupported",
                path=name,
                hint="export_plain_safetensors() is for Keep/Cast-only artifacts; use "
                "load_compiled() for quantized, low-rank, or dropped artifacts",
            )
        canon_of[name] = canon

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

    tmp_name = f".{target_name}.arah-export-tmp-{secrets.token_hex(8)}"
    tmp_path = parent / tmp_name
    tmp_created = False

    try:
        try:
            st = os.stat(target_name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            st = None
        if st is not None:
            if stat.S_ISLNK(st.st_mode):
                raise _comp_err(
                    f"destination {dest_file} is a symbolic link (refused)",
                    code="compress.unsafe_path",
                    path=str(dest_file),
                )
            if not overwrite:
                raise _comp_err(
                    f"destination {dest_file} already exists; pass overwrite=True to replace it",
                    code="compress.exists",
                    path=str(dest_file),
                )
            if not stat.S_ISREG(st.st_mode):
                raise _comp_err(
                    f"destination {dest_file} exists and is not a regular file",
                    code="compress.exists",
                    path=str(dest_file),
                )

        from arah.compress.runtime import _apply_overlays_full_f64, _parse_overlay_specs

        with artifact.open_weights() as handle:
            entries: list[_io.Entry] = []
            tensor_meta: dict[str, _io.TensorMeta] = {}
            cached_canon: list[tuple[str, torch.Tensor, str]] = []

            def _effective_tensor(canon_name: str) -> tuple[torch.Tensor, str]:
                if cached_canon and cached_canon[0][0] == canon_name:
                    return cached_canon[0][1], cached_canon[0][2]
                cached_canon.clear()
                c_entry = artifact.certificate.per_tensor[canon_name]
                c_fmt = c_entry.format
                assert isinstance(c_fmt, (Keep, Cast))
                pt = artifact.load_packed_from_handle(handle, canon_name, verify_digest=True)
                t = pt._borrow("weight").clone()
                if c_entry.overlays_count > 0:
                    ov_specs = _parse_overlay_specs(artifact.overlays[canon_name])
                    ov_blocks = artifact.load_overlays_from_handle(
                        handle, canon_name, verify_digest=True
                    )
                    with exact_fp(user_code=False):
                        base = (
                            _apply_compute_dtype(
                                t.to(torch.float64), c_fmt.compute_dtype, return_f64=False
                            )
                            if c_fmt.compute_dtype is not None
                            else t
                        )
                        buf_f64 = _apply_overlays_full_f64(base, ov_specs, ov_blocks)
                        if c_fmt.compute_dtype is not None:
                            t = _apply_compute_dtype(buf_f64, c_fmt.compute_dtype, return_f64=False)
                        else:
                            t = buf_f64
                elif c_fmt.compute_dtype is not None and t.dtype.is_floating_point:
                    want_cd = dtype_from_name(c_fmt.compute_dtype)
                    if t.dtype != want_cd:
                        with exact_fp(user_code=False):
                            t = _apply_compute_dtype(
                                t.to(torch.float64), c_fmt.compute_dtype, return_f64=False
                            )
                dg = digest(t)
                cached_canon.append((canon_name, t, dg))
                return t, dg

            for name in sorted(artifact.certificate.per_tensor):
                canon_name = canon_of[name]
                c_entry = artifact.certificate.per_tensor[canon_name]
                c_fmt = c_entry.format
                assert isinstance(c_fmt, (Keep, Cast))
                bm = artifact.packed_tensors[canon_name]["weight"]
                bm_dt = dtype_from_name(bm.dtype)
                if c_entry.overlays_count == 0 and (
                    c_fmt.compute_dtype is None
                    or not bm_dt.is_floating_point
                    or c_fmt.compute_dtype == bm.dtype
                ):

                    def _read_direct(cn: str = canon_name) -> torch.Tensor:
                        t, _ = _effective_tensor(cn)
                        return t

                    entries.append((name, _read_direct, bm.digest))
                    tensor_meta[name] = (bm_dt, bm.shape)
                else:
                    t_eff, dg_eff = _effective_tensor(canon_name)
                    entries.append((name, functools.partial(_identity, t_eff), dg_eff))
                    tensor_meta[name] = (t_eff.dtype, tuple(t_eff.shape))

            for prefix, mod_spec in sorted(artifact.embedded_modules.items()):
                for param_name, schema in sorted(mod_spec.parameter_schema.items()):
                    tm = mod_spec.tensors[param_name]
                    want_dt = dtype_from_name(schema["dtype"])
                    want_sh = tuple(schema["shape"])

                    def _read_emb(
                        k: str = tm.key,
                        dt: torch.dtype = want_dt,
                        sh: tuple[int, ...] = want_sh,
                        dg: str = tm.digest,
                    ) -> torch.Tensor:
                        return handle.read_tensor(
                            k, expected_dtype=dt, expected_shape=sh, expected_digest=dg
                        )

                    for slot in (
                        f"{prefix}.{param_name}",
                        *(f"{prefix}.{a}" for a in schema["aliases"]),
                    ):
                        entries.append((slot, _read_emb, tm.digest))
                        tensor_meta[slot] = (want_dt, want_sh)

            opener = _dir_opener(parent_fd)
            tmp_created = True
            _io.write_safetensors(
                tmp_path,
                entries,
                fail=_fail_artifact,
                opener=opener,
                meta=tensor_meta,
            )
            cached_canon.clear()

        if not overwrite:
            try:
                os.link(tmp_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            except FileExistsError:
                raise _comp_err(
                    f"destination {dest_file} already exists; pass overwrite=True to replace it",
                    code="compress.exists",
                    path=str(dest_file),
                ) from None
            os.unlink(tmp_name, dir_fd=parent_fd)
            tmp_created = False
        else:
            try:
                st_now = os.stat(target_name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                st_now = None
            if st_now is not None:
                if stat.S_ISLNK(st_now.st_mode):
                    raise _comp_err(
                        f"destination {dest_file} became a symbolic link (refused)",
                        code="compress.unsafe_path",
                        path=str(dest_file),
                    )
                if not stat.S_ISREG(st_now.st_mode):
                    raise _comp_err(
                        f"destination {dest_file} exists and is not a regular file",
                        code="compress.exists",
                        path=str(dest_file),
                    )
            os.replace(tmp_name, target_name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
            tmp_created = False
        os.fsync(parent_fd)
        return dest_file
    except BaseException as exc:
        if tmp_created:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=parent_fd)
        if isinstance(exc, OSError) and not isinstance(exc, ArahError):
            raise _comp_err(f"cannot export safetensors to {dest_file}: {exc}") from exc
        raise
    finally:
        os.close(parent_fd)


# --------------------------------------------------------------------------------------
# CompositeCompiledArtifact (multi-donor certified composite artifacts)


_COMPONENT_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_COMPOSITE_COMP_KEYS = frozenset(
    {
        "subdir",
        "donor_digest",
        "manifest_digest",
        "weights_sha256",
        "donor_total_params",
        "accounted_params",
        "partition_exact",
    }
)
_COMPOSITE_MANIFEST_KEYS = frozenset(
    {
        "format",
        "arah_version",
        "component_count",
        "components",
        "donor_digests",
        "total_donor_params",
        "accounted_params",
        "partition_exact",
        "environment",
    }
)


def _check_component_name(name: object, where: str) -> str:
    if (
        type(name) is not str
        or not _COMPONENT_NAME_RE.fullmatch(name)
        or ".." in name
        or name in (".", "..", COMPOSITE_MANIFEST_FILE, COMPOSITE_COMPONENTS_DIR)
    ):
        raise _fail_artifact(
            where,
            f"component name must match [A-Za-z0-9_][A-Za-z0-9_.-]* without '..', got {name!r}",
        )
    return name


@dataclass(frozen=True, slots=True)
class CompositeComponentMeta:
    """Verified root-manifest metadata for one sub-artifact in a composite artifact."""

    name: str
    subdir: str
    donor_digest: str
    manifest_digest: str
    weights_sha256: str
    donor_total_params: int
    accounted_params: int
    partition_exact: bool

    def __post_init__(self) -> None:
        _check_component_name(self.name, "composite.component.name")
        want_subdir = f"{COMPOSITE_COMPONENTS_DIR}/{self.name}"
        if type(self.subdir) is not str or self.subdir != want_subdir:
            raise _fail_artifact(
                f"components[{self.name!r}].subdir",
                f"expected {want_subdir!r}, got {self.subdir!r}",
            )
        _check_hex64(self.donor_digest, f"components[{self.name!r}].donor_digest")
        _check_hex64(self.manifest_digest, f"components[{self.name!r}].manifest_digest")
        _check_hex64(self.weights_sha256, f"components[{self.name!r}].weights_sha256")
        if type(self.donor_total_params) is not int or self.donor_total_params < 0:
            raise _fail_artifact(
                f"components[{self.name!r}].donor_total_params",
                f"must be a non-negative int, got {self.donor_total_params!r}",
            )
        if type(self.accounted_params) is not int or self.accounted_params < 0:
            raise _fail_artifact(
                f"components[{self.name!r}].accounted_params",
                f"must be a non-negative int, got {self.accounted_params!r}",
            )
        if type(self.partition_exact) is not bool or not self.partition_exact:
            raise _fail_artifact(
                f"components[{self.name!r}].partition_exact",
                "composite sub-artifact must have partition_exact=True",
            )
        if self.donor_total_params != self.accounted_params:
            raise _fail_artifact(
                f"components[{self.name!r}].accounted_params",
                f"accounted_params ({self.accounted_params}) != donor_total_params "
                f"({self.donor_total_params})",
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "subdir": self.subdir,
            "donor_digest": self.donor_digest,
            "manifest_digest": self.manifest_digest,
            "weights_sha256": self.weights_sha256,
            "donor_total_params": self.donor_total_params,
            "accounted_params": self.accounted_params,
            "partition_exact": self.partition_exact,
        }

    @classmethod
    def from_json(cls, name: str, d: object) -> CompositeComponentMeta:
        where = f"components[{name!r}]"
        m = _io.exact(d, _COMPOSITE_COMP_KEYS, where, _fail_artifact)
        return cls(
            name=name,
            subdir=m["subdir"],
            donor_digest=m["donor_digest"],
            manifest_digest=m["manifest_digest"],
            weights_sha256=m["weights_sha256"],
            donor_total_params=m["donor_total_params"],
            accounted_params=m["accounted_params"],
            partition_exact=m["partition_exact"],
        )


@dataclass(frozen=True, slots=True)
class CompositeCompiledArtifact:
    """Bundled multi-donor certified artifact containing ``M >= 2`` verified sub-artifacts."""

    path: Path | None
    format: str
    arah_version: str
    components: Mapping[str, CompiledArtifact]
    component_meta: Mapping[str, CompositeComponentMeta]
    donor_digests: tuple[str, ...]
    total_donor_params: int
    accounted_params: int
    partition_exact: bool
    environment: Mapping[str, str]
    verified: Literal["full", "header"] = "full"

    def __post_init__(self) -> None:
        if self.path is not None and not isinstance(self.path, Path):
            raise _fail_artifact("path", f"must be Path or None, got {type(self.path).__name__}")
        if type(self.format) is not str or self.format != COMPOSITE_FORMAT:
            raise _fail_artifact("format", f"must be {COMPOSITE_FORMAT!r}, got {self.format!r}")
        if type(self.arah_version) is not str or not _VERSION_RE.fullmatch(self.arah_version):
            raise _fail_artifact("arah_version", f"invalid version string {self.arah_version!r}")
        if not isinstance(self.components, Mapping) or len(self.components) < 2:
            raise _fail_artifact(
                "components",
                "CompositeCompiledArtifact requires at least 2 certified sub-artifacts",
            )
        if not isinstance(self.component_meta, Mapping) or set(self.component_meta) != set(
            self.components
        ):
            raise _fail_artifact(
                "component_meta",
                "component_meta keys must match components exactly",
            )
        clean_comps: dict[str, CompiledArtifact] = {}
        clean_meta: dict[str, CompositeComponentMeta] = {}
        observed_donors: set[str] = set()
        sum_donor = 0
        sum_acc = 0
        for cname in sorted(self.components):
            _check_component_name(cname, "components")
            art = self.components[cname]
            meta = self.component_meta[cname]
            if not isinstance(art, CompiledArtifact):
                raise _fail_artifact(
                    f"components[{cname!r}]",
                    f"must be CompiledArtifact, got {type(art).__name__}",
                )
            if not isinstance(meta, CompositeComponentMeta):
                raise _fail_artifact(
                    f"component_meta[{cname!r}]",
                    f"must be CompositeComponentMeta, got {type(meta).__name__}",
                )
            if meta.name != cname:
                raise _fail_artifact(
                    f"component_meta[{cname!r}]",
                    f"meta.name {meta.name!r} disagrees with key {cname!r}",
                )
            art_donor = art.compile_record["donor_digest"]
            if not hmac.compare_digest(meta.donor_digest, art_donor):
                raise _fail_artifact(
                    f"components[{cname!r}].donor_digest",
                    "disagrees with sub-artifact compile_record.donor_digest",
                )
            if not hmac.compare_digest(meta.manifest_digest, art.manifest_digest):
                raise _fail_artifact(
                    f"components[{cname!r}].manifest_digest",
                    "disagrees with sub-artifact manifest_digest",
                )
            if not hmac.compare_digest(meta.weights_sha256, art.weights_sha256):
                raise _fail_artifact(
                    f"components[{cname!r}].weights_sha256",
                    "disagrees with sub-artifact weights_sha256",
                )
            if (
                meta.donor_total_params != art.certificate.donor_total_params
                or meta.accounted_params != art.certificate.accounted_params
                or not art.certificate.partition_exact
            ):
                raise _fail_artifact(
                    f"components[{cname!r}]",
                    "parameter accounting disagrees with sub-artifact PartitionCertificate",
                )
            observed_donors.add(art_donor)
            sum_donor += art.certificate.donor_total_params
            sum_acc += art.certificate.accounted_params
            clean_comps[cname] = art
            clean_meta[cname] = meta

        want_donors = tuple(sorted(observed_donors))
        if type(self.donor_digests) is not tuple or self.donor_digests != want_donors:
            raise _fail_artifact(
                "donor_digests",
                "must equal sorted unique donor digests across all components",
            )
        if type(self.total_donor_params) is not int or self.total_donor_params != sum_donor:
            raise _fail_artifact(
                "total_donor_params",
                f"expected aggregate {sum_donor}, got {self.total_donor_params!r}",
            )
        if type(self.accounted_params) is not int or self.accounted_params != sum_acc:
            raise _fail_artifact(
                "accounted_params",
                f"expected aggregate {sum_acc}, got {self.accounted_params!r}",
            )
        if (
            type(self.partition_exact) is not bool
            or not self.partition_exact
            or self.accounted_params != self.total_donor_params
        ):
            raise _fail_artifact(
                "partition_exact",
                "composite artifact must satisfy exact aggregate partition accounting",
            )
        env_raw = (
            dict(self.environment) if isinstance(self.environment, Mapping) else self.environment
        )
        env = _io.exact(env_raw, _ENV_KEYS, "environment", _fail_artifact)
        for k, v in env.items():
            if type(v) is not str:
                raise _fail_artifact(f"environment.{k}", f"must be str, got {type(v).__name__}")
        if self.verified not in ("full", "header"):
            raise _fail_artifact("verified", f"must be 'full' or 'header', got {self.verified!r}")

        object.__setattr__(self, "components", MappingProxyType(clean_comps))
        object.__setattr__(self, "component_meta", MappingProxyType(clean_meta))
        object.__setattr__(self, "environment", MappingProxyType(dict(env)))
        try:
            canonical_dumps(self.manifest_to_json())
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise _fail_artifact("composite_manifest", f"not canonical-JSON-able: {exc}") from None

    def manifest_to_json(self) -> dict[str, Any]:
        """Serialize the root composite manifest to canonical-JSON-compatible data."""
        return {
            "format": self.format,
            "arah_version": self.arah_version,
            "component_count": len(self.component_meta),
            "components": {k: v.to_json() for k, v in self.component_meta.items()},
            "donor_digests": list(self.donor_digests),
            "total_donor_params": self.total_donor_params,
            "accounted_params": self.accounted_params,
            "partition_exact": self.partition_exact,
            "environment": dict(self.environment),
        }

    @property
    def composite_digest(self) -> str:
        """Unified canonical SHA-256 digest covering the root manifest and all sub-artifacts."""
        return canonical_digest(self.manifest_to_json())

    @property
    def digest(self) -> str:
        """Alias for :attr:`composite_digest`."""
        return self.composite_digest


def _copy_verified_subartifact(src: CompiledArtifact, dst_dir: Path) -> CompiledArtifact:
    """Safely copy an already-written :class:`CompiledArtifact` into ``dst_dir`` via dir_fd."""
    if src.path is None:
        raise _comp_err(
            "CompiledArtifact component has no directory path on disk; write it first or pass "
            "(plan, cert)",
            code="compress.composite",
        )
    # Re-verify source before copying so corrupted sub-artifacts cannot enter a composite.
    verified_src = read_compiled(src.path, verify="full")
    if not hmac.compare_digest(verified_src.manifest_digest, src.manifest_digest):
        raise _comp_err(
            f"component artifact at {src.path} changed on disk before bundling",
            code="compress.composite",
            path=str(src.path),
        )
    os.mkdir(dst_dir, 0o755)
    src_fd = _open_artifact_dir_ro(src.path)
    dst_fd = os.open(dst_dir, _DIR_NOFOLLOW_FLAGS)
    try:
        opener = _dir_opener(dst_fd)
        # Copy weights.safetensors in bounded chunks and verify sha256.
        w_src = _open_reg_in_dir(src_fd, WEIGHTS_FILE, WEIGHTS_FILE)
        try:
            w_dst = opener(WEIGHTS_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            try:
                while True:
                    chunk = os.read(w_src, _io.HASH_BUFFER)
                    if not chunk:
                        break
                    mv = memoryview(chunk)
                    while mv:
                        written = os.write(w_dst, mv)
                        mv = mv[written:]
                os.fsync(w_dst)
            finally:
                os.close(w_dst)
        finally:
            os.close(w_src)
        copied_sha = _io.file_sha256(dst_dir / WEIGHTS_FILE, opener=_dir_read_opener(dst_fd))
        if not hmac.compare_digest(copied_sha, verified_src.weights_sha256):
            raise _comp_err(
                f"copied {WEIGHTS_FILE} sha256 mismatch for component at {src.path}",
                code="compress.composite",
            )
        manifest_bytes = canonical_dumps(verified_src.manifest_to_json()).encode("utf-8")
        _io.write_bytes(dst_dir / MANIFEST_FILE, manifest_bytes, opener=opener)
        os.fsync(dst_fd)
    finally:
        os.close(dst_fd)
        os.close(src_fd)
    return CompiledArtifact(
        path=dst_dir,
        format=verified_src.format,
        arah_version=verified_src.arah_version,
        certificate=verified_src.certificate,
        packed_tensors=verified_src.packed_tensors,
        overlays=verified_src.overlays,
        embedded_modules=verified_src.embedded_modules,
        compile_record=verified_src.compile_record,
        config_digest=verified_src.config_digest,
        weights_sha256=verified_src.weights_sha256,
        environment=verified_src.environment,
        verified="full",
    )


def write_composite(
    components: Mapping[str, CompiledArtifact | tuple[CompressionPlan, PartitionCertificate]],
    dest_dir: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    allow_shared_donor: bool = False,
) -> CompositeCompiledArtifact:
    """Bundle ``M >= 2`` certified sub-artifacts from distinct donors under one root manifest.

    Each entry in ``components`` maps a safe component name to either an already-written
    :class:`CompiledArtifact` or a ``(CompressionPlan, PartitionCertificate)`` pair. Publishes
    atomically into ``dest_dir`` holding ``composite_manifest.json`` and ``components/<name>/``.
    """
    if sys.byteorder != "little":
        raise UnsupportedPlatformError(
            f"arah composite artifacts require a little-endian host; got {sys.byteorder}-endian"
        )
    if not isinstance(components, Mapping) or len(components) < 2:
        raise _comp_err(
            "write_composite() requires a mapping of at least 2 certified components",
            code="compress.composite",
        )
    if type(overwrite) is not bool:
        raise _comp_err(f"overwrite must be a bool, got {overwrite!r}", path="overwrite")
    if type(allow_shared_donor) is not bool:
        raise _comp_err(
            f"allow_shared_donor must be a bool, got {allow_shared_donor!r}",
            path="allow_shared_donor",
        )

    dest_path = _parse_dest_dir(dest_dir, for_read=False)
    sorted_names = sorted(components)
    for cname in sorted_names:
        try:
            _check_component_name(cname, "components")
        except CheckpointError as exc:
            raise _comp_err(str(exc), code="compress.composite", path=str(cname)) from None
        val = components[cname]
        if isinstance(val, CompiledArtifact):
            if val.path is None:
                raise _comp_err(
                    f"component {cname!r} CompiledArtifact must be written to disk first",
                    code="compress.composite",
                    path=cname,
                )
        elif (
            isinstance(val, tuple)
            and len(val) == 2
            and isinstance(val[0], CompressionPlan)
            and isinstance(val[1], PartitionCertificate)
        ):
            _validate_cert_against_plan(val[0], val[1])
        else:
            raise _comp_err(
                f"components[{cname!r}] must be a CompiledArtifact or "
                "(CompressionPlan, PartitionCertificate) pair",
                code="compress.composite",
                path=cname,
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

    tmp_name = f".{target_name}.arah-composite-tmp-{secrets.token_hex(8)}"
    tmp_path = parent / tmp_name
    tmp_created = False

    try:
        _check_existing_artifact_dir(
            parent_fd,
            target_name,
            dest_path,
            overwrite=overwrite,
            expected_entries=frozenset({COMPOSITE_MANIFEST_FILE, COMPOSITE_COMPONENTS_DIR}),
            expected_manifest_file=COMPOSITE_MANIFEST_FILE,
            expected_format=COMPOSITE_FORMAT,
            allow_subdir=COMPOSITE_COMPONENTS_DIR,
        )
        os.mkdir(tmp_name, 0o755, dir_fd=parent_fd)
        tmp_created = True
        tmp_comps_dir = tmp_path / COMPOSITE_COMPONENTS_DIR
        os.mkdir(tmp_comps_dir, 0o755)

        written_comps: dict[str, CompiledArtifact] = {}
        comp_meta: dict[str, CompositeComponentMeta] = {}
        donor_digests_list: list[str] = []

        for cname in sorted_names:
            val = components[cname]
            stage_comp_dir = tmp_comps_dir / cname
            if isinstance(val, CompiledArtifact):
                staged = _copy_verified_subartifact(val, stage_comp_dir)
            else:
                plan, cert = val
                staged = write_compiled(plan, cert, stage_comp_dir)
            donor_dg = staged.compile_record["donor_digest"]
            donor_digests_list.append(donor_dg)
            final_comp_path = dest_path / COMPOSITE_COMPONENTS_DIR / cname
            rebound = CompiledArtifact(
                path=final_comp_path,
                format=staged.format,
                arah_version=staged.arah_version,
                certificate=staged.certificate,
                packed_tensors=staged.packed_tensors,
                overlays=staged.overlays,
                embedded_modules=staged.embedded_modules,
                compile_record=staged.compile_record,
                config_digest=staged.config_digest,
                weights_sha256=staged.weights_sha256,
                environment=staged.environment,
                verified="full",
            )
            written_comps[cname] = rebound
            comp_meta[cname] = CompositeComponentMeta(
                name=cname,
                subdir=f"{COMPOSITE_COMPONENTS_DIR}/{cname}",
                donor_digest=donor_dg,
                manifest_digest=rebound.manifest_digest,
                weights_sha256=rebound.weights_sha256,
                donor_total_params=rebound.certificate.donor_total_params,
                accounted_params=rebound.certificate.accounted_params,
                partition_exact=rebound.certificate.partition_exact,
            )

        if not allow_shared_donor and len(set(donor_digests_list)) != len(donor_digests_list):
            raise _comp_err(
                "write_composite() requires sub-artifacts from distinct donors "
                "(duplicate donor_digest detected); pass allow_shared_donor=True to override",
                code="compress.composite",
            )

        total_donor = sum(m.donor_total_params for m in comp_meta.values())
        total_acc = sum(m.accounted_params for m in comp_meta.values())
        composite = CompositeCompiledArtifact(
            path=dest_path,
            format=COMPOSITE_FORMAT,
            arah_version=arah.__version__,
            components=written_comps,
            component_meta=comp_meta,
            donor_digests=tuple(sorted(set(donor_digests_list))),
            total_donor_params=total_donor,
            accounted_params=total_acc,
            partition_exact=True,
            environment=_io.environment(),
            verified="full",
        )
        manifest_bytes = canonical_dumps(composite.manifest_to_json()).encode("utf-8")
        if len(manifest_bytes) > MANIFEST_MAX_BYTES:
            raise _comp_err(
                f"{COMPOSITE_MANIFEST_FILE} exceeds MANIFEST_MAX_BYTES={MANIFEST_MAX_BYTES}",
                code="compress.manifest_too_large",
            )

        tmp_fd = os.open(tmp_name, _DIR_NOFOLLOW_FLAGS, dir_fd=parent_fd)
        try:
            _io.write_bytes(
                tmp_path / COMPOSITE_MANIFEST_FILE,
                manifest_bytes,
                opener=_dir_opener(tmp_fd),
            )
            comps_fd = os.open(COMPOSITE_COMPONENTS_DIR, _DIR_NOFOLLOW_FLAGS, dir_fd=tmp_fd)
            try:
                os.fsync(comps_fd)
            finally:
                os.close(comps_fd)
            os.fsync(tmp_fd)
        finally:
            os.close(tmp_fd)

        _publish_staged_dir(
            parent_fd,
            parent,
            tmp_name,
            target_name,
            dest_path,
            overwrite=overwrite,
            expected_entries=frozenset({COMPOSITE_MANIFEST_FILE, COMPOSITE_COMPONENTS_DIR}),
            expected_manifest_file=COMPOSITE_MANIFEST_FILE,
            expected_format=COMPOSITE_FORMAT,
            allow_subdir=COMPOSITE_COMPONENTS_DIR,
        )
        tmp_created = False
        return composite
    except BaseException as exc:
        if tmp_created:
            shutil.rmtree(tmp_path, ignore_errors=True)
        if isinstance(exc, OSError) and not isinstance(exc, ArahError):
            raise _comp_err(f"cannot write composite artifact to {dest_path}: {exc}") from exc
        raise
    finally:
        os.close(parent_fd)


def read_composite(
    dest_dir: str | os.PathLike[str],
    *,
    verify: Literal["full", "header"] = "full",
    donors: DonorResolver | Mapping[str, Donor] | Sequence[Donor] | None = None,
    budget: EvalBudget | None = None,
    allow_extra_files: Sequence[str] = (),
) -> CompositeCompiledArtifact:
    """Read and verify a :class:`CompositeCompiledArtifact` written by :func:`write_composite`."""
    if sys.byteorder != "little":
        raise UnsupportedPlatformError(
            f"arah composite artifacts require a little-endian host; got {sys.byteorder}-endian"
        )
    if type(verify) is not str or verify not in ("full", "header"):
        raise CheckpointError(
            f"verify must be 'full' or 'header', got {verify!r}",
            code="checkpoint.invalid",
        )
    allowed_extra = _parse_allow_extra_files(allow_extra_files)
    dest_path = _parse_dest_dir(dest_dir, for_read=True)
    dir_fd = _open_artifact_dir_ro(dest_path)
    try:
        try:
            with os.scandir(dir_fd) as it:
                root_entries = [
                    (
                        e.name,
                        e.is_symlink(),
                        e.is_file(follow_symlinks=False),
                        e.is_dir(follow_symlinks=False),
                    )
                    for e in it
                ]
        except OSError as exc:
            raise CheckpointError(
                f"cannot list composite artifact directory {dest_path}: {exc}",
                code="checkpoint.invalid",
                path=str(dest_path),
            ) from None

        required = {COMPOSITE_MANIFEST_FILE, COMPOSITE_COMPONENTS_DIR}
        found_set = {e[0] for e in root_entries}
        missing = sorted(required - found_set)
        extra = sorted(found_set - required - allowed_extra)
        if missing or extra:
            raise CheckpointError(
                f"{dest_path} must hold {COMPOSITE_MANIFEST_FILE} and {COMPOSITE_COMPONENTS_DIR}; "
                f"missing {missing}, unexpected {extra}",
                code="checkpoint.invalid",
                path=str(dest_path),
            )
        for ename, is_link, is_reg, is_dir in root_entries:
            if ename not in required:
                continue
            if is_link:
                raise CheckpointError(
                    f"{dest_path / ename} is a symlink (refused)",
                    code="checkpoint.invalid",
                    path=ename,
                )
            if ename == COMPOSITE_MANIFEST_FILE and not is_reg:
                raise CheckpointError(
                    f"{dest_path / ename} must be a regular file",
                    code="checkpoint.invalid",
                    path=ename,
                )
            if ename == COMPOSITE_COMPONENTS_DIR and not is_dir:
                raise CheckpointError(
                    f"{dest_path / ename} must be a directory",
                    code="checkpoint.invalid",
                    path=ename,
                )

        mfd = _open_reg_in_dir(dir_fd, COMPOSITE_MANIFEST_FILE, COMPOSITE_MANIFEST_FILE)
        raw_manifest = _read_fd_exact(mfd, MANIFEST_MAX_BYTES, COMPOSITE_MANIFEST_FILE)
        try:
            text = raw_manifest.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CheckpointError(
                f"{COMPOSITE_MANIFEST_FILE} is not valid UTF-8: {exc}",
                code="checkpoint.invalid",
                path=COMPOSITE_MANIFEST_FILE,
            ) from None
        try:
            parsed = canonical_loads(text)
        except (CanonicalFormError, CanonicalTypeError, RecursionError, ValueError) as exc:
            raise CheckpointError(
                f"{COMPOSITE_MANIFEST_FILE} is not valid canonical JSON: {exc}",
                code="checkpoint.invalid",
                path=COMPOSITE_MANIFEST_FILE,
            ) from None

        m = _io.exact(parsed, _COMPOSITE_MANIFEST_KEYS, "composite_manifest", _fail_artifact)
        if type(m["format"]) is not str or m["format"] != COMPOSITE_FORMAT:
            raise _fail_artifact("format", f"must be {COMPOSITE_FORMAT!r}, got {m['format']!r}")
        if type(m["arah_version"]) is not str or not _VERSION_RE.fullmatch(m["arah_version"]):
            raise _fail_artifact("arah_version", f"invalid version string {m['arah_version']!r}")
        _check_version(m["arah_version"])
        raw_comps = m["components"]
        if type(raw_comps) is not dict or len(raw_comps) < 2:
            raise _fail_artifact("components", "must be a JSON object with at least 2 components")
        if type(m["component_count"]) is not int or m["component_count"] != len(raw_comps):
            raise _fail_artifact("component_count", "disagrees with len(components)")
        raw_donors = m["donor_digests"]
        if type(raw_donors) is not list:
            raise _fail_artifact("donor_digests", "must be a JSON list")

        meta_map: dict[str, CompositeComponentMeta] = {}
        for cname, cdict in sorted(raw_comps.items()):
            _check_component_name(cname, "components")
            meta_map[cname] = CompositeComponentMeta.from_json(cname, cdict)

        try:
            comps_fd = os.open(COMPOSITE_COMPONENTS_DIR, _DIR_NOFOLLOW_FLAGS, dir_fd=dir_fd)
        except OSError as exc:
            raise CheckpointError(
                f"cannot open {COMPOSITE_COMPONENTS_DIR}: {exc}",
                code="checkpoint.invalid",
                path=COMPOSITE_COMPONENTS_DIR,
            ) from None
        try:
            with os.scandir(comps_fd) as it:
                comp_dirs = [(e.name, e.is_symlink(), e.is_dir(follow_symlinks=False)) for e in it]
        finally:
            os.close(comps_fd)

        found_comps = {c[0] for c in comp_dirs}
        want_comps = set(meta_map)
        if found_comps != want_comps:
            raise CheckpointError(
                f"{COMPOSITE_COMPONENTS_DIR} subdirs disagree with {COMPOSITE_MANIFEST_FILE}: "
                f"missing {sorted(want_comps - found_comps)}, "
                f"unexpected {sorted(found_comps - want_comps)}",
                code="checkpoint.invalid",
                path=COMPOSITE_COMPONENTS_DIR,
            )
        for cname, is_link, is_dir in comp_dirs:
            if is_link or not is_dir:
                raise CheckpointError(
                    f"{COMPOSITE_COMPONENTS_DIR}/{cname} must be a regular directory "
                    "(not a symlink)",
                    code="checkpoint.invalid",
                    path=f"{COMPOSITE_COMPONENTS_DIR}/{cname}",
                )

        loaded_comps: dict[str, CompiledArtifact] = {}
        for cname in sorted(meta_map):
            comp_path = dest_path / COMPOSITE_COMPONENTS_DIR / cname
            loaded_comps[cname] = read_compiled(
                comp_path, verify=verify, donors=donors, budget=budget
            )

        composite = CompositeCompiledArtifact(
            path=dest_path,
            format=m["format"],
            arah_version=m["arah_version"],
            components=loaded_comps,
            component_meta=meta_map,
            donor_digests=tuple(raw_donors),
            total_donor_params=m["total_donor_params"],
            accounted_params=m["accounted_params"],
            partition_exact=m["partition_exact"],
            environment=m["environment"],
            verified=verify,
        )
        if canonical_dumps(composite.manifest_to_json()) != canonical_dumps(parsed):
            raise _fail_artifact(
                "composite_manifest", "composite manifest JSON is not in canonical form"
            )
        return composite
    finally:
        os.close(dir_fd)


def build_composite_runtime(
    factories: Mapping[str, Callable[[], nn.Module]],
    composite: CompositeCompiledArtifact,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    block_bytes: int | None = None,
    init_buffers: Mapping[str, Callable[[nn.Module, torch.device], None]] | None = None,
) -> dict[str, nn.Module]:
    """Construct verified runtime ``nn.Module`` instances for every component in ``composite``.

    Requires exact key match between ``factories`` and ``composite.components`` and builds each
    sub-artifact via :func:`~arah.compress.runtime.build_runtime`.
    """
    from arah.compress.runtime import DEFAULT_BLOCK_BYTES, build_runtime

    if not isinstance(composite, CompositeCompiledArtifact):
        raise _comp_err(
            f"composite must be a CompositeCompiledArtifact, got {type(composite).__name__}",
            code="compress.composite",
        )
    if not isinstance(factories, Mapping):
        raise _comp_err(
            f"factories must be a mapping of component_name -> callable, "
            f"got {type(factories).__name__}",
            code="compress.composite",
        )
    want_names = set(composite.components)
    got_names = set(factories)
    if got_names != want_names:
        missing = sorted(want_names - got_names)
        extra = sorted(got_names - want_names)
        raise _comp_err(
            f"factories keys must match composite components exactly; "
            f"missing {missing}, unexpected {extra}",
            code="compress.composite",
        )
    if init_buffers is not None:
        if not isinstance(init_buffers, Mapping):
            raise _comp_err(
                f"init_buffers must be a mapping or None, got {type(init_buffers).__name__}",
                code="compress.composite",
            )
        extra_ib = sorted(set(init_buffers) - want_names)
        if extra_ib:
            raise _comp_err(
                f"init_buffers references unknown component(s): {extra_ib}",
                code="compress.composite",
            )

    blk = DEFAULT_BLOCK_BYTES if block_bytes is None else block_bytes
    built: dict[str, nn.Module] = {}
    for cname in sorted(composite.components):
        ib = None if init_buffers is None else init_buffers.get(cname)
        built[cname] = build_runtime(
            factories[cname],
            composite.components[cname],
            device=device,
            dtype=dtype,
            block_bytes=blk,
            init_buffers=ib,
        )
    return built
