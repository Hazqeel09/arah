"""Checkpoints: atomic, strict, self-verifying ``save`` / ``load``, and ``verify``.

A checkpoint is a directory holding exactly two files:

* ``weights.safetensors``: every recorded tensor once (a tied tensor under its first name
  only), plus every ``imported`` blob a recipe uses, under ``__arah_import__/<digest>``;
* ``manifest.json``: canonical JSON (:mod:`arah._canonical`) of a :class:`Manifest`.

**Self-verifying.** :func:`load` rebuilds every recipe in the manifest and requires each
rebuilt digest to equal the stored tensor's digest, which must equal the manifest's. So a
checkpoint proves its own provenance: the values in it are exactly what its recipes write.
Nothing is mutated before every check has passed.

**Imported blobs** are stored separately from the parameters, keyed by the
:attr:`~arah.recipe.Imported.tensor_digest` of their canonicalized tensor, even when a blob
is byte-identical to a stored parameter (``weight(imported(t, ...))`` stores the bytes
twice). That keeps the manifest simple: every parameter key holds a parameter and every
``__arah_import__`` key holds a blob.

**Atomic writes.** :func:`save` writes into a fresh hidden directory next to the target,
fsyncs both files and the directory, then renames it onto the target with ``os.replace``.
With ``overwrite=True`` an existing checkpoint is first renamed aside, the new one renamed
in, and only then is the old one removed (on failure the old one is renamed back). On any
failure the temporary directory is removed: nothing partial is left behind.

**Path policy.** ``path`` names a directory. An existing file there is refused. A symlink
there is always refused, for both :func:`save` and :func:`load`: arah never replaces or
reads through a symlinked target. ``overwrite=True`` only replaces a directory that looks
like a checkpoint (it holds nothing but ``manifest.json`` and ``weights.safetensors``), so
a mistyped path cannot delete unrelated data. Inside a checkpoint both files must be
regular files (not symlinks) and nothing else may be present.

**Memory.** Saving streams one tensor at a time in chunks of
:data:`arah.tensor_id.CHUNK_BYTES` (a CUDA tensor is copied to the CPU one chunk at a
time), so the extra memory is about one chunk, never a copy of the model. The data
section is laid out as ``safetensors.torch.save_file`` lays it out (itemsize descending,
then its dtype rank, then key), so every tensor is aligned to its itemsize and the file is
byte-identical to what ``save_file`` would write for the same tensors and metadata, for
tested safetensors versions (alignment holds whatever the version).

Loading checks the file digest in 1 MiB reads and then handles one tensor at a time. Its
per-tensor peak is dominated by :meth:`arah.recipe.Recipe.materialize` (a float64 buffer of
the tensor's shape, a second one while overlays are applied, and the cast result: up to
about ``2 * 8 + itemsize`` bytes per element), plus the CPU copy ``get_tensor`` returns
(``itemsize`` bytes per element), any imported blob the recipe reads, and the pages of the
memory-mapped file the reads touch (reclaimable page cache). ``torch.load`` is never used.
Values are written into the model only after every tensor has been checked, by reading
each stored tensor again. :func:`verify` has the same per-tensor peak (one rebuild at a
time). Streaming materialization is a later phase.

**Trust.** The manifest names weight functions only by key; :func:`load` never imports
code. Every ``from_function`` key listed in ``user_code`` must already be registered in
this process (import the module defining it first). Loaded claims go through
:meth:`arah.claims.Claim.from_json`, so ``checked`` and ``formal`` claims come back as
unverified ``heuristic`` ones. Concurrent modification of the files while :func:`load`
runs is outside the threat model.
"""

from __future__ import annotations

import copy
import functools
import glob
import math
import os
import re
import secrets
import shutil
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from arah.donor.handle import Donor
    from arah.donor.lazy import DonorResolver

import arah
from arah import _io
from arah._canonical import canonical_dumps, canonical_loads
from arah._fpenv import exact_fp
from arah._util import HEX64_RE
from arah.drift import _live, _record_sites, drift
from arah.errors import (
    ArahError,
    BudgetError,
    CanonicalFormError,
    CanonicalTypeError,
    CheckpointBudgetError,
    CheckpointError,
    DriftError,
)
from arah.module import (
    WeightRecord,
    _commit,
    _Group,
    _groups,
    _Plan,
    _plan,
    _slot_index,
    _unwrap,
    audit,
    check_record_json,
    origin_summary,
)
from arah.recipe import EvalBudget, FromFunction, ImportCache, Imported, Recipe
from arah.recipe.cost import aggregate_ops_limit
from arah.tensor_id import TensorSpec, digest, dtype_from_name

__all__ = [
    "FORMAT",
    "IMPORT_PREFIX",
    "MANIFEST_FILE",
    "MANIFEST_MAX_BYTES",
    "WEIGHTS_FILE",
    "Manifest",
    "VerifyReport",
    "load",
    "save",
    "verify",
]

FORMAT = "arah-checkpoint-v1"
"""Value of the manifest's ``format`` key."""

WEIGHTS_FILE = "weights.safetensors"
MANIFEST_FILE = "manifest.json"
IMPORT_PREFIX = "__arah_import__/"
"""Key prefix of imported blobs in ``weights.safetensors`` (followed by the digest)."""

MANIFEST_MAX_BYTES = 256 * 1024 * 1024
"""Largest ``manifest.json`` :func:`load` reads."""

_ST_METADATA = _io.ST_METADATA

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_FN_KEY_RE = re.compile(rf"{_IDENT}(?:\.{_IDENT})*:{_IDENT}(?:\.{_IDENT})*")
_CLASS_RE = re.compile(r"[^\s:]+:[^\s:]+")
_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)[0-9A-Za-z.+-]*")

_MANIFEST_KEYS = frozenset(
    {
        "format",
        "arah_version",
        "model_class",
        "parameter_schema",
        "records",
        "imports",
        "environment",
        "origin_summary",
        "weights_sha256",
        "user_code",
        "unchecked_allowed",
    }
)
_MAX_UNCHECKED_NAME = 4096
_ENV_KEYS = frozenset({"python", "torch", "numpy", "safetensors", "arah", "platform", "byteorder"})

_ST_DTYPE = _io.ST_DTYPE
_ST_ORDER = _io.ST_ORDER
_ST_ERRORS = _io.ST_ERRORS

_USER_CODE_NOTE = (
    "recipe contains user_code (from_function); cross-machine bit-identity is not guaranteed"
)
_TRANSCENDENTAL_NOTE = "platform libm/vector-math may differ; recipe is transcendental"


# --------------------------------------------------------------------------- validation


_fail = _io.fail_checkpoint
_check_name = _io.check_name
_st_dtype = _io.st_dtype
_Entry = _io.Entry
_write_bytes = _io.write_bytes
_fsync_dir = _io.fsync_dir
_file_sha256 = _io.file_sha256
_environment = _io.environment


def _exact(d: object, keys: frozenset[str], where: str) -> dict[str, Any]:
    return _io.exact(d, keys, where, _fail)


def _check_schema_entry(name: str, e: object) -> None:
    _io.check_schema_entry(name, e, _fail)


def _model_schema(
    model: nn.Module, named: frozenset[str] = frozenset()
) -> tuple[dict[str, dict[str, Any]], dict[str, _Group]]:
    return _io.model_schema(_groups(model), named, _fail)


def _hex64(v: object, where: str) -> str:
    if type(v) is not str or not HEX64_RE.fullmatch(v):
        raise _fail(where, f"must be 64 lowercase hex characters, got {v!r}")
    return v


def _record_error(where: str, exc: ArahError) -> CheckpointError:
    """A record parse error as a CheckpointError located under ``where``."""
    path, message = exc.path, str(exc)
    if path and message.startswith(f"{path}: "):
        message = message[len(path) + 2 :]
    return _fail(f"{where}.{path}" if path and path != "<record>" else where, message)


def _check_record_entry(name: str, e: object, kind: str) -> None:
    where = f"records[{name!r}]"
    try:
        m = check_record_json(e)
    except ArahError as exc:
        raise _record_error(where, exc) from None
    if m["kind"] != kind:
        raise _fail(
            f"{where}.kind", f"is {m['kind']!r} but parameter_schema says {kind!r} for {name!r}"
        )


def _check_str_map(d: object, where: str) -> dict[str, Any]:
    if type(d) is not dict:
        raise _fail(where, f"must be a JSON object, got {type(d).__name__}")
    return d


@dataclass(frozen=True)
class Manifest:
    """The validated contents of ``manifest.json`` (see the module docstring).

    * ``parameter_schema``: first name of every stored tensor ->
      ``{"kind", "shape", "dtype", "aliases", "requires_grad"}``;
    * ``records``: the same names -> :meth:`arah.WeightRecord.to_json` (``{"recipe",
      "claims", "kind", "basis", "citation", "derivation", "origin", "value_digest"}``;
      the kind must match the schema);
    * ``imports``: blob digest -> ``"__arah_import__/<digest>"``;
    * ``environment``: python, torch, numpy, safetensors and arah versions, platform and
      byte order at save time (informational);
    * ``origin_summary``: ``"authored"`` iff every record is authored, else
      ``"contains-computed"``, ``"contains-imported"`` or
      ``"contains-computed-and-imported"`` (see :func:`arah.module.origin_of`);
    * ``weights_sha256``: sha256 of the whole ``weights.safetensors`` file;
    * ``user_code``: sorted ``from_function`` keys the recipes use; loading needs each one
      registered in the process;
    * ``unchecked_allowed``: sorted names of unchecked state (tensors on the model without
      a record) that ``save(..., allow_unchecked=...)`` let through: the checkpoint does not
      hold them, and says so.

    Construction validates everything structurally (exact keys, exact types, the key
    grammar, cross-references) and raises :class:`~arah.errors.CheckpointError`; recipes are
    parsed and rebuilt only by :func:`load`. Dict fields are private deep copies.
    """

    format: str
    arah_version: str
    model_class: str
    parameter_schema: dict[str, dict[str, Any]]
    records: dict[str, dict[str, Any]]
    imports: dict[str, str]
    environment: dict[str, str]
    origin_summary: str
    weights_sha256: str
    user_code: tuple[str, ...]
    unchecked_allowed: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("parameter_schema", "records", "imports", "environment"):
            object.__setattr__(self, name, copy.deepcopy(_check_str_map(getattr(self, name), name)))
        for name in ("user_code", "unchecked_allowed"):
            v = getattr(self, name)
            if type(v) is not tuple:
                raise _fail(name, f"must be a tuple, got {type(v).__name__}")
        self._validate()
        try:
            canonical_dumps(self.to_json())
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise _fail("manifest", f"not canonical-JSON-able: {exc}") from None

    def _validate(self) -> None:
        if type(self.format) is not str or self.format != FORMAT:
            raise _fail(
                "format", f"must be {FORMAT!r}, got {self.format!r}; this arah cannot read it"
            )
        if type(self.arah_version) is not str or not _VERSION_RE.fullmatch(self.arah_version):
            raise _fail("arah_version", f"must be a version string, got {self.arah_version!r}")
        if type(self.model_class) is not str or not _CLASS_RE.fullmatch(self.model_class):
            raise _fail("model_class", f"must be 'module:qualname', got {self.model_class!r}")
        seen: set[str] = set()
        for name, entry in self.parameter_schema.items():
            _check_name(name, "parameter_schema")
            _check_schema_entry(name, entry)
            for n in (name, *entry["aliases"]):
                if n in seen:
                    raise _fail(f"parameter_schema[{name!r}]", f"name {n!r} appears more than once")
                seen.add(n)
        if set(self.records) != set(self.parameter_schema):
            raise _fail(
                "records",
                f"must have exactly the names of parameter_schema; missing "
                f"{sorted(set(self.parameter_schema) - set(self.records))}, unexpected "
                f"{sorted(set(self.records) - set(self.parameter_schema))}",
            )
        for name, entry in self.records.items():
            _check_record_entry(name, entry, self.parameter_schema[name]["kind"])
        for dg, key in self.imports.items():
            _hex64(dg, "imports")
            if type(key) is not str or key != IMPORT_PREFIX + dg:
                raise _fail(f"imports[{dg!r}]", f"must be {IMPORT_PREFIX + dg!r}, got {key!r}")
        _exact(self.environment, _ENV_KEYS, "environment")
        for k, v in self.environment.items():
            if type(v) is not str:
                raise _fail(f"environment.{k}", f"must be a string, got {type(v).__name__}")
        origins = {e["origin"] for e in self.records.values()}
        want = origin_summary(origins)
        if type(self.origin_summary) is not str or self.origin_summary != want:
            raise _fail(
                "origin_summary",
                f"is {self.origin_summary!r} but the records' origins make it {want!r}",
            )
        _hex64(self.weights_sha256, "weights_sha256")
        for i, key in enumerate(self.user_code):
            if type(key) is not str or not _FN_KEY_RE.fullmatch(key):
                raise _fail(f"user_code[{i}]", f"must be 'module:qualname', got {key!r}")
        if list(self.user_code) != sorted(set(self.user_code)):
            raise _fail("user_code", "must be sorted and without duplicates")
        for i, n in enumerate(self.unchecked_allowed):
            if type(n) is not str or not n or len(n) > _MAX_UNCHECKED_NAME:
                raise _fail(
                    f"unchecked_allowed[{i}]",
                    f"must be a non-empty name of at most {_MAX_UNCHECKED_NAME} characters, "
                    f"got {n!r}",
                )
        if list(self.unchecked_allowed) != sorted(set(self.unchecked_allowed)):
            raise _fail("unchecked_allowed", "must be sorted and without duplicates")

    def __hash__(self) -> int:
        return hash(canonical_dumps(self.to_json()))

    def to_json(self) -> dict[str, Any]:
        """The manifest as JSON data (a deep copy); ``manifest.json`` is its canonical form."""
        return {
            "format": self.format,
            "arah_version": self.arah_version,
            "model_class": self.model_class,
            "parameter_schema": copy.deepcopy(self.parameter_schema),
            "records": copy.deepcopy(self.records),
            "imports": dict(self.imports),
            "environment": dict(self.environment),
            "origin_summary": self.origin_summary,
            "weights_sha256": self.weights_sha256,
            "user_code": list(self.user_code),
            "unchecked_allowed": list(self.unchecked_allowed),
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Manifest:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.CheckpointError`."""
        m = _exact(d, _MANIFEST_KEYS, "manifest")
        fields = dict(m)
        for name in ("user_code", "unchecked_allowed"):
            v = m[name]
            if type(v) is not list:
                raise _fail(name, f"must be a list, got {type(v).__name__}")
            fields[name] = tuple(v)
        return cls(**fields)


# --------------------------------------------------------------------------- model walk


def _class_name(model: nn.Module) -> str:
    cls = type(_unwrap(model))
    return f"{cls.__module__}:{cls.__qualname__}"


def _fn_key(node: FromFunction) -> str:
    p = node.params()
    return f"{p['module']}:{p['qualname']}"


# --------------------------------------------------------------------------- file I/O


def _as_path(path: object) -> Path:
    if not isinstance(path, str | os.PathLike):
        raise CheckpointError(f"path must be a str or os.PathLike, got {type(path).__name__}")
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw:
        raise CheckpointError(f"path must be a non-empty text path, got {raw!r}")
    try:
        if "\x00" in raw:
            raise ValueError("embedded null byte")
        os.fsencode(raw)
    except (ValueError, UnicodeError) as exc:
        raise CheckpointError(f"path {raw!r} is not a valid file system path: {exc}") from None
    p = Path(raw).absolute()
    if not p.name or p.name in (".", ".."):
        raise CheckpointError(f"path {raw!r} must name a directory to create, not {p.name!r}")
    return p


def _looks_like_checkpoint(p: Path) -> bool:
    for entry in os.scandir(p):
        if entry.name not in (MANIFEST_FILE, WEIGHTS_FILE) or not entry.is_file(
            follow_symlinks=False
        ):
            return False
    return True


def _write_weights(path: Path, entries: list[_Entry]) -> str:
    return _io.write_safetensors(path, entries, _fail)


def _open_weights(path: Path) -> Any:
    return _io.open_safetensors(path, WEIGHTS_FILE, _fail)


def _get(f: Any, key: str) -> torch.Tensor:
    return _io.get_tensor(f, key, WEIGHTS_FILE, _fail)


def _identity(t: torch.Tensor) -> torch.Tensor:
    return t


def _manifest_bytes(manifest: Manifest) -> bytes:
    return canonical_dumps(manifest.to_json()).encode("utf-8")


def _rmtree_quiet(path: Path) -> None:
    """Best-effort cleanup while another error propagates (that error is what matters)."""
    shutil.rmtree(path, ignore_errors=True)


# --------------------------------------------------------------------------- save


def save(
    model: nn.Module,
    path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    allow_unchecked: Sequence[str] = (),
) -> Manifest:
    """Write ``model`` as a checkpoint directory at ``path`` and return its manifest.

    Refuses (:class:`~arah.errors.CheckpointError`) when :func:`arah.audit` finds
    unauthored tensors, or unchecked state (non-persistent buffers without a record, plain
    tensor attributes, tensors in list/tuple/dict attributes: they affect ``forward`` but
    a checkpoint cannot hold them) whose name is not listed in ``allow_unchecked``; when
    ``allow_unchecked`` names something that is not unchecked state; when a tensor name
    falls outside the key grammar (dot-separated ``[A-Za-z0-9_]`` segments); and when
    ``path`` exists, unless ``overwrite=True`` and it is a checkpoint directory. Drift
    (:func:`arah.drift`) raises :class:`~arah.errors.DriftError`. Every allowed name is
    recorded in the manifest's ``unchecked_allowed``, so the checkpoint says what it does
    not cover. See the module docstring for the atomic write, the path policy and the
    memory profile.
    """
    model = _unwrap(model)
    if type(overwrite) is not bool:
        raise CheckpointError(f"overwrite must be a bool, got {overwrite!r}")
    if isinstance(allow_unchecked, str | bytes) or not isinstance(allow_unchecked, Sequence):
        raise CheckpointError(
            f"allow_unchecked must be a sequence of names, got {type(allow_unchecked).__name__}"
        )
    allowed = set()
    for i, a in enumerate(allow_unchecked):
        if type(a) is not str or not a:
            raise CheckpointError(f"allow_unchecked[{i}] must be a non-empty string, got {a!r}")
        allowed.add(a)
    target = _as_path(path)
    parent = target.parent
    if not parent.is_dir():
        raise CheckpointError(f"the parent directory {parent} does not exist; create it first")
    if target.is_symlink():
        raise CheckpointError(
            f"{target} is a symlink; arah never replaces a symlinked target. Save to the real "
            "directory"
        )
    if target.exists():
        if not target.is_dir():
            raise CheckpointError(f"{target} exists and is not a directory")
        if not overwrite:
            raise CheckpointError(f"{target} already exists; pass overwrite=True to replace it")
        if not _looks_like_checkpoint(target):
            raise CheckpointError(
                f"{target} is not an arah checkpoint (it holds files other than "
                f"{MANIFEST_FILE} and {WEIGHTS_FILE}); refusing to delete it"
            )
    report = audit(model)
    if report.unauthored:
        raise CheckpointError(
            f"cannot save: {report.unauthored} have no recipe",
            code="checkpoint.unauthored",
            hint="author them with arah.author(model, name, arah.weight(...) or "
            "arah.buffer(...)) first",
        )
    unchecked = set(report.unchecked_state)
    refused = [n for n in report.unchecked_state if n not in allowed]
    if refused:
        raise CheckpointError(
            f"cannot save: {refused} are tensors on the model with no record (unchecked "
            "state): they can change forward() but a checkpoint does not hold them",
            code="checkpoint.unchecked_state",
            hint="author them with arah.buffer(...), remove them, or pass "
            "allow_unchecked=[...] naming each one to save without them (the manifest "
            "records the names)",
        )
    stale = sorted(allowed - unchecked)
    if stale:
        raise CheckpointError(
            f"allow_unchecked names {stale}, which are not unchecked state of this model",
            code="checkpoint.unchecked_state",
            hint="list only names that arah.audit(model).unchecked_state reports",
        )
    drifted = drift(model, full=True)
    if drifted:
        raise DriftError(
            f"cannot save: tensors drift from their recipes: {drifted}",
            code="drift",
            path=drifted[0],
            hint="re-author them with arah.author, or restore what their recipes write, then save",
        )
    manifest_fields, entries = _save_plan(model)
    manifest_fields["unchecked_allowed"] = tuple(sorted(allowed))
    # The weights digest is 64 hex characters whatever it turns out to be, so the manifest's
    # size is known before anything is written: refuse a checkpoint load() would refuse.
    size = len(_manifest_bytes(Manifest(**manifest_fields, weights_sha256="0" * 64)))
    if size > MANIFEST_MAX_BYTES:
        raise CheckpointError(
            f"cannot save: {MANIFEST_FILE} would be {size} bytes, more than "
            f"MANIFEST_MAX_BYTES = {MANIFEST_MAX_BYTES}, so load() would refuse it; nothing was "
            "written",
            code="checkpoint.manifest_too_large",
            hint="move large literals into imported tensors (stored in the weights file) or "
            "split the model",
        )
    tmp = parent / f".{target.name}.arah-tmp-{secrets.token_hex(8)}"
    try:
        os.mkdir(tmp)
        sha = _write_weights(tmp / WEIGHTS_FILE, entries)
        manifest = Manifest(**manifest_fields, weights_sha256=sha)
        _write_bytes(tmp / MANIFEST_FILE, _manifest_bytes(manifest))
        _fsync_dir(tmp)
        aside = _install(tmp, target, overwrite)
    except OSError as exc:
        _rmtree_quiet(tmp)
        raise CheckpointError(f"cannot save the checkpoint to {target}: {exc}") from exc
    except BaseException:
        _rmtree_quiet(tmp)
        raise
    try:  # the new checkpoint is in place; make the rename durable
        _fsync_dir(parent)
    except OSError as exc:
        old = "" if aside is None else f"; the previous checkpoint is still at {aside}"
        raise CheckpointError(
            f"the new checkpoint is in place at {target}, but syncing {parent} failed ({exc}), "
            f"so the rename may not survive a crash{old}. Check the disk, then save again"
        ) from exc
    if aside is not None:
        try:
            shutil.rmtree(aside)
        except OSError as exc:
            raise CheckpointError(
                f"the checkpoint was saved to {target}, but the replaced one could not be "
                f"removed from {aside}: {exc}; delete it by hand"
            ) from exc
    return manifest


def _save_plan(model: nn.Module) -> tuple[dict[str, Any], list[_Entry]]:
    schema, groups = _model_schema(model)
    records: dict[str, dict[str, Any]] = {}
    entries: list[_Entry] = []
    blobs: dict[str, Imported] = {}
    user_code: set[str] = set()
    for name, g in groups.items():
        rec = g.record
        if rec is None:  # unreachable: audit() refused unauthored tensors
            raise CheckpointError(f"cannot save: {name!r} has no recipe")
        if rec.kind != g.first.kind:
            raise CheckpointError(
                f"cannot save: {name!r} is registered as a {g.first.kind} but recorded as a "
                f"{rec.kind}; register the tensor in one way only"
            )
        for node in rec.recipe.nodes():
            if isinstance(node, Imported):
                blobs.setdefault(node.tensor_digest, node)
            elif isinstance(node, FromFunction):
                user_code.add(_fn_key(node))
        records[name] = rec.to_json()
        t = g.first.tensor
        entries.append((name, functools.partial(_identity, t), rec.value_digest))
    for dg in sorted(blobs):
        node = blobs[dg]
        entries.append((IMPORT_PREFIX + dg, node._stored, dg))  # the canonical copy, unshared
    origins = {r["origin"] for r in records.values()}
    fields = {
        "format": FORMAT,
        "arah_version": arah.__version__,
        "model_class": _class_name(model),
        "parameter_schema": schema,
        "records": records,
        "imports": {dg: IMPORT_PREFIX + dg for dg in sorted(blobs)},
        "environment": _environment(),
        "origin_summary": origin_summary(origins),
        "user_code": tuple(sorted(user_code)),
    }
    return fields, entries


def _install(tmp: Path, target: Path, overwrite: bool) -> Path | None:
    """Rename ``tmp`` onto ``target``; return the renamed-aside old checkpoint, if any.

    The caller fsyncs the parent directory afterwards.
    """
    if not os.path.lexists(target):
        os.replace(tmp, target)
        return None
    if not overwrite:  # appeared after the first check
        raise CheckpointError(f"{target} already exists; pass overwrite=True to replace it")
    aside = target.parent / f".{target.name}.arah-old-{secrets.token_hex(8)}"
    os.replace(target, aside)
    try:
        os.replace(tmp, target)
    except BaseException as exc:
        try:
            os.replace(aside, target)  # roll back: the old checkpoint stays where it was
        except OSError as exc2:
            raise CheckpointError(
                f"cannot save the checkpoint to {target}: moving the new one in failed ({exc}) "
                f"and restoring the previous one failed too ({exc2}). The previous checkpoint "
                f"is at {aside}; rename it back to {target}"
            ) from exc
        raise
    return aside


# --------------------------------------------------------------------------- load


def _checkpoint_dir(path: object) -> Path:
    root = _as_path(path)
    if root.is_symlink():
        raise CheckpointError(
            f"{root} is a symlink; arah never reads a checkpoint through a symlink. Pass the "
            "real directory"
        )
    if not root.exists():
        hint = ""
        if root.parent.is_dir():
            old = sorted(str(p) for p in root.parent.glob(f".{glob.escape(root.name)}.arah-old-*"))
            if old:
                hint = (
                    f"; an interrupted overwrite left the previous checkpoint at {old}, rename "
                    "it back to load it"
                )
        raise CheckpointError(f"there is no checkpoint at {root}{hint}")
    if not root.is_dir():
        raise CheckpointError(f"{root} is not a directory; a checkpoint is a directory")
    names = sorted(os.listdir(root))
    if names != sorted((MANIFEST_FILE, WEIGHTS_FILE)):
        extra = sorted(set(names) - {MANIFEST_FILE, WEIGHTS_FILE})
        missing = sorted({MANIFEST_FILE, WEIGHTS_FILE} - set(names))
        raise CheckpointError(
            f"{root} must hold exactly {MANIFEST_FILE} and {WEIGHTS_FILE}; missing {missing}, "
            f"unexpected {extra}"
        )
    for n in names:
        if not stat.S_ISREG(os.lstat(root / n).st_mode):
            raise CheckpointError(f"{root / n} must be a regular file (not a symlink)")
    return root


def _read_manifest(path: Path) -> Manifest:
    size = os.lstat(path).st_size
    if size > MANIFEST_MAX_BYTES:
        raise CheckpointError(
            f"{MANIFEST_FILE} is {size} bytes, more than MANIFEST_MAX_BYTES = {MANIFEST_MAX_BYTES}"
        )
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CheckpointError(f"{MANIFEST_FILE} is not valid UTF-8: {exc}") from None
    try:
        d = canonical_loads(text)
    except (CanonicalFormError, CanonicalTypeError) as exc:
        raise CheckpointError(f"{MANIFEST_FILE} is not canonical JSON: {exc}") from None
    return Manifest.from_json(d)


def _check_version(version: str) -> None:
    m = _VERSION_RE.fullmatch(version)
    ours = _VERSION_RE.fullmatch(arah.__version__)
    if m is None or ours is None:  # unreachable: Manifest validated the grammar
        raise _fail("arah_version", f"cannot parse {version!r}")
    if (int(m.group(1)), int(m.group(2))) > (int(ours.group(1)), int(ours.group(2))):
        raise _fail(
            "arah_version",
            f"the checkpoint was written by arah {version}, newer than this arah "
            f"{arah.__version__}; upgrade arah to load it",
        )


def _compare_schema(saved: dict[str, dict[str, Any]], live: dict[str, dict[str, Any]]) -> None:
    if set(saved) != set(live):
        raise CheckpointError(
            "the model's tensors differ from the checkpoint's: only in the checkpoint "
            f"{sorted(set(saved) - set(live))}, only in the model "
            f"{sorted(set(live) - set(saved))} (tied tensors are named by their first name)",
            code="checkpoint.mismatch",
            path="parameter_schema",
        )
    for name, m in live.items():  # model order
        s = saved[name]
        if s["kind"] != m["kind"]:
            raise CheckpointError(
                f"{name!r}: kind differs: checkpoint {s['kind']!r}, model {m['kind']!r}",
                code="checkpoint.mismatch",
                path=name,
            )
        if s["dtype"] != m["dtype"]:
            raise CheckpointError(
                f"{name!r}: dtype differs: checkpoint {s['dtype']!r}, model {m['dtype']!r}",
                code="checkpoint.mismatch",
                path=name,
                hint=f"if the checkpoint was saved after arah.cast(model, torch.{s['dtype']}), "
                f"call arah.cast(model, torch.{s['dtype']}) on this model first, then load",
            )
        if s["shape"] != m["shape"]:
            raise CheckpointError(
                f"{name!r}: shape differs: checkpoint {tuple(s['shape'])}, model "
                f"{tuple(m['shape'])}",
                code="checkpoint.mismatch",
                path=name,
            )
        if set(s["aliases"]) != set(m["aliases"]):
            raise CheckpointError(
                f"{name!r}: tied aliases differ: checkpoint {sorted(s['aliases'])}, model "
                f"{sorted(m['aliases'])}; tie the model's tensors as the checkpoint does",
                code="checkpoint.mismatch",
                path=name,
            )


def _check_user_code(keys: tuple[str, ...]) -> None:
    from arah.recipe import registered_functions

    have = set(registered_functions())
    missing = [k for k in keys if k not in have]
    if missing:
        raise _fail(
            "user_code",
            f"weight functions {missing} are not registered in this process; import the "
            "modules that define them (decorated with @arah.recipe.weight_function) before "
            "loading. arah never imports code named by a checkpoint",
        )


def _check_layout(f: Any, manifest: Manifest) -> None:
    try:
        keys = list(f.keys())
        metadata = f.metadata()
    except _ST_ERRORS as exc:
        raise CheckpointError(f"{WEIGHTS_FILE}: unreadable header: {exc}") from None
    for k in keys:
        if type(k) is not str:
            raise CheckpointError(f"{WEIGHTS_FILE}: tensor key {k!r} is not a string")
        if k.startswith(IMPORT_PREFIX):
            _hex64(k[len(IMPORT_PREFIX) :], f"{WEIGHTS_FILE}: key {k!r}")
        else:
            _check_name(k, f"{WEIGHTS_FILE}: key")
    want = set(manifest.parameter_schema) | set(manifest.imports.values())
    if set(keys) != want:
        raise CheckpointError(
            f"{WEIGHTS_FILE} tensors differ from the manifest: missing "
            f"{sorted(want - set(keys))}, unexpected {sorted(set(keys) - want)}"
        )
    if metadata != _ST_METADATA:
        raise CheckpointError(
            f"{WEIGHTS_FILE}: header metadata must be {_ST_METADATA}, got {metadata!r}"
        )
    for name, s in manifest.parameter_schema.items():
        try:
            sl = f.get_slice(name)
            got_dtype, got_shape = sl.get_dtype(), list(sl.get_shape())
        except _ST_ERRORS as exc:
            raise CheckpointError(f"{WEIGHTS_FILE}: cannot read {name!r}: {exc}") from None
        want_dtype = _ST_DTYPE[dtype_from_name(s["dtype"])]
        if got_dtype != want_dtype or got_shape != s["shape"]:
            raise CheckpointError(
                f"{WEIGHTS_FILE}: {name!r} is stored as {got_dtype} {got_shape} but the "
                f"manifest says {want_dtype} {s['shape']}"
            )


def load(
    model: nn.Module,
    path: str | os.PathLike[str],
    *,
    budget: EvalBudget | None = None,
    donors: DonorResolver | Mapping[str, Donor] | Sequence[Donor] | None = None,
) -> Manifest:
    """Load the checkpoint at ``path`` into ``model`` in place; return its manifest.

    Strict: the model class (``module:qualname``) and every tensor's name, kind, shape,
    dtype and tied aliases must match; the weights file digest must match; every stored
    tensor's digest must equal the manifest's; and every recipe is rebuilt (imported blobs
    read from the file) and must reproduce that digest. Only then are the values copied
    into the existing tensors (devices and tensor objects are kept; ``requires_grad`` is
    restored) and the records replaced. On any failure before those writes nothing is mutated
    and :class:`~arah.errors.CheckpointError` names the offending tensor or key. The writes
    themselves are not atomic (no old values are held for a whole model): a failure while
    writing raises :class:`~arah.errors.CheckpointError` (code ``checkpoint.partial``, hint
    "model partly loaded") naming the tensor, with the model partly loaded.

    Every recipe is parsed and its static cost checked against ``budget`` (the default
    :class:`~arah.recipe.EvalBudget` per record when None) before any is rebuilt; an
    excessive one raises :class:`~arah.errors.CheckpointBudgetError` (both a
    ``CheckpointError`` and a ``BudgetError``; its ``path`` names the record, such as
    ``records['w'].recipe``), and so does a set of records whose summed operations exceed
    the aggregate cap (:func:`arah.recipe.cost.aggregate_ops_limit`), unless ``budget`` sets
    ``element_ops``. Nothing is evaluated then. Recipes that share an imported blob share
    one copy of it (:class:`~arah.recipe.ImportCache`).
    """
    model = _unwrap(model)
    root = _checkpoint_dir(path)
    try:
        manifest = _read_manifest(root / MANIFEST_FILE)
        _check_version(manifest.arah_version)
        have = _class_name(model)
        if manifest.model_class != have:
            raise CheckpointError(
                f"the checkpoint holds a {manifest.model_class} but the model class is {have}; "
                "load it into an instance of the class that saved it",
                code="checkpoint.mismatch",
                path="model_class",
            )
        named = frozenset(
            n for k, e in manifest.parameter_schema.items() for n in (k, *e["aliases"])
        )
        live, groups = _model_schema(model, named)
        _compare_schema(manifest.parameter_schema, live)
        stale = [
            name for name, o, local, rec in _record_sites(model) if _live(o, local, rec) is None
        ]
        if stale:
            raise CheckpointError(
                f"the model has records for tensors that no longer exist: {stale} (deleted, "
                "set to None, or re-registered as another kind). Re-create and re-author them "
                "with arah.author, or `del` them on their arah.Module, before loading",
                code="checkpoint.stale_records",
                path=stale[0],
            )
        _check_user_code(manifest.user_code)
        sha = _file_sha256(root / WEIGHTS_FILE)
        if sha != manifest.weights_sha256:
            raise _fail(
                "weights_sha256",
                f"{WEIGHTS_FILE} hashes to {sha} but the manifest pins "
                f"{manifest.weights_sha256}; the file was modified or truncated",
            )
        f = _open_weights(root / WEIGHTS_FILE)
        with f:
            _check_layout(f, manifest)
            plans = _check_records(f, model, manifest, groups, budget, donors=donors)
            for name, p in plans:  # every check passed: write
                p.values = _get(f, name)
                if digest(p.values) != manifest.records[name]["value_digest"]:
                    raise CheckpointError(
                        f"{WEIGHTS_FILE} changed while loading: {name!r} no longer matches the "
                        "digest checked moments ago; the model may be partly loaded, load again"
                    )
                try:
                    _commit(p)
                except (OSError, CheckpointError):
                    raise
                except Exception as exc:  # not atomic: earlier tensors are already written
                    raise CheckpointError(
                        f"writing {name!r} into the model failed: {type(exc).__name__}: {exc}",
                        code="checkpoint.partial",
                        path=name,
                        hint="model partly loaded; load again, or restore the model before "
                        "using it",
                    ) from exc
                p.values = None
    except OSError as exc:
        raise CheckpointError(f"cannot read the checkpoint at {root}: {exc}") from exc
    return manifest


def _check_budgets(items: list[tuple[str, Recipe]], budget: EvalBudget | None) -> None:
    """Check every record's budget, then (with the default ops limit) the summed ops of
    all of them, before anything is evaluated; raise :class:`CheckpointBudgetError`."""
    total_ops = total_numel = 0
    for path, recipe in items:
        try:
            recipe.check_budget(budget, what=path)
        except BudgetError as e:
            raise CheckpointBudgetError(e.args[0], code=e.code, path=e.path, hint=e.hint) from None
        total_ops += recipe.cost().element_ops
        total_numel += math.prod(recipe.spec.shape)
    if budget is not None and budget.element_ops is not None:
        return  # an explicit per-record ops limit replaces the aggregate default
    cap = aggregate_ops_limit(total_numel)
    if total_ops > cap:
        raise CheckpointBudgetError(
            f"the {len(items)} records would take {total_ops:,} element operations in all, more "
            f"than the aggregate limit {cap:,} for {total_numel:,} elements; nothing was evaluated",
            code="budget.exceeded",
            path="records",
            hint="if the checkpoint is trusted, pass "
            "budget=arah.recipe.EvalBudget(element_ops=...)"
            " (a per-record limit, which replaces the aggregate cap) or EvalBudget.unlimited()",
        )


def _check_records(
    f: Any,
    model: nn.Module,
    manifest: Manifest,
    groups: dict[str, _Group],
    budget: EvalBudget | None,
    *,
    donors: DonorResolver | Mapping[str, Donor] | Sequence[Donor] | None = None,
) -> list[tuple[str, _Plan]]:
    """Parse and check every record (nothing is evaluated), check every record's budget,
    then rebuild each recipe and compare it with the stored tensor."""

    def resolve(dg: str) -> torch.Tensor:
        key = manifest.imports.get(dg)
        if key is None:
            raise _fail("imports", f"a recipe needs imported blob {dg}, which is not listed")
        return _get(f, key)

    if donors is None:
        blobs: ImportCache = ImportCache(resolve)  # recipes sharing a blob share one canonical copy
    else:
        from arah.donor.lazy import DonorResolver

        try:
            source = donors.donors if isinstance(donors, DonorResolver) else donors
            blobs = DonorResolver(source, resolver=resolve)
        except ArahError as exc:
            raise _fail("donors", str(exc)) from None
    used: set[str] = set()
    functions: set[str] = set()
    index = _slot_index(model)
    plans: list[tuple[str, _Plan]] = []
    for name, entry in manifest.records.items():
        where = f"records[{name!r}]"
        stored = _get(f, name)
        stored_digest = digest(stored)
        del stored
        if stored_digest != entry["value_digest"]:
            raise _fail(
                where,
                f"the stored tensor's digest {stored_digest} differs from the manifest's "
                f"{entry['value_digest']}; {WEIGHTS_FILE} or the manifest was modified",
            )
        try:
            rec = WeightRecord.from_json(entry, resolve_import=blobs)
        except CheckpointError:
            raise
        except ArahError as exc:
            raise _record_error(where, exc) from None
        recipe = rec.recipe
        schema = manifest.parameter_schema[name]
        spec = TensorSpec(tuple(schema["shape"]), dtype_from_name(schema["dtype"]))
        if recipe.spec != spec:
            raise _fail(
                f"{where}.recipe",
                f"writes {recipe.spec.to_json()} but the tensor is {spec.to_json()}",
            )
        for node in recipe.nodes():
            if isinstance(node, Imported):
                used.add(node.tensor_digest)
            elif isinstance(node, FromFunction):
                functions.add(_fn_key(node))
        g = groups[name]
        try:
            p = _plan(
                index,
                model,
                g.first.owner,
                g.first.local,
                recipe,
                rec.claims,
                schema["kind"],
                rec.basis,
                rec.citation,
                rec.derivation,
            )
        except ArahError as exc:
            raise _fail(where, str(exc)) from None
        p.requires_grad = schema["requires_grad"]
        p.budget = budget
        plans.append((name, p))
    if used != set(manifest.imports):
        raise _fail("imports", f"blobs no recipe uses: {sorted(set(manifest.imports) - used)}")
    if functions != set(manifest.user_code):
        raise _fail(
            "user_code",
            f"lists {list(manifest.user_code)} but the recipes use {sorted(functions)}",
        )
    _check_budgets([(f"records[{name!r}].recipe", p.recipe) for name, p in plans], budget)
    with exact_fp(user_code=any("user_code" in p.recipe.flags for _, p in plans)):
        for name, p in plans:
            expected = manifest.records[name]["value_digest"]
            try:
                rebuilt = digest(p.recipe.materialize(budget=budget))
            except Exception as exc:  # ArahError or anything a rebuild leaks; chained
                raise _fail(
                    f"records[{name!r}].recipe", f"cannot be rebuilt: {type(exc).__name__}: {exc}"
                ) from exc
            if rebuilt != expected:
                note = "" if p.recipe.portable else f" (note: {_note(p.recipe)})"
                raise _fail(
                    f"records[{name!r}]",
                    f"the recipe does not reproduce the stored tensor: it rebuilds to digest "
                    f"{rebuilt}, the tensor is {expected}; the manifest recipe or the "
                    f"weights were changed{note}",
                )
    return plans


# --------------------------------------------------------------------------- verify


def _note(recipe: Recipe) -> str:
    notes = []
    if "user_code" in recipe.flags:
        notes.append(_USER_CODE_NOTE)
    if "transcendental" in recipe.flags:
        notes.append(_TRANSCENDENTAL_NOTE)
    return "; ".join(notes)


@dataclass(frozen=True)
class VerifyReport:
    """What :func:`verify` found.

    * ``mismatched``: records whose live tensor is not what their recipe rebuilds to (or is
      gone), named as :func:`arah.records` names them;
    * ``not_portable``: records whose recipe has flags (``user_code``, ``transcendental``),
      so a rebuild on another machine is not guaranteed bit-identical;
    * ``notes``: for each mismatched, not portable record, why the rebuild may differ.
      Such a mismatch is still a failure.
    """

    mismatched: list[str]
    not_portable: list[str]
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True iff every recorded tensor equals what its recipe rebuilds to."""
        return not self.mismatched


def verify(model: nn.Module, *, budget: EvalBudget | None = None) -> VerifyReport:
    """Rebuild every record of ``model`` and compare digests with the live tensors.

    Unlike :func:`arah.drift`, which trusts each record's stored digest, this re-runs every
    recipe. It mutates nothing (not even drift baselines). Memory: one rebuilt tensor at a
    time. Every record's static cost is checked against ``budget`` (the default
    :class:`~arah.recipe.EvalBudget` when None) before any recipe is rebuilt; an excessive
    one, or a summed total over the aggregate cap, raises
    :class:`~arah.errors.CheckpointBudgetError`.
    """
    sites = list(_record_sites(model))
    _check_budgets([(f"records[{name!r}].recipe", rec.recipe) for name, _, _, rec in sites], budget)
    mismatched: list[str] = []
    not_portable: list[str] = []
    notes: dict[str, str] = {}
    with exact_fp(user_code=any("user_code" in rec.recipe.flags for _, _, _, rec in sites)):
        for name, owner, local, rec in sites:
            recipe = rec.recipe
            if not recipe.portable and name not in not_portable:
                not_portable.append(name)
            t = _live(owner, local, rec)
            same = t is not None and digest(recipe.materialize(budget=budget)) == digest(t)
            if not same and name not in mismatched:
                mismatched.append(name)
                if not recipe.portable:
                    notes[name] = _note(recipe)
    return VerifyReport(mismatched=mismatched, not_portable=not_portable, notes=notes)
