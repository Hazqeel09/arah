"""Cold-cache subprocess measurement probe for INH 7a benchmark arms.

Designed to run in a fresh isolated process (``python -I probe.py --arm <json-or-path>``)
or be called directly via :func:`run_probe`.

Measurement sequence:
1. Validate arm files (regular files only, never following symlinks) and compute ``disk_mb``
   (decimal MB = ``1e6`` bytes).
2. Drop the arm's files from the Linux page cache via
   ``os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)``, recording ``/proc/meminfo``
   ``Cached`` kB before and after.
3. Time the load phase (``time.perf_counter`` + ``torch.cuda.synchronize`` when CUDA active)
   and record ``weight_vram_mb = torch.cuda.memory_allocated() / 1e6`` (``0.0`` on CPU).
4. Run ``warmup_runs`` warmup executions, reset peak CUDA stats, run the measured workload,
   and record ``peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6`` (``0.0`` on CPU).
5. Emit canonical JSON to stdout.
"""

from __future__ import annotations

import argparse
import errno
import importlib
import math
import os
import re
import stat
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TextIO

import numpy as np
import torch

from arah._canonical import canonical_dumps, canonical_loads
from arah._io import get_tensor, open_safetensors
from arah.errors import ArahError, CanonicalFormError, CanonicalTypeError

__all__ = [
    "DEFAULT_ALLOWED_MODULES",
    "ArmMode",
    "ArmSpec",
    "DeviceKind",
    "ProbeError",
    "ProbeResult",
    "drop_page_cache",
    "main",
    "read_meminfo_cached_kb",
    "run_probe",
]

DeviceKind = Literal["cpu", "cuda"]
ArmMode = Literal["noop", "read_bytes", "safetensors", "callable"]

DEFAULT_ALLOWED_MODULES: tuple[str, ...] = ("arah.", "benchmarks.inh7a.")

_DECIMAL_MB: float = 1_000_000.0
_READ_CHUNK_BYTES: int = 16 * 1024 * 1024
_TARGET_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")
_MEMINFO_CACHED_RE = re.compile(r"^Cached:\s+(\d+)\s+kB\s*$")

_SPEC_KEYS = frozenset(
    {
        "arm_name",
        "files",
        "workload_digest",
        "device",
        "mode",
        "warmup_runs",
        "seed",
        "loader",
        "workload",
    }
)
_RESULT_KEYS = frozenset(
    {
        "arm_name",
        "workload_digest",
        "device",
        "disk_bytes",
        "disk_mb",
        "load_s",
        "workload_s",
        "weight_vram_mb",
        "peak_vram_mb",
        "cached_kb_before",
        "cached_kb_after",
        "page_cache_dropped",
        "page_cache_note",
    }
)


class ProbeError(ArahError):
    """A benchmark probe specification or measurement failed (code ``bench.probe.*``)."""

    default_code = "bench.probe.invalid"


def _exact_keys(d: object, keys: frozenset[str], where: str) -> dict[str, Any]:
    if type(d) is not dict:
        raise ProbeError(f"{where}: must be a JSON object, got {type(d).__name__}", path=where)
    if set(d) != keys:
        missing = sorted(keys - set(d))
        extra = sorted(map(str, set(d) - keys))
        raise ProbeError(
            f"{where}: needs exactly keys {sorted(keys)}; missing {missing}, unexpected {extra}",
            path=where,
        )
    return d


def _check_nonempty_str(val: object, where: str) -> str:
    if type(val) is not str or not val or val.strip() != val:
        raise ProbeError(
            f"{where}: must be a non-empty trimmed string, got {val!r}",
            path=where,
        )
    return val


def _check_nonneg_int(val: object, where: str) -> int:
    if isinstance(val, np.integer) and not isinstance(val, np.bool_):
        val = int(val)
    if type(val) is not int or val < 0:
        raise ProbeError(
            f"{where}: must be a non-negative int, got {val!r}",
            path=where,
        )
    return val


def _check_finite_nonneg_float(val: object, where: str) -> float:
    if isinstance(val, np.floating):
        val = float(val)
    if type(val) is not float or not math.isfinite(val) or val < 0.0:
        raise ProbeError(
            f"{where}: must be a finite non-negative float, got {val!r}",
            path=where,
        )
    return val


def _check_optional_target(val: object, where: str) -> str | None:
    if val is None:
        return None
    if type(val) is not str or not _TARGET_RE.fullmatch(val):
        raise ProbeError(
            f"{where}: must be 'module.path:attr' or None, got {val!r}",
            path=where,
        )
    return val


@dataclass(frozen=True)
class ArmSpec:
    """Input specification for one cold-cache probe run."""

    arm_name: str
    files: tuple[str, ...]
    workload_digest: str
    device: DeviceKind = "cpu"
    mode: ArmMode = "noop"
    warmup_runs: int = 1
    seed: int = 0
    loader: str | None = None
    workload: str | None = None

    def __post_init__(self) -> None:
        _check_nonempty_str(self.arm_name, "arm_spec.arm_name")
        if type(self.files) is not tuple:
            raise ProbeError(
                f"arm_spec.files must be a tuple of path strings, got {type(self.files).__name__}",
                path="arm_spec.files",
            )
        for i, f in enumerate(self.files):
            _check_nonempty_str(f, f"arm_spec.files[{i}]")
        _check_nonempty_str(self.workload_digest, "arm_spec.workload_digest")
        if type(self.device) is not str or self.device not in ("cpu", "cuda"):
            raise ProbeError(
                f"arm_spec.device must be 'cpu' or 'cuda', got {self.device!r}",
                path="arm_spec.device",
            )
        if type(self.mode) is not str or self.mode not in (
            "noop",
            "read_bytes",
            "safetensors",
            "callable",
        ):
            raise ProbeError(
                f"arm_spec.mode must be 'noop', 'read_bytes', 'safetensors', or 'callable', "
                f"got {self.mode!r}",
                path="arm_spec.mode",
            )
        wu = _check_nonneg_int(self.warmup_runs, "arm_spec.warmup_runs")
        object.__setattr__(self, "warmup_runs", wu)
        sd = _check_nonneg_int(self.seed, "arm_spec.seed")
        object.__setattr__(self, "seed", sd)
        _check_optional_target(self.loader, "arm_spec.loader")
        _check_optional_target(self.workload, "arm_spec.workload")
        if self.mode == "callable" and (self.loader is None or self.workload is None):
            raise ProbeError(
                "arm_spec with mode='callable' requires both loader and workload targets",
                path="arm_spec.mode",
            )

    def to_json(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "files": list(self.files),
            "workload_digest": self.workload_digest,
            "device": self.device,
            "mode": self.mode,
            "warmup_runs": self.warmup_runs,
            "seed": self.seed,
            "loader": self.loader,
            "workload": self.workload,
        }

    @classmethod
    def from_json(cls, d: object) -> ArmSpec:
        m = _exact_keys(d, _SPEC_KEYS, "arm_spec")
        raw_files = m["files"]
        if type(raw_files) is not list:
            raise ProbeError(
                f"arm_spec.files must be a list of strings, got {type(raw_files).__name__}",
                path="arm_spec.files",
            )
        for i, item in enumerate(raw_files):
            _check_nonempty_str(item, f"arm_spec.files[{i}]")
        if type(m["warmup_runs"]) is not int:
            raise ProbeError(
                f"arm_spec.warmup_runs must be an int, got {m['warmup_runs']!r}",
                path="arm_spec.warmup_runs",
            )
        if type(m["seed"]) is not int:
            raise ProbeError(
                f"arm_spec.seed must be an int, got {m['seed']!r}",
                path="arm_spec.seed",
            )
        return cls(
            arm_name=m["arm_name"],
            files=tuple(raw_files),
            workload_digest=m["workload_digest"],
            device=m["device"],
            mode=m["mode"],
            warmup_runs=m["warmup_runs"],
            seed=m["seed"],
            loader=m["loader"],
            workload=m["workload"],
        )

    def to_canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    @classmethod
    def from_canonical_json(cls, text: str) -> ArmSpec:
        try:
            obj = canonical_loads(text)
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise ProbeError(f"invalid canonical JSON for arm_spec: {exc}") from None
        return cls.from_json(obj)


@dataclass(frozen=True)
class ProbeResult:
    """Measured output of one cold-cache probe run."""

    arm_name: str
    workload_digest: str
    device: DeviceKind
    disk_bytes: int
    disk_mb: float
    load_s: float
    workload_s: float
    weight_vram_mb: float
    peak_vram_mb: float
    cached_kb_before: int | None
    cached_kb_after: int | None
    page_cache_dropped: bool
    page_cache_note: str

    def __post_init__(self) -> None:
        _check_nonempty_str(self.arm_name, "probe_result.arm_name")
        _check_nonempty_str(self.workload_digest, "probe_result.workload_digest")
        if type(self.device) is not str or self.device not in ("cpu", "cuda"):
            raise ProbeError(
                f"probe_result.device must be 'cpu' or 'cuda', got {self.device!r}",
                path="probe_result.device",
            )
        object.__setattr__(
            self, "disk_bytes", _check_nonneg_int(self.disk_bytes, "probe_result.disk_bytes")
        )
        for field_name in ("disk_mb", "load_s", "workload_s", "weight_vram_mb", "peak_vram_mb"):
            val = _check_finite_nonneg_float(
                getattr(self, field_name), f"probe_result.{field_name}"
            )
            object.__setattr__(self, field_name, val)
        for opt_int in ("cached_kb_before", "cached_kb_after"):
            v = getattr(self, opt_int)
            if v is not None:
                object.__setattr__(self, opt_int, _check_nonneg_int(v, f"probe_result.{opt_int}"))
        if type(self.page_cache_dropped) is not bool:
            raise ProbeError(
                f"probe_result.page_cache_dropped must be bool, got {self.page_cache_dropped!r}",
                path="probe_result.page_cache_dropped",
            )
        _check_nonempty_str(self.page_cache_note, "probe_result.page_cache_note")

    def to_json(self) -> dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "workload_digest": self.workload_digest,
            "device": self.device,
            "disk_bytes": self.disk_bytes,
            "disk_mb": self.disk_mb,
            "load_s": self.load_s,
            "workload_s": self.workload_s,
            "weight_vram_mb": self.weight_vram_mb,
            "peak_vram_mb": self.peak_vram_mb,
            "cached_kb_before": self.cached_kb_before,
            "cached_kb_after": self.cached_kb_after,
            "page_cache_dropped": self.page_cache_dropped,
            "page_cache_note": self.page_cache_note,
        }

    @classmethod
    def from_json(cls, d: object) -> ProbeResult:
        m = _exact_keys(d, _RESULT_KEYS, "probe_result")
        for int_k in ("disk_bytes",):
            if type(m[int_k]) is not int:
                raise ProbeError(
                    f"probe_result.{int_k} must be int, got {m[int_k]!r}",
                    path=f"probe_result.{int_k}",
                )
        for opt_k in ("cached_kb_before", "cached_kb_after"):
            if m[opt_k] is not None and type(m[opt_k]) is not int:
                raise ProbeError(
                    f"probe_result.{opt_k} must be int or None, got {m[opt_k]!r}",
                    path=f"probe_result.{opt_k}",
                )
        for flt_k in ("disk_mb", "load_s", "workload_s", "weight_vram_mb", "peak_vram_mb"):
            if type(m[flt_k]) is not float:
                raise ProbeError(
                    f"probe_result.{flt_k} must be float, got {m[flt_k]!r}",
                    path=f"probe_result.{flt_k}",
                )
        return cls(
            arm_name=m["arm_name"],
            workload_digest=m["workload_digest"],
            device=m["device"],
            disk_bytes=m["disk_bytes"],
            disk_mb=m["disk_mb"],
            load_s=m["load_s"],
            workload_s=m["workload_s"],
            weight_vram_mb=m["weight_vram_mb"],
            peak_vram_mb=m["peak_vram_mb"],
            cached_kb_before=m["cached_kb_before"],
            cached_kb_after=m["cached_kb_after"],
            page_cache_dropped=m["page_cache_dropped"],
            page_cache_note=m["page_cache_note"],
        )

    def to_canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    @classmethod
    def from_canonical_json(cls, text: str) -> ProbeResult:
        try:
            obj = canonical_loads(text)
        except (CanonicalFormError, CanonicalTypeError) as exc:
            raise ProbeError(f"invalid canonical JSON for probe_result: {exc}") from None
        return cls.from_json(obj)


def read_meminfo_cached_kb(meminfo_path: Path = Path("/proc/meminfo")) -> int | None:
    """Read ``Cached`` kB from ``/proc/meminfo``, or return ``None`` when unavailable."""
    try:
        text = meminfo_path.read_text(encoding="ascii", errors="ignore")
    except OSError:
        return None
    for line in text.splitlines():
        match = _MEMINFO_CACHED_RE.match(line)
        if match is not None:
            return int(match.group(1))
    return None


def _stat_regular_files(paths: Sequence[Path]) -> int:
    total = 0
    for path in paths:
        try:
            st = os.lstat(path)
        except OSError as exc:
            raise ProbeError(
                f"cannot lstat arm file {path}: {exc}",
                code="bench.probe.io",
                path=str(path),
            ) from None
        if stat.S_ISLNK(st.st_mode):
            raise ProbeError(
                f"refusing symlink in arm files: {path}",
                code="bench.probe.symlink",
                path=str(path),
            )
        if not stat.S_ISREG(st.st_mode):
            raise ProbeError(
                f"arm file is not a regular file: {path}",
                code="bench.probe.invalid",
                path=str(path),
            )
        total += st.st_size
    return total


def _open_regular_nofollow(path_str: str, flags: int) -> int:
    """Open ``path_str`` with ``O_NOFOLLOW | O_NONBLOCK`` and require a regular file."""
    try:
        fd = os.open(path_str, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ProbeError(
                f"refusing symlink in arm files: {path_str}",
                code="bench.probe.symlink",
                path=path_str,
            ) from None
        raise ProbeError(
            f"cannot open arm file {path_str}: {exc}",
            code="bench.probe.io",
            path=path_str,
        ) from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ProbeError(
                f"arm file is not a regular file: {path_str}",
                code="bench.probe.invalid",
                path=path_str,
            )
    except BaseException:
        os.close(fd)
        raise
    return fd


def drop_page_cache(
    paths: Sequence[Path],
    *,
    meminfo_path: Path = Path("/proc/meminfo"),
) -> tuple[bool, str, int | None, int | None]:
    """Drop ``paths`` from the OS page cache with ``posix_fadvise(POSIX_FADV_DONTNEED)``.

    Returns ``(dropped, note, cached_kb_before, cached_kb_after)``. Never follows symlinks
    and opens with ``O_NOFOLLOW | O_NONBLOCK`` so FIFOs/devices cannot hang.
    """
    before = read_meminfo_cached_kb(meminfo_path)
    if not paths:
        after = read_meminfo_cached_kb(meminfo_path)
        return True, "no-files", before, after

    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        after = read_meminfo_cached_kb(meminfo_path)
        return False, "posix_fadvise-unavailable", before, after

    errors: list[str] = []
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ProbeError(
                    f"refusing symlink in arm files: {path}",
                    code="bench.probe.symlink",
                    path=str(path),
                ) from None
            errors.append(f"{path}: {exc}")
            continue
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ProbeError(
                    f"arm file is not a regular file: {path}",
                    code="bench.probe.invalid",
                    path=str(path),
                )
            fadvise(fd, 0, 0, dontneed)
        except OSError as exc:
            errors.append(f"{path}: {exc}")
        finally:
            os.close(fd)

    after = read_meminfo_cached_kb(meminfo_path)
    if errors:
        return False, f"posix_fadvise-failed: {'; '.join(errors)}", before, after
    return True, "ok", before, after


def _module_allowed(mod_name: str, allowed_modules: tuple[str, ...]) -> bool:
    for prefix in allowed_modules:
        base = prefix.rstrip(".")
        if mod_name == base or mod_name.startswith(base + "."):
            return True
    return False


def _normalize_allowed_modules(
    allowed_modules: Sequence[str] | None,
) -> tuple[str, ...] | None:
    if allowed_modules is None:
        return None
    if not isinstance(allowed_modules, Sequence) or isinstance(
        allowed_modules, str | bytes | bytearray
    ):
        raise ProbeError(
            f"allowed_modules must be a sequence of module prefixes or None, "
            f"got {type(allowed_modules).__name__}",
            path="allowed_modules",
        )
    out: list[str] = []
    for i, item in enumerate(allowed_modules):
        out.append(_check_nonempty_str(item, f"allowed_modules[{i}]"))
    return tuple(out)


def _resolve_target(
    target: str,
    *,
    allowed_modules: tuple[str, ...] | None = DEFAULT_ALLOWED_MODULES,
) -> Callable[..., Any]:
    mod_name, attr_name = target.split(":", 1)
    if allowed_modules is not None and not _module_allowed(mod_name, allowed_modules):
        raise ProbeError(
            f"refusing callable target {target!r}: module {mod_name!r} is outside "
            f"allowed_modules={allowed_modules!r}",
            code="bench.probe.import",
        )
    try:
        mod = importlib.import_module(mod_name)
        fn = getattr(mod, attr_name)
    except (ImportError, AttributeError) as exc:
        raise ProbeError(
            f"cannot import callable {target!r}: {exc}",
            code="bench.probe.import",
        ) from None
    if not callable(fn):
        raise ProbeError(
            f"resolved target {target!r} is not callable",
            code="bench.probe.import",
        )
    return fn  # type: ignore[no-any-return]


def _default_load(
    spec: ArmSpec,
    paths: Sequence[Path],
    *,
    allow_callable: bool = False,
    allowed_modules: tuple[str, ...] | None = DEFAULT_ALLOWED_MODULES,
) -> Any:
    if spec.mode == "noop":
        return None
    if spec.mode == "read_bytes":
        total = 0
        buf = bytearray(_READ_CHUNK_BYTES)
        view = memoryview(buf)
        for path in paths:
            try:
                with open(path, "rb", opener=_open_regular_nofollow) as f:
                    while n := f.readinto(view):
                        total += n
            except ProbeError:
                raise
            except (OSError, UnicodeDecodeError) as exc:
                raise ProbeError(
                    f"cannot read arm file {path}: {exc}",
                    code="bench.probe.io",
                    path=str(path),
                ) from None
        return total
    if spec.mode == "safetensors":
        tensors: dict[str, torch.Tensor] = {}

        def _probe_fail(where: str, msg: str) -> ProbeError:
            return ProbeError(msg, path=where)

        for i, path in enumerate(paths):
            fd = _open_regular_nofollow(str(path), os.O_RDONLY)
            os.close(fd)
            with open_safetensors(path, what=str(path), fail=_probe_fail) as f:
                tensor_keys = list(f.keys())
                for key in tensor_keys:
                    t = get_tensor(f, key, str(path), fail=_probe_fail)
                    if spec.device == "cuda":
                        t = t.to("cuda", non_blocking=False)
                    tensors[f"{i}:{path.name}:{key}"] = t
        return tensors
    if not allow_callable:
        raise ProbeError(
            "mode='callable' is disabled by default; pass allow_callable=True "
            "(or --allow-callable on CLI) only for trusted arm specs",
            code="bench.probe.callable_disabled",
            path="arm_spec.mode",
        )
    assert spec.loader is not None
    loader = _resolve_target(spec.loader, allowed_modules=allowed_modules)
    return loader(spec)


def _default_workload(
    loaded: Any,
    spec: ArmSpec,
    *,
    allow_callable: bool = False,
    allowed_modules: tuple[str, ...] | None = DEFAULT_ALLOWED_MODULES,
) -> Any:
    if spec.mode == "callable":
        if not allow_callable:
            raise ProbeError(
                "mode='callable' is disabled by default; pass allow_callable=True "
                "(or --allow-callable on CLI) only for trusted arm specs",
                code="bench.probe.callable_disabled",
                path="arm_spec.mode",
            )
        assert spec.workload is not None
        fn = _resolve_target(spec.workload, allowed_modules=allowed_modules)
        return fn(loaded, spec)
    gen = torch.Generator(device="cpu").manual_seed(spec.seed)
    if spec.mode == "safetensors" and isinstance(loaded, dict) and loaded:
        acc = torch.zeros((), dtype=torch.float32, device=spec.device)
        for t in loaded.values():
            acc = acc + t.to(dtype=torch.float32).sum()
        return acc
    x = torch.randn((16, 16), generator=gen, dtype=torch.float32)
    if spec.device == "cuda":
        x = x.to("cuda", non_blocking=False)
    return (x @ x.T).sum()


def run_probe(
    arm_spec: ArmSpec | Mapping[str, Any],
    *,
    loader_fn: Callable[[ArmSpec], Any] | None = None,
    workload_fn: Callable[[Any, ArmSpec], Any] | None = None,
    meminfo_path: Path = Path("/proc/meminfo"),
    allow_callable: bool = False,
    allowed_modules: Sequence[str] | None = DEFAULT_ALLOWED_MODULES,
) -> ProbeResult:
    """Run one cold-cache measurement probe for ``arm_spec``.

    ``loader_fn`` and ``workload_fn`` allow in-process Python callers (such as unit tests) to
    supply callables directly; otherwise the built-in mode (``"noop"``, ``"read_bytes"``,
    ``"safetensors"``) or dynamic ``mode="callable"`` targets are used.

    Trust boundary: ``mode="callable"`` imports and executes ``loader``/``workload`` targets
    specified in ``arm_spec``. It is refused unless ``allow_callable=True`` is explicitly set,
    and module imports are restricted to ``allowed_modules`` (defaulting to
    ``("arah.", "benchmarks.inh7a.")``) unless explicitly overridden by the Python caller.
    """
    if isinstance(arm_spec, ArmSpec):
        spec = arm_spec
    elif isinstance(arm_spec, Mapping):
        spec = ArmSpec.from_json(dict(arm_spec))
    else:
        raise ProbeError(
            f"arm_spec must be ArmSpec or Mapping, got {type(arm_spec).__name__}",
            path="arm_spec",
        )
    if type(allow_callable) is not bool:
        raise ProbeError(
            f"allow_callable must be bool, got {allow_callable!r}",
            path="allow_callable",
        )
    norm_allowed = _normalize_allowed_modules(allowed_modules)

    if spec.mode == "callable" and not allow_callable:
        raise ProbeError(
            "mode='callable' is disabled by default; pass allow_callable=True "
            "(or --allow-callable on CLI) only for trusted arm specs",
            code="bench.probe.callable_disabled",
            path="arm_spec.mode",
        )

    use_cuda = spec.device == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise ProbeError(
            "arm_spec requested device='cuda' but CUDA is not available",
            code="bench.probe.no_cuda",
            hint="run on a CUDA host or set device='cpu'",
        )

    paths = tuple(Path(p) for p in spec.files)
    disk_bytes = _stat_regular_files(paths)
    disk_mb = disk_bytes / _DECIMAL_MB

    dropped, note, cached_before, cached_after = drop_page_cache(paths, meminfo_path=meminfo_path)

    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    loaded = (
        loader_fn(spec)
        if loader_fn is not None
        else _default_load(
            spec,
            paths,
            allow_callable=allow_callable,
            allowed_modules=norm_allowed,
        )
    )
    if use_cuda:
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t0

    weight_vram_mb = torch.cuda.memory_allocated() / _DECIMAL_MB if use_cuda else 0.0

    def _run_once() -> Any:
        if workload_fn is not None:
            return workload_fn(loaded, spec)
        return _default_workload(
            loaded,
            spec,
            allow_callable=allow_callable,
            allowed_modules=norm_allowed,
        )

    for _ in range(spec.warmup_runs):
        _run_once()

    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    w0 = time.perf_counter()
    _run_once()
    if use_cuda:
        torch.cuda.synchronize()
    workload_s = time.perf_counter() - w0

    peak_vram_mb = torch.cuda.max_memory_allocated() / _DECIMAL_MB if use_cuda else 0.0

    return ProbeResult(
        arm_name=spec.arm_name,
        workload_digest=spec.workload_digest,
        device=spec.device,
        disk_bytes=disk_bytes,
        disk_mb=disk_mb,
        load_s=load_s,
        workload_s=workload_s,
        weight_vram_mb=weight_vram_mb,
        peak_vram_mb=peak_vram_mb,
        cached_kb_before=cached_before,
        cached_kb_after=cached_after,
        page_cache_dropped=dropped,
        page_cache_note=note,
    )


def _load_arm_arg(raw: str) -> ArmSpec:
    stripped = raw.strip()
    if stripped.startswith("{"):
        return ArmSpec.from_canonical_json(stripped)
    path = Path(raw)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ProbeError(
            f"cannot read arm spec file {path}: {exc}",
            code="bench.probe.io",
            path=str(path),
        ) from None
    return ArmSpec.from_canonical_json(text.strip())


def main(
    argv: Sequence[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """CLI entry point: ``python -I probe.py --arm <canonical-json-or-file>``."""
    stdout = sys.stdout if out is None else out
    stderr = sys.stderr if err is None else err
    parser = argparse.ArgumentParser(
        prog="probe.py",
        description="Cold-cache load and workload probe for one INH 7a benchmark arm.",
    )
    parser.add_argument(
        "--arm",
        required=True,
        help="Canonical JSON string or path to a canonical JSON file describing the arm.",
    )
    parser.add_argument(
        "--allow-callable",
        action="store_true",
        default=False,
        help=(
            "Opt in to mode='callable' dynamic imports (restricted to "
            "arah.* and benchmarks.inh7a.* modules). Use only with trusted arm specs."
        ),
    )
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        spec = _load_arm_arg(args.arm)
        result = run_probe(spec, allow_callable=args.allow_callable)
        stdout.write(result.to_canonical_json() + "\n")
        return 0
    except (OSError, UnicodeDecodeError, ProbeError) as exc:
        stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
