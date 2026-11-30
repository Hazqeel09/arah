"""Exact change statistics for one tensor edit, and the sparse high-magnitude diff alarm.

:func:`delta_stats` compares two tensors of the same shape and dtype and returns
:class:`DeltaStats`: how many elements changed (bitwise), the largest finite change, the
RMS of the old finite values and the non-finite counts. It streams both tensors in matching
row-major chunks of :data:`arah.tensor_id.CHUNK_BYTES` (copied to the CPU one chunk at a
time) and never materialises a full float64 copy, so its extra memory is bounded by a few
chunks whatever the tensor size.

**Determinism.** Every statistic is independent of chunking, strides and device: counts and
maxima are order-free, and the old RMS is an *exact* sum (each float64 square rounded once,
then summed exactly in integer arithmetic), so a commit's statistics, and therefore its
``Changes`` id, are reproducible.

**Non-finite values.** arah canonicalises NaN bits, so a NaN that stays a NaN is unchanged.
NaN and inf never make a statistic NaN (the store refuses NaN) and never make
:func:`delta_stats` fail: ``max_abs_delta`` and ``old_rms`` use finite elements only, and
the non-finite elements are counted instead (``nonfinite_old``, ``nonfinite_new`` and
``nonfinite_introduced``). Repairing a NaN (old non-finite, new finite) is counted as
changed but is neither "introduced" nor part of ``max_abs_delta``.

:class:`AlarmPolicy` flags a sparse, high-magnitude edit (see its docstring and the
backdoor-edit research it follows). :func:`build_changes` packs per-tensor
:class:`~arah.store.objects.TensorChange` records into the ``Changes`` parts of a commit,
each under the store's size cap.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, fields
from typing import Any, Literal

import numpy as np
import torch

from arah import tensor_id
from arah._canonical import canonical_dumps
from arah.errors import TransactionError
from arah.store.objects import (
    CHANGES_FORMAT,
    FORMAT_MAX_BYTES,
    Changes,
    TensorChange,
    change_stats_problem,
    changes_parts_problem,
)

__all__ = [
    "AlarmPolicy",
    "DeltaStats",
    "build_changes",
    "delta_stats",
    "enforce_alarms",
    "modified_change",
]

_CODE = "edit.stats"

_SUB_ELEMENTS = 1 << 18
"""Elements converted to float64 at a time (2 MiB per float64 array): bounds the temporaries
and keeps the exact sum's per-bucket float partial sums below 2**53."""

_EMIN = -2147
"""Smallest binary exponent of a float64 square in :func:`_sum_squares` (2**-1074 squared)."""

_SCALE = _EMIN - 53
"""The exact sum of squares is an integer times 2**_SCALE."""

_NP_DTYPES: dict[torch.dtype, Any] = {
    torch.float16: np.float16,
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.complex64: np.complex64,
    torch.complex128: np.complex128,
    torch.int8: np.int8,
    torch.int16: np.int16,
    torch.int32: np.int32,
    torch.int64: np.int64,
    torch.uint8: np.uint8,
    torch.uint16: np.uint16,
    torch.uint32: np.uint32,
    torch.uint64: np.uint64,
    torch.bool: np.uint8,
}
_BITS: dict[int, Any] = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def _bad(message: str, *, hint: str | None = None) -> TransactionError:
    return TransactionError(message, code=_CODE, hint=hint)


def _count(v: object, where: str) -> int:
    if isinstance(v, bool | np.bool_) or not isinstance(v, int | np.integer):
        raise _bad(f"DeltaStats.{where} must be an int, got {type(v).__name__}")
    n = int(v)
    if n < 0:
        raise _bad(f"DeltaStats.{where} must be >= 0, got {n}")
    return n


def _nonneg_float(v: object, where: str) -> float:
    if isinstance(v, bool | np.bool_) or not isinstance(v, float | int | np.floating | np.integer):
        raise _bad(f"DeltaStats.{where} must be a float, got {type(v).__name__}")
    x = float(v)
    if math.isnan(x) or x < 0:
        raise _bad(f"DeltaStats.{where} must be a non-negative float (not NaN), got {x!r}")
    return x + 0.0  # -0.0 -> 0.0: one canonical zero


# --------------------------------------------------------------------------- DeltaStats


@dataclass(frozen=True)
class DeltaStats:
    """Exact statistics of one tensor edit (see :func:`delta_stats`); the same fields, and
    the same consistency rules (:func:`~arah.store.objects.change_stats_problem`), as a
    stored :class:`~arah.store.objects.TensorChange`.

    * ``numel``: the element count; ``changed``: elements whose bits differ;
    * ``max_abs_delta``: the largest ``|new - old|`` in float64 over changed elements that
      are finite on both sides (``0.0`` if there are none; ``inf`` only if a finite float64
      difference overflows);
    * ``old_rms``: the RMS in float64 of the finite old values (``0.0`` if there are none);
    * ``nonfinite_old`` / ``nonfinite_new``: non-finite elements of the old / new tensor;
    * ``nonfinite_introduced``: changed elements whose new value is non-finite, except a
      NaN replaced by another NaN (so finite -> NaN/inf, NaN -> inf and inf -> -inf count);
    * ``changed_finite``: changed elements finite on both sides (the ones
      ``max_abs_delta`` is taken over).

    Invalid or inconsistent values raise :class:`~arah.errors.TransactionError` (code
    ``edit.stats``).
    """

    numel: int
    changed: int
    max_abs_delta: float
    old_rms: float
    nonfinite_old: int
    nonfinite_new: int
    nonfinite_introduced: int
    changed_finite: int

    def __post_init__(self) -> None:
        values: dict[str, int | float] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name in ("max_abs_delta", "old_rms"):
                values[f.name] = _nonneg_float(v, f.name)
            else:
                values[f.name] = _count(v, f.name)
        problem = change_stats_problem(
            int(values["numel"]),
            int(values["changed"]),
            float(values["max_abs_delta"]),
            float(values["old_rms"]),
            int(values["nonfinite_old"]),
            int(values["nonfinite_new"]),
            int(values["nonfinite_introduced"]),
            int(values["changed_finite"]),
        )
        if problem is not None:
            raise _bad(f"DeltaStats is inconsistent: {problem}")
        for name, value in values.items():
            object.__setattr__(self, name, value)


# --------------------------------------------------------------------------- streaming


def _aligned(old: torch.Tensor, new: torch.Tensor) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Equal-length byte pieces (whole elements) of ``old`` and ``new`` in row-major order.

    The two sides may be walked in different chunk shapes (different strides or devices),
    so pieces are re-aligned here; at most about one chunk of each side is held at a time.
    """
    it_a, it_b = tensor_id.byte_chunks(old), tensor_id.byte_chunks(new)
    empty = np.empty(0, dtype=np.uint8)
    a, b = empty, empty
    while True:
        if a.size == 0:
            a = np.frombuffer(next(it_a, b""), dtype=np.uint8)
        if b.size == 0:
            b = np.frombuffer(next(it_b, b""), dtype=np.uint8)
        if a.size == 0 or b.size == 0:
            if a.size or b.size:  # equal shapes and dtypes make this unreachable
                raise _bad("internal error: the two tensors streamed different byte counts")
            return
        m = min(a.size, b.size)
        yield a[:m], b[:m]
        a, b = a[m:], b[m:]


def _values(raw: np.ndarray, dtype: torch.dtype) -> np.ndarray:
    """The elements of ``raw`` (little-endian bytes) as float64 (complex128 if complex)."""
    np_dtype = _NP_DTYPES.get(dtype)
    if np_dtype is not None:
        wide = np.complex128 if dtype.is_complex else np.float64
        v: np.ndarray = raw.view(np_dtype).astype(wide)
        return v
    # bfloat16 and float8 have no numpy dtype: convert through torch (exact widening)
    t = torch.from_numpy(raw.copy()).view(dtype)
    out: np.ndarray = t.to(torch.float64).numpy()
    return out


def _sum_squares(v: np.ndarray) -> int:
    """Exact sum of ``x * x`` (each square rounded once to float64, without overflow or
    underflow) over the finite float64 array ``v``, as an integer times 2**_SCALE.

    Each ``x = f * 2**e`` (``0.5 <= |f| < 1``); ``f * f`` is rounded to ``g * 2**e2`` with a
    53-bit integer significand ``m``; so ``x * x = m * 2**(2e + e2 - 53)``. Significands are
    split into 27- and 26-bit halves and summed per exponent with float64 bincounts (exact:
    at most ``_SUB_ELEMENTS`` terms below 2**27 each), then combined as Python integers.
    """
    v = v[v != 0]
    if v.size == 0:
        return 0
    f, e = np.frexp(v)
    g, e2 = np.frexp(f * f)
    m = np.ldexp(g, 53).astype(np.int64)
    bucket = 2 * e.astype(np.int64) + e2.astype(np.int64) - _EMIN
    hi = np.bincount(bucket, weights=(m >> 26).astype(np.float64))
    lo = np.bincount(bucket, weights=(m & ((1 << 26) - 1)).astype(np.float64))
    total = 0
    for i in np.flatnonzero(hi):
        total += ((int(hi[i]) << 26) + int(lo[i])) << int(i)
    return total


def _rms(total: int, n: int) -> float:
    """``sqrt(total * 2**_SCALE / n)`` as a float (deterministic, within about one ulp)."""
    if n == 0 or total == 0:
        return 0.0
    p = (130 - (total.bit_length() - n.bit_length())) // 2
    scaled = (total << (2 * p)) if p >= 0 else (total >> (-2 * p))
    r = math.isqrt(scaled // n)
    return math.ldexp(float(r), -p + _SCALE // 2)


@dataclass
class _Acc:
    changed: int = 0
    changed_finite: int = 0
    max_delta: float = 0.0
    nonfinite_old: int = 0
    nonfinite_new: int = 0
    introduced: int = 0
    finite_old: int = 0
    squares: int = 0


def _block(a: np.ndarray, b: np.ndarray, dtype: torch.dtype, size: int, acc: _Acc) -> None:
    if size > 8:  # complex128: two 64-bit words per element
        neq = (a.view(np.uint64) != b.view(np.uint64)).reshape(-1, size // 8).any(axis=1)
    else:
        neq = a.view(_BITS[size]) != b.view(_BITS[size])
    n_changed = int(np.count_nonzero(neq))
    xo, xn = _values(a, dtype), _values(b, dtype)
    fo, fn = np.isfinite(xo), np.isfinite(xn)
    n = xo.shape[0]
    n_fo = int(np.count_nonzero(fo))
    acc.finite_old += n_fo
    acc.nonfinite_old += n - n_fo
    acc.nonfinite_new += n - int(np.count_nonzero(fn))
    if n_fo:
        finite = xo[fo] if n_fo < n else xo
        if dtype.is_complex:
            acc.squares += _sum_squares(finite.real) + _sum_squares(finite.imag)
        else:
            acc.squares += _sum_squares(finite)
    if not n_changed:
        return
    acc.changed += n_changed
    both = neq & fo & fn
    n_both = int(np.count_nonzero(both))
    acc.changed_finite += n_both
    if n_both:
        with np.errstate(over="ignore", invalid="ignore"):
            d = np.abs(xn[both] - xo[both])
        acc.max_delta = max(acc.max_delta, float(d.max()))
    if n_both < n_changed:
        intro = neq & ~fn & ~(np.isnan(xo) & np.isnan(xn))
        acc.introduced += int(np.count_nonzero(intro))


def delta_stats(old: torch.Tensor, new: torch.Tensor) -> DeltaStats:
    """Exact change statistics from ``old`` to ``new`` (see :class:`DeltaStats`).

    Both tensors must have the same shape and dtype (any device and strides). They are
    walked together in row-major chunks of :data:`arah.tensor_id.CHUNK_BYTES`, copied to the
    CPU one chunk at a time, so no full float64 copy is ever made. ``changed`` counts **bit**
    differences (elements compared as unsigned integers of the element size), so canonical
    NaNs equal NaNs and ``-0.0`` differs from ``+0.0``. Floats are taken in float64; integer
    and bool dtypes go through float64 too (recipes keep them below 2**53); a complex
    element's change is ``|new - old|`` and its square is ``re**2 + im**2``. Non-finite
    values never make a statistic NaN and never raise (see the module docstring).

    Raises :class:`~arah.errors.TransactionError` (code ``edit.stats``) for a shape or dtype
    mismatch and :class:`~arah.errors.RecipeError` for a tensor that cannot be read as
    plain bytes (meta, sparse, quantized or a subclass).
    """
    if old.shape != new.shape or old.dtype != new.dtype:
        raise _bad(
            f"delta_stats needs equal shapes and dtypes, got {tuple(old.shape)} {old.dtype} "
            f"and {tuple(new.shape)} {new.dtype}",
            hint="compare a tensor with its own previous value; a shape or dtype change is "
            "reported as a schema change, not as statistics",
        )
    for t in (old, new):
        tensor_id._check_supported(t)
    tensor_id.dtype_name(old.dtype)  # unsupported dtypes raise RecipeError
    size = old.element_size()
    step = _SUB_ELEMENTS * size
    acc = _Acc()
    for a, b in _aligned(old, new):
        for i in range(0, a.size, step):
            _block(a[i : i + step], b[i : i + step], old.dtype, size, acc)
    return DeltaStats(
        numel=old.numel(),
        changed=acc.changed,
        max_abs_delta=acc.max_delta,
        old_rms=_rms(acc.squares, acc.finite_old),
        nonfinite_old=acc.nonfinite_old,
        nonfinite_new=acc.nonfinite_new,
        nonfinite_introduced=acc.introduced,
        changed_finite=acc.changed_finite,
    )


# --------------------------------------------------------------------------- the alarm


@dataclass(frozen=True)
class AlarmPolicy:
    """The diff alarm: flags an edit that changes few elements by a large amount.

    It fires when the edit is both

    * **sparse**: ``0 < changed <= max(max_changed_elements,
      floor(max_changed_fraction * numel))``; and
    * **high**: it introduces non-finite values (``nonfinite_introduced > 0``), or
      ``max_abs_delta > magnitude_ratio * old_rms``, or ``old_rms == 0`` while some element
      finite on both sides changed (``changed_finite > 0``).

    Two semantics are deliberate:

    * ``max_abs_delta`` covers only changed elements that are **finite on both sides**. A
      change to or from NaN/inf has no finite magnitude; a non-finite value written by the
      edit is caught by ``nonfinite_introduced`` instead, so it is never hidden and never
      turns a statistic into NaN.
    * **A NaN repair never raises the alarm.** An element that was non-finite and is now
      finite is counted in ``changed``, but it is neither introduced nor part of
      ``max_abs_delta``, and it alone never makes the edit "high" (an all-NaN old tensor has
      ``old_rms == 0`` but no element finite on both sides changed). So a NaN in the old
      value can never fire the alarm, and never block a commit under ``on_alarm="block"``.

    The defaults follow the backdoor-edit research the roadmap cites: backdoors implanted by
    changing 6 parameters, or 0.02% of the weights (arXiv 2611.17395; the figures are
    quoted from the roadmap and not re-checked here). Sparse edits are often legitimate (a
    one-hot lookup table, a single routing weight), so the alarm is a **flag, not a
    verdict**: by default it is only recorded in the commit, and a transaction blocks on it
    only with ``on_alarm="block"`` (see :func:`enforce_alarms`).

    Invalid fields (negative, bool, NaN or inf, a fraction above 1) raise
    :class:`~arah.errors.TransactionError` with code ``edit.stats``.
    """

    max_changed_elements: int = 64
    max_changed_fraction: float = 2e-4
    magnitude_ratio: float = 8.0

    def __post_init__(self) -> None:
        n = self.max_changed_elements
        if isinstance(n, bool | np.bool_) or not isinstance(n, int | np.integer) or n < 0:
            raise _bad(f"AlarmPolicy.max_changed_elements must be an int >= 0, got {n!r}")
        for name, hi in (("max_changed_fraction", 1.0), ("magnitude_ratio", math.inf)):
            v = getattr(self, name)
            ok = not isinstance(v, bool | np.bool_) and isinstance(
                v, float | int | np.floating | np.integer
            )
            if not ok or not math.isfinite(float(v)) or not 0 <= float(v) <= hi:
                limit = "in [0, 1]" if hi == 1.0 else "finite and >= 0"
                raise _bad(f"AlarmPolicy.{name} must be a float {limit}, got {v!r}")
            object.__setattr__(self, name, float(v))
        object.__setattr__(self, "max_changed_elements", int(n))

    def fires(self, s: DeltaStats) -> bool:
        """Whether the alarm fires for ``s`` (sparse and high, see the class docstring)."""
        limit = max(self.max_changed_elements, math.floor(self.max_changed_fraction * s.numel))
        sparse = 0 < s.changed <= limit
        high = (
            s.nonfinite_introduced > 0
            or s.max_abs_delta > self.magnitude_ratio * s.old_rms
            or (s.old_rms == 0.0 and s.changed_finite > 0)
        )
        return sparse and high


def enforce_alarms(alarms: Iterable[str], on_alarm: Literal["record", "block"]) -> None:
    """Apply ``on_alarm`` to the names whose alarm fired: ``"record"`` (the default in a
    transaction) does nothing here, as the alarms are recorded in the commit;
    ``"block"`` raises :class:`~arah.errors.TransactionError` with code ``edit.alarm``
    when any fired."""
    if on_alarm not in ("record", "block"):
        raise _bad(f"on_alarm must be 'record' or 'block', got {on_alarm!r}")
    names = sorted(alarms)
    if on_alarm == "block" and names:
        shown = ", ".join(names[:10]) + (f", ... (+{len(names) - 10})" if len(names) > 10 else "")
        raise TransactionError(
            f"the diff alarm fired for {len(names)} tensor(s): {shown}",
            code="edit.alarm",
            hint="a sparse, high-magnitude edit; check it is intended, then commit with "
            "on_alarm='record' (the alarm is kept in the commit) or pass a looser AlarmPolicy",
        )


# --------------------------------------------------------------------------- store records


def modified_change(stats: DeltaStats, *, alarm: bool, overlays: Mapping[str, int]) -> TensorChange:
    """The :class:`~arah.store.objects.TensorChange` of a tensor present before and after.

    ``modified`` with every statistic when any bit changed; ``record_only`` (no statistics,
    no alarm) when the value is bit-identical. Raises
    :class:`~arah.errors.TransactionError` for an alarm on an unchanged value.
    """
    if stats.changed == 0:
        if alarm:
            raise _bad("an alarm cannot fire for a tensor whose value did not change")
        return TensorChange("record_only", stats.numel, *(None,) * 7, False, overlays)
    return TensorChange(
        "modified",
        stats.numel,
        stats.changed,
        stats.max_abs_delta,
        stats.old_rms,
        stats.nonfinite_old,
        stats.nonfinite_new,
        stats.nonfinite_introduced,
        stats.changed_finite,
        alarm,
        overlays,
    )


_EMPTY_BYTES = len(canonical_dumps({"format": CHANGES_FORMAT, "tensors": {}}).encode("utf-8"))


def build_changes(
    tensors: Mapping[str, TensorChange], *, max_bytes: int = FORMAT_MAX_BYTES[CHANGES_FORMAT]
) -> tuple[Changes, ...]:
    """Pack per-tensor changes into the ``Changes`` parts of one commit, each at most
    ``max_bytes``.

    Names are sorted and packed greedily, so each part holds a contiguous range of sorted
    names, the parts come in strict name order (as :attr:`Commit.changes
    <arah.store.objects.Commit.changes>` lists them), and the result depends only on
    ``tensors`` (not on its iteration order). No tensor change gives no parts (``()``).
    Most commits fit in one part; a root commit of a model with more than about 80,000
    tensors needs several, up to :data:`~arah.store.objects.CHANGES_MAX_PARTS`. The parts
    are checked with :func:`~arah.store.objects.changes_parts_problem` before they are
    returned. ``max_bytes`` (default and maximum: the store's ``arah-changes-v1`` cap)
    exists for tests. Raises :class:`~arah.errors.TransactionError` (``edit.stats``) for a
    bad entry, a bad ``max_bytes``, one entry larger than ``max_bytes`` or too many parts.
    """
    cap = FORMAT_MAX_BYTES[CHANGES_FORMAT]
    base = _EMPTY_BYTES
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or not base <= max_bytes <= cap
    ):
        raise _bad(f"build_changes max_bytes must be an int in [{base}, {cap}], got {max_bytes!r}")
    for name, c in tensors.items():
        if not isinstance(name, str) or not isinstance(c, TensorChange):
            raise _bad(
                f"build_changes needs str names and TensorChange values, got {name!r}: "
                f"{type(c).__name__}"
            )
    parts: list[Changes] = []
    current: dict[str, TensorChange] = {}
    size = base
    for name in sorted(tensors):
        c = tensors[name]
        entry = len(canonical_dumps({name: c.to_json()}).encode("utf-8")) - 2  # without {}
        if base + entry > max_bytes:
            raise _bad(f"the change of {name!r} alone is {entry} bytes, more than {max_bytes}")
        extra = entry + (1 if current else 0)  # the comma between entries
        if current and size + extra > max_bytes:
            parts.append(Changes(current))
            current, size, extra = {}, base, entry
        current[name] = c
        size += extra
    if current:
        parts.append(Changes(current))
    problem = changes_parts_problem(parts)
    if problem is not None:
        raise _bad(
            f"the changes cannot be stored in one commit: {problem}",
            hint="split the edit into several commits",
        )
    return tuple(parts)
