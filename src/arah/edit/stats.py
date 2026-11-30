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
``nonfinite_introduced_count``). Repairing a NaN (old non-finite, new finite) is counted as
changed but is neither "introduced" nor part of ``max_abs_delta``.

:class:`AlarmPolicy` flags a sparse, high-magnitude edit (see its docstring and the
backdoor-edit research it follows). :func:`build_changes` packs per-tensor
:class:`~arah.store.objects.TensorChange` records into one or more ``Changes`` objects,
each under the store's size cap.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from arah import tensor_id
from arah._canonical import canonical_dumps
from arah.errors import TransactionError
from arah.store.objects import CHANGES_FORMAT, FORMAT_MAX_BYTES, Changes, TensorChange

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


def _count(v: object, where: str, hi: int | None = None) -> int:
    if isinstance(v, bool | np.bool_) or not isinstance(v, int | np.integer):
        raise _bad(f"DeltaStats.{where} must be an int, got {type(v).__name__}")
    n = int(v)
    if n < 0 or (hi is not None and n > hi):
        top = "" if hi is None else f", at most {hi}"
        raise _bad(f"DeltaStats.{where} must be >= 0{top}, got {n}")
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
    """Exact statistics of one tensor edit (see :func:`delta_stats`).

    * ``numel``: the element count; ``changed``: elements whose bits differ;
    * ``max_abs_delta``: the largest ``|new - old|`` in float64 over changed elements that
      are finite on both sides (``0.0`` if there are none; ``inf`` only if a finite float64
      difference overflows);
    * ``old_rms``: the RMS in float64 of the finite old values (``0.0`` if there are none);
    * ``nonfinite_introduced``: whether ``nonfinite_introduced_count > 0``.

    The counts below are ``None`` when not recorded (statistics rebuilt from a stored
    :class:`~arah.store.objects.TensorChange`, which keeps only the fields above):

    * ``nonfinite_old`` / ``nonfinite_new``: non-finite elements of the old / new tensor;
    * ``nonfinite_introduced_count``: changed elements whose new value is non-finite, except
      a NaN replaced by another NaN (so finite -> NaN/inf, NaN -> inf and inf -> -inf count);
    * ``changed_finite``: changed elements finite on both sides (the ones
      ``max_abs_delta`` is taken over).
    """

    numel: int
    changed: int
    max_abs_delta: float
    old_rms: float
    nonfinite_introduced: bool
    nonfinite_old: int | None = None
    nonfinite_new: int | None = None
    nonfinite_introduced_count: int | None = None
    changed_finite: int | None = None

    def __post_init__(self) -> None:
        numel = _count(self.numel, "numel")
        changed = _count(self.changed, "changed", numel)
        mad = _nonneg_float(self.max_abs_delta, "max_abs_delta")
        rms = _nonneg_float(self.old_rms, "old_rms")
        if not isinstance(self.nonfinite_introduced, bool | np.bool_):
            raise _bad(
                "DeltaStats.nonfinite_introduced must be a bool, got "
                f"{type(self.nonfinite_introduced).__name__}"
            )
        introduced = bool(self.nonfinite_introduced)
        nf_old = (
            None
            if self.nonfinite_old is None
            else _count(self.nonfinite_old, "nonfinite_old", numel)
        )
        nf_new = (
            None
            if self.nonfinite_new is None
            else _count(self.nonfinite_new, "nonfinite_new", numel)
        )
        count = self.nonfinite_introduced_count
        n_intro = None if count is None else _count(count, "nonfinite_introduced_count", changed)
        cf = self.changed_finite
        n_cf = None if cf is None else _count(cf, "changed_finite", changed)
        if n_intro is not None and introduced != (n_intro > 0):
            raise _bad(
                f"DeltaStats.nonfinite_introduced is {introduced} but "
                f"nonfinite_introduced_count is {n_intro}"
            )
        if changed == 0 and (mad != 0.0 or introduced):
            raise _bad(
                "DeltaStats with changed == 0 must have max_abs_delta 0 and nothing introduced"
            )
        for name, value in (
            ("numel", numel),
            ("changed", changed),
            ("max_abs_delta", mad),
            ("old_rms", rms),
            ("nonfinite_introduced", introduced),
            ("nonfinite_old", nf_old),
            ("nonfinite_new", nf_new),
            ("nonfinite_introduced_count", n_intro),
            ("changed_finite", n_cf),
        ):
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
        nonfinite_introduced=acc.introduced > 0,
        nonfinite_old=acc.nonfinite_old,
        nonfinite_new=acc.nonfinite_new,
        nonfinite_introduced_count=acc.introduced,
        changed_finite=acc.changed_finite,
    )


# --------------------------------------------------------------------------- the alarm


@dataclass(frozen=True)
class AlarmPolicy:
    """The diff alarm: flags an edit that changes few elements by a large amount.

    It fires when the edit is both

    * **sparse**: ``0 < changed <= max(max_changed_elements,
      floor(max_changed_fraction * numel))``; and
    * **high**: it introduces non-finite values, or ``max_abs_delta > magnitude_ratio *
      old_rms``, or ``old_rms == 0`` while some finite element changed. (A repaired NaN,
      old non-finite and new finite, is never "high" by itself, so a NaN in the old value
      never makes the alarm fire.)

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
        finite_changed = s.changed_finite is None or s.changed_finite > 0
        high = (
            s.nonfinite_introduced
            or s.max_abs_delta > self.magnitude_ratio * s.old_rms
            or (s.old_rms == 0.0 and finite_changed)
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

    ``modified`` with the statistics when any bit changed; ``record_only`` (no statistics,
    no alarm) when the value is bit-identical. The non-finite counts are not stored (the
    ``arah-changes-v1`` format has no field for them). Raises
    :class:`~arah.errors.TransactionError` for an alarm on an unchanged value.
    """
    if stats.changed == 0:
        if alarm:
            raise _bad("an alarm cannot fire for a tensor whose value did not change")
        return TensorChange("record_only", stats.numel, None, None, None, None, False, overlays)
    return TensorChange(
        "modified",
        stats.numel,
        stats.changed,
        stats.max_abs_delta,
        stats.old_rms,
        stats.nonfinite_introduced,
        alarm,
        overlays,
    )


def build_changes(
    tensors: Mapping[str, TensorChange], *, max_bytes: int = FORMAT_MAX_BYTES[CHANGES_FORMAT]
) -> tuple[Changes, ...]:
    """Pack per-tensor changes into ``Changes`` objects, each at most ``max_bytes``.

    Names are sorted and packed greedily, so each part holds a contiguous range of sorted
    names, the parts come in name order, and the result depends only on ``tensors`` (not on
    its iteration order). An empty mapping gives one empty ``Changes``. Most commits fit in
    one part; a root commit of a model with more than about 80,000 tensors needs several.
    ``max_bytes`` (default and maximum: the store's ``arah-changes-v1`` cap) exists for
    tests. Raises :class:`~arah.errors.TransactionError` (``edit.stats``) for a bad entry,
    a bad ``max_bytes`` or one entry larger than ``max_bytes``.
    """
    cap = FORMAT_MAX_BYTES[CHANGES_FORMAT]
    empty = Changes({})
    base = len(empty.to_bytes())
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
    if not tensors:
        return (empty,)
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
    parts.append(Changes(current))
    return tuple(parts)
