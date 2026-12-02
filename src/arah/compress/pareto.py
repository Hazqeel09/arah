"""Pareto format search with exact error, Chebyshev scalarization, hypervolume, and outcome capture.

Implements INH 7a Task 14 together with binding Amendments E, F, and I:

* :func:`candidate_table`: streams one donor tensor at a time under one outer
  :func:`~arah._fpenv.exact_fp` guard, computing exact packed bytes and exact dyadic
  relative Frobenius squared error ``rel_fro_sq``. Multiple :class:`LowRank` candidates
  for the same 2-D tensor share **one** SVD and record the approximate Eckart--Young
  relative Frobenius error floor (Amendment E). :class:`Drop` is refused unless a
  :class:`~arah.reach.ReachReport` certifies the tensor as ``never_read``. Optional
  measured per-layer latency (``latency_ms``) enters the table for 3-objective Pareto
  search (Amendment I).
* :func:`frontier`: prunes strictly dominated candidates per tensor, merges exact
  rational (:class:`fractions.Fraction`) lower convex hulls, and runs augmented
  Chebyshev scalarization over ``(bytes, weighted_error[, latency_ms])`` so non-convex
  Pareto-optimal allocations missed by linear weighted sums are discovered (Amendment E).
  Selects diverse frontier arms by exact 2-D / 3-D :func:`hypervolume` contribution,
  always including the baseline replica when ``include_replica=True``. Non-``None``
  sensitivity weights require a :class:`~arah.meter.DatasetRef` with
  ``role="calibration"``.
* :func:`random_allocation`: deterministic matched-bytes-per-layer (``±1`` tensor)
  random control arm using a dedicated local RNG.
* :func:`measure`: enforces :func:`~arah.meter.check_roles` between selection and
  evaluation probes, meters root forwards through :class:`~arah.meter.ForwardMeter`,
  records selection queries in :class:`~arah.meter.ExposureLedger`, and labels every
  outcome ``"fidelity-to-donor"`` (never ``"accuracy"``).
* :func:`select`: applies the selection rule strictly to ``fidelity_sel`` only (never
  reading evaluation outcomes), falls back to the replica when no frontier point
  dominates replica beyond ``noise_units``, and computes evaluation ``capture_fraction``
  with a deterministic cluster-bootstrap 95% CI, both Gaussian
  ``sigma * sqrt(2 * ln(K))`` and distribution-free ``sigma * sqrt(K - 1)``
  winner's-curse deflations (Amendments E & F), optional generator solvability rate and
  conditional capture fraction (Amendment I), hypervolume, DoF ledger, exposure label,
  ``config_digest`` bound to ``picked.alloc_digest``, and ``rule_hash``.
* :func:`module_sensitivity`: leave-one-module-restored causal sensitivity attribution
  on selection/calibration probes (refusing evaluation/holdout roles; Amendment I).
"""

from __future__ import annotations

import inspect
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn

from arah._canonical import canonical_digest, canonical_dumps
from arah._exact import Dyadic, exact_sum_sq
from arah._fpenv import check_dgemm, exact_fp
from arah._util import HEX64_RE
from arah.compress.error import exact_error
from arah.compress.formats import (
    AliasOf,
    Cast,
    Drop,
    Int4Group,
    Int8Channel,
    Int8Group,
    Keep,
    LowRank,
    MethodClass,
    PackedTensors,
    TensorFormat,
    _cast_exact_compress,
    _check_format,
    _refuse_nonfinite_tensor,
    bytes_of,
    format_from_json,
    pack,
)
from arah.compress.plan import CompressionPlan
from arah.donor.lazy import _clear_exc_frames
from arah.errors import (
    ArahError,
    BudgetError,
    CanonicalFormError,
    CompressionError,
    ResidentBudgetError,
    RoleError,
)
from arah.meter import (
    DatasetRef,
    DoFLedger,
    ExposureLabel,
    ExposureLedger,
    ForwardMeter,
    check_roles,
)
from arah.reach import ReachReport
from arah.tensor_id import TensorSpec, dtype_from_name

if TYPE_CHECKING:
    from arah.donor._safetensors import TensorInfo

__all__ = [
    "ALLOCATION_FORMAT",
    "CANDIDATE_TABLE_FORMAT",
    "SELECTION_FORMAT",
    "Allocation",
    "ArmOutcome",
    "CandidateRow",
    "CandidateTable",
    "FormatSelection",
    "SelectionRule",
    "WaterFillingResult",
    "candidate_table",
    "frontier",
    "hypervolume",
    "measure",
    "module_sensitivity",
    "random_allocation",
    "select",
    "water_filling_bit_allocation",
]

CANDIDATE_TABLE_FORMAT = "arah-candidate-table-v1"
"""Canonical ``format`` tag for :class:`CandidateTable` JSON and digests."""

ALLOCATION_FORMAT = "arah-pareto-allocation-v1"
"""Canonical ``format`` tag for :class:`Allocation` JSON and ``config_digest``."""

SELECTION_FORMAT = "arah-format-selection-v1"
"""Canonical ``format`` tag for :class:`FormatSelection` JSON."""

SelectionRule = Literal["min_bytes_no_worse_than_replica"]

_ZERO = Dyadic(0, 0)
_ONE = Dyadic(1, 0)
_METHOD_CLASSES: frozenset[str] = frozenset({"closed_form", "calibrated", "fitted"})
_EXPOSURE_LABELS: frozenset[str] = frozenset({"held-out", "fresh-to-author", "session-unverified"})
_SELECTION_RULES: frozenset[str] = frozenset({"min_bytes_no_worse_than_replica"})
_FIDELITY_LABEL: Literal["fidelity-to-donor"] = "fidelity-to-donor"
_APPROX_LABEL = "approximate"
_CHEBYSHEV_RHO = 1e-9
_EXACT_DP_MAX_STATES = 2048

_ROW_KEYS = frozenset(
    {
        "name",
        "fmt",
        "bytes",
        "rel_fro_sq",
        "eckart_young_floor",
        "eckart_young_label",
        "latency_ms",
        "method_class",
        "shape",
    }
)
_TABLE_KEYS = frozenset({"format", "donor_digest", "rows", "digest"})
_ALLOC_KEYS = frozenset(
    {
        "format",
        "assignments",
        "total_bytes",
        "total_weighted_error",
        "total_latency_ms",
        "config_digest",
        "calibrated",
        "calibration_ref",
    }
)
_ARM_KEYS = frozenset(
    {
        "name",
        "alloc_digest",
        "bytes",
        "latency_ms",
        "fidelity_sel",
        "fidelity_eval_by_cluster",
        "forwards_used",
        "label",
    }
)
_SELECTION_KEYS = frozenset(
    {
        "format",
        "rule",
        "rule_hash",
        "picked",
        "arms",
        "oracle_arm",
        "random_arm",
        "capture_fraction",
        "capture_ci_95",
        "deflated_capture_gaussian",
        "deflated_capture_dist_free",
        "oracle_deflated_gaussian",
        "oracle_deflated_dist_free",
        "selection_score_deflated_gaussian",
        "selection_score_deflated_dist_free",
        "selection_k",
        "generator_solvable_rate",
        "conditional_capture_fraction",
        "hypervolume",
        "fell_back_to_replica",
        "dof_ledger",
        "exposure_label",
        "config_digest",
    }
)


# --------------------------------------------------------------------------------------
# Shared validation helpers


def _err(
    message: str,
    *,
    code: str = "compress.pareto",
    path: str | None = None,
    hint: str | None = None,
) -> CompressionError:
    return CompressionError(message, code=code, path=path, hint=hint)


def _norm_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _safe_fsum(vals: Iterable[float], what: str) -> float:
    try:
        total = math.fsum(vals)
    except OverflowError:
        raise _err(f"{what} overflows float64", code="compress.overflow") from None
    if not math.isfinite(total):
        raise _err(f"{what} overflows float64", code="compress.overflow")
    return _norm_zero(total)


def _check_finite_result(val: float, what: str) -> float:
    if not math.isfinite(val):
        raise _err(f"{what} overflows float64", code="compress.overflow")
    return val


def _safe_float_int(n: int, what: str) -> float:
    try:
        val = float(n)
    except OverflowError:
        raise _err(f"{what} overflows float64", code="compress.overflow") from None
    if not math.isfinite(val):
        raise _err(f"{what} overflows float64", code="compress.overflow")
    return val


def _check_tensor_name(v: object, what: str, *, strict_json: bool = False) -> str:
    """Validate a donor tensor name or module prefix (allows ``""``; forbids NUL / surrogates)."""
    if type(v) is not str or "\x00" in v:
        msg = f"{what} must be a string without NUL bytes, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.pareto")
        raise _err(msg, path=what)
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        msg = f"{what} contains a lone surrogate; must be valid UTF-8"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.pareto") from None
        raise _err(msg, path=what) from None
    return v


def _check_nonempty_str(v: object, what: str, *, strict_json: bool = False) -> str:
    if type(v) is not str or not v or "\x00" in v:
        msg = f"{what} must be a non-empty string without NUL bytes, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.pareto")
        raise _err(msg, path=what)
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        msg = f"{what} contains a lone surrogate; must be valid UTF-8"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.pareto") from None
        raise _err(msg, path=what) from None
    return v


def _check_opt_shape(v: object, what: str, *, strict_json: bool = False) -> tuple[int, ...] | None:
    if v is None:
        return None
    if strict_json:
        if type(v) is not list:
            raise CanonicalFormError(
                f"{what} must be a JSON list of non-negative ints or null, got {v!r}",
                code="compress.pareto",
            )
    elif isinstance(v, (str, bytes)) or not isinstance(v, Sequence):
        raise _err(
            f"{what} must be a sequence of non-negative ints or None, got {v!r}",
            path=what,
        )
    dims: list[int] = []
    for idx, dim in enumerate(v):
        dims.append(_check_nonneg_int(dim, f"{what}[{idx}]", strict_json=strict_json))
    return tuple(dims)


def _check_hex64(v: object, what: str, *, strict_json: bool = False) -> str:
    if type(v) is not str or not HEX64_RE.fullmatch(v):
        msg = f"{what} must be 64 lowercase hex characters, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.pareto")
        raise _err(msg, path=what)
    return v


def _check_nonneg_int(v: object, what: str, *, strict_json: bool = False) -> int:
    if type(v) is not int or v < 0:
        msg = f"{what} must be a non-negative int (not bool), got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.pareto")
        raise _err(msg, path=what)
    return v


def _check_pos_int(v: object, what: str, *, strict_json: bool = False) -> int:
    if type(v) is not int or v < 1:
        msg = f"{what} must be a positive int (not bool), got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.pareto")
        raise _err(msg, path=what)
    return v


def _check_finite_float(
    v: object,
    what: str,
    *,
    nonneg: bool = False,
    strict_json: bool = False,
) -> float:
    if strict_json:
        if type(v) is not float:
            raise CanonicalFormError(f"{what} must be a float, got {v!r}", code="compress.pareto")
        val = v
    else:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise _err(f"{what} must be a finite float, got {v!r}", path=what)
        try:
            val = float(v)
        except OverflowError as exc:
            raise _err(f"{what} overflows float64", code="compress.overflow", path=what) from exc
    if not math.isfinite(val):
        msg = f"{what} must be finite, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.pareto")
        raise _err(msg, path=what)
    if val == 0.0 and math.copysign(1.0, val) < 0.0:
        if strict_json:
            raise CanonicalFormError(
                f"{what} cannot be negative zero (-0.0)", code="compress.pareto"
            )
        val = 0.0
    if nonneg and val < 0.0:
        msg = f"{what} must be >= 0.0, got {v!r}"
        if strict_json:
            raise CanonicalFormError(msg, code="compress.pareto")
        raise _err(msg, path=what)
    return val


def _check_opt_nonneg_float(v: object, what: str, *, strict_json: bool = False) -> float | None:
    if v is None:
        return None
    return _check_finite_float(v, what, nonneg=True, strict_json=strict_json)


def _check_opt_finite_float(v: object, what: str, *, strict_json: bool = False) -> float | None:
    if v is None:
        return None
    return _check_finite_float(v, what, nonneg=False, strict_json=strict_json)


def _module_prefix_of(name: str) -> str:
    return name.rsplit(".", 1)[0] if "." in name else ""


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile on a non-empty sorted sequence of finite floats."""
    n = len(sorted_vals)
    if n == 1:
        return _norm_zero(sorted_vals[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = min(n - 1, lo + 1)
    a = sorted_vals[lo]
    b = sorted_vals[hi]
    if lo == hi or a == b:
        return _norm_zero(a)
    frac = pos - lo
    return _norm_zero(a + (b - a) * frac)


def _row_sort_key(row: CandidateRow) -> tuple[str, str]:
    return (row.name, canonical_dumps(row.fmt.to_json()))


def _exact_rel_fro_sq(err_fro_sq: Dyadic, ref_fro_sq: Dyadic) -> Dyadic:
    """Exact (or conservatively upper-rounded to 1 ULP) dyadic ``||W_hat - W||_F^2 / ||W||_F^2``."""
    if err_fro_sq.is_zero():
        return _ZERO
    if ref_fro_sq.is_zero():
        raise _err(
            "cannot compute relative Frobenius squared error for an all-zero donor tensor "
            "with nonzero approximation error",
            code="compress.zero_division",
        )
    if err_fro_sq == ref_fro_sq:
        return _ONE
    _, ratio_up = err_fro_sq.ratio(ref_fro_sq)
    if not math.isfinite(ratio_up):
        raise _err(
            "relative Frobenius squared error overflows float64",
            code="compress.overflow",
        )
    return Dyadic.from_float(ratio_up)


# --------------------------------------------------------------------------------------
# CandidateRow & CandidateTable


@dataclass(frozen=True, slots=True)
class CandidateRow:
    """One evaluated ``(tensor, format)`` candidate in a :class:`CandidateTable`."""

    name: str
    fmt: TensorFormat
    bytes: int
    rel_fro_sq: Dyadic
    eckart_young_floor: float | None = None
    eckart_young_label: str | None = None
    latency_ms: float | None = None
    method_class: MethodClass = "closed_form"
    shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        name = _check_tensor_name(self.name, "CandidateRow.name")
        fmt = _check_format(self.fmt)
        nbytes = _check_nonneg_int(self.bytes, "CandidateRow.bytes")
        if not isinstance(self.rel_fro_sq, Dyadic) or self.rel_fro_sq < _ZERO:
            raise _err(
                f"CandidateRow.rel_fro_sq must be a non-negative Dyadic, got {self.rel_fro_sq!r}",
                path="CandidateRow.rel_fro_sq",
            )
        ey = _check_opt_nonneg_float(self.eckart_young_floor, "CandidateRow.eckart_young_floor")
        ey_label = self.eckart_young_label
        if ey is not None:
            if ey_label is None:
                ey_label = _APPROX_LABEL
            elif type(ey_label) is not str or ey_label != _APPROX_LABEL:
                raise _err(
                    f"CandidateRow.eckart_young_label must be {_APPROX_LABEL!r} when "
                    f"eckart_young_floor is set, got {ey_label!r}",
                    path="CandidateRow.eckart_young_label",
                )
        elif ey_label is not None:
            raise _err(
                f"CandidateRow.eckart_young_label must be None when eckart_young_floor is None, "
                f"got {ey_label!r}",
                path="CandidateRow.eckart_young_label",
            )
        lat = _check_opt_nonneg_float(self.latency_ms, "CandidateRow.latency_ms")
        mc = self.method_class
        if type(mc) is not str or mc not in _METHOD_CLASSES:
            raise _err(
                f"CandidateRow.method_class must be one of {sorted(_METHOD_CLASSES)}, got {mc!r}",
                path="CandidateRow.method_class",
            )
        shape = _check_opt_shape(self.shape, "CandidateRow.shape")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "fmt", fmt)
        object.__setattr__(self, "bytes", nbytes)
        object.__setattr__(self, "eckart_young_floor", ey)
        object.__setattr__(self, "eckart_young_label", ey_label)
        object.__setattr__(self, "latency_ms", lat)
        object.__setattr__(self, "shape", shape)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "fmt": self.fmt.to_json(),
            "bytes": self.bytes,
            "rel_fro_sq": self.rel_fro_sq.to_json(),
            "eckart_young_floor": self.eckart_young_floor,
            "eckart_young_label": self.eckart_young_label,
            "latency_ms": self.latency_ms,
            "method_class": self.method_class,
            "shape": None if self.shape is None else list(self.shape),
        }

    @classmethod
    def from_json(cls, d: object) -> CandidateRow:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.CanonicalFormError`."""
        if not isinstance(d, Mapping) or set(d) != _ROW_KEYS:
            raise CanonicalFormError(
                f"CandidateRow JSON requires exact keys {sorted(_ROW_KEYS)}, got {d!r:.200}",
                code="compress.pareto",
            )
        name = _check_tensor_name(d["name"], "CandidateRow.name", strict_json=True)
        fmt = format_from_json(d["fmt"])
        nbytes = _check_nonneg_int(d["bytes"], "CandidateRow.bytes", strict_json=True)
        rel = Dyadic.from_json(d["rel_fro_sq"])
        if rel < _ZERO:
            raise CanonicalFormError(
                f"CandidateRow.rel_fro_sq must be non-negative, got {rel!r}",
                code="compress.pareto",
            )
        ey = _check_opt_nonneg_float(
            d["eckart_young_floor"], "CandidateRow.eckart_young_floor", strict_json=True
        )
        ey_label = d["eckart_young_label"]
        if ey is not None:
            if type(ey_label) is not str or ey_label != _APPROX_LABEL:
                raise CanonicalFormError(
                    f"CandidateRow.eckart_young_label must be {_APPROX_LABEL!r} when "
                    f"eckart_young_floor is set, got {ey_label!r}",
                    code="compress.pareto",
                )
        elif ey_label is not None:
            raise CanonicalFormError(
                "CandidateRow.eckart_young_label must be null when eckart_young_floor is null",
                code="compress.pareto",
            )
        lat = _check_opt_nonneg_float(d["latency_ms"], "CandidateRow.latency_ms", strict_json=True)
        mc = d["method_class"]
        if type(mc) is not str or mc not in _METHOD_CLASSES:
            raise CanonicalFormError(
                f"CandidateRow.method_class must be one of {sorted(_METHOD_CLASSES)}, got {mc!r}",
                code="compress.pareto",
            )
        shape = _check_opt_shape(d["shape"], "CandidateRow.shape", strict_json=True)
        return cls(
            name=name,
            fmt=fmt,
            bytes=nbytes,
            rel_fro_sq=rel,
            eckart_young_floor=ey,
            eckart_young_label=ey_label,
            latency_ms=lat,
            method_class=mc,  # type: ignore[arg-type]
            shape=shape,
        )


def _table_digest(donor_digest: str, rows: Sequence[CandidateRow]) -> str:
    return canonical_digest(
        {
            "format": CANDIDATE_TABLE_FORMAT,
            "donor_digest": donor_digest,
            "rows": [r.to_json() for r in rows],
        }
    )


@dataclass(frozen=True, slots=True)
class CandidateTable:
    """Canonical table of evaluated ``(tensor, format)`` candidate rows for one donor."""

    donor_digest: str
    rows: tuple[CandidateRow, ...]
    digest: str = ""

    def __post_init__(self) -> None:
        dd = _check_hex64(self.donor_digest, "CandidateTable.donor_digest")
        if isinstance(self.rows, (str, bytes)) or not isinstance(self.rows, Sequence):
            raise _err(
                f"CandidateTable.rows must be a sequence of CandidateRow, "
                f"got {type(self.rows).__name__}",
                path="CandidateTable.rows",
            )
        checked: list[CandidateRow] = []
        seen_pairs: set[tuple[str, str]] = set()
        seen_shapes: dict[str, tuple[int, ...] | None] = {}
        lat_present: bool | None = None
        for idx, row in enumerate(self.rows):
            if not isinstance(row, CandidateRow):
                raise _err(
                    f"CandidateTable.rows[{idx}] must be a CandidateRow, got {type(row).__name__}",
                    path=f"CandidateTable.rows[{idx}]",
                )
            key = _row_sort_key(row)
            if key in seen_pairs:
                raise _err(
                    f"CandidateTable has duplicate candidate ({row.name!r}, {row.fmt!r})",
                    path=row.name,
                )
            seen_pairs.add(key)
            if row.name in seen_shapes:
                if seen_shapes[row.name] != row.shape:
                    raise _err(
                        f"CandidateTable has inconsistent shapes for tensor {row.name!r}: "
                        f"{seen_shapes[row.name]!r} vs {row.shape!r}",
                        path=row.name,
                    )
            else:
                seen_shapes[row.name] = row.shape
            has_lat = row.latency_ms is not None
            if lat_present is None:
                lat_present = has_lat
            elif lat_present != has_lat:
                raise _err(
                    "CandidateTable rows must either all have latency_ms or all have "
                    "latency_ms=None (mixed latency is not permitted)",
                    path=row.name,
                )
            checked.append(row)
        if not checked:
            raise _err("CandidateTable must contain at least one CandidateRow", path="rows")
        ordered = tuple(sorted(checked, key=_row_sort_key))
        expected = _table_digest(dd, ordered)
        if self.digest == "":
            dig = expected
        else:
            dig = _check_hex64(self.digest, "CandidateTable.digest")
            if dig != expected:
                raise _err(
                    f"CandidateTable.digest {dig!r} does not match canonical digest {expected!r}",
                    path="CandidateTable.digest",
                )
        object.__setattr__(self, "donor_digest", dd)
        object.__setattr__(self, "rows", ordered)
        object.__setattr__(self, "digest", dig)

    @property
    def has_latency(self) -> bool:
        """Whether every candidate row carries a measured ``latency_ms``."""
        return self.rows[0].latency_ms is not None

    def tensor_names(self) -> tuple[str, ...]:
        """Sorted unique tensor names present in this table."""
        return tuple(dict.fromkeys(r.name for r in self.rows))

    def rows_for(self, name: str) -> tuple[CandidateRow, ...]:
        """All candidate rows for tensor ``name`` in canonical order."""
        return tuple(r for r in self.rows if r.name == name)

    def to_json(self) -> dict[str, Any]:
        return {
            "format": CANDIDATE_TABLE_FORMAT,
            "donor_digest": self.donor_digest,
            "rows": [r.to_json() for r in self.rows],
            "digest": self.digest,
        }

    @classmethod
    def from_json(cls, d: object) -> CandidateTable:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.CanonicalFormError`."""
        if not isinstance(d, Mapping) or set(d) != _TABLE_KEYS:
            raise CanonicalFormError(
                f"CandidateTable JSON requires exact keys {sorted(_TABLE_KEYS)}, got {d!r:.200}",
                code="compress.pareto",
            )
        if d["format"] != CANDIDATE_TABLE_FORMAT:
            raise CanonicalFormError(
                f"CandidateTable JSON requires format {CANDIDATE_TABLE_FORMAT!r}, "
                f"got {d['format']!r}",
                code="compress.pareto",
            )
        dd = _check_hex64(d["donor_digest"], "CandidateTable.donor_digest", strict_json=True)
        raw_rows = d["rows"]
        if type(raw_rows) is not list or not raw_rows:
            raise CanonicalFormError(
                "CandidateTable.rows must be a non-empty JSON list",
                code="compress.pareto",
            )
        rows = tuple(CandidateRow.from_json(r) for r in raw_rows)
        ordered = tuple(sorted(rows, key=_row_sort_key))
        if rows != ordered:
            raise CanonicalFormError(
                "CandidateTable.rows are not in canonical sorted order",
                code="compress.pareto",
            )
        dig = _check_hex64(d["digest"], "CandidateTable.digest", strict_json=True)
        try:
            return cls(donor_digest=dd, rows=rows, digest=dig)
        except CompressionError as exc:
            raise CanonicalFormError(str(exc), code="compress.pareto") from None


def _is_format_applicable(fmt: TensorFormat, spec: TensorSpec) -> bool:
    """Return whether ``fmt`` is structurally valid for a tensor with ``spec``."""
    shape = spec.shape
    is_float = spec.dtype.is_floating_point
    if isinstance(fmt, Keep):
        if spec.dtype.is_complex:
            return False
        return is_float or fmt.compute_dtype is None
    if isinstance(fmt, Drop):
        return is_float
    if isinstance(fmt, AliasOf):
        return True
    if not is_float:
        return False
    if isinstance(fmt, Cast):
        return True
    if isinstance(fmt, Int8Channel):
        return fmt.axis < len(shape)
    if isinstance(fmt, (Int8Group, Int4Group)):
        return len(shape) >= 1
    if isinstance(fmt, LowRank):
        return len(shape) == 2 and fmt.rank <= min(shape[0], shape[1])
    return False  # pragma: no cover


def _eval_latency(
    latency_fn: Callable[[str, TensorFormat, TensorInfo], float] | None,
    name: str,
    fmt: TensorFormat,
    info: TensorInfo,
) -> float | None:
    if latency_fn is None:
        return None
    try:
        raw = latency_fn(name, fmt, info)
    except ArahError:
        raise
    except Exception as exc:
        raise _err(
            f"latency_fn raised {type(exc).__name__} on ({name!r}, {fmt!r}): {exc}",
            code="compress.latency",
            path=name,
        ) from exc
    return _check_finite_float(raw, f"latency_fn({name!r}, {fmt.kind!r})", nonneg=True)


def _pack_lowrank_from_svd(
    fmt: LowRank,
    u_svd: torch.Tensor,
    s_svd: torch.Tensor,
    vh_svd: torch.Tensor,
) -> PackedTensors:
    """Build exact :class:`LowRank` packed factors from a precomputed full SVD."""
    r = fmt.rank
    sqrt_s = torch.sqrt(s_svd[:r].clamp(min=0.0))
    u64 = u_svd[:, :r] * sqrt_s.unsqueeze(0)
    v64 = sqrt_s.unsqueeze(1) * vh_svd[:r, :]
    if not (bool(u64.isfinite().all()) and bool(v64.isfinite().all())):
        raise _err(
            "LowRank factor scaling produced non-finite values",
            code="compress.overflow",
        )
    ft = dtype_from_name(fmt.factor_dtype)
    u_f = _cast_exact_compress(u64, ft, "LowRank U")
    v_f = _cast_exact_compress(v64, ft, "LowRank V")
    return PackedTensors({"u": u_f, "v": v_f})


def _eckart_young_floor(
    s_vals: Sequence[float],
    s_max: float,
    total_scaled_sq: float,
    rank: int,
) -> float:
    """Scale-invariant approximate Eckart--Young relative Frobenius floor."""
    if s_max <= 0.0 or total_scaled_sq <= 0.0 or rank >= len(s_vals):
        return 0.0
    tail = s_vals[rank:]
    t_max = max(tail)
    if t_max <= 0.0:
        return 0.0
    tail_scaled_sq = math.fsum((s / t_max) ** 2 for s in tail)
    ratio = (t_max / s_max) * math.sqrt(tail_scaled_sq / total_scaled_sq)
    return _norm_zero(max(0.0, min(1.0, ratio)))


def candidate_table(
    plan: CompressionPlan,
    formats: Sequence[TensorFormat],
    *,
    reach: ReachReport | None = None,
    budget_bytes: int | None = None,
    latency_fn: Callable[[str, TensorFormat, TensorInfo], float] | None = None,
) -> CandidateTable:
    """Evaluate exact bytes and exact dyadic error for every applicable ``(tensor, format)``.

    * :class:`Drop` is permitted **only** for tensors listed in ``reach.never_read``; passing
      :class:`Drop` without ``reach`` raises :class:`~arah.errors.CompressionError`.
    * Tensors already assigned :class:`AliasOf` in ``plan`` stay deduplicated (0 bytes, 0 error).
    * Streams one tensor at a time through ``plan.donor.view(name)`` under one outer
      :func:`~arah._fpenv.exact_fp` guard, releasing views (and clearing unwound exception
      frames on error) so ``plan.donor.resident_bytes() == 0`` on exit.
    * When multiple :class:`LowRank` formats apply to a 2-D tensor, computes **one** SVD per
      tensor and records each rank's approximate Eckart--Young error floor (Amendment E).
    """
    if not isinstance(plan, CompressionPlan):
        raise _err(
            f"candidate_table() requires a CompressionPlan, got {type(plan).__name__}",
            path="plan",
        )
    donor = plan.donor
    donor._check_open()

    if isinstance(formats, (str, bytes)) or not isinstance(formats, Sequence) or not formats:
        raise _err(
            "candidate_table() requires a non-empty sequence of TensorFormat",
            path="formats",
        )
    dedup_formats: list[TensorFormat] = []
    seen_fmts: set[str] = set()
    has_drop = False
    for idx, raw_fmt in enumerate(formats):
        fmt = _check_format(raw_fmt)
        if isinstance(fmt, AliasOf):
            raise _err(
                f"formats[{idx}] cannot be AliasOf; deduplicate aliases on the plan with "
                "plan.dedup_exact() instead",
                code="compress.format",
                path=f"formats[{idx}]",
            )
        if isinstance(fmt, Drop):
            has_drop = True
        fkey = canonical_dumps(fmt.to_json())
        if fkey not in seen_fmts:
            seen_fmts.add(fkey)
            dedup_formats.append(fmt)

    if reach is not None and not isinstance(reach, ReachReport):
        raise _err(
            f"reach must be a ReachReport or None, got {type(reach).__name__}",
            path="reach",
        )
    if has_drop and reach is None:
        raise _err(
            "Drop format requires a ReachReport certifying never_read tensors",
            code="compress.drop",
            path="reach",
            hint="pass reach=trace_reach(...) so Drop is restricted strictly to reach.never_read",
        )
    never_read: frozenset[str] = frozenset(reach.never_read) if reach is not None else frozenset()

    if budget_bytes is not None:
        _check_pos_int(budget_bytes, "budget_bytes")
    if latency_fn is not None and not callable(latency_fn):
        raise _err(
            f"latency_fn must be callable or None, got {type(latency_fn).__name__}",
            code="compress.latency",
            path="latency_fn",
        )

    if not plan.active_names:
        raise _err("CompressionPlan has no active tensors to evaluate", path="plan")

    assignments = plan.assignments
    rows: list[CandidateRow] = []

    with exact_fp(user_code=False):
        for name in plan.active_names:
            info = donor.info(name)
            spec = TensorSpec(info.shape, info.dtype)

            existing = assignments.get(name)
            if isinstance(existing, AliasOf):
                lat = _eval_latency(latency_fn, name, existing, info)
                rows.append(
                    CandidateRow(
                        name=name,
                        fmt=existing,
                        bytes=0,
                        rel_fro_sq=_ZERO,
                        eckart_young_floor=None,
                        eckart_young_label=None,
                        latency_ms=lat,
                        method_class=existing.method_class,
                        shape=tuple(info.shape),
                    )
                )
                continue

            applicable: list[TensorFormat] = []
            for fmt in dedup_formats:
                if isinstance(fmt, Drop):
                    if name not in never_read:
                        continue
                    if not _is_format_applicable(fmt, spec):
                        continue
                    applicable.append(fmt)
                elif _is_format_applicable(fmt, spec):
                    applicable.append(fmt)

            if not applicable:
                hint = (
                    "Drop is only allowed for tensors in reach.never_read; include Keep() or "
                    "another format for reached tensors"
                    if has_drop and name not in never_read
                    else f"include a format compatible with {spec.dtype}{spec.shape} (e.g. Keep())"
                )
                raise _err(
                    f"no candidate format in formats is applicable to tensor {name!r} "
                    f"({spec.dtype}{spec.shape})",
                    code="compress.drop"
                    if (has_drop and name not in never_read)
                    else "compress.pareto",
                    path=name,
                    hint=hint,
                )

            if budget_bytes is not None and donor.resident_bytes() + info.nbytes > budget_bytes:
                raise ResidentBudgetError(
                    f"viewing tensor {name!r} ({info.nbytes} bytes) would exceed "
                    f"candidate_table budget_bytes={budget_bytes} "
                    f"(currently resident: {donor.resident_bytes()} bytes)",
                    path=name,
                )

            w_view = donor.view(name)
            w64: torch.Tensor | None = None
            u_svd: torch.Tensor | None = None
            s_svd: torch.Tensor | None = None
            vh_svd: torch.Tensor | None = None
            packed: PackedTensors | None = None
            try:
                if w_view.dtype.is_floating_point:
                    _refuse_nonfinite_tensor(w_view, f"candidate_table ({name})")
                    ref_fro_sq = exact_sum_sq(w_view)
                else:
                    ref_fro_sq = _ZERO

                lowrank_fmts = [f for f in applicable if isinstance(f, LowRank)]
                s_vals: list[float] = []
                s_max = 0.0
                total_scaled_sq = 0.0
                if lowrank_fmts:
                    w64 = w_view.detach().to(
                        "cpu", dtype=torch.float64, copy=True, memory_format=torch.contiguous_format
                    )
                    check_dgemm("cpu")
                    try:
                        u_svd, s_svd, vh_svd = torch.linalg.svd(w64, full_matrices=False)
                    except RuntimeError as exc:
                        raise _err(
                            f"LowRank SVD failed on {name!r}: {exc}",
                            code="compress.svd",
                            path=name,
                        ) from None
                    if not (
                        bool(s_svd.isfinite().all())
                        and bool(u_svd.isfinite().all())
                        and bool(vh_svd.isfinite().all())
                    ):
                        raise _err(
                            f"LowRank SVD produced non-finite singular values/vectors on {name!r}",
                            code="compress.overflow",
                            path=name,
                        )
                    if s_svd.numel() > 0:
                        s_max = float(s_svd[0].item())
                    if s_max > 0.0:
                        scaled = s_svd / s_max
                        s_vals = s_svd.tolist()
                        total_scaled_sq = math.fsum((scaled * scaled).tolist())

                row_shape = tuple(info.shape)
                for fmt in applicable:
                    nbytes = bytes_of(fmt, spec)
                    lat = _eval_latency(latency_fn, name, fmt, info)
                    if isinstance(fmt, LowRank):
                        assert u_svd is not None
                        assert s_svd is not None
                        assert vh_svd is not None
                        packed = _pack_lowrank_from_svd(fmt, u_svd, s_svd, vh_svd)
                        err = exact_error(w_view, fmt, packed)
                        rel_sq = _exact_rel_fro_sq(err.norms.fro_sq, ref_fro_sq)
                        ey_floor = _eckart_young_floor(s_vals, s_max, total_scaled_sq, fmt.rank)
                        rows.append(
                            CandidateRow(
                                name=name,
                                fmt=fmt,
                                bytes=nbytes,
                                rel_fro_sq=rel_sq,
                                eckart_young_floor=ey_floor,
                                eckart_young_label=_APPROX_LABEL,
                                latency_ms=lat,
                                method_class=fmt.method_class,
                                shape=row_shape,
                            )
                        )
                        packed = None
                    else:
                        packed = pack(fmt, w_view)
                        err = exact_error(w_view, fmt, packed)
                        rel_sq = _exact_rel_fro_sq(err.norms.fro_sq, ref_fro_sq)
                        rows.append(
                            CandidateRow(
                                name=name,
                                fmt=fmt,
                                bytes=nbytes,
                                rel_fro_sq=rel_sq,
                                eckart_young_floor=None,
                                eckart_young_label=None,
                                latency_ms=lat,
                                method_class=fmt.method_class,
                                shape=row_shape,
                            )
                        )
                        packed = None
            except BaseException as exc:
                del w_view, w64, u_svd, s_svd, vh_svd, packed
                _clear_exc_frames(exc)
                raise
            else:
                del w_view, w64, u_svd, s_svd, vh_svd, packed

    return CandidateTable(donor_digest=donor.digest, rows=tuple(rows))


# --------------------------------------------------------------------------------------
# Allocation


def _allocation_digest(
    assignments: Mapping[str, TensorFormat],
    total_bytes: int,
    total_weighted_error: Dyadic,
    total_latency_ms: float | None,
    calibrated: bool,
    calibration_ref: DatasetRef | None,
) -> str:
    return canonical_digest(
        {
            "format": ALLOCATION_FORMAT,
            "assignments": {k: v.to_json() for k, v in sorted(assignments.items())},
            "total_bytes": total_bytes,
            "total_weighted_error": total_weighted_error.to_json(),
            "total_latency_ms": total_latency_ms,
            "calibrated": calibrated,
            "calibration_ref": None if calibration_ref is None else calibration_ref.to_json(),
        }
    )


@dataclass(frozen=True, slots=True)
class Allocation:
    """One per-tensor format allocation with exact total bytes, error, latency, and digest."""

    assignments: Mapping[str, TensorFormat]
    total_bytes: int
    total_weighted_error: Dyadic
    total_latency_ms: float | None = None
    config_digest: str = ""
    calibrated: bool = False
    calibration_ref: DatasetRef | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.assignments, Mapping) or not self.assignments:
            raise _err(
                "Allocation.assignments must be a non-empty mapping of name -> TensorFormat",
                path="Allocation.assignments",
            )
        clean: dict[str, TensorFormat] = {}
        for k, v in sorted(self.assignments.items()):
            name = _check_tensor_name(k, "Allocation.assignments key")
            clean[name] = _check_format(v)
        nbytes = _check_nonneg_int(self.total_bytes, "Allocation.total_bytes")
        if not isinstance(self.total_weighted_error, Dyadic) or self.total_weighted_error < _ZERO:
            raise _err(
                f"Allocation.total_weighted_error must be a non-negative Dyadic, "
                f"got {self.total_weighted_error!r}",
                path="Allocation.total_weighted_error",
            )
        lat = _check_opt_nonneg_float(self.total_latency_ms, "Allocation.total_latency_ms")
        if type(self.calibrated) is not bool:
            raise _err(
                f"Allocation.calibrated must be a bool, got {self.calibrated!r}",
                path="Allocation.calibrated",
            )
        cal_ref = self.calibration_ref
        if self.calibrated:
            if not isinstance(cal_ref, DatasetRef) or cal_ref.role != "calibration":
                raise RoleError(
                    "calibrated Allocation requires calibration_ref with role='calibration'",
                    code="role.calibration",
                    path="Allocation.calibration_ref",
                )
        elif cal_ref is not None:
            raise RoleError(
                "uncalibrated Allocation cannot carry a calibration_ref",
                code="role.calibration",
                path="Allocation.calibration_ref",
            )
        expected = _allocation_digest(
            clean, nbytes, self.total_weighted_error, lat, self.calibrated, cal_ref
        )
        if self.config_digest == "":
            dig = expected
        else:
            dig = _check_hex64(self.config_digest, "Allocation.config_digest")
            if dig != expected:
                raise _err(
                    f"Allocation.config_digest {dig!r} does not match canonical "
                    f"digest {expected!r}",
                    path="Allocation.config_digest",
                )
        object.__setattr__(self, "assignments", MappingProxyType(clean))
        object.__setattr__(self, "total_bytes", nbytes)
        object.__setattr__(self, "total_latency_ms", lat)
        object.__setattr__(self, "config_digest", dig)

    def to_json(self) -> dict[str, Any]:
        return {
            "format": ALLOCATION_FORMAT,
            "assignments": {k: v.to_json() for k, v in self.assignments.items()},
            "total_bytes": self.total_bytes,
            "total_weighted_error": self.total_weighted_error.to_json(),
            "total_latency_ms": self.total_latency_ms,
            "config_digest": self.config_digest,
            "calibrated": self.calibrated,
            "calibration_ref": (
                None if self.calibration_ref is None else self.calibration_ref.to_json()
            ),
        }

    @classmethod
    def from_json(cls, d: object) -> Allocation:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.CanonicalFormError`."""
        if not isinstance(d, Mapping) or set(d) != _ALLOC_KEYS:
            raise CanonicalFormError(
                f"Allocation JSON requires exact keys {sorted(_ALLOC_KEYS)}, got {d!r:.200}",
                code="compress.pareto",
            )
        if d["format"] != ALLOCATION_FORMAT:
            raise CanonicalFormError(
                f"Allocation JSON requires format {ALLOCATION_FORMAT!r}, got {d['format']!r}",
                code="compress.pareto",
            )
        raw_asgn = d["assignments"]
        if not isinstance(raw_asgn, Mapping) or not raw_asgn:
            raise CanonicalFormError(
                "Allocation.assignments must be a non-empty JSON object",
                code="compress.pareto",
            )
        assignments = {
            _check_tensor_name(k, "Allocation.assignments key", strict_json=True): format_from_json(
                v
            )
            for k, v in raw_asgn.items()
        }
        nbytes = _check_nonneg_int(d["total_bytes"], "Allocation.total_bytes", strict_json=True)
        err = Dyadic.from_json(d["total_weighted_error"])
        if err < _ZERO:
            raise CanonicalFormError(
                f"Allocation.total_weighted_error must be non-negative, got {err!r}",
                code="compress.pareto",
            )
        lat = _check_opt_nonneg_float(
            d["total_latency_ms"], "Allocation.total_latency_ms", strict_json=True
        )
        dig = _check_hex64(d["config_digest"], "Allocation.config_digest", strict_json=True)
        cal = d["calibrated"]
        if type(cal) is not bool:
            raise CanonicalFormError(
                f"Allocation.calibrated must be a bool, got {cal!r}",
                code="compress.pareto",
            )
        raw_ref = d["calibration_ref"]
        cal_ref: DatasetRef | None
        if raw_ref is None:
            cal_ref = None
        else:
            try:
                cal_ref = DatasetRef.from_json(raw_ref)
            except RoleError as exc:
                raise CanonicalFormError(str(exc), code="compress.pareto") from None
        try:
            return cls(
                assignments=assignments,
                total_bytes=nbytes,
                total_weighted_error=err,
                total_latency_ms=lat,
                config_digest=dig,
                calibrated=cal,
                calibration_ref=cal_ref,
            )
        except (CompressionError, RoleError) as exc:
            raise CanonicalFormError(str(exc), code="compress.pareto") from None


# --------------------------------------------------------------------------------------
# Exact 2-D and 3-D hypervolume and strict Pareto dominance


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """Whether minimization point ``a`` strictly Pareto-dominates ``b``."""
    return all(x <= y for x, y in zip(a, b, strict=True)) and any(
        x < y for x, y in zip(a, b, strict=True)
    )


def _pareto_filter_2d(pts: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return strictly non-dominated 2-D minimization points sorted by increasing x."""
    ordered = sorted(pts, key=lambda p: (p[0], p[1]))
    front: list[tuple[float, float]] = []
    best_y = math.inf
    for x, y in ordered:
        if y < best_y:
            if front and front[-1][0] == x:
                front[-1] = (x, y)
            else:
                front.append((x, y))
            best_y = y
    return front


def _hv_2d(pts: Sequence[tuple[float, float]], ref: tuple[float, float]) -> float:
    """Exact 2-D dominated hypervolume for minimization points against ``ref``."""
    rx, ry = ref
    clipped = [(x, y) for x, y in pts if x <= rx and y <= ry]
    if not clipped:
        return 0.0
    front = _pareto_filter_2d(clipped)
    areas: list[float] = []
    n = len(front)
    for i, (x, y) in enumerate(front):
        x_next = front[i + 1][0] if i + 1 < n else rx
        w = _check_finite_result(x_next - x, "hypervolume width")
        h = _check_finite_result(ry - y, "hypervolume height")
        if w > 0.0 and h > 0.0:
            areas.append(_check_finite_result(w * h, "hypervolume area"))
    return _safe_fsum(areas, "hypervolume")


def _hv_3d(pts: Sequence[tuple[float, float, float]], ref: tuple[float, float, float]) -> float:
    """Exact 3-D dominated hypervolume by slab sweep along the 3rd objective."""
    rx, ry, rz = ref
    clipped = [(x, y, z) for x, y, z in pts if x <= rx and y <= ry and z <= rz]
    if not clipped:
        return 0.0
    clipped.sort(key=lambda p: (p[2], p[0], p[1]))
    active_2d: list[tuple[float, float]] = []
    slabs: list[float] = []
    i = 0
    n = len(clipped)
    while i < n:
        z_cur = clipped[i][2]
        while i < n and clipped[i][2] == z_cur:
            active_2d.append((clipped[i][0], clipped[i][1]))
            i += 1
        z_next = clipped[i][2] if i < n else rz
        dz = _check_finite_result(z_next - z_cur, "hypervolume slab thickness")
        if dz > 0.0:
            active_2d = _pareto_filter_2d(active_2d)
            area = _hv_2d(active_2d, (rx, ry))
            if area > 0.0:
                slabs.append(_check_finite_result(area * dz, "hypervolume slab volume"))
    return _safe_fsum(slabs, "hypervolume")


def hypervolume(
    points: Sequence[Allocation] | Sequence[Sequence[float]],
    *,
    reference: Sequence[float] | None = None,
) -> float:
    """Exact 2-D or 3-D dominated hypervolume (minimization) of allocations or numeric tuples.

    * When ``points`` is a sequence of :class:`Allocation`, uses
      ``(total_bytes, total_weighted_error.round_nearest()[, total_latency_ms])``.
    * When ``reference`` is omitted, constructs a deterministic reference point strictly
      above the componentwise maxima. Pass an explicit ``reference`` to compare hypervolume
      across sets with guaranteed strict Pareto monotonicity.
    """
    if isinstance(points, (str, bytes)) or not isinstance(points, Sequence):
        raise _err(
            f"hypervolume() expects a sequence of Allocations or numeric tuples, "
            f"got {type(points).__name__}",
            path="points",
        )
    if not points:
        return 0.0

    coords: list[tuple[float, ...]] = []
    if all(isinstance(p, Allocation) for p in points):
        allocs = [p for p in points if isinstance(p, Allocation)]
        has_lat = allocs[0].total_latency_ms is not None
        if any((a.total_latency_ms is not None) != has_lat for a in allocs):
            raise _err(
                "hypervolume() cannot mix Allocations with and without total_latency_ms",
                path="points",
            )
        for a in allocs:
            err_f = _check_finite_result(
                a.total_weighted_error.round_nearest(), "Allocation total_weighted_error"
            )
            bytes_f = _safe_float_int(a.total_bytes, "Allocation total_bytes")
            if has_lat:
                assert a.total_latency_ms is not None
                coords.append((bytes_f, err_f, a.total_latency_ms))
            else:
                coords.append((bytes_f, err_f))
    else:
        dim: int | None = None
        for idx, p in enumerate(points):
            if isinstance(p, (str, bytes, Allocation)) or not isinstance(p, Sequence):
                raise _err(
                    f"hypervolume() points[{idx}] must be a numeric tuple/sequence, "
                    f"got {type(p).__name__}",
                    path=f"points[{idx}]",
                )
            if dim is None:
                dim = len(p)
                if dim not in (2, 3):
                    raise _err(
                        f"hypervolume() supports 2-D and 3-D objectives, got {dim}-D",
                        path="points",
                    )
            elif len(p) != dim:
                raise _err(
                    f"hypervolume() points[{idx}] has dimension {len(p)}, expected {dim}",
                    path=f"points[{idx}]",
                )
            coords.append(
                tuple(_check_finite_float(v, f"points[{idx}][{j}]") for j, v in enumerate(p))
            )

    d = len(coords[0])
    if reference is None:
        ref_list: list[float] = []
        for j in range(d):
            vals = [c[j] for c in coords]
            lo, hi = min(vals), max(vals)
            span = _check_finite_result(hi - lo, "hypervolume coordinate span")
            margin = 0.1 * span if span > 0.0 else (0.1 * abs(hi) if hi != 0.0 else 1.0)
            ref_list.append(_check_finite_result(hi + margin, "hypervolume reference coordinate"))
        ref = tuple(ref_list)
    else:
        if isinstance(reference, (str, bytes)) or not isinstance(reference, Sequence):
            raise _err(
                f"reference must be a {d}-element numeric sequence, got {type(reference).__name__}",
                path="reference",
            )
        if len(reference) != d:
            raise _err(
                f"reference has length {len(reference)}, expected {d}",
                path="reference",
            )
        ref = tuple(_check_finite_float(v, f"reference[{j}]") for j, v in enumerate(reference))

    if d == 2:
        pts2 = [(c[0], c[1]) for c in coords]
        return _hv_2d(pts2, (ref[0], ref[1]))
    pts3 = [(c[0], c[1], c[2]) for c in coords]
    return _hv_3d(pts3, (ref[0], ref[1], ref[2]))


# --------------------------------------------------------------------------------------
# Frontier search: dominance pruning + exact rational hull + Chebyshev + hypervolume


@dataclass(frozen=True, slots=True)
class _TensorOption:
    row: CandidateRow
    bytes: int
    w_err: Dyadic
    w_err_f: float
    latency_ms: float | None


def _resolve_weights(
    table: CandidateTable,
    weights: Mapping[str, float] | None,
    calibration_ref: DatasetRef | None,
) -> tuple[dict[str, Dyadic], bool]:
    """Validate weights + calibration_ref and map every tensor in ``table`` to a Dyadic weight."""
    names = table.tensor_names()
    if weights is None:
        if calibration_ref is not None:
            raise RoleError(
                "calibration_ref was passed with weights=None; data-free frontier has no "
                "calibration dataset",
                code="role.calibration",
                path="calibration_ref",
            )
        return dict.fromkeys(names, _ONE), False

    if not isinstance(weights, Mapping) or not weights:
        raise _err(
            "weights must be a non-empty mapping of tensor/module name -> non-negative float",
            path="weights",
        )
    if not isinstance(calibration_ref, DatasetRef) or calibration_ref.role != "calibration":
        got = None if calibration_ref is None else calibration_ref.role
        raise RoleError(
            f"calibrated frontier weights require a DatasetRef with role='calibration', "
            f"got {got!r}",
            code="role.calibration",
            path="calibration_ref",
            hint="build calibration_ref = DatasetRef.of(..., role='calibration', ...)",
        )

    clean_w: dict[str, Dyadic] = {}
    for k, v in weights.items():
        key = _check_tensor_name(k, "weights key")
        wf = _check_finite_float(v, f"weights[{key!r}]", nonneg=True)
        clean_w[key] = Dyadic.from_float(wf)

    matched_keys: set[str] = set()
    per_tensor: dict[str, Dyadic] = {}
    for name in names:
        if name in clean_w:
            per_tensor[name] = clean_w[name]
            matched_keys.add(name)
            continue
        # Fall back to longest dotted module prefix, then root "" prefix
        # (supports module_sensitivity dicts directly, including top-level tensors).
        best_prefix: str | None = None
        cur = name
        while "." in cur:
            cur = cur.rsplit(".", 1)[0]
            if cur in clean_w:
                best_prefix = cur
                break
        if best_prefix is None and "" in clean_w:
            best_prefix = ""
        if best_prefix is not None:
            per_tensor[name] = clean_w[best_prefix]
            matched_keys.add(best_prefix)
        else:
            raise _err(
                f"weights has no entry matching tensor {name!r} or any of its module prefixes",
                path=name,
            )

    unused = sorted(set(clean_w) - matched_keys)
    if unused:
        raise _err(
            f"weights contains keys matching no tensor in CandidateTable: {unused[:8]}",
            path="weights",
        )
    return per_tensor, True


def _prune_tensor_options(
    options: Sequence[_TensorOption], *, has_latency: bool
) -> list[_TensorOption]:
    """Keep strictly non-dominated options for one tensor (canonical dedup on exact ties)."""
    if not has_latency:
        # Exact rational comparison on (bytes, w_err).
        ordered = sorted(options, key=lambda o: (o.bytes, o.w_err, _row_sort_key(o.row)))
        kept: list[_TensorOption] = []
        for opt in ordered:
            if not kept:
                kept.append(opt)
                continue
            prev = kept[-1]
            if opt.bytes == prev.bytes:
                # Same bytes, opt.w_err >= prev.w_err -> dominated or duplicate.
                continue
            if opt.w_err < prev.w_err:
                kept.append(opt)
        return kept

    # 3-D: (bytes, w_err, latency_ms)
    ordered = sorted(
        options,
        key=lambda o: (o.bytes, o.w_err, o.latency_ms or 0.0, _row_sort_key(o.row)),
    )
    kept_3d: list[_TensorOption] = []
    for opt in ordered:
        opt_lat = opt.latency_ms if opt.latency_ms is not None else 0.0
        dominated = False
        for other in kept_3d:
            other_lat = other.latency_ms if other.latency_ms is not None else 0.0
            if other.bytes <= opt.bytes and other.w_err <= opt.w_err and other_lat <= opt_lat:
                dominated = True
                break
        if not dominated:
            kept_3d.append(opt)
    return kept_3d


def _lower_convex_hull_2d(options: Sequence[_TensorOption]) -> list[_TensorOption]:
    """Per-tensor exact rational lower convex hull in ``(bytes, w_err)``."""
    # First prune to strictly increasing bytes and strictly decreasing exact w_err.
    pts = _prune_tensor_options(options, has_latency=False)
    hull: list[_TensorOption] = []
    for p in pts:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            # Pop b if slope(a->b) <= slope(b->p), i.e., b is on or above chord a-p.
            lhs = (a.w_err.to_fraction() - b.w_err.to_fraction()) * Fraction(p.bytes - b.bytes)
            rhs = (b.w_err.to_fraction() - p.w_err.to_fraction()) * Fraction(b.bytes - a.bytes)
            if lhs <= rhs:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def _build_allocation(
    names: Sequence[str],
    chosen: Sequence[_TensorOption],
    *,
    has_latency: bool,
    calibrated: bool,
    calibration_ref: DatasetRef | None,
) -> Allocation:
    assignments = {name: opt.row.fmt for name, opt in zip(names, chosen, strict=True)}
    total_bytes = sum(opt.bytes for opt in chosen)
    total_err = _ZERO
    for opt in chosen:
        total_err = total_err + opt.w_err
    total_lat: float | None = None
    if has_latency:
        total_lat = _safe_fsum(
            (opt.latency_ms or 0.0 for opt in chosen), "Allocation total_latency_ms"
        )
    return Allocation(
        assignments=assignments,
        total_bytes=total_bytes,
        total_weighted_error=total_err,
        total_latency_ms=total_lat,
        calibrated=calibrated,
        calibration_ref=calibration_ref,
    )


def _hull_allocations(
    names: Sequence[str],
    per_tensor_opts: Sequence[Sequence[_TensorOption]],
    *,
    has_latency: bool,
    calibrated: bool,
    calibration_ref: DatasetRef | None,
) -> list[Allocation]:
    """Global lower-convex-hull vertices merged by exact ``Fraction`` marginal slope."""
    hulls = [_lower_convex_hull_2d(opts) for opts in per_tensor_opts]
    idx = [0] * len(names)
    segments: list[tuple[Fraction, str, int, int]] = []
    for ti, hull in enumerate(hulls):
        for k in range(len(hull) - 1):
            a, b = hull[k], hull[k + 1]
            slope = (a.w_err.to_fraction() - b.w_err.to_fraction()) / Fraction(b.bytes - a.bytes)
            segments.append((slope, names[ti], ti, k + 1))

    # Descending slope; deterministic tie-break by tensor name then step index.
    segments.sort(key=lambda s: (-s[0], s[1], s[3]))

    out: list[Allocation] = [
        _build_allocation(
            names,
            [hulls[ti][0] for ti in range(len(names))],
            has_latency=has_latency,
            calibrated=calibrated,
            calibration_ref=calibration_ref,
        )
    ]
    for _, _, ti, next_k in segments:
        idx[ti] = next_k
        out.append(
            _build_allocation(
                names,
                [hulls[i][idx[i]] for i in range(len(names))],
                has_latency=has_latency,
                calibrated=calibrated,
                calibration_ref=calibration_ref,
            )
        )
    return out


def _simplex_weights(dim: int, steps: int) -> list[tuple[float, ...]]:
    """Deterministic strictly positive weight vectors on the ``dim``-simplex."""
    eps = 1e-3
    if dim == 2:
        ws: list[tuple[float, ...]] = []
        for i in range(steps + 1):
            w0 = eps + (1.0 - 2.0 * eps) * (i / steps)
            ws.append((w0, 1.0 - w0))
        return ws
    assert dim == 3
    ws3: list[tuple[float, ...]] = []
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            k = steps - i - j
            raw = (i + eps, j + eps, k + eps)
            s = raw[0] + raw[1] + raw[2]
            ws3.append((raw[0] / s, raw[1] / s, raw[2] / s))
    return ws3


def _chebyshev_score(norm_obj: tuple[float, ...], weights: tuple[float, ...]) -> float:
    weighted = [w * f for w, f in zip(weights, norm_obj, strict=True)]
    return max(weighted) + _CHEBYSHEV_RHO * math.fsum(weighted)


def _exact_pareto_dp(
    per_tensor_opts: Sequence[Sequence[_TensorOption]],
    *,
    has_latency: bool,
    max_states: int,
) -> list[tuple[int, ...]] | None:
    """Exact Pareto-pruned DP over per-tensor options; returns ``None`` if frontier exceeds cap."""
    if not has_latency:
        # State: (bytes, w_err, choice_indices)
        states_2d: list[tuple[int, Dyadic, tuple[int, ...]]] = [(0, _ZERO, ())]
        for opts in per_tensor_opts:
            if len(opts) == 1:
                o = opts[0]
                states_2d = [(b + o.bytes, e + o.w_err, (*ch, 0)) for b, e, ch in states_2d]
                continue
            cand_2d: list[tuple[int, Dyadic, tuple[int, ...]]] = []
            for b, e, ch in states_2d:
                for k, o in enumerate(opts):
                    cand_2d.append((b + o.bytes, e + o.w_err, (*ch, k)))
            cand_2d.sort(key=lambda s: (s[0], s[1], s[2]))
            pruned_2d: list[tuple[int, Dyadic, tuple[int, ...]]] = []
            for s2 in cand_2d:
                if not pruned_2d:
                    pruned_2d.append(s2)
                    continue
                prev = pruned_2d[-1]
                if s2[0] == prev[0]:
                    continue
                if s2[1] < prev[1]:
                    pruned_2d.append(s2)
            if len(pruned_2d) > max_states:
                return None
            states_2d = pruned_2d
        return [ch for _, _, ch in states_2d]

    # 3-D state: (bytes, w_err, latency_ms, choice_indices)
    states_3d: list[tuple[int, Dyadic, float, tuple[int, ...]]] = [(0, _ZERO, 0.0, ())]
    for opts in per_tensor_opts:
        if len(opts) == 1:
            o = opts[0]
            olat = o.latency_ms or 0.0
            states_3d = [
                (
                    b + o.bytes,
                    e + o.w_err,
                    _check_finite_result(lat + olat, "frontier total latency_ms"),
                    (*ch, 0),
                )
                for b, e, lat, ch in states_3d
            ]
            continue
        cand_3d: list[tuple[int, Dyadic, float, tuple[int, ...]]] = []
        for b, e, lat, ch in states_3d:
            for k, o in enumerate(opts):
                cand_3d.append(
                    (
                        b + o.bytes,
                        e + o.w_err,
                        _check_finite_result(
                            lat + (o.latency_ms or 0.0), "frontier total latency_ms"
                        ),
                        (*ch, k),
                    )
                )
        cand_3d.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        pruned_3d: list[tuple[int, Dyadic, float, tuple[int, ...]]] = []
        for s3 in cand_3d:
            dom = False
            for p in pruned_3d:
                if p[0] <= s3[0] and p[1] <= s3[1] and p[2] <= s3[2]:
                    dom = True
                    break
            if not dom:
                pruned_3d.append(s3)
        if len(pruned_3d) > max_states:
            return None
        states_3d = pruned_3d
    return [ch for _, _, _, ch in states_3d]


def _chebyshev_allocations(
    names: Sequence[str],
    per_tensor_opts: Sequence[Sequence[_TensorOption]],
    seed_allocs: Sequence[Allocation],
    *,
    has_latency: bool,
    calibrated: bool,
    calibration_ref: DatasetRef | None,
    points: int,
) -> list[Allocation]:
    """Discover convex and non-convex Pareto allocations via augmented Chebyshev scalarization."""
    dim = 3 if has_latency else 2
    n_tensors = len(names)

    # Exact utopia (componentwise min) and nadir/max bounds across all combinations.
    b_min = sum(min(o.bytes for o in opts) for opts in per_tensor_opts)
    b_max = sum(max(o.bytes for o in opts) for opts in per_tensor_opts)
    e_min_d = _ZERO
    e_max_d = _ZERO
    for opts in per_tensor_opts:
        e_min_d = e_min_d + min(o.w_err for o in opts)
        e_max_d = e_max_d + max(o.w_err for o in opts)
    e_min = _check_finite_result(e_min_d.round_nearest(), "frontier min weighted error")
    e_max = _check_finite_result(e_max_d.round_nearest(), "frontier max weighted error")
    b_span = _safe_float_int(max(b_max - b_min, 1), "frontier byte span")
    e_span = max(_check_finite_result(e_max - e_min, "frontier error span"), 1e-18)

    if has_latency:
        l_min = _safe_fsum(
            (min(o.latency_ms or 0.0 for o in opts) for opts in per_tensor_opts),
            "frontier min latency_ms",
        )
        l_max = _safe_fsum(
            (max(o.latency_ms or 0.0 for o in opts) for opts in per_tensor_opts),
            "frontier max latency_ms",
        )
        l_span = max(_check_finite_result(l_max - l_min, "frontier latency span"), 1e-18)
    else:
        l_min, l_span = 0.0, 1.0

    def norm_of_vals(b: int, e: float, lat: float) -> tuple[float, ...]:
        nb = _safe_float_int(b - b_min, "frontier byte delta") / b_span
        ne = _check_finite_result((e - e_min) / e_span, "frontier normalized error")
        if has_latency:
            nl = _check_finite_result((lat - l_min) / l_span, "frontier normalized latency")
            return (nb, ne, nl)
        return (nb, ne)

    # 1. Exact Pareto-pruned DP when tractable: finds every non-convex Pareto point exactly!
    exact_choices = _exact_pareto_dp(
        per_tensor_opts, has_latency=has_latency, max_states=_EXACT_DP_MAX_STATES
    )
    weight_grid = _simplex_weights(dim, max(32, 4 * points) if dim == 2 else max(12, points + 4))

    found_by_digest: dict[str, Allocation] = {}
    if exact_choices is not None:
        # Evaluate Chebyshev scalarization across the weight grid AND include exact Pareto pool.
        scored_pool: list[tuple[tuple[float, ...], tuple[int, ...]]] = []
        for ch in exact_choices:
            chosen = [per_tensor_opts[i][ch[i]] for i in range(n_tensors)]
            b = sum(o.bytes for o in chosen)
            e = _safe_fsum((o.w_err_f for o in chosen), "frontier total weighted error")
            lat = (
                _safe_fsum((o.latency_ms or 0.0 for o in chosen), "frontier total latency_ms")
                if has_latency
                else 0.0
            )
            scored_pool.append((norm_of_vals(b, e, lat), ch))

        selected_choices: set[tuple[int, ...]] = set()
        for w in weight_grid:
            best_ch = min(scored_pool, key=lambda item: (_chebyshev_score(item[0], w), item[1]))[1]
            selected_choices.add(best_ch)
        # Also retain every exact Pareto point when the total set is modest so small problems
        # never miss a sharp non-convex indentation between grid rays.
        if len(exact_choices) <= max(256, 8 * points):
            selected_choices.update(exact_choices)

        for ch in sorted(selected_choices):
            alloc = _build_allocation(
                names,
                [per_tensor_opts[i][ch[i]] for i in range(n_tensors)],
                has_latency=has_latency,
                calibrated=calibrated,
                calibration_ref=calibration_ref,
            )
            found_by_digest[alloc.config_digest] = alloc
        return list(found_by_digest.values())

    # 2. Scalable path for large models: Chebyshev coordinate descent from hull + extreme seeds.
    fmt_to_idx = [
        {canonical_dumps(o.row.fmt.to_json()): k for k, o in enumerate(opts)}
        for opts in per_tensor_opts
    ]
    seed_vectors: list[tuple[int, ...]] = []
    for sa in seed_allocs:
        vec = tuple(
            fmt_to_idx[i].get(canonical_dumps(sa.assignments[names[i]].to_json()), 0)
            for i in range(n_tensors)
        )
        seed_vectors.append(vec)
    # Add pure-objective extremes (min-bytes, min-error, min-latency).
    seed_vectors.append(
        tuple(min(enumerate(opts), key=lambda kv: kv[1].bytes)[0] for opts in per_tensor_opts)
    )
    seed_vectors.append(
        tuple(min(enumerate(opts), key=lambda kv: kv[1].w_err)[0] for opts in per_tensor_opts)
    )
    if has_latency:
        seed_vectors.append(
            tuple(
                min(enumerate(opts), key=lambda kv: kv[1].latency_ms or 0.0)[0]
                for opts in per_tensor_opts
            )
        )
    seed_vectors = list(dict.fromkeys(seed_vectors))

    def eval_vec(vec: Sequence[int]) -> tuple[int, float, float]:
        b = sum(per_tensor_opts[i][vec[i]].bytes for i in range(n_tensors))
        e = _safe_fsum(
            (per_tensor_opts[i][vec[i]].w_err_f for i in range(n_tensors)),
            "frontier total weighted error",
        )
        lat = (
            _safe_fsum(
                (per_tensor_opts[i][vec[i]].latency_ms or 0.0 for i in range(n_tensors)),
                "frontier total latency_ms",
            )
            if has_latency
            else 0.0
        )
        return b, e, lat

    seed_evals = [(v, eval_vec(v)) for v in seed_vectors]
    for w in weight_grid:
        best_v, (cur_b, cur_e, cur_l) = min(
            seed_evals,
            key=lambda item: (
                _chebyshev_score(norm_of_vals(*item[1]), w),
                item[0],
            ),
        )
        vec_mut = list(best_v)
        cur_score = _chebyshev_score(norm_of_vals(cur_b, cur_e, cur_l), w)
        for _ in range(16):
            improved = False
            for i in range(n_tensors):
                opts = per_tensor_opts[i]
                if len(opts) <= 1:
                    continue
                old_k = vec_mut[i]
                old_o = opts[old_k]
                base_b = cur_b - old_o.bytes
                if old_o.w_err_f > 0.5 * cur_e:
                    base_e = _safe_fsum(
                        (
                            per_tensor_opts[j][vec_mut[j]].w_err_f
                            for j in range(n_tensors)
                            if j != i
                        ),
                        "frontier total weighted error",
                    )
                else:
                    base_e = max(0.0, cur_e - old_o.w_err_f)
                if has_latency:
                    old_lat = old_o.latency_ms or 0.0
                    if old_lat > 0.5 * cur_l:
                        base_l = _safe_fsum(
                            (
                                per_tensor_opts[j][vec_mut[j]].latency_ms or 0.0
                                for j in range(n_tensors)
                                if j != i
                            ),
                            "frontier total latency_ms",
                        )
                    else:
                        base_l = max(0.0, cur_l - old_lat)
                else:
                    base_l = 0.0
                best_k = old_k
                best_s = cur_score
                best_b = cur_b
                for k, o in enumerate(opts):
                    if k == old_k:
                        continue
                    nb = base_b + o.bytes
                    ne = _check_finite_result(base_e + o.w_err_f, "frontier total weighted error")
                    nl = (
                        _check_finite_result(
                            base_l + (o.latency_ms or 0.0), "frontier total latency_ms"
                        )
                        if has_latency
                        else 0.0
                    )
                    sc = _chebyshev_score(norm_of_vals(nb, ne, nl), w)
                    if sc + 1e-15 < best_s:
                        best_s = sc
                        best_k = k
                        best_b = nb
                if best_k != old_k:
                    vec_mut[i] = best_k
                    # Recompute exact totals via math.fsum to eliminate subtraction drift.
                    new_e = _safe_fsum(
                        (per_tensor_opts[j][vec_mut[j]].w_err_f for j in range(n_tensors)),
                        "frontier total weighted error",
                    )
                    new_l = (
                        _safe_fsum(
                            (
                                per_tensor_opts[j][vec_mut[j]].latency_ms or 0.0
                                for j in range(n_tensors)
                            ),
                            "frontier total latency_ms",
                        )
                        if has_latency
                        else 0.0
                    )
                    new_score = _chebyshev_score(norm_of_vals(best_b, new_e, new_l), w)
                    if new_score + 1e-15 < cur_score:
                        cur_b, cur_e, cur_l = best_b, new_e, new_l
                        cur_score = new_score
                        improved = True
                    else:
                        vec_mut[i] = old_k
            if not improved:
                break
        alloc = _build_allocation(
            names,
            [per_tensor_opts[i][vec_mut[i]] for i in range(n_tensors)],
            has_latency=has_latency,
            calibrated=calibrated,
            calibration_ref=calibration_ref,
        )
        found_by_digest[alloc.config_digest] = alloc

    return list(found_by_digest.values())


def _strict_pareto_allocations(
    allocs: Sequence[Allocation], *, has_latency: bool
) -> list[Allocation]:
    """Prune strictly dominated allocations and deduplicate by ``config_digest``."""
    unique = list({a.config_digest: a for a in allocs}.values())
    unique.sort(
        key=lambda a: (
            a.total_bytes,
            a.total_weighted_error,
            a.total_latency_ms or 0.0,
            a.config_digest,
        )
    )
    if not has_latency:
        kept: list[Allocation] = []
        for a in unique:
            if not kept:
                kept.append(a)
                continue
            prev = kept[-1]
            if a.total_bytes == prev.total_bytes:
                continue
            if a.total_weighted_error < prev.total_weighted_error:
                kept.append(a)
        return kept

    kept3: list[Allocation] = []
    for a in unique:
        alat = a.total_latency_ms if a.total_latency_ms is not None else 0.0
        dominated = False
        for b in kept3:
            blat = b.total_latency_ms if b.total_latency_ms is not None else 0.0
            if (
                b.total_bytes <= a.total_bytes
                and b.total_weighted_error <= a.total_weighted_error
                and blat <= alat
            ):
                dominated = True
                break
        if not dominated:
            kept3.append(a)
    return kept3


def _select_by_hypervolume(
    pareto: Sequence[Allocation], points: int, *, has_latency: bool
) -> list[Allocation]:
    """Select ``points`` allocations maximizing exact normalized hypervolume."""
    if len(pareto) <= points:
        return list(pareto)

    dim = 3 if has_latency else 2
    raw_coords: list[tuple[float, ...]] = []
    for a in pareto:
        ef = _check_finite_result(
            a.total_weighted_error.round_nearest(), "Allocation total_weighted_error"
        )
        bf = _safe_float_int(a.total_bytes, "Allocation total_bytes")
        if has_latency:
            raw_coords.append((bf, ef, a.total_latency_ms or 0.0))
        else:
            raw_coords.append((bf, ef))

    mins = [min(c[j] for c in raw_coords) for j in range(dim)]
    maxs = [max(c[j] for c in raw_coords) for j in range(dim)]
    spans = [
        max(_check_finite_result(maxs[j] - mins[j], "frontier objective span"), 1e-18)
        for j in range(dim)
    ]
    norm = [tuple((c[j] - mins[j]) / spans[j] for j in range(dim)) for c in raw_coords]
    ref = (1.1, 1.1, 1.1) if has_latency else (1.1, 1.1)

    # Always keep the extreme anchors (min bytes, min error, min latency) up to `points`.
    selected_idx: list[int] = []
    for j in range(dim):
        if len(selected_idx) >= points:
            break
        anchor = min(
            range(len(pareto)),
            key=lambda i: (raw_coords[i][j], pareto[i].config_digest),
        )
        if anchor not in selected_idx:
            selected_idx.append(anchor)

    remaining = [i for i in range(len(pareto)) if i not in selected_idx]
    cur_pts = [norm[i] for i in selected_idx]
    cur_hv = hypervolume(cur_pts, reference=ref)

    while len(selected_idx) < points and remaining:
        best_i = remaining[0]
        best_gain = -1.0
        for i in remaining:
            cand_hv = hypervolume([*cur_pts, norm[i]], reference=ref)
            gain = cand_hv - cur_hv
            if gain > best_gain + 1e-15 or (
                abs(gain - best_gain) <= 1e-15
                and pareto[i].config_digest < pareto[best_i].config_digest
            ):
                best_gain = gain
                best_i = i
        selected_idx.append(best_i)
        remaining.remove(best_i)
        cur_pts.append(norm[best_i])
        cur_hv = hypervolume(cur_pts, reference=ref)

    return [pareto[i] for i in selected_idx]


def _replica_allocation(
    table: CandidateTable,
    names: Sequence[str],
    rows_by_name: Mapping[str, Sequence[_TensorOption]],
    *,
    replica_plan: CompressionPlan | None,
    has_latency: bool,
    calibrated: bool,
    calibration_ref: DatasetRef | None,
) -> Allocation:
    """Resolve the explicit baseline replica allocation from ``replica_plan`` or ``table``."""
    chosen: list[_TensorOption] = []
    if replica_plan is not None:
        if not isinstance(replica_plan, CompressionPlan):
            raise _err(
                f"replica_plan must be CompressionPlan or None, got {type(replica_plan).__name__}",
                path="replica_plan",
            )
        if replica_plan.donor.digest != table.donor_digest:
            raise _err(
                f"replica_plan donor digest {replica_plan.donor.digest!r} does not match "
                f"CandidateTable donor digest {table.donor_digest!r}",
                path="replica_plan",
            )
        plan_asgn = replica_plan.assignments
        for name in names:
            if name not in plan_asgn:
                raise _err(
                    f"replica_plan has no assignment for tensor {name!r}",
                    path=name,
                )
            want_fmt = plan_asgn[name]
            match = next((o for o in rows_by_name[name] if o.row.fmt == want_fmt), None)
            if match is None:
                raise _err(
                    f"replica_plan assigns {want_fmt!r} to {name!r}, which is not present in "
                    "CandidateTable",
                    path=name,
                    hint="include the baseline replica formats in candidate_table(plan, formats)",
                )
            chosen.append(match)
    else:
        for name in names:
            opts = rows_by_name[name]
            alias = next((o for o in opts if isinstance(o.row.fmt, AliasOf)), None)
            if alias is not None:
                chosen.append(alias)
                continue
            int8_ch = (
                next(
                    (
                        o
                        for o in opts
                        if isinstance(o.row.fmt, Int8Channel)
                        and o.row.fmt.axis == 0
                        and o.row.fmt.scale_dtype == "float16"
                        and o.row.fmt.compute_dtype is None
                    ),
                    None,
                )
                or next(
                    (o for o in opts if isinstance(o.row.fmt, Int8Channel) and o.row.fmt.axis == 0),
                    None,
                )
                or next((o for o in opts if isinstance(o.row.fmt, Int8Channel)), None)
            )
            cast_f16 = next(
                (
                    o
                    for o in opts
                    if isinstance(o.row.fmt, Cast)
                    and o.row.fmt.dtype == "float16"
                    and o.row.fmt.compute_dtype is None
                ),
                None,
            ) or next(
                (o for o in opts if isinstance(o.row.fmt, Cast) and o.row.fmt.dtype == "float16"),
                None,
            )
            keep = next(
                (
                    o
                    for o in opts
                    if isinstance(o.row.fmt, Keep) and o.row.fmt.compute_dtype is None
                ),
                None,
            ) or next((o for o in opts if isinstance(o.row.fmt, Keep)), None)

            shape = opts[0].row.shape
            if shape is not None:
                # Exact CompressionPlan.baseline_replica rule: 2-D float with numel >= 16384.
                wants_int8 = len(shape) == 2 and math.prod(shape) >= 16384
            else:
                # Synthetic CandidateTable without shape metadata: use packed-bytes heuristic.
                wants_int8 = int8_ch is not None and int8_ch.bytes >= 16384

            if wants_int8 and int8_ch is not None:
                chosen.append(int8_ch)
            elif cast_f16 is not None:
                chosen.append(cast_f16)
            elif int8_ch is not None and (keep is None or wants_int8):
                chosen.append(int8_ch)
            elif keep is not None:
                chosen.append(keep)
            else:
                chosen.append(min(opts, key=lambda o: (o.w_err, o.bytes, _row_sort_key(o.row))))

    return _build_allocation(
        names,
        chosen,
        has_latency=has_latency,
        calibrated=calibrated,
        calibration_ref=calibration_ref,
    )


def frontier(
    table: CandidateTable,
    *,
    weights: Mapping[str, float] | None = None,
    calibration_ref: DatasetRef | None = None,
    points: int = 8,
    include_replica: bool = True,
    replica_plan: CompressionPlan | None = None,
) -> tuple[Allocation, ...]:
    """Compute Pareto-optimal allocations via exact hull + Chebyshev scalarization + hypervolume.

    * ``weights is None`` is data-free and marks returned allocations ``calibrated=False``.
    * ``weights is not None`` requires ``calibration_ref`` with ``role == "calibration"``
      (else :class:`~arah.errors.RoleError`) and marks allocations ``calibrated=True``.
    * Always includes the baseline replica when ``include_replica=True`` (using
      ``replica_plan`` when supplied, or inferring the baseline replica formats from
      ``table``).
    """
    if not isinstance(table, CandidateTable):
        raise _err(
            f"frontier() requires a CandidateTable, got {type(table).__name__}",
            path="table",
        )
    _check_pos_int(points, "points")
    if type(include_replica) is not bool:
        raise _err(
            f"include_replica must be a bool, got {include_replica!r}",
            path="include_replica",
        )

    per_tensor_w, calibrated = _resolve_weights(table, weights, calibration_ref)
    has_latency = table.has_latency
    names = table.tensor_names()

    all_opts_by_name: dict[str, list[_TensorOption]] = {}
    pruned_opts: list[list[_TensorOption]] = []
    for name in names:
        w = per_tensor_w[name]
        opts: list[_TensorOption] = []
        for row in table.rows_for(name):
            w_err = w * row.rel_fro_sq
            w_err_f = w_err.round_nearest()
            if not math.isfinite(w_err_f):
                raise _err(
                    f"weighted error for {name!r} overflows float64",
                    code="compress.overflow",
                    path=name,
                )
            opts.append(
                _TensorOption(
                    row=row,
                    bytes=row.bytes,
                    w_err=w_err,
                    w_err_f=w_err_f,
                    latency_ms=row.latency_ms,
                )
            )
        all_opts_by_name[name] = opts
        pruned_opts.append(_prune_tensor_options(opts, has_latency=has_latency))

    hull_pts = _hull_allocations(
        names,
        pruned_opts,
        has_latency=has_latency,
        calibrated=calibrated,
        calibration_ref=calibration_ref,
    )
    cheb_pts = _chebyshev_allocations(
        names,
        pruned_opts,
        hull_pts,
        has_latency=has_latency,
        calibrated=calibrated,
        calibration_ref=calibration_ref,
        points=points,
    )
    pareto_pool = _strict_pareto_allocations([*hull_pts, *cheb_pts], has_latency=has_latency)
    selected = _select_by_hypervolume(pareto_pool, points, has_latency=has_latency)

    if include_replica:
        replica = _replica_allocation(
            table,
            names,
            all_opts_by_name,
            replica_plan=replica_plan,
            has_latency=has_latency,
            calibrated=calibrated,
            calibration_ref=calibration_ref,
        )
        if all(a.config_digest != replica.config_digest for a in selected):
            selected.append(replica)

    selected.sort(
        key=lambda a: (
            a.total_bytes,
            a.total_weighted_error,
            a.total_latency_ms or 0.0,
            a.config_digest,
        )
    )
    return tuple(selected)


# --------------------------------------------------------------------------------------
# Matched-bytes random control allocation


def random_allocation(
    table: CandidateTable,
    *,
    like: Allocation,
    seed: int,
) -> Allocation:
    """Draw a deterministic random allocation matching ``like``'s bytes per layer (±1 tensor).

    Uses a dedicated local :class:`random.Random` instance seeded with ``seed`` (never
    touching global RNG state).
    """
    if not isinstance(table, CandidateTable):
        raise _err(
            f"random_allocation() requires a CandidateTable, got {type(table).__name__}",
            path="table",
        )
    if not isinstance(like, Allocation):
        raise _err(
            f"random_allocation() requires like: Allocation, got {type(like).__name__}",
            path="like",
        )
    if type(seed) is not int:
        raise _err(f"seed must be an int (not bool), got {seed!r}", path="seed")

    names = table.tensor_names()
    if set(like.assignments) != set(names):
        raise _err(
            "like.assignments tensor names must match CandidateTable tensor names exactly",
            path="like",
        )

    rows_by_name: dict[str, tuple[CandidateRow, ...]] = {n: table.rows_for(n) for n in names}
    like_rows: dict[str, CandidateRow] = {}
    for name in names:
        fmt = like.assignments[name]
        row = next((r for r in rows_by_name[name] if r.fmt == fmt), None)
        if row is None:
            raise _err(
                f"like assigns {fmt!r} to {name!r}, which is not in CandidateTable",
                path=name,
            )
        like_rows[name] = row

    rng = random.Random(seed)
    by_layer: dict[str, list[str]] = {}
    for name in names:
        by_layer.setdefault(_module_prefix_of(name), []).append(name)

    chosen_rows: dict[str, CandidateRow] = {}
    for layer in sorted(by_layer):
        group = list(by_layer[layer])
        fixed: list[str] = []
        free: list[str] = []
        for n in group:
            opts = rows_by_name[n]
            if len(opts) == 1 or isinstance(like_rows[n].fmt, AliasOf):
                fixed.append(n)
            else:
                free.append(n)

        for n in fixed:
            chosen_rows[n] = like_rows[n]

        if not free:
            continue

        target_bytes = sum(like_rows[n].bytes for n in free)
        rng.shuffle(free)

        mins = [min(r.bytes for r in rows_by_name[n]) for n in free]
        maxs = [max(r.bytes for r in rows_by_name[n]) for n in free]
        k = len(free)
        suf_min = [0] * (k + 1)
        suf_max = [0] * (k + 1)
        for i in range(k - 1, -1, -1):
            suf_min[i] = suf_min[i + 1] + mins[i]
            suf_max[i] = suf_max[i + 1] + maxs[i]

        rem = target_bytes
        for i, n in enumerate(free):
            opts = rows_by_name[n]
            lo = rem - suf_max[i + 1]
            hi = rem - suf_min[i + 1]
            feasible = [r for r in opts if lo <= r.bytes <= hi]
            if feasible:
                pick = rng.choice(feasible)
            else:
                # Pick randomly among options closest to [lo, hi] (at most 1-tensor gap).
                def _dist(b: int, lo_v: int = lo, hi_v: int = hi) -> int:
                    if b < lo_v:
                        return lo_v - b
                    if b > hi_v:
                        return b - hi_v
                    return 0

                best_d = min(_dist(r.bytes) for r in opts)
                closest = [r for r in opts if _dist(r.bytes) == best_d]
                pick = rng.choice(closest)
            chosen_rows[n] = pick
            rem -= pick.bytes

    has_latency = table.has_latency
    assignments = {n: chosen_rows[n].fmt for n in names}
    total_bytes = sum(chosen_rows[n].bytes for n in names)
    total_err = _ZERO
    for n in names:
        total_err = total_err + chosen_rows[n].rel_fro_sq
    total_lat = (
        _safe_fsum((chosen_rows[n].latency_ms or 0.0 for n in names), "Allocation total_latency_ms")
        if has_latency
        else None
    )
    return Allocation(
        assignments=assignments,
        total_bytes=total_bytes,
        total_weighted_error=total_err,
        total_latency_ms=total_lat,
        calibrated=False,
        calibration_ref=None,
    )


# --------------------------------------------------------------------------------------
# ArmOutcome & measure()


@dataclass(frozen=True, slots=True)
class ArmOutcome:
    """Measured selection and per-cluster evaluation fidelity of one candidate arm."""

    name: str
    alloc_digest: str
    bytes: int
    latency_ms: float | None
    fidelity_sel: float
    fidelity_eval_by_cluster: Mapping[str, float]
    forwards_used: int
    label: Literal["fidelity-to-donor"] = _FIDELITY_LABEL

    def __post_init__(self) -> None:
        name = _check_nonempty_str(self.name, "ArmOutcome.name")
        dig = _check_hex64(self.alloc_digest, "ArmOutcome.alloc_digest")
        nbytes = _check_nonneg_int(self.bytes, "ArmOutcome.bytes")
        lat = _check_opt_nonneg_float(self.latency_ms, "ArmOutcome.latency_ms")
        fsel = _check_finite_float(self.fidelity_sel, "ArmOutcome.fidelity_sel")
        if (
            not isinstance(self.fidelity_eval_by_cluster, Mapping)
            or not self.fidelity_eval_by_cluster
        ):
            raise _err(
                "ArmOutcome.fidelity_eval_by_cluster must be a non-empty mapping of "
                "cluster -> finite float",
                path="ArmOutcome.fidelity_eval_by_cluster",
            )
        clean_eval: dict[str, float] = {}
        for k, v in sorted(self.fidelity_eval_by_cluster.items()):
            ck = _check_nonempty_str(k, "ArmOutcome cluster key")
            clean_eval[ck] = _norm_zero(
                _check_finite_float(v, f"ArmOutcome.fidelity_eval_by_cluster[{ck!r}]")
            )
        fwds = _check_nonneg_int(self.forwards_used, "ArmOutcome.forwards_used")
        if type(self.label) is not str or self.label != _FIDELITY_LABEL:
            raise _err(
                f"ArmOutcome.label must be {_FIDELITY_LABEL!r} (never 'accuracy'), "
                f"got {self.label!r}",
                path="ArmOutcome.label",
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "alloc_digest", dig)
        object.__setattr__(self, "bytes", nbytes)
        object.__setattr__(self, "latency_ms", lat)
        object.__setattr__(self, "fidelity_sel", _norm_zero(fsel))
        object.__setattr__(self, "fidelity_eval_by_cluster", MappingProxyType(clean_eval))
        object.__setattr__(self, "forwards_used", fwds)

    @property
    def fidelity_eval(self) -> float:
        """Mean evaluation fidelity across all recorded clusters."""
        vals = list(self.fidelity_eval_by_cluster.values())
        return _norm_zero(_safe_fsum(vals, "ArmOutcome.fidelity_eval") / len(vals))

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "alloc_digest": self.alloc_digest,
            "bytes": self.bytes,
            "latency_ms": self.latency_ms,
            "fidelity_sel": self.fidelity_sel,
            "fidelity_eval_by_cluster": dict(self.fidelity_eval_by_cluster),
            "forwards_used": self.forwards_used,
            "label": self.label,
        }

    @classmethod
    def from_json(cls, d: object) -> ArmOutcome:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.CanonicalFormError`."""
        if not isinstance(d, Mapping) or set(d) != _ARM_KEYS:
            raise CanonicalFormError(
                f"ArmOutcome JSON requires exact keys {sorted(_ARM_KEYS)}, got {d!r:.200}",
                code="compress.pareto",
            )
        name = _check_nonempty_str(d["name"], "ArmOutcome.name", strict_json=True)
        dig = _check_hex64(d["alloc_digest"], "ArmOutcome.alloc_digest", strict_json=True)
        nbytes = _check_nonneg_int(d["bytes"], "ArmOutcome.bytes", strict_json=True)
        lat = _check_opt_nonneg_float(d["latency_ms"], "ArmOutcome.latency_ms", strict_json=True)
        fsel = _check_finite_float(d["fidelity_sel"], "ArmOutcome.fidelity_sel", strict_json=True)
        raw_eval = d["fidelity_eval_by_cluster"]
        if not isinstance(raw_eval, Mapping) or not raw_eval:
            raise CanonicalFormError(
                "ArmOutcome.fidelity_eval_by_cluster must be a non-empty JSON object",
                code="compress.pareto",
            )
        eval_map = {
            _check_nonempty_str(k, "ArmOutcome cluster key", strict_json=True): _check_finite_float(
                v, f"ArmOutcome.fidelity_eval_by_cluster[{k!r}]", strict_json=True
            )
            for k, v in raw_eval.items()
        }
        fwds = _check_nonneg_int(d["forwards_used"], "ArmOutcome.forwards_used", strict_json=True)
        label = d["label"]
        if type(label) is not str or label != _FIDELITY_LABEL:
            raise CanonicalFormError(
                f"ArmOutcome.label must be {_FIDELITY_LABEL!r}, got {label!r}",
                code="compress.pareto",
            )
        return cls(
            name=name,
            alloc_digest=dig,
            bytes=nbytes,
            latency_ms=lat,
            fidelity_sel=fsel,
            fidelity_eval_by_cluster=eval_map,
            forwards_used=fwds,
            label=_FIDELITY_LABEL,
        )


def _eval_metric_scalar(
    metric: Callable[[nn.Module, DatasetRef], Any],
    model: nn.Module,
    ref: DatasetRef,
) -> float:
    try:
        raw = metric(model, ref)
    except ArahError:
        raise
    except Exception as exc:
        raise _err(
            f"metric raised {type(exc).__name__} on {ref.name!r}: {exc}",
            code="compress.metric",
            path=ref.name,
        ) from exc
    if isinstance(raw, Mapping):
        if not raw:
            raise _err(
                f"metric returned an empty mapping on {ref.name!r}",
                code="compress.metric",
                path=ref.name,
            )
        vals = [
            _check_finite_float(v, f"metric({ref.name!r})[{k!r}]") for k, v in sorted(raw.items())
        ]
        return _norm_zero(_safe_fsum(vals, f"metric({ref.name!r})") / len(vals))
    return _norm_zero(_check_finite_float(raw, f"metric({ref.name!r})"))


def _eval_metric_clusters(
    metric: Callable[[nn.Module, DatasetRef], Any],
    model: nn.Module,
    ref: DatasetRef,
) -> dict[str, float]:
    try:
        raw = metric(model, ref)
    except ArahError:
        raise
    except Exception as exc:
        raise _err(
            f"metric raised {type(exc).__name__} on {ref.name!r}: {exc}",
            code="compress.metric",
            path=ref.name,
        ) from exc
    if not isinstance(raw, Mapping) or not raw:
        raise _err(
            f"metric on evaluation probe {ref.name!r} must return a non-empty mapping of "
            f"cluster -> float, got {type(raw).__name__}",
            code="compress.metric",
            path=ref.name,
        )
    out: dict[str, float] = {}
    for k, v in sorted(raw.items()):
        ck = _check_nonempty_str(k, f"metric({ref.name!r}) cluster key")
        out[ck] = _norm_zero(_check_finite_float(v, f"metric({ref.name!r})[{ck!r}]"))
    return out


def measure(
    alloc: Allocation,
    *,
    name: str,
    build: Callable[[Allocation], nn.Module],
    probe_sel: DatasetRef,
    probe_eval: DatasetRef,
    metric: Callable[[nn.Module, DatasetRef], float | Mapping[str, float]],
    meter: ForwardMeter,
    ledger: ExposureLedger | None = None,
    item_ids: Mapping[str, frozenset[str]] | None = None,
    decision: str | None = None,
    candidates: int | None = None,
) -> ArmOutcome:
    """Build and measure one allocation arm on disjoint selection and evaluation probes.

    * Enforces dataset roles (``probe_sel.role == "selection"``,
      ``probe_eval.role in ("evaluation", "holdout")``) and calls
      :func:`~arah.meter.check_roles` whenever ``item_ids`` or registered ``ledger`` panels
      are available.
    * Meters root forwards on the built :class:`torch.nn.Module` through ``meter`` (always
      removing the hook in ``finally``).
    * Records the selection query on ``probe_sel`` in ``ledger`` (never querying the sealed
      evaluation panel).
    * Labels every outcome ``"fidelity-to-donor"`` (never ``"accuracy"``).
    """
    if not isinstance(alloc, Allocation):
        raise _err(f"measure() requires an Allocation, got {type(alloc).__name__}", path="alloc")
    arm_name = _check_nonempty_str(name, "name")
    if not callable(build):
        raise _err(f"build must be callable, got {type(build).__name__}", path="build")
    if not callable(metric):
        raise _err(f"metric must be callable, got {type(metric).__name__}", path="metric")
    if not isinstance(meter, ForwardMeter):
        raise BudgetError(
            f"measure() requires a ForwardMeter, got {type(meter).__name__}",
            code="budget.invalid",
            path="meter",
        )
    if not isinstance(probe_sel, DatasetRef):
        raise RoleError(
            f"probe_sel must be a DatasetRef, got {type(probe_sel).__name__}",
            code="role.selection",
            path="probe_sel",
        )
    if not isinstance(probe_eval, DatasetRef):
        raise RoleError(
            f"probe_eval must be a DatasetRef, got {type(probe_eval).__name__}",
            code="role.evaluation",
            path="probe_eval",
        )
    if probe_sel.role != "selection":
        raise RoleError(
            f"probe_sel must have role='selection', got {probe_sel.role!r}",
            code="role.selection",
            path="probe_sel",
        )
    if probe_eval.role not in ("evaluation", "holdout"):
        raise RoleError(
            f"probe_eval must have role 'evaluation' or 'holdout', got {probe_eval.role!r}",
            code="role.evaluation",
            path="probe_eval",
        )
    if probe_sel.name == probe_eval.name:
        raise RoleError(
            f"probe_sel and probe_eval cannot share dataset name {probe_sel.name!r}",
            code="role.conflict",
        )
    if probe_sel.n > 0 and probe_eval.n > 0 and probe_sel.items_digest == probe_eval.items_digest:
        raise RoleError(
            f"probe_sel {probe_sel.name!r} and probe_eval {probe_eval.name!r} have identical "
            "items_digest; selection and evaluation probes must be disjoint",
            code="role.overlap",
        )
    if ledger is not None and not isinstance(ledger, ExposureLedger):
        raise RoleError(
            f"ledger must be an ExposureLedger or None, got {type(ledger).__name__}",
            path="ledger",
        )
    if candidates is not None and (type(candidates) is not int or candidates < 1):
        raise RoleError(
            f"candidates must be a positive int (not bool), got {candidates!r}",
            code="role.query",
            path="candidates",
        )
    if decision is not None:
        if type(decision) is not str or not decision or "\x00" in decision:
            raise RoleError(
                f"decision must be a non-empty str without NUL bytes, got {decision!r}",
                code="role.query",
                path="decision",
            )
        try:
            decision.encode("utf-8")
        except UnicodeEncodeError:
            raise RoleError(
                "decision contains a lone surrogate; must be valid UTF-8",
                code="role.query",
                path="decision",
            ) from None
        decision_id = decision
    else:
        decision_id = f"pareto.measure:{arm_name}"

    if item_ids is not None:
        check_roles(probe_sel, probe_eval, item_ids=item_ids)
    if ledger is not None:
        # Validate panel registration and item-level disjointness under ledger._lock
        # BEFORE invoking build() or metric(), so invalid/unregistered panels burn 0 forwards.
        with ledger._lock:
            sel_ids = ledger._panel(probe_sel)
            eval_ids: frozenset[str] | None = None
            if probe_eval.name in ledger._panels:
                eval_ids = ledger._panel(probe_eval)
            sealed_overlap: list[str] = []
            if probe_sel.n > 0:
                sealed_overlap = sorted(
                    pname
                    for pname, (pref, pits) in ledger._panels.items()
                    if pref.role in ("evaluation", "holdout") and not pits.isdisjoint(sel_ids)
                )
        if eval_ids is not None:
            check_roles(
                probe_sel,
                probe_eval,
                item_ids={probe_sel.name: sel_ids, probe_eval.name: eval_ids},
            )
        if sealed_overlap:
            raise RoleError(
                f"selection decision {decision_id!r} would read items of sealed "
                f"evaluation/holdout panel(s) {', '.join(map(repr, sealed_overlap))}",
                code="role.sealed",
                path="probe_sel",
            )

    try:
        model = build(alloc)
    except ArahError:
        raise
    except Exception as exc:
        raise _err(
            f"build() raised {type(exc).__name__} for arm {arm_name!r}: {exc}",
            code="compress.build",
            path=arm_name,
        ) from exc
    if not isinstance(model, nn.Module):
        raise _err(
            f"build() must return a torch.nn.Module, got {type(model).__name__}",
            code="compress.build",
            path=arm_name,
        )

    before = meter.count
    handle = model.register_forward_pre_hook(meter._observe)
    try:
        fidelity_sel = _eval_metric_scalar(metric, model, probe_sel)
        if ledger is not None and probe_sel.n > 0:
            ledger.query(
                probe_sel,
                decision=decision_id,
                n_items=probe_sel.n,
                kind="selection",
                candidates=candidates,
            )
        fidelity_eval_by_cluster = _eval_metric_clusters(metric, model, probe_eval)
    finally:
        handle.remove()

    forwards_used = meter.count - before
    return ArmOutcome(
        name=arm_name,
        alloc_digest=alloc.config_digest,
        bytes=alloc.total_bytes,
        latency_ms=alloc.total_latency_ms,
        fidelity_sel=fidelity_sel,
        fidelity_eval_by_cluster=fidelity_eval_by_cluster,
        forwards_used=forwards_used,
        label=_FIDELITY_LABEL,
    )


# --------------------------------------------------------------------------------------
# FormatSelection & select()


def _apply_selection_rule(
    candidates: Sequence[ArmOutcome],
    replica: ArmOutcome,
    *,
    rule: SelectionRule,
    noise_units: float,
) -> tuple[ArmOutcome, bool]:
    """Apply ``rule`` strictly to ``fidelity_sel`` and ``bytes`` (never evaluation clusters)."""
    if rule != "min_bytes_no_worse_than_replica":  # pragma: no cover - validated by caller
        raise _err(f"unknown selection rule {rule!r}", path="rule")

    eligible: list[ArmOutcome] = []
    for arm in candidates:
        if arm.name == replica.name:
            continue
        if arm.bytes > replica.bytes:
            continue
        margin = arm.fidelity_sel - replica.fidelity_sel
        if noise_units > 0.0:
            dominates = margin > noise_units
        else:
            dominates = (arm.bytes < replica.bytes and margin >= 0.0) or (
                arm.bytes == replica.bytes and margin > 0.0
            )
        if dominates:
            eligible.append(arm)

    if not eligible:
        return replica, True
    picked = min(eligible, key=lambda a: (a.bytes, -a.fidelity_sel, a.name))
    return picked, False


def _rule_hash_for(rule: SelectionRule) -> str:
    return canonical_digest(
        [
            "arah-pareto-rule-v1",
            rule,
            inspect.getsource(_apply_selection_rule),
        ]
    )


@dataclass(frozen=True, slots=True)
class FormatSelection:
    """Complete outcome-capture selection record (Amendments E, F, and I)."""

    picked: ArmOutcome
    arms: tuple[ArmOutcome, ...]
    oracle_arm: ArmOutcome
    random_arm: ArmOutcome
    capture_fraction: float | None
    capture_ci_95: tuple[float, float] | None
    deflated_capture_gaussian: float | None
    deflated_capture_dist_free: float | None
    oracle_deflated_gaussian: float
    oracle_deflated_dist_free: float
    selection_score_deflated_gaussian: float
    selection_score_deflated_dist_free: float
    selection_k: int
    generator_solvable_rate: float | None
    conditional_capture_fraction: float | None
    hypervolume: float
    fell_back_to_replica: bool
    dof_ledger: DoFLedger | None
    exposure_label: ExposureLabel
    config_digest: str
    rule_hash: str
    rule: SelectionRule = "min_bytes_no_worse_than_replica"

    def __post_init__(self) -> None:
        if not isinstance(self.picked, ArmOutcome):
            raise _err(
                f"FormatSelection.picked must be an ArmOutcome, got {type(self.picked).__name__}",
                path="picked",
            )
        if (
            isinstance(self.arms, (str, bytes))
            or not isinstance(self.arms, Sequence)
            or not self.arms
        ):
            raise _err("FormatSelection.arms must be a non-empty tuple of ArmOutcome", path="arms")
        arms_t = tuple(self.arms)
        seen_names: set[str] = set()
        for idx, arm in enumerate(arms_t):
            if not isinstance(arm, ArmOutcome):
                raise _err(
                    f"FormatSelection.arms[{idx}] must be an ArmOutcome, got {type(arm).__name__}",
                    path=f"arms[{idx}]",
                )
            if arm.name in seen_names:
                raise _err(
                    f"FormatSelection.arms contains duplicate arm name {arm.name!r}",
                    path="arms",
                )
            seen_names.add(arm.name)
        if not isinstance(self.oracle_arm, ArmOutcome):
            raise _err("FormatSelection.oracle_arm must be an ArmOutcome", path="oracle_arm")
        if not isinstance(self.random_arm, ArmOutcome):
            raise _err("FormatSelection.random_arm must be an ArmOutcome", path="random_arm")
        if (
            self.picked not in arms_t
            or self.oracle_arm not in arms_t
            or self.random_arm not in arms_t
        ):
            raise _err(
                "FormatSelection picked, oracle_arm, and random_arm must all belong to arms",
                path="arms",
            )

        cf = _check_opt_finite_float(self.capture_fraction, "FormatSelection.capture_fraction")
        ci: tuple[float, float] | None
        if self.capture_ci_95 is None:
            ci = None
        else:
            if not isinstance(self.capture_ci_95, tuple) or len(self.capture_ci_95) != 2:
                raise _err(
                    f"FormatSelection.capture_ci_95 must be a 2-tuple of floats or None, "
                    f"got {self.capture_ci_95!r}",
                    path="capture_ci_95",
                )
            lo = _check_finite_float(self.capture_ci_95[0], "capture_ci_95[0]")
            hi = _check_finite_float(self.capture_ci_95[1], "capture_ci_95[1]")
            if lo > hi:
                raise _err(
                    f"FormatSelection.capture_ci_95 lower bound {lo!r} > upper bound {hi!r}",
                    path="capture_ci_95",
                )
            ci = (_norm_zero(lo), _norm_zero(hi))

        dcg = _check_opt_finite_float(
            self.deflated_capture_gaussian, "FormatSelection.deflated_capture_gaussian"
        )
        dcdf = _check_opt_finite_float(
            self.deflated_capture_dist_free, "FormatSelection.deflated_capture_dist_free"
        )
        odg = _check_finite_float(
            self.oracle_deflated_gaussian, "FormatSelection.oracle_deflated_gaussian"
        )
        oddf = _check_finite_float(
            self.oracle_deflated_dist_free, "FormatSelection.oracle_deflated_dist_free"
        )
        sdg = _check_finite_float(
            self.selection_score_deflated_gaussian,
            "FormatSelection.selection_score_deflated_gaussian",
        )
        sddf = _check_finite_float(
            self.selection_score_deflated_dist_free,
            "FormatSelection.selection_score_deflated_dist_free",
        )
        sk = _check_pos_int(self.selection_k, "FormatSelection.selection_k")
        gsr = _check_opt_nonneg_float(
            self.generator_solvable_rate, "FormatSelection.generator_solvable_rate"
        )
        if gsr is not None and gsr > 1.0:
            raise _err(
                f"FormatSelection.generator_solvable_rate must be in [0, 1], got {gsr!r}",
                path="generator_solvable_rate",
            )
        ccf = _check_opt_finite_float(
            self.conditional_capture_fraction, "FormatSelection.conditional_capture_fraction"
        )
        hv = _check_finite_float(self.hypervolume, "FormatSelection.hypervolume", nonneg=True)
        if type(self.fell_back_to_replica) is not bool:
            raise _err(
                f"FormatSelection.fell_back_to_replica must be a bool, "
                f"got {self.fell_back_to_replica!r}",
                path="fell_back_to_replica",
            )
        dof_snap: DoFLedger | None
        if self.dof_ledger is None:
            dof_snap = None
        elif isinstance(self.dof_ledger, DoFLedger):
            dof_snap = DoFLedger.from_json(self.dof_ledger.to_json())
        else:
            raise _err(
                f"FormatSelection.dof_ledger must be a DoFLedger or None, "
                f"got {type(self.dof_ledger).__name__}",
                path="dof_ledger",
            )
        if type(self.exposure_label) is not str or self.exposure_label not in _EXPOSURE_LABELS:
            raise RoleError(
                f"FormatSelection.exposure_label must be one of {sorted(_EXPOSURE_LABELS)}, "
                f"got {self.exposure_label!r}",
                code="role.label",
                path="exposure_label",
            )
        cd = _check_hex64(self.config_digest, "FormatSelection.config_digest")
        if cd != self.picked.alloc_digest:
            raise _err(
                f"FormatSelection.config_digest {cd!r} must equal picked.alloc_digest "
                f"{self.picked.alloc_digest!r}",
                path="config_digest",
            )
        rh = _check_hex64(self.rule_hash, "FormatSelection.rule_hash")
        if type(self.rule) is not str or self.rule not in _SELECTION_RULES:
            raise _err(
                f"FormatSelection.rule must be one of {sorted(_SELECTION_RULES)}, "
                f"got {self.rule!r}",
                path="rule",
            )

        object.__setattr__(self, "arms", arms_t)
        object.__setattr__(self, "capture_fraction", None if cf is None else _norm_zero(cf))
        object.__setattr__(self, "capture_ci_95", ci)
        object.__setattr__(
            self, "deflated_capture_gaussian", None if dcg is None else _norm_zero(dcg)
        )
        object.__setattr__(
            self, "deflated_capture_dist_free", None if dcdf is None else _norm_zero(dcdf)
        )
        object.__setattr__(self, "oracle_deflated_gaussian", _norm_zero(odg))
        object.__setattr__(self, "oracle_deflated_dist_free", _norm_zero(oddf))
        object.__setattr__(self, "selection_score_deflated_gaussian", _norm_zero(sdg))
        object.__setattr__(self, "selection_score_deflated_dist_free", _norm_zero(sddf))
        object.__setattr__(self, "selection_k", sk)
        object.__setattr__(self, "generator_solvable_rate", gsr)
        object.__setattr__(
            self, "conditional_capture_fraction", None if ccf is None else _norm_zero(ccf)
        )
        object.__setattr__(self, "hypervolume", hv)
        object.__setattr__(self, "dof_ledger", dof_snap)
        object.__setattr__(self, "config_digest", cd)
        object.__setattr__(self, "rule_hash", rh)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FormatSelection):
            return NotImplemented
        return self.to_json() == other.to_json()

    def to_json(self) -> dict[str, Any]:
        return {
            "format": SELECTION_FORMAT,
            "rule": self.rule,
            "rule_hash": self.rule_hash,
            "picked": self.picked.to_json(),
            "arms": [a.to_json() for a in self.arms],
            "oracle_arm": self.oracle_arm.to_json(),
            "random_arm": self.random_arm.to_json(),
            "capture_fraction": self.capture_fraction,
            "capture_ci_95": (
                None
                if self.capture_ci_95 is None
                else [self.capture_ci_95[0], self.capture_ci_95[1]]
            ),
            "deflated_capture_gaussian": self.deflated_capture_gaussian,
            "deflated_capture_dist_free": self.deflated_capture_dist_free,
            "oracle_deflated_gaussian": self.oracle_deflated_gaussian,
            "oracle_deflated_dist_free": self.oracle_deflated_dist_free,
            "selection_score_deflated_gaussian": self.selection_score_deflated_gaussian,
            "selection_score_deflated_dist_free": self.selection_score_deflated_dist_free,
            "selection_k": self.selection_k,
            "generator_solvable_rate": self.generator_solvable_rate,
            "conditional_capture_fraction": self.conditional_capture_fraction,
            "hypervolume": self.hypervolume,
            "fell_back_to_replica": self.fell_back_to_replica,
            "dof_ledger": None if self.dof_ledger is None else self.dof_ledger.to_json(),
            "exposure_label": self.exposure_label,
            "config_digest": self.config_digest,
        }

    @classmethod
    def from_json(cls, d: object) -> FormatSelection:
        """Strict inverse of :meth:`to_json`; raises :class:`~arah.errors.CanonicalFormError`."""
        if not isinstance(d, Mapping) or set(d) != _SELECTION_KEYS:
            raise CanonicalFormError(
                f"FormatSelection JSON requires exact keys {sorted(_SELECTION_KEYS)}, "
                f"got {d!r:.200}",
                code="compress.pareto",
            )
        if d["format"] != SELECTION_FORMAT:
            raise CanonicalFormError(
                f"FormatSelection JSON requires format {SELECTION_FORMAT!r}, got {d['format']!r}",
                code="compress.pareto",
            )
        rule = d["rule"]
        if type(rule) is not str or rule not in _SELECTION_RULES:
            raise CanonicalFormError(
                f"FormatSelection.rule must be one of {sorted(_SELECTION_RULES)}, got {rule!r}",
                code="compress.pareto",
            )
        rh = _check_hex64(d["rule_hash"], "FormatSelection.rule_hash", strict_json=True)
        picked = ArmOutcome.from_json(d["picked"])
        raw_arms = d["arms"]
        if type(raw_arms) is not list or not raw_arms:
            raise CanonicalFormError(
                "FormatSelection.arms must be a non-empty JSON list",
                code="compress.pareto",
            )
        arms = tuple(ArmOutcome.from_json(a) for a in raw_arms)
        oracle_arm = ArmOutcome.from_json(d["oracle_arm"])
        random_arm = ArmOutcome.from_json(d["random_arm"])
        cf = _check_opt_finite_float(
            d["capture_fraction"], "FormatSelection.capture_fraction", strict_json=True
        )
        raw_ci = d["capture_ci_95"]
        ci: tuple[float, float] | None
        if raw_ci is None:
            ci = None
        else:
            if type(raw_ci) is not list or len(raw_ci) != 2:
                raise CanonicalFormError(
                    "FormatSelection.capture_ci_95 must be a 2-element list of floats or null",
                    code="compress.pareto",
                )
            ci = (
                _check_finite_float(raw_ci[0], "capture_ci_95[0]", strict_json=True),
                _check_finite_float(raw_ci[1], "capture_ci_95[1]", strict_json=True),
            )
        dcg = _check_opt_finite_float(
            d["deflated_capture_gaussian"],
            "FormatSelection.deflated_capture_gaussian",
            strict_json=True,
        )
        dcdf = _check_opt_finite_float(
            d["deflated_capture_dist_free"],
            "FormatSelection.deflated_capture_dist_free",
            strict_json=True,
        )
        odg = _check_finite_float(
            d["oracle_deflated_gaussian"],
            "FormatSelection.oracle_deflated_gaussian",
            strict_json=True,
        )
        oddf = _check_finite_float(
            d["oracle_deflated_dist_free"],
            "FormatSelection.oracle_deflated_dist_free",
            strict_json=True,
        )
        sdg = _check_finite_float(
            d["selection_score_deflated_gaussian"],
            "FormatSelection.selection_score_deflated_gaussian",
            strict_json=True,
        )
        sddf = _check_finite_float(
            d["selection_score_deflated_dist_free"],
            "FormatSelection.selection_score_deflated_dist_free",
            strict_json=True,
        )
        sk = _check_pos_int(d["selection_k"], "FormatSelection.selection_k", strict_json=True)
        gsr = _check_opt_nonneg_float(
            d["generator_solvable_rate"],
            "FormatSelection.generator_solvable_rate",
            strict_json=True,
        )
        ccf = _check_opt_finite_float(
            d["conditional_capture_fraction"],
            "FormatSelection.conditional_capture_fraction",
            strict_json=True,
        )
        hv = _check_finite_float(
            d["hypervolume"], "FormatSelection.hypervolume", nonneg=True, strict_json=True
        )
        fb = d["fell_back_to_replica"]
        if type(fb) is not bool:
            raise CanonicalFormError(
                f"FormatSelection.fell_back_to_replica must be a bool, got {fb!r}",
                code="compress.pareto",
            )
        raw_dof = d["dof_ledger"]
        dof_led: DoFLedger | None
        if raw_dof is None:
            dof_led = None
        else:
            try:
                dof_led = DoFLedger.from_json(raw_dof)
            except RoleError as exc:
                raise CanonicalFormError(str(exc), code="compress.pareto") from None
        exp_label = d["exposure_label"]
        if type(exp_label) is not str or exp_label not in _EXPOSURE_LABELS:
            raise CanonicalFormError(
                f"FormatSelection.exposure_label must be one of {sorted(_EXPOSURE_LABELS)}, "
                f"got {exp_label!r}",
                code="compress.pareto",
            )
        cd = _check_hex64(d["config_digest"], "FormatSelection.config_digest", strict_json=True)
        try:
            return cls(
                picked=picked,
                arms=arms,
                oracle_arm=oracle_arm,
                random_arm=random_arm,
                capture_fraction=cf,
                capture_ci_95=ci,
                deflated_capture_gaussian=dcg,
                deflated_capture_dist_free=dcdf,
                oracle_deflated_gaussian=odg,
                oracle_deflated_dist_free=oddf,
                selection_score_deflated_gaussian=sdg,
                selection_score_deflated_dist_free=sddf,
                selection_k=sk,
                generator_solvable_rate=gsr,
                conditional_capture_fraction=ccf,
                hypervolume=hv,
                fell_back_to_replica=fb,
                dof_ledger=dof_led,
                exposure_label=exp_label,  # type: ignore[arg-type]
                config_digest=cd,
                rule_hash=rh,
                rule=rule,  # type: ignore[arg-type]
            )
        except (CompressionError, RoleError) as exc:
            raise CanonicalFormError(str(exc), code="compress.pareto") from None


def _arms_hypervolume(arms: Sequence[ArmOutcome]) -> float:
    """Scale-invariant normalized hypervolume over ``(bytes, eval_loss[, latency])``."""
    b_vals = [_safe_float_int(a.bytes, "ArmOutcome.bytes") for a in arms]
    f_vals = [a.fidelity_eval for a in arms]
    b_min, b_max = min(b_vals), max(b_vals)
    f_min, f_max = min(f_vals), max(f_vals)
    b_span = max(_check_finite_result(b_max - b_min, "arms byte span"), 1.0)
    f_span = max(_check_finite_result(f_max - f_min, "arms fidelity span"), 1e-18)

    has_lat = all(a.latency_ms is not None for a in arms)
    if has_lat:
        l_vals = [a.latency_ms if a.latency_ms is not None else 0.0 for a in arms]
        l_min, l_max = min(l_vals), max(l_vals)
        l_span = max(_check_finite_result(l_max - l_min, "arms latency span"), 1e-18)
        pts3 = [
            ((b - b_min) / b_span, (f_max - f) / f_span, (lat - l_min) / l_span)
            for b, f, lat in zip(b_vals, f_vals, l_vals, strict=True)
        ]
        return _hv_3d(pts3, (1.1, 1.1, 1.1))

    pts2 = [
        ((b - b_min) / b_span, (f_max - f) / f_span) for b, f in zip(b_vals, f_vals, strict=True)
    ]
    return _hv_2d(pts2, (1.1, 1.1))


def select(
    arms: Sequence[ArmOutcome],
    *,
    rule: SelectionRule = "min_bytes_no_worse_than_replica",
    noise_units: float,
    seed: int,
    n_boot: int = 1000,
    solvable_threshold: float | None = None,
    dof: DoFLedger | None = None,
    exposure_label: ExposureLabel = "fresh-to-author",
    replica_name: str = "replica",
    random_name: str = "random",
    selection_k: int | None = None,
) -> FormatSelection:
    """Select an arm using ``fidelity_sel`` only and compute outcome-capture diagnostics.

    * Applies ``rule`` strictly to ``fidelity_sel`` and ``bytes`` (mutating evaluation
      clusters never changes ``picked``).
    * **Conservative certification semantics** for ``min_bytes_no_worse_than_replica``:
      only non-random, non-replica candidate arms with ``arm.bytes <= replica.bytes`` are
      considered. When ``noise_units > 0.0``, an arm is eligible only if it strictly beats
      the replica by more than the noise band
      (``arm.fidelity_sel - replica.fidelity_sel > noise_units``), avoiding inconclusive
      picks within measurement noise. When ``noise_units == 0.0`` (noiseless), an arm is
      eligible on strict Pareto dominance over the replica: either
      ``arm.bytes < replica.bytes and arm.fidelity_sel >= replica.fidelity_sel`` (allowing
      exact byte reduction at equal fidelity) or
      ``arm.bytes == replica.bytes and arm.fidelity_sel > replica.fidelity_sel``. Among
      eligible arms, picks minimum ``bytes`` (tie-breaking by highest ``fidelity_sel``,
      then ``name``); if none is eligible, falls back to ``replica`` with
      ``fell_back_to_replica=True``.
    * Computes ``capture_fraction = (picked - random) / (oracle - random)`` on evaluation
      clusters, deterministic cluster-bootstrap 95% CI, both Gaussian
      ``sigma * sqrt(2 * ln(K))`` and distribution-free ``sigma * sqrt(K - 1)``
      winner's-curse deflations (Amendments E & F), optional ``generator_solvable_rate`` and
      ``conditional_capture_fraction`` (Amendment I), normalized hypervolume, DoF ledger,
      exposure label, ``config_digest``, and ``rule_hash``. When ``oracle_eval <= random_eval``
      (no positive oracle-over-random gap to capture), ``capture_fraction``,
      ``deflated_capture_gaussian``, ``deflated_capture_dist_free``, and ``capture_ci_95``
      are ``None`` (and similarly ``conditional_capture_fraction`` is ``None`` when solvable
      clusters have no positive oracle-over-random gap).
    """
    if isinstance(arms, (str, bytes)) or not isinstance(arms, Sequence) or not arms:
        raise _err("select() requires a non-empty sequence of ArmOutcome", path="arms")
    if type(rule) is not str or rule not in _SELECTION_RULES:
        raise _err(
            f"rule must be one of {sorted(_SELECTION_RULES)}, got {rule!r}",
            path="rule",
        )
    sigma = _check_finite_float(noise_units, "noise_units", nonneg=True)
    if type(seed) is not int:
        raise _err(f"seed must be an int (not bool), got {seed!r}", path="seed")
    _check_pos_int(n_boot, "n_boot")
    solv_thresh = _check_opt_finite_float(solvable_threshold, "solvable_threshold")
    if dof is not None and not isinstance(dof, DoFLedger):
        raise _err(
            f"dof must be a DoFLedger or None, got {type(dof).__name__}",
            path="dof",
        )
    if type(exposure_label) is not str or exposure_label not in _EXPOSURE_LABELS:
        raise RoleError(
            f"exposure_label must be one of {sorted(_EXPOSURE_LABELS)}, got {exposure_label!r}",
            code="role.label",
            path="exposure_label",
        )
    rep_name = _check_nonempty_str(replica_name, "replica_name")
    rnd_name = _check_nonempty_str(random_name, "random_name")
    if rep_name == rnd_name:
        raise _err("replica_name and random_name must be distinct", path="replica_name")

    by_name: dict[str, ArmOutcome] = {}
    arm_list: list[ArmOutcome] = []
    cluster_keys: set[str] | None = None
    for idx, arm in enumerate(arms):
        if not isinstance(arm, ArmOutcome):
            raise _err(
                f"arms[{idx}] must be an ArmOutcome, got {type(arm).__name__}",
                path=f"arms[{idx}]",
            )
        if arm.name in by_name:
            raise _err(f"duplicate arm name {arm.name!r} in arms", path="arms")
        ckeys = set(arm.fidelity_eval_by_cluster)
        if cluster_keys is None:
            cluster_keys = ckeys
        elif ckeys != cluster_keys:
            raise _err(
                f"arm {arm.name!r} has evaluation clusters {sorted(ckeys)}, expected "
                f"{sorted(cluster_keys)}",
                path=arm.name,
            )
        by_name[arm.name] = arm
        arm_list.append(arm)

    if rep_name not in by_name:
        raise _err(
            f"select() requires a baseline replica arm named {rep_name!r}",
            path="arms",
            hint=f"include an ArmOutcome with name={rep_name!r} or pass replica_name=",
        )
    if rnd_name not in by_name:
        raise _err(
            f"select() requires a matched random control arm named {rnd_name!r}",
            path="arms",
            hint=f"include an ArmOutcome with name={rnd_name!r} or pass random_name=",
        )

    replica_arm = by_name[rep_name]
    random_arm = by_name[rnd_name]
    candidates = [a for a in arm_list if a.name != rnd_name]

    # Selection step: STRICTLY uses fidelity_sel and bytes ONLY!
    picked, fell_back = _apply_selection_rule(candidates, replica_arm, rule=rule, noise_units=sigma)

    # Effective selection count K (Amendment E & F).
    if selection_k is not None:
        k_sel = _check_pos_int(selection_k, "selection_k")
    else:
        k_sel = len(candidates)

    penalty_gauss = _norm_zero(
        _check_finite_result(sigma * math.sqrt(2.0 * math.log(k_sel)), "Gaussian penalty")
    )
    penalty_dist_free = _norm_zero(
        _check_finite_result(
            sigma * math.sqrt(_safe_float_int(k_sel - 1, "selection_k")),
            "distribution-free penalty",
        )
    )

    # Evaluation-probe outcome capture.
    assert cluster_keys is not None
    clusters = sorted(cluster_keys)
    n_clusters = len(clusters)

    oracle_arm = max(candidates, key=lambda a: (a.fidelity_eval, -a.bytes, a.name))
    picked_eval = picked.fidelity_eval
    random_eval = random_arm.fidelity_eval
    oracle_eval = oracle_arm.fidelity_eval

    denom = _check_finite_result(oracle_eval - random_eval, "oracle-over-random gap")
    if denom <= 0.0:
        capture: float | None = None
        deflated_gauss: float | None = None
        deflated_df: float | None = None
        ci_95: tuple[float, float] | None = None
    else:
        capture = _norm_zero(
            _check_finite_result((picked_eval - random_eval) / denom, "capture_fraction")
        )
        deflated_gauss = _norm_zero(
            _check_finite_result(
                ((picked_eval - penalty_gauss) - random_eval) / denom,
                "deflated_capture_gaussian",
            )
        )
        deflated_df = _norm_zero(
            _check_finite_result(
                ((picked_eval - penalty_dist_free) - random_eval) / denom,
                "deflated_capture_dist_free",
            )
        )

        # Deterministic cluster bootstrap 95% CI (dedicated local RNG).
        rng = random.Random(seed)
        boot_vals: list[float] = []
        for _ in range(n_boot):
            sample = [clusters[rng.randrange(n_clusters)] for _ in range(n_clusters)]
            p_b = (
                _safe_fsum(
                    (picked.fidelity_eval_by_cluster[c] for c in sample), "bootstrap picked eval"
                )
                / n_clusters
            )
            r_b = (
                _safe_fsum(
                    (random_arm.fidelity_eval_by_cluster[c] for c in sample),
                    "bootstrap random eval",
                )
                / n_clusters
            )
            o_b = max(
                _safe_fsum(
                    (a.fidelity_eval_by_cluster[c] for c in sample), "bootstrap candidate eval"
                )
                / n_clusters
                for a in candidates
            )
            d_b = _check_finite_result(o_b - r_b, "bootstrap oracle-over-random gap")
            if d_b > 0.0:
                boot_vals.append(
                    _check_finite_result((p_b - r_b) / d_b, "bootstrap capture_fraction")
                )
        if boot_vals:
            boot_vals.sort()
            ci_95 = (
                _quantile(boot_vals, 0.025),
                _quantile(boot_vals, 0.975),
            )
        else:
            ci_95 = None

    # Amendment I.3: generator solvability rate and conditional capture fraction.
    gen_solv_rate: float | None = None
    cond_capture: float | None = None
    if solv_thresh is not None:
        solvable = [
            c
            for c in clusters
            if max(a.fidelity_eval_by_cluster[c] for a in candidates) >= solv_thresh
        ]
        gen_solv_rate = _norm_zero(len(solvable) / n_clusters)
        if solvable:
            n_s = len(solvable)
            p_s = (
                _safe_fsum(
                    (picked.fidelity_eval_by_cluster[c] for c in solvable), "solvable picked eval"
                )
                / n_s
            )
            r_s = (
                _safe_fsum(
                    (random_arm.fidelity_eval_by_cluster[c] for c in solvable),
                    "solvable random eval",
                )
                / n_s
            )
            o_s = max(
                _safe_fsum(
                    (a.fidelity_eval_by_cluster[c] for c in solvable), "solvable candidate eval"
                )
                / n_s
                for a in candidates
            )
            d_s = _check_finite_result(o_s - r_s, "solvable oracle-over-random gap")
            if d_s > 0.0:
                cond_capture = _norm_zero(
                    _check_finite_result((p_s - r_s) / d_s, "conditional_capture_fraction")
                )

    return FormatSelection(
        picked=picked,
        arms=tuple(arm_list),
        oracle_arm=oracle_arm,
        random_arm=random_arm,
        capture_fraction=capture,
        capture_ci_95=ci_95,
        deflated_capture_gaussian=deflated_gauss,
        deflated_capture_dist_free=deflated_df,
        oracle_deflated_gaussian=_norm_zero(
            _check_finite_result(oracle_eval - penalty_gauss, "oracle_deflated_gaussian")
        ),
        oracle_deflated_dist_free=_norm_zero(
            _check_finite_result(oracle_eval - penalty_dist_free, "oracle_deflated_dist_free")
        ),
        selection_score_deflated_gaussian=_norm_zero(
            _check_finite_result(
                picked.fidelity_sel - penalty_gauss, "selection_score_deflated_gaussian"
            )
        ),
        selection_score_deflated_dist_free=_norm_zero(
            _check_finite_result(
                picked.fidelity_sel - penalty_dist_free, "selection_score_deflated_dist_free"
            )
        ),
        selection_k=k_sel,
        generator_solvable_rate=gen_solv_rate,
        conditional_capture_fraction=cond_capture,
        hypervolume=_arms_hypervolume(arm_list),
        fell_back_to_replica=fell_back,
        dof_ledger=dof,
        exposure_label=exposure_label,
        config_digest=picked.alloc_digest,
        rule_hash=_rule_hash_for(rule),
        rule=rule,
    )


# --------------------------------------------------------------------------------------
# Leave-one-module-restored causal sensitivity (Amendment I.1)


def _clone_plan_restore_module(plan: CompressionPlan, module_prefix: str) -> CompressionPlan:
    """Copy ``plan`` with every non-alias tensor under ``module_prefix`` restored to ``Keep()``."""
    restored = CompressionPlan(plan.donor, root=plan.root, exclude=plan.exclude)
    asgn = plan.assignments
    reasons = plan.assignment_reasons

    # Assign non-aliases first, then aliases so alias validation always sees materialized targets.
    aliases: list[tuple[str, AliasOf, str]] = []
    for name in plan.active_names:
        fmt = asgn[name]
        if isinstance(fmt, AliasOf):
            aliases.append((name, fmt, reasons[name]))
            continue
        if _module_prefix_of(name) == module_prefix:
            restored.assign(
                name,
                Keep(compute_dtype=None),
                why=f"module_sensitivity: restore {module_prefix!r} to Keep()",
            )
        else:
            restored.assign(name, fmt, why=reasons[name])

    for name, fmt, why in aliases:
        restored.assign(name, fmt, why=why)

    for name, ovs in plan.all_overlays().items():
        if _module_prefix_of(name) == module_prefix:
            continue
        for ov in ovs:
            restored.overlay(name, ov)

    for prefix, emb_entry in plan._embedded_entries().items():
        restored.embed(emb_entry.module, prefix)

    return restored


def module_sensitivity(
    plan: CompressionPlan,
    *,
    build: Callable[[CompressionPlan], nn.Module],
    probe_sel: DatasetRef,
    metric: Callable[[nn.Module, DatasetRef], float | Mapping[str, float]],
    meter: ForwardMeter,
    ledger: ExposureLedger | None = None,
) -> dict[str, float]:
    """Leave-one-module-restored causal sensitivity attribution on ``probe_sel`` (Amendment I).

    Measures the baseline compressed ``plan`` on ``probe_sel``, then restores each module
    prefix one at a time to ``Keep()`` and returns ``{module_prefix: restored_score - baseline}``.
    Positive values identify modules whose compression caused the largest end-to-end fidelity
    drop (including compounding drift across deep sequential trunks).

    Refuses ``evaluation`` and ``holdout`` probes with :class:`~arah.errors.RoleError`.
    """
    if not isinstance(plan, CompressionPlan):
        raise _err(
            f"module_sensitivity() requires a CompressionPlan, got {type(plan).__name__}",
            path="plan",
        )
    plan.donor._check_open()
    if not plan.active_names:
        raise _err("CompressionPlan has no active tensors", path="plan")
    missing = [n for n in plan.active_names if n not in plan.assignments]
    if missing:
        raise _err(
            f"CompressionPlan has {len(missing)} unassigned active tensor(s), starting with "
            f"{missing[0]!r}; assign all active tensors before calling module_sensitivity()",
            path=missing[0],
        )
    if not callable(build):
        raise _err(f"build must be callable, got {type(build).__name__}", path="build")
    if not callable(metric):
        raise _err(f"metric must be callable, got {type(metric).__name__}", path="metric")
    if not isinstance(meter, ForwardMeter):
        raise BudgetError(
            f"module_sensitivity() requires a ForwardMeter, got {type(meter).__name__}",
            code="budget.invalid",
            path="meter",
        )
    if not isinstance(probe_sel, DatasetRef):
        raise RoleError(
            f"probe_sel must be a DatasetRef, got {type(probe_sel).__name__}",
            code="role.selection",
            path="probe_sel",
        )
    if probe_sel.role not in ("selection", "calibration"):
        raise RoleError(
            f"module_sensitivity() requires probe_sel with role 'selection' or 'calibration', "
            f"got {probe_sel.role!r} (never evaluation or holdout)",
            code="role.sealed",
            path="probe_sel",
            hint="measure causal sensitivity on selection or calibration probes only",
        )
    if ledger is not None and not isinstance(ledger, ExposureLedger):
        raise RoleError(
            f"ledger must be an ExposureLedger or None, got {type(ledger).__name__}",
            path="ledger",
        )

    prefixes = sorted({_module_prefix_of(n) for n in plan.active_names})

    def _eval_plan(p: CompressionPlan) -> float:
        try:
            model = build(p)
        except ArahError:
            raise
        except Exception as exc:
            raise _err(
                f"build() raised {type(exc).__name__} during module_sensitivity(): {exc}",
                code="compress.build",
            ) from exc
        if not isinstance(model, nn.Module):
            raise _err(
                f"build() must return a torch.nn.Module, got {type(model).__name__}",
                code="compress.build",
            )
        handle = model.register_forward_pre_hook(meter._observe)
        try:
            return _eval_metric_scalar(metric, model, probe_sel)
        finally:
            handle.remove()

    if ledger is not None and probe_sel.n > 0:
        kind: Literal["selection", "calibration"] = (
            "calibration" if probe_sel.role == "calibration" else "selection"
        )
        ledger.query(
            probe_sel,
            decision="pareto.module_sensitivity",
            n_items=probe_sel.n,
            kind=kind,
            candidates=len(prefixes) + 1,
        )

    baseline = _eval_plan(plan)
    asgn = plan.assignments
    sensitivities: dict[str, float] = {}
    for mp in prefixes:
        mod_tensors = [n for n in plan.active_names if _module_prefix_of(n) == mp]
        already_keep = all(
            (
                isinstance(asgn[n], Keep)
                and asgn[n].compute_dtype is None
                and not plan.overlays_for(n)
            )
            or isinstance(asgn[n], AliasOf)
            for n in mod_tensors
        )
        if already_keep:
            sensitivities[mp] = 0.0
            continue
        restored_plan = _clone_plan_restore_module(plan, mp)
        restored_score = _eval_plan(restored_plan)
        sensitivities[mp] = _norm_zero(
            _check_finite_result(restored_score - baseline, f"module_sensitivity[{mp!r}]")
        )

    return sensitivities


# --------------------------------------------------------------------------------------
# Exact AM-GM equal-distortion water-filling bit allocation


@dataclass(frozen=True, slots=True)
class WaterFillingResult:
    """Exact AM-GM equal-distortion water-filling bit allocation across layers.

    Solves ``min_{b} sum_i w_i 4^{-b_i}`` subject to ``(1/d) sum_i b_i = avg_bits`` and
    ``min_bits <= b_i <= max_bits``. In the unconstrained interior, every layer receives
    ``b_i* = avg_bits + 0.5 * log2(w_i / G(w))`` achieving the exact AM-GM distortion floor
    ``d * G(w) * 4^{-avg_bits}``, where ``G(w) = (prod_j w_j)^{1/d}``.
    """

    bits: tuple[float, ...]
    unconstrained_bits: tuple[float, ...]
    bits_by_layer: Mapping[str, float]
    avg_bits: float
    min_bits: float
    max_bits: float
    geometric_mean_weight: float
    arithmetic_mean_weight: float
    am_gm_distortion_floor: float
    allocated_distortion: float
    uniform_distortion: float
    distortion_ratio_vs_uniform: float
    clipped: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "allocated_distortion": self.allocated_distortion,
            "am_gm_distortion_floor": self.am_gm_distortion_floor,
            "arithmetic_mean_weight": self.arithmetic_mean_weight,
            "avg_bits": self.avg_bits,
            "bits": list(self.bits),
            "bits_by_layer": dict(self.bits_by_layer),
            "clipped": self.clipped,
            "distortion_ratio_vs_uniform": self.distortion_ratio_vs_uniform,
            "geometric_mean_weight": self.geometric_mean_weight,
            "max_bits": self.max_bits,
            "min_bits": self.min_bits,
            "unconstrained_bits": list(self.unconstrained_bits),
            "uniform_distortion": self.uniform_distortion,
        }


def water_filling_bit_allocation(
    layer_weights: Mapping[str, float] | Sequence[float],
    avg_bits: float,
    *,
    min_bits: float = 2.0,
    max_bits: float = 16.0,
) -> WaterFillingResult:
    """Compute exact AM-GM equal-distortion water-filling bit allocation across layers.

    Parameters
    ----------
    layer_weights:
        Strictly positive finite sensitivity weights ``w_i > 0`` (either a mapping
        ``{layer_name: weight}`` or a non-empty sequence of weights).
    avg_bits:
        Target average bitwidth ``b_bar`` satisfying ``min_bits <= avg_bits <= max_bits``.
    min_bits, max_bits:
        Box constraints on per-layer bitwidth (``0 <= min_bits <= max_bits``).
    """
    names: list[str]
    raw_weights: list[object]
    if isinstance(layer_weights, Mapping):
        if not layer_weights:
            raise _err("layer_weights must be non-empty", path="layer_weights")
        names = []
        raw_weights = []
        for k, v in layer_weights.items():
            if type(k) is not str or not k:
                raise _err(
                    f"layer_weights keys must be non-empty strings, got {k!r}",
                    path="layer_weights",
                )
            names.append(k)
            raw_weights.append(v)
    elif isinstance(layer_weights, (str, bytes, bytearray)) or not isinstance(
        layer_weights, Sequence
    ):
        raise _err(
            f"layer_weights must be a non-empty Mapping or Sequence of positive numbers, "
            f"got {type(layer_weights).__name__}",
            path="layer_weights",
        )
    else:
        if len(layer_weights) == 0:
            raise _err("layer_weights must be non-empty", path="layer_weights")
        names = [str(i) for i in range(len(layer_weights))]
        raw_weights = list(layer_weights)

    weights: list[float] = []
    for name, val in zip(names, raw_weights, strict=True):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise _err(
                f"layer_weights[{name!r}] must be a positive finite real number, "
                f"got {type(val).__name__}",
                path="layer_weights",
            )
        try:
            w = float(val)
        except OverflowError as exc:
            raise _err(
                f"layer_weights[{name!r}] overflows float64",
                code="compress.overflow",
                path="layer_weights",
            ) from exc
        if not math.isfinite(w) or w <= 0.0:
            raise _err(
                f"layer_weights[{name!r}] must be finite and > 0, got {val!r}",
                path="layer_weights",
            )
        weights.append(w)

    for label, v in (("avg_bits", avg_bits), ("min_bits", min_bits), ("max_bits", max_bits)):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise _err(
                f"{label} must be a finite real number, got {type(v).__name__}",
                path=label,
            )
    try:
        b_bar = float(avg_bits)
        b_min = float(min_bits)
        b_max = float(max_bits)
    except OverflowError as exc:
        raise _err(
            "avg_bits, min_bits, or max_bits overflowed float64",
            code="compress.overflow",
            path="avg_bits",
        ) from exc
    if not (math.isfinite(b_bar) and math.isfinite(b_min) and math.isfinite(b_max)):
        raise _err("avg_bits, min_bits, and max_bits must be finite", path="avg_bits")
    if b_min < 0.0:
        raise _err(f"min_bits must be >= 0, got {b_min!r}", path="min_bits")
    if b_min > b_max:
        raise _err(
            f"min_bits ({b_min!r}) must be <= max_bits ({b_max!r})",
            path="min_bits",
        )
    if b_bar < b_min or b_bar > b_max:
        raise _err(
            f"avg_bits ({b_bar!r}) must lie in [min_bits={b_min!r}, max_bits={b_max!r}]",
            path="avg_bits",
        )

    d = len(weights)
    log2_w = [math.log2(w) for w in weights]
    mean_log2_w = _safe_fsum(log2_w, "mean log2 weight") / d
    try:
        g_mean_raw = 2.0**mean_log2_w
    except OverflowError as exc:
        raise _err("geometric_mean_weight overflows float64", code="compress.overflow") from exc
    g_mean = _check_finite_result(g_mean_raw, "geometric_mean_weight")
    a_mean = _check_finite_result(_safe_fsum(weights, "weight sum") / d, "arithmetic_mean_weight")

    a_offsets = [0.5 * lw for lw in log2_w]
    unconstrained = tuple(
        _norm_zero(_check_finite_result(b_bar + 0.5 * (lw - mean_log2_w), "unconstrained_bits"))
        for lw in log2_w
    )

    if b_min == b_max:
        alloc = [b_min] * d
        clipped = any(abs(u - b_min) > 1e-12 for u in unconstrained)
    elif all(b_min <= u <= b_max for u in unconstrained):
        alloc = list(unconstrained)
        clipped = False
    else:
        clipped = True
        target_sum = _check_finite_result(d * b_bar, "target bit sum")
        lows = [b_min - a for a in a_offsets]
        highs = [b_max - a for a in a_offsets]
        bps = sorted(set(lows) | set(highs))

        def _sum_at(mu: float) -> float:
            return _safe_fsum(
                (min(b_max, max(b_min, mu + a)) for a in a_offsets), "water-filling bit sum"
            )

        mu_star = bps[0]
        if target_sum <= _sum_at(bps[0]):
            mu_star = bps[0]
        elif target_sum >= _sum_at(bps[-1]):
            mu_star = bps[-1]
        else:
            # Binary search over the sorted breakpoints for the unique active interval.
            lo_idx = 0
            hi_idx = len(bps) - 1
            while hi_idx - lo_idx > 1:
                mid_idx = (lo_idx + hi_idx) // 2
                if _sum_at(bps[mid_idx]) <= target_sum:
                    lo_idx = mid_idx
                else:
                    hi_idx = mid_idx
            s_lo = _sum_at(bps[lo_idx])
            s_hi = _sum_at(bps[hi_idx])
            if abs(target_sum - s_lo) <= 0.0:
                mu_star = bps[lo_idx]
            elif abs(target_sum - s_hi) <= 0.0:
                mu_star = bps[hi_idx]
            else:
                mid_mu = 0.5 * (bps[lo_idx] + bps[hi_idx])
                active_a: list[float] = []
                n_lo = 0
                n_hi = 0
                for a, lo_i, hi_i in zip(a_offsets, lows, highs, strict=True):
                    if mid_mu < lo_i:
                        n_lo += 1
                    elif mid_mu > hi_i:
                        n_hi += 1
                    else:
                        active_a.append(a)
                if active_a:
                    mu_star = (
                        target_sum - n_lo * b_min - n_hi * b_max - _safe_fsum(active_a, "active a")
                    ) / len(active_a)
                else:
                    mu_star = mid_mu
        alloc = [_norm_zero(min(b_max, max(b_min, mu_star + a))) for a in a_offsets]

    try:
        pow4_bar_raw = 4.0 ** (-b_bar)
    except OverflowError as exc:
        raise _err("4^{-avg_bits} overflows float64", code="compress.overflow") from exc
    pow4_bar = _check_finite_result(pow4_bar_raw, "4^{-avg_bits}")
    am_gm_floor = _norm_zero(_check_finite_result(d * g_mean * pow4_bar, "am_gm_distortion_floor"))
    unif_dist = _norm_zero(
        _check_finite_result(
            _safe_fsum((w * pow4_bar for w in weights), "uniform_distortion"),
            "uniform_distortion",
        )
    )
    alloc_terms: list[float] = []
    for w, b in zip(weights, alloc, strict=True):
        try:
            p4 = 4.0 ** (-b)
        except OverflowError as exc:
            raise _err("allocated_distortion overflows float64", code="compress.overflow") from exc
        alloc_terms.append(_check_finite_result(w * p4, "allocated_distortion"))
    alloc_dist = _norm_zero(
        _check_finite_result(
            _safe_fsum(alloc_terms, "allocated_distortion"),
            "allocated_distortion",
        )
    )
    ratio = _norm_zero(
        _check_finite_result(alloc_dist / unif_dist, "distortion_ratio_vs_uniform")
        if unif_dist > 0.0
        else 1.0
    )

    bits_tuple = tuple(alloc)
    by_layer = MappingProxyType(dict(zip(names, bits_tuple, strict=True)))
    return WaterFillingResult(
        bits=bits_tuple,
        unconstrained_bits=unconstrained,
        bits_by_layer=by_layer,
        avg_bits=_norm_zero(b_bar),
        min_bits=_norm_zero(b_min),
        max_bits=_norm_zero(b_max),
        geometric_mean_weight=_norm_zero(g_mean),
        arithmetic_mean_weight=_norm_zero(a_mean),
        am_gm_distortion_floor=am_gm_floor,
        allocated_distortion=alloc_dist,
        uniform_distortion=unif_dist,
        distortion_ratio_vs_uniform=ratio,
        clipped=clipped,
    )
