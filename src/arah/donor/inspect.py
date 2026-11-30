"""Bounded, deterministic, descriptive donor inspection for an LLM reader.

:func:`inspect` streams one tensor unit at a time through :meth:`arah.donor.Donor.view`
(supporting both physical tensors and logical layout views attached via
:meth:`~arah.donor.Donor.with_layout`), keeping resident memory within
``donor.budget_bytes`` and releasing every view immediately after processing.

Every record is purely **descriptive** (``forward_passes_used == 0``; never makes
capability, accuracy, or compression claims). For every ``>= 2D`` finite non-zero unit,
:class:`UnitSummary` pairs the observed statistics with an entry-shuffled null baseline
(:attr:`UnitSummary.shuffled`) computed on a deterministically seeded entry permutation of
the same shape, so a reader can separate genuine low-rank, channel-outlier, or
heavy-tailed spectral structure from a Marchenko-Pastur random-matrix bulk.

Exactness and determinism
-------------------------
* Whole-tensor sparsity (exact zero count / numel), non-finite count, Frobenius norm,
  RMS, and ``max |x|`` are computed via :mod:`arah._exact` under a single outer
  :func:`arah._fpenv.exact_fp` guard.
* Row/column norm quantiles, outlier channels, and singular value spectra are computed in
  ``float64`` (``complex128`` for complex tensors) with exact power-of-2 scaling so extreme
  magnitudes never spuriously overflow or underflow.
* ``seed: int`` is required (no hidden global RNG). Per-unit seeds are derived via
  domain-separated SHA-256 of ``(seed, unit_name, purpose)`` and passed to dedicated
  :class:`torch.Generator` instances, so every unit's summary is independent of global
  :func:`torch.manual_seed` and independent of unit ordering.
* For ``spectrum="topk"`` on matrices whose smaller dimension exceeds
  ``max(4 * k, 64)``, top-``k`` singular values are estimated by deterministic
  Halko-Martinsson-Tropp (2011) subspace iteration (Algorithm 4.4) with explicit
  ``oversampling`` and ``n_iter``; such units (and their enclosing record) are always
  labelled ``"approximate"`` in addition to ``"descriptive"``, and full-spectrum metrics
  (``effective_rank``, ``power_law_alpha``) are reported as ``None`` rather than biased
  top-``k`` estimates.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import sys
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

from arah import _exact
from arah._canonical import canonical_digest, canonical_dumps
from arah._fpenv import exact_fp
from arah.donor.handle import Donor
from arah.errors import DonorError
from arah.tensor_id import dtype_from_name, dtype_name

__all__ = [
    "InspectionRecord",
    "SVDKind",
    "SpectrumKind",
    "UnitStats",
    "UnitSummary",
    "inspect",
]

SpectrumKind = Literal["none", "topk", "full"]
SVDKind = Literal["none", "exact", "randomized"]

_SPECTRUM_KINDS = frozenset({"none", "topk", "full"})
_SVD_KINDS = frozenset({"none", "exact", "randomized"})
_ALLOWED_LABELS = frozenset({"descriptive", "approximate"})
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_UNICODE_DANGEROUS_CODEPOINTS = frozenset(
    {
        0x061C,  # ARABIC LETTER MARK
        0x200E,  # LEFT-TO-RIGHT MARK
        0x200F,  # RIGHT-TO-LEFT MARK
        0x2028,  # LINE SEPARATOR
        0x2029,  # PARAGRAPH SEPARATOR
        0x202A,  # LEFT-TO-RIGHT EMBEDDING
        0x202B,  # RIGHT-TO-LEFT EMBEDDING
        0x202C,  # POP DIRECTIONAL FORMATTING
        0x202D,  # LEFT-TO-RIGHT OVERRIDE
        0x202E,  # RIGHT-TO-LEFT OVERRIDE
        0x2066,  # LEFT-TO-RIGHT ISOLATE
        0x2067,  # RIGHT-TO-LEFT ISOLATE
        0x2068,  # FIRST STRONG ISOLATE
        0x2069,  # POP DIRECTIONAL ISOLATE
    }
)
_QUANTILE_KEYS: tuple[str, ...] = ("p0", "p50", "p90", "p99", "p100")
_QUANTILE_PROBS: tuple[float, ...] = (0.0, 0.50, 0.90, 0.99, 1.0)
_QUANTILE_KEY_SET = frozenset(_QUANTILE_KEYS)

_METHOD_KEYS = frozenset({"svd_kind", "oversampling", "n_iter", "seed", "dtype"})
_UNIT_STATS_KEYS = frozenset(
    {
        "zero_fraction",
        "nonfinite_count",
        "fro_norm",
        "rms",
        "max_abs",
        "row_norm_quantiles",
        "col_norm_quantiles",
        "row_outlier_channels",
        "col_outlier_channels",
        "singular_values",
        "stable_rank",
        "effective_rank",
        "power_law_alpha",
    }
)
_UNIT_SUMMARY_KEYS = frozenset(
    {
        "name",
        "kind",
        "shape",
        "dtype",
        "n_params",
        "stats",
        "shuffled",
        "method",
        "labels",
        "exposed_representations",
    }
)
_RECORD_KEYS = frozenset(
    {
        "donor_digest",
        "seed",
        "spectrum",
        "k",
        "forward_passes_used",
        "units",
        "omitted_units",
        "labels",
    }
)

_MAX_OUTLIER_CHANNELS = 16
_OUTLIER_MEDIAN_FACTOR = 6.0
_EXACT_SVD_MIN_THRESHOLD = 64
_RAND_SVD_OVERSAMPLING = 10
_RAND_SVD_N_ITER = 4
_PL_MIN_EIGENVALUES = 10
_PL_MIN_TAIL = 5
_PL_COARSE_GRID = 256
_PL_REFINE_RADIUS = 16
_SEED_DOMAIN = "arah-inspect-seed-v1"
_TOKEN_SPLIT_RE = re.compile(r"[._/#:\-]+")


# --------------------------------------------------------------------------- validation helpers


def _err(message: str, *, code: str = "donor.invalid", path: str | None = None) -> DonorError:
    return DonorError(message, code=code, path=path)


def _check_utf8_str(value: object, what: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise _err(f"{what} must be a string, got {value!r}")
    if not allow_empty and not value:
        raise _err(f"{what} must be a non-empty string, got {value!r}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise _err(f"{what} must be valid UTF-8 (no lone surrogates), got {value!r}") from None
    return value


def _check_exact_keys(
    d: Mapping[str, Any], expected: frozenset[str], what: str
) -> Mapping[str, Any]:
    if not isinstance(d, Mapping):
        raise _err(f"{what} JSON must be an object, got {type(d).__name__}")
    actual = set(d)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(map(str, actual - expected))
        raise _err(
            f"{what} JSON needs exactly keys {sorted(expected)}; "
            f"missing {missing}, unexpected {extra}"
        )
    return d


def _check_strict_int(value: object, what: str, *, min_value: int | None = None) -> int:
    if type(value) is not int:
        raise _err(f"{what} must be an int (not bool), got {value!r}")
    if min_value is not None and value < min_value:
        raise _err(f"{what} must be >= {min_value}, got {value!r}")
    return value


def _check_strict_float(
    value: object,
    what: str,
    *,
    allow_inf: bool = False,
    min_value: float | None = None,
    strictly_greater_than: float | None = None,
    max_value: float | None = None,
) -> float:
    if type(value) is not float:
        raise _err(f"{what} must be a float, got {value!r}")
    if math.isnan(value):
        raise _err(f"{what} must not be NaN")
    if not allow_inf and not math.isfinite(value):
        raise _err(f"{what} must be finite, got {value!r}")
    if min_value is not None:
        if value < min_value:
            raise _err(f"{what} must be >= {min_value}, got {value!r}")
        if min_value >= 0.0 and value == 0.0 and math.copysign(1.0, value) < 0.0:
            raise _err(f"{what} must not be negative zero (-0.0)")
    if strictly_greater_than is not None and not (value > strictly_greater_than):
        raise _err(f"{what} must be > {strictly_greater_than}, got {value!r}")
    if max_value is not None and value > max_value:
        raise _err(f"{what} must be <= {max_value}, got {value!r}")
    return value


def _check_opt_float(
    value: object,
    what: str,
    *,
    allow_inf: bool = False,
    min_value: float | None = None,
    strictly_greater_than: float | None = None,
    max_value: float | None = None,
) -> float | None:
    if value is None:
        return None
    return _check_strict_float(
        value,
        what,
        allow_inf=allow_inf,
        min_value=min_value,
        strictly_greater_than=strictly_greater_than,
        max_value=max_value,
    )


def _check_quantiles(value: object, what: str) -> dict[str, float] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise _err(f"{what} must be a dict or None, got {type(value).__name__}")
    if set(value) != _QUANTILE_KEY_SET:
        raise _err(f"{what} must have exact keys {list(_QUANTILE_KEYS)}, got {sorted(value)}")
    out: dict[str, float] = {}
    prev = -math.inf
    for key in _QUANTILE_KEYS:
        v = _check_strict_float(value[key], f"{what}[{key!r}]", allow_inf=True, min_value=0.0)
        if v < prev:
            raise _err(
                f"{what} must be non-decreasing across {_QUANTILE_KEYS}, got {out | {key: v}}"
            )
        out[key] = v
        prev = v
    return out


def _check_outlier_tuple(value: object, what: str) -> tuple[int, ...]:
    if type(value) is not tuple:
        raise _err(f"{what} must be a tuple of ints, got {type(value).__name__}")
    if len(value) > _MAX_OUTLIER_CHANNELS:
        raise _err(f"{what} must have at most {_MAX_OUTLIER_CHANNELS} indices, got {len(value)}")
    seen: set[int] = set()
    for i, idx in enumerate(value):
        iv = _check_strict_int(idx, f"{what}[{i}]", min_value=0)
        if iv in seen:
            raise _err(f"{what} contains duplicate channel index {iv}")
        seen.add(iv)
    return value


def _check_nonempty_str_tuple(value: object, what: str, *, unique: bool = True) -> tuple[str, ...]:
    if type(value) is not tuple:
        raise _err(f"{what} must be a tuple of strings, got {type(value).__name__}")
    seen: set[str] = set()
    for i, item in enumerate(value):
        s = _check_utf8_str(item, f"{what}[{i}]", allow_empty=False)
        if unique and s in seen:
            raise _err(f"{what} contains duplicate entry {s!r}")
        seen.add(s)
    return value


def _check_labels(
    value: object,
    what: str,
    *,
    require_approximate: bool,
    approx_reason: str,
) -> tuple[str, ...]:
    labels = _check_nonempty_str_tuple(value, what, unique=True)
    unknown = [lbl for lbl in labels if lbl not in _ALLOWED_LABELS]
    if unknown:
        raise _err(
            f"{what} contains unsupported label(s) {unknown!r}; "
            f"allowed labels are {sorted(_ALLOWED_LABELS)}"
        )
    if "descriptive" not in labels:
        raise _err(f"{what} must include 'descriptive'")
    if require_approximate and "approximate" not in labels:
        raise _err(f"{what} must include 'approximate' {approx_reason}")
    if not require_approximate and "approximate" in labels:
        raise _err(f"{what} must not include 'approximate' unless {approx_reason}")
    return labels


def _check_method(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise _err(f"{what} must be a dict, got {type(value).__name__}")
    _check_exact_keys(value, _METHOD_KEYS, what)
    svd_kind = value["svd_kind"]
    if type(svd_kind) is not str or svd_kind not in _SVD_KINDS:
        raise _err(f"{what}['svd_kind'] must be one of {sorted(_SVD_KINDS)}, got {svd_kind!r}")
    oversampling = _check_strict_int(value["oversampling"], f"{what}['oversampling']", min_value=0)
    n_iter = _check_strict_int(value["n_iter"], f"{what}['n_iter']", min_value=0)
    seed = _check_strict_int(value["seed"], f"{what}['seed']", min_value=0)
    dtype_val = value["dtype"]
    if dtype_val is not None:
        _check_utf8_str(dtype_val, f"{what}['dtype']", allow_empty=False)
        try:
            dtype_from_name(dtype_val)
        except Exception:
            raise _err(f"{what}['dtype'] is not a known arah dtype: {dtype_val!r}") from None
    if svd_kind == "none":
        if oversampling != 0 or n_iter != 0 or dtype_val is not None:
            raise _err(
                f"{what} with svd_kind='none' must have oversampling=0, n_iter=0, dtype=None"
            )
    elif svd_kind == "exact":
        if oversampling != 0 or n_iter != 0 or dtype_val is None:
            raise _err(
                f"{what} with svd_kind='exact' must have oversampling=0, n_iter=0, "
                "and non-None dtype"
            )
    elif dtype_val is None:
        raise _err(f"{what} with svd_kind='randomized' must record a non-None compute dtype")
    return {
        "svd_kind": svd_kind,
        "oversampling": oversampling,
        "n_iter": n_iter,
        "seed": seed,
        "dtype": dtype_val,
    }


# --------------------------------------------------------------------------- data classes


@dataclass(frozen=True)
class UnitStats:
    """Descriptive numerical and spectral statistics for one tensor (or its entry shuffle).

    All fields are purely descriptive; ``None`` marks quantities that are mathematically
    undefined or not computed (for example, norms on empty or non-finite tensors,
    row/column quantiles on 0-D/1-D tensors, or full-spectrum metrics when only a
    randomized top-``k`` SVD ran).
    """

    zero_fraction: float
    nonfinite_count: int
    fro_norm: float | None
    rms: float | None
    max_abs: float | None
    row_norm_quantiles: dict[str, float] | None
    col_norm_quantiles: dict[str, float] | None
    row_outlier_channels: tuple[int, ...]
    col_outlier_channels: tuple[int, ...]
    singular_values: tuple[float, ...]
    stable_rank: float | None
    effective_rank: float | None
    power_law_alpha: float | None

    def __post_init__(self) -> None:
        _check_strict_float(
            self.zero_fraction, "UnitStats.zero_fraction", min_value=0.0, max_value=1.0
        )
        _check_strict_int(self.nonfinite_count, "UnitStats.nonfinite_count", min_value=0)
        _check_opt_float(self.fro_norm, "UnitStats.fro_norm", allow_inf=True, min_value=0.0)
        _check_opt_float(self.rms, "UnitStats.rms", allow_inf=True, min_value=0.0)
        _check_opt_float(self.max_abs, "UnitStats.max_abs", allow_inf=True, min_value=0.0)
        row_q = _check_quantiles(self.row_norm_quantiles, "UnitStats.row_norm_quantiles")
        col_q = _check_quantiles(self.col_norm_quantiles, "UnitStats.col_norm_quantiles")
        object.__setattr__(self, "row_norm_quantiles", row_q)
        object.__setattr__(self, "col_norm_quantiles", col_q)
        _check_outlier_tuple(self.row_outlier_channels, "UnitStats.row_outlier_channels")
        _check_outlier_tuple(self.col_outlier_channels, "UnitStats.col_outlier_channels")
        if type(self.singular_values) is not tuple:
            raise _err(
                f"UnitStats.singular_values must be a tuple of floats, "
                f"got {type(self.singular_values).__name__}"
            )
        prev = math.inf
        for i, sv in enumerate(self.singular_values):
            val = _check_strict_float(
                sv, f"UnitStats.singular_values[{i}]", allow_inf=True, min_value=0.0
            )
            if val > prev:
                raise _err(
                    f"UnitStats.singular_values must be non-increasing (index {i}: {val} > {prev})"
                )
            prev = val
        _check_opt_float(self.stable_rank, "UnitStats.stable_rank", min_value=1.0)
        _check_opt_float(self.effective_rank, "UnitStats.effective_rank", min_value=1.0)
        _check_opt_float(
            self.power_law_alpha, "UnitStats.power_law_alpha", strictly_greater_than=1.0
        )
        if row_q is None and self.row_outlier_channels:
            raise _err(
                "UnitStats.row_outlier_channels must be empty when row_norm_quantiles is None"
            )
        if col_q is None and self.col_outlier_channels:
            raise _err(
                "UnitStats.col_outlier_channels must be empty when col_norm_quantiles is None"
            )
        if self.nonfinite_count > 0 and (
            self.fro_norm is not None
            or self.rms is not None
            or self.max_abs is not None
            or row_q is not None
            or col_q is not None
            or self.row_outlier_channels
            or self.col_outlier_channels
            or self.singular_values
            or self.stable_rank is not None
            or self.effective_rank is not None
            or self.power_law_alpha is not None
        ):
            raise _err(
                "UnitStats with nonfinite_count > 0 must have None for all norms, "
                "quantiles, and spectral scalars, and () for outlier channels and "
                "singular_values"
            )

    def to_json(self) -> dict[str, Any]:
        """Serialize to a canonical-JSON-compatible dict."""
        return {
            "zero_fraction": self.zero_fraction,
            "nonfinite_count": self.nonfinite_count,
            "fro_norm": self.fro_norm,
            "rms": self.rms,
            "max_abs": self.max_abs,
            "row_norm_quantiles": (
                None if self.row_norm_quantiles is None else dict(self.row_norm_quantiles)
            ),
            "col_norm_quantiles": (
                None if self.col_norm_quantiles is None else dict(self.col_norm_quantiles)
            ),
            "row_outlier_channels": list(self.row_outlier_channels),
            "col_outlier_channels": list(self.col_outlier_channels),
            "singular_values": list(self.singular_values),
            "stable_rank": self.stable_rank,
            "effective_rank": self.effective_rank,
            "power_law_alpha": self.power_law_alpha,
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> UnitStats:
        """Strictly deserialize from a JSON object (inverse of :meth:`to_json`)."""
        _check_exact_keys(d, _UNIT_STATS_KEYS, "UnitStats")
        row_out = d["row_outlier_channels"]
        col_out = d["col_outlier_channels"]
        svs = d["singular_values"]
        if type(row_out) is not list:
            raise _err(
                f"UnitStats.row_outlier_channels must be a JSON list, got {type(row_out).__name__}"
            )
        if type(col_out) is not list:
            raise _err(
                f"UnitStats.col_outlier_channels must be a JSON list, got {type(col_out).__name__}"
            )
        if type(svs) is not list:
            raise _err(f"UnitStats.singular_values must be a JSON list, got {type(svs).__name__}")
        row_q = d["row_norm_quantiles"]
        col_q = d["col_norm_quantiles"]
        return cls(
            zero_fraction=d["zero_fraction"],
            nonfinite_count=d["nonfinite_count"],
            fro_norm=d["fro_norm"],
            rms=d["rms"],
            max_abs=d["max_abs"],
            row_norm_quantiles=None
            if row_q is None
            else dict(row_q)
            if isinstance(row_q, Mapping)
            else row_q,
            col_norm_quantiles=None
            if col_q is None
            else dict(col_q)
            if isinstance(col_q, Mapping)
            else col_q,
            row_outlier_channels=tuple(row_out),
            col_outlier_channels=tuple(col_out),
            singular_values=tuple(svs),
            stable_rank=d["stable_rank"],
            effective_rank=d["effective_rank"],
            power_law_alpha=d["power_law_alpha"],
        )


@dataclass(frozen=True)
class UnitSummary:
    """Descriptive summary of one inspected donor tensor unit and its shuffled baseline."""

    name: str
    kind: str
    shape: tuple[int, ...]
    dtype: str
    n_params: int
    stats: UnitStats
    shuffled: UnitStats
    method: dict[str, Any]
    labels: tuple[str, ...]
    exposed_representations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_utf8_str(self.name, "UnitSummary.name", allow_empty=True)
        _check_utf8_str(self.kind, "UnitSummary.kind", allow_empty=False)
        if type(self.shape) is not tuple:
            raise _err(
                f"UnitSummary.shape must be a tuple of ints, got {type(self.shape).__name__}"
            )
        for i, dim in enumerate(self.shape):
            _check_strict_int(dim, f"UnitSummary.shape[{i}]", min_value=0)
        _check_utf8_str(self.dtype, "UnitSummary.dtype", allow_empty=False)
        try:
            dtype_from_name(self.dtype)
        except Exception:
            raise _err(f"UnitSummary.dtype is not a known arah dtype: {self.dtype!r}") from None
        n_params = _check_strict_int(self.n_params, "UnitSummary.n_params", min_value=0)
        expected_params = math.prod(self.shape)
        if n_params != expected_params:
            raise _err(
                f"UnitSummary.n_params ({n_params}) must equal prod(shape) ({expected_params})"
            )
        if not isinstance(self.stats, UnitStats):
            raise _err(f"UnitSummary.stats must be UnitStats, got {type(self.stats).__name__}")
        if not isinstance(self.shuffled, UnitStats):
            raise _err(
                f"UnitSummary.shuffled must be UnitStats, got {type(self.shuffled).__name__}"
            )
        clean_method = _check_method(self.method, "UnitSummary.method")
        object.__setattr__(self, "method", clean_method)
        svd_kind = clean_method["svd_kind"]
        _check_labels(
            self.labels,
            "UnitSummary.labels",
            require_approximate=(svd_kind == "randomized"),
            approx_reason="when svd_kind='randomized'",
        )
        _check_nonempty_str_tuple(
            self.exposed_representations, "UnitSummary.exposed_representations"
        )

        # Cross-field invariants across stats, shuffled, shape, and method.
        if self.stats.nonfinite_count > n_params:
            raise _err(
                f"UnitSummary.stats.nonfinite_count ({self.stats.nonfinite_count}) "
                f"must be <= n_params ({n_params})"
            )
        if self.shuffled.nonfinite_count != self.stats.nonfinite_count:
            raise _err(
                f"UnitSummary.shuffled.nonfinite_count ({self.shuffled.nonfinite_count}) "
                f"must equal stats.nonfinite_count ({self.stats.nonfinite_count})"
            )

        is_matrix = len(self.shape) >= 2 and n_params > 0
        if (not is_matrix or self.stats.nonfinite_count > 0) and svd_kind != "none":
            raise _err(
                f"UnitSummary.method['svd_kind'] must be 'none' for non-matrix, empty, "
                f"or non-finite units, got {svd_kind!r}"
            )

        for field_name, st in (("stats", self.stats), ("shuffled", self.shuffled)):
            if n_params == 0 and (
                st.fro_norm is not None or st.rms is not None or st.max_abs is not None
            ):
                raise _err(
                    f"UnitSummary.{field_name} must have fro_norm=rms=max_abs=None when n_params==0"
                )
            if not is_matrix:
                if (
                    st.row_norm_quantiles is not None
                    or st.col_norm_quantiles is not None
                    or st.row_outlier_channels
                    or st.col_outlier_channels
                    or st.singular_values
                    or st.stable_rank is not None
                    or st.effective_rank is not None
                    or st.power_law_alpha is not None
                ):
                    raise _err(
                        f"UnitSummary.{field_name} must not contain matrix quantiles, "
                        "outlier channels, or spectral stats when len(shape) < 2 or n_params == 0"
                    )
            else:
                out_dim = self.shape[0]
                in_dim = n_params // out_dim
                r_max = min(out_dim, in_dim)
                for idx in st.row_outlier_channels:
                    if idx >= out_dim:
                        raise _err(
                            f"UnitSummary.{field_name}.row_outlier_channels index {idx} "
                            f"out of bounds for out_dim={out_dim}"
                        )
                for idx in st.col_outlier_channels:
                    if idx >= in_dim:
                        raise _err(
                            f"UnitSummary.{field_name}.col_outlier_channels index {idx} "
                            f"out of bounds for in_dim={in_dim}"
                        )
                if svd_kind == "none":
                    if (
                        st.singular_values
                        or st.stable_rank is not None
                        or st.effective_rank is not None
                        or st.power_law_alpha is not None
                    ):
                        raise _err(
                            f"UnitSummary.{field_name} must have empty singular_values and "
                            "None spectral scalars when method['svd_kind']=='none'"
                        )
                else:
                    if len(st.singular_values) > r_max:
                        raise _err(
                            f"UnitSummary.{field_name}.singular_values length "
                            f"({len(st.singular_values)}) exceeds min(out_dim, in_dim) ({r_max})"
                        )
                    if svd_kind == "randomized" and (
                        st.effective_rank is not None or st.power_law_alpha is not None
                    ):
                        raise _err(
                            f"UnitSummary.{field_name} must have effective_rank=None and "
                            "power_law_alpha=None when method['svd_kind']=='randomized'"
                        )

    def to_json(self) -> dict[str, Any]:
        """Serialize to a canonical-JSON-compatible dict."""
        return {
            "name": self.name,
            "kind": self.kind,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "n_params": self.n_params,
            "stats": self.stats.to_json(),
            "shuffled": self.shuffled.to_json(),
            "method": dict(self.method),
            "labels": list(self.labels),
            "exposed_representations": list(self.exposed_representations),
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> UnitSummary:
        """Strictly deserialize from a JSON object (inverse of :meth:`to_json`)."""
        _check_exact_keys(d, _UNIT_SUMMARY_KEYS, "UnitSummary")
        shape = d["shape"]
        labels = d["labels"]
        exposed = d["exposed_representations"]
        stats_raw = d["stats"]
        shuf_raw = d["shuffled"]
        method_raw = d["method"]
        if type(shape) is not list:
            raise _err(f"UnitSummary.shape must be a JSON list, got {type(shape).__name__}")
        if type(labels) is not list:
            raise _err(f"UnitSummary.labels must be a JSON list, got {type(labels).__name__}")
        if type(exposed) is not list:
            raise _err(
                f"UnitSummary.exposed_representations must be a JSON list, "
                f"got {type(exposed).__name__}"
            )
        if not isinstance(stats_raw, Mapping):
            raise _err(f"UnitSummary.stats must be a JSON object, got {type(stats_raw).__name__}")
        if not isinstance(shuf_raw, Mapping):
            raise _err(f"UnitSummary.shuffled must be a JSON object, got {type(shuf_raw).__name__}")
        if not isinstance(method_raw, Mapping):
            raise _err(f"UnitSummary.method must be a JSON object, got {type(method_raw).__name__}")
        return cls(
            name=d["name"],
            kind=d["kind"],
            shape=tuple(shape),
            dtype=d["dtype"],
            n_params=d["n_params"],
            stats=UnitStats.from_json(stats_raw),
            shuffled=UnitStats.from_json(shuf_raw),
            method=dict(method_raw),
            labels=tuple(labels),
            exposed_representations=tuple(exposed),
        )


@dataclass(frozen=True)
class InspectionRecord:
    """Bounded, deterministic, descriptive inspection record for a donor checkpoint."""

    donor_digest: str
    seed: int
    spectrum: SpectrumKind
    k: int
    forward_passes_used: int
    units: tuple[UnitSummary, ...]
    omitted_units: int
    labels: tuple[str, ...]

    def __post_init__(self) -> None:
        digest = _check_utf8_str(
            self.donor_digest, "InspectionRecord.donor_digest", allow_empty=False
        )
        if _HEX64_RE.fullmatch(digest) is None:
            raise _err(
                f"InspectionRecord.donor_digest must be 64 lowercase hex characters, "
                f"got {self.donor_digest!r}"
            )
        _check_strict_int(self.seed, "InspectionRecord.seed")
        if type(self.spectrum) is not str or self.spectrum not in _SPECTRUM_KINDS:
            raise _err(
                f"InspectionRecord.spectrum must be one of {sorted(_SPECTRUM_KINDS)}, "
                f"got {self.spectrum!r}"
            )
        _check_strict_int(self.k, "InspectionRecord.k", min_value=1)
        fp_used = _check_strict_int(
            self.forward_passes_used, "InspectionRecord.forward_passes_used"
        )
        if fp_used != 0:
            raise _err(f"InspectionRecord.forward_passes_used must always be 0, got {fp_used!r}")
        if type(self.units) is not tuple:
            raise _err(
                f"InspectionRecord.units must be a tuple of UnitSummary, "
                f"got {type(self.units).__name__}"
            )
        seen_names: set[str] = set()
        any_approx = False
        for i, u in enumerate(self.units):
            if not isinstance(u, UnitSummary):
                raise _err(
                    f"InspectionRecord.units[{i}] must be UnitSummary, got {type(u).__name__}"
                )
            if u.name in seen_names:
                raise _err(f"InspectionRecord.units contains duplicate unit name {u.name!r}")
            seen_names.add(u.name)
            u_svd = u.method["svd_kind"]
            if self.spectrum == "none" and u_svd != "none":
                raise _err(
                    f"InspectionRecord.units[{i}] has svd_kind={u_svd!r} "
                    "incompatible with spectrum='none'"
                )
            if self.spectrum == "full" and u_svd == "randomized":
                raise _err(
                    f"InspectionRecord.units[{i}] has svd_kind='randomized' "
                    "incompatible with spectrum='full'"
                )
            if self.spectrum == "topk" and (
                len(u.stats.singular_values) > self.k or len(u.shuffled.singular_values) > self.k
            ):
                raise _err(
                    f"InspectionRecord.units[{i}] singular_values length exceeds k={self.k} "
                    "for spectrum='topk'"
                )
            if "approximate" in u.labels:
                any_approx = True
        _check_strict_int(self.omitted_units, "InspectionRecord.omitted_units", min_value=0)
        _check_labels(
            self.labels,
            "InspectionRecord.labels",
            require_approximate=any_approx,
            approx_reason="when any unit is approximate",
        )

    def to_json(self) -> dict[str, Any]:
        """Serialize to a bounded, canonical-JSON-compatible dict."""
        return {
            "donor_digest": self.donor_digest,
            "seed": self.seed,
            "spectrum": self.spectrum,
            "k": self.k,
            "forward_passes_used": self.forward_passes_used,
            "units": [u.to_json() for u in self.units],
            "omitted_units": self.omitted_units,
            "labels": list(self.labels),
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> InspectionRecord:
        """Strictly deserialize from a JSON object (inverse of :meth:`to_json`)."""
        _check_exact_keys(d, _RECORD_KEYS, "InspectionRecord")
        units_raw = d["units"]
        labels_raw = d["labels"]
        if type(units_raw) is not list:
            raise _err(
                f"InspectionRecord.units must be a JSON list, got {type(units_raw).__name__}"
            )
        if type(labels_raw) is not list:
            raise _err(
                f"InspectionRecord.labels must be a JSON list, got {type(labels_raw).__name__}"
            )
        parsed_units: list[UnitSummary] = []
        for i, item in enumerate(units_raw):
            if not isinstance(item, Mapping):
                raise _err(
                    f"InspectionRecord.units[{i}] must be a JSON object, got {type(item).__name__}"
                )
            parsed_units.append(UnitSummary.from_json(item))
        return cls(
            donor_digest=d["donor_digest"],
            seed=d["seed"],
            spectrum=d["spectrum"],
            k=d["k"],
            forward_passes_used=d["forward_passes_used"],
            units=tuple(parsed_units),
            omitted_units=d["omitted_units"],
            labels=tuple(labels_raw),
        )

    @property
    def digest(self) -> str:
        """Canonical SHA-256 hex digest of :meth:`to_json`."""
        return canonical_digest(self.to_json())

    def to_markdown(self, *, max_rows: int = 200, max_chars: int = 20_000) -> str:
        """Render a deterministic, plain-text, strictly bounded Markdown summary table.

        Output length is always ``<= max_chars`` and includes at most ``max_rows`` unit
        rows. When any units are omitted (either by ``max_rows``, ``max_chars``, or
        :attr:`omitted_units`), the output ends with ``... (N more units omitted)``
        whenever ``max_chars`` is large enough to hold the footer.
        """
        _check_strict_int(max_rows, "to_markdown(max_rows=...)", min_value=0)
        _check_strict_int(max_chars, "to_markdown(max_chars=...)", min_value=0)
        if max_chars == 0:
            return ""

        safe_digest = _sanitize_md_cell(self.donor_digest)[:16]
        safe_labels = ",".join(_sanitize_md_cell(lbl) for lbl in self.labels)
        header_lines = [
            "# Donor Inspection (descriptive; forward_passes=0)",
            (
                f"digest={safe_digest} seed={self.seed} spectrum={self.spectrum} "
                f"k={self.k} labels={safe_labels}"
            ),
            "",
            (
                "| unit | kind | shape | dtype | zero% | fro | rms | max | "
                "s1 (shuf) | srank (shuf) | erank | alpha | outliers | flags |"
            ),
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        header = "\n".join(header_lines)

        row_limit = min(max_rows, len(self.units))
        included_rows: list[str] = []
        running_len = len(header)

        for i in range(row_limit):
            row = _format_unit_row(self.units[i])
            rem_after = self.omitted_units + (len(self.units) - (i + 1))
            suffix_len = (1 + len(_omitted_footer(rem_after))) if rem_after > 0 else 0
            if running_len + 1 + len(row) + suffix_len <= max_chars:
                included_rows.append(row)
                running_len += 1 + len(row)
            else:
                break

        shown = len(included_rows)
        rem = self.omitted_units + (len(self.units) - shown)
        body = f"{header}\n" + "\n".join(included_rows) if shown > 0 else header

        if rem > 0:
            footer = _omitted_footer(rem)
            if len(body) + 1 + len(footer) <= max_chars:
                return f"{body}\n{footer}"
            if len(footer) <= max_chars:
                avail = max_chars - len(footer) - 1
                if avail > 0:
                    prefix = body[:avail].rstrip("\n")
                    if prefix and len(prefix) + 1 + len(footer) <= max_chars:
                        return f"{prefix}\n{footer}"
                return footer
            return footer[:max_chars]

        if len(body) <= max_chars:
            return body
        return body[:max_chars]


# --------------------------------------------------------------------------- markdown helpers


def _omitted_footer(n_omitted: int) -> str:
    return f"... ({n_omitted} more units omitted)"


def _sanitize_md_cell(text: str) -> str:
    """Make ``text`` safe inside a single Markdown table cell (no control chars, ANSI,
    Unicode line breaks or bidi controls, or unescaped GFM table pipes)."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if code < 0x20 or 0x7F <= code <= 0x9F:
            out.append(f"\\x{code:02x}")
        elif code in _UNICODE_DANGEROUS_CODEPOINTS:
            out.append(f"\\u{code:04x}")
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "|":
            out.append("\\|")
        elif ch == "`":
            out.append("'")
        else:
            out.append(ch)
    return "".join(out)


def _fmt_float(val: float | None, *, fmt: str = ".3g") -> str:
    if val is None:
        return "-"
    if math.isinf(val):
        return "inf" if val > 0 else "-inf"
    return format(val, fmt)


def _fmt_pair(a: float | None, b: float | None) -> str:
    if a is None and b is None:
        return "-"
    return f"{_fmt_float(a)} ({_fmt_float(b)})"


def _fmt_shape(shape: tuple[int, ...]) -> str:
    if not shape:
        return "()"
    return "x".join(str(d) for d in shape)


def _fmt_outliers(rows: tuple[int, ...], cols: tuple[int, ...]) -> str:
    parts: list[str] = []
    if rows:
        parts.append(f"r:{len(rows)}[{','.join(str(i) for i in rows[:3])}]")
    if cols:
        parts.append(f"c:{len(cols)}[{','.join(str(i) for i in cols[:3])}]")
    return " ".join(parts) if parts else "-"


def _format_unit_row(unit: UnitSummary) -> str:
    st = unit.stats
    sh = unit.shuffled
    s1 = st.singular_values[0] if st.singular_values else None
    sh_s1 = sh.singular_values[0] if sh.singular_values else None

    flags: list[str] = []
    if "approximate" in unit.labels:
        flags.append("approx")
    if st.nonfinite_count > 0:
        flags.append(f"nonfinite={st.nonfinite_count}")
    if unit.exposed_representations:
        flags.append("repr=" + ",".join(_sanitize_md_cell(r) for r in unit.exposed_representations))

    unit_cell = _sanitize_md_cell(unit.name) if unit.name != "" else '""'
    cells = (
        unit_cell,
        _sanitize_md_cell(unit.kind),
        _fmt_shape(unit.shape),
        _sanitize_md_cell(unit.dtype),
        f"{st.zero_fraction * 100.0:.1f}%",
        _fmt_float(st.fro_norm),
        _fmt_float(st.rms),
        _fmt_float(st.max_abs),
        _fmt_pair(s1, sh_s1),
        _fmt_pair(st.stable_rank, sh.stable_rank),
        _fmt_float(st.effective_rank),
        _fmt_float(st.power_law_alpha),
        _fmt_outliers(st.row_outlier_channels, st.col_outlier_channels),
        ";".join(flags) if flags else "-",
    )
    return "| " + " | ".join(cells) + " |"


# --------------------------------------------------------------------------- descriptive metadata


def _split_tokens(name: str) -> list[str]:
    return [tok for tok in _TOKEN_SPLIT_RE.split(name.lower()) if tok]


def _infer_unit_kind(name: str, shape: tuple[int, ...]) -> str:
    ndim = len(shape)
    if ndim == 0:
        return "scalar"
    base = name.rsplit("#", 1)[0].lower()
    tokens = _split_tokens(base)
    if ndim == 1:
        if tokens and tokens[-1] == "bias":
            return "bias"
        if any(
            tok in ("ln", "ln1", "ln2", "ln_f", "norm", "norm1", "norm2", "rms")
            or tok.endswith("norm")
            or tok.startswith(("layernorm", "rmsnorm", "batchnorm", "groupnorm"))
            for tok in tokens
        ):
            return "norm"
        return "vector"
    if ndim == 2:
        if any(
            tok in ("embed", "embedding", "embeddings", "wte", "wpe") or "embed" in tok
            for tok in tokens
        ):
            return "embedding"
        return "matrix"
    if any("conv" in tok for tok in tokens):
        return "conv"
    return "tensor"


def _detect_exposed_representations(name: str) -> tuple[str, ...]:
    tags: set[str] = set()
    base, has_hash, suffix = name.partition("#")
    if has_hash:
        if suffix == "q" or suffix.startswith("q.h"):
            tags.add("attention_query")
        elif suffix == "k" or suffix.startswith("k.h"):
            tags.add("attention_key")
        elif suffix == "v" or suffix.startswith("v.h"):
            tags.add("attention_value")
        elif suffix == "gate":
            tags.add("glu_gate")
        elif suffix == "up":
            tags.add("glu_up")
        elif suffix.startswith("expert"):
            tags.add("moe_expert")

    lower_base = base.lower()
    tokens = _split_tokens(lower_base)
    token_set = set(tokens)

    if any(
        tok in ("pair", "evoformer", "triangle", "distogram", "pairwise") or "pair" in tok
        for tok in tokens
    ):
        tags.add("pair_2d")

    if not has_hash:
        if (
            any(tok in ("qkv", "c_attn") for tok in tokens)
            or "qkv" in lower_base
            or "in_proj" in lower_base
        ):
            tags.add("attention_qkv")
        else:
            if "q_proj" in lower_base or "wq" in token_set or "query" in token_set:
                tags.add("attention_query")
            if "k_proj" in lower_base or "wk" in token_set or "key" in token_set:
                tags.add("attention_key")
            if "v_proj" in lower_base or "wv" in token_set or "value" in token_set:
                tags.add("attention_value")
        if "o_proj" in lower_base or "out_proj" in lower_base or "wo" in token_set:
            tags.add("attention_output")

    if any(tok in ("embed", "embedding", "embeddings", "wte", "wpe") for tok in tokens):
        tags.add("token_1d")
    if (not has_hash and any(tok in ("mlp", "ffn", "fc1", "fc2") for tok in tokens)) or any(
        p in lower_base for p in ("gate_proj", "up_proj", "down_proj")
    ):
        tags.add("mlp_1d")
    if "patch_embed" in lower_base or "conv2d" in lower_base:
        tags.add("spatial_2d")

    return tuple(sorted(tags))


# --------------------------------------------------------------------------- numerical kernels


def _derive_unit_seed(seed: int, unit_name: str, purpose: str) -> int:
    digest = hashlib.sha256(
        canonical_dumps([_SEED_DOMAIN, seed, unit_name, purpose]).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def _exact_zero_count(t: torch.Tensor) -> int:
    """Count elements equal to zero in bounded row-major chunks (handles all dtypes)."""
    n = t.numel()
    if n == 0:
        return 0
    step = _exact.EXACT_CHUNK_ELEMENTS
    zeros = 0
    if t.is_complex():
        for lo in range(0, n, step):
            piece = _exact._flat_range(t, lo, min(n, lo + step))
            zeros += int(((piece.real == 0) & (piece.imag == 0)).sum())
    else:
        for lo in range(0, n, step):
            piece = _exact._flat_range(t, lo, min(n, lo + step))
            zeros += int((piece == 0).sum())
    return zeros


def _nonneg_float(x: float) -> float:
    """Normalize negative zero ``-0.0`` to canonical ``+0.0``."""
    return 0.0 if x == 0.0 else x


def _power2_scale(max_abs_f: float) -> float:
    """Exact normal power-of-2 scale factor bringing ``max_abs_f`` near ``O(1)``."""
    if max_abs_f == 0.0 or not math.isfinite(max_abs_f):
        return 1.0
    _, exp = math.frexp(max_abs_f)
    clamped_exp = max(-1022, min(1023, exp))
    return math.ldexp(1.0, clamped_exp)


def _matrix_power2_scale(mat: torch.Tensor) -> float:
    """Exact normal power-of-2 scale factor bringing ``mat`` components near ``O(1)``.

    For complex matrices, uses the maximum magnitude across real and imaginary components
    (always finite for any finite ``complex128`` matrix, even when ``|z| > float64_max``).
    """
    if mat.is_complex():
        max_comp = float(torch.view_as_real(mat).abs().max())
    else:
        max_comp = float(mat.abs().max())
    return _power2_scale(max_comp)


def _norm_quantiles_and_outliers(
    scaled_norms: torch.Tensor,
    scale: float,
) -> tuple[dict[str, float], tuple[int, ...]]:
    """Compute linear-interpolated quantiles (p0..p100) and top-16 outlier indices.

    Quantile interpolation, outlier thresholding (``> 6 * median``), and descending top-16
    ranking all run in power-of-2 scaled space so extreme scales (``~1e308`` or subnormal
    ``~1e-315``) never lose precision or collapse to ``inf``/``0``. Only the returned
    quantile values are multiplied back by ``scale``.
    """
    n = int(scaled_norms.numel())
    assert n >= 1
    sorted_scaled, _ = torch.sort(scaled_norms)
    s_list = sorted_scaled.tolist()
    scaled_quantiles: dict[str, float] = {}
    quantiles: dict[str, float] = {}
    prev_scaled = 0.0
    prev_val = 0.0
    for key, q in zip(_QUANTILE_KEYS, _QUANTILE_PROBS, strict=True):
        pos = q * (n - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        lo_v = float(s_list[lo])
        hi_v = float(s_list[hi])
        if lo == hi or lo_v == hi_v:
            s_val = lo_v
        else:
            frac = pos - lo
            s_val = lo_v + frac * (hi_v - lo_v)
        # Preserve monotonicity across quantile keys against any 1-ULP rounding jitter.
        if s_val < prev_scaled:
            s_val = prev_scaled
        s_val = _nonneg_float(s_val)
        scaled_quantiles[key] = s_val
        prev_scaled = s_val

        val = _nonneg_float(s_val * scale)
        if val < prev_val:
            val = prev_val
        quantiles[key] = val
        prev_val = val

    scaled_median = scaled_quantiles["p50"]
    if scaled_median <= 0.0 or not math.isfinite(scaled_median):
        return quantiles, ()

    threshold = _OUTLIER_MEDIAN_FACTOR * scaled_median
    mask = scaled_norms > threshold
    if not bool(mask.any()):
        return quantiles, ()
    idx_t = torch.nonzero(mask, as_tuple=False).view(-1)
    vals_t = scaled_norms[idx_t]
    pairs = sorted(
        zip(vals_t.tolist(), idx_t.tolist(), strict=True),
        key=lambda pair: (-pair[0], pair[1]),
    )
    outliers = tuple(int(idx) for _, idx in pairs[:_MAX_OUTLIER_CHANNELS])
    return quantiles, outliers


def _randomized_svdvals(
    mat_scaled: torch.Tensor,
    *,
    k: int,
    oversampling: int,
    n_iter: int,
    svd_seed: int,
) -> torch.Tensor:
    """Halko-Martinsson-Tropp (2011) Algorithm 4.4 subspace iteration in float64/complex128.

    Uses a dedicated seeded :class:`torch.Generator` so results are independent of global RNG.
    """
    m, n = mat_scaled.shape
    r_max = min(m, n)
    target = min(k, r_max)
    sketch_dim = min(target + oversampling, r_max)

    # Orient so rows >= cols for smaller Gaussian sketch and QR factorizations.
    work = mat_scaled if m >= n else mat_scaled.mH
    cols = work.shape[1]

    gen = torch.Generator(device="cpu").manual_seed(svd_seed)
    if work.is_complex():
        omega_re = torch.randn((cols, sketch_dim), generator=gen, dtype=torch.float64)
        omega_im = torch.randn((cols, sketch_dim), generator=gen, dtype=torch.float64)
        omega = torch.complex(omega_re, omega_im)
    else:
        omega = torch.randn((cols, sketch_dim), generator=gen, dtype=torch.float64)

    y = work @ omega
    q, _ = torch.linalg.qr(y, mode="reduced")
    for _ in range(n_iter):
        z = work.mH @ q
        q_z, _ = torch.linalg.qr(z, mode="reduced")
        y = work @ q_z
        q, _ = torch.linalg.qr(y, mode="reduced")

    b = q.mH @ work
    s: torch.Tensor = torch.linalg.svdvals(b)
    return s[:target]


def _effective_rank(singular_values: torch.Tensor) -> float | None:
    """Roy-Vetterli (2007) effective rank ``exp(-sum(p_i log p_i))`` on a full spectrum."""
    s = singular_values.to(torch.float64)
    total = float(s.sum())
    if total <= 0.0 or not math.isfinite(total):
        return None
    p = s / total
    p = p[p > 0.0]
    if p.numel() == 0:
        return None
    entropy = float(-(p * torch.log(p)).sum())
    if not math.isfinite(entropy):
        return None
    erank = math.exp(max(0.0, entropy))
    if not math.isfinite(erank):
        return None
    return max(1.0, erank)


def _power_law_alpha(singular_values: torch.Tensor, max_dim: int) -> float | None:
    """Clauset-Shalizi-Newman (2009) continuous power-law MLE on eigenvalues ``sigma_i^2``.

    Filters numerical-zero singular values below ``max(m, n) * eps * sigma_1`` so
    low-rank matrices do not fit LAPACK rounding noise. Returns ``None`` when fewer than
    ``_PL_MIN_EIGENVALUES`` positive eigenvalues remain or the spectrum is degenerate.
    """
    s = singular_values.to(torch.float64)
    if s.numel() < _PL_MIN_EIGENVALUES:
        return None
    sigma_max = float(s.max())
    if sigma_max <= 0.0 or not math.isfinite(sigma_max):
        return None
    eps = float(torch.finfo(torch.float64).eps)
    tol = float(max_dim) * eps * sigma_max
    pos = s[s > tol]
    if pos.numel() < _PL_MIN_EIGENVALUES:
        return None

    # Work in log-eigenvalue space: log(lambda_i) = 2 * log(sigma_i) avoids squaring overflow.
    log_eigs, _ = torch.sort(2.0 * torch.log(pos))
    n_total = int(log_eigs.numel())
    if float(log_eigs[-1] - log_eigs[0]) <= 1e-12:
        return None

    max_idx = n_total - _PL_MIN_TAIL
    rev_cumsum = torch.cumsum(torch.flip(log_eigs, (0,)), dim=0)
    suffix_sum = torch.flip(rev_cumsum, (0,))

    diffs = torch.ones(n_total, dtype=torch.bool)
    diffs[1:] = log_eigs[1:] > log_eigs[:-1]
    cand_indices: list[int] = torch.nonzero(diffs[: max_idx + 1], as_tuple=False).view(-1).tolist()
    if not cand_indices:
        return None

    def _eval_candidate(idx: int) -> tuple[float, float] | None:
        n = n_total - idx
        log_xmin = float(log_eigs[idx])
        denom = float(suffix_sum[idx]) - n * log_xmin
        if denom <= 1e-12 * n or not math.isfinite(denom):
            return None
        alpha = 1.0 + n / denom
        if not math.isfinite(alpha) or alpha <= 1.0:
            return None
        tail_log = log_eigs[idx:]
        cdf_theo = 1.0 - torch.exp((1.0 - alpha) * (tail_log - log_xmin))
        j = torch.arange(n, dtype=torch.float64)
        ks_lo = torch.abs(cdf_theo - j / n)
        ks_hi = torch.abs((j + 1.0) / n - cdf_theo)
        ks = float(torch.maximum(ks_lo, ks_hi).max())
        if not math.isfinite(ks):
            return None
        return ks, alpha

    if len(cand_indices) > 512:
        step = len(cand_indices) / float(_PL_COARSE_GRID)
        coarse_pos = sorted(
            {min(len(cand_indices) - 1, int(i * step)) for i in range(_PL_COARSE_GRID)}
        )
        best_pos = coarse_pos[0]
        best_coarse_ks = math.inf
        for pos_i in coarse_pos:
            res = _eval_candidate(cand_indices[pos_i])
            if res is not None and res[0] < best_coarse_ks:
                best_coarse_ks = res[0]
                best_pos = pos_i
        lo_p = max(0, best_pos - _PL_REFINE_RADIUS)
        hi_p = min(len(cand_indices), best_pos + _PL_REFINE_RADIUS + 1)
        eval_list = [cand_indices[p] for p in sorted(set(coarse_pos) | set(range(lo_p, hi_p)))]
    else:
        eval_list = cand_indices

    best_ks = math.inf
    best_alpha: float | None = None
    for idx in eval_list:
        res = _eval_candidate(idx)
        if res is None:
            continue
        ks, alpha = res
        if ks < best_ks:
            best_ks = ks
            best_alpha = alpha
    return best_alpha


def _compute_stable_rank(
    sum_sq: _exact.Dyadic,
    sigma_1_scaled: float,
    scale: float,
) -> float | None:
    """Compute ``||W||_F^2 / sigma_1^2`` using exact Frobenius sum of squares."""
    if sigma_1_scaled <= 0.0 or not math.isfinite(sigma_1_scaled):
        return None
    sigma_1 = sigma_1_scaled * scale
    if math.isfinite(sigma_1) and sigma_1 > 0.0:
        s1_dyadic = _exact.Dyadic.from_float(sigma_1)
        denom = s1_dyadic * s1_dyadic
        sr, _ = sum_sq.ratio(denom)
    else:
        # Scale is an exact power of 2: scale = 2**e -> scale**2 = 2**(2*e).
        _, exp = math.frexp(scale)
        scale_exp2 = exp - 1  # scale == 2**scale_exp2
        s1_scaled_d = _exact.Dyadic.from_float(sigma_1_scaled)
        denom = _exact.Dyadic(
            s1_scaled_d.num * s1_scaled_d.num,
            2 * s1_scaled_d.exp2 + 2 * scale_exp2,
        )
        sr, _ = sum_sq.ratio(denom)
    if not math.isfinite(sr):
        return None
    return max(1.0, sr)


def _matrix_stats(
    mat: torch.Tensor,
    *,
    zero_fraction: float,
    fro_norm: float,
    rms: float,
    max_abs: float,
    sum_sq: _exact.Dyadic,
    spectrum: SpectrumKind,
    k: int,
    svd_kind: SVDKind,
    svd_seed: int,
) -> UnitStats:
    """Compute row/col quantiles, outlier channels, and spectral descriptors on a 2D matrix."""
    m, n = mat.shape
    r_max = min(m, n)
    scale = _matrix_power2_scale(mat)
    mat_scaled = mat / scale if scale != 1.0 else mat

    row_scaled_norms = torch.linalg.vector_norm(mat_scaled, ord=2, dim=1)
    col_scaled_norms = torch.linalg.vector_norm(mat_scaled, ord=2, dim=0)
    row_q, row_out = _norm_quantiles_and_outliers(row_scaled_norms, scale)
    col_q, col_out = _norm_quantiles_and_outliers(col_scaled_norms, scale)

    if svd_kind == "none":
        return UnitStats(
            zero_fraction=zero_fraction,
            nonfinite_count=0,
            fro_norm=fro_norm,
            rms=rms,
            max_abs=max_abs,
            row_norm_quantiles=row_q,
            col_norm_quantiles=col_q,
            row_outlier_channels=row_out,
            col_outlier_channels=col_out,
            singular_values=(),
            stable_rank=None,
            effective_rank=None,
            power_law_alpha=None,
        )

    if svd_kind == "exact":
        s_scaled = torch.linalg.svdvals(mat_scaled)
        # Ensure non-negative descending order even under minor numerical quirks.
        s_scaled = torch.clamp(s_scaled, min=0.0)
        s_full = s_scaled * scale
        n_keep = r_max if spectrum == "full" else min(k, r_max)
        sv_tuple = tuple(_nonneg_float(float(v)) for v in s_full[:n_keep].tolist())
        sigma_1_scaled = float(s_scaled[0]) if s_scaled.numel() > 0 else 0.0
        stable_rank = _compute_stable_rank(sum_sq, sigma_1_scaled, scale)
        effective_rank = _effective_rank(s_scaled)
        pl_alpha = _power_law_alpha(s_scaled, max(m, n))
    else:
        s_scaled = _randomized_svdvals(
            mat_scaled,
            k=k,
            oversampling=_RAND_SVD_OVERSAMPLING,
            n_iter=_RAND_SVD_N_ITER,
            svd_seed=svd_seed,
        )
        s_scaled = torch.clamp(s_scaled, min=0.0)
        s_scaled, _ = torch.sort(s_scaled, descending=True)
        s_topk = s_scaled * scale
        sv_tuple = tuple(_nonneg_float(float(v)) for v in s_topk.tolist())
        sigma_1_scaled = float(s_scaled[0]) if s_scaled.numel() > 0 else 0.0
        stable_rank = _compute_stable_rank(sum_sq, sigma_1_scaled, scale)
        # Full spectrum is unobserved under randomized top-k SVD; report None honestly.
        effective_rank = None
        pl_alpha = None

    return UnitStats(
        zero_fraction=zero_fraction,
        nonfinite_count=0,
        fro_norm=fro_norm,
        rms=rms,
        max_abs=max_abs,
        row_norm_quantiles=row_q,
        col_norm_quantiles=col_q,
        row_outlier_channels=row_out,
        col_outlier_channels=col_out,
        singular_values=sv_tuple,
        stable_rank=stable_rank,
        effective_rank=effective_rank,
        power_law_alpha=pl_alpha,
    )


def _clear_inner_traceback_frames(
    exc: BaseException,
    *,
    stop_at: BaseException | None = None,
) -> None:
    """Clear unwound inner frames on ``exc`` and its inner causes/contexts.

    Skips active executing frames and stops before ``stop_at`` (any outer exception active
    before acquiring the view) so local tensor views cannot remain pinned in ``exc``.
    """
    seen: set[int] = set()
    if stop_at is not None:
        seen.add(id(stop_at))
    stack: list[BaseException] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        tb = cur.__traceback__
        while tb is not None:
            with contextlib.suppress(RuntimeError):
                tb.tb_frame.clear()
            tb = tb.tb_next
        if cur.__cause__ is not None:
            stack.append(cur.__cause__)
        if cur.__context__ is not None:
            stack.append(cur.__context__)
        if isinstance(cur, BaseExceptionGroup):
            stack.extend(cur.exceptions)


def _inspect_one_unit(
    donor: Donor,
    name: str,
    *,
    spectrum: SpectrumKind,
    k: int,
    seed: int,
) -> UnitSummary:
    """Stream one tensor unit through ``donor.view(name)``, release immediately, and summarize."""
    info = donor.info(name)
    shape = info.shape
    dtype_str = dtype_name(info.dtype)
    n_params = math.prod(shape)
    kind = _infer_unit_kind(name, shape)
    exposed_reprs = _detect_exposed_representations(name)

    unit_svd_seed = _derive_unit_seed(seed, name, "svd")
    shuffle_seed = _derive_unit_seed(seed, name, "shuffle")
    shuffled_svd_seed = _derive_unit_seed(seed, name, "shuffled_svd")

    mat: torch.Tensor | None = None
    work_dtype_str: str | None = None

    outer_exc = sys.exc_info()[1]
    view: torch.Tensor | None = None
    try:
        view = donor.view(name)
        zero_count = _exact_zero_count(view)
        zero_fraction = (zero_count / n_params) if n_params > 0 else 0.0
        sum_sq, nonfinite_count = _exact.exact_sum_sq(view, nonfinite="exclude")
        if n_params > 0 and nonfinite_count == 0:
            fro_norm: float | None = _nonneg_float(sum_sq.sqrt("nearest"))
            rms: float | None = _nonneg_float(_exact.sqrt_ratio(sum_sq, n_params, "nearest"))
            if view.is_complex():
                max_abs: float | None = _nonneg_float(
                    _exact.exact_max_abs(view, squared=True).sqrt("nearest")
                )
            else:
                max_abs = _nonneg_float(_exact.exact_max_abs(view).round_nearest())

            if len(shape) >= 2 and not sum_sq.is_zero():
                work_dtype = torch.complex128 if view.is_complex() else torch.float64
                work_dtype_str = dtype_name(work_dtype)
                # Explicit copy=True detaches mat from the mmap backing `view` even when
                # view is already float64/complex128, so `del view` frees resident_bytes now.
                mat = view.reshape(shape[0], -1).to(dtype=work_dtype, copy=True)
        else:
            fro_norm = None
            rms = None
            max_abs = None
    except BaseException as exc:
        _clear_inner_traceback_frames(exc, stop_at=outer_exc)
        raise
    finally:
        del view

    # Empty, non-finite, or 0D/1D units have no matrix structure or spectrum.
    if n_params == 0 or nonfinite_count > 0 or len(shape) < 2:
        stats = UnitStats(
            zero_fraction=zero_fraction,
            nonfinite_count=nonfinite_count,
            fro_norm=fro_norm,
            rms=rms,
            max_abs=max_abs,
            row_norm_quantiles=None,
            col_norm_quantiles=None,
            row_outlier_channels=(),
            col_outlier_channels=(),
            singular_values=(),
            stable_rank=None,
            effective_rank=None,
            power_law_alpha=None,
        )
        method: dict[str, Any] = {
            "svd_kind": "none",
            "oversampling": 0,
            "n_iter": 0,
            "seed": unit_svd_seed,
            "dtype": None,
        }
        return UnitSummary(
            name=name,
            kind=kind,
            shape=shape,
            dtype=dtype_str,
            n_params=n_params,
            stats=stats,
            shuffled=stats,
            method=method,
            labels=("descriptive",),
            exposed_representations=exposed_reprs,
        )

    # All-zero finite >= 2D tensor: exact quantiles are 0, exact singular values are 0.
    if mat is None:
        m = shape[0]
        n = n_params // m
        r_max = min(m, n)
        zero_q = dict.fromkeys(_QUANTILE_KEYS, 0.0)
        if spectrum == "none":
            svd_kind: SVDKind = "none"
            svs: tuple[float, ...] = ()
            method_dtype: str | None = None
        else:
            svd_kind = "exact"
            n_keep = r_max if spectrum == "full" else min(k, r_max)
            svs = (0.0,) * n_keep
            method_dtype = "complex128" if info.dtype.is_complex else "float64"
        stats = UnitStats(
            zero_fraction=zero_fraction,
            nonfinite_count=0,
            fro_norm=0.0,
            rms=0.0,
            max_abs=0.0,
            row_norm_quantiles=zero_q,
            col_norm_quantiles=dict(zero_q),
            row_outlier_channels=(),
            col_outlier_channels=(),
            singular_values=svs,
            stable_rank=None,
            effective_rank=None,
            power_law_alpha=None,
        )
        method = {
            "svd_kind": svd_kind,
            "oversampling": 0,
            "n_iter": 0,
            "seed": unit_svd_seed,
            "dtype": method_dtype,
        }
        return UnitSummary(
            name=name,
            kind=kind,
            shape=shape,
            dtype=dtype_str,
            n_params=n_params,
            stats=stats,
            shuffled=stats,
            method=method,
            labels=("descriptive",),
            exposed_representations=exposed_reprs,
        )

    # Non-zero finite >= 2D tensor: decide exact vs randomized SVD and run original + shuffled.
    assert fro_norm is not None
    assert rms is not None
    assert max_abs is not None
    m, n = mat.shape
    r_max = min(m, n)
    if spectrum == "none":
        svd_kind = "none"
        oversampling = 0
        n_iter = 0
        method_dtype = None
        unit_labels: tuple[str, ...] = ("descriptive",)
    elif spectrum == "full" or r_max <= max(k * 4, _EXACT_SVD_MIN_THRESHOLD):
        svd_kind = "exact"
        oversampling = 0
        n_iter = 0
        method_dtype = work_dtype_str
        unit_labels = ("descriptive",)
    else:
        svd_kind = "randomized"
        oversampling = _RAND_SVD_OVERSAMPLING
        n_iter = _RAND_SVD_N_ITER
        method_dtype = work_dtype_str
        unit_labels = ("descriptive", "approximate")

    stats = _matrix_stats(
        mat,
        zero_fraction=zero_fraction,
        fro_norm=fro_norm,
        rms=rms,
        max_abs=max_abs,
        sum_sq=sum_sq,
        spectrum=spectrum,
        k=k,
        svd_kind=svd_kind,
        svd_seed=unit_svd_seed,
    )

    if n_params <= 1:
        del mat
        shuffled_stats = stats
    else:
        perm_gen = torch.Generator(device="cpu").manual_seed(shuffle_seed)
        perm = torch.randperm(n_params, generator=perm_gen)
        shuffled_mat = mat.reshape(-1)[perm].reshape(m, n)
        del perm, mat
        shuffled_stats = _matrix_stats(
            shuffled_mat,
            zero_fraction=zero_fraction,
            fro_norm=fro_norm,
            rms=rms,
            max_abs=max_abs,
            sum_sq=sum_sq,
            spectrum=spectrum,
            k=k,
            svd_kind=svd_kind,
            svd_seed=shuffled_svd_seed,
        )
        del shuffled_mat

    method = {
        "svd_kind": svd_kind,
        "oversampling": oversampling,
        "n_iter": n_iter,
        "seed": unit_svd_seed,
        "dtype": method_dtype,
    }
    return UnitSummary(
        name=name,
        kind=kind,
        shape=shape,
        dtype=dtype_str,
        n_params=n_params,
        stats=stats,
        shuffled=shuffled_stats,
        method=method,
        labels=unit_labels,
        exposed_representations=exposed_reprs,
    )


# --------------------------------------------------------------------------- public entry point


def inspect(
    donor: Donor,
    *,
    units: Sequence[str] | None = None,
    spectrum: SpectrumKind = "topk",
    k: int = 16,
    seed: int,
    max_rows: int = 200,
) -> InspectionRecord:
    """Inspect a donor checkpoint descriptively, streaming one unit at a time under budget.

    Parameters
    ----------
    donor:
        Open :class:`~arah.donor.Donor` handle (including layout-wrapped handles from
        :meth:`~arah.donor.Donor.with_layout`).
    units:
        Optional sequence of unit names to inspect in order; ``None`` inspects all exposed
        names from ``donor.names()`` in deterministic sorted order.
    spectrum:
        ``"none"`` (skip SVD), ``"topk"`` (top-``k`` singular values; exact for small
        matrices, deterministic HMT randomized SVD for large ones), or ``"full"`` (exact
        full spectrum).
    k:
        Number of top singular values to report when ``spectrum="topk"`` (positive int).
    seed:
        Required integer seed for deterministic per-unit shuffling and randomized SVD.
        No global RNG state is read or mutated.
    max_rows:
        Maximum number of units to inspect and include in the returned record; remaining
        units are counted in :attr:`InspectionRecord.omitted_units`.
    """
    if not isinstance(donor, Donor):
        raise _err(
            f"inspect() expects a Donor handle, got {type(donor).__name__}",
            code="donor.invalid",
        )
    donor._check_open()

    if type(spectrum) is not str or spectrum not in _SPECTRUM_KINDS:
        raise _err(
            f"inspect(spectrum=...) must be one of {sorted(_SPECTRUM_KINDS)}, got {spectrum!r}"
        )
    _check_strict_int(k, "inspect(k=...)", min_value=1)
    _check_strict_int(seed, "inspect(seed=...)")
    _check_strict_int(max_rows, "inspect(max_rows=...)", min_value=0)

    if units is None:
        selected_names: tuple[str, ...] = donor.names()
    elif isinstance(units, (str, bytes, bytearray)) or not isinstance(units, Sequence):
        raise _err(
            f"inspect(units=...) expects a sequence of tensor names or None, "
            f"got {type(units).__name__}",
            code="donor.invalid",
        )
    else:
        seen: set[str] = set()
        validated: list[str] = []
        for u in units:
            if type(u) is not str:
                raise _err(
                    f"inspect(units=...) entries must be str, got {type(u).__name__}",
                    code="donor.invalid",
                )
            if u in seen:
                raise _err(
                    f"inspect(units=...) contains duplicate unit name {u!r}",
                    code="donor.invalid",
                    path=u,
                )
            donor.info(u)
            seen.add(u)
            validated.append(u)
        selected_names = tuple(validated)

    inspected_names = selected_names[:max_rows]
    omitted_units = len(selected_names) - len(inspected_names)

    summaries: list[UnitSummary] = []
    any_approx = False
    with exact_fp(user_code=False):
        for name in inspected_names:
            summary = _inspect_one_unit(
                donor,
                name,
                spectrum=spectrum,
                k=k,
                seed=seed,
            )
            if "approximate" in summary.labels:
                any_approx = True
            summaries.append(summary)

    record_labels: tuple[str, ...] = (
        ("descriptive", "approximate") if any_approx else ("descriptive",)
    )
    return InspectionRecord(
        donor_digest=donor.digest,
        seed=seed,
        spectrum=spectrum,
        k=k,
        forward_passes_used=0,
        units=tuple(summaries),
        omitted_units=omitted_units,
        labels=record_labels,
    )


class _CallableInspectModule(types.ModuleType):
    """Module subclass making ``arah.donor.inspect(...)`` callable while staying a real module."""

    __wrapped__ = inspect

    def __call__(
        self,
        donor: Donor,
        *,
        units: Sequence[str] | None = None,
        spectrum: SpectrumKind = "topk",
        k: int = 16,
        seed: int,
        max_rows: int = 200,
    ) -> InspectionRecord:
        return inspect(donor, units=units, spectrum=spectrum, k=k, seed=seed, max_rows=max_rows)


sys.modules[__name__].__class__ = _CallableInspectModule
