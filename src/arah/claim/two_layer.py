"""Two-layer exact/float claims and Lean-verified finite-precision barrier certificates (CLAIM.5).

Keeps mathematical statements over ``R`` (:class:`RealLayer`) strictly separated from
finite-precision execution certificates (:class:`FloatLayer`), reusing exact dyadic norms from
:mod:`arah._exact` with zero re-implementation:

* :func:`verify_weight_gap`: exact dyadic Frobenius, max-abs, induced L1/Linf, and Schur
  spectral-norm ceiling ``min(sqrt(||D||_1 ||D||_inf), ||D||_F)``
  (``WeightPerturb.lean`` Theorem 1);
* :func:`certify_topk_margin`: exact discrete top-k / argmax margin stability certificate with
  strict tightness at ``2 * delta_inf`` (``WeightPerturb.lean`` Theorem 5);
* :func:`higham_gamma`, :func:`hybrid_precision_drift`, :func:`check_sub_ulp_stagnation`, and
  :func:`double_rounding_bound`: exact finite-precision drift and ULP barrier diagnostics.
"""

from __future__ import annotations

import contextvars
import math
import numbers
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import torch

from arah._canonical import canonical_digest
from arah._exact import (
    _FLOAT_FORMATS,
    Dyadic,
    ExactNorms,
    _float_bits,
    _nonfinite_mask,
    exact_diff_norms,
)
from arah.claims import Status, _enum
from arah.errors import ArahError, ClaimError, CompressionError, EvalError
from arah.eval.contracts import HardwareEnv
from arah.tensor_id import dtype_name

__all__ = [
    "FloatLayer",
    "MarginCertificate",
    "RealLayer",
    "SubULPReport",
    "TwoLayerClaim",
    "WeightGapCertificate",
    "certify_real_layer",
    "certify_topk_margin",
    "check_sub_ulp_stagnation",
    "double_rounding_bound",
    "higham_gamma",
    "hybrid_precision_drift",
    "verify_weight_gap",
]

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_FORMAL_TOKEN = object()
_ALLOW_FORMAL: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_two_layer_allow_formal", default=None
)
_REAL_LAYER_KEYS = frozenset({"statement", "theorem_ref", "status", "theorem_receipt_digest"})
_WEIGHT_GAP_KEYS = frozenset(
    {
        "frobenius",
        "max_abs",
        "l1_induced",
        "linf_induced",
        "schur_spectral_upper",
        "spectral_bound",
        "exact_norms",
        "shape",
        "reference_dtype",
        "realized_dtype",
    }
)
_MARGIN_KEYS = frozenset(
    {
        "k",
        "delta_inf",
        "required_margin",
        "min_margin",
        "headroom",
        "stable",
        "n_rows",
        "uncertified_indices",
    }
)
_FLOAT_LAYER_KEYS = frozenset(
    {
        "bounded_quantity",
        "norm",
        "input_domain",
        "method",
        "dtype",
        "hardware_env",
        "weight_gap",
        "margin_cert",
        "error_bound",
    }
)
_TWO_LAYER_KEYS = frozenset({"claim_id", "real_layer", "float_layer"})


def _req_str(value: object, what: str) -> str:
    if type(value) is not str or not value.strip():
        raise ClaimError(f"{what} must be a non-empty str, got {value!r}", code="claim.invalid")
    return value


def _req_hex64(value: object, what: str) -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise ClaimError(
            f"{what} must be 64 lowercase hex characters, got {value!r}",
            code="claim.invalid",
        )
    return value


def _req_nonneg_finite(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ClaimError(
            f"{what} must be a finite real >= 0 (not bool), got {value!r}",
            code="claim.invalid",
        )
    try:
        v = float(value)
    except OverflowError:
        raise ClaimError(
            f"{what} overflows float64, got {value!r}", code="claim.overflow"
        ) from None
    if not math.isfinite(v) or v < 0.0:
        raise ClaimError(f"{what} must be finite and >= 0, got {value!r}", code="claim.invalid")
    return v + 0.0


def _req_pos_finite(value: object, what: str) -> float:
    v = _req_nonneg_finite(value, what)
    if v <= 0.0:
        raise ClaimError(f"{what} must be strictly > 0, got {value!r}", code="claim.invalid")
    return v


def _req_finite(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ClaimError(
            f"{what} must be a finite real number (not bool), got {value!r}",
            code="claim.invalid",
        )
    try:
        v = float(value)
    except OverflowError:
        raise ClaimError(
            f"{what} overflows float64, got {value!r}", code="claim.overflow"
        ) from None
    if not math.isfinite(v):
        raise ClaimError(f"{what} must be finite, got {value!r}", code="claim.invalid")
    return v + 0.0


def _req_int(value: object, what: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise ClaimError(
            f"{what} must be an int (not bool), got {value!r}",
            code="claim.invalid",
        )
    if value < min_value:
        raise ClaimError(f"{what} must be >= {min_value}, got {value!r}", code="claim.invalid")
    return value


_F64_MAX_FRAC = Fraction(sys.float_info.max)
_F64_MAX_DYADIC = Dyadic.from_float(sys.float_info.max)


def _fraction_round_up(frac: Fraction) -> float:
    """Return the smallest finite float64 >= ``frac`` (raising ``claim.overflow`` on overflow)."""
    if frac == 0:
        return 0.0
    if frac > _F64_MAX_FRAC or frac < -_F64_MAX_FRAC:
        raise ClaimError(
            "exact rational value overflows float64",
            code="claim.overflow",
        )
    try:
        approx = float(frac)
    except OverflowError:
        raise ClaimError(
            "exact rational value overflows float64",
            code="claim.overflow",
        ) from None
    if not math.isfinite(approx):
        raise ClaimError(
            "exact rational value overflows float64",
            code="claim.overflow",
        )
    if Fraction(approx) < frac:
        nxt = math.nextafter(approx, math.inf)
        if not math.isfinite(nxt):
            raise ClaimError("rounded-up bound overflows float64", code="claim.overflow")
        return nxt
    return approx + 0.0


# --------------------------------------------------------------------------- RealLayer


@dataclass(frozen=True)
class RealLayer:
    """Mathematical statement over exact real numbers ``R``, kept separate from float execution.

    ``status`` defaults to ``Status.speculative`` and cannot be set to ``Status.formal`` or
    ``Status.checked`` directly without a verified theorem receipt via :func:`certify_real_layer`.
    """

    statement: str
    theorem_ref: str | None = None
    status: Status = Status.speculative
    theorem_receipt_digest: str | None = None

    def __post_init__(self) -> None:
        _req_str(self.statement, "RealLayer.statement")
        if self.theorem_ref is not None:
            _req_str(self.theorem_ref, "RealLayer.theorem_ref")
        st: Status = _enum(Status, self.status, "RealLayer.status")
        if st in (Status.formal, Status.checked) and _ALLOW_FORMAL.get() is not _FORMAL_TOKEN:
            raise ClaimError(
                f"RealLayer cannot be constructed directly with status {st.value!r}; "
                "use certify_real_layer() with a verified theorem receipt",
                code="claim.unverified_formal",
            )
        if self.theorem_receipt_digest is not None:
            _req_hex64(self.theorem_receipt_digest, "RealLayer.theorem_receipt_digest")
        if st is Status.formal and self.theorem_receipt_digest is None:
            raise ClaimError(
                "RealLayer with status='formal' requires a verified theorem_receipt_digest",
                code="claim.unverified_formal",
            )
        object.__setattr__(self, "status", st)

    def to_json(self) -> dict[str, Any]:
        return {
            "statement": self.statement,
            "theorem_ref": self.theorem_ref,
            "status": self.status.value,
            "theorem_receipt_digest": self.theorem_receipt_digest,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RealLayer:
        """Strictly deserialize :class:`RealLayer`, demoting ``formal``/``checked`` to heuristic."""
        if not isinstance(data, Mapping) or set(data) != _REAL_LAYER_KEYS:
            raise ClaimError(
                f"RealLayer JSON must have exact keys {sorted(_REAL_LAYER_KEYS)}",
                code="claim.invalid",
            )
        st: Status = _enum(Status, data["status"], "RealLayer.status")
        if st in (Status.formal, Status.checked):
            st = Status.heuristic
        return cls(
            statement=data["statement"],
            theorem_ref=data["theorem_ref"],
            status=st,
            theorem_receipt_digest=data["theorem_receipt_digest"],
        )


def certify_real_layer(
    statement: str,
    theorem_ref: str,
    theorem_artifact: Mapping[str, Any],
) -> RealLayer:
    """Promote a :class:`RealLayer` to ``Status.formal`` from a verified theorem checker receipt.

    ``theorem_artifact`` must be a canonical-JSON mapping with ``passed=True``, matching
    ``theorem_ref``, and non-empty ``checker``.
    """
    stmt = _req_str(statement, "statement")
    ref = _req_str(theorem_ref, "theorem_ref")
    if not isinstance(theorem_artifact, Mapping):
        raise ClaimError(
            "theorem_artifact must be a mapping",
            code="claim.unverified_formal",
        )
    if theorem_artifact.get("passed") is not True:
        raise ClaimError(
            f"theorem receipt for {ref!r} did not pass verification",
            code="claim.unverified_formal",
        )
    if theorem_artifact.get("theorem_ref") != ref:
        raise ClaimError(
            f"theorem receipt theorem_ref {theorem_artifact.get('theorem_ref')!r} != {ref!r}",
            code="claim.unverified_formal",
        )
    _req_str(theorem_artifact.get("checker"), "theorem_artifact.checker")
    try:
        digest = canonical_digest(dict(theorem_artifact))
    except ArahError as exc:
        raise ClaimError(
            f"theorem_artifact is not canonical JSON: {exc}",
            code="claim.invalid",
        ) from None

    reset = _ALLOW_FORMAL.set(_FORMAL_TOKEN)
    try:
        return RealLayer(
            statement=stmt,
            theorem_ref=ref,
            status=Status.formal,
            theorem_receipt_digest=digest,
        )
    finally:
        _ALLOW_FORMAL.reset(reset)


# --------------------------------------------------------------------------- WeightGapCertificate


@dataclass(frozen=True)
class WeightGapCertificate:
    """Exact dyadic weight gap certificate between an ideal reference and realized float tensor.

    Reuses :class:`~arah._exact.ExactNorms` from :func:`~arah._exact.exact_diff_norms`.
    All float64 scalar bounds are rounded UP from exact :class:`~arah._exact.Dyadic` values so
    they remain mathematically valid upper bounds (``WeightPerturb.lean`` Theorem 1).
    """

    frobenius: float
    max_abs: float
    l1_induced: float
    linf_induced: float
    schur_spectral_upper: float
    spectral_bound: Literal["schur", "frobenius"]
    exact_norms: ExactNorms
    shape: tuple[int, ...]
    reference_dtype: str
    realized_dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.exact_norms, ExactNorms):
            raise ClaimError(
                f"WeightGapCertificate.exact_norms must be ExactNorms, "
                f"got {type(self.exact_norms).__name__}",
                code="claim.invalid",
            )
        expected_fro = self.exact_norms.fro_sq.sqrt("up")
        expected_max = self.exact_norms.max_abs.round_up()
        expected_l1 = self.exact_norms.l1.round_up()
        expected_linf = self.exact_norms.linf.round_up()
        expected_spec = self.exact_norms.spectral_upper.round_up()
        for name, got, exp in (
            ("frobenius", self.frobenius, expected_fro),
            ("max_abs", self.max_abs, expected_max),
            ("l1_induced", self.l1_induced, expected_l1),
            ("linf_induced", self.linf_induced, expected_linf),
            ("schur_spectral_upper", self.schur_spectral_upper, expected_spec),
        ):
            if type(got) is not float or got != exp:
                raise ClaimError(
                    f"WeightGapCertificate.{name} ({got!r}) does not match exact dyadic "
                    f"upper bound ({exp!r}); construct via verify_weight_gap()",
                    code="claim.invalid",
                )
        if self.spectral_bound != self.exact_norms.spectral_bound:
            raise ClaimError(
                "WeightGapCertificate.spectral_bound does not match exact_norms.spectral_bound",
                code="claim.invalid",
            )
        if not isinstance(self.shape, tuple) or any(
            type(d) is not int or d < 0 for d in self.shape
        ):
            raise ClaimError(
                f"WeightGapCertificate.shape must be a tuple of non-negative ints, "
                f"got {self.shape!r}",
                code="claim.invalid",
            )
        _req_str(self.reference_dtype, "WeightGapCertificate.reference_dtype")
        _req_str(self.realized_dtype, "WeightGapCertificate.realized_dtype")

    def to_json(self) -> dict[str, Any]:
        return {
            "frobenius": self.frobenius,
            "max_abs": self.max_abs,
            "l1_induced": self.l1_induced,
            "linf_induced": self.linf_induced,
            "schur_spectral_upper": self.schur_spectral_upper,
            "spectral_bound": self.spectral_bound,
            "exact_norms": self.exact_norms.to_json(),
            "shape": list(self.shape),
            "reference_dtype": self.reference_dtype,
            "realized_dtype": self.realized_dtype,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> WeightGapCertificate:
        if not isinstance(data, Mapping) or set(data) != _WEIGHT_GAP_KEYS:
            raise ClaimError(
                f"WeightGapCertificate JSON must have exact keys {sorted(_WEIGHT_GAP_KEYS)}",
                code="claim.invalid",
            )
        try:
            norms = ExactNorms.from_json(data["exact_norms"])
        except ArahError as exc:
            raise ClaimError(
                f"invalid exact_norms in WeightGapCertificate: {exc}", code="claim.invalid"
            ) from None
        raw_shape = data["shape"]
        if not isinstance(raw_shape, list):
            raise ClaimError("WeightGapCertificate.shape must be a list", code="claim.invalid")
        return cls(
            frobenius=data["frobenius"],
            max_abs=data["max_abs"],
            l1_induced=data["l1_induced"],
            linf_induced=data["linf_induced"],
            schur_spectral_upper=data["schur_spectral_upper"],
            spectral_bound=data["spectral_bound"],
            exact_norms=norms,
            shape=tuple(raw_shape),
            reference_dtype=data["reference_dtype"],
            realized_dtype=data["realized_dtype"],
        )


def verify_weight_gap(
    ideal: torch.Tensor,
    realized: torch.Tensor,
) -> WeightGapCertificate:
    """Compute the exact dyadic :class:`WeightGapCertificate` between ``ideal`` and ``realized``.

    Delegates norm computation directly to :func:`arah._exact.exact_diff_norms` (zero rounding
    in intermediate sums; supports mixed floating-point dtypes such as ``float64`` vs ``bfloat16``).
    """
    if not isinstance(ideal, torch.Tensor) or not isinstance(realized, torch.Tensor):
        raise ClaimError(
            "verify_weight_gap requires torch.Tensor inputs for ideal and realized",
            code="claim.invalid",
        )
    try:
        norms = exact_diff_norms(ideal, realized)
    except CompressionError as exc:
        if exc.code == "compress.nonfinite":
            code = "claim.nonfinite"
        elif exc.code == "compress.overflow":
            code = "claim.overflow"
        else:
            code = "claim.invalid"
        raise ClaimError(str(exc), code=code) from None

    return WeightGapCertificate(
        frobenius=norms.fro_sq.sqrt("up"),
        max_abs=norms.max_abs.round_up(),
        l1_induced=norms.l1.round_up(),
        linf_induced=norms.linf.round_up(),
        schur_spectral_upper=norms.spectral_upper.round_up(),
        spectral_bound=norms.spectral_bound,
        exact_norms=norms,
        shape=tuple(ideal.shape),
        reference_dtype=dtype_name(ideal.dtype),
        realized_dtype=dtype_name(realized.dtype),
    )


# --------------------------------------------------------------------------- MarginCertificate


@dataclass(frozen=True)
class MarginCertificate:
    """Exact discrete top-k / argmax margin stability certificate (``WeightPerturb.lean`` Thm 5).

    Certifies ``stable = True`` strictly when every row's sorted boundary margin
    ``s[k - 1] - s[k]`` is strictly greater than ``2 * delta_inf`` in exact dyadic arithmetic.
    """

    k: int
    delta_inf: float
    required_margin: float
    min_margin: float
    headroom: float
    stable: bool
    n_rows: int
    uncertified_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        _req_int(self.k, "MarginCertificate.k", min_value=1)
        d = _req_nonneg_finite(self.delta_inf, "MarginCertificate.delta_inf")
        req = _req_nonneg_finite(self.required_margin, "MarginCertificate.required_margin")
        mm = _req_nonneg_finite(self.min_margin, "MarginCertificate.min_margin")
        hr = _req_finite(self.headroom, "MarginCertificate.headroom")
        if type(self.stable) is not bool:
            raise ClaimError("MarginCertificate.stable must be bool", code="claim.invalid")
        n_rows = _req_int(self.n_rows, "MarginCertificate.n_rows", min_value=1)
        if not isinstance(self.uncertified_indices, tuple) or any(
            type(i) is not int or i < 0 or i >= n_rows for i in self.uncertified_indices
        ):
            raise ClaimError(
                "MarginCertificate.uncertified_indices must be a tuple of valid row indices",
                code="claim.invalid",
            )
        if any(
            a >= b
            for a, b in zip(self.uncertified_indices, self.uncertified_indices[1:], strict=False)
        ):
            raise ClaimError(
                "MarginCertificate.uncertified_indices must be strictly increasing",
                code="claim.invalid",
            )
        if self.stable != (len(self.uncertified_indices) == 0):
            raise ClaimError(
                "MarginCertificate.stable must equal (len(uncertified_indices) == 0)",
                code="claim.invalid",
            )
        d_req = Dyadic(2, 0) * Dyadic.from_float(d)
        expected_req = d_req.round_up()
        if not math.isfinite(expected_req):
            raise ClaimError("2 * delta_inf overflows float64", code="claim.overflow")
        if req != expected_req:
            raise ClaimError(
                f"MarginCertificate.required_margin ({req!r}) must equal exact "
                f"2 * delta_inf ({expected_req!r})",
                code="claim.invalid",
            )
        if self.stable:
            if mm < req or hr <= 0.0:
                raise ClaimError(
                    "stable MarginCertificate requires min_margin >= required_margin and "
                    "headroom > 0",
                    code="claim.invalid",
                )
        else:
            if mm > req or hr > 0.0:
                raise ClaimError(
                    "unstable MarginCertificate requires min_margin <= required_margin and "
                    "headroom <= 0",
                    code="claim.invalid",
                )
        d_mm = Dyadic.from_float(mm)
        d_hr = Dyadic.from_float(hr)
        if hr < (d_mm - d_req).round_down():
            raise ClaimError(
                "MarginCertificate.headroom is inconsistent with min_margin - required_margin",
                code="claim.invalid",
            )
        if mm < sys.float_info.max:
            upper_hr = Dyadic.from_float(math.nextafter(mm, math.inf)) - d_req
            if not (d_hr < upper_hr):
                raise ClaimError(
                    "MarginCertificate.headroom exceeds upper bound implied by "
                    "min_margin - required_margin",
                    code="claim.invalid",
                )
        object.__setattr__(self, "delta_inf", d)
        object.__setattr__(self, "required_margin", req)
        object.__setattr__(self, "min_margin", mm)
        object.__setattr__(self, "headroom", hr)

    def to_json(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "delta_inf": self.delta_inf,
            "required_margin": self.required_margin,
            "min_margin": self.min_margin,
            "headroom": self.headroom,
            "stable": self.stable,
            "n_rows": self.n_rows,
            "uncertified_indices": list(self.uncertified_indices),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> MarginCertificate:
        if not isinstance(data, Mapping) or set(data) != _MARGIN_KEYS:
            raise ClaimError(
                f"MarginCertificate JSON must have exact keys {sorted(_MARGIN_KEYS)}",
                code="claim.invalid",
            )
        raw_idx = data["uncertified_indices"]
        if not isinstance(raw_idx, list):
            raise ClaimError(
                "MarginCertificate.uncertified_indices must be a list",
                code="claim.invalid",
            )
        return cls(
            k=data["k"],
            delta_inf=data["delta_inf"],
            required_margin=data["required_margin"],
            min_margin=data["min_margin"],
            headroom=data["headroom"],
            stable=data["stable"],
            n_rows=data["n_rows"],
            uncertified_indices=tuple(raw_idx),
        )


def _is_row_container(obj: object) -> bool:
    return (isinstance(obj, Sequence) and not isinstance(obj, str | bytes)) or isinstance(
        obj, np.ndarray | torch.Tensor
    )


def _parse_sequence_rows(
    rows: Sequence[Any],
) -> tuple[Literal["int", "float", "mixed"], Any, int, int]:
    n_rows = len(rows)
    if n_rows < 1:
        raise ClaimError("logits must have at least 1 row and 2 classes", code="claim.invalid")
    parsed: list[list[int | float]] = []
    n_classes: int | None = None
    has_int = False
    has_float = False
    for r_idx, row in enumerate(rows):
        if isinstance(row, torch.Tensor):
            t_row = row.detach().cpu()
            if t_row.ndim != 1 or t_row.dtype == torch.bool or t_row.is_complex():
                raise ClaimError(
                    f"logits row {r_idx} must be a 1-D real numeric sequence",
                    code="claim.invalid",
                )
            row_items: Sequence[Any] = t_row.tolist()
        elif isinstance(row, np.ndarray):
            if row.ndim != 1 or row.dtype == np.bool_ or np.iscomplexobj(row):
                raise ClaimError(
                    f"logits row {r_idx} must be a 1-D real numeric sequence",
                    code="claim.invalid",
                )
            row_items = row.tolist()
        elif isinstance(row, Sequence) and not isinstance(row, str | bytes):
            row_items = row
        else:
            raise ClaimError(
                f"logits must be a rectangular 1-D or 2-D sequence; row {r_idx} is "
                f"{type(row).__name__}",
                code="claim.invalid",
            )
        if n_classes is None:
            n_classes = len(row_items)
        elif len(row_items) != n_classes:
            raise ClaimError(
                f"ragged logits sequence: row 0 has length {n_classes}, "
                f"row {r_idx} has length {len(row_items)}",
                code="claim.invalid",
            )
        if n_classes < 2:
            raise ClaimError(
                f"logits must have at least 1 row and 2 classes, got shape ({n_rows}, {n_classes})",
                code="claim.invalid",
            )
        out_row: list[int | float] = []
        for c_idx, val in enumerate(row_items):
            if isinstance(val, bool | complex) or not isinstance(val, numbers.Real):
                raise ClaimError(
                    f"logits[{r_idx}][{c_idx}] must be a real numeric value (not bool/complex), "
                    f"got {type(val).__name__}",
                    code="claim.invalid",
                )
            if isinstance(val, int | np.integer):
                out_row.append(int(val))
                has_int = True
            else:
                try:
                    fv = float(val)
                except (ValueError, TypeError, OverflowError) as exc:
                    raise ClaimError(
                        f"logits[{r_idx}][{c_idx}] cannot be converted to float: {exc}",
                        code="claim.invalid",
                    ) from None
                if not math.isfinite(fv):
                    raise ClaimError(
                        "logits must contain only finite values",
                        code="claim.nonfinite",
                    )
                out_row.append(fv)
                has_float = True
        parsed.append(out_row)

    assert n_classes is not None
    if has_int and not has_float:
        return "int", parsed, n_rows, n_classes
    if has_float and not has_int:
        return "float", np.asarray(parsed, dtype=np.float64), n_rows, n_classes
    return "mixed", parsed, n_rows, n_classes


def _logits_to_2d_exact(
    logits: object,
) -> tuple[Literal["int", "float", "mixed"], Any, int, int]:
    if isinstance(logits, torch.Tensor):
        t = logits.detach().cpu()
        if t.dtype == torch.bool or t.is_complex():
            raise ClaimError(
                f"logits must be real numeric (not bool/complex), got {t.dtype}",
                code="claim.invalid",
            )
        if t.ndim == 1:
            t = t.reshape(1, -1)
        elif t.ndim != 2:
            raise ClaimError(
                f"logits must be 1-D (C,) or 2-D (B, C), got shape {tuple(t.shape)}",
                code="claim.invalid",
            )
        n_rows, n_classes = int(t.shape[0]), int(t.shape[1])
        if n_rows < 1 or n_classes < 2:
            raise ClaimError(
                f"logits must have at least 1 row and 2 classes, got shape ({n_rows}, {n_classes})",
                code="claim.invalid",
            )
        if not t.is_floating_point():
            return "int", t.tolist(), n_rows, n_classes
        arr = t.to(torch.float64).numpy()
        if not bool(np.isfinite(arr).all()):
            raise ClaimError("logits must contain only finite values", code="claim.nonfinite")
        return "float", arr, n_rows, n_classes
    if isinstance(logits, np.ndarray):
        if logits.dtype == np.bool_ or np.iscomplexobj(logits) or logits.dtype.kind not in "iuf":
            raise ClaimError(
                f"logits must be real numeric (not bool/complex), got {logits.dtype}",
                code="claim.invalid",
            )
        arr_nd = logits
        if arr_nd.ndim == 1:
            arr_nd = arr_nd.reshape(1, -1)
        elif arr_nd.ndim != 2:
            raise ClaimError(
                f"logits must be 1-D (C,) or 2-D (B, C), got shape {tuple(arr_nd.shape)}",
                code="claim.invalid",
            )
        n_rows, n_classes = int(arr_nd.shape[0]), int(arr_nd.shape[1])
        if n_rows < 1 or n_classes < 2:
            raise ClaimError(
                f"logits must have at least 1 row and 2 classes, got shape ({n_rows}, {n_classes})",
                code="claim.invalid",
            )
        if arr_nd.dtype.kind in "iu":
            return "int", arr_nd.tolist(), n_rows, n_classes
        arr = np.asarray(arr_nd, dtype=np.float64)
        if not bool(np.isfinite(arr).all()):
            raise ClaimError("logits must contain only finite values", code="claim.nonfinite")
        return "float", arr, n_rows, n_classes
    if isinstance(logits, Sequence) and not isinstance(logits, str | bytes):
        if len(logits) == 0:
            raise ClaimError(
                "logits must have at least 1 row and 2 classes, got empty sequence",
                code="claim.invalid",
            )
        try:
            if _is_row_container(logits[0]):
                return _parse_sequence_rows(logits)
            return _parse_sequence_rows([logits])
        except (ValueError, TypeError) as exc:
            raise ClaimError(f"invalid logits sequence: {exc}", code="claim.invalid") from None
    raise ClaimError(
        f"logits must be a 1-D or 2-D tensor, ndarray, or sequence, got {type(logits).__name__}",
        code="claim.invalid",
    )


def _scalar_to_dyadic(val: int | float) -> Dyadic:
    if type(val) is int:
        return Dyadic(val, 0)
    return Dyadic.from_float(float(val))


def certify_topk_margin(
    logits: torch.Tensor | np.ndarray[Any, Any] | Sequence[Any],
    delta_inf: float,
    k: int = 1,
) -> MarginCertificate:
    """Certify top-k decision stability under worst-case ``L_inf`` perturbation ``delta_inf``.

    Evaluates ``margin = sorted_logits[..., k - 1] - sorted_logits[..., k]`` and checks strict
    inequality ``margin > 2 * delta_inf`` in exact :class:`~arah._exact.Dyadic` arithmetic
    (exact sharpness at ``2 * delta_inf`` per ``WeightPerturb.lean`` Theorem 5). Integer tensors,
    integer NumPy arrays, and Python ``int`` sequences are never cast through ``float64``.
    """
    kind, data, n_rows, n_classes = _logits_to_2d_exact(logits)
    delta = _req_nonneg_finite(delta_inf, "delta_inf")
    k_int = _req_int(k, "k", min_value=1)
    if k_int >= n_classes:
        raise ClaimError(
            f"k must satisfy 1 <= k < C (C={n_classes}), got k={k_int}",
            code="claim.invalid",
        )

    d_req = Dyadic(2, 0) * Dyadic.from_float(delta)
    req_f = d_req.round_up()
    if not math.isfinite(req_f):
        raise ClaimError("2 * delta_inf overflows float64", code="claim.overflow")

    min_d_margin: Dyadic | None = None
    min_d_headroom: Dyadic | None = None
    uncertified: list[int] = []

    try:
        if kind == "float":
            sorted_desc = np.sort(data, axis=1)[:, ::-1]
            for idx in range(n_rows):
                d_hi = Dyadic.from_float(float(sorted_desc[idx, k_int - 1]))
                d_lo = Dyadic.from_float(float(sorted_desc[idx, k_int]))
                d_margin = d_hi - d_lo
                d_headroom = d_margin - d_req
                if not (d_margin > d_req):
                    uncertified.append(idx)
                if min_d_margin is None or d_margin < min_d_margin:
                    min_d_margin = d_margin
                if min_d_headroom is None or d_headroom < min_d_headroom:
                    min_d_headroom = d_headroom
        elif kind == "int":
            for idx in range(n_rows):
                row_sorted: list[int] = sorted(data[idx], reverse=True)
                d_margin = Dyadic(row_sorted[k_int - 1] - row_sorted[k_int], 0)
                d_headroom = d_margin - d_req
                if not (d_margin > d_req):
                    uncertified.append(idx)
                if min_d_margin is None or d_margin < min_d_margin:
                    min_d_margin = d_margin
                if min_d_headroom is None or d_headroom < min_d_headroom:
                    min_d_headroom = d_headroom
        else:
            for idx in range(n_rows):
                mixed_sorted: list[int | float] = sorted(data[idx], reverse=True)
                d_hi = _scalar_to_dyadic(mixed_sorted[k_int - 1])
                d_lo = _scalar_to_dyadic(mixed_sorted[k_int])
                d_margin = d_hi - d_lo
                d_headroom = d_margin - d_req
                if not (d_margin > d_req):
                    uncertified.append(idx)
                if min_d_margin is None or d_margin < min_d_margin:
                    min_d_margin = d_margin
                if min_d_headroom is None or d_headroom < min_d_headroom:
                    min_d_headroom = d_headroom
    except CompressionError as exc:
        code = "claim.overflow" if exc.code == "compress.overflow" else "claim.invalid"
        raise ClaimError(str(exc), code=code) from None

    assert min_d_margin is not None
    assert min_d_headroom is not None
    if min_d_margin > _F64_MAX_DYADIC or min_d_headroom > _F64_MAX_DYADIC:
        raise ClaimError("margin certificate value overflows float64", code="claim.overflow")
    min_margin_f = min_d_margin.round_down()
    headroom_f = min_d_headroom.round_down()
    if not math.isfinite(min_margin_f) or not math.isfinite(headroom_f):
        raise ClaimError("margin certificate value overflows float64", code="claim.overflow")

    return MarginCertificate(
        k=k_int,
        delta_inf=delta,
        required_margin=req_f,
        min_margin=min_margin_f,
        headroom=headroom_f,
        stable=len(uncertified) == 0,
        n_rows=n_rows,
        uncertified_indices=tuple(uncertified),
    )


# ------------------------------------------------------------------ FloatLayer & TwoLayerClaim


@dataclass(frozen=True)
class FloatLayer:
    """Finite-precision execution layer explicitly separating numerical realization from ``R``."""

    bounded_quantity: str
    norm: str
    input_domain: str
    method: str
    dtype: str
    hardware_env: HardwareEnv
    weight_gap: WeightGapCertificate | None = None
    margin_cert: MarginCertificate | None = None
    error_bound: float | None = None

    def __post_init__(self) -> None:
        _req_str(self.bounded_quantity, "FloatLayer.bounded_quantity")
        _req_str(self.norm, "FloatLayer.norm")
        _req_str(self.input_domain, "FloatLayer.input_domain")
        _req_str(self.method, "FloatLayer.method")
        _req_str(self.dtype, "FloatLayer.dtype")
        if not isinstance(self.hardware_env, HardwareEnv):
            raise ClaimError(
                f"FloatLayer.hardware_env must be HardwareEnv, "
                f"got {type(self.hardware_env).__name__}",
                code="claim.invalid",
            )
        if self.weight_gap is not None and not isinstance(self.weight_gap, WeightGapCertificate):
            raise ClaimError(
                "FloatLayer.weight_gap must be WeightGapCertificate or None",
                code="claim.invalid",
            )
        if self.margin_cert is not None and not isinstance(self.margin_cert, MarginCertificate):
            raise ClaimError(
                "FloatLayer.margin_cert must be MarginCertificate or None",
                code="claim.invalid",
            )
        if self.error_bound is not None:
            eb = _req_nonneg_finite(self.error_bound, "FloatLayer.error_bound")
            object.__setattr__(self, "error_bound", eb)

    def to_json(self) -> dict[str, Any]:
        return {
            "bounded_quantity": self.bounded_quantity,
            "norm": self.norm,
            "input_domain": self.input_domain,
            "method": self.method,
            "dtype": self.dtype,
            "hardware_env": self.hardware_env.to_json(),
            "weight_gap": None if self.weight_gap is None else self.weight_gap.to_json(),
            "margin_cert": None if self.margin_cert is None else self.margin_cert.to_json(),
            "error_bound": self.error_bound,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> FloatLayer:
        if not isinstance(data, Mapping) or set(data) != _FLOAT_LAYER_KEYS:
            raise ClaimError(
                f"FloatLayer JSON must have exact keys {sorted(_FLOAT_LAYER_KEYS)}",
                code="claim.invalid",
            )
        try:
            hw = HardwareEnv.from_json(data["hardware_env"])
        except EvalError as exc:
            raise ClaimError(
                f"invalid hardware_env in FloatLayer: {exc}", code="claim.invalid"
            ) from None
        wg = (
            None
            if data["weight_gap"] is None
            else WeightGapCertificate.from_json(data["weight_gap"])
        )
        mc = (
            None
            if data["margin_cert"] is None
            else MarginCertificate.from_json(data["margin_cert"])
        )
        return cls(
            bounded_quantity=data["bounded_quantity"],
            norm=data["norm"],
            input_domain=data["input_domain"],
            method=data["method"],
            dtype=data["dtype"],
            hardware_env=hw,
            weight_gap=wg,
            margin_cert=mc,
            error_bound=data["error_bound"],
        )


@dataclass(frozen=True)
class TwoLayerClaim:
    """Two-layer claim explicitly separating ideal real-number math from float execution."""

    claim_id: str
    real_layer: RealLayer
    float_layer: FloatLayer

    def __post_init__(self) -> None:
        _req_str(self.claim_id, "TwoLayerClaim.claim_id")
        if not isinstance(self.real_layer, RealLayer):
            raise ClaimError("TwoLayerClaim.real_layer must be RealLayer", code="claim.invalid")
        if not isinstance(self.float_layer, FloatLayer):
            raise ClaimError("TwoLayerClaim.float_layer must be FloatLayer", code="claim.invalid")

    @staticmethod
    def verify_weight_gap(ideal: torch.Tensor, realized: torch.Tensor) -> WeightGapCertificate:
        return verify_weight_gap(ideal, realized)

    @staticmethod
    def certify_topk_margin(
        logits: torch.Tensor | np.ndarray[Any, Any] | Sequence[Any],
        delta_inf: float,
        k: int = 1,
    ) -> MarginCertificate:
        return certify_topk_margin(logits, delta_inf, k=k)

    def canonical_digest(self) -> str:
        """Canonical SHA-256 hex digest of this two-layer claim."""
        return canonical_digest(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "real_layer": self.real_layer.to_json(),
            "float_layer": self.float_layer.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> TwoLayerClaim:
        if not isinstance(data, Mapping) or set(data) != _TWO_LAYER_KEYS:
            raise ClaimError(
                f"TwoLayerClaim JSON must have exact keys {sorted(_TWO_LAYER_KEYS)}",
                code="claim.invalid",
            )
        return cls(
            claim_id=data["claim_id"],
            real_layer=RealLayer.from_json(data["real_layer"]),
            float_layer=FloatLayer.from_json(data["float_layer"]),
        )


# ------------------------------------------------------------------ Precision Barrier Helpers


def higham_gamma(k_ops: int, unit_roundoff: float) -> float:
    """Exact Higham Lemma 3.1 multiplicative rounding bound ``gamma_K = K * u / (1 - K * u)``.

    Refuses ``K * u >= 1`` with ``ClaimError(code="claim.gamma_divergent")``.
    Computes the rational quotient exactly and rounds up to float64 so the returned float is a
    guaranteed upper bound.
    """
    k = _req_int(k_ops, "k_ops", min_value=0)
    u = _req_nonneg_finite(unit_roundoff, "unit_roundoff")
    if k == 0 or u == 0.0:
        return 0.0
    ku = Fraction(k) * Fraction(u)
    if ku >= 1:
        raise ClaimError(
            f"Higham gamma_K diverges: k_ops * unit_roundoff >= 1 (k_ops={k}, unit_roundoff={u!r})",
            code="claim.gamma_divergent",
        )
    exact = ku / (Fraction(1) - ku)
    return _fraction_round_up(exact)


def hybrid_precision_drift(
    stage1_err: float,
    step_lipschitz: Sequence[float],
    step_magnitudes: Sequence[float],
    stage2_u: float,
) -> float:
    """Exact hybrid two-stage precision drift ceiling:

    ``eps_1 * prod_{j=0}^{S-1} L_j + u_2 * sum_{s=0}^{S-1} M_s * prod_{j=s+1}^{S-1} L_j``.

    Evaluated in exact rational (:class:`fractions.Fraction`) arithmetic and rounded UP to
    float64 so the returned scalar is a guaranteed mathematical upper bound.
    """
    eps1 = _req_nonneg_finite(stage1_err, "stage1_err")
    u2 = _req_nonneg_finite(stage2_u, "stage2_u")
    if isinstance(step_lipschitz, str | bytes) or not isinstance(step_lipschitz, Sequence):
        raise ClaimError(
            "step_lipschitz must be a sequence of finite floats >= 0",
            code="claim.invalid",
        )
    if isinstance(step_magnitudes, str | bytes) or not isinstance(step_magnitudes, Sequence):
        raise ClaimError(
            "step_magnitudes must be a sequence of finite floats >= 0",
            code="claim.invalid",
        )
    if len(step_lipschitz) != len(step_magnitudes):
        raise ClaimError(
            f"step_lipschitz length ({len(step_lipschitz)}) must match "
            f"step_magnitudes length ({len(step_magnitudes)})",
            code="claim.invalid",
        )
    lips = [_req_nonneg_finite(v, f"step_lipschitz[{i}]") for i, v in enumerate(step_lipschitz)]
    mags = [_req_nonneg_finite(v, f"step_magnitudes[{i}]") for i, v in enumerate(step_magnitudes)]

    if not lips:
        return eps1

    suffix_prod = Fraction(1)
    weighted_sum = Fraction(0)
    for s in range(len(lips) - 1, -1, -1):
        weighted_sum += Fraction(mags[s]) * suffix_prod
        suffix_prod *= Fraction(lips[s])

    total = Fraction(eps1) * suffix_prod + Fraction(u2) * weighted_sum
    return _fraction_round_up(total)


@dataclass(frozen=True)
class SubULPReport:
    """Bit-exact sub-ULP update stagnation diagnostic for round-to-nearest floating-point grids."""

    dtype: str
    total_elements: int
    stagnated_count: int
    stagnated_fraction: float
    nonzero_stagnated_count: int
    nonzero_stagnated_fraction: float
    any_stagnated: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "total_elements": self.total_elements,
            "stagnated_count": self.stagnated_count,
            "stagnated_fraction": self.stagnated_fraction,
            "nonzero_stagnated_count": self.nonzero_stagnated_count,
            "nonzero_stagnated_fraction": self.nonzero_stagnated_fraction,
            "any_stagnated": self.any_stagnated,
        }


def _as_real_float_tensor(x: object, what: str) -> torch.Tensor:
    if isinstance(x, np.ndarray):
        if x.dtype.kind != "f":
            raise ClaimError(
                f"{what} must be a real floating-point array/tensor, got dtype {x.dtype}",
                code="claim.invalid",
            )
        t = torch.from_numpy(np.ascontiguousarray(x))
    elif isinstance(x, torch.Tensor):
        t = x.detach()
    else:
        raise ClaimError(
            f"{what} must be a torch.Tensor or float numpy.ndarray, got {type(x).__name__}",
            code="claim.invalid",
        )
    if t.dtype not in _FLOAT_FORMATS:
        raise ClaimError(
            f"{what} has unsupported float dtype {t.dtype}",
            code="claim.invalid",
        )
    if t.layout != torch.strided:
        raise ClaimError(f"{what} must be dense (strided)", code="claim.invalid")
    return t.cpu().reshape(-1).contiguous()


def check_sub_ulp_stagnation(
    weight: torch.Tensor | np.ndarray[Any, Any],
    delta: torch.Tensor | np.ndarray[Any, Any],
) -> SubULPReport:
    """Detect exact fraction of entries where ``|delta| < ulp(weight) / 2``.

    Decoded directly from IEEE-754 / bfloat16 / float8 bit representations (reusing
    :data:`arah._exact._FLOAT_FORMATS`), so subnormals, zero, and mixed ``(weight, delta)``
    dtypes are evaluated with zero rounding error.
    """
    w_flat = _as_real_float_tensor(weight, "weight")
    d_flat = _as_real_float_tensor(delta, "delta")
    if tuple(weight.shape) != tuple(delta.shape):
        raise ClaimError(
            f"weight shape {tuple(weight.shape)} must match delta shape {tuple(delta.shape)}",
            code="claim.invalid",
        )
    w_bits = _float_bits(w_flat)
    d_bits = _float_bits(d_flat)
    if bool(_nonfinite_mask(w_bits, w_flat.dtype).any()):
        raise ClaimError("weight contains non-finite values", code="claim.nonfinite")
    if bool(_nonfinite_mask(d_bits, d_flat.dtype).any()):
        raise ClaimError("delta contains non-finite values", code="claim.nonfinite")

    total = int(w_flat.numel())
    dt_str = dtype_name(w_flat.dtype)
    if total == 0:
        return SubULPReport(
            dtype=dt_str,
            total_elements=0,
            stagnated_count=0,
            stagnated_fraction=0.0,
            nonzero_stagnated_count=0,
            nonzero_stagnated_fraction=0.0,
            any_stagnated=False,
        )

    _, w_width, w_eb, w_mb, w_bias, _ = _FLOAT_FORMATS[w_flat.dtype]
    w_sign = (w_bits >> (w_width - 1)) & 1
    w_biased = (w_bits >> w_mb) & ((1 << w_eb) - 1)
    w_frac = w_bits & ((1 << w_mb) - 1)
    # ulp(w) = 2**(max(biased, 1) - bias - mb); half_ulp(w) = 2**(ulp_exp - 1)
    half_ulp_exp = torch.clamp(w_biased, min=1) - (w_bias + w_mb + 1)

    _, d_width, d_eb, d_mb, d_bias, _ = _FLOAT_FORMATS[d_flat.dtype]
    d_sign = (d_bits >> (d_width - 1)) & 1
    d_biased = (d_bits >> d_mb) & ((1 << d_eb) - 1)
    d_frac = d_bits & ((1 << d_mb) - 1)

    # Normal power-of-2 binade boundary: stepping toward zero has half the spacing
    at_pow2_toward_zero = (w_biased > 1) & (w_frac == 0) & (w_sign != d_sign)
    half_ulp_exp = half_ulp_exp - at_pow2_toward_zero.to(torch.int64)

    is_zero = (d_biased == 0) & (d_frac == 0)
    is_subnormal = (d_biased == 0) & (d_frac != 0)

    # For normal x > 0: floor(log2(|x|)) == d_biased - d_bias
    d_msb_exp = d_biased - d_bias
    if bool(is_subnormal.any()):
        sub_idx = is_subnormal.nonzero().view(-1).tolist()
        sub_base = 1 - d_bias - d_mb
        for i in sub_idx:
            frac_val = int(d_frac[i].item())
            d_msb_exp[i] = sub_base + (frac_val.bit_length() - 1)

    # half_ulp(w) = 2^p is an exact power of 2, so |delta| < 2^p iff delta==0 or msb_exp < p
    below_half_ulp = d_msb_exp < half_ulp_exp
    stagnated = is_zero | below_half_ulp
    nonzero_stagnated = (~is_zero) & below_half_ulp

    stag_count = int(stagnated.sum().item())
    nz_count = int(nonzero_stagnated.sum().item())
    return SubULPReport(
        dtype=dt_str,
        total_elements=total,
        stagnated_count=stag_count,
        stagnated_fraction=stag_count / total,
        nonzero_stagnated_count=nz_count,
        nonzero_stagnated_fraction=nz_count / total,
        any_stagnated=stag_count > 0,
    )


def double_rounding_bound(coarse_spacing: float, fine_spacing: float) -> float:
    """Sharp two-stage rounding bound ``(Delta + delta) / 2`` vs single rounding ``Delta / 2``.

    Refuses non-positive or non-finite spacings with :class:`~arah.errors.ClaimError`.
    Computes the sum exactly via :class:`~arah._exact.Dyadic` and rounds up to float64.
    """
    coarse = _req_pos_finite(coarse_spacing, "coarse_spacing")
    fine = _req_pos_finite(fine_spacing, "fine_spacing")
    exact = (Dyadic.from_float(coarse) + Dyadic.from_float(fine)) * Dyadic(1, -1)
    out = exact.round_up()
    if not math.isfinite(out):
        raise ClaimError("double_rounding_bound overflowed float64", code="claim.overflow")
    return out + 0.0
