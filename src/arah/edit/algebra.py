"""Rebuildable typed weight-edit algebra and behavioral patch composition (``CORE 2b``).

Every weight edit operator in this module is a frozen, canonical-JSON-serializable value with:

* deterministic SHA-256 :attr:`content_digest` over canonical JSON;
* exact float64 semantics with a single correctly-rounded final cast to the target dtype
  (:func:`arah.recipe._cast.cast_exact`);
* exact dyadic weight-gap certification (:func:`arah.claim.two_layer.verify_weight_gap`);
* exact rollback/inverse metadata and region reach (:class:`arah.region.Region`);
* deterministic compilation to an :class:`arah.recipe.Recipe` (:func:`compile_edit_recipe`).

Behavioral patch composition (:class:`BehavioralPatch`, :func:`compose_patches`) tests
individual patches and composed orderings while guaranteeing bit-identical parameter and
buffer restoration in ``finally``, detects downstream behavioral interference even across
disjoint parameters, and attempts valid reorderings before diagnosing conflicts.
"""

from __future__ import annotations

import contextlib
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from arah._canonical import canonical_digest
from arah.claim.two_layer import WeightGapCertificate, verify_weight_gap
from arah.errors import ArahError, RecipeError, RegionError, TransactionError
from arah.recipe import Construction, Full, Overlay, Recipe
from arah.recipe import Literal as LiteralConstruction
from arah.recipe._cast import cast_exact
from arah.region import Region
from arah.tensor_id import TensorSpec, dtype_name

__all__ = [
    "ALGEBRA_FORMAT",
    "AddOp",
    "BehavioralPatch",
    "CompositionResult",
    "CompositionStatus",
    "ConflictDiagnosis",
    "EditApplicationResult",
    "EditOp",
    "IndividualPatchResult",
    "LowRankUpdateOp",
    "ProjectOutOp",
    "PruneMaskOp",
    "Rank1CrossInterference",
    "Rank1UpdateOp",
    "ScaleOp",
    "WriteKeyOp",
    "apply_edit_op",
    "apply_edit_op_certified",
    "compile_edit_recipe",
    "compose_patches",
    "edit_op_from_json",
    "verify_edit_weight_gap",
]

ALGEBRA_FORMAT = "arah-edit-algebra-v1"

CompositionStatus = Literal[
    "composed_clean",
    "resolved_by_reorder",
    "conflict_requires_router_or_joint_solve",
    "rejected",
]

_EDIT_INVALID = "edit.invalid"
_EDIT_NONFINITE = "edit.nonfinite"
_EDIT_OVERFLOW = "edit.overflow"
_EDIT_SHAPE = "edit.shape"
_MAX_REORDER_CANDIDATES = 24
_LOG_MAX_F64 = math.log(sys.float_info.max)


def _vec_unit_scale(vec: NDArray[np.float64]) -> tuple[NDArray[np.float64], float, float]:
    """Return ``(unit_vec, max_abs, unit_l2_norm)`` without squaring overflow/underflow."""
    if vec.size == 0:
        return np.zeros_like(vec), 0.0, 0.0
    max_abs = float(np.max(np.abs(vec)))
    if max_abs == 0.0 or not math.isfinite(max_abs):
        return np.zeros_like(vec), max_abs, 0.0
    with np.errstate(under="ignore"):
        u = vec / max_abs
    u_norm = math.sqrt(math.fsum((u * u).tolist()))
    return u, max_abs, u_norm


def _exp_signed_log(sign: float, log_mag: float, *, clamp_max: bool = False) -> float:
    """Evaluate ``sign * exp(log_mag)`` safely in float64."""
    if sign == 0.0 or (math.isinf(log_mag) and log_mag < 0.0) or math.isnan(log_mag):
        return 0.0
    if log_mag < -745.0:
        return 0.0
    if log_mag > _LOG_MAX_F64:
        return math.copysign(sys.float_info.max if clamp_max else math.inf, sign)
    return _canon_zero(math.copysign(math.exp(log_mag), sign))


# --------------------------------------------------------------------------- Validation helpers


def _canon_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _invalid(
    message: str, *, code: str = _EDIT_INVALID, path: str | None = None
) -> TransactionError:
    return TransactionError(message, code=code, path=path)


def _req_nonempty_str(value: object, name: str) -> str:
    if type(value) is not str or not value.strip():
        raise _invalid(f"{name} must be a non-empty str, got {value!r}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise _invalid(f"{name} contains a lone UTF-8 surrogate") from exc
    return value


def _req_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise _invalid(
            f"{name} must be a finite real number (not bool), got {type(value).__name__}"
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise _invalid(f"{name} overflows float64, got {value!r}", code=_EDIT_OVERFLOW) from exc
    if not math.isfinite(out):
        raise _invalid(f"{name} must be finite, got {value!r}", code=_EDIT_NONFINITE)
    return _canon_zero(out)


def _req_region(value: object, name: str) -> Region | None:
    if value is None:
        return None
    if not isinstance(value, Region):
        raise _invalid(f"{name} must be a Region or None, got {type(value).__name__}")
    return value


def _req_bool(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise _invalid(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _freeze_real_nested(
    value: object, name: str
) -> tuple[float | tuple[Any, ...], tuple[int, ...]]:
    """Validate and freeze a scalar or non-empty rectangular real tensor/ndarray/sequence."""
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu()
        if (
            t.dtype == torch.bool
            or t.is_complex()
            or not (
                t.is_floating_point()
                or t.dtype
                in (
                    torch.int8,
                    torch.int16,
                    torch.int32,
                    torch.int64,
                    torch.uint8,
                )
            )
        ):
            raise _invalid(f"{name} must have a real numeric dtype, got {t.dtype}")
        if t.numel() == 0:
            raise _invalid(f"{name} must be non-empty, got shape {tuple(t.shape)}")
        t64 = t.to(torch.float64)
        if not bool(torch.isfinite(t64).all().item()):
            raise _invalid(f"{name} contains non-finite values", code=_EDIT_NONFINITE)
        arr = t64.numpy()
        return _freeze_ndarray_float(arr, name)

    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or np.iscomplexobj(value) or value.dtype.kind not in "iuf":
            raise _invalid(f"{name} must have a real numeric dtype, got {value.dtype}")
        if value.size == 0:
            raise _invalid(f"{name} must be non-empty, got shape {value.shape}")
        try:
            arr = np.asarray(value, dtype=np.float64)
        except (ValueError, OverflowError) as exc:
            raise _invalid(
                f"{name} cannot be converted to float64: {exc}", code=_EDIT_OVERFLOW
            ) from exc
        if not bool(np.isfinite(arr).all()):
            raise _invalid(f"{name} contains non-finite values", code=_EDIT_NONFINITE)
        return _freeze_ndarray_float(arr, name)

    if isinstance(value, str | bytes):
        raise _invalid(
            f"{name} must be a finite real scalar or sequence, got {type(value).__name__}"
        )

    if isinstance(value, Sequence):
        if len(value) == 0:
            raise _invalid(f"{name} must be non-empty")
        frozen_items: list[Any] = []
        expected_subshape: tuple[int, ...] | None = None
        for idx, item in enumerate(value):
            sub_val, sub_shape = _freeze_real_nested(item, f"{name}[{idx}]")
            if expected_subshape is None:
                expected_subshape = sub_shape
            elif sub_shape != expected_subshape:
                raise _invalid(
                    f"{name} must be rectangular; index 0 has shape {expected_subshape}, "
                    f"index {idx} has shape {sub_shape}",
                    code=_EDIT_SHAPE,
                )
            frozen_items.append(sub_val)
        assert expected_subshape is not None
        return tuple(frozen_items), (len(frozen_items), *expected_subshape)

    return _req_finite_float(value, name), ()


def _freeze_ndarray_float(
    arr: NDArray[np.float64], name: str
) -> tuple[float | tuple[Any, ...], tuple[int, ...]]:
    if arr.ndim == 0:
        return _req_finite_float(float(arr.item()), name), ()

    def _conv(sub: Any) -> Any:
        if isinstance(sub, list):
            return tuple(_conv(x) for x in sub)
        return _canon_zero(float(sub))

    return _conv(arr.tolist()), tuple(int(d) for d in arr.shape)


def _freeze_1d_real(value: object, name: str) -> tuple[float, ...]:
    frozen, shape = _freeze_real_nested(value, name)
    if len(shape) != 1 or shape[0] < 1:
        raise _invalid(
            f"{name} must be a non-empty 1-D vector of finite reals, got shape {shape}",
            code=_EDIT_SHAPE,
        )
    assert isinstance(frozen, tuple)
    return tuple(float(x) for x in frozen)


def _freeze_2d_matrix(value: object, name: str) -> tuple[tuple[float, ...], ...]:
    frozen, shape = _freeze_real_nested(value, name)
    if len(shape) == 2 and shape[0] >= 1 and shape[1] >= 1:
        assert isinstance(frozen, tuple)
        return tuple(tuple(float(x) for x in row) for row in frozen)
    raise _invalid(
        f"{name} must be a non-empty 2-D real matrix, got shape {shape}",
        code=_EDIT_SHAPE,
    )


def _freeze_2d_basis(value: object, name: str) -> tuple[tuple[float, ...], ...]:
    frozen, shape = _freeze_real_nested(value, name)
    if len(shape) == 1:
        assert isinstance(frozen, tuple)
        rows = tuple((float(x),) for x in frozen)
        return rows
    if len(shape) == 2 and shape[0] >= 1 and shape[1] >= 1:
        assert isinstance(frozen, tuple)
        return tuple(tuple(float(x) for x in row) for row in frozen)
    raise _invalid(
        f"{name} must be a non-empty 1-D or 2-D real matrix, got shape {shape}",
        code=_EDIT_SHAPE,
    )


def _freeze_bool_nested(value: object, name: str) -> tuple[tuple[Any, ...], tuple[int, ...]]:
    """Validate and freeze a non-empty rectangular boolean tensor/ndarray/sequence."""
    if isinstance(value, torch.Tensor):
        t = value.detach().cpu()
        if t.dtype != torch.bool:
            raise _invalid(f"{name} must have torch.bool dtype, got {t.dtype}")
        if t.ndim < 1 or t.numel() == 0:
            raise _invalid(
                f"{name} must be a non-empty >=1-D bool tensor, got shape {tuple(t.shape)}"
            )

        def _conv_list(sub: Any) -> Any:
            if isinstance(sub, list):
                return tuple(_conv_list(x) for x in sub)
            return bool(sub)

        return _conv_list(t.tolist()), tuple(int(d) for d in t.shape)

    if isinstance(value, np.ndarray):
        if value.dtype != np.bool_:
            raise _invalid(f"{name} must have bool dtype, got {value.dtype}")
        if value.ndim < 1 or value.size == 0:
            raise _invalid(f"{name} must be a non-empty >=1-D bool array, got shape {value.shape}")

        def _conv_np(sub: Any) -> Any:
            if isinstance(sub, list):
                return tuple(_conv_np(x) for x in sub)
            return bool(sub)

        return _conv_np(value.tolist()), tuple(int(d) for d in value.shape)

    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise _invalid(
            f"{name} must be a non-empty sequence/tensor of bools, got {type(value).__name__}"
        )
    if len(value) == 0:
        raise _invalid(f"{name} must be non-empty")

    def _rec(obj: object, path: str) -> tuple[Any, tuple[int, ...]]:
        if isinstance(obj, bool | np.bool_):
            return bool(obj), ()
        if isinstance(obj, str | bytes) or not isinstance(obj, Sequence):
            raise _invalid(f"{path} must contain strictly bool values, got {type(obj).__name__}")
        if len(obj) == 0:
            raise _invalid(f"{path} must be non-empty")
        items: list[Any] = []
        sub_shape: tuple[int, ...] | None = None
        for idx, elem in enumerate(obj):
            val, sh = _rec(elem, f"{path}[{idx}]")
            if sub_shape is None:
                sub_shape = sh
            elif sh != sub_shape:
                raise _invalid(
                    f"{name} must be rectangular; index 0 has shape {sub_shape}, "
                    f"index {idx} has shape {sh}",
                    code=_EDIT_SHAPE,
                )
            items.append(val)
        assert sub_shape is not None
        return tuple(items), (len(items), *sub_shape)

    frozen, shape = _rec(value, name)
    if len(shape) < 1:
        raise _invalid(f"{name} must be at least 1-D", code=_EDIT_SHAPE)
    assert isinstance(frozen, tuple)
    return frozen, shape


def _nested_to_list(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_nested_to_list(x) for x in obj]
    return obj


def _negate_nested(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return tuple(_negate_nested(x) for x in obj)
    return _canon_zero(-float(obj))


def _all_true_nested(obj: Any) -> bool:
    if isinstance(obj, tuple):
        return all(_all_true_nested(x) for x in obj)
    return bool(obj)


def _region_from_json(raw: object) -> Region | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise _invalid("region JSON must be a mapping or None")
    try:
        return Region.from_json(raw)
    except RegionError as exc:
        raise _invalid(f"invalid region JSON: {exc}") from exc


# --------------------------------------------------------------------------- Edit Operators


class _EditOpBase:
    """Shared mixin for rebuildable canonical-JSON edit ops."""

    op_kind: str
    param_name: str
    region: Region | None

    def to_json(self) -> dict[str, Any]:
        raise NotImplementedError

    def rollback_metadata(self) -> dict[str, Any]:
        raise NotImplementedError

    def inverse(self) -> EditOp | None:
        raise NotImplementedError

    @property
    def content_digest(self) -> str:
        """Deterministic SHA-256 hex digest of this op's canonical JSON."""
        return canonical_digest(self.to_json())

    def region_reach(self, shape: Sequence[int]) -> Region:
        """Return the concrete :class:`~arah.region.Region` touched on a tensor of ``shape``."""
        if self.region is None:
            try:
                return Region.parse(slice(None), tuple(shape))
            except RegionError as exc:
                raise _invalid(
                    f"invalid tensor shape {tuple(shape)}: {exc}", code=_EDIT_SHAPE
                ) from exc
        try:
            self.region.shape(tuple(shape))
        except RegionError as exc:
            raise _invalid(
                f"region out of bounds for shape {tuple(shape)}: {exc}", code=_EDIT_SHAPE
            ) from exc
        return self.region

    def compile_spec(self) -> dict[str, Any]:
        """Compile this op into a deterministic rebuildable specification."""
        payload = self.to_json()
        return {
            "digest": self.content_digest,
            "format": ALGEBRA_FORMAT,
            "op": payload,
            "rollback": self.rollback_metadata(),
        }


@dataclass(frozen=True)
class AddOp(_EditOpBase):
    """Additive edit ``W[region] <- W[region] + delta`` evaluated in float64."""

    param_name: str
    delta: float | tuple[Any, ...]
    region: Region | None = None

    op_kind: Literal["add"] = "add"

    def __post_init__(self) -> None:
        object.__setattr__(self, "param_name", _req_nonempty_str(self.param_name, "param_name"))
        frozen_delta, _ = _freeze_real_nested(self.delta, "AddOp.delta")
        object.__setattr__(self, "delta", frozen_delta)
        object.__setattr__(self, "region", _req_region(self.region, "AddOp.region"))
        if self.op_kind != "add":
            raise _invalid(f"AddOp.op_kind must be 'add', got {self.op_kind!r}")

    def inverse(self) -> AddOp:
        return AddOp(
            param_name=self.param_name,
            delta=_negate_nested(self.delta),
            region=self.region,
        )

    def rollback_metadata(self) -> dict[str, Any]:
        inv = self.inverse()
        return {
            "inverse_digest": inv.content_digest,
            "invertible": True,
            "requires_snapshot": False,
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "delta": _nested_to_list(self.delta),
            "op_kind": "add",
            "param_name": self.param_name,
            "region": None if self.region is None else self.region.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> AddOp:
        if not isinstance(data, Mapping):
            raise _invalid(f"{cls.__name__} JSON must be a mapping, got {type(data).__name__}")
        if (
            set(data.keys()) != {"delta", "op_kind", "param_name", "region"}
            or data["op_kind"] != "add"
        ):
            raise _invalid("AddOp JSON has invalid keys or op_kind")
        return cls(
            param_name=data["param_name"],
            delta=data["delta"],
            region=_region_from_json(data["region"]),
        )


@dataclass(frozen=True)
class ScaleOp(_EditOpBase):
    """Multiplicative scaling edit ``W[region] <- factor * W[region]`` evaluated in float64."""

    param_name: str
    factor: float
    region: Region | None = None

    op_kind: Literal["scale"] = "scale"

    def __post_init__(self) -> None:
        object.__setattr__(self, "param_name", _req_nonempty_str(self.param_name, "param_name"))
        object.__setattr__(self, "factor", _req_finite_float(self.factor, "ScaleOp.factor"))
        object.__setattr__(self, "region", _req_region(self.region, "ScaleOp.region"))
        if self.op_kind != "scale":
            raise _invalid(f"ScaleOp.op_kind must be 'scale', got {self.op_kind!r}")

    def inverse(self) -> ScaleOp | None:
        if self.factor == 0.0:
            return None
        inv_factor = 1.0 / self.factor
        if not math.isfinite(inv_factor):
            return None
        return ScaleOp(
            param_name=self.param_name, factor=_canon_zero(inv_factor), region=self.region
        )

    def rollback_metadata(self) -> dict[str, Any]:
        inv = self.inverse()
        return {
            "inverse_digest": None if inv is None else inv.content_digest,
            "invertible": inv is not None,
            "requires_snapshot": inv is None,
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "factor": self.factor,
            "op_kind": "scale",
            "param_name": self.param_name,
            "region": None if self.region is None else self.region.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ScaleOp:
        if not isinstance(data, Mapping):
            raise _invalid(f"{cls.__name__} JSON must be a mapping, got {type(data).__name__}")
        if (
            set(data.keys()) != {"factor", "op_kind", "param_name", "region"}
            or data["op_kind"] != "scale"
        ):
            raise _invalid("ScaleOp JSON has invalid keys or op_kind")
        return cls(
            param_name=data["param_name"],
            factor=data["factor"],
            region=_region_from_json(data["region"]),
        )


@dataclass(frozen=True)
class Rank1UpdateOp(_EditOpBase):
    """Rank-1 outer-product edit ``W[region] <- W[region] + alpha * (u @ v^T)`` in float64."""

    param_name: str
    u: tuple[float, ...]
    v: tuple[float, ...]
    alpha: float = 1.0
    region: Region | None = None

    op_kind: Literal["rank1_update"] = "rank1_update"

    def __post_init__(self) -> None:
        object.__setattr__(self, "param_name", _req_nonempty_str(self.param_name, "param_name"))
        object.__setattr__(self, "u", _freeze_1d_real(self.u, "Rank1UpdateOp.u"))
        object.__setattr__(self, "v", _freeze_1d_real(self.v, "Rank1UpdateOp.v"))
        object.__setattr__(self, "alpha", _req_finite_float(self.alpha, "Rank1UpdateOp.alpha"))
        object.__setattr__(self, "region", _req_region(self.region, "Rank1UpdateOp.region"))
        if self.op_kind != "rank1_update":
            raise _invalid(f"Rank1UpdateOp.op_kind must be 'rank1_update', got {self.op_kind!r}")

    def inverse(self) -> Rank1UpdateOp:
        return Rank1UpdateOp(
            param_name=self.param_name,
            u=self.u,
            v=self.v,
            alpha=_canon_zero(-self.alpha),
            region=self.region,
        )

    def rollback_metadata(self) -> dict[str, Any]:
        inv = self.inverse()
        return {
            "inverse_digest": inv.content_digest,
            "invertible": True,
            "requires_snapshot": False,
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "op_kind": "rank1_update",
            "param_name": self.param_name,
            "region": None if self.region is None else self.region.to_json(),
            "u": list(self.u),
            "v": list(self.v),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Rank1UpdateOp:
        if not isinstance(data, Mapping):
            raise _invalid(f"{cls.__name__} JSON must be a mapping, got {type(data).__name__}")
        expected = {"alpha", "op_kind", "param_name", "region", "u", "v"}
        if set(data.keys()) != expected or data["op_kind"] != "rank1_update":
            raise _invalid("Rank1UpdateOp JSON has invalid keys or op_kind")
        return cls(
            param_name=data["param_name"],
            u=data["u"],
            v=data["v"],
            alpha=data["alpha"],
            region=_region_from_json(data["region"]),
        )


@dataclass(frozen=True)
class ProjectOutOp(_EditOpBase):
    """Orthogonal projection ``(I - Q Q^T) W`` (``axis=0``) or ``W (I - Q Q^T)`` (``axis=1``)
    where ``Q`` is an exact orthonormal basis for ``span(basis)`` computed in float64."""

    param_name: str
    basis: tuple[tuple[float, ...], ...]
    axis: Literal[0, 1] = 0
    region: Region | None = None

    op_kind: Literal["project_out"] = "project_out"

    def __post_init__(self) -> None:
        object.__setattr__(self, "param_name", _req_nonempty_str(self.param_name, "param_name"))
        frozen_basis = _freeze_2d_basis(self.basis, "ProjectOutOp.basis")
        arr = np.asarray(frozen_basis, dtype=np.float64)
        max_abs = float(np.max(np.abs(arr)))
        if max_abs == 0.0:
            raise _invalid("ProjectOutOp.basis must be non-zero")
        object.__setattr__(self, "basis", frozen_basis)
        if (
            isinstance(self.axis, bool | np.bool_)
            or not isinstance(self.axis, int | np.integer)
            or int(self.axis) not in (0, 1)
        ):
            raise _invalid(f"ProjectOutOp.axis must be integer 0 or 1, got {self.axis!r}")
        axis_int: Literal[0, 1] = 0 if int(self.axis) == 0 else 1
        object.__setattr__(self, "axis", axis_int)
        object.__setattr__(self, "region", _req_region(self.region, "ProjectOutOp.region"))
        if self.op_kind != "project_out":
            raise _invalid(f"ProjectOutOp.op_kind must be 'project_out', got {self.op_kind!r}")

    def inverse(self) -> None:
        return None

    def rollback_metadata(self) -> dict[str, Any]:
        return {
            "idempotent": True,
            "inverse_digest": None,
            "invertible": False,
            "requires_snapshot": True,
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "basis": [list(row) for row in self.basis],
            "op_kind": "project_out",
            "param_name": self.param_name,
            "region": None if self.region is None else self.region.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ProjectOutOp:
        if not isinstance(data, Mapping):
            raise _invalid(f"{cls.__name__} JSON must be a mapping, got {type(data).__name__}")
        expected = {"axis", "basis", "op_kind", "param_name", "region"}
        if set(data.keys()) != expected or data["op_kind"] != "project_out":
            raise _invalid("ProjectOutOp JSON has invalid keys or op_kind")
        return cls(
            param_name=data["param_name"],
            basis=data["basis"],
            axis=data["axis"],
            region=_region_from_json(data["region"]),
        )


@dataclass(frozen=True)
class WriteKeyOp(_EditOpBase):
    """Closed-form rank-1 key-value write ``W + ((value - W k) / (||k||^2 + lam)) k^T``."""

    param_name: str
    key: tuple[float, ...]
    value: tuple[float, ...]
    lam: float = 1e-4
    region: Region | None = None

    op_kind: Literal["write_key"] = "write_key"

    def __post_init__(self) -> None:
        object.__setattr__(self, "param_name", _req_nonempty_str(self.param_name, "param_name"))
        k = _freeze_1d_real(self.key, "WriteKeyOp.key")
        v = _freeze_1d_real(self.value, "WriteKeyOp.value")
        lam_f = _req_finite_float(self.lam, "WriteKeyOp.lam")
        if lam_f < 0.0:
            raise _invalid(f"WriteKeyOp.lam must be >= 0, got {lam_f!r}")
        if max(abs(x) for x in k) == 0.0:
            raise _invalid("WriteKeyOp.key must be non-zero")
        object.__setattr__(self, "key", k)
        object.__setattr__(self, "value", v)
        object.__setattr__(self, "lam", lam_f)
        object.__setattr__(self, "region", _req_region(self.region, "WriteKeyOp.region"))
        if self.op_kind != "write_key":
            raise _invalid(f"WriteKeyOp.op_kind must be 'write_key', got {self.op_kind!r}")

    def inverse(self) -> None:
        # Exact bit-identical rollback requires the pre-edit projection W k.
        return None

    def rollback_metadata(self) -> dict[str, Any]:
        return {
            "inverse_digest": None,
            "invertible": False,
            "requires_snapshot": True,
            "sherman_morrison_invertible": self.lam > 0.0,
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "key": list(self.key),
            "lam": self.lam,
            "op_kind": "write_key",
            "param_name": self.param_name,
            "region": None if self.region is None else self.region.to_json(),
            "value": list(self.value),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> WriteKeyOp:
        if not isinstance(data, Mapping):
            raise _invalid(f"{cls.__name__} JSON must be a mapping, got {type(data).__name__}")
        expected = {"key", "lam", "op_kind", "param_name", "region", "value"}
        if set(data.keys()) != expected or data["op_kind"] != "write_key":
            raise _invalid("WriteKeyOp JSON has invalid keys or op_kind")
        return cls(
            param_name=data["param_name"],
            key=data["key"],
            value=data["value"],
            lam=data["lam"],
            region=_region_from_json(data["region"]),
        )


@dataclass(frozen=True)
class PruneMaskOp(_EditOpBase):
    """Exact boolean zeroing mask: keeps entries where ``mask`` is True, zeros where False."""

    param_name: str
    mask: tuple[Any, ...]
    region: Region | None = None

    op_kind: Literal["prune_mask"] = "prune_mask"

    def __post_init__(self) -> None:
        object.__setattr__(self, "param_name", _req_nonempty_str(self.param_name, "param_name"))
        frozen_mask, _ = _freeze_bool_nested(self.mask, "PruneMaskOp.mask")
        object.__setattr__(self, "mask", frozen_mask)
        object.__setattr__(self, "region", _req_region(self.region, "PruneMaskOp.region"))
        if self.op_kind != "prune_mask":
            raise _invalid(f"PruneMaskOp.op_kind must be 'prune_mask', got {self.op_kind!r}")

    def inverse(self) -> PruneMaskOp | None:
        if _all_true_nested(self.mask):
            return self
        return None

    def rollback_metadata(self) -> dict[str, Any]:
        inv = self.inverse()
        return {
            "idempotent": True,
            "inverse_digest": None if inv is None else inv.content_digest,
            "invertible": inv is not None,
            "requires_snapshot": inv is None,
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "mask": _nested_to_list(self.mask),
            "op_kind": "prune_mask",
            "param_name": self.param_name,
            "region": None if self.region is None else self.region.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> PruneMaskOp:
        if not isinstance(data, Mapping):
            raise _invalid(f"{cls.__name__} JSON must be a mapping, got {type(data).__name__}")
        expected = {"mask", "op_kind", "param_name", "region"}
        if set(data.keys()) != expected or data["op_kind"] != "prune_mask":
            raise _invalid("PruneMaskOp JSON has invalid keys or op_kind")
        return cls(
            param_name=data["param_name"],
            mask=data["mask"],
            region=_region_from_json(data["region"]),
        )


@dataclass(frozen=True)
class LowRankUpdateOp(_EditOpBase):
    """Low-rank factored update ``W[region] <- W[region] + alpha * (factor_b @ factor_a)``
    evaluated in float64.

    Strictly enforces the low-rank compression threshold ``r < m*n / (m + n)``
    (equivalently ``param_ratio = r * (1/m + 1/n) < 1``) unless ``allow_overparameterized=True``.
    """

    param_name: str
    factor_b: tuple[tuple[float, ...], ...]
    factor_a: tuple[tuple[float, ...], ...]
    alpha: float = 1.0
    region: Region | None = None
    allow_overparameterized: bool = False

    op_kind: Literal["low_rank_update"] = "low_rank_update"

    def __post_init__(self) -> None:
        object.__setattr__(self, "param_name", _req_nonempty_str(self.param_name, "param_name"))
        fb = _freeze_2d_matrix(self.factor_b, "LowRankUpdateOp.factor_b")
        fa = _freeze_2d_matrix(self.factor_a, "LowRankUpdateOp.factor_a")
        m, r_b = len(fb), len(fb[0])
        r_a, n = len(fa), len(fa[0])
        if r_b != r_a:
            raise _invalid(
                f"LowRankUpdateOp inner rank mismatch: factor_b has shape ({m}, {r_b}) "
                f"but factor_a has shape ({r_a}, {n})",
                code=_EDIT_SHAPE,
            )
        allow_over = _req_bool(
            self.allow_overparameterized, "LowRankUpdateOp.allow_overparameterized"
        )
        # Exact integer check for r < m*n / (m + n)  <=>  r * (m + n) < m * n
        if not allow_over and r_b * (m + n) >= m * n:
            ratio = float(r_b * (m + n)) / float(m * n)
            thresh = float(m * n) / float(m + n)
            raise _invalid(
                f"LowRankUpdateOp rank r={r_b} violates low-rank compression threshold "
                f"r < m*n/(m+n)={thresh:.4g} for shape ({m}, {n}) "
                f"(param_ratio={ratio:.4g} >= 1.0); reduce rank below {thresh:.4g} "
                "or pass allow_overparameterized=True",
                code=_EDIT_INVALID,
            )
        object.__setattr__(self, "factor_b", fb)
        object.__setattr__(self, "factor_a", fa)
        object.__setattr__(self, "alpha", _req_finite_float(self.alpha, "LowRankUpdateOp.alpha"))
        object.__setattr__(self, "region", _req_region(self.region, "LowRankUpdateOp.region"))
        object.__setattr__(self, "allow_overparameterized", allow_over)
        if self.op_kind != "low_rank_update":
            raise _invalid(
                f"LowRankUpdateOp.op_kind must be 'low_rank_update', got {self.op_kind!r}"
            )

    @property
    def rank(self) -> int:
        return len(self.factor_a)

    @property
    def target_shape(self) -> tuple[int, int]:
        return (len(self.factor_b), len(self.factor_a[0]))

    @property
    def param_ratio(self) -> float:
        m, n = self.target_shape
        return _canon_zero(float(self.rank) * (1.0 / float(m) + 1.0 / float(n)))

    def inverse(self) -> LowRankUpdateOp:
        return LowRankUpdateOp(
            param_name=self.param_name,
            factor_b=self.factor_b,
            factor_a=self.factor_a,
            alpha=_canon_zero(-self.alpha),
            region=self.region,
            allow_overparameterized=self.allow_overparameterized,
        )

    def rollback_metadata(self) -> dict[str, Any]:
        inv = self.inverse()
        return {
            "inverse_digest": inv.content_digest,
            "invertible": True,
            "requires_snapshot": False,
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "allow_overparameterized": self.allow_overparameterized,
            "alpha": self.alpha,
            "factor_a": [list(row) for row in self.factor_a],
            "factor_b": [list(row) for row in self.factor_b],
            "op_kind": "low_rank_update",
            "param_name": self.param_name,
            "region": None if self.region is None else self.region.to_json(),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> LowRankUpdateOp:
        if not isinstance(data, Mapping):
            raise _invalid(f"{cls.__name__} JSON must be a mapping, got {type(data).__name__}")
        expected = {
            "allow_overparameterized",
            "alpha",
            "factor_a",
            "factor_b",
            "op_kind",
            "param_name",
            "region",
        }
        if set(data.keys()) != expected or data["op_kind"] != "low_rank_update":
            raise _invalid("LowRankUpdateOp JSON has invalid keys or op_kind")
        return cls(
            param_name=data["param_name"],
            factor_b=data["factor_b"],
            factor_a=data["factor_a"],
            alpha=data["alpha"],
            region=_region_from_json(data["region"]),
            allow_overparameterized=data["allow_overparameterized"],
        )


EditOp = AddOp | ScaleOp | Rank1UpdateOp | LowRankUpdateOp | ProjectOutOp | WriteKeyOp | PruneMaskOp

_EDIT_OP_TYPES = (
    AddOp,
    ScaleOp,
    Rank1UpdateOp,
    LowRankUpdateOp,
    ProjectOutOp,
    WriteKeyOp,
    PruneMaskOp,
)

_OP_DISPATCH: dict[str, type[Any]] = {
    "add": AddOp,
    "scale": ScaleOp,
    "rank1_update": Rank1UpdateOp,
    "low_rank_update": LowRankUpdateOp,
    "project_out": ProjectOutOp,
    "write_key": WriteKeyOp,
    "prune_mask": PruneMaskOp,
}


def edit_op_from_json(data: Mapping[str, Any]) -> EditOp:
    """Strictly deserialize any :data:`EditOp` from its canonical JSON mapping."""
    if not isinstance(data, Mapping):
        raise _invalid(f"edit op JSON must be a mapping, got {type(data).__name__}")
    kind = data.get("op_kind")
    if type(kind) is not str or kind not in _OP_DISPATCH:
        raise _invalid(f"unknown edit op_kind {kind!r}")
    op: EditOp = _OP_DISPATCH[kind].from_json(data)
    return op


# --------------------------------------------------------------------------- Float64 evaluation


def _orthonormal_basis_f64(basis: tuple[tuple[float, ...], ...]) -> NDArray[np.float64]:
    """Compute an exact float64 orthonormal basis ``Q`` for ``span(basis)`` via SVD/QR."""
    arr = np.asarray(basis, dtype=np.float64)
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0 or not math.isfinite(scale):
        raise _invalid("ProjectOutOp.basis is degenerate or non-finite", code=_EDIT_NONFINITE)
    scaled = arr / scale
    try:
        u_mat, s_vals, _ = np.linalg.svd(scaled, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise _invalid(f"ProjectOutOp basis orthonormalization failed: {exc}") from exc
    tol = max(scaled.shape) * np.finfo(np.float64).eps * float(s_vals[0])
    rank = int(np.sum(s_vals > tol))
    if rank == 0:
        raise _invalid("ProjectOutOp basis has numerical rank 0")
    q_mat: NDArray[np.float64] = np.ascontiguousarray(u_mat[:, :rank], dtype=np.float64)
    return q_mat


def _apply_op_block_f64(block: NDArray[np.float64], op: EditOp) -> NDArray[np.float64]:
    """Apply ``op`` to a float64 block array without mutating ``block``."""
    if isinstance(op, AddOp):
        if isinstance(op.delta, float):
            out = block + op.delta
        else:
            delta_arr = np.asarray(op.delta, dtype=np.float64)
            if delta_arr.shape != block.shape:
                raise _invalid(
                    f"AddOp delta shape {delta_arr.shape} does not match target block shape "
                    f"{block.shape}",
                    code=_EDIT_SHAPE,
                )
            out = block + delta_arr
        return out

    if isinstance(op, ScaleOp):
        return block * op.factor

    if isinstance(op, Rank1UpdateOp):
        if block.ndim != 2:
            raise _invalid(
                f"Rank1UpdateOp requires a 2-D target block, got shape {block.shape}",
                code=_EDIT_SHAPE,
            )
        u_arr = np.asarray(op.u, dtype=np.float64)
        v_arr = np.asarray(op.v, dtype=np.float64)
        if block.shape != (u_arr.shape[0], v_arr.shape[0]):
            raise _invalid(
                f"Rank1UpdateOp shape ({u_arr.shape[0]}, {v_arr.shape[0]}) does not match "
                f"target block shape {block.shape}",
                code=_EDIT_SHAPE,
            )
        return block + (op.alpha * np.outer(u_arr, v_arr))

    if isinstance(op, LowRankUpdateOp):
        if block.ndim != 2:
            raise _invalid(
                f"LowRankUpdateOp requires a 2-D target block, got shape {block.shape}",
                code=_EDIT_SHAPE,
            )
        b_arr = np.asarray(op.factor_b, dtype=np.float64)
        a_arr = np.asarray(op.factor_a, dtype=np.float64)
        expected_shape = (b_arr.shape[0], a_arr.shape[1])
        if block.shape != expected_shape:
            raise _invalid(
                f"LowRankUpdateOp shape {expected_shape} does not match "
                f"target block shape {block.shape}",
                code=_EDIT_SHAPE,
            )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            delta_lr = op.alpha * (b_arr @ a_arr)
            out_lr: NDArray[np.float64] = block + delta_lr
        if not bool(np.isfinite(out_lr).all()):
            raise _invalid(
                "LowRankUpdateOp produced non-finite float64 values", code=_EDIT_OVERFLOW
            )
        return out_lr

    if isinstance(op, ProjectOutOp):
        raw_basis_shape = (len(op.basis), len(op.basis[0]))
        q_mat = _orthonormal_basis_f64(op.basis)
        d = q_mat.shape[0]
        if block.ndim == 1:
            if op.axis != 0 or block.shape[0] != d:
                raise _invalid(
                    f"ProjectOutOp axis={op.axis} on 1-D block shape {block.shape} expects "
                    f"axis=0 and basis shape (d_out, k)=({block.shape[0]}, k), "
                    f"got basis shape {raw_basis_shape}",
                    code=_EDIT_SHAPE,
                )
            return block - q_mat @ (q_mat.T @ block)
        if block.ndim != 2:
            raise _invalid(
                f"ProjectOutOp requires a 1-D or 2-D target block, got shape {block.shape}",
                code=_EDIT_SHAPE,
            )
        if op.axis == 0:
            if block.shape[0] != d:
                raise _invalid(
                    f"ProjectOutOp axis=0 expects basis shape (d_out, k)=({block.shape[0]}, k) "
                    f"for weight block shape {block.shape}, got basis shape {raw_basis_shape} "
                    f"(basis dim {d} != d_out {block.shape[0]}; for input-space projection pass "
                    f"axis=1 with basis shape (d_in, k)=({block.shape[1]}, k))",
                    code=_EDIT_SHAPE,
                )
            return block - q_mat @ (q_mat.T @ block)
        if block.shape[1] != d:
            raise _invalid(
                f"ProjectOutOp axis=1 expects basis shape (d_in, k)=({block.shape[1]}, k) "
                f"for weight block shape {block.shape}, got basis shape {raw_basis_shape} "
                f"(basis dim {d} != d_in {block.shape[1]}; for output-space projection pass "
                f"axis=0 with basis shape (d_out, k)=({block.shape[0]}, k))",
                code=_EDIT_SHAPE,
            )
        return block - (block @ q_mat) @ q_mat.T

    if isinstance(op, WriteKeyOp):
        if block.ndim != 2:
            raise _invalid(
                f"WriteKeyOp requires a 2-D target block, got shape {block.shape}",
                code=_EDIT_SHAPE,
            )
        k_arr = np.asarray(op.key, dtype=np.float64)
        v_arr = np.asarray(op.value, dtype=np.float64)
        if block.shape != (v_arr.shape[0], k_arr.shape[0]):
            raise _invalid(
                f"WriteKeyOp shape ({v_arr.shape[0]}, {k_arr.shape[0]}) does not match "
                f"target block shape {block.shape}",
                code=_EDIT_SHAPE,
            )
        # Stay in scaled coordinates throughout so extreme key magnitudes (e.g. 1e200, 1e-200)
        # never overflow or underflow ||k||_2^2 or W @ k.
        k_max = float(np.max(np.abs(k_arr)))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            k_scaled = k_arr / k_max
            k_sq_scaled = math.fsum((k_scaled * k_scaled).tolist())
            v_scaled = v_arr / k_max
            wk_scaled = block @ k_scaled
            residual_scaled = v_scaled - wk_scaled
        if not bool(np.isfinite(residual_scaled).all()):
            raise _invalid("WriteKeyOp residual overflowed float64", code=_EDIT_OVERFLOW)
        lam_scaled = (op.lam / k_max) / k_max
        denom_scaled = k_sq_scaled + lam_scaled
        if math.isnan(denom_scaled) or denom_scaled <= 0.0:
            raise _invalid(
                "WriteKeyOp denominator (||key||^2 + lam) is invalid or non-positive",
                code=_EDIT_OVERFLOW,
            )
        if math.isinf(denom_scaled):
            return block.copy()
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            update = np.outer(residual_scaled / denom_scaled, k_scaled)
            out_wk: NDArray[np.float64] = block + update
        if not bool(np.isfinite(out_wk).all()):
            raise _invalid("WriteKeyOp produced non-finite float64 values", code=_EDIT_OVERFLOW)
        return out_wk

    if isinstance(op, PruneMaskOp):
        mask_arr = np.asarray(op.mask, dtype=np.bool_)
        if mask_arr.shape != block.shape:
            raise _invalid(
                f"PruneMaskOp mask shape {mask_arr.shape} does not match target block shape "
                f"{block.shape}",
                code=_EDIT_SHAPE,
            )
        return np.where(mask_arr, block, 0.0)

    raise _invalid(f"unsupported EditOp type {type(op).__name__}")


def _validate_weight_tensor(weight: object) -> torch.Tensor:
    if not isinstance(weight, torch.Tensor):
        raise _invalid(f"weight must be a torch.Tensor, got {type(weight).__name__}")
    if not weight.is_floating_point():
        raise _invalid(
            f"weight must have a real floating-point dtype, got {weight.dtype}",
            code=_EDIT_INVALID,
        )
    if weight.numel() == 0:
        raise _invalid(f"weight tensor must be non-empty, got shape {tuple(weight.shape)}")
    t64 = weight.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(t64).all().item()):
        raise _invalid("weight tensor contains non-finite values", code=_EDIT_NONFINITE)
    return t64


def _apply_edit_op_f64_tensor(t64_cpu: torch.Tensor, op: EditOp) -> torch.Tensor:
    if not isinstance(op, _EDIT_OP_TYPES):
        raise _invalid(f"op must be an EditOp, got {type(op).__name__}")
    out_t = t64_cpu.clone()
    if op.region is None:
        block_np = out_t.numpy()
        new_block = _apply_op_block_f64(block_np, op)
        if not bool(np.isfinite(new_block).all()):
            raise _invalid(f"{op.op_kind} produced non-finite float64 values", code=_EDIT_OVERFLOW)
        return torch.from_numpy(np.ascontiguousarray(new_block, dtype=np.float64))

    try:
        idx = op.region.apply(out_t)
    except RegionError as exc:
        raise _invalid(
            f"region invalid for weight shape {tuple(out_t.shape)}: {exc}", code=_EDIT_SHAPE
        ) from exc
    block_t = out_t[idx]
    block_np = block_t.contiguous().numpy()
    new_block = _apply_op_block_f64(block_np, op)
    if not bool(np.isfinite(new_block).all()):
        raise _invalid(f"{op.op_kind} produced non-finite float64 values", code=_EDIT_OVERFLOW)
    out_t[idx] = torch.from_numpy(np.ascontiguousarray(new_block, dtype=np.float64))
    return out_t


def _single_round_cast(
    ideal_f64: torch.Tensor, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    try:
        realized_cpu = cast_exact(ideal_f64, dtype)
    except RecipeError as exc:
        raise _invalid(
            f"edit result overflows or is unrepresentable in target dtype "
            f"{dtype_name(dtype)}: {exc}",
            code=_EDIT_OVERFLOW,
        ) from exc
    return realized_cpu.to(device=device)


@dataclass(frozen=True)
class EditApplicationResult:
    """Result of applying an :data:`EditOp` with its exact dyadic weight-gap certificate."""

    tensor: torch.Tensor
    weight_gap: WeightGapCertificate
    op_digest: str

    def to_json(self) -> dict[str, Any]:
        return {
            "dtype": dtype_name(self.tensor.dtype),
            "op_digest": self.op_digest,
            "shape": list(self.tensor.shape),
            "weight_gap": self.weight_gap.to_json(),
        }


def apply_edit_op(weight: torch.Tensor, op: EditOp) -> torch.Tensor:
    """Pure, non-mutating application of ``op`` to ``weight`` in float64 with a single cast."""
    t64 = _validate_weight_tensor(weight)
    ideal_f64 = _apply_edit_op_f64_tensor(t64, op)
    return _single_round_cast(ideal_f64, weight.dtype, weight.device)


def apply_edit_op_certified(weight: torch.Tensor, op: EditOp) -> EditApplicationResult:
    """Apply ``op`` to ``weight`` and certify the float64-to-target rounding gap via
    :func:`arah.claim.two_layer.verify_weight_gap`."""
    t64 = _validate_weight_tensor(weight)
    ideal_f64 = _apply_edit_op_f64_tensor(t64, op)
    realized = _single_round_cast(ideal_f64, weight.dtype, weight.device)
    try:
        gap = verify_weight_gap(ideal_f64, realized.detach().cpu())
    except ArahError as exc:
        raise _invalid(f"failed to certify weight gap: {exc}", code=_EDIT_OVERFLOW) from exc
    return EditApplicationResult(
        tensor=realized,
        weight_gap=gap,
        op_digest=op.content_digest,
    )


def verify_edit_weight_gap(weight: torch.Tensor, op: EditOp) -> WeightGapCertificate:
    """Return the exact :class:`~arah.claim.two_layer.WeightGapCertificate` for applying ``op``."""
    return apply_edit_op_certified(weight, op).weight_gap


# --------------------------------------------------------------------------- Recipe compilation


def compile_edit_recipe(
    base: Construction,
    spec: TensorSpec,
    ops: Sequence[EditOp],
    *,
    why: str = "edit_algebra",
    author: str = "arah-algebra",
) -> Recipe:
    """Compile a sequence of :data:`EditOp` edits on ``base`` into a rebuildable
    :class:`~arah.recipe.Recipe`.

    All ``ops`` must target the same ``param_name``. Overlay-native ops (``AddOp``,
    ``ScaleOp``, ``Rank1UpdateOp``, and uniform ``PruneMaskOp``) compile directly to native
    ``add``/``mul``/``set`` :class:`~arah.recipe.Overlay` nodes; state-dependent ops
    (``ProjectOutOp``, ``WriteKeyOp``, and partial ``PruneMaskOp``) evaluate in float64 and
    emit exact ``set`` overlays carrying the op's canonical digest in provenance so
    ``recipe.materialize()`` is strictly bit-identical to float64 single-round application.
    """
    if not isinstance(base, Construction):
        raise _invalid(f"base must be a Construction, got {type(base).__name__}")
    if not isinstance(spec, TensorSpec):
        raise _invalid(f"spec must be a TensorSpec, got {type(spec).__name__}")
    if isinstance(ops, str | bytes) or not isinstance(ops, Sequence):
        raise _invalid("ops must be a sequence of EditOp")
    why_s = _req_nonempty_str(why, "why")
    author_s = _req_nonempty_str(author, "author")

    try:
        recipe = Recipe(spec=spec, base=base, why=why_s, author=author_s)
    except ArahError as exc:
        raise _invalid(f"cannot build base Recipe: {exc}") from exc

    # Track running float64 state lazily only when a state-dependent op is encountered.
    running_f64: torch.Tensor | None = None
    shape = tuple(spec.shape)
    expected_param_name: str | None = None

    def _ensure_running_f64() -> torch.Tensor:
        nonlocal running_f64
        if running_f64 is None:
            f64_recipe = Recipe(
                spec=TensorSpec(shape=spec.shape, dtype=torch.float64),
                base=recipe.base,
                why=recipe.why,
                author=recipe.author,
                overlays=recipe.overlays,
            )
            running_f64 = f64_recipe.materialize()
        return running_f64

    for idx, op in enumerate(ops):
        if not isinstance(op, _EDIT_OP_TYPES):
            raise _invalid(f"ops[{idx}] must be an EditOp, got {type(op).__name__}")
        if expected_param_name is None:
            expected_param_name = op.param_name
        elif op.param_name != expected_param_name:
            raise _invalid(
                f"compile_edit_recipe requires all ops to target a single parameter; "
                f"ops[0] targets {expected_param_name!r}, ops[{idx}] targets {op.param_name!r}"
            )
        reg = op.region_reach(shape)
        block_shape = reg.shape(shape)
        op_why = f"{why_s} [{op.op_kind}:{op.content_digest[:12]}]"

        if isinstance(op, ScaleOp):
            overlay = Overlay(
                region=reg,
                construction=Full(value=op.factor, fixed_shape=block_shape),
                why=op_why,
                author=author_s,
                op="mul",
            )
            recipe = recipe.with_overlay(overlay)
            if running_f64 is not None:
                running_f64 = _apply_edit_op_f64_tensor(running_f64, op)
        elif isinstance(op, AddOp):
            if isinstance(op.delta, float):
                constr: Construction = Full(value=op.delta, fixed_shape=block_shape)
            else:
                delta_arr = np.asarray(op.delta, dtype=np.float64)
                if delta_arr.shape != block_shape:
                    raise _invalid(
                        f"AddOp delta shape {delta_arr.shape} != region block shape {block_shape}",
                        code=_EDIT_SHAPE,
                    )
                constr = LiteralConstruction(delta_arr.tolist())
            overlay = Overlay(
                region=reg,
                construction=constr,
                why=op_why,
                author=author_s,
                op="add",
            )
            recipe = recipe.with_overlay(overlay)
            if running_f64 is not None:
                running_f64 = _apply_edit_op_f64_tensor(running_f64, op)
        elif isinstance(op, Rank1UpdateOp):
            if len(block_shape) != 2 or block_shape != (len(op.u), len(op.v)):
                raise _invalid(
                    f"Rank1UpdateOp shape ({len(op.u)}, {len(op.v)}) != block shape {block_shape}",
                    code=_EDIT_SHAPE,
                )
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                outer = op.alpha * np.outer(
                    np.asarray(op.u, dtype=np.float64), np.asarray(op.v, dtype=np.float64)
                )
            if not bool(np.isfinite(outer).all()):
                raise _invalid(
                    "Rank1UpdateOp outer product overflowed float64", code=_EDIT_OVERFLOW
                )
            overlay = Overlay(
                region=reg,
                construction=LiteralConstruction(outer.tolist()),
                why=op_why,
                author=author_s,
                op="add",
            )
            recipe = recipe.with_overlay(overlay)
            if running_f64 is not None:
                running_f64 = _apply_edit_op_f64_tensor(running_f64, op)
        elif isinstance(op, LowRankUpdateOp):
            expected_lr = op.target_shape
            if len(block_shape) != 2 or block_shape != expected_lr:
                raise _invalid(
                    f"LowRankUpdateOp shape {expected_lr} != block shape {block_shape}",
                    code=_EDIT_SHAPE,
                )
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                lr_delta = op.alpha * (
                    np.asarray(op.factor_b, dtype=np.float64)
                    @ np.asarray(op.factor_a, dtype=np.float64)
                )
            if not bool(np.isfinite(lr_delta).all()):
                raise _invalid("LowRankUpdateOp product overflowed float64", code=_EDIT_OVERFLOW)
            overlay = Overlay(
                region=reg,
                construction=LiteralConstruction(lr_delta.tolist()),
                why=op_why,
                author=author_s,
                op="add",
            )
            recipe = recipe.with_overlay(overlay)
            if running_f64 is not None:
                running_f64 = _apply_edit_op_f64_tensor(running_f64, op)
        elif isinstance(op, PruneMaskOp):
            mask_arr = np.asarray(op.mask, dtype=np.bool_)
            if mask_arr.shape != block_shape:
                raise _invalid(
                    f"PruneMaskOp mask shape {mask_arr.shape} != block shape {block_shape}",
                    code=_EDIT_SHAPE,
                )
            if bool(mask_arr.all()):
                overlay = Overlay(
                    region=reg,
                    construction=Full(value=1.0, fixed_shape=block_shape),
                    why=op_why,
                    author=author_s,
                    op="mul",
                )
                recipe = recipe.with_overlay(overlay)
                if running_f64 is not None:
                    running_f64 = _apply_edit_op_f64_tensor(running_f64, op)
            elif not bool(mask_arr.any()):
                overlay = Overlay(
                    region=reg,
                    construction=Full(value=0.0, fixed_shape=block_shape),
                    why=op_why,
                    author=author_s,
                    op="set",
                )
                recipe = recipe.with_overlay(overlay)
                if running_f64 is not None:
                    running_f64 = _apply_edit_op_f64_tensor(running_f64, op)
            else:
                running_f64 = _apply_edit_op_f64_tensor(_ensure_running_f64(), op)
                block_vals = running_f64[reg.apply(running_f64)].contiguous().numpy().tolist()
                overlay = Overlay(
                    region=reg,
                    construction=LiteralConstruction(block_vals),
                    why=op_why,
                    author=author_s,
                    op="set",
                )
                recipe = recipe.with_overlay(overlay)
        else:
            # State-dependent linear/affine op (ProjectOutOp, WriteKeyOp)
            running_f64 = _apply_edit_op_f64_tensor(_ensure_running_f64(), op)
            block_vals = running_f64[reg.apply(running_f64)].contiguous().numpy().tolist()
            overlay = Overlay(
                region=reg,
                construction=LiteralConstruction(block_vals),
                why=op_why,
                author=author_s,
                op="set",
            )
            recipe = recipe.with_overlay(overlay)

    return recipe


# ------------------------------------------------------------------ Behavioral Patch Composition


@dataclass(frozen=True)
class BehavioralPatch:
    """A typed weight patch bundled with executable target and preservation obligations."""

    patch_id: str
    ops: tuple[EditOp, ...]
    target_contract_fn: Callable[[nn.Module], bool]
    preserve_contract_fn: Callable[[nn.Module], bool]
    dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        pid = _req_nonempty_str(self.patch_id, "BehavioralPatch.patch_id")
        object.__setattr__(self, "patch_id", pid)
        if (
            isinstance(self.ops, str | bytes)
            or not isinstance(self.ops, Sequence)
            or len(self.ops) == 0
        ):
            raise _invalid("BehavioralPatch.ops must be a non-empty sequence of EditOp")
        norm_ops: list[EditOp] = []
        for idx, op in enumerate(self.ops):
            if not isinstance(op, _EDIT_OP_TYPES):
                raise _invalid(
                    f"BehavioralPatch.ops[{idx}] must be an EditOp, got {type(op).__name__}"
                )
            norm_ops.append(op)
        object.__setattr__(self, "ops", tuple(norm_ops))
        if not callable(self.target_contract_fn):
            raise _invalid("BehavioralPatch.target_contract_fn must be callable")
        if not callable(self.preserve_contract_fn):
            raise _invalid("BehavioralPatch.preserve_contract_fn must be callable")
        if isinstance(self.dependencies, str | bytes) or not isinstance(
            self.dependencies, Sequence
        ):
            raise _invalid("BehavioralPatch.dependencies must be a sequence of patch_id strings")
        deps: list[str] = []
        seen_deps: set[str] = set()
        for idx, d in enumerate(self.dependencies):
            ds = _req_nonempty_str(d, f"BehavioralPatch.dependencies[{idx}]")
            if ds == pid:
                raise _invalid(f"BehavioralPatch {pid!r} cannot depend on itself")
            if ds in seen_deps:
                raise _invalid(f"BehavioralPatch {pid!r} has duplicate dependency {ds!r}")
            seen_deps.add(ds)
            deps.append(ds)
        object.__setattr__(self, "dependencies", tuple(deps))

    @property
    def param_names(self) -> frozenset[str]:
        return frozenset(op.param_name for op in self.ops)

    @property
    def content_digest(self) -> str:
        return canonical_digest(self.to_json())

    def to_json(self) -> dict[str, Any]:
        return {
            "dependencies": list(self.dependencies),
            "ops": [op.to_json() for op in self.ops],
            "patch_id": self.patch_id,
        }


@dataclass(frozen=True)
class IndividualPatchResult:
    """Outcome of testing a single :class:`BehavioralPatch` in isolation on the base model."""

    patch_id: str
    target_passed: bool
    preserve_passed: bool
    passed: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "patch_id": self.patch_id,
            "preserve_passed": self.preserve_passed,
            "target_passed": self.target_passed,
        }


@dataclass(frozen=True)
class Rank1CrossInterference:
    """Sequential rank-1 cross-interference diagnostic ``alpha_2 * <u_2, k_1>`` between two
    edits touching the same underlying parameter tensor."""

    earlier_patch_id: str
    later_patch_id: str
    param_name: str
    earlier_op_kind: Literal["rank1_update", "write_key"]
    later_op_kind: Literal["rank1_update", "write_key"]
    cross_inner_product: float
    scaled_interference: float
    cosine_similarity: float
    output_drift_norm: float

    def to_json(self) -> dict[str, Any]:
        return {
            "cosine_similarity": self.cosine_similarity,
            "cross_inner_product": self.cross_inner_product,
            "earlier_op_kind": self.earlier_op_kind,
            "earlier_patch_id": self.earlier_patch_id,
            "later_op_kind": self.later_op_kind,
            "later_patch_id": self.later_patch_id,
            "output_drift_norm": self.output_drift_norm,
            "param_name": self.param_name,
            "scaled_interference": self.scaled_interference,
        }


@dataclass(frozen=True)
class ConflictDiagnosis:
    """Exact diagnosis of patch composition failure or behavioral interference."""

    conflicting_patch_ids: tuple[str, ...]
    broken_target_contracts: tuple[str, ...]
    broken_preserve_contracts: tuple[str, ...]
    overlapping_parameters: tuple[str, ...]
    disjoint_parameters: bool
    downstream_behavioral_interference: bool
    tried_orders: tuple[tuple[str, ...], ...]
    recommendation: str
    rank1_interferences: tuple[Rank1CrossInterference, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "broken_preserve_contracts": list(self.broken_preserve_contracts),
            "broken_target_contracts": list(self.broken_target_contracts),
            "conflicting_patch_ids": list(self.conflicting_patch_ids),
            "disjoint_parameters": self.disjoint_parameters,
            "downstream_behavioral_interference": self.downstream_behavioral_interference,
            "overlapping_parameters": list(self.overlapping_parameters),
            "rank1_interferences": [r.to_json() for r in self.rank1_interferences],
            "recommendation": self.recommendation,
            "tried_orders": [list(order) for order in self.tried_orders],
        }


@dataclass(frozen=True)
class CompositionResult:
    """Outcome of :func:`compose_patches`."""

    status: CompositionStatus
    requested_order: tuple[str, ...]
    chosen_order: tuple[str, ...] | None
    individual_results: tuple[IndividualPatchResult, ...]
    diagnosis: ConflictDiagnosis | None
    tried_orders: tuple[tuple[str, ...], ...]
    rank1_interferences: tuple[Rank1CrossInterference, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "chosen_order": None if self.chosen_order is None else list(self.chosen_order),
            "diagnosis": None if self.diagnosis is None else self.diagnosis.to_json(),
            "individual_results": [r.to_json() for r in self.individual_results],
            "rank1_interferences": [r.to_json() for r in self.rank1_interferences],
            "requested_order": list(self.requested_order),
            "status": self.status,
            "tried_orders": [list(order) for order in self.tried_orders],
        }


def _snapshot_model(
    model: nn.Module,
) -> tuple[
    dict[int, tuple[nn.Parameter, torch.Tensor]],
    dict[int, tuple[torch.Tensor, torch.Tensor]],
]:
    params: dict[int, tuple[nn.Parameter, torch.Tensor]] = {}
    for _, p in model.named_parameters(remove_duplicate=False):
        pid = id(p)
        if pid not in params:
            params[pid] = (p, p.detach().clone())
    buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for _, b in model.named_buffers(remove_duplicate=False):
        bid = id(b)
        if bid not in buffers:
            buffers[bid] = (b, b.detach().clone())
    return params, buffers


def _restore_model(
    params: Mapping[int, tuple[nn.Parameter, torch.Tensor]],
    buffers: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
) -> None:
    with torch.no_grad():
        for p, snap in params.values():
            p.copy_(snap)
        for b, snap in buffers.values():
            b.copy_(snap)


def _apply_patch_in_place(model: nn.Module, patch: BehavioralPatch) -> None:
    named = dict(model.named_parameters(remove_duplicate=False))
    with torch.no_grad():
        for op in patch.ops:
            param = named.get(op.param_name)
            if param is None:
                raise _invalid(
                    f"parameter {op.param_name!r} not found in model for patch {patch.patch_id!r}"
                )
            updated = apply_edit_op(param.data, op)
            param.data.copy_(updated)


def _eval_contract(fn: Callable[[nn.Module], bool], model: nn.Module, label: str) -> bool:
    try:
        with torch.no_grad():
            res = fn(model)
    except TransactionError:
        raise
    except Exception as exc:
        raise _invalid(f"contract {label} raised {type(exc).__name__}: {exc}") from exc
    if type(res) is not bool:
        raise _invalid(f"contract {label} must return bool, got {type(res).__name__}")
    return res


def _order_respects_deps(order: Sequence[BehavioralPatch]) -> bool:
    seen: set[str] = set()
    for p in order:
        if any(dep not in seen for dep in p.dependencies):
            return False
        seen.add(p.patch_id)
    return True


def _validate_dependencies(patches: Sequence[BehavioralPatch]) -> None:
    by_id: dict[str, BehavioralPatch] = {}
    for p in patches:
        if p.patch_id in by_id:
            raise _invalid(f"duplicate patch_id {p.patch_id!r}")
        by_id[p.patch_id] = p
    for p in patches:
        for dep in p.dependencies:
            if dep not in by_id:
                raise _invalid(f"patch {p.patch_id!r} references unknown dependency {dep!r}")
    # Cycle detection via DFS
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def _visit(pid: str) -> None:
        st = state.get(pid, 0)
        if st == 1:
            raise _invalid(f"dependency cycle detected involving patch {pid!r}")
        if st == 2:
            return
        state[pid] = 1
        for dep in by_id[pid].dependencies:
            _visit(dep)
        state[pid] = 2

    for pid in by_id:
        _visit(pid)


def _candidate_alternative_orders(
    patches: Sequence[BehavioralPatch],
    requested: tuple[str, ...],
) -> list[tuple[BehavioralPatch, ...]]:
    """Generate up to ``_MAX_REORDER_CANDIDATES`` distinct valid dependency-respecting
    topological orderings for any ``N``, skipping ``requested``."""
    n = len(patches)
    if n <= 1:
        return []

    idx_by_id = {p.patch_id: i for i, p in enumerate(patches)}
    dependents: list[list[int]] = [[] for _ in range(n)]
    base_in_degree: list[int] = [0] * n
    for i, p in enumerate(patches):
        for dep_id in p.dependencies:
            dep_idx = idx_by_id[dep_id]
            dependents[dep_idx].append(i)
            base_in_degree[i] += 1

    candidates: list[tuple[BehavioralPatch, ...]] = []
    seen_ids: set[tuple[str, ...]] = {requested}

    # 1. Reversed-priority Kahn's topological sort (generalizes reversed(patches) to any DAG).
    rev_in_deg = list(base_in_degree)
    rev_used = [False] * n
    rev_indices: list[int] = []
    for _ in range(n):
        chosen = -1
        for i in range(n - 1, -1, -1):
            if not rev_used[i] and rev_in_deg[i] == 0:
                chosen = i
                break
        if chosen < 0:
            break
        rev_used[chosen] = True
        rev_indices.append(chosen)
        for nxt in dependents[chosen]:
            rev_in_deg[nxt] -= 1
    if len(rev_indices) == n:
        rev_order = tuple(patches[i] for i in rev_indices)
        rev_ids = tuple(p.patch_id for p in rev_order)
        if rev_ids not in seen_ids:
            candidates.append(rev_order)
            seen_ids.add(rev_ids)

    # 2. Deterministic bounded Kahn's backtracking DFS over valid topological extensions.
    in_deg = list(base_in_degree)
    used = [False] * n
    current: list[int] = []

    def _backtrack() -> None:
        if len(candidates) >= _MAX_REORDER_CANDIDATES:
            return
        if len(current) == n:
            order = tuple(patches[i] for i in current)
            ids = tuple(p.patch_id for p in order)
            if ids not in seen_ids:
                seen_ids.add(ids)
                candidates.append(order)
            return
        for i in range(n):
            if not used[i] and in_deg[i] == 0:
                used[i] = True
                current.append(i)
                for nxt in dependents[i]:
                    in_deg[nxt] -= 1
                _backtrack()
                for nxt in dependents[i]:
                    in_deg[nxt] += 1
                current.pop()
                used[i] = False
                if len(candidates) >= _MAX_REORDER_CANDIDATES:
                    return

    _backtrack()
    return candidates


def _compute_rank1_cross_interferences(
    order: Sequence[BehavioralPatch],
    model_params: Mapping[str, nn.Parameter],
    param_snap: Mapping[int, tuple[nn.Parameter, torch.Tensor]],
) -> tuple[Rank1CrossInterference, ...]:
    """Compute sequential rank-1 / key-write cross-interference diagnostics
    ``alpha_2 * <u_2, k_1>`` (and resulting key output drift norm ``||DeltaW_2 k_1||_2``)
    across ordered patches touching the same underlying parameter tensor and canonical region."""
    # Track running float64 parameter state locally so WriteKeyOp residual norms are exact
    running: dict[int, torch.Tensor] = {}
    prior_rank1: dict[tuple[int, Region], list[tuple[str, Rank1UpdateOp | WriteKeyOp]]] = {}
    findings: list[Rank1CrossInterference] = []

    def _get_f64(pid: int) -> torch.Tensor:
        if pid not in running:
            _, snap_t = param_snap[pid]
            running[pid] = snap_t.detach().to(device="cpu", dtype=torch.float64).clone()
        return running[pid]

    for patch in order:
        for op in patch.ops:
            pid = id(model_params[op.param_name])
            w_before = _get_f64(pid)
            try:
                canon_region = op.region_reach(tuple(w_before.shape))
            except TransactionError:
                continue
            key_bucket = (pid, canon_region)

            if isinstance(op, Rank1UpdateOp | WriteKeyOp):
                if isinstance(op, Rank1UpdateOp):
                    u2_u, u2_max, u2_unorm = _vec_unit_scale(np.asarray(op.v, dtype=np.float64))
                    _, v2_max, v2_unorm = _vec_unit_scale(np.asarray(op.u, dtype=np.float64))
                    log_v2_norm = (
                        (math.log(v2_max) + math.log(v2_unorm))
                        if (v2_max > 0.0 and v2_unorm > 0.0 and math.isfinite(v2_max))
                        else -math.inf
                    )
                    alpha2_sign = 0.0 if op.alpha == 0.0 else (1.0 if op.alpha > 0.0 else -1.0)
                    log_alpha2_abs = math.log(abs(op.alpha)) if op.alpha != 0.0 else -math.inf
                    is_write_key = False
                    log_denom_s = 0.0
                    later_kind: Literal["rank1_update", "write_key"] = "rank1_update"
                else:
                    u2_u, u2_max, u2_unorm = _vec_unit_scale(np.asarray(op.key, dtype=np.float64))
                    v_tgt = np.asarray(op.value, dtype=np.float64)
                    # Compute exact WriteKeyOp residual norm ||v_2 - W_before[region] @ k_2||_2
                    # in scaled log-space without ever forming k2_max**2 (handles 1e+-200 cleanly).
                    if op.region is None:
                        block_np = w_before.numpy()
                    else:
                        block_np = w_before[op.region.apply(w_before)].contiguous().numpy()
                    k2_sq_s = u2_unorm * u2_unorm
                    if op.lam > 0.0:
                        log_lam_s = math.log(op.lam) - 2.0 * math.log(u2_max)
                        log_denom_s = float(np.logaddexp(math.log(k2_sq_s), log_lam_s))
                    else:
                        log_denom_s = math.log(k2_sq_s)

                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        wk_u = block_np @ u2_u
                    wk_u_max = (
                        float(np.max(np.abs(wk_u)))
                        if (wk_u.size > 0 and bool(np.all(np.isfinite(wk_u))))
                        else 0.0
                    )
                    v_max = float(np.max(np.abs(v_tgt))) if v_tgt.size > 0 else 0.0
                    log_wk_max = (
                        (math.log(u2_max) + math.log(wk_u_max)) if wk_u_max > 0.0 else -math.inf
                    )
                    log_v_max = math.log(v_max) if v_max > 0.0 else -math.inf
                    log_r_ref = max(log_v_max, log_wk_max)
                    if math.isinf(log_r_ref) and log_r_ref < 0.0:
                        log_v2_norm = -math.inf
                    else:
                        v_part = (
                            (v_tgt / v_max) * math.exp(log_v_max - log_r_ref)
                            if (v_max > 0.0 and (log_v_max - log_r_ref) >= -745.0)
                            else np.zeros_like(v_tgt)
                        )
                        wk_part = (
                            (wk_u / wk_u_max) * math.exp(log_wk_max - log_r_ref)
                            if (wk_u_max > 0.0 and (log_wk_max - log_r_ref) >= -745.0)
                            else np.zeros_like(v_tgt)
                        )
                        r2_ref = v_part - wk_part
                        r2_ref_norm = math.sqrt(math.fsum((r2_ref * r2_ref).tolist()))
                        log_v2_norm = (
                            (log_r_ref + math.log(r2_ref_norm)) if r2_ref_norm > 0.0 else -math.inf
                        )
                    alpha2_sign = 1.0
                    log_alpha2_abs = 0.0
                    is_write_key = True
                    later_kind = "write_key"

                for earlier_pid, op1 in prior_rank1.get(key_bucket, ()):
                    if earlier_pid == patch.patch_id:
                        continue
                    if isinstance(op1, WriteKeyOp):
                        k1_vec = np.asarray(op1.key, dtype=np.float64)
                        earlier_kind: Literal["rank1_update", "write_key"] = "write_key"
                    else:
                        k1_vec = np.asarray(op1.v, dtype=np.float64)
                        earlier_kind = "rank1_update"
                    if k1_vec.shape != u2_u.shape:
                        continue
                    k1_u, k1_max, k1_unorm = _vec_unit_scale(k1_vec)
                    dot_u = float(math.fsum((u2_u * k1_u).tolist()))
                    if u2_unorm > 0.0 and k1_unorm > 0.0:
                        cos_s = max(-1.0, min(1.0, dot_u / (u2_unorm * k1_unorm)))
                    else:
                        cos_s = 0.0

                    if dot_u == 0.0 or u2_max == 0.0 or k1_max == 0.0:
                        cross_ip = 0.0
                        scaled = 0.0
                        drift = 0.0
                    else:
                        dot_sign = 1.0 if dot_u > 0.0 else -1.0
                        log_dot = math.log(abs(dot_u))
                        log_ip = log_dot + math.log(u2_max) + math.log(k1_max)
                        cross_ip = _exp_signed_log(dot_sign, log_ip, clamp_max=True)

                        if is_write_key:
                            # <k_2, k_1> / (||k_2||^2 + lam)
                            #   = dot_u * (k1_max / k2_max) / exp(log_denom_s)
                            log_scaled = log_dot + math.log(k1_max) - math.log(u2_max) - log_denom_s
                            scaled_sign = dot_sign
                        elif alpha2_sign == 0.0:
                            log_scaled = -math.inf
                            scaled_sign = 0.0
                        else:
                            log_scaled = log_alpha2_abs + log_ip
                            scaled_sign = alpha2_sign * dot_sign

                        scaled = _exp_signed_log(scaled_sign, log_scaled, clamp_max=False)
                        if scaled_sign == 0.0 or (math.isinf(log_v2_norm) and log_v2_norm < 0.0):
                            drift = 0.0
                        else:
                            drift = _exp_signed_log(1.0, log_scaled + log_v2_norm, clamp_max=False)

                    if not (
                        math.isfinite(cross_ip)
                        and math.isfinite(scaled)
                        and math.isfinite(cos_s)
                        and math.isfinite(drift)
                    ):
                        continue
                    findings.append(
                        Rank1CrossInterference(
                            earlier_patch_id=earlier_pid,
                            later_patch_id=patch.patch_id,
                            param_name=op.param_name,
                            earlier_op_kind=earlier_kind,
                            later_op_kind=later_kind,
                            cross_inner_product=_canon_zero(cross_ip),
                            scaled_interference=_canon_zero(scaled),
                            cosine_similarity=_canon_zero(cos_s),
                            output_drift_norm=_canon_zero(drift),
                        )
                    )
                prior_rank1.setdefault(key_bucket, []).append((patch.patch_id, op))

            # Advance local running parameter tensor for downstream WriteKeyOp accuracy
            with contextlib.suppress(TransactionError):
                running[pid] = _apply_edit_op_f64_tensor(w_before, op)

    return tuple(findings)


def compose_patches(
    model: nn.Module,
    patches: Sequence[BehavioralPatch],
    *,
    try_reordering: bool = True,
) -> CompositionResult:
    """Verify individual patches and their behavioral composition on ``model``.

    Always restores every parameter and buffer of ``model`` bit-identically in ``finally``,
    even when a contract raises an exception or mutates model state. Detects downstream
    behavioral interference even when patches touch strictly disjoint parameters, and reports
    sequential rank-1 cross-interference diagnostics ``alpha_2 * <u_2, k_1>`` when multiple
    rank-1 or key-write edits target the same parameter.
    """
    if not isinstance(model, nn.Module):
        raise _invalid(f"model must be a torch.nn.Module, got {type(model).__name__}")
    if isinstance(patches, str | bytes) or not isinstance(patches, Sequence) or len(patches) == 0:
        raise _invalid("patches must be a non-empty sequence of BehavioralPatch")
    _req_bool(try_reordering, "try_reordering")

    patch_tuple = tuple(patches)
    for idx, p in enumerate(patch_tuple):
        if not isinstance(p, BehavioralPatch):
            raise _invalid(f"patches[{idx}] must be a BehavioralPatch, got {type(p).__name__}")

    _validate_dependencies(patch_tuple)

    model_params = dict(model.named_parameters(remove_duplicate=False))
    for p in patch_tuple:
        for op in p.ops:
            if op.param_name not in model_params:
                raise _invalid(
                    f"patch {p.patch_id!r} references missing parameter {op.param_name!r}"
                )

    requested_order = tuple(p.patch_id for p in patch_tuple)

    # Parameter overlap analysis by underlying parameter identity (handles tied weights).
    param_id_patch_counts: dict[int, int] = {}
    param_id_touched_names: dict[int, set[str]] = {}
    for p in patch_tuple:
        seen_pids_for_patch: set[int] = set()
        for pname in p.param_names:
            pid = id(model_params[pname])
            param_id_touched_names.setdefault(pid, set()).add(pname)
            if pid not in seen_pids_for_patch:
                seen_pids_for_patch.add(pid)
                param_id_patch_counts[pid] = param_id_patch_counts.get(pid, 0) + 1
    overlapping = tuple(
        sorted(
            name
            for pid, count in param_id_patch_counts.items()
            if count > 1
            for name in param_id_touched_names[pid]
        )
    )
    disjoint_params = len(overlapping) == 0

    param_snap, buffer_snap = _snapshot_model(model)
    try:
        # 1. Test every patch individually on the clean base model.
        indiv_results: list[IndividualPatchResult] = []
        failed_indiv: list[str] = []
        indiv_broken_targets: list[str] = []
        indiv_broken_preserves: list[str] = []

        for p in patch_tuple:
            _restore_model(param_snap, buffer_snap)
            _apply_patch_in_place(model, p)
            t_ok = _eval_contract(p.target_contract_fn, model, f"{p.patch_id}.target")
            pr_ok = _eval_contract(p.preserve_contract_fn, model, f"{p.patch_id}.preserve")
            passed = t_ok and pr_ok
            indiv_results.append(
                IndividualPatchResult(
                    patch_id=p.patch_id,
                    target_passed=t_ok,
                    preserve_passed=pr_ok,
                    passed=passed,
                )
            )
            if not passed:
                failed_indiv.append(p.patch_id)
                if not t_ok:
                    indiv_broken_targets.append(p.patch_id)
                if not pr_ok:
                    indiv_broken_preserves.append(p.patch_id)

        if failed_indiv:
            r1_intfs = _compute_rank1_cross_interferences(patch_tuple, model_params, param_snap)
            diag = ConflictDiagnosis(
                conflicting_patch_ids=tuple(failed_indiv),
                broken_target_contracts=tuple(indiv_broken_targets),
                broken_preserve_contracts=tuple(indiv_broken_preserves),
                overlapping_parameters=overlapping,
                disjoint_parameters=disjoint_params,
                downstream_behavioral_interference=False,
                tried_orders=(),
                recommendation="fix_or_drop_individually_failing_patches",
                rank1_interferences=r1_intfs,
            )
            return CompositionResult(
                status="rejected",
                requested_order=requested_order,
                chosen_order=None,
                individual_results=tuple(indiv_results),
                diagnosis=diag,
                tried_orders=(),
                rank1_interferences=r1_intfs,
            )

        def _test_order(
            order: Sequence[BehavioralPatch],
        ) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
            _restore_model(param_snap, buffer_snap)
            for p in order:
                _apply_patch_in_place(model, p)
            broken_t: list[str] = []
            broken_p: list[str] = []
            for p in order:
                if not _eval_contract(p.target_contract_fn, model, f"{p.patch_id}.target"):
                    broken_t.append(p.patch_id)
                if not _eval_contract(p.preserve_contract_fn, model, f"{p.patch_id}.preserve"):
                    broken_p.append(p.patch_id)
            return (len(broken_t) == 0 and len(broken_p) == 0), tuple(broken_t), tuple(broken_p)

        tried_orders: list[tuple[str, ...]] = []
        last_broken_t: tuple[str, ...] = ()
        last_broken_p: tuple[str, ...] = ()

        # 2. Test requested ordering if it respects dependencies.
        if _order_respects_deps(patch_tuple):
            tried_orders.append(requested_order)
            ok, broken_t, broken_p = _test_order(patch_tuple)
            if ok:
                r1_intfs = _compute_rank1_cross_interferences(patch_tuple, model_params, param_snap)
                return CompositionResult(
                    status="composed_clean",
                    requested_order=requested_order,
                    chosen_order=requested_order,
                    individual_results=tuple(indiv_results),
                    diagnosis=None,
                    tried_orders=tuple(tried_orders),
                    rank1_interferences=r1_intfs,
                )
            last_broken_t, last_broken_p = broken_t, broken_p
        elif not try_reordering:
            raise _invalid(
                "requested patch order violates declared dependencies and try_reordering=False"
            )

        # 3. Try alternative dependency-respecting orderings when enabled.
        if try_reordering and len(patch_tuple) > 1:
            for alt in _candidate_alternative_orders(patch_tuple, requested_order):
                alt_ids = tuple(p.patch_id for p in alt)
                tried_orders.append(alt_ids)
                ok, broken_t, broken_p = _test_order(alt)
                if ok:
                    r1_intfs = _compute_rank1_cross_interferences(alt, model_params, param_snap)
                    return CompositionResult(
                        status="resolved_by_reorder",
                        requested_order=requested_order,
                        chosen_order=alt_ids,
                        individual_results=tuple(indiv_results),
                        diagnosis=None,
                        tried_orders=tuple(tried_orders),
                        rank1_interferences=r1_intfs,
                    )
                if not last_broken_t and not last_broken_p:
                    last_broken_t, last_broken_p = broken_t, broken_p

        conflicting = tuple(sorted(set(last_broken_t) | set(last_broken_p)))
        if not conflicting:
            conflicting = requested_order
        r1_intfs = _compute_rank1_cross_interferences(patch_tuple, model_params, param_snap)
        diag = ConflictDiagnosis(
            conflicting_patch_ids=conflicting,
            broken_target_contracts=last_broken_t,
            broken_preserve_contracts=last_broken_p,
            overlapping_parameters=overlapping,
            disjoint_parameters=disjoint_params,
            downstream_behavioral_interference=disjoint_params and len(patch_tuple) > 1,
            tried_orders=tuple(tried_orders),
            recommendation="use_router_or_joint_solve",
            rank1_interferences=r1_intfs,
        )
        return CompositionResult(
            status="conflict_requires_router_or_joint_solve",
            requested_order=requested_order,
            chosen_order=None,
            individual_results=tuple(indiv_results),
            diagnosis=diag,
            tried_orders=tuple(tried_orders),
            rank1_interferences=r1_intfs,
        )
    finally:
        _restore_model(param_snap, buffer_snap)
