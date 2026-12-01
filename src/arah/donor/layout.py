"""Layout adapters, logical tensor names, and edit blast-radius (:func:`reach`).

Pretrained checkpoints routinely fuse logical parameter groups into a single physical tensor
(for example fused QKV projections, SwiGLU gate+up projections, or stacked MoE experts),
tie parameters across names, or quantize tensors in per-group scale blocks.

A :class:`LayoutSpec` maps physical checkpoint tensors to logical names (e.g. ``x#q``,
``x#q.h3``, ``x#gate``, ``x#expert7``) backed by rank-preserving :class:`~arah.region.Region`
slices, without re-opening files or copying bytes. Attach specs to an open handle via
:meth:`arah.donor.Donor.with_layout`, then query edit impact with :func:`reach`.
"""

from __future__ import annotations

import difflib
import fnmatch
import itertools
import os
import re
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, TypeGuard, runtime_checkable

from arah.donor._safetensors import TensorInfo
from arah.errors import ArahError, DonorError
from arah.region import Axis, Index, Region, Slice

if TYPE_CHECKING:
    from arah.donor.handle import AliasReport, Donor

__all__ = [
    "BlockScaledLayout",
    "FusedQKVLayout",
    "GLUOrder",
    "GateUpGLULayout",
    "LayoutSpec",
    "MoEExpertStackLayout",
    "QKVOrder",
    "ReachSet",
    "TiedLayout",
    "block_scaled",
    "compose_regions",
    "fused_qkv",
    "gate_up_glu",
    "get_layout",
    "moe_expert_stack",
    "reach",
    "register_layout",
    "registered_layouts",
    "tied",
]

QKVOrder = Literal["qkv", "interleaved"]
GLUOrder = Literal["gate_up", "up_gate"]

_QKV_ORDERS = frozenset({"qkv", "interleaved"})
_GLU_ORDERS = frozenset({"gate_up", "up_gate"})
_LAYOUT_NAME_RE = re.compile(r"[A-Za-z][A-Za-z0-9._\-]{0,127}")


# --------------------------------------------------------------------------- protocol & types


@runtime_checkable
class LayoutSpec(Protocol):
    """Protocol mapping physical donor tensors to logical views and edit reach."""

    def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
        """Return logical names exposed for ``physical`` (empty tuple if unmatched)."""
        ...

    def region_of(self, logical: str, infos: Mapping[str, TensorInfo]) -> tuple[str, Region] | None:
        """Map ``logical`` to ``(physical_name, Region)``, or ``None`` if not owned."""
        ...

    def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
        """Return every logical name on ``physical`` overlapping ``region`` (``None`` = whole)."""
        ...


_LAYOUT_SPEC_METHODS: tuple[str, ...] = ("logical_names", "region_of", "reach")


def _is_layout_spec(obj: object) -> TypeGuard[LayoutSpec]:
    """Return True iff ``obj`` satisfies :class:`LayoutSpec` with callable protocol methods."""
    return isinstance(obj, LayoutSpec) and all(
        callable(getattr(obj, m, None)) for m in _LAYOUT_SPEC_METHODS
    )


@dataclass(frozen=True, slots=True)
class ReachSet:
    """Blast radius of editing a physical or logical donor tensor (or a region of one).

    * ``physical``: underlying physical tensor name in the donor.
    * ``logical_touched``: sorted unique logical names whose regions overlap the edit.
    * ``tied_with``: sorted unique physical tensor names tied to ``physical`` (excluding
      ``physical`` itself).
    * ``scale_groups``: sorted unique ``(physical, start, end)`` element ranges along the
      block-scaled axis for every quantization scale group touched by the edit.
    """

    physical: str
    logical_touched: tuple[str, ...]
    tied_with: tuple[str, ...]
    scale_groups: tuple[tuple[str, int, int], ...]


# --------------------------------------------------------------------------- validation helpers


def _check_pattern(pattern: object, what: str) -> str:
    if type(pattern) is not str or not pattern:
        raise DonorError(
            f"{what} pattern must be a non-empty string, got {pattern!r}",
            code="donor.layout",
        )
    return pattern


def _check_pos_int(value: object, what: str) -> int:
    if type(value) is not int or value <= 0:
        raise DonorError(
            f"{what} must be a positive int, got {value!r}",
            code="donor.layout",
        )
    return value


def _check_int(value: object, what: str) -> int:
    if type(value) is not int:
        raise DonorError(
            f"{what} must be an int, got {value!r}",
            code="donor.layout",
        )
    return value


def _parse_canonical_uint(text: str) -> int | None:
    """Parse a canonical base-10 non-negative integer (no signs, whitespace, or leading zeros)."""
    if not text or not text.isascii() or not text.isdigit():
        return None
    if len(text) > 1 and text[0] == "0":
        return None
    return int(text)


def _full_region(shape: tuple[int, ...]) -> Region:
    return Region(tuple(Slice(0, d, 1) for d in shape))


def _trailing_axes(shape: tuple[int, ...]) -> tuple[Axis, ...]:
    return tuple(Slice(0, d, 1) for d in shape[1:])


def _indices_to_axis(indices: tuple[int, ...]) -> Axis:
    """Represent sorted unique nonnegative ``indices`` as a canonical :class:`Slice` when
    evenly spaced (enabling zero-copy mmap views), or as an :class:`Index` otherwise."""
    n = len(indices)
    if n == 0:
        return Slice(0, 0, 1)
    if n == 1:
        v = indices[0]
        return Slice(v, v + 1, 1)
    step = indices[1] - indices[0]
    if step >= 1 and all(b - a == step for a, b in itertools.pairwise(indices)):
        return Slice(indices[0], indices[-1] + 1, step)
    return Index(indices)


def _normalize_dim(dim: int, shape: tuple[int, ...], physical: str, what: str) -> int:
    rank = len(shape)
    if rank == 0 or not (-rank <= dim < rank):
        raise DonorError(
            f"{what} dim={dim} is out of range for tensor {physical!r} with shape {shape} "
            f"(rank {rank})",
            code="donor.layout",
            path=physical,
        )
    return dim if dim >= 0 else rank + dim


def _check_target_region(region: Region | None, info: TensorInfo, physical: str) -> Region:
    if region is None:
        return _full_region(info.shape)
    if not isinstance(region, Region):
        raise DonorError(
            f"LayoutSpec.reach expects Region or None, got {type(region).__name__}",
            code="donor.layout",
            path=physical,
        )
    region.shape(info.shape)
    return region


# --------------------------------------------------------------------------- region composition


def _compose_axis(outer: Axis, inner: Axis) -> Axis:
    """Compose ``inner`` (already validated against ``outer.count``) into ``outer``'s coords."""
    if isinstance(outer, Slice):
        if isinstance(inner, Slice):
            if inner.count == 0:
                return Slice(0, 0, 1)
            new_start = outer.start + inner.start * outer.step
            if inner.count == 1:
                return Slice(new_start, new_start + 1, 1)
            new_step = outer.step * inner.step
            new_last = new_start + (inner.count - 1) * new_step
            return Slice(new_start, new_last + 1, new_step)
        # outer: Slice, inner: Index
        return Index(tuple(outer.start + v * outer.step for v in inner.values))

    # outer: Index
    if isinstance(inner, Slice):
        if inner.count == 0:
            return Slice(0, 0, 1)
        return Index(outer.values[inner.start : inner.stop : inner.step])
    # outer: Index, inner: Index
    return Index(tuple(outer.values[v] for v in inner.values))


def compose_regions(outer: Region, inner: Region, base_shape: Sequence[int]) -> Region:
    """Compose an ``inner`` selection (in ``outer``'s coordinates) onto ``outer`` (in
    ``base_shape``'s coordinates).

    Validates both ``outer`` against ``base_shape`` and ``inner`` against
    ``outer.shape(base_shape)``; raises :class:`~arah.errors.RegionError` on any rank or
    bounds mismatch.
    """
    if not isinstance(outer, Region):
        raise DonorError(
            f"compose_regions outer must be Region, got {type(outer).__name__}",
            code="donor.layout",
        )
    if not isinstance(inner, Region):
        raise DonorError(
            f"compose_regions inner must be Region, got {type(inner).__name__}",
            code="donor.layout",
        )
    outer_shape = outer.shape(base_shape)
    inner.shape(outer_shape)
    composed = Region(
        tuple(_compose_axis(o_ax, i_ax) for o_ax, i_ax in zip(outer.axes, inner.axes, strict=True))
    )
    composed.shape(base_shape)
    return composed


# --------------------------------------------------------------------------- layout registry

_LAYOUT_LOCK: threading.RLock = threading.RLock()
_LAYOUT_REGISTRY: dict[str, LayoutSpec] = {}


def _before_fork() -> None:
    _LAYOUT_LOCK.acquire()


def _after_fork_parent() -> None:
    _LAYOUT_LOCK.release()


def _after_fork_child() -> None:
    global _LAYOUT_LOCK
    _LAYOUT_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork,
        after_in_parent=_after_fork_parent,
        after_in_child=_after_fork_child,
    )


def _validate_layout_name(name: object) -> str:
    if type(name) is not str or not _LAYOUT_NAME_RE.fullmatch(name):
        raise DonorError(
            f"layout name must match [A-Za-z][A-Za-z0-9._-]{{0,127}}, got {name!r}",
            code="donor.layout",
        )
    return name


def _specs_equal(a: LayoutSpec, b: LayoutSpec) -> bool:
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


def register_layout(name: str, spec: LayoutSpec) -> LayoutSpec:
    """Register a named :class:`LayoutSpec` in the process layout registry.

    Thread-safe and fork-safe. Re-registering the same ``name`` with an equal ``spec`` is
    idempotent; registering a conflicting ``spec`` under an existing ``name`` raises
    :class:`~arah.errors.DonorError` (code ``donor.layout``).
    """
    valid_name = _validate_layout_name(name)
    if not _is_layout_spec(spec):
        raise DonorError(
            f"register_layout({valid_name!r}) expects a LayoutSpec, got {type(spec).__name__}",
            code="donor.layout",
            path=valid_name,
        )
    with _LAYOUT_LOCK:
        existing = _LAYOUT_REGISTRY.get(valid_name)
        if existing is not None:
            if _specs_equal(existing, spec):
                return existing
            raise DonorError(
                f"layout {valid_name!r} is already registered with a different LayoutSpec",
                code="donor.layout",
                path=valid_name,
                hint="register under a distinct name",
            )
        _LAYOUT_REGISTRY[valid_name] = spec
        return spec


def get_layout(name: str) -> LayoutSpec:
    """Look up a previously registered layout by name (default-deny: unknown names raise)."""
    if type(name) is not str:
        raise DonorError(
            f"layout name must be str, got {type(name).__name__}",
            code="donor.layout",
        )
    with _LAYOUT_LOCK:
        spec = _LAYOUT_REGISTRY.get(name)
        if spec is not None:
            return spec
        avail = sorted(_LAYOUT_REGISTRY)
    close = difflib.get_close_matches(name, avail, n=5, cutoff=0.4)
    hint = (
        f"did you mean one of {close}?"
        if close
        else "register a layout first with arah.donor.register_layout(name, spec)"
    )
    raise DonorError(
        f"layout {name!r} is not registered",
        code="donor.not_found",
        path=name,
        hint=hint,
    )


def registered_layouts() -> tuple[str, ...]:
    """Return sorted names of all currently registered layouts."""
    with _LAYOUT_LOCK:
        return tuple(sorted(_LAYOUT_REGISTRY))


# --------------------------------------------------------------------------- built-in adapters


@dataclass(frozen=True, slots=True)
class FusedQKVLayout:
    """Layout adapter for fused Q/K/V projection weights and biases along axis 0.

    Supports MHA (``kv_heads == heads``) and GQA/MQA (``kv_heads < heads``), in both
    contiguous ``"qkv"`` (``[Q, K, V]``) and per-group ``"interleaved"``
    (``[q_0..q_{g-1}, k, v, ...]``) row orders.

    Exposes ``<physical>#q``, ``<physical>#k``, ``<physical>#v``, plus per-head views
    ``<physical>#q.h<i>``, ``<physical>#k.h<i>``, and ``<physical>#v.h<i>``.
    """

    pattern: str
    heads: int
    head_dim: int
    kv_heads: int
    order: QKVOrder = "qkv"

    def __post_init__(self) -> None:
        _check_pattern(self.pattern, "fused_qkv")
        _check_pos_int(self.heads, "fused_qkv heads")
        _check_pos_int(self.head_dim, "fused_qkv head_dim")
        _check_pos_int(self.kv_heads, "fused_qkv kv_heads")
        if self.kv_heads > self.heads:
            raise DonorError(
                f"fused_qkv requires kv_heads ({self.kv_heads}) <= heads ({self.heads})",
                code="donor.layout",
            )
        if type(self.order) is not str or self.order not in _QKV_ORDERS:
            raise DonorError(
                f"fused_qkv order must be one of {sorted(_QKV_ORDERS)}, got {self.order!r}",
                code="donor.layout",
            )
        if self.order == "interleaved" and self.heads % self.kv_heads != 0:
            raise DonorError(
                f"fused_qkv(order='interleaved') requires heads ({self.heads}) to be divisible "
                f"by kv_heads ({self.kv_heads})",
                code="donor.layout",
            )

    @property
    def expected_dim0(self) -> int:
        return (self.heads + 2 * self.kv_heads) * self.head_dim

    def _validate_info(self, physical: str, info: TensorInfo) -> None:
        if len(info.shape) < 1:
            raise DonorError(
                f"fused_qkv matched scalar tensor {physical!r} (shape {info.shape}); "
                "rank must be >= 1",
                code="donor.layout",
                path=physical,
            )
        expected = self.expected_dim0
        if info.shape[0] != expected:
            raise DonorError(
                f"fused_qkv shape mismatch on {physical!r}: axis 0 has size {info.shape[0]}, "
                f"expected (heads={self.heads} + 2*kv_heads={self.kv_heads}) * "
                f"head_dim={self.head_dim} = {expected}",
                code="donor.layout",
                path=physical,
            )

    def _axis0_for(self, suffix: str) -> Axis | None:
        h = self.heads
        k = self.kv_heads
        d = self.head_dim

        if self.order == "qkv":
            if suffix == "q":
                return Slice(0, h * d, 1)
            if suffix == "k":
                return Slice(h * d, (h + k) * d, 1)
            if suffix == "v":
                return Slice((h + k) * d, (h + 2 * k) * d, 1)
            if suffix.startswith("q.h"):
                idx = _parse_canonical_uint(suffix[3:])
                if idx is not None and idx < h:
                    return Slice(idx * d, (idx + 1) * d, 1)
                return None
            if suffix.startswith("k.h"):
                idx = _parse_canonical_uint(suffix[3:])
                if idx is not None and idx < k:
                    start = (h + idx) * d
                    return Slice(start, start + d, 1)
                return None
            if suffix.startswith("v.h"):
                idx = _parse_canonical_uint(suffix[3:])
                if idx is not None and idx < k:
                    start = (h + k + idx) * d
                    return Slice(start, start + d, 1)
                return None
            return None

        # order == "interleaved": each KV group j in [0, k) has [q_0..q_{g-1}, k_j, v_j].
        g = h // k
        group_rows = (g + 2) * d
        if suffix == "q":
            rows = tuple(
                j * group_rows + m * d + r for j in range(k) for m in range(g) for r in range(d)
            )
            return _indices_to_axis(rows)
        if suffix == "k":
            rows = tuple(j * group_rows + g * d + r for j in range(k) for r in range(d))
            return _indices_to_axis(rows)
        if suffix == "v":
            rows = tuple(j * group_rows + (g + 1) * d + r for j in range(k) for r in range(d))
            return _indices_to_axis(rows)
        if suffix.startswith("q.h"):
            idx = _parse_canonical_uint(suffix[3:])
            if idx is not None and idx < h:
                j, m = divmod(idx, g)
                start = j * group_rows + m * d
                return Slice(start, start + d, 1)
            return None
        if suffix.startswith("k.h"):
            idx = _parse_canonical_uint(suffix[3:])
            if idx is not None and idx < k:
                start = idx * group_rows + g * d
                return Slice(start, start + d, 1)
            return None
        if suffix.startswith("v.h"):
            idx = _parse_canonical_uint(suffix[3:])
            if idx is not None and idx < k:
                start = idx * group_rows + (g + 1) * d
                return Slice(start, start + d, 1)
            return None
        return None

    def _suffixes(self) -> tuple[str, ...]:
        parts: list[str] = ["q", "k", "v"]
        parts.extend(f"q.h{i}" for i in range(self.heads))
        parts.extend(f"k.h{i}" for i in range(self.kv_heads))
        parts.extend(f"v.h{i}" for i in range(self.kv_heads))
        return tuple(parts)

    def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
        if not fnmatch.fnmatchcase(physical, self.pattern):
            return ()
        self._validate_info(physical, info)
        return tuple(f"{physical}#{s}" for s in self._suffixes())

    def region_of(self, logical: str, infos: Mapping[str, TensorInfo]) -> tuple[str, Region] | None:
        if type(logical) is not str or "#" not in logical:
            return None
        physical, suffix = logical.rsplit("#", 1)
        info = infos.get(physical)
        if info is None or not fnmatch.fnmatchcase(physical, self.pattern):
            return None
        ax0 = self._axis0_for(suffix)
        if ax0 is None:
            return None
        self._validate_info(physical, info)
        return physical, Region((ax0, *_trailing_axes(info.shape)))

    def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
        if not fnmatch.fnmatchcase(physical, self.pattern):
            return ()
        self._validate_info(physical, info)
        target = _check_target_region(region, info, physical)
        if target.size == 0:
            return ()
        tail = _trailing_axes(info.shape)
        touched: list[str] = []
        for suffix in self._suffixes():
            ax0 = self._axis0_for(suffix)
            assert ax0 is not None
            log_reg = Region((ax0, *tail))
            if log_reg.overlaps(target):
                touched.append(f"{physical}#{suffix}")
        return tuple(sorted(touched))


def fused_qkv(
    pattern: str,
    heads: int,
    head_dim: int,
    *,
    kv_heads: int | None = None,
    order: QKVOrder = "qkv",
) -> FusedQKVLayout:
    """Construct a fused Q/K/V layout adapter along axis 0.

    When ``kv_heads is None``, defaults to MHA (``kv_heads = heads``). For GQA/MQA, pass
    ``kv_heads < heads``. Exposes ``#q``, ``#k``, ``#v`` and per-head ``#q.h<i>``,
    ``#k.h<i>``, ``#v.h<i>``.
    """
    actual_kv = heads if kv_heads is None else kv_heads
    return FusedQKVLayout(
        pattern=pattern,
        heads=heads,
        head_dim=head_dim,
        kv_heads=actual_kv,
        order=order,
    )


@dataclass(frozen=True, slots=True)
class GateUpGLULayout:
    """Layout adapter for fused SwiGLU/GeGLU ``[gate, up]`` or ``[up, gate]`` along axis 0."""

    pattern: str
    order: GLUOrder = "gate_up"

    def __post_init__(self) -> None:
        _check_pattern(self.pattern, "gate_up_glu")
        if type(self.order) is not str or self.order not in _GLU_ORDERS:
            raise DonorError(
                f"gate_up_glu order must be one of {sorted(_GLU_ORDERS)}, got {self.order!r}",
                code="donor.layout",
            )

    def _validate_info(self, physical: str, info: TensorInfo) -> int:
        if len(info.shape) < 1:
            raise DonorError(
                f"gate_up_glu matched scalar tensor {physical!r} (shape {info.shape}); "
                "rank must be >= 1",
                code="donor.layout",
                path=physical,
            )
        if info.shape[0] % 2 != 0:
            raise DonorError(
                f"gate_up_glu shape mismatch on {physical!r}: axis 0 has odd size {info.shape[0]}, "
                "expected an even dimension",
                code="donor.layout",
                path=physical,
            )
        return info.shape[0] // 2

    def _axis0_for(self, suffix: str, half: int) -> Slice | None:
        first = Slice(0, half, 1)
        second = Slice(0, 0, 1) if half == 0 else Slice(half, 2 * half, 1)
        if self.order == "gate_up":
            if suffix == "gate":
                return first
            if suffix == "up":
                return second
            return None
        if suffix == "up":
            return first
        if suffix == "gate":
            return second
        return None

    def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
        if not fnmatch.fnmatchcase(physical, self.pattern):
            return ()
        self._validate_info(physical, info)
        return (f"{physical}#gate", f"{physical}#up")

    def region_of(self, logical: str, infos: Mapping[str, TensorInfo]) -> tuple[str, Region] | None:
        if type(logical) is not str or "#" not in logical:
            return None
        physical, suffix = logical.rsplit("#", 1)
        if suffix not in ("gate", "up"):
            return None
        info = infos.get(physical)
        if info is None or not fnmatch.fnmatchcase(physical, self.pattern):
            return None
        half = self._validate_info(physical, info)
        ax0 = self._axis0_for(suffix, half)
        assert ax0 is not None
        return physical, Region((ax0, *_trailing_axes(info.shape)))

    def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
        if not fnmatch.fnmatchcase(physical, self.pattern):
            return ()
        half = self._validate_info(physical, info)
        target = _check_target_region(region, info, physical)
        if target.size == 0:
            return ()
        tail = _trailing_axes(info.shape)
        touched: list[str] = []
        for suffix in ("gate", "up"):
            ax0 = self._axis0_for(suffix, half)
            assert ax0 is not None
            if Region((ax0, *tail)).overlaps(target):
                touched.append(f"{physical}#{suffix}")
        return tuple(sorted(touched))


def gate_up_glu(
    pattern: str,
    *,
    order: GLUOrder = "gate_up",
) -> GateUpGLULayout:
    """Construct a fused GLU gate+up layout adapter exposing ``#gate`` and ``#up``."""
    return GateUpGLULayout(pattern=pattern, order=order)


@dataclass(frozen=True, slots=True)
class MoEExpertStackLayout:
    """Layout adapter for stacked MoE expert tensors along ``dim``.

    Exposes rank-preserving slices ``<physical>#expert0`` .. ``<physical>#expert{n_experts-1}``.
    """

    pattern: str
    n_experts: int
    dim: int = 0

    def __post_init__(self) -> None:
        _check_pattern(self.pattern, "moe_expert_stack")
        _check_pos_int(self.n_experts, "moe_expert_stack n_experts")
        _check_int(self.dim, "moe_expert_stack dim")

    def _validate_info(self, physical: str, info: TensorInfo) -> int:
        axis = _normalize_dim(self.dim, info.shape, physical, "moe_expert_stack")
        if info.shape[axis] != self.n_experts:
            raise DonorError(
                f"moe_expert_stack shape mismatch on {physical!r}: axis {axis} has size "
                f"{info.shape[axis]}, expected n_experts={self.n_experts}",
                code="donor.layout",
                path=physical,
            )
        return axis

    def _region_for_expert(self, info: TensorInfo, axis: int, expert_idx: int) -> Region:
        axes = tuple(
            Slice(expert_idx, expert_idx + 1, 1) if i == axis else Slice(0, d, 1)
            for i, d in enumerate(info.shape)
        )
        return Region(axes)

    def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
        if not fnmatch.fnmatchcase(physical, self.pattern):
            return ()
        self._validate_info(physical, info)
        return tuple(f"{physical}#expert{i}" for i in range(self.n_experts))

    def region_of(self, logical: str, infos: Mapping[str, TensorInfo]) -> tuple[str, Region] | None:
        if type(logical) is not str or "#" not in logical:
            return None
        physical, suffix = logical.rsplit("#", 1)
        if not suffix.startswith("expert"):
            return None
        idx = _parse_canonical_uint(suffix[6:])
        if idx is None or idx >= self.n_experts:
            return None
        info = infos.get(physical)
        if info is None or not fnmatch.fnmatchcase(physical, self.pattern):
            return None
        axis = self._validate_info(physical, info)
        return physical, self._region_for_expert(info, axis, idx)

    def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
        if not fnmatch.fnmatchcase(physical, self.pattern):
            return ()
        axis = self._validate_info(physical, info)
        target = _check_target_region(region, info, physical)
        if target.size == 0:
            return ()
        ax = target.axes[axis]
        indices = range(ax.start, ax.stop, ax.step) if isinstance(ax, Slice) else ax.values
        return tuple(sorted(f"{physical}#expert{i}" for i in indices))


def moe_expert_stack(
    pattern: str,
    n_experts: int,
    *,
    dim: int = 0,
) -> MoEExpertStackLayout:
    """Construct an MoE stacked-experts layout adapter exposing ``#expert0`` .. ``#expert{N-1}``."""
    return MoEExpertStackLayout(pattern=pattern, n_experts=n_experts, dim=dim)


@dataclass(frozen=True, slots=True)
class TiedLayout:
    """Layout metadata recording physical tie groups (from :meth:`Donor.aliases`).

    Groups sharing any member are merged into connected components so transitive ties
    (e.g. a shared-storage pair whose canonical member also matches a third tensor by equal
    content) report all partners symmetrically.
    """

    groups: tuple[tuple[str, ...], ...]
    _partners: Mapping[str, tuple[str, ...]] = field(repr=False, compare=False, hash=False)

    def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
        return ()

    def region_of(self, logical: str, infos: Mapping[str, TensorInfo]) -> tuple[str, Region] | None:
        return None

    def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
        _check_target_region(region, info, physical)
        return ()

    def tied_partners(self, physical: str) -> tuple[str, ...]:
        """Return sorted tied partners of ``physical`` (excluding ``physical`` itself)."""
        return self._partners.get(physical, ())


def tied(aliases: AliasReport) -> TiedLayout:
    """Construct a :class:`TiedLayout` from a :class:`~arah.donor.AliasReport`."""
    from arah.donor.handle import AliasReport

    if not isinstance(aliases, AliasReport):
        raise DonorError(
            f"tied() expects an AliasReport, got {type(aliases).__name__}",
            code="donor.layout",
        )

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for grp in aliases.groups:
        first = grp.members[0]
        parent.setdefault(first, first)
        for m in grp.members[1:]:
            parent.setdefault(m, m)
            union(first, m)

    buckets: dict[str, list[str]] = {}
    for name in sorted(parent):
        buckets.setdefault(find(name), []).append(name)

    groups = tuple(sorted(tuple(members) for members in buckets.values() if len(members) >= 2))
    partners: dict[str, tuple[str, ...]] = {}
    for members in groups:
        for i, m in enumerate(members):
            partners[m] = members[:i] + members[i + 1 :]
    return TiedLayout(groups=groups, _partners=MappingProxyType(partners))


@dataclass(frozen=True, slots=True)
class BlockScaledLayout:
    """Layout metadata describing per-group block quantization along ``dim``.

    An edit to any element at coordinate ``i`` along ``dim`` affects its entire scale group
    ``[g * group, min((g + 1) * group, dim_size))`` where ``g = i // group``.
    """

    pattern: str
    group: int
    dim: int = -1

    def __post_init__(self) -> None:
        _check_pattern(self.pattern, "block_scaled")
        _check_pos_int(self.group, "block_scaled group")
        _check_int(self.dim, "block_scaled dim")

    def validate_tensor(self, physical: str, info: TensorInfo) -> None:
        """Validate that ``dim`` is in range for ``info.shape`` when ``physical`` matches."""
        if fnmatch.fnmatchcase(physical, self.pattern):
            _normalize_dim(self.dim, info.shape, physical, "block_scaled")

    def logical_names(self, physical: str, info: TensorInfo) -> tuple[str, ...]:
        self.validate_tensor(physical, info)
        return ()

    def region_of(self, logical: str, infos: Mapping[str, TensorInfo]) -> tuple[str, Region] | None:
        return None

    def reach(self, physical: str, info: TensorInfo, region: Region | None) -> tuple[str, ...]:
        self.validate_tensor(physical, info)
        _check_target_region(region, info, physical)
        return ()

    def scale_groups(
        self, physical: str, info: TensorInfo, region: Region | None
    ) -> tuple[tuple[str, int, int], ...]:
        """Return sorted ``(physical, start, end)`` ranges for every scale group touched."""
        if not fnmatch.fnmatchcase(physical, self.pattern):
            return ()
        axis = _normalize_dim(self.dim, info.shape, physical, "block_scaled")
        target = _check_target_region(region, info, physical)
        if target.size == 0:
            return ()
        dim_size = info.shape[axis]
        g_size = self.group
        ax = target.axes[axis]
        if isinstance(ax, Index):
            group_ids = sorted({v // g_size for v in ax.values})
        else:
            first_g = ax.start // g_size
            last_g = ax.last // g_size
            if ax.step <= g_size:
                group_ids = list(range(first_g, last_g + 1))
            else:
                group_ids = sorted({(ax.start + k * ax.step) // g_size for k in range(ax.count)})
        return tuple((physical, g * g_size, min((g + 1) * g_size, dim_size)) for g in group_ids)


def block_scaled(
    pattern: str,
    group: int,
    *,
    dim: int = -1,
) -> BlockScaledLayout:
    """Construct a block-quantization scale-group layout adapter along ``dim``."""
    return BlockScaledLayout(pattern=pattern, group=group, dim=dim)


# --------------------------------------------------------------------------- reach()


def reach(donor: Donor, logical_or_physical: str, region: object = None) -> ReachSet:
    """Compute the full edit blast radius for ``logical_or_physical`` (optionally sliced by
    ``region``) on ``donor``.

    Returns a :class:`ReachSet` naming:

    * ``physical``: the physical tensor backing ``logical_or_physical``;
    * ``logical_touched``: every logical tensor name exposed by ``donor``'s layouts whose
      region overlaps the edited region;
    * ``tied_with``: every physical tensor tied to ``physical`` (from attached :func:`tied`
      layouts if any are present, otherwise computed from ``donor``'s shared storage and
      equal-content aliases);
    * ``scale_groups``: every ``(physical, start, end)`` quantization scale group touched by
      the edited region (from attached :func:`block_scaled` layouts).

    Raises :class:`~arah.errors.DonorError` (code ``donor.not_found``) with close-match
    suggestions if ``logical_or_physical`` is unknown.
    """
    from arah.donor.handle import Donor

    if not isinstance(donor, Donor):
        raise DonorError(
            f"reach() expects a Donor handle, got {type(donor).__name__}",
            code="donor.invalid",
        )

    physical, base_region = donor._resolve_name(logical_or_physical)
    phys_info = donor._tensors[physical]

    if base_region is None:
        phys_region: Region | None = (
            None if region is None else donor._resolve_region(region, phys_info.shape)
        )
    elif region is None:
        phys_region = base_region
    else:
        logical_shape = base_region.shape(phys_info.shape)
        user_region = donor._resolve_region(region, logical_shape)
        phys_region = compose_regions(base_region, user_region, phys_info.shape)

    logical_set: set[str] = set()
    scale_set: set[tuple[str, int, int]] = set()
    tied_specs: list[TiedLayout] = []

    for spec in donor.layouts:
        try:
            touched = spec.reach(physical, phys_info, phys_region)
        except ArahError:
            raise
        except Exception as exc:
            raise DonorError(
                f"LayoutSpec.reach({physical!r}) raised {type(exc).__name__}: {exc}",
                code="donor.layout",
                path=physical,
            ) from exc
        if not isinstance(touched, tuple) or any(type(x) is not str or not x for x in touched):
            raise DonorError(
                f"LayoutSpec.reach({physical!r}) must return a tuple of non-empty strings, "
                f"got {touched!r}",
                code="donor.layout",
                path=physical,
            )
        logical_set.update(touched)
        if isinstance(spec, TiedLayout):
            tied_specs.append(spec)
        if isinstance(spec, BlockScaledLayout):
            scale_set.update(spec.scale_groups(physical, phys_info, phys_region))

    if tied_specs:
        tied_set: set[str] = {physical}
        queue: deque[str] = deque([physical])
        while queue:
            cur = queue.popleft()
            for tspec in tied_specs:
                for partner in tspec.tied_partners(cur):
                    if partner not in tied_set:
                        tied_set.add(partner)
                        queue.append(partner)
        tied_set.intersection_update(donor._tensors)
        tied_set.discard(physical)
        tied_with = tuple(sorted(tied_set))
    else:
        tied_with = donor._tied_partners_of(physical)

    return ReachSet(
        physical=physical,
        logical_touched=tuple(sorted(logical_set)),
        tied_with=tied_with,
        scale_groups=tuple(sorted(scale_set)),
    )
