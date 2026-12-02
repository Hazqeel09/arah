"""Compositional multimodal DAG architecture specification and PyTorch builder (ARCH.1).

Defines immutable, content-addressed architecture graphs (:class:`ModalitySpec`,
:class:`BlockSpec`, :class:`ArchSpec`) supporting arbitrary multimodal DAGs (e.g., vision +
proprioception encoders feeding a fusion trunk and constraint head, or transformer encoder
stacks with MLA, SwiGLU, RMSNorm, and external retrieval-memory tracks).

Bridges directly to :func:`arah.tgt.schedule.minimum_live_buffer_schedule` via
:meth:`ArchSpec.to_dag_schedule` and builds executable PyTorch modules lazily via
:func:`build_module`.

Off-POSIX safe: zero eager ``torch``, ``arah.store``, or ``fcntl`` imports at module load time.
"""

from __future__ import annotations

import math
import numbers
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import ArchError, TargetError
from arah.tgt.profile import TargetProfile
from arah.tgt.schedule import DAGNode, DAGScheduleResult, minimum_live_buffer_schedule

if TYPE_CHECKING:
    import torch

__all__ = [
    "MODALITY_KINDS",
    "OP_KINDS",
    "ArchSpec",
    "BlockSpec",
    "DAGModule",
    "ModalityKind",
    "ModalitySpec",
    "OpKind",
    "build_module",
]

ModalityKind = Literal[
    "vision",
    "proprioception",
    "sequence",
    "latent",
    "memory",
    "generic",
]

OpKind = Literal[
    "linear",
    "mlp",
    "glu",
    "rmsnorm",
    "layernorm",
    "mha",
    "mla",
    "ridge_skip",
    "exact_branch",
    "pocs_circuit",
    "retrieval_memory",
    "ssm",
    "trmp",
    "concat",
    "add",
]

MODALITY_KINDS: tuple[ModalityKind, ...] = (
    "vision",
    "proprioception",
    "sequence",
    "latent",
    "memory",
    "generic",
)

OP_KINDS: tuple[OpKind, ...] = (
    "linear",
    "mlp",
    "glu",
    "rmsnorm",
    "layernorm",
    "mha",
    "mla",
    "ridge_skip",
    "exact_branch",
    "pocs_circuit",
    "retrieval_memory",
    "ssm",
    "trmp",
    "concat",
    "add",
)

_MODALITY_KIND_SET = frozenset(MODALITY_KINDS)
_OP_KIND_SET = frozenset(OP_KINDS)
_ACTIVATION_SET = frozenset({"gelu", "relu", "silu"})
_SSM_DISCRETIZATION_SET = frozenset({"zoh", "bilinear"})

_MODALITY_KEYS = frozenset({"name", "input_dim", "kind"})
_BLOCK_KEYS = frozenset({"node_id", "op_kind", "inputs", "in_dim", "out_dim", "config"})
_ARCH_KEYS = frozenset({"name", "modalities", "nodes", "output_node"})


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _pow2_scale(max_abs: float) -> float:
    """Return a normal power-of-2 scale for bit-exact mantissa rescaling without overflow."""
    if max_abs == 0.0:
        return 1.0
    _, exp = math.frexp(max_abs)
    clamped = max(-1022, min(1023, exp - 1))
    return math.ldexp(1.0, clamped)


def _req_nonempty_str(value: object, name: str, *, code: str = "arch.invalid") -> str:
    if type(value) is not str or not value.strip():
        raise ArchError(f"{name} must be a non-empty str, got {value!r}", code=code)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ArchError(
            f"{name} must be valid UTF-8 (no lone surrogates)",
            code=code,
        ) from exc
    return value


def _req_finite_float(value: object, name: str, *, code: str = "arch.invalid") -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(value, numbers.Real):
        raise ArchError(
            f"{name} must be a finite real number (not bool/complex), got {type(value).__name__}",
            code=code,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise ArchError(
            f"{name} overflows float64, got {value!r}",
            code="arch.overflow",
        ) from exc
    except (ValueError, TypeError) as exc:
        raise ArchError(f"{name} cannot be converted to float: {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise ArchError(f"{name} must be finite, got {value!r}", code=code)
    return _canonical_zero(out)


def _req_pos_float(value: object, name: str, *, code: str = "arch.invalid") -> float:
    x = _req_finite_float(value, name, code=code)
    if x <= 0.0:
        raise ArchError(f"{name} must be strictly > 0, got {x!r}", code=code)
    return x


def _req_nonneg_float(value: object, name: str, *, code: str = "arch.invalid") -> float:
    x = _req_finite_float(value, name, code=code)
    if x < 0.0:
        raise ArchError(f"{name} must be >= 0, got {x!r}", code=code)
    return x


def _req_open_unit_float(value: object, name: str, *, code: str = "arch.invalid") -> float:
    x = _req_finite_float(value, name, code=code)
    if not (0.0 < x < 1.0):
        raise ArchError(f"{name} must be strictly in (0, 1), got {x!r}", code=code)
    return x


def _req_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    check_float64: bool = True,
    code: str = "arch.invalid",
) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise ArchError(
            f"{name} must be an int (not bool), got {type(value).__name__}",
            code=code,
        )
    n = int(value)
    try:
        str(n)
    except ValueError as exc:
        raise ArchError(f"{name} exceeds integer digit limit", code="arch.overflow") from exc
    if check_float64:
        try:
            f = float(n)
        except OverflowError as exc:
            raise ArchError(
                f"{name} overflows float64, got {value!r}",
                code="arch.overflow",
            ) from exc
        if not math.isfinite(f):
            raise ArchError(f"{name} overflows float64, got {value!r}", code="arch.overflow")
    if min_value is not None and n < min_value:
        raise ArchError(f"{name} must be >= {min_value}, got {n}", code=code)
    if max_value is not None and n > max_value:
        raise ArchError(f"{name} must be <= {max_value}, got {n}", code=code)
    return n


def _req_bool(value: object, name: str, *, code: str = "arch.invalid") -> bool:
    if type(value) is not bool:
        raise ArchError(f"{name} must be a bool, got {type(value).__name__}", code=code)
    return value


def _freeze_json_value(
    value: object,
    name: str,
    *,
    code: str = "arch.invalid",
    _seen: frozenset[int] = frozenset(),
) -> Any:
    """Validate and deep-freeze a JSON-compatible value into immutable containers."""
    if value is None:
        return None
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return _req_int(value, name, check_float64=False, code=code)
    if isinstance(value, float | np.floating):
        return _req_finite_float(value, name, code=code)
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ArchError(
                f"{name} contains lone UTF-16 surrogate code points",
                code=code,
            ) from exc
        return value
    if isinstance(value, Mapping):
        oid = id(value)
        if oid in _seen:
            raise ArchError(f"{name} contains a cyclic mapping", code=code)
        nxt = _seen | {oid}
        frozen: dict[str, Any] = {}
        for k, v in value.items():
            if type(k) is not str:
                raise ArchError(
                    f"{name} keys must be str, got {type(k).__name__}",
                    code=code,
                )
            try:
                k.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ArchError(
                    f"{name} key contains lone UTF-16 surrogate code points",
                    code=code,
                ) from exc
            if k == "$f":
                raise ArchError(
                    f"{name} uses reserved canonical-JSON key '$f'",
                    code=code,
                )
            frozen[k] = _freeze_json_value(v, f"{name}[{k!r}]", code=code, _seen=nxt)
        return MappingProxyType(frozen)
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        oid = id(value)
        if oid in _seen:
            raise ArchError(f"{name} contains a cyclic sequence", code=code)
        nxt = _seen | {oid}
        return tuple(
            _freeze_json_value(v, f"{name}[{i}]", code=code, _seen=nxt) for i, v in enumerate(value)
        )
    raise ArchError(
        f"{name} contains unsupported type {type(value).__name__} for JSON serialization",
        code=code,
    )


def _thaw_json_value(value: Any) -> Any:
    """Convert frozen MappingProxyType / tuples back into plain dicts / lists for JSON."""
    if isinstance(value, Mapping):
        return {k: _thaw_json_value(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_thaw_json_value(v) for v in value]
    return value


# --------------------------------------------------------------------------- Specs


@dataclass(frozen=True)
class ModalitySpec:
    """Input modality declaration for a compositional multimodal DAG."""

    name: str
    input_dim: int
    kind: ModalityKind = "generic"

    def __post_init__(self) -> None:
        mname = _req_nonempty_str(self.name, "ModalitySpec.name")
        dim = _req_int(self.input_dim, "ModalitySpec.input_dim", min_value=1)
        if type(self.kind) is not str or self.kind not in _MODALITY_KIND_SET:
            raise ArchError(
                f"ModalitySpec.kind must be one of {list(MODALITY_KINDS)}, got {self.kind!r}",
                code="arch.invalid",
            )
        object.__setattr__(self, "name", mname)
        object.__setattr__(self, "input_dim", dim)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "input_dim": self.input_dim,
            "kind": self.kind,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ModalitySpec:
        if not isinstance(data, Mapping) or set(data) != _MODALITY_KEYS:
            raise ArchError(
                f"ModalitySpec JSON must have exact keys {sorted(_MODALITY_KEYS)}",
                code="arch.invalid",
            )
        return cls(
            name=data["name"],
            input_dim=data["input_dim"],
            kind=data["kind"],
        )


def _validate_block_config(
    op_kind: OpKind,
    in_dim: int,
    out_dim: int,
    inputs: tuple[str, ...],
    raw_cfg: Mapping[str, Any],
    node_id: str,
) -> Mapping[str, Any]:
    """Validate and normalize op-specific config, returning a deep-frozen mapping."""
    cfg = dict(raw_cfg)
    prefix = f"BlockSpec({node_id!r})"

    if op_kind == "linear":
        if len(inputs) != 1:
            raise ArchError(
                f"{prefix} op 'linear' requires exactly 1 input, got {len(inputs)}",
                code="arch.invalid",
            )
        bias = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")
        cfg["bias"] = bias

    elif op_kind == "mlp":
        if len(inputs) != 1:
            raise ArchError(
                f"{prefix} op 'mlp' requires exactly 1 input, got {len(inputs)}",
                code="arch.invalid",
            )
        hidden_dim = _req_int(
            cfg.get("hidden_dim", 4 * in_dim),
            f"{prefix}.config['hidden_dim']",
            min_value=1,
        )
        act = cfg.get("activation", "gelu")
        if type(act) is not str or act not in _ACTIVATION_SET:
            raise ArchError(
                f"{prefix}.config['activation'] must be one of {sorted(_ACTIVATION_SET)}, "
                f"got {act!r}",
                code="arch.invalid",
            )
        bias = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")
        cfg["hidden_dim"] = hidden_dim
        cfg["activation"] = act
        cfg["bias"] = bias

    elif op_kind == "glu":
        if len(inputs) != 1:
            raise ArchError(
                f"{prefix} op 'glu' requires exactly 1 input, got {len(inputs)}",
                code="arch.invalid",
            )
        default_h = max(1, (8 * in_dim) // 3)
        hidden_dim = _req_int(
            cfg.get("hidden_dim", default_h),
            f"{prefix}.config['hidden_dim']",
            min_value=1,
        )
        act = cfg.get("activation", "silu")
        if type(act) is not str or act not in _ACTIVATION_SET:
            raise ArchError(
                f"{prefix}.config['activation'] must be one of {sorted(_ACTIVATION_SET)}, "
                f"got {act!r}",
                code="arch.invalid",
            )
        bias = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")
        cfg["hidden_dim"] = hidden_dim
        cfg["activation"] = act
        cfg["bias"] = bias

    elif op_kind == "rmsnorm":
        if len(inputs) != 1:
            raise ArchError(
                f"{prefix} op 'rmsnorm' requires exactly 1 input, got {len(inputs)}",
                code="arch.invalid",
            )
        if in_dim != out_dim:
            raise ArchError(
                f"{prefix} op 'rmsnorm' requires in_dim == out_dim ({in_dim} != {out_dim})",
                code="arch.dim_mismatch",
            )
        cfg["eps"] = _req_pos_float(cfg.get("eps", 1e-6), f"{prefix}.config['eps']")

    elif op_kind == "layernorm":
        if len(inputs) != 1:
            raise ArchError(
                f"{prefix} op 'layernorm' requires exactly 1 input, got {len(inputs)}",
                code="arch.invalid",
            )
        if in_dim != out_dim:
            raise ArchError(
                f"{prefix} op 'layernorm' requires in_dim == out_dim ({in_dim} != {out_dim})",
                code="arch.dim_mismatch",
            )
        cfg["eps"] = _req_pos_float(cfg.get("eps", 1e-5), f"{prefix}.config['eps']")
        cfg["bias"] = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")

    elif op_kind == "mha":
        if len(inputs) not in (1, 2):
            raise ArchError(
                f"{prefix} op 'mha' requires 1 or 2 inputs, got {len(inputs)}",
                code="arch.invalid",
            )
        n_heads = _req_int(cfg.get("n_heads", 4), f"{prefix}.config['n_heads']", min_value=1)
        if in_dim % n_heads != 0:
            raise ArchError(
                f"{prefix} op 'mha' requires in_dim ({in_dim}) divisible by n_heads ({n_heads})",
                code="arch.dim_mismatch",
            )
        kv_dim = _req_int(cfg.get("kv_dim", in_dim), f"{prefix}.config['kv_dim']", min_value=1)
        bias = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")
        cfg["n_heads"] = n_heads
        cfg["kv_dim"] = kv_dim
        cfg["bias"] = bias

    elif op_kind == "mla":
        if len(inputs) not in (1, 2):
            raise ArchError(
                f"{prefix} op 'mla' requires 1 or 2 inputs, got {len(inputs)}",
                code="arch.invalid",
            )
        n_heads = _req_int(cfg.get("n_heads", 4), f"{prefix}.config['n_heads']", min_value=1)
        if in_dim % n_heads != 0:
            raise ArchError(
                f"{prefix} op 'mla' requires in_dim ({in_dim}) divisible by n_heads ({n_heads})",
                code="arch.dim_mismatch",
            )
        default_dc = max(1, in_dim // 4)
        latent_dim_dc = _req_int(
            cfg.get("latent_dim_dc", default_dc),
            f"{prefix}.config['latent_dim_dc']",
            min_value=1,
        )
        kv_dim = _req_int(cfg.get("kv_dim", in_dim), f"{prefix}.config['kv_dim']", min_value=1)
        bias = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")
        cfg["n_heads"] = n_heads
        cfg["latent_dim_dc"] = latent_dim_dc
        cfg["kv_dim"] = kv_dim
        cfg["bias"] = bias

    elif op_kind == "ridge_skip":
        if len(inputs) != 1:
            raise ArchError(
                f"{prefix} op 'ridge_skip' requires exactly 1 input, got {len(inputs)}",
                code="arch.invalid",
            )
        if in_dim != out_dim:
            raise ArchError(
                f"{prefix} op 'ridge_skip' requires in_dim == out_dim ({in_dim} != {out_dim})",
                code="arch.dim_mismatch",
            )
        cfg["hidden_dim"] = _req_int(
            cfg.get("hidden_dim", in_dim),
            f"{prefix}.config['hidden_dim']",
            min_value=1,
        )
        cfg["bias"] = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")

    elif op_kind == "exact_branch":
        if len(inputs) != 1:
            raise ArchError(
                f"{prefix} op 'exact_branch' requires exactly 1 input, got {len(inputs)}",
                code="arch.invalid",
            )
        if in_dim != out_dim:
            raise ArchError(
                f"{prefix} op 'exact_branch' requires in_dim == out_dim ({in_dim} != {out_dim})",
                code="arch.dim_mismatch",
            )
        cfg["hidden_dim"] = _req_int(
            cfg.get("hidden_dim", in_dim),
            f"{prefix}.config['hidden_dim']",
            min_value=1,
        )
        cfg["gate_init"] = _req_finite_float(
            cfg.get("gate_init", 0.0),
            f"{prefix}.config['gate_init']",
        )
        cfg["bias"] = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")

    elif op_kind == "pocs_circuit":
        if len(inputs) != 1:
            raise ArchError(
                f"{prefix} op 'pocs_circuit' requires exactly 1 input, got {len(inputs)}",
                code="arch.invalid",
            )
        if in_dim != out_dim:
            raise ArchError(
                f"{prefix} op 'pocs_circuit' requires in_dim == out_dim ({in_dim} != {out_dim})",
                code="arch.dim_mismatch",
            )
        cfg["n_iters"] = _req_int(cfg.get("n_iters", 6), f"{prefix}.config['n_iters']", min_value=1)
        box_low = cfg.get("box_low")
        box_high = cfg.get("box_high")
        norm_radius = cfg.get("norm_radius")
        if box_low is not None:
            box_low = _req_finite_float(box_low, f"{prefix}.config['box_low']")
        if box_high is not None:
            box_high = _req_finite_float(box_high, f"{prefix}.config['box_high']")
        if box_low is not None and box_high is not None and box_low > box_high:
            raise ArchError(
                f"{prefix}.config box_low ({box_low}) must be <= box_high ({box_high})",
                code="arch.invalid",
            )
        if norm_radius is not None:
            norm_radius = _req_pos_float(norm_radius, f"{prefix}.config['norm_radius']")
        cfg["box_low"] = box_low
        cfg["box_high"] = box_high
        cfg["norm_radius"] = norm_radius

    elif op_kind == "retrieval_memory":
        if len(inputs) not in (1, 2):
            raise ArchError(
                f"{prefix} op 'retrieval_memory' requires 1 or 2 inputs, got {len(inputs)}",
                code="arch.invalid",
            )
        n_heads = _req_int(cfg.get("n_heads", 4), f"{prefix}.config['n_heads']", min_value=1)
        if in_dim % n_heads != 0:
            raise ArchError(
                f"{prefix} op 'retrieval_memory' requires in_dim ({in_dim}) divisible by "
                f"n_heads ({n_heads})",
                code="arch.dim_mismatch",
            )
        memory_dim = _req_int(
            cfg.get("memory_dim", in_dim),
            f"{prefix}.config['memory_dim']",
            min_value=1,
        )
        memory_slots = _req_int(
            cfg.get("memory_slots", 16),
            f"{prefix}.config['memory_slots']",
            min_value=1,
        )
        residual = _req_bool(cfg.get("residual", in_dim == out_dim), f"{prefix}.config['residual']")
        if residual and in_dim != out_dim:
            raise ArchError(
                f"{prefix} op 'retrieval_memory' with residual=True requires in_dim == out_dim",
                code="arch.dim_mismatch",
            )
        bias = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")
        cfg["n_heads"] = n_heads
        cfg["memory_dim"] = memory_dim
        cfg["memory_slots"] = memory_slots
        cfg["residual"] = residual
        cfg["bias"] = bias

    elif op_kind == "ssm":
        if len(inputs) != 1:
            raise ArchError(
                f"{prefix} op 'ssm' requires exactly 1 input, got {len(inputs)}",
                code="arch.invalid",
            )
        state_dim = _req_int(
            cfg.get("state_dim", in_dim),
            f"{prefix}.config['state_dim']",
            min_value=1,
        )
        dt = _req_pos_float(cfg.get("dt", 0.1), f"{prefix}.config['dt']")
        disc = cfg.get("discretization", "zoh")
        if type(disc) is not str or disc not in _SSM_DISCRETIZATION_SET:
            raise ArchError(
                f"{prefix}.config['discretization'] must be one of "
                f"{sorted(_SSM_DISCRETIZATION_SET)}, got {disc!r}",
                code="arch.invalid",
            )
        bias = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")
        cfg["state_dim"] = state_dim
        cfg["dt"] = dt
        cfg["discretization"] = disc
        cfg["bias"] = bias

    elif op_kind == "trmp":
        if len(inputs) != 1:
            raise ArchError(
                f"{prefix} op 'trmp' requires exactly 1 input, got {len(inputs)}",
                code="arch.invalid",
            )
        if in_dim != out_dim:
            raise ArchError(
                f"{prefix} op 'trmp' requires in_dim == out_dim ({in_dim} != {out_dim})",
                code="arch.dim_mismatch",
            )
        hidden_dim = _req_int(
            cfg.get("hidden_dim", in_dim),
            f"{prefix}.config['hidden_dim']",
            min_value=1,
        )
        max_steps = _req_int(
            cfg.get("max_steps", 4),
            f"{prefix}.config['max_steps']",
            min_value=1,
        )
        halt_eps = _req_open_unit_float(
            cfg.get("halt_eps", 1e-2),
            f"{prefix}.config['halt_eps']",
        )
        bias = _req_bool(cfg.get("bias", True), f"{prefix}.config['bias']")
        cfg["hidden_dim"] = hidden_dim
        cfg["max_steps"] = max_steps
        cfg["halt_eps"] = halt_eps
        cfg["bias"] = bias

    elif op_kind == "concat":
        if len(inputs) < 2:
            raise ArchError(
                f"{prefix} op 'concat' requires at least 2 inputs, got {len(inputs)}",
                code="arch.invalid",
            )
        if in_dim != out_dim:
            raise ArchError(
                f"{prefix} op 'concat' requires in_dim == out_dim ({in_dim} != {out_dim})",
                code="arch.dim_mismatch",
            )

    elif op_kind == "add":
        if len(inputs) < 2:
            raise ArchError(
                f"{prefix} op 'add' requires at least 2 inputs, got {len(inputs)}",
                code="arch.invalid",
            )
        if in_dim != out_dim:
            raise ArchError(
                f"{prefix} op 'add' requires in_dim == out_dim ({in_dim} != {out_dim})",
                code="arch.dim_mismatch",
            )

    frozen: Mapping[str, Any] = _freeze_json_value(cfg, f"{prefix}.config")
    return frozen


@dataclass(frozen=True)
class BlockSpec:
    """Single typed computation block within an :class:`ArchSpec` DAG."""

    node_id: str
    op_kind: OpKind
    inputs: tuple[str, ...]
    in_dim: int
    out_dim: int
    config: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        nid = _req_nonempty_str(self.node_id, "BlockSpec.node_id")
        if type(self.op_kind) is not str or self.op_kind not in _OP_KIND_SET:
            raise ArchError(
                f"BlockSpec.op_kind must be one of {list(OP_KINDS)}, got {self.op_kind!r}",
                code="arch.invalid",
            )
        if isinstance(self.inputs, str | bytes) or not isinstance(self.inputs, Sequence):
            raise ArchError(
                f"BlockSpec({nid!r}).inputs must be a non-empty sequence of str",
                code="arch.invalid",
            )
        if len(self.inputs) == 0:
            raise ArchError(
                f"BlockSpec({nid!r}).inputs must not be empty",
                code="arch.invalid",
            )
        inps = tuple(
            _req_nonempty_str(inp, f"BlockSpec({nid!r}).inputs[{i}]")
            for i, inp in enumerate(self.inputs)
        )
        d_in = _req_int(self.in_dim, f"BlockSpec({nid!r}).in_dim", min_value=1)
        d_out = _req_int(self.out_dim, f"BlockSpec({nid!r}).out_dim", min_value=1)
        if not isinstance(self.config, Mapping):
            raise ArchError(
                f"BlockSpec({nid!r}).config must be a mapping, got {type(self.config).__name__}",
                code="arch.invalid",
            )
        frozen_cfg = _validate_block_config(self.op_kind, d_in, d_out, inps, self.config, nid)

        object.__setattr__(self, "node_id", nid)
        object.__setattr__(self, "inputs", inps)
        object.__setattr__(self, "in_dim", d_in)
        object.__setattr__(self, "out_dim", d_out)
        object.__setattr__(self, "config", frozen_cfg)

    def param_count(self) -> int:
        """Exact analytical parameter count matching the built PyTorch module."""
        d_in = self.in_dim
        d_out = self.out_dim
        cfg = self.config
        op = self.op_kind

        if op == "linear":
            bias = bool(cfg["bias"])
            return d_in * d_out + (d_out if bias else 0)
        if op == "mlp":
            h = int(cfg["hidden_dim"])
            bias = bool(cfg["bias"])
            return d_in * h + h * d_out + ((h + d_out) if bias else 0)
        if op == "glu":
            h = int(cfg["hidden_dim"])
            bias = bool(cfg["bias"])
            return 2 * d_in * h + h * d_out + ((2 * h + d_out) if bias else 0)
        if op == "rmsnorm":
            return d_out
        if op == "layernorm":
            bias = bool(cfg["bias"])
            return d_out + (d_out if bias else 0)
        if op == "mha":
            kv_dim = int(cfg["kv_dim"])
            bias = bool(cfg["bias"])
            q_p = d_in * d_in + (d_in if bias else 0)
            k_p = kv_dim * d_in + (d_in if bias else 0)
            v_p = kv_dim * d_in + (d_in if bias else 0)
            o_p = d_in * d_out + (d_out if bias else 0)
            return q_p + k_p + v_p + o_p
        if op == "mla":
            kv_dim = int(cfg["kv_dim"])
            d_c = int(cfg["latent_dim_dc"])
            bias = bool(cfg["bias"])
            q_p = d_in * d_in + (d_in if bias else 0)
            dkv_p = kv_dim * d_c + (d_c if bias else 0)
            uk_p = d_c * d_in + (d_in if bias else 0)
            uv_p = d_c * d_in + (d_in if bias else 0)
            o_p = d_in * d_out + (d_out if bias else 0)
            return q_p + dkv_p + uk_p + uv_p + o_p
        if op == "ridge_skip":
            h = int(cfg["hidden_dim"])
            bias = bool(cfg["bias"])
            return d_in * h + h * d_out + ((h + d_out) if bias else 0)
        if op == "exact_branch":
            h = int(cfg["hidden_dim"])
            bias = bool(cfg["bias"])
            return d_in * h + h * d_out + ((h + d_out) if bias else 0) + 1
        if op == "pocs_circuit":
            return 0
        if op == "retrieval_memory":
            mem_dim = int(cfg["memory_dim"])
            bias = bool(cfg["bias"])
            q_p = d_in * d_in + (d_in if bias else 0)
            k_p = mem_dim * d_in + (d_in if bias else 0)
            v_p = mem_dim * d_in + (d_in if bias else 0)
            o_p = d_in * d_out + (d_out if bias else 0)
            return q_p + k_p + v_p + o_p
        if op == "ssm":
            state_dim = int(cfg["state_dim"])
            bias = bool(cfg["bias"])
            return state_dim + d_in * state_dim + state_dim * d_out + (d_out if bias else 0)
        if op == "trmp":
            h = int(cfg["hidden_dim"])
            bias = bool(cfg["bias"])
            return 3 * d_in * h + d_in + ((2 * h + d_in + 1) if bias else 0)
        # concat, add
        return 0

    def to_json(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "op_kind": self.op_kind,
            "inputs": list(self.inputs),
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "config": _thaw_json_value(self.config),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> BlockSpec:
        if not isinstance(data, Mapping) or set(data) != _BLOCK_KEYS:
            raise ArchError(
                f"BlockSpec JSON must have exact keys {sorted(_BLOCK_KEYS)}",
                code="arch.invalid",
            )
        raw_inputs = data["inputs"]
        if not isinstance(raw_inputs, list):
            raise ArchError("BlockSpec.inputs must be a list", code="arch.invalid")
        raw_cfg = data["config"]
        if not isinstance(raw_cfg, Mapping):
            raise ArchError("BlockSpec.config must be a mapping", code="arch.invalid")
        return cls(
            node_id=data["node_id"],
            op_kind=data["op_kind"],
            inputs=tuple(raw_inputs),
            in_dim=data["in_dim"],
            out_dim=data["out_dim"],
            config=raw_cfg,
        )


@dataclass(frozen=True)
class ArchSpec:
    """Immutable, validated, content-addressed multimodal architecture DAG."""

    name: str
    modalities: tuple[ModalitySpec, ...]
    nodes: tuple[BlockSpec, ...]
    output_node: str
    topological_order: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        arch_name = _req_nonempty_str(self.name, "ArchSpec.name")
        if isinstance(self.modalities, str | bytes) or not isinstance(self.modalities, Sequence):
            raise ArchError(
                "ArchSpec.modalities must be a non-empty sequence of ModalitySpec",
                code="arch.invalid",
            )
        mods = tuple(self.modalities)
        if not mods:
            raise ArchError("ArchSpec.modalities must not be empty", code="arch.invalid")
        for i, m in enumerate(mods):
            if not isinstance(m, ModalitySpec):
                raise ArchError(
                    f"ArchSpec.modalities[{i}] must be a ModalitySpec, got {type(m).__name__}",
                    code="arch.invalid",
                )

        if isinstance(self.nodes, str | bytes) or not isinstance(self.nodes, Sequence):
            raise ArchError(
                "ArchSpec.nodes must be a non-empty sequence of BlockSpec",
                code="arch.invalid",
            )
        node_tuple = tuple(self.nodes)
        if not node_tuple:
            raise ArchError("ArchSpec.nodes must not be empty", code="arch.invalid")
        for i, n in enumerate(node_tuple):
            if not isinstance(n, BlockSpec):
                raise ArchError(
                    f"ArchSpec.nodes[{i}] must be a BlockSpec, got {type(n).__name__}",
                    code="arch.invalid",
                )

        out_id = _req_nonempty_str(self.output_node, "ArchSpec.output_node")

        # Unique modality names and node IDs
        dim_of: dict[str, int] = {}
        mod_names: set[str] = set()
        for m in mods:
            if m.name in mod_names:
                raise ArchError(
                    f"duplicate modality name {m.name!r}",
                    code="arch.duplicate_node",
                )
            mod_names.add(m.name)
            dim_of[m.name] = m.input_dim

        node_by_id: dict[str, BlockSpec] = {}
        node_index: dict[str, int] = {}
        for idx, n in enumerate(node_tuple):
            if n.node_id in mod_names:
                raise ArchError(
                    f"node_id {n.node_id!r} collides with modality name",
                    code="arch.duplicate_node",
                )
            if n.node_id in node_by_id:
                raise ArchError(
                    f"duplicate node_id {n.node_id!r}",
                    code="arch.duplicate_node",
                )
            node_by_id[n.node_id] = n
            node_index[n.node_id] = idx
            dim_of[n.node_id] = n.out_dim

        if out_id not in node_by_id:
            raise ArchError(
                f"output_node {out_id!r} does not reference any node in ArchSpec.nodes",
                code="arch.missing_output",
            )

        # Validate inputs exist, dimension compatibility, and build dependency graph
        n_nodes = len(node_tuple)
        in_deg = [0] * n_nodes
        children: list[list[int]] = [[] for _ in range(n_nodes)]

        for idx, node in enumerate(node_tuple):
            src_dims: list[int] = []
            seen_dep_nodes: set[int] = set()
            for inp_name in node.inputs:
                if inp_name not in dim_of:
                    raise ArchError(
                        f"node {node.node_id!r} references missing input {inp_name!r}",
                        code="arch.missing_input",
                    )
                src_dims.append(dim_of[inp_name])
                if inp_name in node_index:
                    dep_idx = node_index[inp_name]
                    if dep_idx == idx:
                        raise ArchError(
                            f"self-loop cycle detected on node {node.node_id!r}",
                            code="arch.cycle",
                        )
                    if dep_idx not in seen_dep_nodes:
                        seen_dep_nodes.add(dep_idx)
                        children[dep_idx].append(idx)
                        in_deg[idx] += 1

            # Edge dimension validation
            op = node.op_kind
            if op == "concat":
                total_in = sum(src_dims)
                if total_in != node.in_dim:
                    raise ArchError(
                        f"concat node {node.node_id!r} expects in_dim={node.in_dim}, "
                        f"got sum(input_dims)={total_in}",
                        code="arch.dim_mismatch",
                    )
            elif op == "add":
                for inp_name, d in zip(node.inputs, src_dims, strict=True):
                    if d != node.in_dim:
                        raise ArchError(
                            f"add node {node.node_id!r} expects input {inp_name!r} dim "
                            f"{node.in_dim}, got {d}",
                            code="arch.dim_mismatch",
                        )
            elif op in ("mha", "mla"):
                if src_dims[0] != node.in_dim:
                    raise ArchError(
                        f"{op} node {node.node_id!r} expects query dim {node.in_dim}, "
                        f"got {src_dims[0]}",
                        code="arch.dim_mismatch",
                    )
                expected_kv = int(node.config["kv_dim"])
                actual_kv = src_dims[1] if len(src_dims) == 2 else src_dims[0]
                if actual_kv != expected_kv:
                    raise ArchError(
                        f"{op} node {node.node_id!r} expects kv_dim {expected_kv}, got {actual_kv}",
                        code="arch.dim_mismatch",
                    )
            elif op == "retrieval_memory":
                if src_dims[0] != node.in_dim:
                    raise ArchError(
                        f"retrieval_memory node {node.node_id!r} expects query dim {node.in_dim}, "
                        f"got {src_dims[0]}",
                        code="arch.dim_mismatch",
                    )
                if len(src_dims) == 2:
                    expected_mem = int(node.config["memory_dim"])
                    if src_dims[1] != expected_mem:
                        raise ArchError(
                            f"retrieval_memory node {node.node_id!r} expects memory_dim "
                            f"{expected_mem}, got {src_dims[1]}",
                            code="arch.dim_mismatch",
                        )
            else:
                if src_dims[0] != node.in_dim:
                    raise ArchError(
                        f"node {node.node_id!r} ({op}) expects in_dim={node.in_dim}, "
                        f"got {src_dims[0]} from {node.inputs[0]!r}",
                        code="arch.dim_mismatch",
                    )

        # Kahn's topological sort for cycle detection
        queue: deque[int] = deque(i for i in range(n_nodes) if in_deg[i] == 0)
        topo: list[str] = []
        while queue:
            u = queue.popleft()
            topo.append(node_tuple[u].node_id)
            for ch in children[u]:
                in_deg[ch] -= 1
                if in_deg[ch] == 0:
                    queue.append(ch)
        if len(topo) != n_nodes:
            raise ArchError(
                f"architecture DAG {arch_name!r} contains a directed cycle",
                code="arch.cycle",
            )

        object.__setattr__(self, "name", arch_name)
        object.__setattr__(self, "modalities", mods)
        object.__setattr__(self, "nodes", node_tuple)
        object.__setattr__(self, "output_node", out_id)
        object.__setattr__(self, "topological_order", tuple(topo))

    @property
    def digest(self) -> str:
        """Content-addressed SHA-256 hex digest of this architecture specification."""
        return canonical_digest(self.to_json())

    def node_map(self) -> Mapping[str, BlockSpec]:
        """Read-only mapping from ``node_id`` to :class:`BlockSpec`."""
        return MappingProxyType({n.node_id: n for n in self.nodes})

    def modality_map(self) -> Mapping[str, ModalitySpec]:
        """Read-only mapping from modality ``name`` to :class:`ModalitySpec`."""
        return MappingProxyType({m.name: m for m in self.modalities})

    def total_params(self) -> int:
        """Total analytical parameter count across all nodes in the DAG."""
        return sum(n.param_count() for n in self.nodes)

    def param_breakdown(self) -> dict[str, int]:
        """Per-node analytical parameter counts."""
        return {n.node_id: n.param_count() for n in self.nodes}

    def to_dag_schedule(
        self,
        target: TargetProfile | None = None,
        *,
        batch_size: int = 1,
        seq_len: int = 1,
        bytes_per_elem: int = 4,
        vram_budget_bytes: int | None = None,
        exact_threshold: int = 18,
    ) -> DAGScheduleResult:
        """Compute optimal live-buffer schedule via ``minimum_live_buffer_schedule``."""
        bs = _req_int(batch_size, "batch_size", min_value=1)
        sl = _req_int(seq_len, "seq_len", min_value=1)
        bpe = _req_int(bytes_per_elem, "bytes_per_elem", min_value=1)
        if target is not None and not isinstance(target, TargetProfile):
            raise ArchError(
                f"target must be a TargetProfile or None, got {type(target).__name__}",
                code="arch.invalid",
            )
        if vram_budget_bytes is not None:
            vram_budget_bytes = _req_int(vram_budget_bytes, "vram_budget_bytes", min_value=0)
        threshold = _req_int(exact_threshold, "exact_threshold", min_value=0)

        scale = bs * sl * bpe
        seed_inputs = {m.name: m.input_dim * scale for m in self.modalities}
        try:
            dag_nodes = tuple(
                DAGNode(
                    node_id=n.node_id,
                    inputs=n.inputs,
                    output_bytes=n.out_dim * scale,
                )
                for n in self.nodes
            )
            return minimum_live_buffer_schedule(
                dag_nodes,
                seed_inputs=seed_inputs,
                keep_outputs=(self.output_node,),
                vram_budget_bytes=vram_budget_bytes,
                target=target,
                exact_threshold=threshold,
            )
        except TargetError as exc:
            raise ArchError(str(exc), code="arch.schedule_failed") from exc

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "modalities": [m.to_json() for m in self.modalities],
            "nodes": [n.to_json() for n in self.nodes],
            "output_node": self.output_node,
        }

    def canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ArchSpec:
        if not isinstance(data, Mapping) or set(data) != _ARCH_KEYS:
            raise ArchError(
                f"ArchSpec JSON must have exact keys {sorted(_ARCH_KEYS)}",
                code="arch.invalid",
            )
        raw_mods = data["modalities"]
        raw_nodes = data["nodes"]
        if not isinstance(raw_mods, list) or not isinstance(raw_nodes, list):
            raise ArchError(
                "ArchSpec.modalities and ArchSpec.nodes must be lists",
                code="arch.invalid",
            )
        return cls(
            name=data["name"],
            modalities=tuple(ModalitySpec.from_json(m) for m in raw_mods),
            nodes=tuple(BlockSpec.from_json(n) for n in raw_nodes),
            output_node=data["output_node"],
        )


# --------------------------------------------------------------------------- PyTorch DAG Builder


def _make_activation(name: str, torch_mod: Any) -> Any:
    if name == "gelu":
        return torch_mod.nn.GELU()
    if name == "relu":
        return torch_mod.nn.ReLU()
    if name == "silu":
        return torch_mod.nn.SiLU()
    raise ArchError(f"unsupported activation {name!r}", code="arch.invalid")


def _init_linear(
    linear: Any,
    *,
    gen: Any,
    torch_mod: Any,
    zero: bool = False,
) -> None:
    with torch_mod.no_grad():
        if zero:
            linear.weight.zero_()
            if linear.bias is not None:
                linear.bias.zero_()
        else:
            scale = 1.0 / math.sqrt(max(1, int(linear.in_features)))
            w = (
                torch_mod.randn(
                    linear.weight.shape,
                    generator=gen,
                    dtype=torch_mod.float32,
                )
                * scale
            )
            linear.weight.copy_(w.to(dtype=linear.weight.dtype))
            if linear.bias is not None:
                linear.bias.zero_()


def _build_torch_block(
    block: BlockSpec,
    *,
    gen: Any,
    dtype: Any,
    torch_mod: Any,
) -> Any:
    """Construct an executable PyTorch module for a single :class:`BlockSpec`."""
    import torch

    nn = torch.nn
    op = block.op_kind
    d_in = block.in_dim
    d_out = block.out_dim
    cfg = block.config

    if op == "linear":
        lin = nn.Linear(d_in, d_out, bias=bool(cfg["bias"]), dtype=dtype)
        _init_linear(lin, gen=gen, torch_mod=torch)
        return lin

    if op == "mlp":
        h = int(cfg["hidden_dim"])
        bias = bool(cfg["bias"])
        act_name = str(cfg["activation"])

        class _MLPBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(d_in, h, bias=bias, dtype=dtype)
                self.act = _make_activation(act_name, torch)
                self.fc2 = nn.Linear(h, d_out, bias=bias, dtype=dtype)
                _init_linear(self.fc1, gen=gen, torch_mod=torch)
                _init_linear(self.fc2, gen=gen, torch_mod=torch)

            def forward(self, x: Any) -> Any:
                return self.fc2(self.act(self.fc1(x)))

        return _MLPBlock()

    if op == "glu":
        h = int(cfg["hidden_dim"])
        bias = bool(cfg["bias"])
        act_name = str(cfg["activation"])

        class _GLUBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w_gate = nn.Linear(d_in, h, bias=bias, dtype=dtype)
                self.w_up = nn.Linear(d_in, h, bias=bias, dtype=dtype)
                self.act = _make_activation(act_name, torch)
                self.w_down = nn.Linear(h, d_out, bias=bias, dtype=dtype)
                _init_linear(self.w_gate, gen=gen, torch_mod=torch)
                _init_linear(self.w_up, gen=gen, torch_mod=torch)
                _init_linear(self.w_down, gen=gen, torch_mod=torch)

            def forward(self, x: Any) -> Any:
                return self.w_down(self.act(self.w_gate(x)) * self.w_up(x))

        return _GLUBlock()

    if op == "rmsnorm":
        eps = float(cfg["eps"])

        class _RMSNormBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(d_out, dtype=dtype))
                self.eps = eps

            def forward(self, x: Any) -> Any:
                rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                return x * rms * self.weight

        return _RMSNormBlock()

    if op == "layernorm":
        eps = float(cfg["eps"])
        bias = bool(cfg["bias"])
        return nn.LayerNorm(d_out, eps=eps, elementwise_affine=True, bias=bias, dtype=dtype)

    if op == "mha":
        n_heads = int(cfg["n_heads"])
        kv_dim = int(cfg["kv_dim"])
        bias = bool(cfg["bias"])
        head_dim = d_in // n_heads

        class _MHABlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n_heads = n_heads
                self.head_dim = head_dim
                self.q_proj = nn.Linear(d_in, d_in, bias=bias, dtype=dtype)
                self.k_proj = nn.Linear(kv_dim, d_in, bias=bias, dtype=dtype)
                self.v_proj = nn.Linear(kv_dim, d_in, bias=bias, dtype=dtype)
                self.out_proj = nn.Linear(d_in, d_out, bias=bias, dtype=dtype)
                _init_linear(self.q_proj, gen=gen, torch_mod=torch)
                _init_linear(self.k_proj, gen=gen, torch_mod=torch)
                _init_linear(self.v_proj, gen=gen, torch_mod=torch)
                _init_linear(self.out_proj, gen=gen, torch_mod=torch)

            def forward(self, query: Any, kv: Any | None = None) -> Any:
                squeeze = query.ndim == 2
                q_in = query.unsqueeze(1) if squeeze else query
                kv_src = query if kv is None else kv
                kv_in = kv_src.unsqueeze(1) if kv_src.ndim == 2 else kv_src
                bsz, t_q, _ = q_in.shape
                if int(kv_in.shape[0]) != bsz:
                    raise ArchError(
                        f"kv batch size {int(kv_in.shape[0])} != query batch size {bsz}",
                        code="arch.dim_mismatch",
                    )
                t_k = kv_in.shape[1]
                q = self.q_proj(q_in).view(bsz, t_q, self.n_heads, self.head_dim).transpose(1, 2)
                k = self.k_proj(kv_in).view(bsz, t_k, self.n_heads, self.head_dim).transpose(1, 2)
                v = self.v_proj(kv_in).view(bsz, t_k, self.n_heads, self.head_dim).transpose(1, 2)
                scale = 1.0 / math.sqrt(self.head_dim)
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale
                attn = torch.softmax(scores, dim=-1)
                ctx = torch.matmul(attn, v)
                ctx = ctx.transpose(1, 2).contiguous().view(bsz, t_q, d_in)
                out = self.out_proj(ctx)
                return out.squeeze(1) if squeeze else out

        return _MHABlock()

    if op == "mla":
        n_heads = int(cfg["n_heads"])
        d_c = int(cfg["latent_dim_dc"])
        kv_dim = int(cfg["kv_dim"])
        bias = bool(cfg["bias"])
        head_dim = d_in // n_heads

        class _MLABlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n_heads = n_heads
                self.head_dim = head_dim
                self.latent_dim_dc = d_c
                self.q_proj = nn.Linear(d_in, d_in, bias=bias, dtype=dtype)
                self.kv_down = nn.Linear(kv_dim, d_c, bias=bias, dtype=dtype)
                self.k_up = nn.Linear(d_c, d_in, bias=bias, dtype=dtype)
                self.v_up = nn.Linear(d_c, d_in, bias=bias, dtype=dtype)
                self.out_proj = nn.Linear(d_in, d_out, bias=bias, dtype=dtype)
                _init_linear(self.q_proj, gen=gen, torch_mod=torch)
                _init_linear(self.kv_down, gen=gen, torch_mod=torch)
                _init_linear(self.k_up, gen=gen, torch_mod=torch)
                _init_linear(self.v_up, gen=gen, torch_mod=torch)
                _init_linear(self.out_proj, gen=gen, torch_mod=torch)

            def forward(self, query: Any, kv: Any | None = None) -> Any:
                squeeze = query.ndim == 2
                q_in = query.unsqueeze(1) if squeeze else query
                kv_src = query if kv is None else kv
                kv_in = kv_src.unsqueeze(1) if kv_src.ndim == 2 else kv_src
                bsz, t_q, _ = q_in.shape
                if int(kv_in.shape[0]) != bsz:
                    raise ArchError(
                        f"kv batch size {int(kv_in.shape[0])} != query batch size {bsz}",
                        code="arch.dim_mismatch",
                    )
                t_k = kv_in.shape[1]
                latent = self.kv_down(kv_in)
                q = self.q_proj(q_in).view(bsz, t_q, self.n_heads, self.head_dim).transpose(1, 2)
                k = self.k_up(latent).view(bsz, t_k, self.n_heads, self.head_dim).transpose(1, 2)
                v = self.v_up(latent).view(bsz, t_k, self.n_heads, self.head_dim).transpose(1, 2)
                scale = 1.0 / math.sqrt(self.head_dim)
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale
                attn = torch.softmax(scores, dim=-1)
                ctx = torch.matmul(attn, v)
                ctx = ctx.transpose(1, 2).contiguous().view(bsz, t_q, d_in)
                out = self.out_proj(ctx)
                return out.squeeze(1) if squeeze else out

        return _MLABlock()

    if op == "ridge_skip":
        h = int(cfg["hidden_dim"])
        bias = bool(cfg["bias"])

        class _RidgeSkipBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(d_in, h, bias=bias, dtype=dtype)
                self.act = nn.GELU()
                self.fc2 = nn.Linear(h, d_out, bias=bias, dtype=dtype)
                _init_linear(self.fc1, gen=gen, torch_mod=torch)
                _init_linear(self.fc2, gen=gen, torch_mod=torch, zero=True)

            def forward(self, x: Any) -> Any:
                return x + self.fc2(self.act(self.fc1(x)))

        return _RidgeSkipBlock()

    if op == "exact_branch":
        h = int(cfg["hidden_dim"])
        gate_init = float(cfg["gate_init"])
        bias = bool(cfg["bias"])

        class _ExactBranchBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(d_in, h, bias=bias, dtype=dtype)
                self.act = nn.SiLU()
                self.fc2 = nn.Linear(h, d_out, bias=bias, dtype=dtype)
                self.gate = nn.Parameter(torch.full((), gate_init, dtype=dtype))
                _init_linear(self.fc1, gen=gen, torch_mod=torch)
                _init_linear(self.fc2, gen=gen, torch_mod=torch)

            def forward(self, x: Any) -> Any:
                if float(self.gate.detach().item()) == 0.0 and not torch.is_grad_enabled():
                    return x
                branch = self.fc2(self.act(self.fc1(x)))
                return x + self.gate * branch

        return _ExactBranchBlock()

    if op == "pocs_circuit":
        n_iters = int(cfg["n_iters"])
        box_low = cfg["box_low"]
        box_high = cfg["box_high"]
        norm_radius = cfg["norm_radius"]
        if box_low is None and box_high is None and norm_radius is None:
            norm_radius = 1.0

        class _POCSCircuitBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n_iters = n_iters
                self.box_low = box_low
                self.box_high = box_high
                self.norm_radius = norm_radius

            def forward(self, x: Any) -> Any:
                y = x
                for _ in range(self.n_iters):
                    if self.box_low is not None or self.box_high is not None:
                        y = torch.clamp(y, min=self.box_low, max=self.box_high)
                    if self.norm_radius is not None:
                        norms = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
                        safe_norms = torch.clamp(norms, min=1e-12)
                        scale = torch.clamp(self.norm_radius / safe_norms, max=1.0)
                        y = y * scale
                return y

        return _POCSCircuitBlock()

    if op == "retrieval_memory":
        n_heads = int(cfg["n_heads"])
        mem_dim = int(cfg["memory_dim"])
        mem_slots = int(cfg["memory_slots"])
        residual = bool(cfg["residual"])
        bias = bool(cfg["bias"])
        head_dim = d_in // n_heads

        class _RetrievalMemoryBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.n_heads = n_heads
                self.head_dim = head_dim
                self.residual = residual
                self.q_proj = nn.Linear(d_in, d_in, bias=bias, dtype=dtype)
                self.k_proj = nn.Linear(mem_dim, d_in, bias=bias, dtype=dtype)
                self.v_proj = nn.Linear(mem_dim, d_in, bias=bias, dtype=dtype)
                self.out_proj = nn.Linear(d_in, d_out, bias=bias, dtype=dtype)
                _init_linear(self.q_proj, gen=gen, torch_mod=torch)
                _init_linear(self.k_proj, gen=gen, torch_mod=torch)
                _init_linear(self.v_proj, gen=gen, torch_mod=torch)
                _init_linear(self.out_proj, gen=gen, torch_mod=torch)
                bank = (
                    torch.randn((mem_slots, mem_dim), generator=gen, dtype=torch.float32)
                    / math.sqrt(max(1, mem_dim))
                ).to(dtype=dtype)
                self.register_buffer("memory_bank", bank)

            def set_memory_bank(self, bank: Any) -> None:
                if not isinstance(bank, torch.Tensor) or bank.ndim != 2:
                    raise ArchError(
                        "memory_bank must be a 2-D torch.Tensor of shape (slots, memory_dim)",
                        code="arch.invalid",
                    )
                if int(bank.shape[1]) != mem_dim or int(bank.shape[0]) < 1:
                    raise ArchError(
                        f"memory_bank must have shape (>=1, {mem_dim}), got {tuple(bank.shape)}",
                        code="arch.dim_mismatch",
                    )
                self.memory_bank = bank.detach().to(
                    device=self.q_proj.weight.device,
                    dtype=self.q_proj.weight.dtype,
                )

            def forward(self, query: Any, external_mem: Any | None = None) -> Any:
                squeeze = query.ndim == 2
                q_in = query.unsqueeze(1) if squeeze else query
                bsz, t_q, _ = q_in.shape
                if external_mem is None:
                    mem = self.memory_bank.unsqueeze(0).expand(bsz, -1, -1)
                elif external_mem.ndim == 2:
                    if int(external_mem.shape[0]) != bsz:
                        raise ArchError(
                            f"external_mem batch size {int(external_mem.shape[0])} != "
                            f"query batch size {bsz}",
                            code="arch.dim_mismatch",
                        )
                    mem = external_mem.unsqueeze(1)
                elif external_mem.ndim == 3:
                    if int(external_mem.shape[0]) != bsz:
                        raise ArchError(
                            f"external_mem batch size {int(external_mem.shape[0])} != "
                            f"query batch size {bsz}",
                            code="arch.dim_mismatch",
                        )
                    mem = external_mem
                else:
                    raise ArchError(
                        f"external_mem must be 2-D (B, D) or 3-D (B, slots, D), "
                        f"got shape {tuple(external_mem.shape)}",
                        code="arch.dim_mismatch",
                    )
                t_m = mem.shape[1]
                q = self.q_proj(q_in).view(bsz, t_q, self.n_heads, self.head_dim).transpose(1, 2)
                k = self.k_proj(mem).view(bsz, t_m, self.n_heads, self.head_dim).transpose(1, 2)
                v = self.v_proj(mem).view(bsz, t_m, self.n_heads, self.head_dim).transpose(1, 2)
                scale = 1.0 / math.sqrt(self.head_dim)
                attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
                ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, t_q, d_in)
                out = self.out_proj(ctx)
                if squeeze:
                    out = out.squeeze(1)
                return query + out if self.residual else out

        return _RetrievalMemoryBlock()

    if op == "ssm":
        state_dim = int(cfg["state_dim"])
        dt_val = float(cfg["dt"])
        disc_mode = str(cfg["discretization"])
        bias = bool(cfg["bias"])

        class _SSMBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.state_dim = state_dim
                self.dt = dt_val
                self.discretization = disc_mode
                raw_log_a = (
                    torch.rand((state_dim,), generator=gen, dtype=torch.float32) * 2.0 - 1.5
                ).to(dtype=dtype)
                self.log_a = nn.Parameter(raw_log_a)
                self.b_proj = nn.Linear(d_in, state_dim, bias=False, dtype=dtype)
                self.c_proj = nn.Linear(state_dim, d_out, bias=bias, dtype=dtype)
                _init_linear(self.b_proj, gen=gen, torch_mod=torch)
                _init_linear(self.c_proj, gen=gen, torch_mod=torch)

            def continuous_a(self) -> Any:
                return -torch.exp(torch.clamp(self.log_a, min=-20.0, max=20.0))

            def discrete_params(self) -> tuple[Any, Any]:
                a_f64 = -torch.exp(torch.clamp(self.log_a.to(torch.float64), min=-20.0, max=20.0))
                dt_f64 = float(self.dt)
                if self.discretization == "zoh":
                    if dt_f64 > 1e12:
                        a_bar = torch.zeros_like(a_f64)
                        b_scale = -1.0 / a_f64
                    else:
                        z = dt_f64 * a_f64
                        a_bar = torch.exp(z)
                        b_scale = torch.where(
                            torch.abs(z) > 1e-8,
                            torch.expm1(z) / a_f64,
                            dt_f64 * (1.0 + 0.5 * z + (z * z) / 6.0),
                        )
                else:
                    if dt_f64 > 1.0:
                        inv_dt = 1.0 / dt_f64
                        denom = inv_dt - 0.5 * a_f64
                        a_bar = (inv_dt + 0.5 * a_f64) / denom
                        b_scale = 1.0 / denom
                    else:
                        half_z = 0.5 * dt_f64 * a_f64
                        denom = 1.0 - half_z
                        a_bar = (1.0 + half_z) / denom
                        b_scale = dt_f64 / denom
                out_dt = self.log_a.dtype
                return a_bar.to(dtype=out_dt), b_scale.to(dtype=out_dt)

            def forward(self, x: Any) -> Any:
                if x.ndim >= 3 and int(x.shape[-2]) == 0:
                    raise ArchError(
                        f"SSM block requires non-empty sequence dimension (T >= 1), "
                        f"got shape {tuple(x.shape)}",
                        code="arch.invalid",
                    )
                a_bar, b_scale = self.discrete_params()
                a_bar = a_bar.to(device=x.device, dtype=x.dtype)
                b_scale = b_scale.to(device=x.device, dtype=x.dtype)
                if x.ndim == 1:
                    h = self.b_proj(x) * b_scale
                    return self.c_proj(h)
                if x.ndim == 2:
                    h = self.b_proj(x) * b_scale
                    return self.c_proj(h)
                bu = self.b_proj(x) * b_scale
                t_len = int(bu.shape[-2])
                lead = bu.shape[:-2]
                h = torch.zeros((*lead, self.state_dim), device=x.device, dtype=x.dtype)
                states: list[Any] = []
                for t in range(t_len):
                    h = a_bar * h + bu[..., t, :]
                    states.append(h)
                seq_h = torch.stack(states, dim=-2)
                return self.c_proj(seq_h)

        return _SSMBlock()

    if op == "trmp":
        from arah.arch.ops import TRMPBlock

        return TRMPBlock(
            d_model=d_in,
            hidden_dim=int(cfg["hidden_dim"]),
            max_steps=int(cfg["max_steps"]),
            halt_eps=float(cfg["halt_eps"]),
            bias=bool(cfg["bias"]),
            dtype=dtype,
            _generator=gen,
        )

    if op == "concat":

        class _ConcatBlock(torch.nn.Module):
            def forward(self, *xs: Any) -> Any:
                return torch.cat(xs, dim=-1)

        return _ConcatBlock()

    # op == "add"
    class _AddBlock(torch.nn.Module):
        def forward(self, *xs: Any) -> Any:
            acc = xs[0]
            for nxt in xs[1:]:
                acc = acc + nxt
            return acc

    return _AddBlock()


class DAGModule:
    """Marker base / runtime protocol for executable modules returned by :func:`build_module`.

    At runtime :func:`build_module` dynamically creates a genuine ``torch.nn.Module`` subclass
    that also registers as a virtual subclass of :class:`DAGModule` so ``isinstance(m, DAGModule)``
    and ``isinstance(m, torch.nn.Module)`` both return ``True`` without eagerly importing ``torch``.
    """

    spec: ArchSpec
    blocks: Any


_DAG_MODULE_CLASS_CACHE: type[Any] | None = None


def _get_torch_dag_module_class() -> type[Any]:
    global _DAG_MODULE_CLASS_CACHE
    if _DAG_MODULE_CLASS_CACHE is not None:
        return _DAG_MODULE_CLASS_CACHE

    import torch

    class _TorchDAGModule(torch.nn.Module, DAGModule):
        def __init__(self, spec: ArchSpec, *, seed: int, dtype: torch.dtype) -> None:
            super().__init__()
            self.spec = spec
            gen = torch.Generator().manual_seed(seed)
            block_list: list[torch.nn.Module] = []
            block_map: dict[str, torch.nn.Module] = {}
            node_map = spec.node_map()
            with torch.random.fork_rng(devices=[]):
                for nid in spec.topological_order:
                    blk = _build_torch_block(
                        node_map[nid],
                        gen=gen,
                        dtype=dtype,
                        torch_mod=torch,
                    )
                    block_list.append(blk)
                    block_map[nid] = blk
            self._block_list = torch.nn.ModuleList(block_list)
            self._blocks_map: Mapping[str, torch.nn.Module] = MappingProxyType(block_map)
            self._modality_names = tuple(m.name for m in spec.modalities)
            self._modality_dims = {m.name: m.input_dim for m in spec.modalities}
            self._node_map = dict(node_map)

        @property
        def blocks(self) -> Mapping[str, torch.nn.Module]:
            return self._blocks_map

        def forward(
            self,
            inputs: torch.Tensor | Mapping[str, torch.Tensor] | None = None,
            **kwargs: torch.Tensor,
        ) -> torch.Tensor:
            values: dict[str, torch.Tensor] = {}
            if inputs is not None and kwargs:
                raise ArchError(
                    "pass either positional inputs or keyword modality tensors, not both",
                    code="arch.invalid",
                )
            if kwargs:
                raw_map: Mapping[str, torch.Tensor] = kwargs
            elif isinstance(inputs, Mapping):
                raw_map = inputs
            elif isinstance(inputs, torch.Tensor):
                if len(self._modality_names) != 1:
                    raise ArchError(
                        f"ArchSpec {self.spec.name!r} has {len(self._modality_names)} modalities "
                        f"{list(self._modality_names)}; pass a dict mapping names to tensors",
                        code="arch.invalid",
                    )
                raw_map = {self._modality_names[0]: inputs}
            else:
                raise ArchError(
                    "DAGModule.forward expects a torch.Tensor (single-modality) or mapping of "
                    "modality_name -> torch.Tensor",
                    code="arch.invalid",
                )

            expected_keys = set(self._modality_names)
            actual_keys = set(raw_map.keys())
            if actual_keys != expected_keys:
                missing = sorted(expected_keys - actual_keys)
                extra = sorted(actual_keys - expected_keys)
                raise ArchError(
                    f"modality input keys mismatch: missing={missing}, extra={extra}",
                    code="arch.missing_input" if missing else "arch.invalid",
                )

            batch_size: int | None = None
            for mname in self._modality_names:
                t = raw_map[mname]
                if not isinstance(t, torch.Tensor):
                    raise ArchError(
                        f"modality input {mname!r} must be a torch.Tensor, got {type(t).__name__}",
                        code="arch.invalid",
                    )
                if not t.is_floating_point():
                    raise ArchError(
                        f"modality input {mname!r} must have a real floating-point dtype, "
                        f"got {t.dtype}",
                        code="arch.invalid",
                    )
                if t.ndim not in (2, 3):
                    raise ArchError(
                        f"modality input {mname!r} must be 2-D (B, D) or 3-D (B, T, D), "
                        f"got shape {tuple(t.shape)}",
                        code="arch.dim_mismatch",
                    )
                if int(t.shape[0]) < 1 or (t.ndim == 3 and int(t.shape[1]) < 1):
                    raise ArchError(
                        f"modality input {mname!r} must have non-empty batch/sequence dimensions "
                        f"(>= 1), got shape {tuple(t.shape)}",
                        code="arch.invalid",
                    )
                if int(t.shape[-1]) != self._modality_dims[mname]:
                    raise ArchError(
                        f"modality input {mname!r} expected last dim {self._modality_dims[mname]}, "
                        f"got {int(t.shape[-1])}",
                        code="arch.dim_mismatch",
                    )
                cur_batch = int(t.shape[0])
                if batch_size is None:
                    batch_size = cur_batch
                elif cur_batch != batch_size:
                    raise ArchError(
                        f"modality input {mname!r} batch size {cur_batch} != expected batch size "
                        f"{batch_size}",
                        code="arch.invalid",
                    )
                values[mname] = t

            for nid in self.spec.topological_order:
                node = self._node_map[nid]
                mod = self._blocks_map[nid]
                in_tensors = [values[src] for src in node.inputs]
                if node.op_kind in ("concat", "add") and len(in_tensors) > 1:
                    lead0 = tuple(in_tensors[0].shape[:-1])
                    for other in in_tensors[1:]:
                        if tuple(other.shape[:-1]) != lead0:
                            raise ArchError(
                                f"node {nid!r} ({node.op_kind}) requires inputs with matching "
                                f"rank and leading dimensions, got "
                                f"{[tuple(x.shape) for x in in_tensors]}",
                                code="arch.invalid",
                            )
                values[nid] = mod(*in_tensors)

            return values[self.spec.output_node]

    _DAG_MODULE_CLASS_CACHE = _TorchDAGModule
    return _DAG_MODULE_CLASS_CACHE


def build_module(
    spec: ArchSpec,
    *,
    seed: int = 0,
    dtype: Any = None,
) -> Any:
    """Build an executable PyTorch :class:`DAGModule` from an :class:`ArchSpec`.

    Imports ``torch`` lazily and initializes parameters deterministically via a local
    ``torch.Generator`` seeded with ``seed`` (leaving global RNG state untouched).
    """
    if not isinstance(spec, ArchSpec):
        raise ArchError(
            f"spec must be an ArchSpec, got {type(spec).__name__}",
            code="arch.invalid",
        )
    seed_int = _req_int(seed, "seed", min_value=0)

    import torch

    resolved_dtype = torch.float32 if dtype is None else dtype
    if not isinstance(resolved_dtype, torch.dtype) or not resolved_dtype.is_floating_point:
        raise ArchError(
            f"dtype must be a real floating-point torch.dtype, got {resolved_dtype!r}",
            code="arch.invalid",
        )
    if resolved_dtype.is_complex:
        raise ArchError(
            f"dtype must be a real floating-point torch.dtype, got {resolved_dtype!r}",
            code="arch.invalid",
        )

    cls = _get_torch_dag_module_class()
    return cls(spec, seed=seed_int, dtype=resolved_dtype)
