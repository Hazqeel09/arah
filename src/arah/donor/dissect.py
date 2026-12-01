"""Zero-forward static circuit geometry, multi-donor grounding, cross-tokenizer anchor
alignment, and cross-family comparative dissection.

* :func:`dissect_static_circuits` (``0 VRAM``, ``forward_passes_used == 0``): streams one
  tensor at a time from a :class:`~arah.donor.Donor` (evicting views back to
  ``resident_bytes() == 0``), computing QR-compressed virtual QK/OV and MLA latent spectra,
  MoE router cosine geometry & inter-expert principal angles & dead/near-duplicate expert
  detection, single-pass ``O(mn)`` Schur spectral-norm ceilings ``sqrt(||W||_1 ||W||_inf)``
  with depth-``L`` residual amplification upper bounds, and optional Cheeger spectral graph
  conductance of expert co-activation matrices (``epistemic_tag="static-weight-only"``).
* :func:`ground_donors`: ranks ``(donor, layer)`` representations against targets via exact
  Woodbury/PRESS LOO :func:`~arah.fb.solvers.ridge_fit` paired with matched random-projection
  controls (:func:`~arah.eval.controls.matched_random_overlay`) and the linear-smoother null
  ``R^2`` floor (:func:`~arah.eval.shift.linear_smoother_null_r2`).
* :func:`align_cross_tokenizer_anchors` & :func:`compare_donors`: aligns heterogeneous
  tokenizers over shared UTF-8 byte-span / word-boundary anchors, computes debiased linear
  CKA, canonical principal angles, orthogonal & scaled Procrustes residuals (emitting an
  explicit CKA-vs-direct-transfer decoupling warning when CKA is high yet unaligned transfer
  MSE is large), marginal information gain per donor, and the exact multi-target
  Bayes-conflict floor (:func:`~arah.eval.shift.multi_target_bayes_conflict`) to classify
  probe capabilities into ``"complementary_safe_to_graft"``,
  ``"conflicting_route_via_moe_or_branch"``, or ``"redundant"``.

Off-POSIX safe: zero eager imports of ``arah.store``, ``arah.donor.handle``,
``arah.donor.inspect``, or ``fcntl``.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import math
import sys
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import DonorError, EvalError, FeedbackError
from arah.eval.controls import matched_random_overlay
from arah.eval.shift import multi_target_bayes_conflict
from arah.fb.solvers import ridge_fit

if TYPE_CHECKING:
    from arah.donor.handle import Donor

__all__ = [
    "AlignedAnchor",
    "CapabilityClassification",
    "CapabilityComparison",
    "CheegerReport",
    "ComparativeDissectionReport",
    "CrossTokenizerAlignment",
    "ExpertPairAngles",
    "GroundingEntry",
    "GroundingReport",
    "GroundingVerdict",
    "MoEGeometryReport",
    "MoEGeometrySpec",
    "PairwiseDonorComparison",
    "PoolingMode",
    "SchurBoundReport",
    "StaticDissectionReport",
    "VirtualCircuitKind",
    "VirtualCircuitReport",
    "VirtualCircuitSpec",
    "align_cross_tokenizer_anchors",
    "cheeger_spectral_conductance",
    "compare_donors",
    "dissect_static_circuits",
    "ground_donors",
]

VirtualCircuitKind = Literal["qk", "ov", "mla", "linear"]
GroundingVerdict = Literal["signal_grounded", "no_donor_carries_signal"]
PoolingMode = Literal["mean", "sum", "last"]
CapabilityClassification = Literal[
    "complementary_safe_to_graft",
    "conflicting_route_via_moe_or_branch",
    "redundant",
]

_CIRCUIT_KINDS = frozenset({"qk", "ov", "mla", "linear"})
_POOLING_MODES = frozenset({"mean", "sum", "last"})
_F64_EPS = 2.220446049250313e-16
_LOG_MAX_F64 = math.log(sys.float_info.max)
_MAX_SEED = (1 << 63) - 1
_EXACT_SVD_THRESHOLD = 64
_RAND_SVD_OVERSAMPLING = 10
_RAND_SVD_N_ITER = 4
_UNICODE_DANGEROUS_CODEPOINTS = frozenset(
    {
        0x061C,
        0x200E,
        0x200F,
        0x2028,
        0x2029,
        0x202A,
        0x202B,
        0x202C,
        0x202D,
        0x202E,
        0x2066,
        0x2067,
        0x2068,
        0x2069,
    }
)


# --------------------------------------------------------------------------- validation & scaling


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _fmt_int_safe(value: int) -> str:
    if value.bit_length() > 256:
        return f"<int of {value.bit_length()} bits>"
    return repr(value)


def _check_strict_int(value: object, what: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool | np.bool_) or type(value) is not int:
        raise DonorError(f"{what} must be an int (not bool), got {value!r}", code="donor.invalid")
    if min_value is not None and value < min_value:
        raise DonorError(
            f"{what} must be >= {min_value}, got {_fmt_int_safe(value)}",
            code="donor.invalid",
        )
    return value


def _check_strict_bool(value: object, what: str) -> bool:
    if type(value) is not bool:
        raise DonorError(f"{what} must be a bool, got {type(value).__name__}", code="donor.invalid")
    return value


def _check_finite_float(
    value: object,
    what: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise DonorError(
            f"{what} must be a finite real number, got {type(value).__name__}",
            code="donor.invalid",
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise DonorError(
            f"{what} overflows float64, got {value!r}",
            code="donor.overflow",
        ) from exc
    if not math.isfinite(out):
        raise DonorError(f"{what} must be finite, got {value!r}", code="donor.nonfinite")
    out = _canonical_zero(out)
    if min_value is not None and out < min_value:
        raise DonorError(f"{what} must be >= {min_value}, got {out!r}", code="donor.invalid")
    if max_value is not None and out > max_value:
        raise DonorError(f"{what} must be <= {max_value}, got {out!r}", code="donor.invalid")
    return out


def _check_utf8_str(value: object, what: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str:
        raise DonorError(f"{what} must be a str, got {type(value).__name__}", code="donor.invalid")
    if not allow_empty and not value:
        raise DonorError(f"{what} must be a non-empty string", code="donor.invalid")
    if "\x00" in value:
        raise DonorError(f"{what} must not contain NUL bytes", code="donor.invalid")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise DonorError(
            f"{what} must be valid UTF-8 (no lone surrogates)", code="donor.invalid"
        ) from None
    return value


def _check_seed(seed: object, what: str = "seed") -> int:
    s = _check_strict_int(seed, what, min_value=0)
    if s > _MAX_SEED:
        raise DonorError(
            f"{what} must be <= {_MAX_SEED}, got {_fmt_int_safe(s)}", code="donor.invalid"
        )
    return s


def _derive_seed(base_seed: int, domain: str, *parts: str) -> int:
    payload = canonical_dumps([domain, base_seed, *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & _MAX_SEED


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, bool | np.bool_):
        return True
    if isinstance(obj, torch.Tensor):
        return obj.dtype == torch.bool
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_contains_bool(x) for x in obj.ravel().tolist())
        )
    if isinstance(obj, str | bytes):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool(x) for x in obj)
    return False


def _to_f64_array(values: object, what: str) -> NDArray[np.float64]:
    """Strictly convert real numeric Tensor/ndarray/sequence to contiguous finite float64."""
    if isinstance(values, str | bytes | bytearray):
        raise DonorError(
            f"{what} must be a numeric tensor/array/sequence, got {type(values).__name__}",
            code="donor.invalid",
        )
    if _contains_bool(values):
        raise DonorError(f"{what} must not contain bool values", code="donor.invalid")
    if isinstance(values, torch.Tensor):
        t = values.detach().cpu()
        if t.dtype == torch.bool or t.is_complex():
            raise DonorError(
                f"{what} must be real numeric (not bool/complex), got {t.dtype}",
                code="donor.invalid",
            )
        if t.ndim == 0:
            raise DonorError(f"{what} must not be a 0-D scalar", code="donor.invalid")
        arr = t.to(torch.float64).numpy()
    else:
        try:
            raw = np.asarray(values)
        except (ValueError, TypeError) as exc:
            raise DonorError(
                f"{what} could not be converted to a numeric array: {exc}",
                code="donor.invalid",
            ) from exc
        if raw.ndim == 0:
            raise DonorError(f"{what} must not be a 0-D scalar", code="donor.invalid")
        if raw.dtype.kind not in {"i", "u", "f"}:
            raise DonorError(
                f"{what} must contain finite real numeric values, got dtype {raw.dtype}",
                code="donor.invalid",
            )
        try:
            arr = raw.astype(np.float64, copy=False)
        except (ValueError, TypeError, OverflowError) as exc:
            raise DonorError(
                f"{what} overflows or cannot convert to float64: {exc}",
                code="donor.overflow",
            ) from exc
    if arr.size == 0:
        raise DonorError(f"{what} must be non-empty", code="donor.invalid")
    if not bool(np.all(np.isfinite(arr))):
        raise DonorError(
            f"{what} contains non-finite values (NaN or Inf)",
            code="donor.nonfinite",
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_2d_f64(values: object, what: str) -> NDArray[np.float64]:
    arr = _to_f64_array(values, what)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise DonorError(
            f"{what} must be a non-empty 2-D matrix, got shape {arr.shape}",
            code="donor.invalid",
        )
    return arr


def _as_targets_2d(values: object, what: str, expected_rows: int) -> NDArray[np.float64]:
    arr = _to_f64_array(values, what)
    if arr.ndim == 1:
        if arr.shape[0] != expected_rows:
            raise DonorError(
                f"{what} length ({arr.shape[0]}) must match N ({expected_rows})",
                code="donor.invalid",
            )
        return arr[:, None]
    if arr.ndim == 2:
        if arr.shape[0] != expected_rows or arr.shape[1] < 1:
            raise DonorError(
                f"{what} shape {arr.shape} must have {expected_rows} rows and >= 1 column",
                code="donor.invalid",
            )
        return arr
    raise DonorError(f"{what} must be 1-D or 2-D, got shape {arr.shape}", code="donor.invalid")


def _power2_exp(max_abs_f: float) -> int:
    if max_abs_f == 0.0 or not math.isfinite(max_abs_f):
        return 0
    _, exp = math.frexp(max_abs_f)
    return max(-1022, min(1023, exp))


def _power2_scale(max_abs_f: float) -> float:
    exp = _power2_exp(max_abs_f)
    return 1.0 if exp == 0 else math.ldexp(1.0, exp)


def _ldexp_or_none(val: float, exp: int) -> float | None:
    if val == 0.0:
        return 0.0
    if not math.isfinite(val):
        return None
    try:
        scaled = math.ldexp(val, exp)
    except OverflowError:
        return None
    if not math.isfinite(scaled):
        return None
    return _canonical_zero(scaled)


def _safe_mean(
    arr: NDArray[np.float64],
    *,
    axis: int,
    keepdims: bool = False,
) -> NDArray[np.float64]:
    """Power-of-2 scaled mean along ``axis`` that avoids overflow on ``1e308`` arrays."""
    if arr.size == 0:
        out = np.mean(arr, axis=axis, keepdims=True) if keepdims else np.mean(arr, axis=axis)
        return np.asarray(out, dtype=np.float64)
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0 or not math.isfinite(max_abs):
        out = np.mean(arr, axis=axis, keepdims=True) if keepdims else np.mean(arr, axis=axis)
        return np.asarray(out, dtype=np.float64)
    s = _power2_scale(max_abs)
    if s == 1.0:
        out = np.mean(arr, axis=axis, keepdims=True) if keepdims else np.mean(arr, axis=axis)
        return np.asarray(out, dtype=np.float64)
    scaled = arr / s
    out = np.mean(scaled, axis=axis, keepdims=True) if keepdims else np.mean(scaled, axis=axis)
    return np.asarray(out * s, dtype=np.float64)


def _scale_and_center(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Scale by a power of 2 and center columns so neither mean nor subtraction can overflow."""
    if arr.size == 0:
        return arr
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0 or not math.isfinite(max_abs):
        return arr
    s = _power2_scale(max_abs)
    arr_s = arr / s if s != 1.0 else arr
    return np.asarray(arr_s - np.mean(arr_s, axis=0, keepdims=True), dtype=np.float64)


def _safe_mean_sq(arr: NDArray[np.float64]) -> float:
    if arr.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return math.inf
    if max_abs == 0.0:
        return 0.0
    scaled = arr / max_abs
    ms_scaled = math.fsum((scaled * scaled).ravel().tolist()) / float(arr.size)
    return _canonical_zero((max_abs * ms_scaled) * max_abs)


def _safe_centered_mean_sq_scaled(arr: NDArray[np.float64], *, axis: int) -> tuple[float, int]:
    """Return ``(ms_scaled, exp2)`` where centered mean-square equals ``ms_scaled * 2**exp2``."""
    if arr.size == 0:
        return (0.0, 0)
    max_abs = float(np.max(np.abs(arr)))
    if max_abs == 0.0 or not math.isfinite(max_abs):
        return (0.0, 0)
    exp_s = _power2_exp(max_abs)
    s = math.ldexp(1.0, exp_s) if exp_s != 0 else 1.0
    scaled = arr / s if exp_s != 0 else arr
    centered = scaled - np.mean(scaled, axis=axis, keepdims=True)
    ms_scaled = _safe_mean_sq(centered)
    if ms_scaled == 0.0:
        return (0.0, 0)
    return (ms_scaled, 2 * exp_s)


def _safe_fro_norm(arr: NDArray[np.float64]) -> float:
    if arr.size == 0:
        return 0.0
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs):
        return math.inf
    if max_abs == 0.0:
        return 0.0
    scaled = arr / max_abs
    return _canonical_zero(max_abs * math.sqrt(math.fsum((scaled * scaled).ravel().tolist())))


def _sanitize_md_cell(text: str) -> str:
    """Escape control chars, ANSI, Unicode line breaks / bidi controls, pipes, and backticks."""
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


def _bound_markdown(text: str, max_chars: int) -> str:
    _check_strict_int(max_chars, "to_markdown(max_chars=...)", min_value=0)
    if max_chars == 0:
        return ""
    if len(text) <= max_chars:
        return text
    suffix = "\n... (truncated)"
    if len(suffix) >= max_chars:
        return text[:max_chars]
    return text[: max_chars - len(suffix)].rstrip("\n") + suffix


def _clear_inner_traceback_frames(
    exc: BaseException,
    *,
    stop_at: BaseException | None = None,
) -> None:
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


def _check_donor_handle(donor: object, what: str) -> Donor:
    from arah.donor.handle import Donor as _Donor

    if not isinstance(donor, _Donor):
        raise DonorError(
            f"{what} expects an open Donor handle, got {type(donor).__name__}",
            code="donor.invalid",
        )
    donor._check_open()
    return donor


def _stream_donor_matrix_f64(donor: Donor, name: str) -> NDArray[np.float64]:
    """Stream one tensor via ``donor.view(name)``, copy to float64, and evict to 0 bytes."""
    outer_exc = sys.exc_info()[1]
    view: torch.Tensor | None = None
    mat_t: torch.Tensor | None = None
    try:
        view = donor.view(name)
        if view.dtype == torch.bool or view.is_complex():
            raise DonorError(
                f"tensor {name!r} must be real numeric (not bool/complex), got {view.dtype}",
                code="donor.invalid",
                path=name,
            )
        if view.ndim == 0:
            raise DonorError(
                f"tensor {name!r} is a 0-D scalar; expected at least 1-D tensor",
                code="donor.shape_mismatch",
                path=name,
            )
        if view.numel() == 0:
            raise DonorError(f"tensor {name!r} is empty", code="donor.invalid", path=name)
        # copy=True guarantees detachment from mmap storage even when view is already float64.
        mat_t = view.detach().to(device="cpu", dtype=torch.float64, copy=True)
    except BaseException as exc:
        _clear_inner_traceback_frames(exc, stop_at=outer_exc)
        raise
    finally:
        del view
        if donor.resident_bytes() != 0:
            gc.collect()

    if donor.resident_bytes() != 0:
        raise DonorError(
            f"donor view for {name!r} was not fully evicted ({donor.resident_bytes()} bytes live)",
            code="donor.resident_leak",
            path=name,
        )
    assert mat_t is not None
    arr = mat_t.numpy()
    if not bool(np.all(np.isfinite(arr))):
        raise DonorError(
            f"tensor {name!r} contains non-finite values (NaN or Inf)",
            code="donor.nonfinite",
            path=name,
        )
    if arr.ndim == 1:
        return np.ascontiguousarray(arr.reshape(1, -1), dtype=np.float64)
    return np.ascontiguousarray(arr.reshape(arr.shape[0], -1), dtype=np.float64)


# --------------------------------------------------------------------------- 1. Cheeger Conductance


@dataclass(frozen=True)
class CheegerReport:
    """Normalized Laplacian spectral gap and discrete Cheeger sweep-cut modularity report.

    Satisfies the exact algebraic inequalities from ``spectral-graph-barriers``:
    ``sweep_conductance**2 / 2 <= lambda_2 <= easy_cheeger_rayleigh <= 2 * sweep_conductance``
    and ``0 <= lambda_2 <= lambda_max <= 2``.
    """

    n_nodes: int
    active_nodes: int
    n_connected_components: int
    lambda_2: float
    lambda_max: float
    sweep_conductance: float
    easy_cheeger_rayleigh: float
    cheeger_lower_bound: float
    cheeger_upper_bound: float
    sweep_partition: tuple[tuple[int, ...], tuple[int, ...]]
    is_modular: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "active_nodes": self.active_nodes,
            "cheeger_lower_bound": _canonical_zero(self.cheeger_lower_bound),
            "cheeger_upper_bound": _canonical_zero(self.cheeger_upper_bound),
            "easy_cheeger_rayleigh": _canonical_zero(self.easy_cheeger_rayleigh),
            "is_modular": self.is_modular,
            "lambda_2": _canonical_zero(self.lambda_2),
            "lambda_max": _canonical_zero(self.lambda_max),
            "n_connected_components": self.n_connected_components,
            "n_nodes": self.n_nodes,
            "sweep_conductance": _canonical_zero(self.sweep_conductance),
            "sweep_partition": [list(self.sweep_partition[0]), list(self.sweep_partition[1])],
        }


def cheeger_spectral_conductance(
    adjacency: Any,
    *,
    modularity_threshold: float = 0.3,
) -> CheegerReport:
    """Compute normalized Laplacian ``lambda_2``, easy Cheeger cut upper bound, and hard
    Cheeger Fiedler sweep-cut conductance on a symmetric nonnegative graph ``adjacency``."""
    w = _as_2d_f64(adjacency, "adjacency")
    if w.shape[0] != w.shape[1]:
        raise DonorError(
            f"adjacency must be square, got shape {w.shape}",
            code="donor.invalid",
        )
    mod_thresh = _check_finite_float(
        modularity_threshold, "modularity_threshold", min_value=0.0, max_value=1.0
    )
    if bool(np.any(w < 0.0)):
        raise DonorError("adjacency weights must be nonnegative", code="donor.invalid")
    max_w = float(np.max(np.abs(w)))
    sym_tol = max(1e-12, 1e-10 * max_w)
    if float(np.max(np.abs(w - w.T))) > sym_tol:
        raise DonorError("adjacency matrix must be symmetric", code="donor.invalid")
    if max_w > 0.0:
        s_w = _power2_scale(max_w)
        if s_w != 1.0:
            w = w / s_w
    w = 0.5 * (w + w.T)

    n = int(w.shape[0])
    # Connected components via BFS on positive off-diagonal edges.
    visited = [False] * n
    n_comp = 0
    for start in range(n):
        if visited[start]:
            continue
        n_comp += 1
        q: deque[int] = deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            for v in range(n):
                if v != u and not visited[v] and w[u, v] > 0.0:
                    visited[v] = True
                    q.append(v)

    deg = np.sum(w, axis=1)
    active_idx = [i for i in range(n) if float(deg[i]) > 0.0]
    m = len(active_idx)
    if m < 2:
        return CheegerReport(
            n_nodes=n,
            active_nodes=m,
            n_connected_components=n_comp,
            lambda_2=0.0,
            lambda_max=0.0,
            sweep_conductance=0.0,
            easy_cheeger_rayleigh=0.0,
            cheeger_lower_bound=0.0,
            cheeger_upper_bound=0.0,
            sweep_partition=(tuple(range(n)), ()),
            is_modular=(n >= 2),
        )

    w_sub = w[np.ix_(active_idx, active_idx)]
    d_sub = deg[active_idx]
    inv_sqrt_d = 1.0 / np.sqrt(d_sub)
    l_sym = np.eye(m, dtype=np.float64) - (inv_sqrt_d[:, None] * w_sub) * inv_sqrt_d[None, :]
    l_sym = 0.5 * (l_sym + l_sym.T)

    eigvals, eigvecs = np.linalg.eigh(l_sym)
    lambda_2 = _canonical_zero(min(2.0, max(0.0, float(eigvals[1]))))
    lambda_max = _canonical_zero(min(2.0, max(0.0, float(eigvals[-1]))))

    fiedler = inv_sqrt_d * eigvecs[:, 1]
    total_vol = float(math.fsum(d_sub.tolist()))

    best_phi = math.inf
    best_rayleigh = math.inf
    best_side: tuple[int, ...] = ()

    order_asc = np.argsort(fiedler, kind="mergesort").tolist()
    order_desc = list(reversed(order_asc))

    for order in (order_desc, order_asc):
        in_s = np.zeros(m, dtype=bool)
        vol_s = 0.0
        cut_s = 0.0
        for step in range(m - 1):
            u = order[step]
            in_s[u] = True
            vol_s += float(d_sub[u])
            # Update cut incrementally: adding u removes edges to S\{u}, adds edges to S^c.
            row_u = w_sub[u]
            in_edges = float(np.sum(row_u[in_s])) - float(row_u[u])
            out_edges = float(np.sum(row_u[~in_s]))
            cut_s = max(0.0, cut_s - in_edges + out_edges)
            vol_sc = max(0.0, total_vol - vol_s)
            min_vol = min(vol_s, vol_sc)
            if min_vol <= 0.0:
                continue
            phi = cut_s / min_vol
            rayleigh = cut_s * (1.0 / vol_s + 1.0 / vol_sc)
            cand_side = tuple(sorted(active_idx[idx] for idx in order[: step + 1]))
            if (phi < best_phi - 1e-15) or (
                abs(phi - best_phi) <= 1e-15
                and (
                    rayleigh < best_rayleigh - 1e-15
                    or (abs(rayleigh - best_rayleigh) <= 1e-15 and cand_side < best_side)
                )
            ):
                best_phi = phi
                best_rayleigh = rayleigh
                best_side = cand_side

    if not math.isfinite(best_phi):
        best_phi = 0.0
        best_rayleigh = 0.0
        best_side = (active_idx[0],)

    side_set = set(best_side)
    other_side = tuple(i for i in range(n) if i not in side_set)
    # Canonical partition order: smaller minimum node index first.
    if other_side and best_side and other_side[0] < best_side[0]:
        partition = (other_side, best_side)
    else:
        partition = (best_side, other_side)

    phi_c = _canonical_zero(max(0.0, best_phi))
    rayleigh_c = _canonical_zero(max(0.0, best_rayleigh))
    return CheegerReport(
        n_nodes=n,
        active_nodes=m,
        n_connected_components=n_comp,
        lambda_2=lambda_2,
        lambda_max=lambda_max,
        sweep_conductance=phi_c,
        easy_cheeger_rayleigh=rayleigh_c,
        cheeger_lower_bound=_canonical_zero(0.5 * phi_c * phi_c),
        cheeger_upper_bound=_canonical_zero(2.0 * phi_c),
        sweep_partition=partition,
        is_modular=(n_comp > 1) or (phi_c < mod_thresh),
    )


# --------------------------------------------------------------------------- 2. Static Dissection


@dataclass(frozen=True)
class VirtualCircuitSpec:
    """Specification of a single weight matrix or virtual product ``A @ B`` (QK/OV/MLA)."""

    name: str
    kind: VirtualCircuitKind
    left_tensor: str
    right_tensor: str | None = None
    transpose_left: bool = False
    transpose_right: bool = False

    def __post_init__(self) -> None:
        _check_utf8_str(self.name, "VirtualCircuitSpec.name", allow_empty=False)
        if type(self.kind) is not str or self.kind not in _CIRCUIT_KINDS:
            raise DonorError(
                f"VirtualCircuitSpec.kind must be one of {sorted(_CIRCUIT_KINDS)}, "
                f"got {self.kind!r}",
                code="donor.invalid",
            )
        _check_utf8_str(self.left_tensor, "VirtualCircuitSpec.left_tensor", allow_empty=False)
        if self.right_tensor is not None:
            _check_utf8_str(self.right_tensor, "VirtualCircuitSpec.right_tensor", allow_empty=False)
        _check_strict_bool(self.transpose_left, "VirtualCircuitSpec.transpose_left")
        _check_strict_bool(self.transpose_right, "VirtualCircuitSpec.transpose_right")


@dataclass(frozen=True)
class VirtualCircuitReport:
    """QR-compressed spectrum, effective rank, and participation ratio of a virtual circuit."""

    name: str
    kind: VirtualCircuitKind
    virtual_shape: tuple[int, int]
    core_shape: tuple[int, int]
    svd_kind: Literal["exact", "randomized"]
    singular_values: tuple[float | None, ...]
    spectral_norm: float | None
    effective_rank: float | None
    participation_ratio: float | None

    def to_json(self) -> dict[str, Any]:
        return {
            "core_shape": list(self.core_shape),
            "effective_rank": (
                None if self.effective_rank is None else _canonical_zero(self.effective_rank)
            ),
            "kind": self.kind,
            "name": self.name,
            "participation_ratio": (
                None
                if self.participation_ratio is None
                else _canonical_zero(self.participation_ratio)
            ),
            "singular_values": [
                None if v is None else _canonical_zero(v) for v in self.singular_values
            ],
            "spectral_norm": (
                None if self.spectral_norm is None else _canonical_zero(self.spectral_norm)
            ),
            "svd_kind": self.svd_kind,
            "virtual_shape": list(self.virtual_shape),
        }


@dataclass(frozen=True)
class SchurBoundReport:
    """Single-pass ``O(mn)`` Schur spectral-norm ceiling ``sqrt(||W||_1 ||W||_inf)``."""

    name: str
    shape: tuple[int, int]
    l1_induced: float | None
    linf_induced: float | None
    schur_spectral_upper: float | None
    frobenius_norm: float | None
    spectral_upper: float | None

    def to_json(self) -> dict[str, Any]:
        return {
            "frobenius_norm": (
                None if self.frobenius_norm is None else _canonical_zero(self.frobenius_norm)
            ),
            "l1_induced": None if self.l1_induced is None else _canonical_zero(self.l1_induced),
            "linf_induced": (
                None if self.linf_induced is None else _canonical_zero(self.linf_induced)
            ),
            "name": self.name,
            "schur_spectral_upper": (
                None
                if self.schur_spectral_upper is None
                else _canonical_zero(self.schur_spectral_upper)
            ),
            "shape": list(self.shape),
            "spectral_upper": (
                None if self.spectral_upper is None else _canonical_zero(self.spectral_upper)
            ),
        }


@dataclass(frozen=True)
class MoEGeometrySpec:
    """Specification for zero-forward MoE router cosine and inter-expert subspace geometry."""

    name: str
    router_name: str | None = None
    expert_tensors: Mapping[int, str] = MappingProxyType({})
    duplicate_cosine_threshold: float = 0.98
    dead_norm_ratio: float = 1e-3
    subspace_rank: int = 8

    def __post_init__(self) -> None:
        _check_utf8_str(self.name, "MoEGeometrySpec.name", allow_empty=False)
        if self.router_name is not None:
            _check_utf8_str(self.router_name, "MoEGeometrySpec.router_name", allow_empty=False)
        if not isinstance(self.expert_tensors, Mapping):
            raise DonorError(
                "MoEGeometrySpec.expert_tensors must be a mapping {expert_id: tensor_name}",
                code="donor.invalid",
            )
        clean_map: dict[int, str] = {}
        for k, v in self.expert_tensors.items():
            eid = _check_strict_int(k, "MoEGeometrySpec.expert_tensors key", min_value=0)
            tname = _check_utf8_str(v, f"MoEGeometrySpec.expert_tensors[{eid}]", allow_empty=False)
            clean_map[eid] = tname
        object.__setattr__(self, "expert_tensors", MappingProxyType(clean_map))
        if self.router_name is None and not clean_map:
            raise DonorError(
                "MoEGeometrySpec requires at least one of router_name or expert_tensors",
                code="donor.invalid",
            )
        _check_finite_float(
            self.duplicate_cosine_threshold,
            "MoEGeometrySpec.duplicate_cosine_threshold",
            min_value=0.0,
            max_value=1.0,
        )
        _check_finite_float(
            self.dead_norm_ratio,
            "MoEGeometrySpec.dead_norm_ratio",
            min_value=0.0,
            max_value=1.0,
        )
        _check_strict_int(self.subspace_rank, "MoEGeometrySpec.subspace_rank", min_value=1)


@dataclass(frozen=True)
class ExpertPairAngles:
    """Principal angles and Grassmannian subspace overlap between two MoE experts."""

    pair: tuple[int, int]
    principal_angles: tuple[float, ...]
    min_principal_angle: float
    mean_principal_angle: float
    subspace_overlap: float

    def to_json(self) -> dict[str, Any]:
        return {
            "mean_principal_angle": _canonical_zero(self.mean_principal_angle),
            "min_principal_angle": _canonical_zero(self.min_principal_angle),
            "pair": list(self.pair),
            "principal_angles": [_canonical_zero(a) for a in self.principal_angles],
            "subspace_overlap": _canonical_zero(self.subspace_overlap),
        }


@dataclass(frozen=True)
class MoEGeometryReport:
    """Static router cosine geometry, inter-expert principal angles, and dead/duplicate flags."""

    name: str
    mean_off_diag_router_cosine: float | None
    max_off_diag_router_cosine: float | None
    dead_router_rows: tuple[int, ...]
    near_duplicate_router_pairs: tuple[tuple[int, int], ...]
    dead_experts: tuple[int, ...]
    near_duplicate_expert_pairs: tuple[tuple[int, int], ...]
    expert_pair_angles: tuple[ExpertPairAngles, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "dead_experts": list(self.dead_experts),
            "dead_router_rows": list(self.dead_router_rows),
            "expert_pair_angles": [p.to_json() for p in self.expert_pair_angles],
            "max_off_diag_router_cosine": (
                None
                if self.max_off_diag_router_cosine is None
                else _canonical_zero(self.max_off_diag_router_cosine)
            ),
            "mean_off_diag_router_cosine": (
                None
                if self.mean_off_diag_router_cosine is None
                else _canonical_zero(self.mean_off_diag_router_cosine)
            ),
            "name": self.name,
            "near_duplicate_expert_pairs": [list(p) for p in self.near_duplicate_expert_pairs],
            "near_duplicate_router_pairs": [list(p) for p in self.near_duplicate_router_pairs],
        }


@dataclass(frozen=True)
class StaticDissectionReport:
    """Zero-forward static circuit, Schur amplification, MoE geometry, and Cheeger report."""

    donor_digest: str
    circuits: tuple[VirtualCircuitReport, ...]
    schur_bounds: tuple[SchurBoundReport, ...]
    residual_amplification_upper: float | None
    log_residual_amplification_bound: float
    moe_geometry: tuple[MoEGeometryReport, ...]
    cheeger: CheegerReport | None
    forward_passes_used: Literal[0] = 0
    epistemic_tag: Literal["static-weight-only"] = "static-weight-only"

    def to_json(self) -> dict[str, Any]:
        return {
            "cheeger": None if self.cheeger is None else self.cheeger.to_json(),
            "circuits": [c.to_json() for c in self.circuits],
            "donor_digest": self.donor_digest,
            "epistemic_tag": self.epistemic_tag,
            "forward_passes_used": self.forward_passes_used,
            "log_residual_amplification_bound": _canonical_zero(
                self.log_residual_amplification_bound
            ),
            "moe_geometry": [m.to_json() for m in self.moe_geometry],
            "residual_amplification_upper": (
                None
                if self.residual_amplification_upper is None
                else _canonical_zero(self.residual_amplification_upper)
            ),
            "schur_bounds": [s.to_json() for s in self.schur_bounds],
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_json())

    def to_markdown(self, *, max_chars: int = 20_000) -> str:
        def _fmt_opt(v: float | None) -> str:
            return "overflow" if v is None else f"{v:.4g}"

        lines = [
            f"# Static Circuit Dissection (epistemic_tag={self.epistemic_tag}; forward_passes=0)",
            f"donor_digest={_sanitize_md_cell(self.donor_digest)[:16]} "
            f"log_residual_amp={self.log_residual_amplification_bound:.4g}",
        ]
        if self.circuits:
            lines.extend(
                [
                    "",
                    "## Virtual Circuits",
                    "| circuit | kind | shape | s1 | erank | PR |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for c in self.circuits:
                er = "-" if c.effective_rank is None else f"{c.effective_rank:.3g}"
                pr = "-" if c.participation_ratio is None else f"{c.participation_ratio:.3g}"
                lines.append(
                    f"| {_sanitize_md_cell(c.name)} | {c.kind} | "
                    f"{c.virtual_shape[0]}x{c.virtual_shape[1]} | "
                    f"{_fmt_opt(c.spectral_norm)} | {er} | {pr} |"
                )
        if self.schur_bounds:
            lines.extend(
                [
                    "",
                    "## Schur Spectral Ceilings",
                    "| tensor | shape | ||W||_1 | ||W||_inf | schur | spectral_upper |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for s in self.schur_bounds:
                lines.append(
                    f"| {_sanitize_md_cell(s.name)} | {s.shape[0]}x{s.shape[1]} | "
                    f"{_fmt_opt(s.l1_induced)} | {_fmt_opt(s.linf_induced)} | "
                    f"{_fmt_opt(s.schur_spectral_upper)} | {_fmt_opt(s.spectral_upper)} |"
                )
        if self.moe_geometry:
            lines.extend(["", "## MoE Geometry"])
            for m in self.moe_geometry:
                lines.append(
                    f"- {_sanitize_md_cell(m.name)}: dead_experts={list(m.dead_experts)}, "
                    f"dup_experts={list(m.near_duplicate_expert_pairs)}, "
                    f"dead_router={list(m.dead_router_rows)}, "
                    f"dup_router={list(m.near_duplicate_router_pairs)}"
                )
        if self.cheeger is not None:
            ch = self.cheeger
            lines.extend(
                [
                    "",
                    "## Co-Activation Cheeger Conductance",
                    f"lambda_2={ch.lambda_2:.4g} sweep_phi={ch.sweep_conductance:.4g} "
                    f"modular={ch.is_modular} components={ch.n_connected_components}",
                ]
            )
        return _bound_markdown("\n".join(lines), max_chars)


def _effective_rank_from_sv(sv_scaled: NDArray[np.float64]) -> float | None:
    pos = sv_scaled[sv_scaled > 0.0]
    if pos.size == 0:
        return None
    total = float(math.fsum(pos.tolist()))
    if total <= 0.0 or not math.isfinite(total):
        return None
    p = pos / total
    ent = -math.fsum((p * np.log(p)).tolist())
    if not math.isfinite(ent):
        return None
    return _canonical_zero(max(1.0, math.exp(max(0.0, ent))))


def _participation_ratio_from_sv(sv_scaled: NDArray[np.float64]) -> float | None:
    pos = sv_scaled[sv_scaled > 0.0]
    if pos.size == 0:
        return None
    s_max = float(np.max(pos))
    if s_max <= 0.0:
        return None
    u = pos / s_max
    s2 = math.fsum((u * u).tolist())
    s4 = math.fsum(((u * u) * (u * u)).tolist())
    if s4 <= 0.0 or not math.isfinite(s4):
        return None
    return _canonical_zero(max(1.0, (s2 * s2) / s4))


def _dissect_virtual_circuit(
    donor: Donor,
    spec: VirtualCircuitSpec,
    *,
    top_k: int,
    seed: int,
) -> VirtualCircuitReport:
    # Step 1: stream left tensor, compress via thin QR without forming large products, evict view.
    mat_a = _stream_donor_matrix_f64(donor, spec.left_tensor)
    if spec.transpose_left:
        mat_a = np.ascontiguousarray(mat_a.T)
    m, r_a = int(mat_a.shape[0]), int(mat_a.shape[1])
    exp_a = _power2_exp(float(np.max(np.abs(mat_a))))
    scale_a = math.ldexp(1.0, exp_a) if exp_a != 0 else 1.0
    a_scaled = mat_a / scale_a if exp_a != 0 else mat_a
    del mat_a

    if spec.right_tensor is None:
        core = a_scaled
        exp_total = exp_a
        virtual_shape = (m, r_a)
    else:
        # Compress A = Q_A R_A when m > r_a so we never materialize (m, n).
        if m > r_a:
            _, r_factor_a = np.linalg.qr(a_scaled, mode="reduced")
        else:
            r_factor_a = a_scaled
        del a_scaled

        mat_b = _stream_donor_matrix_f64(donor, spec.right_tensor)
        if spec.transpose_right:
            mat_b = np.ascontiguousarray(mat_b.T)
        r_b, n = int(mat_b.shape[0]), int(mat_b.shape[1])
        if r_a != r_b:
            raise DonorError(
                f"VirtualCircuitSpec {spec.name!r}: incompatible inner dimensions "
                f"({m}, {r_a}) @ ({r_b}, {n})",
                code="donor.invalid",
                path=spec.name,
            )
        exp_b = _power2_exp(float(np.max(np.abs(mat_b))))
        scale_b = math.ldexp(1.0, exp_b) if exp_b != 0 else 1.0
        b_scaled = mat_b / scale_b if exp_b != 0 else mat_b
        del mat_b

        if n > r_b:
            _, r_factor_bt = np.linalg.qr(b_scaled.T, mode="reduced")
            r_factor_b = r_factor_bt.T
        else:
            r_factor_b = b_scaled
        del b_scaled

        core = r_factor_a @ r_factor_b
        exp_total = exp_a + exp_b
        virtual_shape = (m, n)

    core_m, core_n = int(core.shape[0]), int(core.shape[1])
    r_core = min(core_m, core_n)
    max_core = float(np.max(np.abs(core)))
    if max_core == 0.0:
        n_keep = min(top_k, r_core)
        return VirtualCircuitReport(
            name=spec.name,
            kind=spec.kind,
            virtual_shape=virtual_shape,
            core_shape=(core_m, core_n),
            svd_kind="exact",
            singular_values=(0.0,) * n_keep,
            spectral_norm=0.0,
            effective_rank=None,
            participation_ratio=None,
        )

    exp_c = _power2_exp(max_core)
    c_scale = math.ldexp(1.0, exp_c) if exp_c != 0 else 1.0
    core_norm = core / c_scale if exp_c != 0 else core
    total_exp = exp_total + exp_c

    if r_core <= max(4 * top_k, _EXACT_SVD_THRESHOLD):
        sv_scaled = np.linalg.svd(core_norm, compute_uv=False)
        sv_scaled = np.maximum(0.0, sv_scaled)
        svd_kind: Literal["exact", "randomized"] = "exact"
        erank = _effective_rank_from_sv(sv_scaled)
        pr = _participation_ratio_from_sv(sv_scaled)
        keep_sv = sv_scaled[: min(top_k, r_core)]
    else:
        # Lazy import to preserve off-POSIX zero eager `arah.donor.handle` import contract.
        from arah.donor.inspect import _randomized_svdvals

        svd_seed = _derive_seed(seed, "arah-dissect-svd-v1", spec.name)
        sv_t = _randomized_svdvals(
            torch.from_numpy(np.ascontiguousarray(core_norm)),
            k=top_k,
            oversampling=_RAND_SVD_OVERSAMPLING,
            n_iter=_RAND_SVD_N_ITER,
            svd_seed=svd_seed,
        )
        sv_scaled = np.sort(np.maximum(0.0, sv_t.numpy()))[::-1]
        svd_kind = "randomized"
        erank = None
        pr = _participation_ratio_from_sv(sv_scaled)
        keep_sv = sv_scaled

    sv_out = tuple(_ldexp_or_none(float(v), total_exp) for v in keep_sv.tolist())
    spec_norm: float | None = sv_out[0] if sv_out else 0.0
    return VirtualCircuitReport(
        name=spec.name,
        kind=spec.kind,
        virtual_shape=virtual_shape,
        core_shape=(core_m, core_n),
        svd_kind=svd_kind,
        singular_values=sv_out,
        spectral_norm=spec_norm,
        effective_rank=erank,
        participation_ratio=pr,
    )


def _dissect_schur_bound(donor: Donor, tensor_name: str) -> tuple[SchurBoundReport, float | None]:
    mat = _stream_donor_matrix_f64(donor, tensor_name)
    m, n = int(mat.shape[0]), int(mat.shape[1])
    max_abs = float(np.max(np.abs(mat)))
    if max_abs == 0.0:
        return (
            SchurBoundReport(
                name=tensor_name,
                shape=(m, n),
                l1_induced=0.0,
                linf_induced=0.0,
                schur_spectral_upper=0.0,
                frobenius_norm=0.0,
                spectral_upper=0.0,
            ),
            None,
        )
    exp_s = _power2_exp(max_abs)
    s = math.ldexp(1.0, exp_s) if exp_s != 0 else 1.0
    mat_s = mat / s if exp_s != 0 else mat
    abs_s = np.abs(mat_s)
    l1_s = float(np.max(np.sum(abs_s, axis=0)))
    linf_s = float(np.max(np.sum(abs_s, axis=1)))
    fro_s = math.sqrt(math.fsum((mat_s * mat_s).ravel().tolist()))
    schur_s = math.sqrt(l1_s * linf_s)
    spec_s = min(schur_s, fro_s)

    l1 = _ldexp_or_none(l1_s, exp_s)
    linf = _ldexp_or_none(linf_s, exp_s)
    schur = _ldexp_or_none(schur_s, exp_s)
    fro = _ldexp_or_none(fro_s, exp_s)
    spec = _ldexp_or_none(spec_s, exp_s)
    log_spec = _canonical_zero(math.log(spec_s) + float(exp_s) * math.log(2.0))
    return (
        SchurBoundReport(
            name=tensor_name,
            shape=(m, n),
            l1_induced=l1,
            linf_induced=linf,
            schur_spectral_upper=schur,
            frobenius_norm=fro,
            spectral_upper=spec,
        ),
        log_spec,
    )


def _dissect_moe_geometry(donor: Donor, spec: MoEGeometrySpec) -> MoEGeometryReport:
    mean_cos: float | None = None
    max_cos: float | None = None
    dead_router: list[int] = []
    dup_router: list[tuple[int, int]] = []

    if spec.router_name is not None:
        r_mat = _stream_donor_matrix_f64(donor, spec.router_name)
        n_rows = int(r_mat.shape[0])
        row_log_norms: list[float | None] = []
        row_unit_vecs: dict[int, NDArray[np.float64]] = {}
        for idx in range(n_rows):
            row = r_mat[idx]
            row_max = float(np.max(np.abs(row)))
            if row_max == 0.0:
                row_log_norms.append(None)
                continue
            exp_r = _power2_exp(row_max)
            s_r = math.ldexp(1.0, exp_r) if exp_r != 0 else 1.0
            row_s = row / s_r if exp_r != 0 else row
            norm_s = math.sqrt(math.fsum((row_s * row_s).tolist()))
            if norm_s == 0.0:
                row_log_norms.append(None)
                continue
            row_log_norms.append(math.log(norm_s) + float(exp_r) * math.log(2.0))
            row_unit_vecs[idx] = row_s / norm_s

        pos_r_logs = [ln for ln in row_log_norms if ln is not None]
        med_r_log = float(np.median(pos_r_logs)) if pos_r_logs else None
        log_dead_ratio = math.log(spec.dead_norm_ratio) if spec.dead_norm_ratio > 0.0 else None
        alive_rows: list[int] = []
        for idx in range(n_rows):
            ln = row_log_norms[idx]
            if ln is None or (
                med_r_log is not None
                and log_dead_ratio is not None
                and ln <= med_r_log + log_dead_ratio
            ):
                dead_router.append(idx)
            else:
                alive_rows.append(idx)
        if len(alive_rows) >= 2:
            unit = np.stack([row_unit_vecs[idx] for idx in alive_rows], axis=0)
            gram = np.clip(unit @ unit.T, -1.0, 1.0)
            off_vals: list[float] = []
            for a_i in range(len(alive_rows)):
                for b_i in range(a_i + 1, len(alive_rows)):
                    c_val = float(gram[a_i, b_i])
                    off_vals.append(c_val)
                    if c_val >= spec.duplicate_cosine_threshold:
                        dup_router.append((alive_rows[a_i], alive_rows[b_i]))
            mean_cos = _canonical_zero(math.fsum(off_vals) / float(len(off_vals)))
            max_cos = _canonical_zero(max(off_vals))

    # Stream one expert tensor at a time -> log Frobenius norm + compact orthonormal subspace.
    expert_ids = sorted(spec.expert_tensors)
    expert_log_fro: dict[int, float | None] = {}
    expert_bases: dict[int, NDArray[np.float64]] = {}
    for eid in expert_ids:
        mat = _stream_donor_matrix_f64(donor, spec.expert_tensors[eid])
        max_e = float(np.max(np.abs(mat)))
        if max_e == 0.0:
            expert_log_fro[eid] = None
            continue
        exp_e = _power2_exp(max_e)
        s = math.ldexp(1.0, exp_e) if exp_e != 0 else 1.0
        mat_s = mat / s if exp_e != 0 else mat
        fro_s = math.sqrt(math.fsum((mat_s * mat_s).ravel().tolist()))
        if fro_s == 0.0:
            expert_log_fro[eid] = None
            continue
        expert_log_fro[eid] = math.log(fro_s) + float(exp_e) * math.log(2.0)
        u, sv, _ = np.linalg.svd(mat_s, full_matrices=False)
        if sv.size > 0 and float(sv[0]) > 0.0:
            tol = max(mat.shape) * _F64_EPS * float(sv[0])
            eff_r = min(spec.subspace_rank, int(np.sum(sv > tol)))
            if eff_r > 0:
                expert_bases[eid] = np.ascontiguousarray(u[:, :eff_r], dtype=np.float64)

    pos_e_logs = [ln for ln in expert_log_fro.values() if ln is not None]
    med_e_log = float(np.median(pos_e_logs)) if pos_e_logs else None
    e_log_dead_ratio = math.log(spec.dead_norm_ratio) if spec.dead_norm_ratio > 0.0 else None
    dead_expert_list: list[int] = []
    for eid in expert_ids:
        ln = expert_log_fro[eid]
        if ln is None or (
            med_e_log is not None
            and e_log_dead_ratio is not None
            and ln <= med_e_log + e_log_dead_ratio
        ):
            dead_expert_list.append(eid)
    dead_experts = tuple(dead_expert_list)
    dead_set = set(dead_experts)
    alive_experts = [eid for eid in expert_ids if eid not in dead_set and eid in expert_bases]

    pair_angles: list[ExpertPairAngles] = []
    dup_experts: list[tuple[int, int]] = []
    for i_idx in range(len(alive_experts)):
        ei = alive_experts[i_idx]
        qi = expert_bases[ei]
        for j_idx in range(i_idx + 1, len(alive_experts)):
            ej = alive_experts[j_idx]
            qj = expert_bases[ej]
            if qi.shape[0] != qj.shape[0]:
                continue
            cos_sv = np.clip(np.linalg.svd(qi.T @ qj, compute_uv=False), 0.0, 1.0)
            angles = tuple(_canonical_zero(math.acos(float(c))) for c in cos_sv.tolist())
            min_ang = angles[0] if angles else math.pi / 2.0
            mean_ang = (
                _canonical_zero(math.fsum(angles) / float(len(angles))) if angles else math.pi / 2.0
            )
            overlap = (
                _canonical_zero(math.fsum((cos_sv * cos_sv).tolist()) / float(cos_sv.size))
                if cos_sv.size > 0
                else 0.0
            )
            pair_angles.append(
                ExpertPairAngles(
                    pair=(ei, ej),
                    principal_angles=angles,
                    min_principal_angle=min_ang,
                    mean_principal_angle=mean_ang,
                    subspace_overlap=overlap,
                )
            )
            if overlap >= spec.duplicate_cosine_threshold:
                dup_experts.append((ei, ej))

    return MoEGeometryReport(
        name=spec.name,
        mean_off_diag_router_cosine=mean_cos,
        max_off_diag_router_cosine=max_cos,
        dead_router_rows=tuple(dead_router),
        near_duplicate_router_pairs=tuple(dup_router),
        dead_experts=dead_experts,
        near_duplicate_expert_pairs=tuple(dup_experts),
        expert_pair_angles=tuple(pair_angles),
    )


def dissect_static_circuits(
    donor: Donor,
    *,
    circuits: Sequence[VirtualCircuitSpec] = (),
    schur_tensors: Sequence[str] | None = None,
    layer_groups: Sequence[Sequence[str]] | None = None,
    moe_specs: Sequence[MoEGeometrySpec] = (),
    coactivation_matrix: Any | None = None,
    modularity_threshold: float = 0.3,
    top_k: int = 16,
    seed: int = 0,
) -> StaticDissectionReport:
    """Zero-forward (0 VRAM) static circuit, Schur amplification, MoE, and Cheeger analysis.

    Streams one tensor at a time via :meth:`~arah.donor.Donor.view`, always evicting back to
    ``donor.resident_bytes() == 0``. Strictly tagged ``epistemic_tag="static-weight-only"``
    and ``forward_passes_used=0``.
    """
    d_handle = _check_donor_handle(donor, "dissect_static_circuits(donor=...)")
    _check_strict_int(top_k, "top_k", min_value=1)
    s_seed = _check_seed(seed, "seed")
    if d_handle.resident_bytes() != 0:
        raise DonorError(
            f"donor must have resident_bytes() == 0 before static dissection, "
            f"found {d_handle.resident_bytes()} live bytes",
            code="donor.resident_not_empty",
        )

    if isinstance(circuits, str | bytes | bytearray) or not isinstance(circuits, Sequence):
        raise DonorError("circuits must be a sequence of VirtualCircuitSpec", code="donor.invalid")
    for i, c in enumerate(circuits):
        if not isinstance(c, VirtualCircuitSpec):
            raise DonorError(
                f"circuits[{i}] must be VirtualCircuitSpec, got {type(c).__name__}",
                code="donor.invalid",
            )

    if isinstance(moe_specs, str | bytes | bytearray) or not isinstance(moe_specs, Sequence):
        raise DonorError("moe_specs must be a sequence of MoEGeometrySpec", code="donor.invalid")
    for i, m in enumerate(moe_specs):
        if not isinstance(m, MoEGeometrySpec):
            raise DonorError(
                f"moe_specs[{i}] must be MoEGeometrySpec, got {type(m).__name__}",
                code="donor.invalid",
            )

    if schur_tensors is None:
        schur_list = [n for n in d_handle.names() if len(d_handle.info(n).shape) >= 2]
    else:
        if isinstance(schur_tensors, str | bytes | bytearray) or not isinstance(
            schur_tensors, Sequence
        ):
            raise DonorError(
                "schur_tensors must be a sequence of tensor names or None", code="donor.invalid"
            )
        schur_list = [
            _check_utf8_str(n, f"schur_tensors[{i}]", allow_empty=False)
            for i, n in enumerate(schur_tensors)
        ]

    # Run analyses streaming one tensor at a time.
    circuit_reports = tuple(
        _dissect_virtual_circuit(d_handle, spec, top_k=top_k, seed=s_seed) for spec in circuits
    )

    schur_map: dict[str, tuple[SchurBoundReport, float | None]] = {}
    schur_reports_list: list[SchurBoundReport] = []
    schur_log_list: list[float | None] = []
    for tname in schur_list:
        if tname not in schur_map:
            sb, log_su = _dissect_schur_bound(d_handle, tname)
            schur_map[tname] = (sb, log_su)
            schur_reports_list.append(sb)
            schur_log_list.append(log_su)

    # Depth-L residual amplification upper bound: prod_{l=0}^{L-1} (1 + beta_l).
    block_log_betas: list[float | None] = []
    if layer_groups is not None:
        if isinstance(layer_groups, str | bytes | bytearray) or not isinstance(
            layer_groups, Sequence
        ):
            raise DonorError(
                "layer_groups must be a sequence of sequences of tensor names", code="donor.invalid"
            )
        for g_idx, grp in enumerate(layer_groups):
            if isinstance(grp, str | bytes | bytearray) or not isinstance(grp, Sequence) or not grp:
                raise DonorError(
                    f"layer_groups[{g_idx}] must be a non-empty sequence of tensor names",
                    code="donor.invalid",
                )
            log_beta_terms: list[float] = []
            zero_beta = False
            for tname in grp:
                t_s = _check_utf8_str(tname, f"layer_groups[{g_idx}]", allow_empty=False)
                if t_s not in schur_map:
                    sb, log_su = _dissect_schur_bound(d_handle, t_s)
                    schur_map[t_s] = (sb, log_su)
                    schur_reports_list.append(sb)
                    schur_log_list.append(log_su)
                _, log_su = schur_map[t_s]
                if log_su is None:
                    zero_beta = True
                else:
                    log_beta_terms.append(log_su)
            if zero_beta:
                block_log_betas.append(None)
            else:
                block_log_betas.append(math.fsum(log_beta_terms))
    else:
        block_log_betas = list(schur_log_list)

    log_amp_terms: list[float] = []
    for lb in block_log_betas:
        if lb is None:
            continue
        if lb > 37.0:
            log_amp_terms.append(lb)
        elif lb < -745.0:
            continue
        else:
            log_amp_terms.append(math.log1p(math.exp(lb)))
    log_amp = _canonical_zero(math.fsum(log_amp_terms))
    if log_amp <= _LOG_MAX_F64:
        try:
            exp_val = math.exp(log_amp)
            amp_upper: float | None = _canonical_zero(exp_val) if math.isfinite(exp_val) else None
        except OverflowError:
            amp_upper = None
    else:
        amp_upper = None

    moe_reports = tuple(_dissect_moe_geometry(d_handle, mspec) for mspec in moe_specs)
    cheeger_rep = (
        None
        if coactivation_matrix is None
        else cheeger_spectral_conductance(
            coactivation_matrix, modularity_threshold=modularity_threshold
        )
    )

    return StaticDissectionReport(
        donor_digest=d_handle.digest,
        circuits=circuit_reports,
        schur_bounds=tuple(schur_reports_list),
        residual_amplification_upper=amp_upper,
        log_residual_amplification_bound=log_amp,
        moe_geometry=moe_reports,
        cheeger=cheeger_rep,
        forward_passes_used=0,
        epistemic_tag="static-weight-only",
    )


# --------------------------------------------------------------------------- 3. ground_donors


@dataclass(frozen=True)
class GroundingEntry:
    """Exact LOO ridge grounding score for one ``(donor, layer)`` vs matched random control."""

    donor_name: str
    layer_name: str
    n_samples: int
    n_features: int
    best_lambda: float
    train_r2: float
    loo_mse: float
    loo_r2: float
    control_loo_mse: float
    control_loo_r2: float
    loo_mse_improvement: float
    loo_r2_improvement: float
    null_r2_floor: float
    effective_dof: float
    beats_random_control: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "beats_random_control": self.beats_random_control,
            "best_lambda": _canonical_zero(self.best_lambda),
            "control_loo_mse": _canonical_zero(self.control_loo_mse),
            "control_loo_r2": _canonical_zero(self.control_loo_r2),
            "donor_name": self.donor_name,
            "effective_dof": _canonical_zero(self.effective_dof),
            "layer_name": self.layer_name,
            "loo_mse": _canonical_zero(self.loo_mse),
            "loo_mse_improvement": _canonical_zero(self.loo_mse_improvement),
            "loo_r2": _canonical_zero(self.loo_r2),
            "loo_r2_improvement": _canonical_zero(self.loo_r2_improvement),
            "n_features": self.n_features,
            "n_samples": self.n_samples,
            "null_r2_floor": _canonical_zero(self.null_r2_floor),
            "train_r2": _canonical_zero(self.train_r2),
        }


@dataclass(frozen=True)
class GroundingReport:
    """Ranked multi-donor representation grounding report against matched random controls."""

    verdict: GroundingVerdict
    best_donor: str | None
    best_layer: str | None
    n_samples: int
    n_targets: int
    target_variance: float | None
    rankings: tuple[GroundingEntry, ...]
    epistemic_tag: Literal["local-slice-activated"] = "local-slice-activated"

    def to_json(self) -> dict[str, Any]:
        return {
            "best_donor": self.best_donor,
            "best_layer": self.best_layer,
            "epistemic_tag": self.epistemic_tag,
            "n_samples": self.n_samples,
            "n_targets": self.n_targets,
            "rankings": [r.to_json() for r in self.rankings],
            "target_variance": (
                None if self.target_variance is None else _canonical_zero(self.target_variance)
            ),
            "verdict": self.verdict,
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_json())


def _safe_r2(mse: float, denom_scaled: tuple[float, int]) -> float:
    var_s, var_exp = denom_scaled
    if var_s <= 0.0:
        return 1.0 if mse == 0.0 else 0.0
    if mse == 0.0:
        return 1.0
    m_mse, e_mse = math.frexp(mse)
    m_var, e_var = math.frexp(var_s)
    ratio = _ldexp_or_none(m_mse / m_var, e_mse - (e_var + var_exp))
    if ratio is None:
        return -sys.float_info.max
    return _canonical_zero(1.0 - ratio)


def ground_donors(
    donor_representations: Mapping[str, Mapping[str, Any]],
    practice_targets: Any,
    *,
    seed: int = 0,
    fit_intercept: bool = True,
    lambdas: float | Sequence[float] | None = None,
    min_improvement: float = 1e-6,
) -> GroundingReport:
    """Rank ``(donor, layer)`` representations by exact PRESS/LOO improvement over matched
    random-projection controls and the linear-smoother null ``R^2`` floor.

    Flags ``verdict="no_donor_carries_signal"`` whenever no layer beats its matched random
    control and smoother null floor.
    """
    if not isinstance(donor_representations, Mapping) or not donor_representations:
        raise DonorError(
            "donor_representations must be a non-empty mapping {donor: {layer: features}}",
            code="donor.invalid",
        )
    s_seed = _check_seed(seed, "seed")
    _check_strict_bool(fit_intercept, "fit_intercept")
    min_imp = _check_finite_float(min_improvement, "min_improvement", min_value=0.0)

    # Validate targets first (determine N and K).
    y_raw = _to_f64_array(practice_targets, "practice_targets")
    if y_raw.ndim == 1:
        y_arr = y_raw[:, None]
    elif y_raw.ndim == 2:
        y_arr = y_raw
    else:
        raise DonorError(
            f"practice_targets must be 1-D or 2-D, got shape {y_raw.shape}",
            code="donor.invalid",
        )
    n_samples, n_targets = int(y_arr.shape[0]), int(y_arr.shape[1])
    if n_samples < 3:
        raise DonorError(
            f"ground_donors requires at least 3 samples for LOO evaluation, got N={n_samples}",
            code="donor.invalid",
        )

    target_var_scaled = _safe_centered_mean_sq_scaled(y_arr, axis=0)
    target_var_s, target_var_exp = target_var_scaled
    target_var: float | None = _ldexp_or_none(target_var_s, target_var_exp)

    # Validate all donor/layer matrices before running fits.
    parsed: list[tuple[str, str, NDArray[np.float64]]] = []
    for raw_donor in sorted(donor_representations):
        d_name = _check_utf8_str(raw_donor, "donor name", allow_empty=False)
        layers = donor_representations[raw_donor]
        if not isinstance(layers, Mapping) or not layers:
            raise DonorError(
                f"donor_representations[{d_name!r}] must be a non-empty mapping",
                code="donor.invalid",
                path=d_name,
            )
        for raw_layer in sorted(layers):
            l_name = _check_utf8_str(raw_layer, f"layer name in {d_name!r}", allow_empty=False)
            x_mat = _as_2d_f64(layers[raw_layer], f"donor_representations[{d_name!r}][{l_name!r}]")
            if x_mat.shape[0] != n_samples:
                raise DonorError(
                    f"representation ({d_name!r}, {l_name!r}) has {x_mat.shape[0]} rows, "
                    f"expected {n_samples}",
                    code="donor.invalid",
                    path=f"{d_name}.{l_name}",
                )
            parsed.append((d_name, l_name, x_mat))

    entries: list[GroundingEntry] = []
    for d_name, l_name, x_mat in parsed:
        try:
            real_fit = ridge_fit(
                x_mat, y_arr, lambdas=lambdas, auto_loo=True, fit_intercept=fit_intercept
            )
            ctrl_seed = _derive_seed(s_seed, "arah-ground-ctrl-v1", d_name, l_name)
            x_ctrl_t = matched_random_overlay(
                torch.from_numpy(x_mat), seed=ctrl_seed, preserve_norm=True
            )
            ctrl_fit = ridge_fit(
                x_ctrl_t.numpy(), y_arr, lambdas=lambdas, auto_loo=True, fit_intercept=fit_intercept
            )
        except (FeedbackError, EvalError) as exc:
            raise DonorError(
                f"grounding fit failed for ({d_name!r}, {l_name!r}): {exc}",
                code="donor.ground_failed",
                path=f"{d_name}.{l_name}",
            ) from exc

        if real_fit.loo_mse is None or ctrl_fit.loo_mse is None:
            raise DonorError(
                f"singular LOO leverage for ({d_name!r}, {l_name!r})",
                code="donor.ground_singular",
                path=f"{d_name}.{l_name}",
            )

        real_loo_mse = _canonical_zero(real_fit.loo_mse)
        ctrl_loo_mse = _canonical_zero(ctrl_fit.loo_mse)
        real_loo_r2 = _safe_r2(real_loo_mse, target_var_scaled)
        ctrl_loo_r2 = _safe_r2(ctrl_loo_mse, target_var_scaled)
        real_train_r2 = _safe_r2(real_fit.train_mse, target_var_scaled)
        mse_imp = _canonical_zero(ctrl_loo_mse - real_loo_mse)
        r2_imp = _canonical_zero(real_loo_r2 - ctrl_loo_r2)

        null_floor = _canonical_zero(real_fit.null_r2_floor)

        beats = (
            target_var_s > 0.0
            and r2_imp > min_imp
            and mse_imp > 0.0
            and real_loo_r2 > 0.0
            and real_train_r2 > null_floor
        )
        entries.append(
            GroundingEntry(
                donor_name=d_name,
                layer_name=l_name,
                n_samples=n_samples,
                n_features=int(x_mat.shape[1]),
                best_lambda=_canonical_zero(real_fit.best_lambda),
                train_r2=real_train_r2,
                loo_mse=real_loo_mse,
                loo_r2=real_loo_r2,
                control_loo_mse=ctrl_loo_mse,
                control_loo_r2=ctrl_loo_r2,
                loo_mse_improvement=mse_imp,
                loo_r2_improvement=r2_imp,
                null_r2_floor=null_floor,
                effective_dof=_canonical_zero(real_fit.effective_dof),
                beats_random_control=beats,
            )
        )

    entries.sort(
        key=lambda e: (
            -int(e.beats_random_control),
            -e.loo_r2_improvement,
            -e.loo_r2,
            e.loo_mse,
            e.donor_name,
            e.layer_name,
        )
    )
    if entries and entries[0].beats_random_control:
        verdict: GroundingVerdict = "signal_grounded"
        best_d: str | None = entries[0].donor_name
        best_l: str | None = entries[0].layer_name
    else:
        verdict = "no_donor_carries_signal"
        best_d = None
        best_l = None

    return GroundingReport(
        verdict=verdict,
        best_donor=best_d,
        best_layer=best_l,
        n_samples=n_samples,
        n_targets=n_targets,
        target_variance=target_var,
        rankings=tuple(entries),
        epistemic_tag="local-slice-activated",
    )


# ----------------------------------------------------------------- 4. Cross-Tokenizer Alignment


@dataclass(frozen=True)
class AlignedAnchor:
    """One shared UTF-8 byte-span anchor mapping token indices in donor A and donor B."""

    byte_span: tuple[int, int]
    donor_a_indices: tuple[int, ...]
    donor_b_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.byte_span) is not tuple or len(self.byte_span) != 2:
            raise DonorError(
                f"AlignedAnchor.byte_span must be a (start, end) tuple, got {self.byte_span!r}",
                code="donor.invalid",
            )
        s = _check_strict_int(self.byte_span[0], "AlignedAnchor.byte_span[0]", min_value=0)
        e = _check_strict_int(self.byte_span[1], "AlignedAnchor.byte_span[1]", min_value=1)
        if e <= s:
            raise DonorError(
                f"AlignedAnchor.byte_span must satisfy start < end, got ({s}, {e})",
                code="donor.invalid",
            )
        for field_name, idxs in (
            ("donor_a_indices", self.donor_a_indices),
            ("donor_b_indices", self.donor_b_indices),
        ):
            if type(idxs) is not tuple or not idxs:
                raise DonorError(
                    f"AlignedAnchor.{field_name} must be a non-empty tuple of ints",
                    code="donor.invalid",
                )
            for i, idx in enumerate(idxs):
                _check_strict_int(idx, f"AlignedAnchor.{field_name}[{i}]", min_value=0)

    def to_json(self) -> dict[str, Any]:
        return {
            "byte_span": list(self.byte_span),
            "donor_a_indices": list(self.donor_a_indices),
            "donor_b_indices": list(self.donor_b_indices),
        }


@dataclass(frozen=True)
class CrossTokenizerAlignment:
    """Cross-tokenizer UTF-8 byte-span / word-boundary anchor alignment and pooled tensors."""

    anchors: tuple[AlignedAnchor, ...]
    pooling: PoolingMode
    aligned_a: NDArray[np.float64] | None = None
    aligned_b: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        if type(self.anchors) is not tuple or not self.anchors:
            raise DonorError(
                "CrossTokenizerAlignment.anchors must be a non-empty tuple of AlignedAnchor",
                code="donor.invalid",
            )
        for i, anc in enumerate(self.anchors):
            if not isinstance(anc, AlignedAnchor):
                raise DonorError(
                    f"CrossTokenizerAlignment.anchors[{i}] must be AlignedAnchor, "
                    f"got {type(anc).__name__}",
                    code="donor.invalid",
                )
        if type(self.pooling) is not str or self.pooling not in _POOLING_MODES:
            raise DonorError(
                f"CrossTokenizerAlignment.pooling must be one of {sorted(_POOLING_MODES)}, "
                f"got {self.pooling!r}",
                code="donor.invalid",
            )
        if (self.aligned_a is None) != (self.aligned_b is None):
            raise DonorError(
                "CrossTokenizerAlignment.aligned_a and aligned_b must both be set or both be None",
                code="donor.invalid",
            )
        if self.aligned_a is not None and self.aligned_b is not None:
            for fname, arr in (("aligned_a", self.aligned_a), ("aligned_b", self.aligned_b)):
                if (
                    not isinstance(arr, np.ndarray)
                    or arr.ndim != 2
                    or arr.shape[0] != len(self.anchors)
                ):
                    raise DonorError(
                        f"CrossTokenizerAlignment.{fname} must be a 2-D ndarray with "
                        f"{len(self.anchors)} rows",
                        code="donor.invalid",
                    )
                if arr.shape[1] < 1 or arr.dtype.kind != "f" or not bool(np.all(np.isfinite(arr))):
                    raise DonorError(
                        f"CrossTokenizerAlignment.{fname} must be a non-empty finite float array",
                        code="donor.invalid",
                    )

    def pool(
        self,
        donor_a_reprs: Any,
        donor_b_reprs: Any,
        *,
        pooling: PoolingMode | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Pool token representations ``(T_a, d_a)`` and ``(T_b, d_b)`` over ``self.anchors``."""
        mode = self.pooling if pooling is None else pooling
        if type(mode) is not str or mode not in _POOLING_MODES:
            raise DonorError(
                f"pooling must be one of {sorted(_POOLING_MODES)}, got {mode!r}",
                code="donor.invalid",
            )
        ra = _as_2d_f64(donor_a_reprs, "donor_a_reprs")
        rb = _as_2d_f64(donor_b_reprs, "donor_b_reprs")
        max_a = max(idx for a in self.anchors for idx in a.donor_a_indices)
        max_b = max(idx for a in self.anchors for idx in a.donor_b_indices)
        if max_a >= ra.shape[0]:
            raise DonorError(
                f"donor_a_reprs has {ra.shape[0]} tokens, need > {max_a}",
                code="donor.invalid",
            )
        if max_b >= rb.shape[0]:
            raise DonorError(
                f"donor_b_reprs has {rb.shape[0]} tokens, need > {max_b}",
                code="donor.invalid",
            )

        out_a = np.empty((len(self.anchors), ra.shape[1]), dtype=np.float64)
        out_b = np.empty((len(self.anchors), rb.shape[1]), dtype=np.float64)
        for k, anc in enumerate(self.anchors):
            sl_a = ra[list(anc.donor_a_indices)]
            sl_b = rb[list(anc.donor_b_indices)]
            if mode == "mean":
                out_a[k] = _safe_mean(sl_a, axis=0)
                out_b[k] = _safe_mean(sl_b, axis=0)
            elif mode == "sum":
                with np.errstate(over="ignore", invalid="ignore"):
                    sum_a = np.sum(sl_a, axis=0)
                    sum_b = np.sum(sl_b, axis=0)
                if not (bool(np.all(np.isfinite(sum_a))) and bool(np.all(np.isfinite(sum_b)))):
                    raise DonorError(
                        f"sum pooling overflowed float64 at anchor {k}",
                        code="donor.overflow",
                    )
                out_a[k] = sum_a
                out_b[k] = sum_b
            else:
                out_a[k] = sl_a[-1]
                out_b[k] = sl_b[-1]
        out_a.setflags(write=False)
        out_b.setflags(write=False)
        return out_a, out_b

    def to_json(self) -> dict[str, Any]:
        return {
            "anchors": [a.to_json() for a in self.anchors],
            "n_anchors": len(self.anchors),
            "pooling": self.pooling,
        }


def _validate_spans(spans: object, what: str) -> list[tuple[int, int]]:
    if isinstance(spans, str | bytes | bytearray) or not isinstance(spans, Sequence) or not spans:
        raise DonorError(
            f"{what} must be a non-empty sequence of (start_byte, end_byte) pairs",
            code="donor.invalid",
        )
    out: list[tuple[int, int]] = []
    prev_end = -1
    for i, item in enumerate(spans):
        if (
            isinstance(item, str | bytes | bytearray)
            or not isinstance(item, Sequence)
            or len(item) != 2
        ):
            raise DonorError(
                f"{what}[{i}] must be a (start_byte, end_byte) pair, got {item!r}",
                code="donor.invalid",
            )
        s = _check_strict_int(item[0], f"{what}[{i}][0]", min_value=0)
        e = _check_strict_int(item[1], f"{what}[{i}][1]", min_value=1)
        if e <= s:
            raise DonorError(
                f"{what}[{i}] must satisfy start < end, got ({s}, {e})",
                code="donor.invalid",
            )
        if s < prev_end:
            raise DonorError(
                f"{what}[{i}] ({s}, {e}) overlaps or is unsorted after previous end {prev_end}",
                code="donor.invalid",
            )
        out.append((s, e))
        prev_end = e
    return out


def align_cross_tokenizer_anchors(
    donor_a_spans: Sequence[tuple[int, int]],
    donor_b_spans: Sequence[tuple[int, int]],
    *,
    donor_a_reprs: Any | None = None,
    donor_b_reprs: Any | None = None,
    pooling: PoolingMode = "mean",
    word_boundaries: Sequence[tuple[int, int]] | None = None,
) -> CrossTokenizerAlignment:
    """Align two heterogeneous tokenizers over shared UTF-8 byte-span / word-boundary anchors.

    When ``word_boundaries`` is omitted, finds the exact finest partition of shared byte
    boundaries where consecutive token groups from A and B span identical ``[start, end)``
    UTF-8 byte intervals. When ``donor_a_reprs`` and ``donor_b_reprs`` are provided, also
    pools them into aligned ``(M, d_a)`` and ``(M, d_b)`` matrices.
    """
    if type(pooling) is not str or pooling not in _POOLING_MODES:
        raise DonorError(
            f"pooling must be one of {sorted(_POOLING_MODES)}, got {pooling!r}",
            code="donor.invalid",
        )
    if (donor_a_reprs is None) != (donor_b_reprs is None):
        raise DonorError(
            "donor_a_reprs and donor_b_reprs must both be provided or both be None",
            code="donor.invalid",
        )

    sa = _validate_spans(donor_a_spans, "donor_a_spans")
    sb = _validate_spans(donor_b_spans, "donor_b_spans")

    anchors: list[AlignedAnchor] = []
    if word_boundaries is not None:
        wb = _validate_spans(word_boundaries, "word_boundaries")
        for ws, we in wb:
            a_idx = tuple(i for i, (s, e) in enumerate(sa) if s < we and e > ws)
            b_idx = tuple(j for j, (s, e) in enumerate(sb) if s < we and e > ws)
            if a_idx and b_idx:
                anchors.append(
                    AlignedAnchor(byte_span=(ws, we), donor_a_indices=a_idx, donor_b_indices=b_idx)
                )
    else:
        i = 0
        j = 0
        na, nb = len(sa), len(sb)
        while i < na and j < nb:
            if sa[i][0] < sb[j][0]:
                i += 1
                continue
            if sb[j][0] < sa[i][0]:
                j += 1
                continue
            # Matched start boundary! Advance both pointers until end boundaries coincide.
            start_b = sa[i][0]
            a_grp = [i]
            b_grp = [j]
            end_a = sa[i][1]
            end_b = sb[j][1]
            i += 1
            j += 1
            matched = end_a == end_b
            while not matched:
                if end_a < end_b:
                    if i >= na or sa[i][0] != end_a:
                        break
                    a_grp.append(i)
                    end_a = sa[i][1]
                    i += 1
                else:
                    if j >= nb or sb[j][0] != end_b:
                        break
                    b_grp.append(j)
                    end_b = sb[j][1]
                    j += 1
                matched = end_a == end_b
            if matched:
                anchors.append(
                    AlignedAnchor(
                        byte_span=(start_b, end_a),
                        donor_a_indices=tuple(a_grp),
                        donor_b_indices=tuple(b_grp),
                    )
                )

    if not anchors:
        raise DonorError(
            "no shared UTF-8 byte-span anchors found between donor_a_spans and donor_b_spans",
            code="donor.alignment_empty",
        )

    plan = CrossTokenizerAlignment(anchors=tuple(anchors), pooling=pooling)
    if donor_a_reprs is not None and donor_b_reprs is not None:
        ra = _as_2d_f64(donor_a_reprs, "donor_a_reprs")
        rb = _as_2d_f64(donor_b_reprs, "donor_b_reprs")
        if ra.shape[0] != len(sa):
            raise DonorError(
                f"donor_a_reprs rows ({ra.shape[0]}) must match len(donor_a_spans) ({len(sa)})",
                code="donor.invalid",
            )
        if rb.shape[0] != len(sb):
            raise DonorError(
                f"donor_b_reprs rows ({rb.shape[0]}) must match len(donor_b_spans) ({len(sb)})",
                code="donor.invalid",
            )
        al_a, al_b = plan.pool(ra, rb, pooling=pooling)
        return CrossTokenizerAlignment(
            anchors=plan.anchors, pooling=pooling, aligned_a=al_a, aligned_b=al_b
        )
    return plan


# --------------------------------------------------------------------------- 5. compare_donors


def _debiased_hsic_linear(
    x_centered: NDArray[np.float64], y_centered: NDArray[np.float64]
) -> float:
    """Song et al. (2012) unbiased HSIC_1 estimator for linear kernels (requires N >= 4)."""
    n = int(x_centered.shape[0])
    sx = _power2_scale(float(np.max(np.abs(x_centered))))
    sy = _power2_scale(float(np.max(np.abs(y_centered))))
    xs = x_centered / sx if sx != 1.0 else x_centered
    ys = y_centered / sy if sy != 1.0 else y_centered

    k_mat = xs @ xs.T
    l_mat = ys @ ys.T
    np.fill_diagonal(k_mat, 0.0)
    np.fill_diagonal(l_mat, 0.0)

    term1 = math.fsum((k_mat * l_mat).ravel().tolist())
    k_sum = math.fsum(k_mat.ravel().tolist())
    l_sum = math.fsum(l_mat.ravel().tolist())
    term2 = (k_sum * l_sum) / float((n - 1) * (n - 2))
    k_row = np.sum(k_mat, axis=1)
    l_row = np.sum(l_mat, axis=1)
    term3 = 2.0 * math.fsum((k_row * l_row).tolist()) / float(n - 2)
    return (term1 + term2 - term3) / float(n * (n - 3))


def _debiased_linear_cka(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Unbiased linear CKA (Kornblith et al. 2019 / Song et al. 2012)."""
    xc = _scale_and_center(x)
    yc = _scale_and_center(y)
    if float(np.max(np.abs(xc))) == 0.0 or float(np.max(np.abs(yc))) == 0.0:
        return 0.0
    hsic_xy = _debiased_hsic_linear(xc, yc)
    hsic_xx = _debiased_hsic_linear(xc, xc)
    hsic_yy = _debiased_hsic_linear(yc, yc)
    if hsic_xx <= 0.0 or hsic_yy <= 0.0:
        return 0.0
    val = hsic_xy / math.sqrt(hsic_xx * hsic_yy)
    if not math.isfinite(val):
        return 0.0
    return _canonical_zero(max(-1.0, min(1.0, val)))


def _canonical_principal_angles(
    x: NDArray[np.float64], y: NDArray[np.float64]
) -> tuple[float, ...]:
    xc = _scale_and_center(x)
    yc = _scale_and_center(y)
    if float(np.max(np.abs(xc))) == 0.0 or float(np.max(np.abs(yc))) == 0.0:
        return ()
    sx = _power2_scale(float(np.max(np.abs(xc))))
    sy = _power2_scale(float(np.max(np.abs(yc))))
    ux, sv_x, _ = np.linalg.svd(xc / sx, full_matrices=False)
    uy, sv_y, _ = np.linalg.svd(yc / sy, full_matrices=False)
    rx = int(np.sum(sv_x > max(xc.shape) * _F64_EPS * float(sv_x[0])))
    ry = int(np.sum(sv_y > max(yc.shape) * _F64_EPS * float(sv_y[0])))
    if rx == 0 or ry == 0:
        return ()
    cos_vals = np.clip(np.linalg.svd(ux[:, :rx].T @ uy[:, :ry], compute_uv=False), 0.0, 1.0)
    return tuple(_canonical_zero(math.acos(float(c))) for c in cos_vals.tolist())


def _pad_to_dim(mat: NDArray[np.float64], d_target: int) -> NDArray[np.float64]:
    if mat.shape[1] == d_target:
        return mat
    out = np.zeros((mat.shape[0], d_target), dtype=np.float64)
    out[:, : mat.shape[1]] = mat
    return out


@dataclass(frozen=True)
class PairwiseDonorComparison:
    """Pairwise CKA, principal angles, Procrustes residuals, and Theorem 5 decoupling check."""

    donor_a: str
    donor_b: str
    debiased_cka: float
    principal_angles: tuple[float, ...]
    direct_transfer_mse: float | None
    direct_transfer_rel_error: float
    procrustes_residual_mse: float | None
    procrustes_rel_error: float
    scaled_procrustes_scale: float | None
    scaled_procrustes_mse: float | None
    scaled_procrustes_rel_error: float
    cka_direct_transfer_decoupling_warning: bool
    decoupling_note: str | None

    def to_json(self) -> dict[str, Any]:
        return {
            "cka_direct_transfer_decoupling_warning": self.cka_direct_transfer_decoupling_warning,
            "debiased_cka": _canonical_zero(self.debiased_cka),
            "decoupling_note": self.decoupling_note,
            "direct_transfer_mse": (
                None
                if self.direct_transfer_mse is None
                else _canonical_zero(self.direct_transfer_mse)
            ),
            "direct_transfer_rel_error": _canonical_zero(self.direct_transfer_rel_error),
            "donor_a": self.donor_a,
            "donor_b": self.donor_b,
            "principal_angles": [_canonical_zero(a) for a in self.principal_angles],
            "procrustes_rel_error": _canonical_zero(self.procrustes_rel_error),
            "procrustes_residual_mse": (
                None
                if self.procrustes_residual_mse is None
                else _canonical_zero(self.procrustes_residual_mse)
            ),
            "scaled_procrustes_mse": (
                None
                if self.scaled_procrustes_mse is None
                else _canonical_zero(self.scaled_procrustes_mse)
            ),
            "scaled_procrustes_rel_error": _canonical_zero(self.scaled_procrustes_rel_error),
            "scaled_procrustes_scale": (
                None
                if self.scaled_procrustes_scale is None
                else _canonical_zero(self.scaled_procrustes_scale)
            ),
        }


@dataclass(frozen=True)
class CapabilityComparison:
    """Per-capability marginal information gain, Bayes-conflict floor, and graft verdict."""

    name: str
    classification: CapabilityClassification
    bayes_conflict_floor: float | None
    normalized_bayes_conflict: float | None
    solo_loo_r2: Mapping[str, float]
    joint_loo_r2: float
    marginal_info_gain: Mapping[str, float]

    def to_json(self) -> dict[str, Any]:
        return {
            "bayes_conflict_floor": (
                None
                if self.bayes_conflict_floor is None
                else _canonical_zero(self.bayes_conflict_floor)
            ),
            "classification": self.classification,
            "joint_loo_r2": _canonical_zero(self.joint_loo_r2),
            "marginal_info_gain": {
                k: _canonical_zero(v) for k, v in sorted(self.marginal_info_gain.items())
            },
            "name": self.name,
            "normalized_bayes_conflict": (
                None
                if self.normalized_bayes_conflict is None
                else _canonical_zero(self.normalized_bayes_conflict)
            ),
            "solo_loo_r2": {k: _canonical_zero(v) for k, v in sorted(self.solo_loo_r2.items())},
        }


@dataclass(frozen=True)
class ComparativeDissectionReport:
    """Cross-family comparative dissection report and bounded LLM mechanistic brief."""

    donor_names: tuple[str, ...]
    n_samples: int
    pairwise: tuple[PairwiseDonorComparison, ...]
    capabilities: tuple[CapabilityComparison, ...]
    warnings: tuple[str, ...]
    epistemic_tag: Literal["local-slice-activated"] = "local-slice-activated"

    def to_json(self) -> dict[str, Any]:
        return {
            "capabilities": [c.to_json() for c in self.capabilities],
            "donor_names": list(self.donor_names),
            "epistemic_tag": self.epistemic_tag,
            "n_samples": self.n_samples,
            "pairwise": [p.to_json() for p in self.pairwise],
            "warnings": list(self.warnings),
        }

    @property
    def digest(self) -> str:
        return canonical_digest(self.to_json())

    def to_markdown(self, *, max_chars: int = 20_000) -> str:
        def _fmt_opt(v: float | None) -> str:
            return "overflow" if v is None else f"{v:.4g}"

        donors_s = ",".join(_sanitize_md_cell(d) for d in self.donor_names)
        lines = [
            (
                f"# Cross-Family Comparative Dissection "
                f"(epistemic_tag={self.epistemic_tag}; NOT full-model verified)"
            ),
            f"donors={donors_s} n_samples={self.n_samples}",
        ]
        if self.pairwise:
            lines.extend(
                [
                    "",
                    "## Pairwise Geometry",
                    (
                        "| pair | debiased_cka | direct_rel | proc_rel | "
                        "scaled_proc_rel | scale | decoupling_warn |"
                    ),
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for p in self.pairwise:
                pair_s = f"{_sanitize_md_cell(p.donor_a)} vs {_sanitize_md_cell(p.donor_b)}"
                lines.append(
                    f"| {pair_s} | {p.debiased_cka:.4f} | {p.direct_transfer_rel_error:.4g} | "
                    f"{p.procrustes_rel_error:.4g} | {p.scaled_procrustes_rel_error:.4g} | "
                    f"{_fmt_opt(p.scaled_procrustes_scale)} | "
                    f"{p.cka_direct_transfer_decoupling_warning} |"
                )
        if self.capabilities:
            lines.extend(
                [
                    "",
                    "## Probe Capabilities",
                    "| capability | verdict | bayes_conflict | joint_loo_r2 | marginal_gain |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for c in self.capabilities:
                gains = ", ".join(
                    f"{_sanitize_md_cell(k)}:{v:+.3f}"
                    for k, v in sorted(c.marginal_info_gain.items())
                )
                lines.append(
                    f"| {_sanitize_md_cell(c.name)} | {c.classification} | "
                    f"{_fmt_opt(c.bayes_conflict_floor)} | {c.joint_loo_r2:.4f} | {gains} |"
                )
        if self.warnings:
            lines.extend(["", "## Warnings"])
            for w in self.warnings:
                lines.append(f"- {_sanitize_md_cell(w)}")
        return _bound_markdown("\n".join(lines), max_chars)


def _ridge_predict_and_loo_r2(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    target_var_scaled: tuple[float, int],
) -> tuple[float, NDArray[np.float64]]:
    try:
        fit = ridge_fit(x, y, auto_loo=True, fit_intercept=True)
    except (FeedbackError, EvalError) as exc:
        raise DonorError(
            f"comparative ridge probe failed: {exc}", code="donor.compare_failed"
        ) from exc
    if fit.loo_mse is None:
        raise DonorError(
            "singular LOO leverage in comparative ridge probe", code="donor.compare_failed"
        )
    w = fit.weights.detach().cpu().numpy()
    if w.ndim == 1:
        w = w[:, None]
    y_hat = x @ w
    if fit.intercept is not None:
        b = fit.intercept.detach().cpu().numpy()
        y_hat = y_hat + b.reshape(1, -1)
    return _safe_r2(fit.loo_mse, target_var_scaled), y_hat


def compare_donors(
    donor_representations: Mapping[str, Any],
    *,
    probe_targets: Mapping[str, Any] | Any | None = None,
    donor_predictions: Mapping[str, Mapping[str, Any]] | None = None,
    conflict_weights: Sequence[float] | None = None,
    cka_high_threshold: float = 0.8,
    direct_transfer_warn_threshold: float = 0.25,
    conflict_threshold: float = 0.15,
    complementarity_threshold: float = 0.02,
) -> ComparativeDissectionReport:
    """Compare ``>= 2`` aligned donor representations across CKA, principal angles, Procrustes
    gauge transport, marginal information gain, and multi-target Bayes conflict."""
    if not isinstance(donor_representations, Mapping) or len(donor_representations) < 2:
        raise DonorError(
            "compare_donors requires a mapping of at least 2 donors",
            code="donor.invalid",
        )
    cka_hi = _check_finite_float(
        cka_high_threshold, "cka_high_threshold", min_value=0.0, max_value=1.0
    )
    dir_warn = _check_finite_float(
        direct_transfer_warn_threshold, "direct_transfer_warn_threshold", min_value=0.0
    )
    conf_thresh = _check_finite_float(conflict_threshold, "conflict_threshold", min_value=0.0)
    comp_thresh = _check_finite_float(
        complementarity_threshold, "complementarity_threshold", min_value=0.0
    )

    donor_names = tuple(
        _check_utf8_str(k, "donor name", allow_empty=False) for k in sorted(donor_representations)
    )
    reps: dict[str, NDArray[np.float64]] = {}
    n_samples: int | None = None
    for name in donor_names:
        mat = _as_2d_f64(donor_representations[name], f"donor_representations[{name!r}]")
        if n_samples is None:
            n_samples = int(mat.shape[0])
        elif mat.shape[0] != n_samples:
            raise DonorError(
                f"donor {name!r} has {mat.shape[0]} rows, expected {n_samples}",
                code="donor.invalid",
                path=name,
            )
        reps[name] = mat
    assert n_samples is not None
    if n_samples < 4:
        raise DonorError(
            f"compare_donors requires at least 4 aligned samples for debiased CKA, "
            f"got N={n_samples}",
            code="donor.invalid",
        )

    m_donors = len(donor_names)
    if conflict_weights is None:
        pi_weights = [1.0 / float(m_donors)] * m_donors
        pi_norm = np.full(m_donors, 1.0 / float(m_donors), dtype=np.float64)
    else:
        if isinstance(conflict_weights, str | bytes | bytearray) or not isinstance(
            conflict_weights, Sequence | np.ndarray
        ):
            raise DonorError(
                "conflict_weights must be a 1-D sequence of positive numbers", code="donor.invalid"
            )
        pi_arr = _to_f64_array(conflict_weights, "conflict_weights")
        if pi_arr.ndim != 1 or pi_arr.size != m_donors or bool(np.any(pi_arr < 0.0)):
            raise DonorError(
                f"conflict_weights must have length {m_donors} with nonnegative entries "
                "and positive sum",
                code="donor.invalid",
            )
        pi_max = float(np.max(pi_arr))
        if pi_max <= 0.0:
            raise DonorError(
                f"conflict_weights must have length {m_donors} with nonnegative entries "
                "and positive sum",
                code="donor.invalid",
            )
        pi_scale = _power2_scale(pi_max)
        pi_scaled = pi_arr / pi_scale if pi_scale != 1.0 else pi_arr
        pi_sum = float(math.fsum(pi_scaled.tolist()))
        pi_norm = pi_scaled / pi_sum
        pi_weights = pi_norm.tolist()

    # Validate donor_predictions upfront before running pairwise work.
    if donor_predictions is not None:
        if probe_targets is None:
            raise DonorError(
                "donor_predictions cannot be provided when probe_targets is None",
                code="donor.invalid",
            )
        if not isinstance(donor_predictions, Mapping):
            raise DonorError("donor_predictions must be a mapping or None", code="donor.invalid")

    cap_items: list[tuple[str, Any]] = []
    if probe_targets is not None:
        if isinstance(probe_targets, Mapping):
            if not probe_targets:
                raise DonorError("probe_targets mapping must be non-empty", code="donor.invalid")
            cap_items = [
                (_check_utf8_str(k, "capability name", allow_empty=False), probe_targets[k])
                for k in sorted(probe_targets)
            ]
        else:
            cap_items = [("default", probe_targets)]

        if donor_predictions is not None:
            cap_map = dict(cap_items)
            for raw_cap_k, raw_pred_map in donor_predictions.items():
                cap_k = _check_utf8_str(
                    raw_cap_k, "donor_predictions capability name", allow_empty=False
                )
                if cap_k not in cap_map:
                    raise DonorError(
                        f"donor_predictions contains unknown capability {cap_k!r}; "
                        f"expected subset of {sorted(cap_map)}",
                        code="donor.invalid",
                        path=cap_k,
                    )
                if isinstance(cap_map[cap_k], Mapping):
                    raise DonorError(
                        f"donor_predictions[{cap_k!r}] cannot be combined with per-donor "
                        f"probe_targets[{cap_k!r}]",
                        code="donor.invalid",
                        path=cap_k,
                    )
                if not isinstance(raw_pred_map, Mapping):
                    raise DonorError(
                        f"donor_predictions[{cap_k!r}] must map every donor name",
                        code="donor.invalid",
                        path=cap_k,
                    )
                for raw_d in raw_pred_map:
                    _check_utf8_str(
                        raw_d, f"donor_predictions[{cap_k!r}] donor name", allow_empty=False
                    )
                if set(raw_pred_map.keys()) != set(donor_names):
                    raise DonorError(
                        f"donor_predictions[{cap_k!r}] keys must match donor_names "
                        f"{list(donor_names)}",
                        code="donor.invalid",
                        path=cap_k,
                    )

    # 1. Pairwise geometry: debiased CKA, principal angles, orthogonal & scaled Procrustes.
    pairwise: list[PairwiseDonorComparison] = []
    warnings_list: list[str] = []

    for i in range(m_donors):
        da = donor_names[i]
        xa = reps[da]
        for j in range(i + 1, m_donors):
            db = donor_names[j]
            xb = reps[db]
            cka = _debiased_linear_cka(xa, xb)
            angles = _canonical_principal_angles(xa, xb)

            d_max = max(int(xa.shape[1]), int(xb.shape[1]))
            a_pad = _pad_to_dim(xa, d_max)
            b_pad = _pad_to_dim(xb, d_max)

            max_a = float(np.max(np.abs(a_pad)))
            max_b = float(np.max(np.abs(b_pad)))
            exp_a = _power2_exp(max_a)
            exp_b = _power2_exp(max_b)
            sa = math.ldexp(1.0, exp_a) if exp_a != 0 else 1.0
            sb = math.ldexp(1.0, exp_b) if exp_b != 0 else 1.0
            a_s = a_pad / sa if exp_a != 0 else a_pad
            b_s = b_pad / sb if exp_b != 0 else b_pad
            a_s_fro = _safe_fro_norm(a_s)
            b_s_fro = _safe_fro_norm(b_s)

            direct_mse: float | None
            proc_mse: float | None
            s_star: float | None
            sproc_mse: float | None
            if max_a == 0.0 and max_b == 0.0:
                direct_mse = 0.0
                direct_rel = 0.0
                proc_mse = 0.0
                proc_rel = 0.0
                s_star = 1.0
                sproc_mse = 0.0
                sproc_rel = 0.0
            else:
                if max_a > 0.0 and max_b > 0.0:
                    exp_ref = max(exp_a, exp_b)
                elif max_a > 0.0:
                    exp_ref = exp_a
                else:
                    exp_ref = exp_b

                a_shift = math.ldexp(1.0, exp_a - exp_ref) if max_a > 0.0 else 0.0
                b_shift = math.ldexp(1.0, exp_b - exp_ref) if max_b > 0.0 else 0.0
                a_ref = a_s * a_shift if a_shift != 1.0 else a_s
                b_ref = b_s * b_shift if b_shift != 1.0 else b_s
                a_ref_fro = math.ldexp(a_s_fro, exp_a - exp_ref) if max_a > 0.0 else 0.0
                b_ref_fro = math.ldexp(b_s_fro, exp_b - exp_ref) if max_b > 0.0 else 0.0
                denom_ref = max(a_ref_fro, b_ref_fro)

                direct_diff_ref = a_ref - b_ref
                direct_mse = _ldexp_or_none(_safe_mean_sq(direct_diff_ref), 2 * exp_ref)
                direct_rel = _canonical_zero(_safe_fro_norm(direct_diff_ref) / denom_ref)

                # Orthogonal Procrustes: min_{Q^T Q = I} ||A Q - B||_F via SVD(A^T B) = U S V^T
                u_p, sv_p, vt_p = np.linalg.svd(a_s.T @ b_s, full_matrices=False)
                q_opt = u_p @ vt_p
                proc_diff_ref = (a_ref @ q_opt) - b_ref
                proc_mse = _ldexp_or_none(_safe_mean_sq(proc_diff_ref), 2 * exp_ref)
                proc_rel = _canonical_zero(_safe_fro_norm(proc_diff_ref) / denom_ref)

                # Exact Scaled Procrustes global optimal scale (orthogonal-gauge-transfer Thm 2):
                # s* = <A Q*, B>_F / ||A Q*||_F^2 = (sb / sa) * sum(sv_p) / ||A_s||_F^2
                if a_s_fro > 0.0:
                    if max_b > 0.0:
                        s_ratio = float(math.fsum(sv_p.tolist())) / (a_s_fro * a_s_fro)
                        s_star = _ldexp_or_none(s_ratio, exp_b - exp_a)
                        sdiff_b = s_ratio * (a_s @ q_opt) - b_s
                        sproc_mse = _ldexp_or_none(_safe_mean_sq(sdiff_b), 2 * exp_b)
                        sproc_num_ref = math.ldexp(_safe_fro_norm(sdiff_b), exp_b - exp_ref)
                        sproc_rel = _canonical_zero(sproc_num_ref / denom_ref)
                    else:
                        s_star = 0.0
                        sproc_mse = 0.0
                        sproc_rel = 0.0
                else:
                    s_star = 1.0
                    sproc_mse = _ldexp_or_none(_safe_mean_sq(b_s), 2 * exp_b)
                    sproc_rel = _canonical_zero(b_ref_fro / denom_ref)

            decouple_warn = (cka >= cka_hi) and (direct_rel >= dir_warn)
            note: str | None = None
            if decouple_warn:
                s_star_fmt = "overflow" if s_star is None else f"{s_star:.4g}"
                note = (
                    f"CKA-vs-direct-transfer decoupling ({da} vs {db}): "
                    f"debiased_cka={cka:.4f} is high yet "
                    f"direct_transfer_rel_error={direct_rel:.4g} "
                    f"(procrustes_rel={proc_rel:.4g}, scaled_procrustes_rel={sproc_rel:.4g}, "
                    f"optimal_scale={s_star_fmt}); apply orthogonal+scale gauge transport "
                    "before grafting"
                )
                warnings_list.append(note)

            pairwise.append(
                PairwiseDonorComparison(
                    donor_a=da,
                    donor_b=db,
                    debiased_cka=cka,
                    principal_angles=angles,
                    direct_transfer_mse=direct_mse,
                    direct_transfer_rel_error=direct_rel,
                    procrustes_residual_mse=proc_mse,
                    procrustes_rel_error=proc_rel,
                    scaled_procrustes_scale=s_star,
                    scaled_procrustes_mse=sproc_mse,
                    scaled_procrustes_rel_error=sproc_rel,
                    cka_direct_transfer_decoupling_warning=decouple_warn,
                    decoupling_note=note,
                )
            )

    # 2. Capability marginal information gain & Lean-verified multi-target Bayes-conflict floor.
    capabilities: list[CapabilityComparison] = []
    if cap_items:
        joint_x = np.concatenate([reps[d] for d in donor_names], axis=1)

        for cap_name, raw_target in cap_items:
            conflict_floor: float | None
            norm_conflict: float | None
            if isinstance(raw_target, Mapping):
                # Explicit per-donor competing targets {donor_name: y_m} on the same probe set!
                if set(raw_target.keys()) != set(donor_names):
                    raise DonorError(
                        f"per-donor probe_targets[{cap_name!r}] keys must match "
                        f"donor_names {list(donor_names)}",
                        code="donor.invalid",
                        path=cap_name,
                    )
                per_d_targets: dict[str, NDArray[np.float64]] = {}
                target_cols: int | None = None
                for d_name in donor_names:
                    yt = _as_targets_2d(
                        raw_target[d_name], f"probe_targets[{cap_name!r}][{d_name!r}]", n_samples
                    )
                    if target_cols is None:
                        target_cols = int(yt.shape[1])
                    elif yt.shape[1] != target_cols:
                        raise DonorError(
                            f"per-donor targets in {cap_name!r} must have matching "
                            "target dimensions",
                            code="donor.invalid",
                            path=cap_name,
                        )
                    per_d_targets[d_name] = yt

                stacked_3d = np.stack([per_d_targets[d] for d in donor_names], axis=0)
                max_st = float(np.max(np.abs(stacked_3d)))
                exp_s = _power2_exp(max_st)
                scale_s = math.ldexp(1.0, exp_s) if exp_s != 0 else 1.0
                stacked_3d_s = stacked_3d / scale_s if exp_s != 0 else stacked_3d
                stacked_s = stacked_3d_s.reshape(m_donors, -1)
                try:
                    conflict_s = _canonical_zero(multi_target_bayes_conflict(pi_weights, stacked_s))
                except EvalError as exc:
                    raise DonorError(
                        f"Bayes-conflict computation failed for {cap_name!r}: {exc}",
                        code="donor.compare_failed",
                        path=cap_name,
                    ) from exc

                conflict_floor = _ldexp_or_none(conflict_s, 2 * exp_s)
                pvar_s, pvar_exp = _safe_centered_mean_sq_scaled(stacked_3d_s, axis=1)
                if pvar_s > 0.0:
                    if conflict_s == 0.0:
                        norm_conflict = 0.0
                    else:
                        m_c, e_c = math.frexp(conflict_s)
                        m_v, e_v = math.frexp(pvar_s)
                        norm_conflict = _ldexp_or_none(m_c / m_v, e_c - (e_v + pvar_exp))
                else:
                    norm_conflict = 0.0 if conflict_s == 0.0 else 1.0

                # Scaled consensus target y_bar_s = sum pi_m y_m / 2**exp_s.
                # R^2 is strictly scale-invariant in y, so power-of-2 scaling avoids ridge overflow.
                y_bar_s = sum(float(pi_norm[idx]) * stacked_3d_s[idx] for idx in range(m_donors))
                assert isinstance(y_bar_s, np.ndarray)
                y_bar_var_scaled = _safe_centered_mean_sq_scaled(y_bar_s, axis=0)
                joint_r2, _ = _ridge_predict_and_loo_r2(joint_x, y_bar_s, y_bar_var_scaled)
                solo_r2: dict[str, float] = {}
                marg_gain: dict[str, float] = {}
                for d_name in donor_names:
                    sr2, _ = _ridge_predict_and_loo_r2(reps[d_name], y_bar_s, y_bar_var_scaled)
                    solo_r2[d_name] = sr2
                    others = np.concatenate([reps[o] for o in donor_names if o != d_name], axis=1)
                    wo_r2, _ = _ridge_predict_and_loo_r2(others, y_bar_s, y_bar_var_scaled)
                    marg_gain[d_name] = _canonical_zero(joint_r2 - wo_r2)

                if norm_conflict is None or norm_conflict > conf_thresh:
                    cls_label: CapabilityClassification = "conflicting_route_via_moe_or_branch"
                elif joint_r2 > max(solo_r2.values()) + comp_thresh:
                    cls_label = "complementary_safe_to_graft"
                else:
                    cls_label = "redundant"
            else:
                y_arr = _as_targets_2d(raw_target, f"probe_targets[{cap_name!r}]", n_samples)
                y_var_s, y_var_exp = _safe_centered_mean_sq_scaled(y_arr, axis=0)
                max_y = float(np.max(np.abs(y_arr)))
                exp_y_fit = _power2_exp(max_y)
                scale_y_fit = math.ldexp(1.0, exp_y_fit) if exp_y_fit != 0 else 1.0
                y_fit = y_arr / scale_y_fit if exp_y_fit != 0 else y_arr
                y_fit_var_scaled = _safe_centered_mean_sq_scaled(y_fit, axis=0)
                joint_r2, _ = _ridge_predict_and_loo_r2(joint_x, y_fit, y_fit_var_scaled)

                solo_r2 = {}
                marg_gain = {}
                readouts_fit: dict[str, NDArray[np.float64]] = {}
                for d_name in donor_names:
                    sr2, y_hat_fit = _ridge_predict_and_loo_r2(
                        reps[d_name], y_fit, y_fit_var_scaled
                    )
                    solo_r2[d_name] = sr2
                    readouts_fit[d_name] = y_hat_fit
                    others = np.concatenate([reps[o] for o in donor_names if o != d_name], axis=1)
                    wo_r2, _ = _ridge_predict_and_loo_r2(others, y_fit, y_fit_var_scaled)
                    marg_gain[d_name] = _canonical_zero(joint_r2 - wo_r2)

                explicit_preds = (
                    donor_predictions.get(cap_name) if donor_predictions is not None else None
                )
                if explicit_preds is not None:
                    pred_vecs: list[NDArray[np.float64]] = []
                    for d in donor_names:
                        p_arr = _as_targets_2d(
                            explicit_preds[d],
                            f"donor_predictions[{cap_name!r}][{d!r}]",
                            n_samples,
                        )
                        if p_arr.shape[1] != y_arr.shape[1]:
                            raise DonorError(
                                f"donor_predictions[{cap_name!r}][{d!r}] has {p_arr.shape[1]} "
                                f"target column(s), expected {y_arr.shape[1]}",
                                code="donor.invalid",
                                path=f"{cap_name}.{d}",
                            )
                        pred_vecs.append(p_arr.reshape(-1))
                    stacked_raw = np.stack(pred_vecs, axis=0)
                    exp_p_base = 0
                else:
                    stacked_raw = np.stack(
                        [readouts_fit[d].reshape(-1) for d in donor_names], axis=0
                    )
                    exp_p_base = exp_y_fit

                max_p = float(np.max(np.abs(stacked_raw)))
                exp_p_local = _power2_exp(max_p)
                scale_p = math.ldexp(1.0, exp_p_local) if exp_p_local != 0 else 1.0
                stacked_s = stacked_raw / scale_p if exp_p_local != 0 else stacked_raw
                exp_p_total = exp_p_base + exp_p_local

                try:
                    conflict_s = _canonical_zero(multi_target_bayes_conflict(pi_weights, stacked_s))
                except EvalError as exc:
                    raise DonorError(
                        f"Bayes-conflict computation failed for {cap_name!r}: {exc}",
                        code="donor.compare_failed",
                        path=cap_name,
                    ) from exc
                conflict_floor = _ldexp_or_none(conflict_s, 2 * exp_p_total)
                if y_var_s > 0.0:
                    if conflict_s == 0.0:
                        norm_conflict = 0.0
                    else:
                        m_c, e_c = math.frexp(conflict_s)
                        m_y, e_y = math.frexp(y_var_s)
                        norm_conflict = _ldexp_or_none(
                            m_c / m_y, (e_c + 2 * exp_p_total) - (e_y + y_var_exp)
                        )
                else:
                    norm_conflict = 0.0 if conflict_s == 0.0 else 1.0

                max_solo = max(solo_r2.values())
                is_complementary = joint_r2 > max_solo + comp_thresh
                conflict_exceeds = norm_conflict is None or norm_conflict > conf_thresh
                if (
                    explicit_preds is not None and conflict_exceeds and not is_complementary
                ) or joint_r2 < max_solo - conf_thresh:
                    cls_label = "conflicting_route_via_moe_or_branch"
                elif is_complementary:
                    cls_label = "complementary_safe_to_graft"
                else:
                    cls_label = "redundant"

            capabilities.append(
                CapabilityComparison(
                    name=cap_name,
                    classification=cls_label,
                    bayes_conflict_floor=conflict_floor,
                    normalized_bayes_conflict=norm_conflict,
                    solo_loo_r2=MappingProxyType(solo_r2),
                    joint_loo_r2=joint_r2,
                    marginal_info_gain=MappingProxyType(marg_gain),
                )
            )

    return ComparativeDissectionReport(
        donor_names=donor_names,
        n_samples=n_samples,
        pairwise=tuple(pairwise),
        capabilities=tuple(capabilities),
        warnings=tuple(warnings_list),
        epistemic_tag="local-slice-activated",
    )
