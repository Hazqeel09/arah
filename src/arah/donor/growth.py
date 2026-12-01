"""Function-preserving model growth with explicit IEEE-754 finite-precision preconditions (INH.5).

Unlike R-only textbook guarantees, every transform in this module declares and verifies its
exact finite-precision preconditions using :func:`arah.claim.two_layer.verify_weight_gap` and
:mod:`arah._exact`:

* :func:`widen_replicate`: requires a dyadic (power-of-2) ``split_factor`` so dividing outgoing
  weights shifts exponents without touching IEEE-754 mantissas, and explicitly detects subnormal
  underflow via :func:`~arah.claim.two_layer.verify_weight_gap`.
* :func:`insert_identity_block` + :func:`verify_on_probes`: constructs a zero-initialized
  residual block ``x + f(x)`` declaring ``value_exact=True``, ``bit_exact=False``
  (because ``-0.0 + 0.0 == +0.0``), and ``requires_finite_activations=True``
  (because ``0.0 * inf == nan``).
* :func:`permute_units`: verifies ``perm`` is a bijection of ``0..d-1`` and certifies
  ``bit_exact=True`` ONLY when ``elementwise_activation=True`` (refusing ``bit_exact`` claims
  for non-elementwise activations such as LayerNorm or Softmax).

Off-POSIX safe: zero eager ``arah.store`` or ``fcntl`` imports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from arah._exact import _FLOAT_FORMATS, _float_bits
from arah.claim.two_layer import WeightGapCertificate, verify_weight_gap
from arah.errors import ClaimError, DonorError, RecipeError
from arah.tensor_id import dtype_name

__all__ = [
    "GrowthResult",
    "IdentityBlock",
    "IdentityBlockResult",
    "IdentityProbeCheckResult",
    "PermutationResult",
    "insert_identity_block",
    "permute_units",
    "verify_on_probes",
    "widen_replicate",
]

_IN_ROLES = frozenset({"in", "in_dim", "outgoing"})
_OUT_ROLES = frozenset({"out", "out_dim", "incoming"})
_GROWTH_FLOAT_DTYPES = frozenset({torch.float64, torch.float32, torch.float16, torch.bfloat16})
_MAX_SPLIT_FACTOR = 1 << 20
_MAX_WIDENED_ELEMENTS = 1 << 26


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _req_nonempty_str(value: object, name: str, *, code: str = "donor.growth_invalid") -> str:
    if type(value) is not str or not value.strip():
        raise DonorError(f"{name} must be a non-empty str, got {value!r}", code=code)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DonorError(f"{name} must be valid UTF-8 (no lone surrogates)", code=code) from exc
    return value


def _check_real_float_tensor(
    t: object, name: str, *, min_ndim: int = 1, code: str = "donor.growth_invalid"
) -> torch.Tensor:
    if not isinstance(t, torch.Tensor):
        raise DonorError(f"{name} must be a torch.Tensor, got {type(t).__name__}", code=code)
    if t.dtype not in _GROWTH_FLOAT_DTYPES:
        raise DonorError(
            f"{name} must have a real IEEE/BF16 floating-point dtype "
            f"(float64/float32/float16/bfloat16), got {t.dtype}",
            code=code,
        )
    if t.ndim < min_ndim:
        raise DonorError(
            f"{name} must have at least {min_ndim} dimension(s), got shape {tuple(t.shape)}",
            code=code,
        )
    if t.numel() == 0:
        raise DonorError(f"{name} must be non-empty, got shape {tuple(t.shape)}", code=code)
    detached = t.detach()
    if not bool(torch.isfinite(detached).all().item()):
        raise DonorError(
            f"{name} contains non-finite values (NaN or Inf)",
            code="donor.growth_nonfinite",
        )
    return detached


def _check_dyadic_split_factor(split_factor: object) -> int:
    if isinstance(split_factor, bool | np.bool_) or not isinstance(split_factor, int | np.integer):
        raise DonorError(
            f"donor.growth_non_dyadic: split_factor must be a power-of-2 integer, "
            f"got {split_factor!r}",
            code="donor.growth_non_dyadic",
        )
    k = int(split_factor)
    if k < 1 or (k & (k - 1)) != 0:
        raise DonorError(
            f"donor.growth_non_dyadic: split_factor must be a power of 2 (dyadic split such as "
            f"2, 4, 8) for exact IEEE-754 exponent division, got {k}",
            code="donor.growth_non_dyadic",
            hint="choose a power-of-2 split_factor (e.g. 2, 4, 8)",
        )
    if k > _MAX_SPLIT_FACTOR:
        raise DonorError(
            f"split_factor={k} exceeds safe upper bound {_MAX_SPLIT_FACTOR}",
            code="donor.growth_invalid",
        )
    try:
        kf = float(k)
    except OverflowError as exc:
        raise DonorError(
            f"split_factor={k} overflows float64", code="donor.growth_invalid"
        ) from exc
    if not math.isfinite(kf):
        raise DonorError(f"split_factor={k} overflows float64", code="donor.growth_invalid")
    return k


def _check_widened_numel(tensor: torch.Tensor, split_factor: int, name: str) -> None:
    widened_numel = tensor.numel() * split_factor
    if widened_numel > _MAX_WIDENED_ELEMENTS:
        raise DonorError(
            f"widening {name} with shape {tuple(tensor.shape)} by split_factor={split_factor} "
            f"would allocate {widened_numel} elements, exceeding limit {_MAX_WIDENED_ELEMENTS}",
            code="donor.growth_invalid",
        )


def _check_axis(axis: object, ndim: int, name: str = "axis") -> int:
    if isinstance(axis, bool | np.bool_) or not isinstance(axis, int | np.integer):
        raise DonorError(
            f"{name} must be an int (not bool), got {type(axis).__name__}",
            code="donor.growth_invalid",
        )
    ax = int(axis)
    if ax < 0:
        ax += ndim
    if not (0 <= ax < ndim):
        raise DonorError(
            f"{name} out of range for {ndim}-D tensor: got {axis}",
            code="donor.growth_invalid",
        )
    return ax


def _safe_weight_gap(ideal: torch.Tensor, realized: torch.Tensor) -> WeightGapCertificate:
    try:
        return verify_weight_gap(ideal, realized)
    except ClaimError as exc:
        raise DonorError(str(exc), code="donor.growth_invalid") from exc


# ------------------------------------------------------------------ Section 1: widen_replicate


@dataclass(frozen=True)
class GrowthResult:
    """Result of dyadic function-preserving :func:`widen_replicate` with exact weight-gap proof."""

    weight: torch.Tensor
    paired_weight: torch.Tensor | None
    split_factor: int
    axis: int
    role: Literal["in_dim", "out_dim", "pair"]
    float_exact: bool
    subnormal_underflow_detected: bool
    weight_gap: WeightGapCertificate
    preconditions: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "float_exact": self.float_exact,
            "paired_weight_dtype": (
                None if self.paired_weight is None else dtype_name(self.paired_weight.dtype)
            ),
            "paired_weight_shape": (
                None if self.paired_weight is None else list(self.paired_weight.shape)
            ),
            "preconditions": list(self.preconditions),
            "role": self.role,
            "split_factor": self.split_factor,
            "subnormal_underflow_detected": self.subnormal_underflow_detected,
            "weight_dtype": dtype_name(self.weight.dtype),
            "weight_gap": self.weight_gap.to_json(),
            "weight_shape": list(self.weight.shape),
        }


def _scale_and_verify_dyadic(
    tensor: torch.Tensor,
    split_factor: int,
    *,
    allow_subnormal_loss: bool,
) -> tuple[torch.Tensor, WeightGapCertificate, bool]:
    """Divide ``tensor`` by dyadic ``split_factor`` in ``tensor.dtype`` and verify zero
    subnormal precision loss via :func:`verify_weight_gap`."""
    kf = float(split_factor)
    scaled = (tensor / kf).to(dtype=tensor.dtype)
    if not bool(torch.isfinite(scaled).all().item()):
        raise DonorError(
            "dyadic scaling produced non-finite values",
            code="donor.growth_nonfinite",
        )
    # Exact dyadic check: (x / 2^p) is exact in IEEE-754 iff (x / 2^p) * 2^p == x exactly!
    reconstructed = scaled.to(torch.float64) * kf
    gap = _safe_weight_gap(tensor.to(device="cpu"), reconstructed.to(device="cpu"))
    underflowed = gap.max_abs > 0.0
    if underflowed and not allow_subnormal_loss:
        raise DonorError(
            f"dyadic division by split_factor={split_factor} suffered subnormal underflow "
            f"(max_abs weight gap={gap.max_abs:.6g}) in dtype {dtype_name(tensor.dtype)}",
            code="donor.growth_subnormal_underflow",
            hint="upcast weights before widening or pass allow_subnormal_loss=True to record "
            "float_exact=False with exact gap certificate",
        )
    return scaled, gap, underflowed


def widen_replicate(
    weight: torch.Tensor,
    out_or_in_dim: Literal["in", "out", "in_dim", "out_dim", "incoming", "outgoing"] | torch.Tensor,
    *,
    split_factor: int = 2,
    axis: int = 0,
    allow_subnormal_loss: bool = False,
) -> GrowthResult:
    """Function-preserving unit replication widening with exact dyadic IEEE-754 verification.

    Preconditions:
    * ``split_factor`` MUST be a power of 2 (raises ``DonorError(code="donor.growth_non_dyadic")``
      otherwise).
    * No subnormal precision loss under division by ``split_factor`` (checked via
      :func:`verify_weight_gap`; raises ``DonorError(code="donor.growth_subnormal_underflow")``
      unless ``allow_subnormal_loss=True``).

    ``out_or_in_dim`` accepts either:
    * a paired outgoing weight :class:`torch.Tensor` (so ``weight`` is replicated verbatim along
      ``axis`` and ``out_or_in_dim`` is replicated and divided by ``split_factor`` along its
      matching input axis), OR
    * a role string: ``"in"`` / ``"in_dim"`` / ``"outgoing"`` (replicates ``weight`` along
      ``axis`` and divides by ``split_factor``) or ``"out"`` / ``"out_dim"`` / ``"incoming"``
      (replicates ``weight`` along ``axis`` verbatim).
    """
    k = _check_dyadic_split_factor(split_factor)
    if type(allow_subnormal_loss) is not bool:
        raise DonorError(
            f"allow_subnormal_loss must be bool, got {type(allow_subnormal_loss).__name__}",
            code="donor.growth_invalid",
        )
    w = _check_real_float_tensor(weight, "weight", min_ndim=1)
    ax = _check_axis(axis, w.ndim, "axis")

    preconditions = (
        f"split_factor={k} is dyadic (power of 2: exact IEEE-754 exponent shift)",
        "no subnormal underflow on outgoing weight division",
        "no non-finite weight entries",
    )

    if isinstance(out_or_in_dim, torch.Tensor):
        w_out = _check_real_float_tensor(out_or_in_dim, "out_or_in_dim", min_ndim=2)
        if w.ndim < 2:
            raise DonorError(
                f"paired widening requires >= 2-D weight tensor, got shape {tuple(w.shape)}",
                code="donor.growth_invalid",
            )
        out_ax = 1 if ax == 0 else 0
        if w.shape[ax] != w_out.shape[out_ax]:
            raise DonorError(
                f"paired weight dimension mismatch: weight.shape[{ax}]={w.shape[ax]} != "
                f"paired_weight.shape[{out_ax}]={w_out.shape[out_ax]}",
                code="donor.growth_invalid",
            )
        _check_widened_numel(w, k, "weight")
        _check_widened_numel(w_out, k, "out_or_in_dim")
        scaled_out, gap, underflowed = _scale_and_verify_dyadic(
            w_out, k, allow_subnormal_loss=allow_subnormal_loss
        )
        widened_in = w.repeat_interleave(k, dim=ax).clone()
        widened_out = scaled_out.repeat_interleave(k, dim=out_ax).clone()
        return GrowthResult(
            weight=widened_in,
            paired_weight=widened_out,
            split_factor=k,
            axis=ax,
            role="pair",
            float_exact=(not underflowed),
            subnormal_underflow_detected=underflowed,
            weight_gap=gap,
            preconditions=preconditions,
        )

    if type(out_or_in_dim) is not str:
        raise DonorError(
            f"out_or_in_dim must be 'in', 'out', or a paired torch.Tensor, "
            f"got {type(out_or_in_dim).__name__}",
            code="donor.growth_invalid",
        )

    if out_or_in_dim in _IN_ROLES:
        _check_widened_numel(w, k, "weight")
        scaled, gap, underflowed = _scale_and_verify_dyadic(
            w, k, allow_subnormal_loss=allow_subnormal_loss
        )
        widened = scaled.repeat_interleave(k, dim=ax).clone()
        return GrowthResult(
            weight=widened,
            paired_weight=None,
            split_factor=k,
            axis=ax,
            role="in_dim",
            float_exact=(not underflowed),
            subnormal_underflow_detected=underflowed,
            weight_gap=gap,
            preconditions=preconditions,
        )

    if out_or_in_dim in _OUT_ROLES:
        _check_widened_numel(w, k, "weight")
        widened = w.repeat_interleave(k, dim=ax).clone()
        # Verify replica matches original tensor exactly
        replica0 = widened.index_select(
            ax, torch.arange(0, w.shape[ax] * k, k, device=widened.device)
        )
        gap = _safe_weight_gap(w.to(device="cpu"), replica0.to(device="cpu"))
        return GrowthResult(
            weight=widened,
            paired_weight=None,
            split_factor=k,
            axis=ax,
            role="out_dim",
            float_exact=(gap.max_abs == 0.0),
            subnormal_underflow_detected=False,
            weight_gap=gap,
            preconditions=preconditions,
        )

    raise DonorError(
        f"out_or_in_dim must be one of {sorted(_IN_ROLES | _OUT_ROLES)} or a torch.Tensor, "
        f"got {out_or_in_dim!r}",
        code="donor.growth_invalid",
    )


# --------------------------------------------------------------- Section 2: Identity Residual


class IdentityBlock(nn.Module):
    """Zero-initialized residual block ``x + f(x)`` for function-preserving depth growth.

    Value-exact on finite activations (``x + 0.0 == x``), NOT bit-exact (``-0.0 + 0.0 == +0.0``),
    and requires finite activations (``0.0 * inf == nan``).
    """

    def __init__(
        self,
        dim: int,
        *,
        hidden_dim: int | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        h = dim if hidden_dim is None else hidden_dim
        self.dim = dim
        self.hidden_dim = h
        self.fc1 = nn.Linear(dim, h, bias=True, dtype=dtype)
        self.fc2 = nn.Linear(h, dim, bias=True, dtype=dtype)
        with torch.no_grad():
            self.fc1.weight.zero_()
            self.fc1.bias.zero_()
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = x + self.fc2(torch.relu(self.fc1(x)))
        return out


@dataclass(frozen=True)
class IdentityProbeCheckResult:
    """Result of verifying an identity residual block on finite probe activations."""

    passed: bool
    value_exact: bool
    bit_exact_on_probes: bool
    signed_zero_flips: int
    n_probes: int
    max_abs_diff: float
    weight_gaps: tuple[WeightGapCertificate, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "bit_exact_on_probes": self.bit_exact_on_probes,
            "max_abs_diff": self.max_abs_diff,
            "n_probes": self.n_probes,
            "passed": self.passed,
            "signed_zero_flips": self.signed_zero_flips,
            "value_exact": self.value_exact,
            "weight_gaps": [g.to_json() for g in self.weight_gaps],
        }


@dataclass(frozen=True)
class IdentityBlockResult:
    """Zero-initialized residual identity block paired with explicit float-level preconditions."""

    block: IdentityBlock
    dim: int
    hidden_dim: int
    dtype: str
    value_exact: Literal[True] = True
    bit_exact: Literal[False] = False
    requires_finite_activations: Literal[True] = True
    preconditions: tuple[str, ...] = (
        "value_exact=True on finite activations (x + 0.0 == x)",
        "bit_exact=False because IEEE-754 (-0.0) + (+0.0) == +0.0 flips negative-zero sign bits",
        "requires_finite_activations=True because IEEE-754 0.0 * inf == nan",
    )

    def __post_init__(self) -> None:
        if not isinstance(self.block, IdentityBlock):
            raise DonorError(
                f"IdentityBlockResult.block must be an IdentityBlock, "
                f"got {type(self.block).__name__}",
                code="donor.growth_invalid",
            )
        if isinstance(self.dim, bool | np.bool_) or not isinstance(self.dim, int | np.integer):
            raise DonorError(
                f"IdentityBlockResult.dim must be a positive int, got {self.dim!r}",
                code="donor.growth_invalid",
            )
        if int(self.dim) < 1:
            raise DonorError(
                f"IdentityBlockResult.dim must be >= 1, got {self.dim!r}",
                code="donor.growth_invalid",
            )
        if isinstance(self.hidden_dim, bool | np.bool_) or not isinstance(
            self.hidden_dim, int | np.integer
        ):
            raise DonorError(
                f"IdentityBlockResult.hidden_dim must be a positive int, got {self.hidden_dim!r}",
                code="donor.growth_invalid",
            )
        if int(self.hidden_dim) < 1:
            raise DonorError(
                f"IdentityBlockResult.hidden_dim must be >= 1, got {self.hidden_dim!r}",
                code="donor.growth_invalid",
            )
        _req_nonempty_str(self.dtype, "IdentityBlockResult.dtype")
        if self.value_exact is not True:
            raise DonorError(
                f"IdentityBlockResult.value_exact must be True, got {self.value_exact!r}",
                code="donor.growth_invalid",
            )
        if self.bit_exact is not False:
            raise DonorError(
                f"IdentityBlockResult.bit_exact must be False, got {self.bit_exact!r}",
                code="donor.growth_invalid",
            )
        if self.requires_finite_activations is not True:
            raise DonorError(
                "IdentityBlockResult.requires_finite_activations must be True, "
                f"got {self.requires_finite_activations!r}",
                code="donor.growth_invalid",
            )
        if not isinstance(self.preconditions, tuple):
            raise DonorError(
                "IdentityBlockResult.preconditions must be a tuple of non-empty strings",
                code="donor.growth_invalid",
            )
        for idx, item in enumerate(self.preconditions):
            _req_nonempty_str(item, f"IdentityBlockResult.preconditions[{idx}]")
        object.__setattr__(self, "dim", int(self.dim))
        object.__setattr__(self, "hidden_dim", int(self.hidden_dim))

    def verify_on_probes(
        self, probes: torch.Tensor | Sequence[torch.Tensor]
    ) -> IdentityProbeCheckResult:
        """Verify value-exactness of this identity block on finite probe activations."""
        return verify_on_probes(self.block, probes)

    def to_json(self) -> dict[str, Any]:
        return {
            "bit_exact": self.bit_exact,
            "dim": self.dim,
            "dtype": self.dtype,
            "hidden_dim": self.hidden_dim,
            "preconditions": list(self.preconditions),
            "requires_finite_activations": self.requires_finite_activations,
            "value_exact": self.value_exact,
        }


def insert_identity_block(
    dim: int,
    *,
    dtype: torch.dtype = torch.float32,
    hidden_dim: int | None = None,
) -> IdentityBlockResult:
    """Construct a zero-initialized residual block ``x + f(x)`` with explicit IEEE-754
    preconditions (``value_exact=True``, ``bit_exact=False``,
    ``requires_finite_activations=True``)."""
    if isinstance(dim, bool | np.bool_) or not isinstance(dim, int | np.integer):
        raise DonorError(
            f"dim must be a positive int (not bool), got {dim!r}",
            code="donor.growth_invalid",
        )
    d = int(dim)
    if d < 1:
        raise DonorError(f"dim must be >= 1, got {d}", code="donor.growth_invalid")

    if hidden_dim is None:
        h = d
    else:
        if isinstance(hidden_dim, bool | np.bool_) or not isinstance(hidden_dim, int | np.integer):
            raise DonorError(
                f"hidden_dim must be a positive int (not bool), got {hidden_dim!r}",
                code="donor.growth_invalid",
            )
        h = int(hidden_dim)
        if h < 1:
            raise DonorError(f"hidden_dim must be >= 1, got {h}", code="donor.growth_invalid")

    if dtype not in _GROWTH_FLOAT_DTYPES:
        raise DonorError(
            f"dtype must be a supported real floating-point dtype, got {dtype!r}",
            code="donor.growth_invalid",
        )
    try:
        dt_name = dtype_name(dtype)
    except RecipeError as exc:
        raise DonorError(str(exc), code="donor.growth_invalid") from exc

    block = IdentityBlock(d, hidden_dim=h, dtype=dtype)
    return IdentityBlockResult(
        block=block,
        dim=d,
        hidden_dim=h,
        dtype=dt_name,
    )


def verify_on_probes(
    block: nn.Module | IdentityBlockResult,
    probes: torch.Tensor | Sequence[torch.Tensor],
) -> IdentityProbeCheckResult:
    """Verify value-exactness of a residual identity block on probes, explicitly rejecting
    any non-finite probe activations (``NaN`` or ``±Inf``) and detecting ``-0.0 -> +0.0``
    sign-bit flips."""
    mod = block.block if isinstance(block, IdentityBlockResult) else block
    if not isinstance(mod, nn.Module):
        raise DonorError(
            f"block must be an nn.Module or IdentityBlockResult, got {type(block).__name__}",
            code="donor.growth_invalid",
        )

    if isinstance(probes, torch.Tensor):
        probe_list = [probes]
    elif isinstance(probes, str | bytes) or not isinstance(probes, Sequence) or len(probes) == 0:
        raise DonorError(
            "probes must be a non-empty torch.Tensor or sequence of torch.Tensors",
            code="donor.growth_invalid",
        )
    else:
        probe_list = list(probes)

    gaps: list[WeightGapCertificate] = []
    max_abs = 0.0
    bit_exact_all = True
    signed_zero_flips = 0

    with torch.no_grad():
        for idx, p in enumerate(probe_list):
            if not isinstance(p, torch.Tensor):
                raise DonorError(
                    f"probes[{idx}] must be a torch.Tensor, got {type(p).__name__}",
                    code="donor.growth_invalid",
                )
            if p.dtype not in _FLOAT_FORMATS:
                raise DonorError(
                    f"probes[{idx}] must be a real floating-point tensor, got {p.dtype}",
                    code="donor.growth_invalid",
                )
            if p.numel() == 0:
                raise DonorError(
                    f"probes[{idx}] must be non-empty, got shape {tuple(p.shape)}",
                    code="donor.growth_invalid",
                )
            p_det = p.detach()
            if not bool(torch.isfinite(p_det).all().item()):
                raise DonorError(
                    f"probes[{idx}] contains non-finite activation(s) (NaN or Inf); "
                    "identity residual block requires finite activations because 0.0 * inf == nan",
                    code="donor.growth_nonfinite_activation",
                )
            if isinstance(mod, IdentityBlock):
                if p_det.ndim < 1 or int(p_det.shape[-1]) != mod.dim:
                    raise DonorError(
                        f"probes[{idx}] last dimension must equal IdentityBlock dim={mod.dim}, "
                        f"got shape {tuple(p_det.shape)}",
                        code="donor.growth_invalid",
                    )
                if p_det.dtype != mod.fc1.weight.dtype:
                    raise DonorError(
                        f"probes[{idx}] dtype {p_det.dtype} does not match IdentityBlock dtype "
                        f"{mod.fc1.weight.dtype}",
                        code="donor.growth_invalid",
                    )
            try:
                out = mod(p_det)
            except RuntimeError as exc:
                raise DonorError(
                    f"block(probes[{idx}]) failed for shape {tuple(p_det.shape)} and "
                    f"dtype {p_det.dtype}: {exc}",
                    code="donor.growth_invalid",
                ) from exc
            if not isinstance(out, torch.Tensor):
                raise DonorError(
                    f"block(probes[{idx}]) must return a torch.Tensor, got {type(out).__name__}",
                    code="donor.growth_invalid",
                )
            out_det = out.detach()
            if out_det.shape != p_det.shape:
                raise DonorError(
                    f"block output shape {tuple(out_det.shape)} != "
                    f"probe shape {tuple(p_det.shape)}",
                    code="donor.growth_invalid",
                )
            if not bool(torch.isfinite(out_det).all().item()):
                raise DonorError(
                    f"block(probes[{idx}]) produced non-finite output",
                    code="donor.growth_nonfinite_activation",
                )
            gap = _safe_weight_gap(p_det.cpu(), out_det.cpu())
            gaps.append(gap)
            if gap.max_abs > max_abs:
                max_abs = gap.max_abs

            if p_det.dtype == out_det.dtype:
                bits_in = _float_bits(p_det.cpu().contiguous().reshape(-1))
                bits_out = _float_bits(out_det.cpu().contiguous().reshape(-1))
                diff_bits = bits_in != bits_out
                if bool(diff_bits.any().item()):
                    bit_exact_all = False
                    # Count elements that are numerically 0 in both but differ in sign bit
                    both_zero = (p_det.cpu().reshape(-1) == 0.0) & (
                        out_det.cpu().reshape(-1) == 0.0
                    )
                    signed_zero_flips += int((diff_bits & both_zero).sum().item())
            else:
                bit_exact_all = False

    value_exact = max_abs == 0.0
    return IdentityProbeCheckResult(
        passed=value_exact,
        value_exact=value_exact,
        bit_exact_on_probes=bit_exact_all,
        signed_zero_flips=signed_zero_flips,
        n_probes=len(probe_list),
        max_abs_diff=_canonical_zero(max_abs),
        weight_gaps=tuple(gaps),
    )


# --------------------------------------------------------------- Section 3: permute_units


@dataclass(frozen=True)
class PermutationResult:
    """Result of hidden-unit permutation with bijection and bit-exactness certification."""

    w_in: torch.Tensor
    w_out: torch.Tensor
    b_in: torch.Tensor | None
    perm: tuple[int, ...]
    inv_perm: tuple[int, ...]
    elementwise_activation: bool
    bit_exact: bool
    roundtrip_in_gap: WeightGapCertificate
    roundtrip_out_gap: WeightGapCertificate
    preconditions: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "b_in_shape": None if self.b_in is None else list(self.b_in.shape),
            "bit_exact": self.bit_exact,
            "elementwise_activation": self.elementwise_activation,
            "inv_perm": list(self.inv_perm),
            "perm": list(self.perm),
            "preconditions": list(self.preconditions),
            "roundtrip_in_gap": self.roundtrip_in_gap.to_json(),
            "roundtrip_out_gap": self.roundtrip_out_gap.to_json(),
            "w_in_dtype": dtype_name(self.w_in.dtype),
            "w_in_shape": list(self.w_in.shape),
            "w_out_dtype": dtype_name(self.w_out.dtype),
            "w_out_shape": list(self.w_out.shape),
        }


def _validate_bijection(perm: object, d: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if isinstance(perm, torch.Tensor):
        if (
            perm.ndim != 1
            or perm.dtype == torch.bool
            or perm.is_floating_point()
            or perm.is_complex()
        ):
            raise DonorError(
                f"perm tensor must be a 1-D integer bijection of 0..{d - 1}, got {perm.dtype}",
                code="donor.growth_invalid_permutation",
            )
        raw_items: list[Any] = perm.detach().cpu().tolist()
    elif isinstance(perm, np.ndarray):
        if perm.ndim != 1 or perm.dtype == np.bool_ or perm.dtype.kind not in "iu":
            raise DonorError(
                f"perm ndarray must be a 1-D integer bijection of 0..{d - 1}, got {perm.dtype}",
                code="donor.growth_invalid_permutation",
            )
        raw_items = perm.tolist()
    elif isinstance(perm, str | bytes) or not isinstance(perm, Sequence):
        raise DonorError(
            f"perm must be a 1-D integer sequence bijection of 0..{d - 1}, "
            f"got {type(perm).__name__}",
            code="donor.growth_invalid_permutation",
        )
    else:
        raw_items = list(perm)

    if len(raw_items) != d:
        raise DonorError(
            f"perm length ({len(raw_items)}) must equal hidden dim ({d})",
            code="donor.growth_invalid_permutation",
        )
    parsed: list[int] = []
    seen: set[int] = set()
    for idx, val in enumerate(raw_items):
        if isinstance(val, bool | np.bool_) or not isinstance(val, int | np.integer):
            raise DonorError(
                f"perm[{idx}] must be an int (not bool), got {val!r}",
                code="donor.growth_invalid_permutation",
            )
        iv = int(val)
        if not (0 <= iv < d):
            raise DonorError(
                f"perm[{idx}]={iv} is out of range [0, {d - 1}]",
                code="donor.growth_invalid_permutation",
            )
        if iv in seen:
            raise DonorError(
                f"perm is not a bijection: duplicate index {iv}",
                code="donor.growth_invalid_permutation",
            )
        seen.add(iv)
        parsed.append(iv)

    inv = [0] * d
    for new_pos, old_pos in enumerate(parsed):
        inv[old_pos] = new_pos
    return tuple(parsed), tuple(inv)


def permute_units(
    w_in: torch.Tensor,
    w_out: torch.Tensor,
    perm: Sequence[int] | torch.Tensor | np.ndarray[Any, Any],
    *,
    b_in: torch.Tensor | None = None,
    elementwise_activation: bool = True,
) -> PermutationResult:
    """Permute hidden units across ``(w_in, w_out, b_in)`` with bijection verification.

    Certifies ``bit_exact=True`` ONLY when ``elementwise_activation=True`` (refusing
    ``bit_exact`` claims for non-elementwise activations such as LayerNorm or Softmax whose
    floating-point reduction order depends on channel ordering).
    """
    wi = _check_real_float_tensor(w_in, "w_in", min_ndim=2)
    wo = _check_real_float_tensor(w_out, "w_out", min_ndim=2)
    if wi.ndim != 2 or wo.ndim != 2:
        raise DonorError(
            f"w_in and w_out must be 2-D matrices, got {tuple(wi.shape)} and {tuple(wo.shape)}",
            code="donor.growth_invalid",
        )
    d = int(wi.shape[0])
    if int(wo.shape[1]) != d:
        raise DonorError(
            f"hidden dim mismatch: w_in.shape[0]={d} != w_out.shape[1]={wo.shape[1]}",
            code="donor.growth_invalid",
        )
    bi: torch.Tensor | None = None
    if b_in is not None:
        bi = _check_real_float_tensor(b_in, "b_in", min_ndim=1)
        if bi.ndim != 1 or int(bi.shape[0]) != d:
            raise DonorError(
                f"b_in must have shape ({d},), got {tuple(bi.shape)}",
                code="donor.growth_invalid",
            )
    if type(elementwise_activation) is not bool:
        raise DonorError(
            f"elementwise_activation must be bool, got {type(elementwise_activation).__name__}",
            code="donor.growth_invalid",
        )

    perm_tuple, inv_tuple = _validate_bijection(perm, d)
    idx_in = torch.tensor(perm_tuple, dtype=torch.long, device=wi.device)
    idx_out = torch.tensor(perm_tuple, dtype=torch.long, device=wo.device)

    wi_perm = wi.index_select(0, idx_in).clone()
    wo_perm = wo.index_select(1, idx_out).clone()
    bi_perm = (
        bi.index_select(0, torch.tensor(perm_tuple, dtype=torch.long, device=bi.device)).clone()
        if bi is not None
        else None
    )

    # Exact inverse-permutation round-trip check via verify_weight_gap
    inv_in = torch.tensor(inv_tuple, dtype=torch.long, device=wi_perm.device)
    inv_out = torch.tensor(inv_tuple, dtype=torch.long, device=wo_perm.device)
    rt_in_gap = _safe_weight_gap(wi.cpu(), wi_perm.index_select(0, inv_in).cpu())
    rt_out_gap = _safe_weight_gap(wo.cpu(), wo_perm.index_select(1, inv_out).cpu())

    bit_exact = (
        elementwise_activation and (rt_in_gap.max_abs == 0.0) and (rt_out_gap.max_abs == 0.0)
    )
    preconditions: tuple[str, ...]
    if elementwise_activation:
        preconditions = (
            f"perm is a verified bijection of 0..{d - 1}",
            "elementwise_activation=True: hidden-unit activations are bit-exact under permutation",
            "downstream dot-product summation order may still differ by rounding ULP",
        )
    else:
        preconditions = (
            f"perm is a verified bijection of 0..{d - 1}",
            "elementwise_activation=False: bit_exact=False because non-elementwise activations "
            "(e.g. LayerNorm/Softmax/GroupNorm) depend on channel reduction order or grouping",
        )

    return PermutationResult(
        w_in=wi_perm,
        w_out=wo_perm,
        b_in=bi_perm,
        perm=perm_tuple,
        inv_perm=inv_tuple,
        elementwise_activation=elementwise_activation,
        bit_exact=bit_exact,
        roundtrip_in_gap=rt_in_gap,
        roundtrip_out_gap=rt_out_gap,
        preconditions=preconditions,
    )
