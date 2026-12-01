"""Walsh-Hadamard Boolean hypercube epistasis decomposition, Kiefer-Wolfowitz D-optimal
active probe selection, correlated hit-portfolio envelopes, and multi-finding e-BH selection.

Implements pure mathematical identities from:
- ``Formal.Biophysics.Epistasis`` (Boolean hypercube Walsh-Hadamard harmonic analysis),
- ``Formal.Stats.ExperimentalDesign`` (Sherman-Morrison, Matrix Det Lemma, Kiefer-Wolfowitz),
- ``Formal.Stats.PortfolioBounds`` (Dawson-Sankoff, Chung-Erdos, Hunter-Worsley, exchangeable),
and reuses :func:`arah.eval.sequential.e_bh`.

Off-POSIX safe: pure Python + NumPy (zero eager imports of ``torch``, ``arah.store``, or ``fcntl``).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from arah.errors import EvalError, FeedbackError
from arah.eval.sequential import EBHResult, e_bh

__all__ = [
    "ActiveProbePlan",
    "EpistasisReport",
    "FindingSelectionResult",
    "PortfolioBoundResult",
    "correlated_portfolio_bounds",
    "select_active_probes_d_optimal",
    "select_significant_findings",
    "walsh_hadamard_epistasis",
]

_MAX_EPISTASIS_EDITS = 10
_F64_EPS = 2.220446049250313e-16
_LOG_MAX_F64 = math.log(sys.float_info.max)


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _check_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool | np.bool_ | complex | np.complexfloating) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise FeedbackError(
            f"{name} must be a finite real number, got {type(value).__name__}",
            code="fb.invalid",
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise FeedbackError(
            f"{name} overflows float64, got {value!r}",
            code="fb.overflow",
        ) from exc
    if not math.isfinite(out):
        raise FeedbackError(f"{name} must be finite, got {value!r}", code="fb.nonfinite")
    return _canonical_zero(out)


def _check_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise FeedbackError(
            f"{name} must be an int, got {type(value).__name__}",
            code="fb.invalid",
        )
    n = int(value)
    if min_value is not None and n < min_value:
        raise FeedbackError(f"{name} must be >= {min_value}, got {n!r}", code="fb.invalid")
    return n


def _contains_bool(obj: object) -> bool:
    if isinstance(obj, bool | np.bool_):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == np.bool_ or (
            obj.dtype == object and any(_contains_bool(x) for x in obj.ravel().tolist())
        )
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(obj, torch_mod.Tensor):
        return bool(obj.dtype == torch_mod.bool)
    if isinstance(obj, str | bytes):
        return False
    if isinstance(obj, Sequence):
        return any(_contains_bool(x) for x in obj)
    return False


def _to_f64_array(values: object, name: str) -> NDArray[np.float64]:
    if isinstance(values, str | bytes):
        raise FeedbackError(
            f"{name} must be a numeric array/sequence, got {type(values).__name__}",
            code="fb.invalid",
        )
    if _contains_bool(values):
        raise FeedbackError(f"{name} must not contain bool values", code="fb.invalid")

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(values, torch_mod.Tensor):
        t = values.detach().cpu()
        if t.dtype == torch_mod.bool or t.is_complex():
            raise FeedbackError(
                f"{name} must be real numeric (not bool/complex), got {t.dtype}",
                code="fb.invalid",
            )
        if t.ndim == 0:
            raise FeedbackError(f"{name} must not be 0-D", code="fb.invalid")
        arr = t.to(torch_mod.float64).numpy()
    else:
        try:
            raw = np.asarray(values)
        except (ValueError, TypeError) as exc:
            raise FeedbackError(
                f"{name} could not be converted to numeric array: {exc}",
                code="fb.invalid",
            ) from exc
        if raw.ndim == 0:
            raise FeedbackError(f"{name} must not be a 0-D scalar array", code="fb.invalid")
        if raw.dtype.kind not in {"i", "u", "f"}:
            raise FeedbackError(
                f"{name} must contain finite real numeric values, got dtype {raw.dtype}",
                code="fb.invalid",
            )
        try:
            arr = raw.astype(np.float64, copy=False)
        except (ValueError, TypeError, OverflowError) as exc:
            raise FeedbackError(
                f"{name} overflows or cannot convert to float64: {exc}",
                code="fb.overflow",
            ) from exc

    if arr.size == 0:
        raise FeedbackError(f"{name} must be non-empty", code="fb.invalid")
    if not bool(np.all(np.isfinite(arr))):
        raise FeedbackError(
            f"{name} contains non-finite values (NaN or Inf)",
            code="fb.nonfinite",
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


# ----------------------------------------- 1. Walsh-Hadamard Boolean Hypercube Epistasis


@dataclass(frozen=True)
class EpistasisReport:
    """Exact Walsh-Hadamard Fourier decomposition and sign-epistasis diagnostics over {0,1}^m."""

    edit_names: tuple[str, ...]
    n_edits: int
    walsh_coefficients: tuple[float, ...]
    total_variance: float
    additive_variance: float
    epistatic_variance: float
    epistatic_fraction: float
    order_energy_shares: Mapping[int, float]
    dirichlet_energy: float
    wt_extrapolation_error: float
    has_sign_epistasis: bool
    sign_epistatic_edits: tuple[str, ...]
    reciprocal_sign_epistasis_pairs: tuple[tuple[str, str], ...]
    strict_local_maxima_masks: tuple[int, ...]
    baseline_outcome: float
    best_mask: int
    best_subset: tuple[str, ...]
    best_outcome: float
    recommend_exploratory_branch: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "additive_variance": self.additive_variance,
            "baseline_outcome": self.baseline_outcome,
            "best_mask": self.best_mask,
            "best_outcome": self.best_outcome,
            "best_subset": list(self.best_subset),
            "dirichlet_energy": self.dirichlet_energy,
            "edit_names": list(self.edit_names),
            "epistatic_fraction": self.epistatic_fraction,
            "epistatic_variance": self.epistatic_variance,
            "has_sign_epistasis": self.has_sign_epistasis,
            "n_edits": self.n_edits,
            "order_energy_shares": {str(k): v for k, v in self.order_energy_shares.items()},
            "reciprocal_sign_epistasis_pairs": [
                list(p) for p in self.reciprocal_sign_epistasis_pairs
            ],
            "recommend_exploratory_branch": self.recommend_exploratory_branch,
            "sign_epistatic_edits": list(self.sign_epistatic_edits),
            "strict_local_maxima_masks": list(self.strict_local_maxima_masks),
            "total_variance": self.total_variance,
            "walsh_coefficients": list(self.walsh_coefficients),
            "wt_extrapolation_error": self.wt_extrapolation_error,
        }


def walsh_hadamard_epistasis(
    outcomes: Sequence[float] | NDArray[np.floating[Any]],
    edit_names: Sequence[str],
) -> EpistasisReport:
    """Compute exact O(m 2^m) normalized Walsh-Hadamard Fourier transform, additive vs
    higher-order variance decomposition, Dirichlet edge energy, wild-type extrapolation error,
    sign epistasis detection, and best edit subset over ``{0, 1}^m`` (``1 <= m <= 10``)."""
    if isinstance(edit_names, str | bytes) or not isinstance(edit_names, Sequence):
        raise FeedbackError(
            f"edit_names must be a sequence of distinct non-empty str, "
            f"got {type(edit_names).__name__}",
            code="fb.invalid",
        )
    names_list: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(edit_names):
        if not isinstance(item, str) or not item.strip():
            raise FeedbackError(
                f"edit_names[{idx}] must be a non-empty str, got {item!r}",
                code="fb.invalid",
            )
        if item in seen:
            raise FeedbackError(
                f"duplicate edit name {item!r} in edit_names",
                code="fb.invalid",
            )
        seen.add(item)
        names_list.append(item)

    m = len(names_list)
    if not (1 <= m <= _MAX_EPISTASIS_EDITS):
        raise FeedbackError(
            f"number of edits m must lie in [1, {_MAX_EPISTASIS_EDITS}], got {m}",
            code="fb.invalid",
        )

    out_arr = _to_f64_array(outcomes, "outcomes")
    expected_len = 1 << m
    if out_arr.ndim != 1 or out_arr.size != expected_len:
        raise FeedbackError(
            f"outcomes must be a 1-D sequence of length 2**{m} = {expected_len}, "
            f"got shape {out_arr.shape}",
            code="fb.invalid",
        )

    f_vals = [_canonical_zero(float(v)) for v in out_arr.tolist()]

    # Fast Walsh-Hadamard Transform O(m 2^m) matching Epistasis.lean:
    # spin(false)=+1, spin(true)=-1 -> walsh(S, x) = (-1)^{popcount(S & x)}.
    # Divide by 2 at each butterfly stage so 1e308 inputs never overflow intermediate sums.
    buf = list(f_vals)
    for bit in range(m):
        step = 1 << bit
        stride = step << 1
        for base in range(0, expected_len, stride):
            for offset in range(step):
                u = buf[base + offset]
                v = buf[base + offset + step]
                buf[base + offset] = 0.5 * u + 0.5 * v
                buf[base + offset + step] = 0.5 * u - 0.5 * v

    inv_n = 1.0 / float(expected_len)
    coeffs = [_canonical_zero(v) for v in buf]

    nonconst_max = max((abs(coeffs[mask]) for mask in range(1, expected_len)), default=0.0)
    if nonconst_max == 0.0:
        total_var = 0.0
        add_var = 0.0
        epi_var = 0.0
        epi_frac = 0.0
        shares = {k: 0.0 for k in range(1, m + 1)}
        dirichlet_e = 0.0
    else:
        order_terms_s: dict[int, list[float]] = {k: [] for k in range(1, m + 1)}
        dirichlet_terms_s: list[float] = []
        for mask in range(1, expected_len):
            order = mask.bit_count()
            c_s = coeffs[mask] / nonconst_max
            sq_s = c_s * c_s
            order_terms_s[order].append(sq_s)
            dirichlet_terms_s.append(float(order) * sq_s)

        order_energies_s = {k: math.fsum(order_terms_s[k]) for k in range(1, m + 1)}
        total_var_s = math.fsum(order_energies_s.values())
        add_var_s = order_energies_s[1]
        epi_var_s = math.fsum(order_energies_s[k] for k in range(2, m + 1))
        dirichlet_s = math.fsum(dirichlet_terms_s)

        epi_frac = _canonical_zero(epi_var_s / total_var_s if total_var_s > 0.0 else 0.0)
        shares = {
            k: _canonical_zero(order_energies_s[k] / total_var_s if total_var_s > 0.0 else 0.0)
            for k in range(1, m + 1)
        }

        total_var = _canonical_zero((nonconst_max * total_var_s) * nonconst_max)
        add_var = _canonical_zero((nonconst_max * add_var_s) * nonconst_max)
        epi_var = _canonical_zero((nonconst_max * epi_var_s) * nonconst_max)
        dirichlet_e = _canonical_zero((nonconst_max * dirichlet_s) * nonconst_max)
        if not (
            math.isfinite(total_var)
            and math.isfinite(add_var)
            and math.isfinite(epi_var)
            and math.isfinite(dirichlet_e)
        ):
            raise FeedbackError(
                "epistasis variance or Dirichlet energy overflowed float64",
                code="fb.overflow",
            )

    # Exact wild-type single-mutant additive extrapolation L^2 error (Epistasis.lean Thm 18.2)
    base_val = f_vals[0]
    singles = [f_vals[1 << i] - base_val for i in range(m)]
    wt_diffs: list[float] = []
    for mask in range(expected_len):
        g_wt = base_val + math.fsum(singles[i] for i in range(m) if (mask >> i) & 1)
        diff = f_vals[mask] - g_wt
        if not math.isfinite(diff):
            raise FeedbackError(
                "wild-type extrapolation error overflowed float64",
                code="fb.overflow",
            )
        wt_diffs.append(diff)
    max_wt_diff = max(abs(d) for d in wt_diffs)
    if max_wt_diff == 0.0:
        wt_extrap_err = 0.0
    else:
        wt_s = math.fsum((d / max_wt_diff) ** 2 for d in wt_diffs) * inv_n
        wt_extrap_err = _canonical_zero((max_wt_diff * wt_s) * max_wt_diff)
        if not math.isfinite(wt_extrap_err):
            raise FeedbackError(
                "wild-type extrapolation error overflowed float64",
                code="fb.overflow",
            )

    # Exact sign epistasis and reciprocal sign epistasis detection (Epistasis.lean Thm 18.5).
    # Operate in unit-rescaled coordinates so tolerance is scale-invariant and subtraction
    # never overflows on +-1e308 landscapes.
    max_abs_f = max(abs(v) for v in f_vals)
    if max_abs_f > 0.0:
        f_s = [v / max_abs_f for v in f_vals]
        tol_s = 1e-12
    else:
        f_s = list(f_vals)
        tol_s = 0.0

    sign_epi_edits: list[str] = []
    for i in range(m):
        bit_i = 1 << i
        has_pos = False
        has_neg = False
        for x in range(expected_len):
            if (x & bit_i) == 0:
                delta = f_s[x | bit_i] - f_s[x]
                if delta > tol_s:
                    has_pos = True
                elif delta < -tol_s:
                    has_neg = True
        if has_pos and has_neg:
            sign_epi_edits.append(names_list[i])

    recip_pairs: list[tuple[str, str]] = []
    for i in range(m):
        bi = 1 << i
        for j in range(i + 1, m):
            bj = 1 << j
            found_rse = False
            for x in range(expected_len):
                if (x & (bi | bj)) == 0:
                    f00 = f_s[x]
                    f10 = f_s[x | bi]
                    f01 = f_s[x | bj]
                    f11 = f_s[x | bi | bj]
                    # Valley or peak between (00, 11) and (10, 01)
                    if (
                        f00 > f10 + tol_s
                        and f00 > f01 + tol_s
                        and f11 > f10 + tol_s
                        and f11 > f01 + tol_s
                    ) or (
                        f10 > f00 + tol_s
                        and f10 > f11 + tol_s
                        and f01 > f00 + tol_s
                        and f01 > f11 + tol_s
                    ):
                        found_rse = True
                        break
            if found_rse:
                recip_pairs.append((names_list[i], names_list[j]))

    strict_maxima: list[int] = []
    for x in range(expected_len):
        if all(f_s[x] > f_s[x ^ (1 << i)] + tol_s for i in range(m)):
            strict_maxima.append(x)

    # Best subset: maximize outcome, tie-break by smallest edit count then smallest mask
    best_mask = min(range(expected_len), key=lambda mask: (-f_vals[mask], mask.bit_count(), mask))
    best_subset = tuple(names_list[i] for i in range(m) if (best_mask >> i) & 1)
    best_outcome = f_vals[best_mask]

    any_best_step_dips = (f_s[best_mask] > f_s[0] + tol_s) and any(
        f_s[1 << i] < f_s[0] - tol_s for i in range(m) if (best_mask >> i) & 1
    )
    recommend_branch = bool(sign_epi_edits) or any_best_step_dips

    return EpistasisReport(
        edit_names=tuple(names_list),
        n_edits=m,
        walsh_coefficients=tuple(coeffs),
        total_variance=total_var,
        additive_variance=add_var,
        epistatic_variance=epi_var,
        epistatic_fraction=epi_frac,
        order_energy_shares=MappingProxyType(shares),
        dirichlet_energy=dirichlet_e,
        wt_extrapolation_error=wt_extrap_err,
        has_sign_epistasis=bool(sign_epi_edits),
        sign_epistatic_edits=tuple(sign_epi_edits),
        reciprocal_sign_epistasis_pairs=tuple(recip_pairs),
        strict_local_maxima_masks=tuple(strict_maxima),
        baseline_outcome=base_val,
        best_mask=best_mask,
        best_subset=best_subset,
        best_outcome=best_outcome,
        recommend_exploratory_branch=recommend_branch,
    )


# ------------------------------------ 2. Kiefer-Wolfowitz D-Optimal Active Probe Design


@dataclass(frozen=True)
class ActiveProbePlan:
    """D-optimal active probe subset certified by Kiefer-Wolfowitz max leverage ratio."""

    selected_indices: tuple[int, ...]
    k: int
    n_candidates: int
    feature_dim: int
    reg: float
    log_det: float
    min_eigenvalue: float
    mutual_info_gain: float
    kw_max_leverage_ratio: float
    exchange_swaps: int

    def to_json(self) -> dict[str, Any]:
        return {
            "exchange_swaps": self.exchange_swaps,
            "feature_dim": self.feature_dim,
            "k": self.k,
            "kw_max_leverage_ratio": self.kw_max_leverage_ratio,
            "log_det": self.log_det,
            "min_eigenvalue": self.min_eigenvalue,
            "mutual_info_gain": self.mutual_info_gain,
            "n_candidates": self.n_candidates,
            "reg": self.reg,
            "selected_indices": list(self.selected_indices),
        }


def select_active_probes_d_optimal(
    candidate_features: Any,
    k: int,
    *,
    reg: float = 1e-6,
    max_exchange_iters: int = 50,
) -> ActiveProbePlan:
    """Select ``k`` maximally informative probes maximizing ``log det(sum_{i in S} x_i x_i^T +
    reg * I)`` via Sherman-Morrison greedy initialization + Fedorov 1-swap exchange refinement,
    reporting the Kiefer-Wolfowitz equivalence-theorem max leverage ratio
    ``max_x (k * x^T M^{-1} x) / d`` (``ExperimentalDesign.lean`` Theorems 1, 2, 3, 7)."""
    x = _to_f64_array(candidate_features, "candidate_features")
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
        raise FeedbackError(
            f"candidate_features must be a non-empty 2-D array (N, d), got shape {x.shape}",
            code="fb.invalid",
        )
    n, d = int(x.shape[0]), int(x.shape[1])
    k_int = _check_int(k, "k", min_value=1)
    if k_int > n:
        raise FeedbackError(
            f"k ({k_int}) cannot exceed number of candidates N ({n})",
            code="fb.invalid",
        )
    reg_f = _check_finite_float(reg, "reg")
    if reg_f <= 0.0:
        raise FeedbackError(f"reg must be strictly > 0, got {reg_f!r}", code="fb.invalid")
    max_iters = _check_int(max_exchange_iters, "max_exchange_iters", min_value=0)

    x_scale = float(np.max(np.abs(x)))
    log_reg = math.log(reg_f)
    if x_scale == 0.0:
        selected_sorted = tuple(range(k_int))
        log_det = _canonical_zero(float(d) * log_reg)
        if not math.isfinite(log_det):
            raise FeedbackError(
                "D-optimal active probe log_det overflowed float64",
                code="fb.overflow",
            )
        return ActiveProbePlan(
            selected_indices=selected_sorted,
            k=k_int,
            n_candidates=n,
            feature_dim=d,
            reg=reg_f,
            log_det=log_det,
            min_eigenvalue=reg_f,
            mutual_info_gain=0.0,
            kw_max_leverage_ratio=0.0,
            exchange_swaps=0,
        )

    x_s = x / x_scale
    log_x = math.log(x_scale)
    log_reg_s = log_reg - 2.0 * log_x
    reg_s = (
        math.inf
        if log_reg_s > _LOG_MAX_F64
        else (0.0 if log_reg_s < -745.0 else math.exp(log_reg_s))
    )

    selected_mask = np.zeros(n, dtype=bool)
    selected: list[int] = []
    swaps = 0

    if not math.isfinite(reg_s):
        # reg dominates x^2 completely: pick top-k candidates by squared norm
        row_norms = np.einsum("ij,ij->i", x_s, x_s)
        for _ in range(k_int):
            scores = row_norms.copy()
            scores[selected_mask] = -math.inf
            best_i = int(np.argmax(scores))
            selected.append(best_i)
            selected_mask[best_i] = True
    else:
        # Stage 1: Exact greedy initialization in scaled coordinates without dividing by tiny reg
        row_norms = np.einsum("ij,ij->i", x_s, x_s)
        for step_idx in range(k_int):
            if step_idx == 0:
                scores = row_norms.copy()
                scores[selected_mask] = -math.inf
                best_i = int(np.argmax(scores))
            else:
                x_sel = x_s[selected]
                _, sv, vt = np.linalg.svd(x_sel, full_matrices=False)
                sv_max = float(sv[0]) if sv.size > 0 else 0.0
                tol = max(len(selected), d) * _F64_EPS * sv_max if sv_max > 0.0 else 0.0
                active = sv > tol
                vt_act = vt[active]
                sv_act = sv[active]
                if sv_act.size > 0:
                    proj = x_s @ vt_act.T
                    denom = sv_act * sv_act + reg_s
                    l_par = np.sum((proj * proj) / denom[None, :], axis=1)
                    resid = x_s - proj @ vt_act
                    q_perp = np.einsum("ij,ij->i", resid, resid)
                else:
                    l_par = np.zeros(n, dtype=np.float64)
                    q_perp = row_norms

                if reg_s >= 1e-14:
                    lev = l_par + q_perp / reg_s
                    lev[selected_mask] = -math.inf
                    best_i = int(np.argmax(lev))
                else:
                    q_unsel = np.where(selected_mask, -1.0, q_perp)
                    if float(np.max(q_unsel)) > 1e-24:
                        best_i = int(np.argmax(q_unsel))
                    else:
                        lev = l_par.copy()
                        lev[selected_mask] = -math.inf
                        best_i = int(np.argmax(lev))

            selected.append(best_i)
            selected_mask[best_i] = True

        # Stage 2: Exact Fedorov 1-swap exchange refinement via Cholesky / solve in scaled space
        # det(M - x_i x_i^T + x_j x_j^T) / det(M) = (1 + v_jj)(1 - v_ii) + v_ij^2
        if k_int < n and max_iters > 0:
            eye_d = np.eye(d, dtype=np.float64)
            for _ in range(max_iters):
                x_sel = x_s[selected]
                unsel = np.flatnonzero(~selected_mask)
                x_unsel = x_s[unsel]
                m_s = x_sel.T @ x_sel + reg_s * eye_d
                m_s = 0.5 * (m_s + m_s.T)

                try:
                    l_chol = np.linalg.cholesky(m_s)
                    z_sel = np.linalg.solve(l_chol, x_sel.T)
                    z_unsel = np.linalg.solve(l_chol, x_unsel.T)
                    v_ii = np.einsum("ij,ij->j", z_sel, z_sel)
                    v_jj = np.einsum("ij,ij->j", z_unsel, z_unsel)
                    v_ij = z_sel.T @ z_unsel
                except np.linalg.LinAlgError:
                    _, sv, vt = np.linalg.svd(x_sel, full_matrices=False)
                    sv_max = float(sv[0]) if sv.size > 0 else 0.0
                    tol = max(k_int, d) * _F64_EPS * sv_max if sv_max > 0.0 else 0.0
                    active = sv > tol
                    vt_act = vt[active]
                    sv_act = sv[active]
                    if sv_act.size > 0:
                        proj_u = x_unsel @ vt_act.T
                        resid_u = x_unsel - proj_u @ vt_act
                        q_u = np.einsum("ij,ij->i", resid_u, resid_u)
                    else:
                        q_u = np.einsum("ij,ij->i", x_unsel, x_unsel)
                    if float(np.max(q_u)) > 1e-24 and (
                        reg_s == 0.0 or not math.isfinite(1.0 / reg_s)
                    ):
                        raise FeedbackError(
                            "D-optimal exchange overflowed float64 dynamic range",
                            code="fb.overflow",
                        ) from None
                    if sv_act.size == 0:
                        break
                    inv_sqrt = 1.0 / np.sqrt(sv_act * sv_act + reg_s)
                    z_sel = ((x_sel @ vt_act.T) * inv_sqrt[None, :]).T
                    z_unsel = ((x_unsel @ vt_act.T) * inv_sqrt[None, :]).T
                    v_ii = np.einsum("ij,ij->j", z_sel, z_sel)
                    v_jj = np.einsum("ij,ij->j", z_unsel, z_unsel)
                    v_ij = z_sel.T @ z_unsel

                if not (
                    bool(np.all(np.isfinite(v_ii)))
                    and bool(np.all(np.isfinite(v_jj)))
                    and bool(np.all(np.isfinite(v_ij)))
                ):
                    raise FeedbackError(
                        "D-optimal exchange leverage overflowed float64",
                        code="fb.overflow",
                    )
                with np.errstate(over="ignore", invalid="ignore"):
                    factors = (1.0 - v_ii)[:, None] * (1.0 + v_jj)[None, :] + v_ij * v_ij
                if not bool(np.all(np.isfinite(factors))):
                    raise FeedbackError(
                        "D-optimal exchange factors overflowed float64",
                        code="fb.overflow",
                    )
                flat_best = int(np.argmax(factors))
                row_s, col_u = divmod(flat_best, unsel.size)
                best_factor = float(factors[row_s, col_u])
                if best_factor <= 1.0 + 1e-12:
                    break
                old_idx = selected[row_s]
                new_idx = int(unsel[col_u])
                selected_mask[old_idx] = False
                selected_mask[new_idx] = True
                selected[row_s] = new_idx
                swaps += 1

    selected_sorted = tuple(sorted(selected))
    x_s_final = x_s[list(selected_sorted)]
    _, sv_f, vt_f = np.linalg.svd(x_s_final, full_matrices=False)
    sv_pad = np.zeros(d, dtype=np.float64)
    sv_pad[: sv_f.size] = sv_f

    log_evs: list[float] = []
    for j in range(d):
        sj = float(sv_pad[j])
        log_a = 2.0 * (log_x + math.log(sj)) if sj > 0.0 else -math.inf
        log_evs.append(float(np.logaddexp(log_a, log_reg)))

    min_log_ev = min(log_evs)
    min_eig = (
        math.inf
        if min_log_ev > _LOG_MAX_F64
        else (0.0 if min_log_ev < -745.0 else _canonical_zero(math.exp(min_log_ev)))
    )
    log_det = _canonical_zero(math.fsum(log_evs))
    mi_gain = _canonical_zero(0.5 * math.fsum(ev - log_reg for ev in log_evs))

    # Kiefer-Wolfowitz max leverage ratio for normalized design M_norm = M / k:
    # max_x (x^T M_norm^{-1} x) / d = max_x (k * x^T M^{-1} x) / d
    sv_f_max = float(sv_f[0]) if sv_f.size > 0 else 0.0
    tol_f = max(k_int, d) * _F64_EPS * sv_f_max if sv_f_max > 0.0 else 0.0
    act_f = sv_f > tol_f
    vt_act_f = vt_f[act_f]
    if vt_act_f.shape[0] > 0:
        proj_all = x_s @ vt_act_f.T
        act_indices = np.flatnonzero(act_f).tolist()
        par_weights = np.array(
            [
                0.0
                if (2.0 * log_x - log_evs[idx_j]) < -745.0
                else (
                    math.inf
                    if (2.0 * log_x - log_evs[idx_j]) > _LOG_MAX_F64
                    else math.exp(2.0 * log_x - log_evs[idx_j])
                )
                for idx_j in act_indices
            ],
            dtype=np.float64,
        )
        par_lev = np.sum((proj_all * proj_all) * par_weights[None, :], axis=1)
        resid_all = x_s - proj_all @ vt_act_f
        q_perp_all = np.einsum("ij,ij->i", resid_all, resid_all)
    else:
        par_lev = np.zeros(n, dtype=np.float64)
        q_perp_all = np.einsum("ij,ij->i", x_s, x_s)

    if float(np.max(q_perp_all)) > 1e-24:
        log_orth_w = 2.0 * log_x - log_reg
        if log_orth_w > _LOG_MAX_F64:
            raise FeedbackError(
                "Kiefer-Wolfowitz leverage overflowed float64",
                code="fb.overflow",
            )
        orth_w = 0.0 if log_orth_w < -745.0 else math.exp(log_orth_w)
        all_lev = par_lev + q_perp_all * orth_w
    else:
        all_lev = par_lev

    if not bool(np.all(np.isfinite(all_lev))):
        raise FeedbackError(
            "Kiefer-Wolfowitz leverage overflowed float64",
            code="fb.overflow",
        )
    max_lev_norm = float(k_int) * float(np.max(all_lev))
    kw_ratio = _canonical_zero(max_lev_norm / float(d))

    if not (
        math.isfinite(min_eig)
        and math.isfinite(log_det)
        and math.isfinite(mi_gain)
        and math.isfinite(kw_ratio)
    ):
        raise FeedbackError(
            "D-optimal active probe metrics overflowed float64",
            code="fb.overflow",
        )

    return ActiveProbePlan(
        selected_indices=selected_sorted,
        k=k_int,
        n_candidates=n,
        feature_dim=d,
        reg=reg_f,
        log_det=log_det,
        min_eigenvalue=min_eig,
        mutual_info_gain=mi_gain,
        kw_max_leverage_ratio=kw_ratio,
        exchange_swaps=swaps,
    )


# ----------------------------------------- 3. Correlated Hit-Portfolio Envelopes


@dataclass(frozen=True)
class PortfolioBoundResult:
    """Lean-verified correlated hit-portfolio envelopes (``PortfolioBounds.lean``)."""

    total_budget_k: int
    mean_marginal_prob: float
    mean_pairwise_corr: float
    k_eff: float
    independent_ceiling: float
    exchangeable_lower: float
    exchangeable_upper: float
    dawson_sankoff_lower: float
    chung_erdos_lower: float
    hunter_worsley_upper: float
    correlation_discount: float

    def to_json(self) -> dict[str, Any]:
        return {
            "chung_erdos_lower": self.chung_erdos_lower,
            "correlation_discount": self.correlation_discount,
            "dawson_sankoff_lower": self.dawson_sankoff_lower,
            "exchangeable_lower": self.exchangeable_lower,
            "exchangeable_upper": self.exchangeable_upper,
            "hunter_worsley_upper": self.hunter_worsley_upper,
            "independent_ceiling": self.independent_ceiling,
            "k_eff": self.k_eff,
            "mean_marginal_prob": self.mean_marginal_prob,
            "mean_pairwise_corr": self.mean_pairwise_corr,
            "total_budget_k": self.total_budget_k,
        }


def _max_spanning_tree_weight(weights: NDArray[np.float64]) -> float:
    """Exact maximum spanning tree total edge weight (Prim's algorithm) for Hunter-Worsley bound."""
    m = int(weights.shape[0])
    if m <= 1:
        return 0.0
    in_tree = [False] * m
    in_tree[0] = True
    best_edge = [float(weights[0, j]) for j in range(m)]
    total_terms: list[float] = []
    for _ in range(m - 1):
        nxt = -1
        nxt_w = -math.inf
        for j in range(m):
            if not in_tree[j] and best_edge[j] > nxt_w:
                nxt_w = best_edge[j]
                nxt = j
        if nxt == -1:
            break
        in_tree[nxt] = True
        total_terms.append(max(0.0, nxt_w))
        for j in range(m):
            if not in_tree[j] and float(weights[nxt, j]) > best_edge[j]:
                best_edge[j] = float(weights[nxt, j])
    return math.fsum(total_terms)


def correlated_portfolio_bounds(
    marginal_hit_probs: Sequence[float] | NDArray[np.floating[Any]],
    pairwise_corr: float | Sequence[Sequence[float]] | NDArray[np.floating[Any]],
    *,
    total_budget_k: int,
) -> PortfolioBoundResult:
    """Compute Lean-verified correlated batch hit-probability envelopes
    (``PortfolioBounds.lean`` Theorems 2a, 2b, 2c, 3a, 3b, 3c): independent ceiling,
    positive-correlation discounting, effective independent trials
    ``k_eff = k / (1 + (k - 1) * rho_bar)``, sharp two-sided exchangeable moment envelopes,
    Dawson-Sankoff, Chung-Erdos, and Hunter-Worsley bounds."""
    p_arr = _to_f64_array(marginal_hit_probs, "marginal_hit_probs")
    if p_arr.ndim != 1 or p_arr.size < 1:
        raise FeedbackError(
            f"marginal_hit_probs must be a non-empty 1-D sequence, got shape {p_arr.shape}",
            code="fb.invalid",
        )
    if bool(np.any(p_arr < 0.0)) or bool(np.any(p_arr > 1.0)):
        raise FeedbackError(
            "marginal_hit_probs entries must lie in [0, 1]",
            code="fb.invalid",
        )
    m = int(p_arr.size)
    k = _check_int(total_budget_k, "total_budget_k", min_value=1)
    try:
        k_f = float(k)
    except OverflowError as exc:
        raise FeedbackError(
            f"total_budget_k overflows float64, got {k!r}",
            code="fb.overflow",
        ) from exc
    if not math.isfinite(k_f):
        raise FeedbackError(
            f"total_budget_k overflows float64, got {k!r}",
            code="fb.overflow",
        )
    km1_f = float(k - 1)

    if isinstance(pairwise_corr, bool | np.bool_):
        raise FeedbackError("pairwise_corr must not be bool", code="fb.invalid")
    if isinstance(pairwise_corr, int | float | np.integer | np.floating):
        rho_val = _check_finite_float(pairwise_corr, "pairwise_corr")
        if not (0.0 <= rho_val <= 1.0):
            raise FeedbackError(
                f"pairwise_corr must lie in [0, 1], got {rho_val!r}",
                code="fb.invalid",
            )
        corr_mat = np.full((m, m), rho_val, dtype=np.float64)
        np.fill_diagonal(corr_mat, 1.0)
        rho_bar = rho_val
    else:
        corr_mat = _to_f64_array(pairwise_corr, "pairwise_corr")
        if corr_mat.ndim != 2 or corr_mat.shape != (m, m):
            raise FeedbackError(
                f"pairwise_corr matrix must have shape ({m}, {m}), got {corr_mat.shape}",
                code="fb.invalid",
            )
        if not bool(np.allclose(corr_mat, corr_mat.T, atol=1e-9, rtol=0.0)):
            raise FeedbackError("pairwise_corr matrix must be symmetric", code="fb.invalid")
        if not bool(np.allclose(np.diag(corr_mat), 1.0, atol=1e-9, rtol=0.0)):
            raise FeedbackError("pairwise_corr diagonal entries must equal 1.0", code="fb.invalid")
        if bool(np.any(corr_mat < 0.0)) or bool(np.any(corr_mat > 1.0)):
            raise FeedbackError(
                "pairwise_corr entries must lie in [0, 1] for positive-correlation envelopes",
                code="fb.invalid",
            )
        sym_corr = 0.5 * (corr_mat + corr_mat.T)
        min_corr_eig = float(np.linalg.eigvalsh(sym_corr)[0])
        if min_corr_eig < -1e-9:
            raise FeedbackError(
                f"pairwise_corr matrix must be positive semidefinite "
                f"(min eigenvalue = {min_corr_eig:.6g})",
                code="fb.invalid",
            )
        if m == 1:
            rho_bar = 0.0
        else:
            off_terms = [float(corr_mat[i, j]) for i in range(m) for j in range(m) if i != j]
            rho_bar = _canonical_zero(math.fsum(off_terms) / float(m * (m - 1)))

    p_list = [float(v) for v in p_arr.tolist()]
    p_bar = _canonical_zero(math.fsum(p_list) / float(m))
    k_eff = _canonical_zero(1.0 / (1.0 / k_f + (km1_f / k_f) * rho_bar))

    # Independent hit probability ceiling
    if k == m:
        if any(pi == 1.0 for pi in p_list):
            indep_ceiling = 1.0
        else:
            log_miss = math.fsum(math.log1p(-pi) for pi in p_list)
            indep_ceiling = _canonical_zero(min(1.0, max(0.0, -math.expm1(log_miss))))
    else:
        if p_bar == 1.0:
            indep_ceiling = 1.0
        elif p_bar == 0.0:
            indep_ceiling = 0.0
        else:
            indep_ceiling = _canonical_zero(
                min(1.0, max(0.0, -math.expm1(k_f * math.log1p(-p_bar))))
            )

    # Sharp two-sided exchangeable moment envelopes (PortfolioBounds.lean Thm 3a & 3b)
    if p_bar == 0.0:
        exch_lo, exch_hi = 0.0, 0.0
    elif p_bar == 1.0:
        exch_lo, exch_hi = 1.0, 1.0
    else:
        # Upper: 1 - (1 - p) * (1 - p * (1 - rho))^(k - 1) computed in log1p/expm1 form
        log_miss_hi = math.log1p(-p_bar) + km1_f * math.log1p(-p_bar * (1.0 - rho_bar))
        exch_hi = _canonical_zero(min(1.0, max(0.0, -math.expm1(log_miss_hi))))
        # Lower: (p / (p + rho * (1 - p))) * (1 - ((1 - p) * (1 - rho))^k)
        denom = p_bar + rho_bar * (1.0 - p_bar)
        if rho_bar == 1.0:
            one_minus_x0k = 1.0
        else:
            log_x0 = math.log1p(-p_bar) + math.log1p(-rho_bar)
            one_minus_x0k = -math.expm1(k_f * log_x0)
        exch_lo = _canonical_zero(min(exch_hi, max(0.0, (p_bar / denom) * one_minus_x0k)))

    # Pairwise-correlation bounds (Dawson-Sankoff, Chung-Erdos, Hunter-Worsley).
    if k == m:
        s1 = math.fsum(p_list)
        joint = np.zeros((k, k), dtype=np.float64)
        two_s2_terms: list[float] = []
        for i in range(k):
            pi = p_list[i]
            sd_i = math.sqrt(max(0.0, pi * (1.0 - pi)))
            for j in range(i + 1, k):
                pj = p_list[j]
                sd_j = math.sqrt(max(0.0, pj * (1.0 - pj)))
                p_ij = pi * pj + float(corr_mat[i, j]) * sd_i * sd_j
                p_ij = min(min(pi, pj), max(max(0.0, pi + pj - 1.0), p_ij))
                joint[i, j] = p_ij
                joint[j, i] = p_ij
                two_s2_terms.append(2.0 * p_ij)
        two_s2 = math.fsum(two_s2_terms)

        if s1 <= 0.0:
            chung_erdos = 0.0
            dawson_sankoff = 0.0
            hunter_worsley = 0.0
        else:
            # Factor out s1: s1^2 / (s1 + two_s2) = s1 / (1 + two_s2 / s1) avoids s1^2 underflow
            chung_erdos = _canonical_zero(min(1.0, max(0.0, s1 / (1.0 + two_s2 / s1))))
            # Optimal integer m* >= 1 for Dawson-Sankoff: floor(two_s2 / s1) + 1
            m_star = max(1, math.floor(two_s2 / s1) + 1)
            ds_best = 0.0
            for m_cand in (max(1, m_star - 1), m_star, m_star + 1):
                val = (2.0 / float(m_cand + 1)) * s1 - (1.0 / float(m_cand * (m_cand + 1))) * two_s2
                if val > ds_best:
                    ds_best = val
            dawson_sankoff = _canonical_zero(min(1.0, max(0.0, ds_best)))
            mst_w = _max_spanning_tree_weight(joint)
            hunter_worsley = _canonical_zero(min(1.0, max(0.0, s1 - mst_w)))
    else:
        # O(1) time & O(1) memory closed form for uniform (p_bar, rho_bar) arms of size k
        if p_bar <= 0.0:
            chung_erdos = 0.0
            dawson_sankoff = 0.0
            hunter_worsley = 0.0
        else:
            # Factor out p_bar so p_12 / p_bar never underflows when p_bar ~ 1e-200
            p12_over_p = min(
                1.0,
                max(
                    max(0.0, 2.0 - 1.0 / p_bar) if p_bar > 0.5 else 0.0,
                    p_bar + rho_bar * (1.0 - p_bar),
                ),
            )
            # Chung-Erdos: (k*p)^2 / (k*p + k*(k-1)*p_12) = p / (1/k + ((k-1)/k)*(p_12/p))
            ce_denom = (1.0 / k_f) + (km1_f / k_f) * p12_over_p
            chung_erdos = _canonical_zero(min(1.0, max(0.0, p_bar / ce_denom)))
            # Dawson-Sankoff: ratio = two_s2 / s1 = (k - 1) * (p_12 / p_bar)
            ratio = km1_f * p12_over_p
            m_star = max(1, math.floor(ratio) + 1)
            ds_best = 0.0
            for m_cand in (max(1, m_star - 1), m_star, m_star + 1):
                mc_f = float(m_cand)
                val = ((k_f * p_bar) / (mc_f + 1.0)) * (2.0 - ratio / mc_f)
                if val > ds_best:
                    ds_best = val
            dawson_sankoff = _canonical_zero(min(1.0, max(0.0, ds_best)))
            # Hunter-Worsley: s1 - (k - 1) * p_12 = p_bar + (k - 1) * p_bar * (1 - p_12 / p_bar)
            hw_raw = p_bar + (km1_f * p_bar) * max(0.0, 1.0 - p12_over_p)
            hunter_worsley = _canonical_zero(min(1.0, max(0.0, hw_raw)))

    corr_discount = _canonical_zero(max(0.0, indep_ceiling - exch_hi))

    return PortfolioBoundResult(
        total_budget_k=k,
        mean_marginal_prob=p_bar,
        mean_pairwise_corr=rho_bar,
        k_eff=k_eff,
        independent_ceiling=indep_ceiling,
        exchangeable_lower=exch_lo,
        exchangeable_upper=exch_hi,
        dawson_sankoff_lower=dawson_sankoff,
        chung_erdos_lower=chung_erdos,
        hunter_worsley_upper=hunter_worsley,
        correlation_discount=corr_discount,
    )


# ------------------------------------------- 4. Multi-Finding e-BH Selection


@dataclass(frozen=True)
class FindingSelectionResult:
    """Arbitrary-dependence e-BH selection across candidate feedback findings."""

    selected_names: tuple[str, ...]
    rejected_indices: tuple[int, ...]
    selected_evalues: Mapping[str, float]
    n_candidates: int
    n_selected: int
    alpha: float
    threshold: float
    fdr_bound: float
    dependence: Literal["arbitrary"]
    ebh: EBHResult

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "dependence": self.dependence,
            "ebh": self.ebh.to_json(),
            "fdr_bound": self.fdr_bound,
            "n_candidates": self.n_candidates,
            "n_selected": self.n_selected,
            "rejected_indices": list(self.rejected_indices),
            "selected_evalues": dict(self.selected_evalues),
            "selected_names": list(self.selected_names),
            "threshold": self.threshold,
        }


def select_significant_findings(
    finding_evalues: Mapping[str, float] | Sequence[float],
    *,
    alpha: float = 0.05,
) -> FindingSelectionResult:
    """Apply arbitrary-dependence Wang-Ramdas e-BH (:func:`arah.eval.sequential.e_bh`) across
    candidate feedback findings so multiple-testing false leads do not trigger blind edits."""
    a = _check_finite_float(alpha, "alpha")
    if not (0.0 < a < 1.0):
        raise FeedbackError(f"alpha must lie strictly in (0, 1), got {a!r}", code="fb.invalid")

    names: list[str] = []
    values: list[float] = []
    if isinstance(finding_evalues, Mapping):
        if not finding_evalues:
            raise FeedbackError("finding_evalues must be non-empty", code="fb.invalid")
        for k in finding_evalues:
            if not isinstance(k, str) or not k.strip():
                raise FeedbackError(
                    f"finding_evalues keys must be non-empty str, got {k!r}",
                    code="fb.invalid",
                )
        for k in sorted(finding_evalues):
            ev = _check_finite_float(finding_evalues[k], f"finding_evalues[{k!r}]")
            if ev < 0.0:
                raise FeedbackError(
                    f"finding_evalues[{k!r}] must be >= 0, got {ev!r}",
                    code="fb.invalid",
                )
            names.append(k)
            values.append(ev)
    else:
        if isinstance(finding_evalues, str | bytes) or not isinstance(
            finding_evalues, Sequence | np.ndarray
        ):
            raise FeedbackError(
                f"finding_evalues must be a mapping or 1-D sequence of nonnegative floats, "
                f"got {type(finding_evalues).__name__}",
                code="fb.invalid",
            )
        if isinstance(finding_evalues, np.ndarray) and finding_evalues.ndim != 1:
            raise FeedbackError(
                f"finding_evalues ndarray must be 1-D, got shape {finding_evalues.shape}",
                code="fb.invalid",
            )
        raw_seq = list(finding_evalues)
        if not raw_seq:
            raise FeedbackError("finding_evalues must be non-empty", code="fb.invalid")
        for idx, item in enumerate(raw_seq):
            ev = _check_finite_float(item, f"finding_evalues[{idx}]")
            if ev < 0.0:
                raise FeedbackError(
                    f"finding_evalues[{idx}] must be >= 0, got {ev!r}",
                    code="fb.invalid",
                )
            names.append(f"finding_{idx}")
            values.append(ev)

    try:
        ebh_res = e_bh(values, alpha=a)
    except EvalError as exc:
        raise FeedbackError(str(exc), code="fb.invalid") from exc

    sel_pairs = sorted(
        ((names[i], values[i]) for i in ebh_res.rejected_indices),
        key=lambda pair: (-pair[1], pair[0]),
    )
    sel_names = tuple(name for name, _ in sel_pairs)
    sel_map = MappingProxyType({name: val for name, val in sel_pairs})

    return FindingSelectionResult(
        selected_names=sel_names,
        rejected_indices=ebh_res.rejected_indices,
        selected_evalues=sel_map,
        n_candidates=len(values),
        n_selected=ebh_res.k_star,
        alpha=a,
        threshold=ebh_res.threshold,
        fdr_bound=ebh_res.fdr_bound,
        dependence=ebh_res.dependence,
        ebh=ebh_res,
    )
