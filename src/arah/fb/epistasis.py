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
    # spin(false)=+1, spin(true)=-1 -> walsh(S, x) = (-1)^{popcount(S & x)}
    buf = list(f_vals)
    for bit in range(m):
        step = 1 << bit
        stride = step << 1
        for base in range(0, expected_len, stride):
            for offset in range(step):
                u = buf[base + offset]
                v = buf[base + offset + step]
                buf[base + offset] = u + v
                buf[base + offset + step] = u - v

    inv_n = 1.0 / float(expected_len)
    coeffs = [_canonical_zero(v * inv_n) for v in buf]

    order_energies: dict[int, float] = {k: 0.0 for k in range(1, m + 1)}
    order_terms: dict[int, list[float]] = {k: [] for k in range(1, m + 1)}
    dirichlet_terms: list[float] = []
    for mask in range(1, expected_len):
        order = mask.bit_count()
        sq = coeffs[mask] * coeffs[mask]
        order_terms[order].append(sq)
        dirichlet_terms.append(float(order) * sq)

    for order in range(1, m + 1):
        order_energies[order] = _canonical_zero(math.fsum(order_terms[order]))

    total_var = _canonical_zero(math.fsum(order_energies.values()))
    add_var = order_energies[1]
    epi_var = _canonical_zero(math.fsum(order_energies[k] for k in range(2, m + 1)))
    epi_frac = _canonical_zero(epi_var / total_var if total_var > 0.0 else 0.0)
    shares = {
        k: _canonical_zero(order_energies[k] / total_var if total_var > 0.0 else 0.0)
        for k in range(1, m + 1)
    }
    dirichlet_e = _canonical_zero(math.fsum(dirichlet_terms))

    # Exact wild-type single-mutant additive extrapolation L^2 error (Epistasis.lean Thm 18.2)
    base_val = f_vals[0]
    singles = [f_vals[1 << i] - base_val for i in range(m)]
    wt_err_terms: list[float] = []
    for mask in range(expected_len):
        g_wt = base_val + math.fsum(singles[i] for i in range(m) if (mask >> i) & 1)
        diff = f_vals[mask] - g_wt
        wt_err_terms.append(diff * diff)
    wt_extrap_err = _canonical_zero(math.fsum(wt_err_terms) * inv_n)

    # Exact sign epistasis and reciprocal sign epistasis detection (Epistasis.lean Thm 18.5)
    scale = max(1.0, max(abs(v) for v in f_vals))
    tol = 1e-12 * scale

    sign_epi_edits: list[str] = []
    for i in range(m):
        bit_i = 1 << i
        has_pos = False
        has_neg = False
        for x in range(expected_len):
            if (x & bit_i) == 0:
                delta = f_vals[x | bit_i] - f_vals[x]
                if delta > tol:
                    has_pos = True
                elif delta < -tol:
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
                    f00 = f_vals[x]
                    f10 = f_vals[x | bi]
                    f01 = f_vals[x | bj]
                    f11 = f_vals[x | bi | bj]
                    # Valley or peak between (00, 11) and (10, 01)
                    if (
                        f00 > f10 + tol and f00 > f01 + tol and f11 > f10 + tol and f11 > f01 + tol
                    ) or (
                        f10 > f00 + tol and f10 > f11 + tol and f01 > f00 + tol and f01 > f11 + tol
                    ):
                        found_rse = True
                        break
            if found_rse:
                recip_pairs.append((names_list[i], names_list[j]))

    strict_maxima: list[int] = []
    for x in range(expected_len):
        if all(f_vals[x] > f_vals[x ^ (1 << i)] + tol for i in range(m)):
            strict_maxima.append(x)

    # Best subset: maximize outcome, tie-break by smallest edit count then smallest mask
    best_mask = min(range(expected_len), key=lambda mask: (-f_vals[mask], mask.bit_count(), mask))
    best_subset = tuple(names_list[i] for i in range(m) if (best_mask >> i) & 1)
    best_outcome = f_vals[best_mask]

    any_best_step_dips = (best_outcome > base_val + tol) and any(
        f_vals[1 << i] < base_val - tol for i in range(m) if (best_mask >> i) & 1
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

    # Stage 1: Exact Sherman-Morrison greedy initialization
    m_inv = np.eye(d, dtype=np.float64) / reg_f
    selected_mask = np.zeros(n, dtype=bool)
    selected: list[int] = []

    for _ in range(k_int):
        # Leverage s_i = x_i^T M^{-1} x_i for all candidates
        xm = x @ m_inv
        lev = np.einsum("ij,ij->i", xm, x)
        lev[selected_mask] = -math.inf
        best_i = int(np.argmax(lev))
        selected.append(best_i)
        selected_mask[best_i] = True
        xi = x[best_i]
        v = m_inv @ xi
        s_val = float(np.dot(xi, v))
        m_inv = m_inv - np.outer(v, v) / (1.0 + s_val)

    # Stage 2: Exact Fedorov 1-swap exchange refinement using rank-2 determinant identity
    # det(M - x_i x_i^T + x_j x_j^T) / det(M) = (1 + v_jj)(1 - v_ii) + v_ij^2
    swaps = 0
    if k_int < n and max_iters > 0:
        for _ in range(max_iters):
            x_sel = x[selected]
            m_mat = x_sel.T @ x_sel + reg_f * np.eye(d, dtype=np.float64)
            m_inv = np.linalg.inv(m_mat)

            unsel = np.flatnonzero(~selected_mask)
            x_unsel = x[unsel]
            # v_ii = diag(X_sel M^{-1} X_sel^T)
            sel_m = x_sel @ m_inv
            v_ii = np.einsum("ij,ij->i", sel_m, x_sel)
            # v_jj = diag(X_unsel M^{-1} X_unsel^T)
            unsel_m = x_unsel @ m_inv
            v_jj = np.einsum("ij,ij->i", unsel_m, x_unsel)
            # v_ij = X_sel M^{-1} X_unsel^T, shape (k, n - k)
            v_ij = sel_m @ x_unsel.T

            factors = (1.0 - v_ii)[:, None] * (1.0 + v_jj)[None, :] + v_ij * v_ij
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
    x_final = x[list(selected_sorted)]
    m_final = x_final.T @ x_final + reg_f * np.eye(d, dtype=np.float64)
    m_final = 0.5 * (m_final + m_final.T)
    eigvals = np.linalg.eigvalsh(m_final)
    min_eig = _canonical_zero(float(eigvals[0]))
    log_det = _canonical_zero(math.fsum(math.log(max(float(ev), 1e-300)) for ev in eigvals))
    mi_gain = _canonical_zero(0.5 * (log_det - float(d) * math.log(reg_f)))

    # Kiefer-Wolfowitz max leverage ratio for normalized design M_norm = M / k:
    # max_x (x^T M_norm^{-1} x) / d = max_x (k * x^T M^{-1} x) / d
    m_inv_final = np.linalg.inv(m_final)
    all_lev = np.einsum("ij,ij->i", x @ m_inv_final, x)
    max_lev_norm = float(k_int) * float(np.max(all_lev))
    kw_ratio = _canonical_zero(max_lev_norm / float(d))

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
        if m == 1:
            rho_bar = 0.0
        else:
            off_terms = [float(corr_mat[i, j]) for i in range(m) for j in range(m) if i != j]
            rho_bar = _canonical_zero(math.fsum(off_terms) / float(m * (m - 1)))

    p_list = [float(v) for v in p_arr.tolist()]
    p_bar = _canonical_zero(math.fsum(p_list) / float(m))
    k_eff = _canonical_zero(float(k) / (1.0 + float(k - 1) * rho_bar))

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
                min(1.0, max(0.0, -math.expm1(float(k) * math.log1p(-p_bar))))
            )

    # Sharp two-sided exchangeable moment envelopes (PortfolioBounds.lean Thm 3a & 3b)
    if p_bar == 0.0:
        exch_lo, exch_hi = 0.0, 0.0
    elif p_bar == 1.0:
        exch_lo, exch_hi = 1.0, 1.0
    else:
        # Upper: 1 - (1 - p) * (1 - p * (1 - rho))^(k - 1)
        x1 = 1.0 - p_bar * (1.0 - rho_bar)
        exch_hi = _canonical_zero(min(1.0, max(0.0, 1.0 - (1.0 - p_bar) * (x1 ** (k - 1)))))
        # Lower: (p / (p + rho * (1 - p))) * (1 - ((1 - p) * (1 - rho))^k)
        denom = p_bar + rho_bar * (1.0 - p_bar)
        x0 = (1.0 - p_bar) * (1.0 - rho_bar)
        exch_lo = _canonical_zero(min(exch_hi, max(0.0, (p_bar / denom) * (1.0 - (x0**k)))))

    # Pairwise-correlation bounds (Dawson-Sankoff, Chung-Erdos, Hunter-Worsley).
    # Build pairwise joint hit matrix p_{ij} for the portfolio of size k (using exact arms when
    # k == m, or uniform (p_bar, rho_bar) arms of size k otherwise).
    if k == m:
        p_vec = p_arr
        c_mat = corr_mat
    else:
        p_vec = np.full(k, p_bar, dtype=np.float64)
        c_mat = np.full((k, k), rho_bar, dtype=np.float64)
        np.fill_diagonal(c_mat, 1.0)

    s1 = math.fsum(p_vec.tolist())
    joint = np.zeros((k, k), dtype=np.float64)
    two_s2_terms: list[float] = []
    for i in range(k):
        pi = float(p_vec[i])
        sd_i = math.sqrt(max(0.0, pi * (1.0 - pi)))
        for j in range(i + 1, k):
            pj = float(p_vec[j])
            sd_j = math.sqrt(max(0.0, pj * (1.0 - pj)))
            p_ij = pi * pj + float(c_mat[i, j]) * sd_i * sd_j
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
        chung_erdos = _canonical_zero(min(1.0, max(0.0, (s1 * s1) / (s1 + two_s2))))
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
