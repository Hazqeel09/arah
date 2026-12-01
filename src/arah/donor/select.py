"""Donor unit selection records, mandatory controls, signal discipline, and evidence-bound
rationales (INH.3, INH.10, INH.11).

Records ALL candidates' signals and measured outcomes (never just winners), computes exact
capture fractions, enforces mandatory matched/magnitude/calibration-swap controls (plus
blinded-permuted controls for LLM weight-reading and random-init controls for SAE features),
keeps every selection ``"heuristic"`` until beating controls under an anytime-valid e-process,
and binds rationales strictly to 64-hex content digests.

Off-POSIX safe: pure Python + :mod:`arah.eval.sequential` (zero eager ``arah.store`` or
``fcntl`` imports).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from arah._canonical import canonical_digest, canonical_dumps
from arah.errors import DonorError, EvalError
from arah.eval.sequential import grapa_eprocess

__all__ = [
    "CandidateOutcome",
    "JustifiedBy",
    "Rationale",
    "SelectionControls",
    "SelectionRecord",
    "SelectionStatus",
    "select_donor_units",
    "spearman_brown_replicates",
]

SelectionStatus = Literal["heuristic", "checked"]
JustifiedBy = Literal["signal", "llm_reading", "sae", "knowledge_neurons"]

_JUSTIFIED_BY_VALUES = frozenset({"signal", "llm_reading", "sae", "knowledge_neurons"})
_STATUS_VALUES = frozenset({"heuristic", "checked"})
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_MEAN_DOWNSCALE_THRESHOLD = math.ldexp(1.0, 512)


# --------------------------------------------------------------------------- Validation helpers


def _canonical_zero(x: float) -> float:
    return 0.0 if x == 0.0 else x


def _req_nonempty_str(value: object, name: str, *, code: str = "donor.select_invalid") -> str:
    if type(value) is not str or not value.strip():
        raise DonorError(f"{name} must be a non-empty str, got {value!r}", code=code)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise DonorError(f"{name} must be valid UTF-8 (no lone surrogates)", code=code) from exc
    return value


def _req_hex64(value: object, name: str, *, code: str = "donor.select_invalid") -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise DonorError(
            f"{name} must be 64 lowercase hex characters, got {value!r}",
            code=code,
        )
    return value


def _req_finite_float(value: object, name: str, *, code: str = "donor.select_invalid") -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise DonorError(
            f"{name} must be a finite real number (not bool/complex), got {type(value).__name__}",
            code=code,
        )
    try:
        out = float(value)
    except OverflowError as exc:
        raise DonorError(f"{name} overflows float64, got {value!r}", code=code) from exc
    if not math.isfinite(out):
        raise DonorError(f"{name} must be finite, got {value!r}", code=code)
    return _canonical_zero(out)


def _req_nonneg_float(value: object, name: str, *, code: str = "donor.select_invalid") -> float:
    x = _req_finite_float(value, name, code=code)
    if x < 0.0:
        raise DonorError(f"{name} must be >= 0, got {x!r}", code=code)
    return x


def _req_open_unit_float(value: object, name: str, *, code: str = "donor.select_invalid") -> float:
    x = _req_finite_float(value, name, code=code)
    if not (0.0 < x < 1.0):
        raise DonorError(f"{name} must lie strictly in (0, 1), got {x!r}", code=code)
    return x


def _req_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    code: str = "donor.select_invalid",
) -> int:
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise DonorError(f"{name} must be an int (not bool), got {type(value).__name__}", code=code)
    n = int(value)
    if min_value is not None and n < min_value:
        raise DonorError(f"{name} must be >= {min_value}, got {n}", code=code)
    if max_value is not None and n > max_value:
        raise DonorError(f"{name} must be <= {max_value}, got {n}", code=code)
    return n


def _exact_mean(xs: Sequence[float]) -> float:
    max_abs = max(abs(x) for x in xs)
    if max_abs == 0.0:
        return 0.0
    if max_abs > _MEAN_DOWNSCALE_THRESHOLD:
        _, exp = math.frexp(max_abs)
        scale = math.ldexp(1.0, max(0, exp - 512))
        return _canonical_zero((math.fsum(x / scale for x in xs) / len(xs)) * scale)
    return _canonical_zero(math.fsum(xs) / len(xs))


# --------------------------------------------------------------------------- Data structures


@dataclass(frozen=True)
class Rationale:
    """Evidence-bound rationale tying an author's reasoning strictly to 64-hex input digests.

    Refuses empty ``inputs``, malformed digests, and ungrounded (empty) hyperparameter
    justifications.
    """

    author: str
    text: str
    inputs: tuple[str, ...]
    hyperparameter_justifications: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        _req_nonempty_str(self.author, "Rationale.author", code="donor.rationale_invalid")
        _req_nonempty_str(self.text, "Rationale.text", code="donor.rationale_invalid")
        if isinstance(self.inputs, str | bytes) or not isinstance(self.inputs, Sequence):
            raise DonorError(
                f"Rationale.inputs must be a non-empty sequence of 64-hex digests, "
                f"got {type(self.inputs).__name__}",
                code="donor.rationale_invalid",
            )
        if len(self.inputs) == 0:
            raise DonorError(
                "Rationale.inputs must be non-empty; every rationale must bind to exact "
                "64-hex digests of the records read",
                code="donor.rationale_ungrounded",
            )
        checked_inputs = tuple(
            _req_hex64(item, f"Rationale.inputs[{idx}]", code="donor.rationale_invalid")
            for idx, item in enumerate(self.inputs)
        )
        object.__setattr__(self, "inputs", checked_inputs)

        if self.hyperparameter_justifications is not None:
            if not isinstance(self.hyperparameter_justifications, Mapping):
                raise DonorError(
                    "Rationale.hyperparameter_justifications must be a mapping",
                    code="donor.rationale_invalid",
                )
            frozen_hp: dict[str, str] = {}
            for k, v in self.hyperparameter_justifications.items():
                key = _req_nonempty_str(
                    k, "Rationale.hyperparameter_justifications key", code="donor.rationale_invalid"
                )
                val = _req_nonempty_str(
                    v,
                    f"Rationale.hyperparameter_justifications[{key!r}]",
                    code="donor.rationale_ungrounded",
                )
                frozen_hp[key] = val
            object.__setattr__(self, "hyperparameter_justifications", MappingProxyType(frozen_hp))

    def to_json(self) -> dict[str, Any]:
        return {
            "author": self.author,
            "hyperparameter_justifications": (
                None
                if self.hyperparameter_justifications is None
                else dict(self.hyperparameter_justifications)
            ),
            "inputs": list(self.inputs),
            "text": self.text,
        }

    def digest(self) -> str:
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class CandidateOutcome:
    """Single candidate unit's selection signal and measured post-selection outcome."""

    unit_id: str
    layer_name: str
    signal_value: float
    measured_outcome: float

    def __post_init__(self) -> None:
        _req_nonempty_str(self.unit_id, "CandidateOutcome.unit_id")
        _req_nonempty_str(self.layer_name, "CandidateOutcome.layer_name")
        sig = _req_finite_float(self.signal_value, "CandidateOutcome.signal_value")
        meas = _req_finite_float(self.measured_outcome, "CandidateOutcome.measured_outcome")
        object.__setattr__(self, "signal_value", sig)
        object.__setattr__(self, "measured_outcome", meas)

    def to_json(self) -> dict[str, Any]:
        return {
            "layer_name": self.layer_name,
            "measured_outcome": self.measured_outcome,
            "signal_value": self.signal_value,
            "unit_id": self.unit_id,
        }


@dataclass(frozen=True)
class SelectionControls:
    """Mandatory control baselines for donor unit selection (INH.3).

    * ``random_matched_outcome``: random selection of the same size, matched per layer.
    * ``magnitude_only_outcome``: magnitude-only baseline.
    * ``calibration_swap_outcome``: calibration-swap control.
    * ``blinded_permuted_outcome``: mandatory when ``justified_by == "llm_reading"``.
    * ``sae_random_init_outcome``: mandatory when ``justified_by == "sae"``.
    """

    random_matched_outcome: float
    magnitude_only_outcome: float
    calibration_swap_outcome: float
    blinded_permuted_outcome: float | None = None
    sae_random_init_outcome: float | None = None

    def __post_init__(self) -> None:
        rand = _req_finite_float(
            self.random_matched_outcome, "SelectionControls.random_matched_outcome"
        )
        mag = _req_finite_float(
            self.magnitude_only_outcome, "SelectionControls.magnitude_only_outcome"
        )
        cal = _req_finite_float(
            self.calibration_swap_outcome, "SelectionControls.calibration_swap_outcome"
        )
        blind = (
            None
            if self.blinded_permuted_outcome is None
            else _req_finite_float(
                self.blinded_permuted_outcome, "SelectionControls.blinded_permuted_outcome"
            )
        )
        sae = (
            None
            if self.sae_random_init_outcome is None
            else _req_finite_float(
                self.sae_random_init_outcome, "SelectionControls.sae_random_init_outcome"
            )
        )
        object.__setattr__(self, "random_matched_outcome", rand)
        object.__setattr__(self, "magnitude_only_outcome", mag)
        object.__setattr__(self, "calibration_swap_outcome", cal)
        object.__setattr__(self, "blinded_permuted_outcome", blind)
        object.__setattr__(self, "sae_random_init_outcome", sae)

    def to_json(self) -> dict[str, Any]:
        return {
            "blinded_permuted_outcome": self.blinded_permuted_outcome,
            "calibration_swap_outcome": self.calibration_swap_outcome,
            "magnitude_only_outcome": self.magnitude_only_outcome,
            "random_matched_outcome": self.random_matched_outcome,
            "sae_random_init_outcome": self.sae_random_init_outcome,
        }


@dataclass(frozen=True)
class SelectionRecord:
    """Canonical record of a donor unit selection step (INH.3).

    Stores ALL candidates' signals and measured outcomes, picked unit IDs, exact capture
    fraction ``(picked - random) / (oracle - random)``, replacement operator, resource counts,
    mandatory controls, epistemic status (``"heuristic"`` until beating all controls under an
    anytime-valid e-process), and optional evidence-bound :class:`Rationale`.
    """

    donor_digest: str
    unit_grammar: str
    candidates: tuple[CandidateOutcome, ...]
    picked_ids: tuple[str, ...]
    picked_outcome: float
    oracle_outcome: float
    capture_fraction: float | None
    rule_source_hash: str
    calibration_digest: str
    forward_passes: int
    backward_passes: int
    seed: int
    replacement_operator: str
    controls: SelectionControls
    status: SelectionStatus
    rationale: Rationale | None = None
    justified_by: JustifiedBy = "signal"
    e_value: float | None = None
    alpha: float = 0.05
    missing_controls: tuple[str, ...] = ()
    status_reason: str = "unspecified"

    def __post_init__(self) -> None:
        _req_hex64(self.donor_digest, "SelectionRecord.donor_digest")
        _req_nonempty_str(self.unit_grammar, "SelectionRecord.unit_grammar")
        if not isinstance(self.candidates, tuple) or len(self.candidates) == 0:
            raise DonorError(
                "SelectionRecord.candidates must be a non-empty tuple of CandidateOutcome",
                code="donor.select_invalid",
            )
        cand_ids: set[str] = set()
        for c in self.candidates:
            if not isinstance(c, CandidateOutcome):
                raise DonorError(
                    "SelectionRecord.candidates elements must be CandidateOutcome instances",
                    code="donor.select_invalid",
                )
            if c.unit_id in cand_ids:
                raise DonorError(
                    f"SelectionRecord.candidates contains duplicate unit_id {c.unit_id!r}",
                    code="donor.select_invalid",
                )
            cand_ids.add(c.unit_id)
        if not isinstance(self.picked_ids, tuple) or len(self.picked_ids) == 0:
            raise DonorError(
                "SelectionRecord.picked_ids must be a non-empty tuple of unit IDs",
                code="donor.select_invalid",
            )
        seen_picked: set[str] = set()
        for pid in self.picked_ids:
            if type(pid) is not str or pid not in cand_ids:
                raise DonorError(
                    "SelectionRecord.picked_ids must be a subset of candidate unit_ids",
                    code="donor.select_invalid",
                )
            if pid in seen_picked:
                raise DonorError(
                    f"SelectionRecord.picked_ids contains duplicate unit_id {pid!r}",
                    code="donor.select_invalid",
                )
            seen_picked.add(pid)
        picked = _req_finite_float(self.picked_outcome, "SelectionRecord.picked_outcome")
        oracle = _req_finite_float(self.oracle_outcome, "SelectionRecord.oracle_outcome")
        cap = (
            None
            if self.capture_fraction is None
            else _req_finite_float(self.capture_fraction, "SelectionRecord.capture_fraction")
        )
        _req_hex64(self.rule_source_hash, "SelectionRecord.rule_source_hash")
        _req_hex64(self.calibration_digest, "SelectionRecord.calibration_digest")
        fp = _req_int(self.forward_passes, "SelectionRecord.forward_passes", min_value=0)
        bp = _req_int(self.backward_passes, "SelectionRecord.backward_passes", min_value=0)
        sd = _req_int(self.seed, "SelectionRecord.seed")
        _req_nonempty_str(self.replacement_operator, "SelectionRecord.replacement_operator")
        if not isinstance(self.controls, SelectionControls):
            raise DonorError(
                "SelectionRecord.controls must be a SelectionControls instance",
                code="donor.select_invalid",
            )
        if self.status not in _STATUS_VALUES:
            raise DonorError(
                f"SelectionRecord.status must be 'heuristic' or 'checked', got {self.status!r}",
                code="donor.select_invalid",
            )
        if self.rationale is not None and not isinstance(self.rationale, Rationale):
            raise DonorError(
                "SelectionRecord.rationale must be a Rationale or None",
                code="donor.select_invalid",
            )
        if self.justified_by not in _JUSTIFIED_BY_VALUES:
            raise DonorError(
                f"SelectionRecord.justified_by must be one of {sorted(_JUSTIFIED_BY_VALUES)}, "
                f"got {self.justified_by!r}",
                code="donor.select_invalid",
            )
        ev = (
            None
            if self.e_value is None
            else _req_nonneg_float(self.e_value, "SelectionRecord.e_value")
        )
        a = _req_open_unit_float(self.alpha, "SelectionRecord.alpha")
        if not isinstance(self.missing_controls, tuple):
            raise DonorError(
                "SelectionRecord.missing_controls must be a tuple of non-empty strings",
                code="donor.select_invalid",
            )
        seen_missing: set[str] = set()
        for idx, mc in enumerate(self.missing_controls):
            mc_str = _req_nonempty_str(mc, f"SelectionRecord.missing_controls[{idx}]")
            if mc_str in seen_missing:
                raise DonorError(
                    f"SelectionRecord.missing_controls contains duplicate entry {mc_str!r}",
                    code="donor.select_invalid",
                )
            seen_missing.add(mc_str)
        _req_nonempty_str(self.status_reason, "SelectionRecord.status_reason")

        if self.status == "checked":
            if self.missing_controls:
                raise DonorError(
                    "SelectionRecord with status='checked' cannot have missing_controls",
                    code="donor.select_invalid",
                )
            if (
                self.justified_by == "llm_reading"
                and self.controls.blinded_permuted_outcome is None
            ):
                raise DonorError(
                    "SelectionRecord with status='checked' and justified_by='llm_reading' "
                    "requires controls.blinded_permuted_outcome",
                    code="donor.select_invalid",
                )
            if self.justified_by == "sae" and self.controls.sae_random_init_outcome is None:
                raise DonorError(
                    "SelectionRecord with status='checked' and justified_by='sae' "
                    "requires controls.sae_random_init_outcome",
                    code="donor.select_invalid",
                )
            control_values = [
                self.controls.random_matched_outcome,
                self.controls.magnitude_only_outcome,
                self.controls.calibration_swap_outcome,
            ]
            if self.controls.blinded_permuted_outcome is not None:
                control_values.append(self.controls.blinded_permuted_outcome)
            if self.controls.sae_random_init_outcome is not None:
                control_values.append(self.controls.sae_random_init_outcome)
            if not all(picked > cv for cv in control_values):
                raise DonorError(
                    "SelectionRecord with status='checked' requires picked_outcome to strictly "
                    "beat all mandatory controls",
                    code="donor.select_invalid",
                )
            if ev is None or Fraction(ev) * Fraction(a) < 1:
                raise DonorError(
                    "SelectionRecord with status='checked' requires a passing e_value "
                    "(e_value * alpha >= 1)",
                    code="donor.select_invalid",
                )

        object.__setattr__(self, "picked_outcome", picked)
        object.__setattr__(self, "oracle_outcome", oracle)
        object.__setattr__(self, "capture_fraction", cap)
        object.__setattr__(self, "forward_passes", fp)
        object.__setattr__(self, "backward_passes", bp)
        object.__setattr__(self, "seed", sd)
        object.__setattr__(self, "e_value", ev)
        object.__setattr__(self, "alpha", a)

    def to_json(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "backward_passes": self.backward_passes,
            "calibration_digest": self.calibration_digest,
            "candidates": [c.to_json() for c in self.candidates],
            "capture_fraction": self.capture_fraction,
            "controls": self.controls.to_json(),
            "donor_digest": self.donor_digest,
            "e_value": self.e_value,
            "forward_passes": self.forward_passes,
            "justified_by": self.justified_by,
            "missing_controls": list(self.missing_controls),
            "oracle_outcome": self.oracle_outcome,
            "picked_ids": list(self.picked_ids),
            "picked_outcome": self.picked_outcome,
            "rationale": None if self.rationale is None else self.rationale.to_json(),
            "replacement_operator": self.replacement_operator,
            "rule_source_hash": self.rule_source_hash,
            "seed": self.seed,
            "status": self.status,
            "status_reason": self.status_reason,
            "unit_grammar": self.unit_grammar,
        }

    def to_canonical_json(self) -> str:
        return canonical_dumps(self.to_json())

    def digest(self) -> str:
        return canonical_digest(self.to_json())


# --------------------------------------------------------------------------- Selection & Signal


def select_donor_units(
    candidates: Sequence[CandidateOutcome],
    *,
    donor_digest: str,
    unit_grammar: str,
    k: int,
    rule_source: str,
    calibration_digest: str,
    controls: SelectionControls,
    rationale: Rationale | None = None,
    seed: int = 0,
    replacement_operator: str = "zero",
    e_value: float | None = None,
    e_process_deltas: Sequence[float] | None = None,
    e_process_low: float = -1.0,
    e_process_high: float = 1.0,
    alpha: float = 0.05,
    justified_by: JustifiedBy = "signal",
    forward_passes: int = 0,
    backward_passes: int = 0,
    picked_outcome: float | None = None,
    oracle_outcome: float | None = None,
) -> SelectionRecord:
    """Select top-``k`` donor units by ``signal_value``, record ALL candidate signals and
    measured outcomes, compute capture fraction, and gate status against mandatory controls
    under an anytime-valid e-process.

    Requires ``controls.blinded_permuted_outcome`` when ``justified_by == "llm_reading"`` and
    ``controls.sae_random_init_outcome`` when ``justified_by == "sae"``; if missing, status
    remains ``"heuristic"`` with an explicit ``missing_controls`` note.
    """
    if isinstance(candidates, str | bytes) or not isinstance(candidates, Sequence):
        raise DonorError(
            f"candidates must be a non-empty sequence of CandidateOutcome, "
            f"got {type(candidates).__name__}",
            code="donor.select_invalid",
        )
    if len(candidates) == 0:
        raise DonorError("candidates must be non-empty", code="donor.select_invalid")
    cand_tuple: tuple[CandidateOutcome, ...] = tuple(candidates)
    seen_ids: set[str] = set()
    for idx, c in enumerate(cand_tuple):
        if not isinstance(c, CandidateOutcome):
            raise DonorError(
                f"candidates[{idx}] must be a CandidateOutcome, got {type(c).__name__}",
                code="donor.select_invalid",
            )
        if c.unit_id in seen_ids:
            raise DonorError(
                f"duplicate candidate unit_id {c.unit_id!r}",
                code="donor.select_invalid",
            )
        seen_ids.add(c.unit_id)

    d_digest = _req_hex64(donor_digest, "donor_digest")
    grammar = _req_nonempty_str(unit_grammar, "unit_grammar")
    k_int = _req_int(k, "k", min_value=1, max_value=len(cand_tuple))
    rule = _req_nonempty_str(rule_source, "rule_source")
    cal_digest = _req_hex64(calibration_digest, "calibration_digest")
    if not isinstance(controls, SelectionControls):
        raise DonorError(
            f"controls must be a SelectionControls, got {type(controls).__name__}",
            code="donor.select_invalid",
        )
    if rationale is not None and not isinstance(rationale, Rationale):
        raise DonorError(
            f"rationale must be a Rationale or None, got {type(rationale).__name__}",
            code="donor.select_invalid",
        )
    sd = _req_int(seed, "seed")
    rep_op = _req_nonempty_str(replacement_operator, "replacement_operator")
    a = _req_open_unit_float(alpha, "alpha")
    if justified_by not in _JUSTIFIED_BY_VALUES:
        raise DonorError(
            f"justified_by must be one of {sorted(_JUSTIFIED_BY_VALUES)}, got {justified_by!r}",
            code="donor.select_invalid",
        )
    fp = _req_int(forward_passes, "forward_passes", min_value=0)
    bp = _req_int(backward_passes, "backward_passes", min_value=0)

    if e_value is not None and e_process_deltas is not None:
        raise DonorError(
            "pass either e_value or e_process_deltas, not both",
            code="donor.select_invalid",
        )

    # Deterministic top-k ranking by descending signal_value (tie-broken by unit_id)
    ranked_by_signal = sorted(cand_tuple, key=lambda c: (-c.signal_value, c.unit_id))
    picked_cands = ranked_by_signal[:k_int]
    picked_ids = tuple(c.unit_id for c in picked_cands)

    ranked_by_outcome = sorted(cand_tuple, key=lambda c: (-c.measured_outcome, c.unit_id))
    oracle_cands = ranked_by_outcome[:k_int]

    picked_val = (
        _exact_mean([c.measured_outcome for c in picked_cands])
        if picked_outcome is None
        else _req_finite_float(picked_outcome, "picked_outcome")
    )
    oracle_val = (
        _exact_mean([c.measured_outcome for c in oracle_cands])
        if oracle_outcome is None
        else _req_finite_float(oracle_outcome, "oracle_outcome")
    )

    rand_val = controls.random_matched_outcome
    denom = oracle_val - rand_val
    if not math.isfinite(denom):
        raise DonorError(
            "oracle_outcome - random_matched_outcome overflowed float64",
            code="donor.select_invalid",
        )
    capture: float | None = None
    if denom > 0.0:
        num = picked_val - rand_val
        if not math.isfinite(num):
            raise DonorError(
                "picked_outcome - random_matched_outcome overflowed float64",
                code="donor.select_invalid",
            )
        raw_cap = num / denom
        if not math.isfinite(raw_cap):
            raise DonorError("capture_fraction overflowed float64", code="donor.select_invalid")
        capture = _canonical_zero(raw_cap)

    # Resolve anytime-valid e-process evidence
    resolved_e: float | None = None
    e_passes = False
    if e_process_deltas is not None:
        try:
            eproc = grapa_eprocess(
                e_process_deltas,
                alpha=a,
                mu0=0.0,
                low=e_process_low,
                high=e_process_high,
            )
        except EvalError as exc:
            raise DonorError(
                f"e_process_deltas evaluation failed: {exc}",
                code="donor.select_invalid",
                hint=exc.hint,
            ) from exc
        resolved_e = (
            eproc.max_e_value if math.isfinite(eproc.max_e_value) else math.ldexp(1.0, 1023)
        )
        e_passes = eproc.rejected and (Fraction(resolved_e) * Fraction(a) >= 1)
    elif e_value is not None:
        resolved_e = _req_nonneg_float(e_value, "e_value")
        # Exact threshold comparison: e >= 1 / alpha <=> e * alpha >= 1 (Fraction exact)
        e_passes = Fraction(resolved_e) * Fraction(a) >= 1

    # Check mandatory controls for the stated justification
    missing: list[str] = []
    if justified_by == "llm_reading" and controls.blinded_permuted_outcome is None:
        missing.append("blinded_permuted_outcome")
    if justified_by == "sae" and controls.sae_random_init_outcome is None:
        missing.append("sae_random_init_outcome")

    required_control_values: list[float] = [
        controls.random_matched_outcome,
        controls.magnitude_only_outcome,
        controls.calibration_swap_outcome,
    ]
    if controls.blinded_permuted_outcome is not None:
        required_control_values.append(controls.blinded_permuted_outcome)
    if controls.sae_random_init_outcome is not None:
        required_control_values.append(controls.sae_random_init_outcome)

    beats_controls = all(picked_val > cv for cv in required_control_values)

    if missing:
        status: SelectionStatus = "heuristic"
        reason = (
            f"missing mandatory control(s) for justified_by={justified_by!r}: {', '.join(missing)}"
        )
    elif not beats_controls:
        status = "heuristic"
        reason = "picked outcome did not strictly beat all mandatory controls"
    elif not e_passes:
        status = "heuristic"
        reason = f"anytime-valid e-process threshold (1/alpha={1.0 / a:g}) not reached"
    else:
        status = "checked"
        reason = "beat all mandatory controls under anytime-valid e-process gate"

    rule_hash = hashlib.sha256(rule.encode("utf-8")).hexdigest()

    return SelectionRecord(
        donor_digest=d_digest,
        unit_grammar=grammar,
        candidates=cand_tuple,
        picked_ids=picked_ids,
        picked_outcome=picked_val,
        oracle_outcome=oracle_val,
        capture_fraction=capture,
        rule_source_hash=rule_hash,
        calibration_digest=cal_digest,
        forward_passes=fp,
        backward_passes=bp,
        seed=sd,
        replacement_operator=rep_op,
        controls=controls,
        status=status,
        rationale=rationale,
        justified_by=justified_by,
        e_value=resolved_e,
        alpha=a,
        missing_controls=tuple(missing),
        status_reason=reason,
    )


def spearman_brown_replicates(single_reliability: float, target_reliability: float) -> int:
    """Exact Spearman-Brown replicate count ``ceil(r_target * (1 - r_1) / (r_1 * (1 - r_target)))``.

    Computed in exact :class:`fractions.Fraction` arithmetic (from shortest round-trip decimal
    representation so decimal inputs like ``0.8`` or ``0.9`` never suffer binary-float ULP
    overshoot). Returns at least ``1``.
    """
    r1 = _req_open_unit_float(single_reliability, "single_reliability", code="donor.signal_invalid")
    rt = _req_open_unit_float(target_reliability, "target_reliability", code="donor.signal_invalid")
    f_r1 = Fraction(str(r1))
    f_rt = Fraction(str(rt))
    ratio = (f_rt * (1 - f_r1)) / (f_r1 * (1 - f_rt))
    k = (ratio.numerator + ratio.denominator - 1) // ratio.denominator
    return max(1, int(k))
