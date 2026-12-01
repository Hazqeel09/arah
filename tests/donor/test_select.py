"""Tests for INH.3, 10, 11 donor selection records, mandatory controls, signal discipline,
and evidence-bound rationales."""

from __future__ import annotations

import hashlib
import math

import pytest

from arah._canonical import canonical_digest, canonical_dumps, canonical_loads
from arah.donor.select import (
    CandidateOutcome,
    Rationale,
    SelectionControls,
    SelectionRecord,
    select_donor_units,
    spearman_brown_replicates,
)
from arah.errors import DonorError, EvalError

_HEX_A = "a" * 64
_HEX_B = "b" * 64
_HEX_C = "c" * 64
_HEX_D = "d" * 64


def _make_candidates() -> list[CandidateOutcome]:
    return [
        CandidateOutcome(
            unit_id="u0", layer_name="layer.0", signal_value=0.9, measured_outcome=0.85
        ),
        CandidateOutcome(
            unit_id="u1", layer_name="layer.0", signal_value=0.7, measured_outcome=0.75
        ),
        CandidateOutcome(
            unit_id="u2", layer_name="layer.1", signal_value=0.3, measured_outcome=0.90
        ),
        CandidateOutcome(
            unit_id="u3", layer_name="layer.1", signal_value=0.1, measured_outcome=0.20
        ),
    ]


class TestRationale:
    def test_valid_rationale_and_canonical_json(self) -> None:
        r = Rationale(
            author="llm-reader-v1",
            text="Selected top-2 heads by causal ablation score from inspection record.",
            inputs=(_HEX_A, _HEX_B),
            hyperparameter_justifications={"k": _HEX_C},
        )
        assert r.author == "llm-reader-v1"
        assert r.inputs == (_HEX_A, _HEX_B)
        raw = canonical_dumps(r.to_json())
        assert canonical_loads(raw) == r.to_json()
        assert len(r.digest()) == 64

    def test_rejects_empty_inputs(self) -> None:
        with pytest.raises(DonorError) as exc:
            Rationale(author="llm", text="some claim", inputs=())
        assert exc.value.code == "donor.rationale_ungrounded"

    def test_rejects_non_hex64_inputs(self) -> None:
        for bad in ("abc", "A" * 64, "g" * 64, "a" * 63, "a" * 65, 123):
            with pytest.raises(DonorError):
                Rationale(author="llm", text="claim", inputs=(bad,))  # type: ignore[arg-type]

    def test_rejects_bare_string_as_inputs(self) -> None:
        with pytest.raises(DonorError):
            Rationale(author="llm", text="claim", inputs=_HEX_A)  # type: ignore[arg-type]

    def test_rejects_empty_author_or_text(self) -> None:
        with pytest.raises(DonorError):
            Rationale(author="   ", text="valid", inputs=(_HEX_A,))
        with pytest.raises(DonorError):
            Rationale(author="llm", text="", inputs=(_HEX_A,))

    def test_rejects_ungrounded_hyperparameter_justification(self) -> None:
        with pytest.raises(DonorError) as exc:
            Rationale(
                author="llm",
                text="chose k=2",
                inputs=(_HEX_A,),
                hyperparameter_justifications={"k": "   "},
            )
        assert exc.value.code == "donor.rationale_ungrounded"

    def test_rejects_non_mapping_hyperparameter_justifications(self) -> None:
        with pytest.raises(DonorError):
            Rationale(
                author="llm",
                text="chose k=2",
                inputs=(_HEX_A,),
                hyperparameter_justifications=["k"],  # type: ignore[arg-type]
            )


class TestCandidateAndControlsValidation:
    @pytest.mark.parametrize(
        "bad", [True, False, float("nan"), float("inf"), -float("inf"), 1 + 2j, 10**400, "0.5"]
    )
    def test_candidate_rejects_bad_numerics(self, bad: object) -> None:
        with pytest.raises(DonorError):
            CandidateOutcome("u0", "l0", bad, 0.5)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            CandidateOutcome("u0", "l0", 0.5, bad)  # type: ignore[arg-type]

    def test_candidate_canonicalizes_negative_zero(self) -> None:
        c = CandidateOutcome("u0", "l0", -0.0, -0.0)
        assert math.copysign(1.0, c.signal_value) == 1.0
        assert math.copysign(1.0, c.measured_outcome) == 1.0

    @pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), 1j, 10**400])
    def test_controls_rejects_bad_numerics(self, bad: object) -> None:
        with pytest.raises(DonorError):
            SelectionControls(bad, 0.2, 0.3)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            SelectionControls(0.1, bad, 0.3)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            SelectionControls(0.1, 0.2, bad)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            SelectionControls(0.1, 0.2, 0.3, blinded_permuted_outcome=bad)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            SelectionControls(0.1, 0.2, 0.3, sae_random_init_outcome=bad)  # type: ignore[arg-type]

    def test_controls_canonicalizes_negative_zero(self) -> None:
        ctrl = SelectionControls(
            -0.0, -0.0, -0.0, blinded_permuted_outcome=-0.0, sae_random_init_outcome=-0.0
        )
        for val in (
            ctrl.random_matched_outcome,
            ctrl.magnitude_only_outcome,
            ctrl.calibration_swap_outcome,
            ctrl.blinded_permuted_outcome,
            ctrl.sae_random_init_outcome,
        ):
            assert val is not None
            assert math.copysign(1.0, val) == 1.0


class TestSelectDonorUnits:
    def test_records_all_candidates_and_computes_exact_capture_fraction(self) -> None:
        cands = _make_candidates()
        controls = SelectionControls(
            random_matched_outcome=0.40,
            magnitude_only_outcome=0.60,
            calibration_swap_outcome=0.65,
        )
        rule = "top_k_by_signal(k=2)"
        rec = select_donor_units(
            cands,
            donor_digest=_HEX_A,
            unit_grammar="attention_head",
            k=2,
            rule_source=rule,
            calibration_digest=_HEX_B,
            controls=controls,
            seed=42,
            replacement_operator="moe_renorm",
            e_value=25.0,
            alpha=0.05,
            forward_passes=16,
            backward_passes=0,
        )
        assert isinstance(rec, SelectionRecord)
        # All 4 candidates recorded, not just the 2 winners
        assert len(rec.candidates) == 4
        assert rec.picked_ids == ("u0", "u1")
        # picked mean = (0.85 + 0.75) / 2 = 0.80
        # oracle mean = (0.90 + 0.85) / 2 = 0.875
        # capture = (0.80 - 0.40) / (0.875 - 0.40) = 0.40 / 0.475
        assert rec.picked_outcome == pytest.approx(0.80)
        assert rec.oracle_outcome == pytest.approx(0.875)
        assert rec.capture_fraction == pytest.approx(0.40 / 0.475)
        assert rec.rule_source_hash == hashlib.sha256(rule.encode("utf-8")).hexdigest()
        assert rec.replacement_operator == "moe_renorm"
        assert rec.forward_passes == 16
        assert rec.backward_passes == 0
        assert rec.seed == 42
        assert rec.status == "checked"
        assert rec.missing_controls == ()
        # Canonical JSON round-trip
        dumped = rec.to_canonical_json()
        assert canonical_loads(dumped) == rec.to_json()
        assert rec.digest() == canonical_digest(rec.to_json())

    def test_stays_heuristic_without_evalue_or_below_threshold(self) -> None:
        cands = _make_candidates()
        controls = SelectionControls(0.40, 0.60, 0.65)
        rec_no_e = select_donor_units(
            cands,
            donor_digest=_HEX_A,
            unit_grammar="head",
            k=2,
            rule_source="signal",
            calibration_digest=_HEX_B,
            controls=controls,
        )
        assert rec_no_e.status == "heuristic"

        rec_low_e = select_donor_units(
            cands,
            donor_digest=_HEX_A,
            unit_grammar="head",
            k=2,
            rule_source="signal",
            calibration_digest=_HEX_B,
            controls=controls,
            e_value=19.99,
            alpha=0.05,
        )
        assert rec_low_e.status == "heuristic"

    def test_stays_heuristic_when_losing_to_any_control(self) -> None:
        cands = _make_candidates()
        # magnitude_only_outcome = 0.85 beats picked 0.80
        controls = SelectionControls(0.40, 0.85, 0.65)
        rec = select_donor_units(
            cands,
            donor_digest=_HEX_A,
            unit_grammar="head",
            k=2,
            rule_source="signal",
            calibration_digest=_HEX_B,
            controls=controls,
            e_value=100.0,
            alpha=0.05,
        )
        assert rec.status == "heuristic"

    def test_llm_reading_requires_blinded_permuted_control(self) -> None:
        cands = _make_candidates()
        controls_missing = SelectionControls(0.40, 0.60, 0.65)
        rationale = Rationale(author="llm", text="read weights", inputs=(_HEX_D,))
        rec_missing = select_donor_units(
            cands,
            donor_digest=_HEX_A,
            unit_grammar="head",
            k=2,
            rule_source="llm_weight_read",
            calibration_digest=_HEX_B,
            controls=controls_missing,
            rationale=rationale,
            e_value=50.0,
            justified_by="llm_reading",
        )
        assert rec_missing.status == "heuristic"
        assert "blinded_permuted_outcome" in rec_missing.missing_controls

        controls_present = SelectionControls(0.40, 0.60, 0.65, blinded_permuted_outcome=0.50)
        rec_ok = select_donor_units(
            cands,
            donor_digest=_HEX_A,
            unit_grammar="head",
            k=2,
            rule_source="llm_weight_read",
            calibration_digest=_HEX_B,
            controls=controls_present,
            rationale=rationale,
            e_value=50.0,
            justified_by="llm_reading",
        )
        assert rec_ok.status == "checked"
        assert rec_ok.missing_controls == ()

    def test_sae_requires_random_init_control(self) -> None:
        cands = _make_candidates()
        controls_missing = SelectionControls(0.40, 0.60, 0.65)
        rec_missing = select_donor_units(
            cands,
            donor_digest=_HEX_A,
            unit_grammar="sae_feature",
            k=2,
            rule_source="sae_top_features",
            calibration_digest=_HEX_B,
            controls=controls_missing,
            e_value=50.0,
            justified_by="sae",
        )
        assert rec_missing.status == "heuristic"
        assert "sae_random_init_outcome" in rec_missing.missing_controls

        controls_present = SelectionControls(0.40, 0.60, 0.65, sae_random_init_outcome=0.55)
        rec_ok = select_donor_units(
            cands,
            donor_digest=_HEX_A,
            unit_grammar="sae_feature",
            k=2,
            rule_source="sae_top_features",
            calibration_digest=_HEX_B,
            controls=controls_present,
            e_value=50.0,
            justified_by="sae",
        )
        assert rec_ok.status == "checked"

    def test_e_process_deltas_integration_with_grapa(self) -> None:
        cands = _make_candidates()
        controls = SelectionControls(0.40, 0.60, 0.65)
        # Strong positive paired deltas -> GRAPA e-process rejects at alpha=0.05
        deltas = [0.4] * 40
        rec = select_donor_units(
            cands,
            donor_digest=_HEX_A,
            unit_grammar="head",
            k=2,
            rule_source="grapa_rule",
            calibration_digest=_HEX_B,
            controls=controls,
            e_process_deltas=deltas,
            alpha=0.05,
        )
        assert rec.status == "checked"
        assert rec.e_value is not None
        assert rec.e_value >= 20.0

    def test_zero_spread_capture_fraction_is_none_no_zero_division(self) -> None:
        cands = [
            CandidateOutcome("u0", "l0", 1.0, 0.5),
            CandidateOutcome("u1", "l0", 0.5, 0.5),
        ]
        controls = SelectionControls(0.5, 0.5, 0.5)
        rec = select_donor_units(
            cands,
            donor_digest=_HEX_A,
            unit_grammar="head",
            k=1,
            rule_source="rule",
            calibration_digest=_HEX_B,
            controls=controls,
        )
        assert rec.capture_fraction is None
        assert rec.status == "heuristic"

    def test_validation_errors(self) -> None:
        cands = _make_candidates()
        controls = SelectionControls(0.40, 0.60, 0.65)
        # Empty candidates
        with pytest.raises(DonorError):
            select_donor_units(
                [],
                donor_digest=_HEX_A,
                unit_grammar="head",
                k=1,
                rule_source="r",
                calibration_digest=_HEX_B,
                controls=controls,
            )
        # Duplicate unit_id
        with pytest.raises(DonorError):
            select_donor_units(
                [CandidateOutcome("u0", "l0", 1.0, 0.5), CandidateOutcome("u0", "l0", 0.5, 0.4)],
                donor_digest=_HEX_A,
                unit_grammar="head",
                k=1,
                rule_source="r",
                calibration_digest=_HEX_B,
                controls=controls,
            )
        # Invalid k (bool, 0, > len)
        for bad_k in (True, 0, -1, 5):
            with pytest.raises(DonorError):
                select_donor_units(
                    cands,
                    donor_digest=_HEX_A,
                    unit_grammar="head",
                    k=bad_k,
                    rule_source="r",
                    calibration_digest=_HEX_B,
                    controls=controls,
                )
        # Invalid alpha
        for bad_alpha in (0.0, 1.0, -0.1, float("nan"), True):
            with pytest.raises(DonorError):
                select_donor_units(
                    cands,
                    donor_digest=_HEX_A,
                    unit_grammar="head",
                    k=1,
                    rule_source="r",
                    calibration_digest=_HEX_B,
                    controls=controls,
                    alpha=bad_alpha,  # type: ignore[arg-type]
                )
        # Both e_value and e_process_deltas
        with pytest.raises(DonorError):
            select_donor_units(
                cands,
                donor_digest=_HEX_A,
                unit_grammar="head",
                k=1,
                rule_source="r",
                calibration_digest=_HEX_B,
                controls=controls,
                e_value=25.0,
                e_process_deltas=[0.3] * 10,
            )
        # Bad e_process_deltas raises EvalError or DonorError cleanly
        with pytest.raises((DonorError, EvalError)):
            select_donor_units(
                cands,
                donor_digest=_HEX_A,
                unit_grammar="head",
                k=1,
                rule_source="r",
                calibration_digest=_HEX_B,
                controls=controls,
                e_process_deltas=[2.0],
                e_process_low=-1.0,
                e_process_high=1.0,
            )

    def test_selection_record_enforces_epistemic_and_uniqueness_invariants(self) -> None:
        cands = tuple(_make_candidates())
        controls = SelectionControls(0.40, 0.60, 0.65)
        base_kwargs = {
            "donor_digest": _HEX_A,
            "unit_grammar": "head",
            "candidates": cands,
            "picked_ids": ("u0", "u1"),
            "picked_outcome": 0.80,
            "oracle_outcome": 0.875,
            "capture_fraction": 0.84,
            "rule_source_hash": _HEX_C,
            "calibration_digest": _HEX_B,
            "forward_passes": 1,
            "backward_passes": 0,
            "seed": 0,
            "replacement_operator": "zero",
            "controls": controls,
            "alpha": 0.05,
        }

        # Valid checked record succeeds
        valid = SelectionRecord(**base_kwargs, status="checked", e_value=20.0)
        assert valid.status == "checked"

        # Forging status="checked" with e_value=None MUST fail!
        with pytest.raises(DonorError) as exc:
            SelectionRecord(**base_kwargs, status="checked", e_value=None)
        assert exc.value.code == "donor.select_invalid"

        # Forging status="checked" with insufficient e_value MUST fail!
        with pytest.raises(DonorError):
            SelectionRecord(**base_kwargs, status="checked", e_value=19.99)

        # Forging status="checked" with non-empty missing_controls MUST fail!
        with pytest.raises(DonorError):
            SelectionRecord(
                **base_kwargs,
                status="checked",
                e_value=25.0,
                missing_controls=("blinded_permuted_outcome",),
            )

        # Forging status="checked" with llm_reading missing blinded_permuted_outcome MUST fail!
        with pytest.raises(DonorError):
            SelectionRecord(
                **base_kwargs,
                status="checked",
                justified_by="llm_reading",
                e_value=25.0,
            )

        # Forging status="checked" with sae missing sae_random_init_outcome MUST fail!
        with pytest.raises(DonorError):
            SelectionRecord(
                **base_kwargs,
                status="checked",
                justified_by="sae",
                e_value=25.0,
            )

        # Forging status="checked" when picked_outcome does not strictly beat controls MUST fail!
        with pytest.raises(DonorError):
            SelectionRecord(
                **{**base_kwargs, "picked_outcome": 0.65},
                status="checked",
                e_value=25.0,
            )

        # Duplicate candidate unit_ids MUST fail!
        with pytest.raises(DonorError):
            SelectionRecord(
                **{**base_kwargs, "candidates": (cands[0], cands[0])},
                status="heuristic",
            )

        # Duplicate picked_ids MUST fail!
        with pytest.raises(DonorError):
            SelectionRecord(
                **{**base_kwargs, "picked_ids": ("u0", "u0")},
                status="heuristic",
            )

        # Invalid missing_controls / status_reason strings MUST fail!
        with pytest.raises(DonorError):
            SelectionRecord(**base_kwargs, status="heuristic", missing_controls=("",))
        with pytest.raises(DonorError):
            SelectionRecord(
                **base_kwargs,
                status="heuristic",
                missing_controls=("blinded_permuted_outcome", "blinded_permuted_outcome"),
            )
        with pytest.raises(DonorError):
            SelectionRecord(**base_kwargs, status="heuristic", status_reason="   ")
        with pytest.raises(DonorError):
            SelectionRecord(**base_kwargs, status="heuristic", status_reason="bad\ud800")

    def test_rejects_lone_utf16_surrogates_in_select_strings(self) -> None:
        cands = _make_candidates()
        controls = SelectionControls(0.40, 0.60, 0.65)
        with pytest.raises(DonorError):
            select_donor_units(
                cands,
                donor_digest=_HEX_A,
                unit_grammar="head",
                k=1,
                rule_source="rule\ud800",
                calibration_digest=_HEX_B,
                controls=controls,
            )
        with pytest.raises(DonorError):
            CandidateOutcome("u\ud800", "layer.0", 0.5, 0.5)
        with pytest.raises(DonorError):
            Rationale(author="llm", text="reason\ud800", inputs=(_HEX_A,))


class TestSpearmanBrownReplicates:
    def test_exact_boundary_values(self) -> None:
        # r1 = 0.5, r_target = 0.8 => (0.8 * 0.5) / (0.5 * 0.2) = 4.0 exact -> 4 (never 5!)
        assert spearman_brown_replicates(0.5, 0.8) == 4
        # r1 = 0.5, r_target = 0.9 => (0.9 * 0.5) / (0.5 * 0.1) = 9.0 exact -> 9
        assert spearman_brown_replicates(0.5, 0.9) == 9
        # r1 = 0.2, r_target = 0.8 => (0.8 * 0.8) / (0.2 * 0.2) = 16.0 exact -> 16
        assert spearman_brown_replicates(0.2, 0.8) == 16
        # Non-integer ceiling: r1 = 0.4, r_target = 0.8 => (0.8 * 0.6) / (0.4 * 0.2) = 6
        assert spearman_brown_replicates(0.4, 0.8) == 6
        # r1 = 0.3, r_target = 0.8 => (0.8 * 0.7) / (0.3 * 0.2) = 9.333... -> 10
        assert spearman_brown_replicates(0.3, 0.8) == 10

    def test_target_below_or_equal_single_returns_one(self) -> None:
        assert spearman_brown_replicates(0.8, 0.8) == 1
        assert spearman_brown_replicates(0.8, 0.5) == 1

    def test_satisfies_spearman_brown_prophecy_inequality(self) -> None:
        for r1 in (0.1, 0.25, 0.33, 0.5, 0.7, 0.9):
            for rt in (0.5, 0.75, 0.9, 0.95, 0.99):
                k = spearman_brown_replicates(r1, rt)
                achieved = (k * r1) / (1.0 + (k - 1) * r1)
                assert achieved >= rt - 1e-15
                if k > 1:
                    prev = ((k - 1) * r1) / (1.0 + (k - 2) * r1)
                    assert prev < rt

    @pytest.mark.parametrize(
        "bad",
        [
            0.0,
            1.0,
            -0.5,
            1.5,
            float("nan"),
            float("inf"),
            -float("inf"),
            True,
            False,
            1j,
            10**400,
            "0.5",
        ],
    )
    def test_rejects_invalid_inputs(self, bad: object) -> None:
        with pytest.raises(DonorError):
            spearman_brown_replicates(bad, 0.8)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            spearman_brown_replicates(0.5, bad)  # type: ignore[arg-type]
