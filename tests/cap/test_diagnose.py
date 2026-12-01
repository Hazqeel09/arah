"""Tests for scoped evidence-gated capacity diagnostics (src/arah/cap/diagnose.py)."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from arah._canonical import canonical_loads
from arah.cap import (
    CapacityDiagnosis,
    CapacityVerdict,
    compute_editability_score,
    diagnose_capacity,
)
from arah.errors import CapacityError
from arah.eval.sequential import certification_sample_size


class TestCapacityVerdicts:
    def test_task_conditional_sparsity_refuses_bloat(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.04,
            val_loss=0.05,
            target_loss=0.08,
            zero_weight_fraction=0.93,
            n_eff=120.0,
            dof_count=12,
            probe_class_scope="linear-ridge-probe",
        )
        assert diag.verdict is CapacityVerdict.TASK_CONDITIONAL_SPARSITY
        assert diag.verdict == "task_conditional_sparsity"
        assert diag.probe_class_scope == "linear-ridge-probe"
        assert diag.freeze_constants is False
        assert diag.dof_ratio == pytest.approx(0.1)
        assert any("avoid_dense_widening" in a or "sparse" in a for a in diag.recommended_actions)
        assert diag.evidence["zero_weight_fraction"] == pytest.approx(0.93)

    def test_task_conditional_sparsity_requires_meeting_target(self) -> None:
        # High sparsity, but val_loss exceeds target_loss -> must NOT declare healthy sparsity
        diag = diagnose_capacity(
            train_loss=0.20,
            val_loss=0.35,
            target_loss=0.10,
            zero_weight_fraction=0.93,
            n_eff=120.0,
            dof_count=12,
        )
        assert diag.verdict is not CapacityVerdict.TASK_CONDITIONAL_SPARSITY

    def test_corpus_memory_limited_when_widening_hurts_and_data_helps(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.10,
            val_loss=0.25,
            wider_val_loss=0.32,
            more_data_val_loss=0.18,
            n_eff=200.0,
            dof_count=20,
        )
        assert diag.verdict is CapacityVerdict.CORPUS_MEMORY_LIMITED
        assert diag.verdict == "corpus_memory_limited"
        assert any("retrieval" in a for a in diag.recommended_actions)
        assert any("acquire" in a for a in diag.recommended_actions)
        assert any("avoid_dense_widening" in a for a in diag.recommended_actions)

    def test_corpus_memory_limited_when_widening_hurts_and_more_data_absent(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.10,
            val_loss=0.25,
            wider_val_loss=0.30,
            more_data_val_loss=None,
            n_eff=200.0,
            dof_count=20,
        )
        assert diag.verdict is CapacityVerdict.CORPUS_MEMORY_LIMITED

    def test_corpus_memory_not_triggered_if_more_data_also_hurts(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.10,
            val_loss=0.25,
            wider_val_loss=0.30,
            more_data_val_loss=0.28,
            n_eff=200.0,
            dof_count=20,
        )
        assert diag.verdict is not CapacityVerdict.CORPUS_MEMORY_LIMITED

    def test_data_starved_when_dof_exceeds_neff(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.05,
            val_loss=0.20,
            n_eff=25.0,
            dof_count=40,
        )
        assert diag.verdict is CapacityVerdict.DATA_STARVED
        assert diag.freeze_constants is True
        assert diag.dof_ratio == pytest.approx(1.6)

    def test_data_starved_when_loo_gap_large_and_val_above_train(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.10,
            val_loss=0.15,
            loo_loss=0.20,  # > 1.5 * 0.10
            n_eff=100.0,
            dof_count=10,
        )
        assert diag.verdict is CapacityVerdict.DATA_STARVED
        assert diag.freeze_constants is True

    def test_data_starved_zero_train_loss_uses_floor(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.0,
            val_loss=0.05,
            loo_loss=1e-6,  # > 1.5 * 1e-12
            n_eff=100.0,
            dof_count=10,
        )
        assert diag.verdict is CapacityVerdict.DATA_STARVED
        assert diag.freeze_constants is True

    def test_data_starved_when_below_certification_n_min(self) -> None:
        cert = certification_sample_size(alpha=0.05, delta=0.05)
        diag = diagnose_capacity(
            train_loss=0.10,
            val_loss=0.11,
            n_eff=float(cert.n_min - 1),
            dof_count=5,
            n_min=cert.n_min,
        )
        assert diag.verdict is CapacityVerdict.DATA_STARVED
        assert diag.freeze_constants is True
        assert diag.evidence["n_min"] == cert.n_min

    def test_data_starved_zero_neff_no_zero_division(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.10,
            val_loss=0.20,
            n_eff=0.0,
            dof_count=5,
        )
        assert diag.verdict is CapacityVerdict.DATA_STARVED
        assert diag.dof_ratio is None
        assert diag.freeze_constants is True

    def test_underfitting_head_when_nonlinear_probe_beats_linear(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.30,
            val_loss=0.32,
            linear_probe_val_loss=0.40,
            nonlinear_probe_val_loss=0.20,  # < 0.85 * 0.40 = 0.34
            n_eff=100.0,
            dof_count=10,
            probe_class_scope="2-layer-mlp-probe",
        )
        assert diag.verdict is CapacityVerdict.UNDERFITTING_HEAD
        assert diag.probe_class_scope == "2-layer-mlp-probe"
        assert diag.freeze_constants is False

    def test_representation_limited_strictly_scoped_to_probe_class(self) -> None:
        scope = "linear-ridge-and-2layer-mlp-width-64"
        diag = diagnose_capacity(
            train_loss=0.30,
            val_loss=0.31,
            linear_probe_val_loss=0.30,
            nonlinear_probe_val_loss=0.28,  # not < 0.85 * 0.30 = 0.255
            target_loss=0.15,
            n_eff=100.0,
            dof_count=20,
            probe_class_scope=scope,
        )
        assert diag.verdict is CapacityVerdict.REPRESENTATION_LIMITED
        assert diag.probe_class_scope == scope
        assert diag.freeze_constants is False
        # Verify strict scoping statement in evidence (never overclaims universal impossibility)
        scope_note = str(diag.evidence["scope_statement"])
        assert scope in scope_note
        assert "not" in scope_note.lower() or "within" in scope_note.lower()

    def test_unresolved_competing_hypotheses_when_evidence_insufficient(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.20,
            val_loss=0.22,
            n_eff=100.0,
            dof_count=10,
            editability_score=0.75,
        )
        assert diag.verdict is CapacityVerdict.UNRESOLVED_COMPETING_HYPOTHESES
        assert len(diag.competing_hypotheses) >= 2
        assert diag.editability_score == pytest.approx(0.75)
        assert any("experiment" in a or "probe" in a for a in diag.recommended_actions)

    def test_canonical_json_immutability_and_minus_zero(self) -> None:
        diag = diagnose_capacity(
            train_loss=-0.0,
            val_loss=-0.0,
            loo_loss=-0.0,
            n_eff=50.0,
            dof_count=0,
            editability_score=-0.0,
        )
        with pytest.raises(TypeError):
            diag.evidence["injected"] = 1  # type: ignore[index]
        text = diag.canonical_json()
        assert "-0x0.0p+0" not in text
        loaded = canonical_loads(text)
        assert loaded["verdict"] == diag.verdict.value
        assert len(diag.digest()) == 64
        # Deterministic canonical digest
        assert diag.digest() == diag.digest()


class TestEditabilityScore:
    def test_clean_editable_basin_scores_high(self) -> None:
        clean = compute_editability_score(1.0, [0.5, 0.7, 0.8, 1.02])
        flat = compute_editability_score(1.0, [1.0, 1.0, 1.0, 1.0])
        chaotic = compute_editability_score(1.0, [5.0, 12.0, 25.0, 40.0])
        assert 0.0 <= chaotic < flat < clean <= 1.0
        assert clean > 0.7
        assert chaotic < 0.1

    def test_perfect_improvement_and_zero_baseline(self) -> None:
        assert compute_editability_score(1.0, [0.0, 0.0]) == pytest.approx(1.0)
        assert compute_editability_score(0.0, [0.0, 0.0]) == pytest.approx(1.0)
        zero_noisy = compute_editability_score(0.0, [10.0, 20.0])
        assert 0.0 < zero_noisy < 0.1

    def test_scale_invariance_and_monotonicity(self) -> None:
        s1 = compute_editability_score(0.5, [0.3, 0.4, 0.55])
        s2 = compute_editability_score(500.0, [300.0, 400.0, 550.0])
        assert s1 == pytest.approx(s2, rel=1e-12)
        better = compute_editability_score(1.0, [0.2, 0.4, 1.05])
        worse = compute_editability_score(1.0, [0.4, 0.6, 1.50])
        assert better > worse

    def test_extreme_magnitudes_no_overflow(self) -> None:
        score = compute_editability_score(1e-300, [1e300, 1e300])
        assert math.isfinite(score)
        assert 0.0 <= score <= 1.0

    def test_minus_zero_canonicalized(self) -> None:
        score = compute_editability_score(-0.0, [-0.0])
        assert math.copysign(1.0, score) == 1.0


class TestDiagnoseValidation:
    @pytest.mark.parametrize(
        "bad",
        [
            True,
            False,
            np.bool_(True),
            float("nan"),
            float("inf"),
            float("-inf"),
            1 + 2j,
            10**400,
            -1.0,
            "0.5",
            np.array(0.5),
        ],
    )
    def test_diagnose_rejects_bad_scalar_inputs(self, bad: object) -> None:
        with pytest.raises(CapacityError):
            diagnose_capacity(train_loss=bad, val_loss=0.1, n_eff=10.0, dof_count=1)  # type: ignore[arg-type]
        with pytest.raises(CapacityError):
            diagnose_capacity(train_loss=0.1, val_loss=bad, n_eff=10.0, dof_count=1)  # type: ignore[arg-type]
        with pytest.raises(CapacityError):
            diagnose_capacity(train_loss=0.1, val_loss=0.1, n_eff=bad, dof_count=1)  # type: ignore[arg-type]
        with pytest.raises(CapacityError):
            diagnose_capacity(train_loss=0.1, val_loss=0.1, n_eff=10.0, dof_count=bad)  # type: ignore[arg-type]

    def test_diagnose_rejects_out_of_range_fractions_and_empty_scope(self) -> None:
        with pytest.raises(CapacityError):
            diagnose_capacity(
                train_loss=0.1, val_loss=0.1, n_eff=10.0, dof_count=1, zero_weight_fraction=1.1
            )
        with pytest.raises(CapacityError):
            diagnose_capacity(
                train_loss=0.1, val_loss=0.1, n_eff=10.0, dof_count=1, editability_score=1.5
            )
        with pytest.raises(CapacityError):
            diagnose_capacity(
                train_loss=0.1, val_loss=0.1, n_eff=10.0, dof_count=1, probe_class_scope="   "
            )
        with pytest.raises(CapacityError):
            diagnose_capacity(train_loss=0.1, val_loss=0.1, n_eff=10.0, dof_count=1, n_min=0)
        with pytest.raises(CapacityError):
            diagnose_capacity(train_loss=0.1, val_loss=0.1, n_eff=10.0, dof_count=1, n_min=True)

    @pytest.mark.parametrize(
        "bad_probes",
        [
            [],
            "123",
            np.array(1.0),
            np.array([[1.0, 2.0]]),
            [True, 0.5],
            [float("nan")],
            [float("inf")],
            [1 + 0j],
            [10**400],
            [-0.1],
            42,
        ],
    )
    def test_editability_rejects_bad_probe_losses(self, bad_probes: object) -> None:
        with pytest.raises(CapacityError):
            compute_editability_score(1.0, bad_probes)  # type: ignore[arg-type]

    def test_direct_dataclass_validation(self) -> None:
        with pytest.raises(CapacityError):
            CapacityDiagnosis(
                verdict="not_a_verdict",  # type: ignore[arg-type]
                probe_class_scope="linear",
                evidence={},
                competing_hypotheses=(),
                recommended_actions=(),
                editability_score=None,
                dof_ratio=None,
                freeze_constants=False,
            )
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        with pytest.raises(CapacityError):
            CapacityDiagnosis(
                verdict=CapacityVerdict.DATA_STARVED,
                probe_class_scope="linear",
                evidence=cyclic,
                competing_hypotheses=(),
                recommended_actions=(),
                editability_score=None,
                dof_ratio=None,
                freeze_constants=True,
            )

    def test_interop_with_shift_loo_and_kish_cluster_neff(self) -> None:
        from arah.eval.shift import kish_cluster_neff, loo_leverage_residuals

        # High-leverage points inflate LOO MSE far above train MSE
        loo_res = loo_leverage_residuals(
            y=[1.0, 2.0, 3.0, 4.0],
            y_hat=[0.9, 1.9, 2.8, 3.8],
            hat_diag=[0.7, 0.7, 0.7, 0.7],
        )
        neff = kish_cluster_neff(n_clusters=8, cluster_size=10, icc_rho=0.5)
        diag = diagnose_capacity(
            train_loss=loo_res.train_mse,
            val_loss=loo_res.train_mse * 1.2,
            loo_loss=loo_res.loo_mse,
            n_eff=neff,
            dof_count=4,
            editability_score=compute_editability_score(
                1.0, np.array([0.8, 0.9, 1.05], dtype=np.float64)
            ),
        )
        assert diag.verdict is CapacityVerdict.DATA_STARVED
        assert diag.freeze_constants is True
        # Deeply immutable nested evidence (list converted to tuple)
        assert isinstance(diag.evidence["data_starved_triggers"], tuple)
        assert canonical_loads(diag.canonical_json())["freeze_constants"] is True

    def test_dof_ratio_overflow_diagnoses_data_starved_cleanly(self) -> None:
        diag = diagnose_capacity(
            train_loss=0.1,
            val_loss=0.2,
            n_eff=1e-308,
            dof_count=10,
        )
        assert diag.verdict is CapacityVerdict.DATA_STARVED
        assert diag.dof_ratio is None
        assert diag.evidence["dof_ratio"] is None
        assert diag.evidence["dof_ratio_overflow"] is True
        assert diag.freeze_constants is True
        loaded = canonical_loads(diag.canonical_json())
        assert loaded["verdict"] == "data_starved"
        assert loaded["dof_ratio"] is None
        assert loaded["evidence"]["dof_ratio_overflow"] is True

    def test_rejects_lone_utf16_surrogates(self) -> None:
        surrogate = "bad\ud800str"
        with pytest.raises(CapacityError):
            diagnose_capacity(
                train_loss=0.1,
                val_loss=0.2,
                n_eff=10.0,
                dof_count=1,
                probe_class_scope=surrogate,
            )
        with pytest.raises(CapacityError):
            CapacityDiagnosis(
                verdict=CapacityVerdict.DATA_STARVED,
                probe_class_scope=surrogate,
                evidence={},
                competing_hypotheses=(),
                recommended_actions=(),
                editability_score=None,
                dof_ratio=None,
                freeze_constants=True,
            )
        with pytest.raises(CapacityError):
            CapacityDiagnosis(
                verdict=CapacityVerdict.UNRESOLVED_COMPETING_HYPOTHESES,
                probe_class_scope="linear",
                evidence={},
                competing_hypotheses=(surrogate,),
                recommended_actions=(),
                editability_score=None,
                dof_ratio=None,
                freeze_constants=False,
            )
        with pytest.raises(CapacityError):
            CapacityDiagnosis(
                verdict=CapacityVerdict.DATA_STARVED,
                probe_class_scope="linear",
                evidence={},
                competing_hypotheses=(),
                recommended_actions=(surrogate,),
                editability_score=None,
                dof_ratio=None,
                freeze_constants=True,
            )
        with pytest.raises(CapacityError):
            CapacityDiagnosis(
                verdict=CapacityVerdict.DATA_STARVED,
                probe_class_scope="linear",
                evidence={"note": surrogate},
                competing_hypotheses=(),
                recommended_actions=(),
                editability_score=None,
                dof_ratio=None,
                freeze_constants=True,
            )
        with pytest.raises(CapacityError):
            CapacityDiagnosis(
                verdict=CapacityVerdict.DATA_STARVED,
                probe_class_scope="linear",
                evidence={surrogate: 1},
                competing_hypotheses=(),
                recommended_actions=(),
                editability_score=None,
                dof_ratio=None,
                freeze_constants=True,
            )


def test_off_posix_lazy_cap_import() -> None:
    """Verify arah.cap is PEP 562 lazy and off-POSIX safe (fcntl=None, zero eager imports)."""
    code = """
import json, sys
sys.modules["fcntl"] = None
import arah.cap as cap
eager = [
    m for m in (
        "arah.store",
        "arah.store.repo",
        "arah.cap.diagnose",
        "arah.cap.scaling",
        "arah.cap.planner",
    )
    if m in sys.modules
]
assert eager == [], f"unexpected eager imports: {eager}"
assert cap.__dir__() == list(cap.__all__)
assert dir(cap) == list(cap.__all__)
try:
    _ = cap.does_not_exist
except AttributeError:
    pass
else:
    raise AssertionError("expected AttributeError for unknown attribute")
diag = cap.diagnose_capacity(train_loss=0.1, val_loss=0.2, n_eff=10.0, dof_count=20)
fit = cap.power_law_extrapolation([10, 100, 1000], [1.0, 0.5, 0.25])
rec = cap.plan_diagnostic_experiment(
    [cap.Hypothesis("h1", 0.5, "a"), cap.Hypothesis("h2", 0.5, "b")],
    [cap.DiagnosticExperiment("e1", 0.01, 0.5, {"h1": 0.9, "h2": 0.1})],
)
assert "arah.store" not in sys.modules
print(json.dumps({
    "verdict": diag.verdict.value,
    "alpha": round(fit.alpha, 6),
    "action": rec.action,
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["verdict"] == "data_starved"
    assert payload["action"] == "run_experiment"
