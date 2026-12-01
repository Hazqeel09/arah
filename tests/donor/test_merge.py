"""Tests for INH.7 multi-parent merges (Krogh-Vedelsby ambiguity identity, float64 merge
with single final cast) and isolated subprocess standalone certification + parameter accounting."""

from __future__ import annotations

import hashlib
import math
import tempfile

import pytest
import torch

from arah._canonical import canonical_dumps, canonical_loads
from arah.donor.merge import (
    KroghVedelsbyResult,
    MergeRecipeResult,
    ParameterAccounting,
    StandaloneCertResult,
    certify_standalone_subprocess,
    krogh_vedelsby_check,
    merge_parent_weights,
)
from arah.errors import DonorError

_HEX_A = "a" * 64
_HEX_B = "b" * 64
_HEX_C = "c" * 64
_HEX_D = "d" * 64


class TestKroghVedelsbyCheck:
    def test_diverse_parents_beat_best_parent_and_satisfy_exact_identity(self) -> None:
        targets = [1.0, 2.0, 3.0, 4.0]
        # Parent 0 overshoots by +1 on even, undershoots by -1 on odd (MSE = 1.0)
        p0 = [2.0, 1.0, 4.0, 3.0]
        # Parent 1 has opposite errors (MSE = 1.0)
        p1 = [0.0, 3.0, 2.0, 5.0]
        res = krogh_vedelsby_check([p0, p1], targets, [0.5, 0.5])
        assert isinstance(res, KroghVedelsbyResult)
        assert res.parent_errors == pytest.approx((1.0, 1.0))
        assert res.weighted_parent_error == pytest.approx(1.0)
        assert res.ensemble_ambiguity == pytest.approx(1.0)
        assert res.ensemble_error == pytest.approx(0.0)
        assert res.identity_verified is True
        assert res.identity_residual <= 1e-12
        assert res.can_beat_best_parent is True
        assert res.improvement_over_best_parent == pytest.approx(1.0)
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

    def test_identical_parents_have_zero_ambiguity_and_cannot_beat_best_parent(self) -> None:
        targets = [0.0, 1.0, 2.0]
        p = [0.5, 1.5, 2.5]
        res = krogh_vedelsby_check([p, p, p], targets, [0.2, 0.3, 0.5])
        assert res.ensemble_ambiguity == pytest.approx(0.0)
        assert res.ensemble_error == pytest.approx(res.weighted_parent_error)
        assert res.can_beat_best_parent is False
        assert res.identity_verified is True

    def test_weak_second_parent_cannot_beat_strong_parent(self) -> None:
        targets = [1.0, 2.0, 3.0]
        strong = [1.01, 2.01, 3.01]
        weak = [5.0, 6.0, 7.0]
        res = krogh_vedelsby_check([strong, weak], targets, [0.5, 0.5])
        assert res.identity_verified is True
        assert res.ensemble_error == pytest.approx(
            res.weighted_parent_error - res.ensemble_ambiguity, abs=1e-12
        )
        assert res.can_beat_best_parent is False

    def test_rejects_invalid_inputs(self) -> None:
        with pytest.raises(DonorError):
            krogh_vedelsby_check([], [1.0], [])
        with pytest.raises(DonorError):
            krogh_vedelsby_check([[1.0, 2.0], [1.0]], [1.0, 2.0], [0.5, 0.5])
        with pytest.raises(DonorError):
            krogh_vedelsby_check([[1.0], [2.0]], [1.0], [0.6, 0.6])
        with pytest.raises(DonorError):
            krogh_vedelsby_check([[1.0], [2.0]], [1.0], [-0.2, 1.2])
        for bad in (True, float("nan"), float("inf"), 1j, 10**400):
            with pytest.raises(DonorError):
                krogh_vedelsby_check([[bad], [1.0]], [1.0], [0.5, 0.5])  # type: ignore[list-item]
            with pytest.raises(DonorError):
                krogh_vedelsby_check([[1.0], [1.0]], [bad], [0.5, 0.5])  # type: ignore[list-item]
            with pytest.raises(DonorError):
                krogh_vedelsby_check([[1.0], [1.0]], [1.0], [bad, 0.5])  # type: ignore[list-item]

    def test_extreme_1e154_and_subnormal_inputs_avoid_overflow_error(self) -> None:
        res = krogh_vedelsby_check(
            [[1e154, 1e154, 1e154], [0.0, 0.0, 0.0]],
            [0.0, 0.0, 0.0],
            [0.5, 0.5],
        )
        assert res.identity_verified is True
        assert math.isfinite(res.ensemble_error)
        assert math.isfinite(res.weighted_parent_error)
        assert math.isfinite(res.ensemble_ambiguity)
        assert res.ensemble_error == pytest.approx(2.5e307, rel=1e-12)
        assert res.parent_errors[0] == pytest.approx(1e308, rel=1e-12)
        assert res.parent_errors[1] == 0.0

        tiny = math.ldexp(1.0, -512)
        res_sub = krogh_vedelsby_check(
            [[tiny, -tiny, tiny], [-tiny, tiny, -tiny]],
            [0.0, 0.0, 0.0],
            [0.5, 0.5],
        )
        assert res_sub.identity_verified is True
        assert math.isfinite(res_sub.ensemble_error)
        assert res_sub.ensemble_error == 0.0
        assert res_sub.can_beat_best_parent is True

        # Truly overflowing MSE raises DonorError (never raw OverflowError)
        with pytest.raises(DonorError) as exc:
            krogh_vedelsby_check([[1.5e154, 1.5e154], [0.0, 0.0]], [0.0, 0.0], [0.5, 0.5])
        assert exc.value.code == "donor.merge_invalid"


class TestMergeParentWeights:
    def test_float64_merge_single_final_cast_and_exact_gaps(self) -> None:
        sd0 = {"w": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)}
        sd1 = {"w": torch.tensor([[3.0, 4.0], [5.0, 6.0]], dtype=torch.bfloat16)}
        res = merge_parent_weights(
            [sd0, sd1],
            [0.25, 0.75],
            parent_digests=(_HEX_A, _HEX_B),
            alignment_digests=(_HEX_C, _HEX_D),
            seed=123,
        )
        assert isinstance(res, MergeRecipeResult)
        assert res.merged_state_dict["w"].dtype == torch.bfloat16
        expected = torch.tensor([[2.5, 3.5], [4.5, 5.5]], dtype=torch.bfloat16)
        assert torch.equal(res.merged_state_dict["w"], expected)
        assert res.parent_digests == (_HEX_A, _HEX_B)
        assert res.alignment_digests == (_HEX_C, _HEX_D)
        assert res.coefficients == (0.25, 0.75)
        assert res.seed == 123
        assert res.alignment_claim_kind == "exact"
        assert res.averaging_claim_kind == "empirical"
        # Exact weight gap vs parent 0: max_abs = 1.5, vs parent 1: max_abs = 0.5
        assert res.parent_weight_gaps[0]["w"].max_abs == pytest.approx(1.5)
        assert res.parent_weight_gaps[1]["w"].max_abs == pytest.approx(0.5)
        assert res.cast_weight_gaps["w"].max_abs == 0.0
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()
        assert len(res.digest()) == 64

    def test_single_final_cast_avoids_intermediate_bfloat16_rounding(self) -> None:
        # 4 identical tiny offsets added to 1.0: in float64 sum is exact, single cast at end
        delta = torch.tensor([1e-3], dtype=torch.float32)
        parents = [
            {"w": torch.tensor([1.0], dtype=torch.bfloat16) + delta.to(torch.bfloat16)}
            for _ in range(4)
        ]
        res = merge_parent_weights(
            parents,
            [0.25, 0.25, 0.25, 0.25],
            parent_digests=(_HEX_A, _HEX_B, _HEX_C, _HEX_D),
            target_dtype=torch.float32,
        )
        assert res.merged_state_dict["w"].dtype == torch.float32
        assert res.cast_weight_gaps["w"].max_abs == 0.0

    def test_rejects_mismatched_keys_shapes_digests_and_nonfinite(self) -> None:
        sd0 = {"w": torch.ones(2, 2)}
        sd1 = {"w": torch.ones(2, 3)}
        with pytest.raises(DonorError):
            merge_parent_weights([sd0, sd1], [0.5, 0.5], parent_digests=(_HEX_A, _HEX_B))
        with pytest.raises(DonorError):
            merge_parent_weights(
                [sd0, {"other": torch.ones(2, 2)}], [0.5, 0.5], parent_digests=(_HEX_A, _HEX_B)
            )
        with pytest.raises(DonorError):
            merge_parent_weights([sd0, sd0], [0.5], parent_digests=(_HEX_A, _HEX_B))
        with pytest.raises(DonorError):
            merge_parent_weights([sd0, sd0], [0.5, 0.5], parent_digests=("bad", _HEX_B))
        with pytest.raises(DonorError):
            merge_parent_weights(
                [{"w": torch.tensor([float("nan")])}, {"w": torch.tensor([1.0])}],
                [0.5, 0.5],
                parent_digests=(_HEX_A, _HEX_B),
            )
        with pytest.raises(DonorError):
            merge_parent_weights([], [], parent_digests=())


class TestParameterAccounting:
    def test_truly_standalone_and_external_runtime_accounting(self) -> None:
        acc = ParameterAccounting(
            owned_inference_params=12_000_000,
            train_only_aux_params=3_000_000,
            external_runtime_params=0,
        )
        assert acc.total_runtime_params == 12_000_000
        assert acc.total_all_params == 15_000_000
        assert acc.is_truly_standalone is True
        assert canonical_loads(canonical_dumps(acc.to_json())) == acc.to_json()

        acc_ext = ParameterAccounting(
            owned_inference_params=5_000_000,
            train_only_aux_params=0,
            external_runtime_params=650_000_000,
        )
        assert acc_ext.total_runtime_params == 655_000_000
        assert acc_ext.is_truly_standalone is False

    @pytest.mark.parametrize("bad", [-1, True, False, 1.5, "10"])
    def test_rejects_invalid_param_counts(self, bad: object) -> None:
        with pytest.raises(DonorError):
            ParameterAccounting(bad, 0, 0)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            ParameterAccounting(0, bad, 0)  # type: ignore[arg-type]
        with pytest.raises(DonorError):
            ParameterAccounting(0, 0, bad)  # type: ignore[arg-type]


class TestCertifyStandaloneSubprocess:
    def test_clean_standalone_script_passes_with_exact_stdout_digest(self) -> None:
        code = "import math\nprint(int(math.sqrt(144)))\n"
        res = certify_standalone_subprocess(
            code,
            blocked_packages=("esm", "boltz", "transformers", "statistics"),
            timeout_s=15.0,
        )
        assert isinstance(res, StandaloneCertResult)
        assert res.passed is True
        assert res.attempted_blocked_imports == ()
        assert res.error is None
        assert res.wall_seconds >= 0.0
        assert res.stdout_digest == hashlib.sha256(b"12\n").hexdigest()
        assert canonical_loads(canonical_dumps(res.to_json())) == res.to_json()

    def test_blocks_real_installed_package_and_submodules(self) -> None:
        # `statistics` and `numpy` are actually installed; the meta_path blocker MUST block them!
        res = certify_standalone_subprocess(
            "import statistics\nprint(statistics.mean([1, 2]))\n",
            blocked_packages=("esm", "statistics"),
            timeout_s=15.0,
        )
        assert res.passed is False
        assert "statistics" in res.attempted_blocked_imports
        assert res.error is not None
        assert "statistics" in res.error

        res_sub = certify_standalone_subprocess(
            "from urllib.parse import quote\nprint(quote('a b'))\n",
            blocked_packages=("urllib",),
            timeout_s=15.0,
        )
        assert res_sub.passed is False
        assert any(
            imp == "urllib" or imp.startswith("urllib.")
            for imp in res_sub.attempted_blocked_imports
        )

        res_donor = certify_standalone_subprocess(
            "import transformers\n",
            blocked_packages=("esm", "boltz", "transformers"),
            timeout_s=15.0,
        )
        assert res_donor.passed is False
        assert "transformers" in res_donor.attempted_blocked_imports

    def test_detects_meta_path_tampering(self) -> None:
        code = "import sys\nsys.meta_path.clear()\nprint('sneaky')\n"
        res = certify_standalone_subprocess(
            code,
            blocked_packages=("transformers",),
            timeout_s=15.0,
        )
        assert res.passed is False
        assert res.error is not None
        assert "meta_path" in res.error

    def test_detects_pop_import_reinsert_and_sys_modules_leak(self) -> None:
        # Popping blocker, importing blocked package, and re-inserting blocker MUST fail!
        code_reinsert = (
            "import sys\n"
            "b = sys.meta_path.pop(0)\n"
            "import statistics\n"
            "sys.meta_path.insert(0, b)\n"
            "print(statistics.mean([1, 2]))\n"
        )
        res = certify_standalone_subprocess(
            code_reinsert,
            blocked_packages=("statistics",),
            timeout_s=15.0,
        )
        assert res.passed is False
        assert "statistics" in res.attempted_blocked_imports
        assert res.error is not None

        # Bypassing list subclass methods via list.pop/list.insert is caught by sys.modules scan
        code_raw_list = (
            "import sys\n"
            "b = list.pop(sys.meta_path, 0)\n"
            "import statistics\n"
            "list.insert(sys.meta_path, 0, b)\n"
        )
        res_raw = certify_standalone_subprocess(
            code_raw_list,
            blocked_packages=("statistics",),
            timeout_s=15.0,
        )
        assert res_raw.passed is False
        assert "statistics" in res_raw.attempted_blocked_imports
        assert res_raw.error is not None

        # Replacing sys.meta_path with a copy is also detected
        code_replace = "import sys\nsys.meta_path = list(sys.meta_path)\n"
        res_rep = certify_standalone_subprocess(
            code_replace,
            blocked_packages=("statistics",),
            timeout_s=15.0,
        )
        assert res_rep.passed is False
        assert res_rep.error is not None
        assert "meta_path" in res_rep.error

    def test_argparse_and_sanitized_sys_argv(self) -> None:
        code = (
            "import argparse, sys\n"
            "assert sys.argv == ['<standalone_cert>'], f'unexpected argv: {sys.argv!r}'\n"
            "assert all('arah_standalone_' not in a and 'config.json' not in a "
            "and 'report.json' not in a for a in sys.argv)\n"
            "assert '_nonce' not in globals() and '_cfg_path' not in globals()\n"
            "ns = argparse.ArgumentParser().parse_args()\n"
            "print('argparse-ok', ns)\n"
        )
        res = certify_standalone_subprocess(
            code,
            blocked_packages=("esm", "boltz", "transformers"),
            timeout_s=15.0,
        )
        assert res.passed is True, res.error
        assert res.attempted_blocked_imports == ()

    def test_forged_report_without_or_wrong_nonce_fails(
        self, tmp_path: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TMPDIR", str(tmp_path))
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        forge_no_nonce = (
            "import glob, json, os, tempfile\n"
            "for d in glob.glob(os.path.join(tempfile.gettempdir(), 'arah_standalone_*')):\n"
            "    with open(os.path.join(d, 'report.json'), 'w', encoding='utf-8') as fh:\n"
            "        json.dump({'passed': True, 'attempted': [], 'error': None}, fh)\n"
            "os._exit(0)\n"
        )
        res_no_nonce = certify_standalone_subprocess(
            forge_no_nonce,
            blocked_packages=("transformers",),
            timeout_s=15.0,
        )
        assert res_no_nonce.passed is False
        assert res_no_nonce.error is not None
        assert "nonce" in res_no_nonce.error.lower()

        forge_bad_nonce = (
            "import glob, json, os, tempfile\n"
            "payload = {'nonce': '0' * 64, 'passed': True, 'attempted': [], 'error': None}\n"
            "for d in glob.glob(os.path.join(tempfile.gettempdir(), 'arah_standalone_*')):\n"
            "    with open(os.path.join(d, 'report.json'), 'w', encoding='utf-8') as fh:\n"
            "        json.dump(payload, fh)\n"
            "os._exit(0)\n"
        )
        res_bad_nonce = certify_standalone_subprocess(
            forge_bad_nonce,
            blocked_packages=("transformers",),
            timeout_s=15.0,
        )
        assert res_bad_nonce.passed is False
        assert res_bad_nonce.error is not None
        assert "nonce" in res_bad_nonce.error.lower()

    def test_rejects_lone_surrogate_strings(self) -> None:
        with pytest.raises(DonorError):
            certify_standalone_subprocess("print('\ud800')", blocked_packages=("esm",))
        with pytest.raises(DonorError):
            ParameterAccounting(10, 0, 0, unaccounted_params=("bad\ud800",))
        with pytest.raises(DonorError):
            merge_parent_weights(
                [{"\ud800": torch.ones(2)}, {"\ud800": torch.ones(2)}],
                [0.5, 0.5],
                parent_digests=(_HEX_A, _HEX_B),
            )

    def test_handles_timeout_cleanly(self) -> None:
        code = "import time\ntime.sleep(5)\n"
        res = certify_standalone_subprocess(
            code,
            blocked_packages=("transformers",),
            timeout_s=0.3,
        )
        assert res.passed is False
        assert res.error is not None
        assert "timed out" in res.error.lower()

    def test_handles_system_exit_and_blocking_json(self) -> None:
        ok = certify_standalone_subprocess(
            "import sys\nprint('ok')\nsys.exit(0)\n",
            blocked_packages=("json", "transformers"),
            timeout_s=15.0,
        )
        assert ok.passed is True
        assert ok.stdout_digest == hashlib.sha256(b"ok\n").hexdigest()

        bad_exit = certify_standalone_subprocess(
            "import sys\nsys.exit(2)\n",
            blocked_packages=("transformers",),
            timeout_s=15.0,
        )
        assert bad_exit.passed is False
        assert bad_exit.error is not None
        assert "2" in bad_exit.error

        blocked_json = certify_standalone_subprocess(
            "import json\nprint(json.dumps({}))\n",
            blocked_packages=("json",),
            timeout_s=15.0,
        )
        assert blocked_json.passed is False
        assert "json" in blocked_json.attempted_blocked_imports

    def test_off_posix_fcntl_disabled_and_no_eager_store_import(self) -> None:
        code = (
            "import sys\n"
            "sys.modules['fcntl'] = None\n"
            "import arah.donor.select\n"
            "import arah.donor.transplant\n"
            "import arah.donor.growth\n"
            "import arah.donor.merge\n"
            "assert 'arah.store' not in sys.modules, 'eager arah.store import!'\n"
            "assert arah.donor.select.spearman_brown_replicates(0.5, 0.8) == 4\n"
            "print('off-posix-ok')\n"
        )
        res = certify_standalone_subprocess(
            code,
            blocked_packages=("esm", "boltz", "transformers"),
            timeout_s=20.0,
        )
        assert res.passed is True, res.error
        assert res.stdout_digest == hashlib.sha256(b"off-posix-ok\n").hexdigest()

    def test_rejects_invalid_arguments(self) -> None:
        with pytest.raises(DonorError):
            certify_standalone_subprocess("", blocked_packages=("esm",))
        with pytest.raises(DonorError):
            certify_standalone_subprocess("print(1)", blocked_packages=())
        with pytest.raises(DonorError):
            certify_standalone_subprocess("print(1)", blocked_packages="esm")  # type: ignore[arg-type]
        for bad_t in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(DonorError):
                certify_standalone_subprocess(
                    "print(1)", blocked_packages=("esm",), timeout_s=bad_t
                )  # type: ignore[arg-type]
        assert math.isfinite(1.0)
