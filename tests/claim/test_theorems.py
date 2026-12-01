"""Tests for Lean 4 / TorchLean theorem adapters and formal claim promotion (CLAIM.6)."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest

from arah._canonical import canonical_dumps, canonical_loads
from arah.claim.theorems import (
    ALLOWED_STANDARD_AXIOMS,
    LeanTheoremAdapter,
    TheoremAuditReceipt,
    TheoremLinkStatus,
    TheoremRef,
    TorchLeanAdapter,
    promote_formal_claim,
)
from arah.claims import Claim, Exactness, Status
from arah.errors import ClaimError

NET_DIGEST = "1" * 64
DOMAIN_DIGEST = "2" * 64


def _write_sample_lean(tmp_path: Path) -> tuple[Path, Path, Path]:
    lean_file = tmp_path / "WeightPerturb.lean"
    lean_file.write_text(
        """-- Commented out fake theorem should never resolve:
-- theorem fake_comment_thm : True := trivial
/- Block comment with nested /- comment -/
theorem fake_block_thm : True := trivial
-/

namespace Formal.Stats

def helper_note : String := "theorem fake_string_thm : True := trivial"

@[simp]
theorem schur_spectral_bound (n : Nat) : n = n := by
  rfl

private lemma helper_lemma (a : Nat) : a + 0 = a := by
  simp

noncomputable def spectral_ceiling (x : Nat) : Nat := x

end Formal.Stats
""",
        encoding="utf-8",
    )
    toolchain = tmp_path / "lean-toolchain"
    toolchain.write_text("leanprover/lean4:v4.14.0\n", encoding="utf-8")
    manifest = tmp_path / "lake-manifest.json"
    manifest.write_text('{"version": "1.1.0", "packages": []}\n', encoding="utf-8")
    return lean_file, toolchain, manifest


def test_lean_check_registered_real_declarations_and_hashes(tmp_path: Path) -> None:
    lean_file, toolchain, manifest = _write_sample_lean(tmp_path)

    ref = LeanTheoremAdapter.check_registered(
        lean_file,
        "Formal.Stats.schur_spectral_bound",
        toolchain_path=toolchain,
        manifest_path=manifest,
        repo_root_id="formal-repo",
    )
    assert isinstance(ref, TheoremRef)
    assert ref.source_kind == "lean4"
    assert ref.repo_root_id == "formal-repo"
    assert ref.declaration_name == "Formal.Stats.schur_spectral_bound"
    assert ref.file_sha256 == hashlib.sha256(lean_file.read_bytes()).hexdigest()
    assert ref.toolchain_hash == hashlib.sha256(toolchain.read_bytes()).hexdigest()
    assert ref.manifest_hash == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert len(ref.statement_hash) == 64

    # Lemma and def also resolve, including unqualified local name (resolved to canonical FQN)
    ref_lemma = LeanTheoremAdapter.check_registered(lean_file, "helper_lemma")
    assert ref_lemma.declaration_name == "Formal.Stats.helper_lemma"
    ref_def = LeanTheoremAdapter.check_registered(lean_file, "Formal.Stats.spectral_ceiling")
    assert ref_def.declaration_name == "Formal.Stats.spectral_ceiling"

    # JSON round-trip preserves exact TheoremRef
    loaded = TheoremRef.from_json(canonical_loads(canonical_dumps(ref.to_json())))
    assert loaded == ref
    assert loaded.ref_digest == ref.ref_digest


def test_lean_check_registered_rejects_missing_or_commented_declarations(tmp_path: Path) -> None:
    lean_file, _, _ = _write_sample_lean(tmp_path)

    for fake_name in (
        "nonexistent_theorem",
        "fake_comment_thm",
        "fake_block_thm",
        "fake_string_thm",
    ):
        with pytest.raises(ClaimError) as exc_info:
            LeanTheoremAdapter.check_registered(lean_file, fake_name)
        assert exc_info.value.code == "claim.theorem_unresolved"

    # Missing file fails loudly
    with pytest.raises(ClaimError) as exc_missing:
        LeanTheoremAdapter.check_registered(tmp_path / "DoesNotExist.lean", "foo")
    assert exc_missing.value.code == "claim.theorem_unresolved"

    # Bounded file read rejects oversized file
    with pytest.raises(ClaimError) as exc_large:
        LeanTheoremAdapter.check_registered(
            lean_file,
            "Formal.Stats.schur_spectral_bound",
            max_file_bytes=16,
        )
    assert exc_large.value.code == "claim.theorem_file_too_large"


def test_lean_verify_audit_output_clean_and_zero_axioms(tmp_path: Path) -> None:
    lean_file, toolchain, manifest = _write_sample_lean(tmp_path)
    ref = LeanTheoremAdapter.check_registered(
        lean_file,
        "Formal.Stats.schur_spectral_bound",
        toolchain_path=toolchain,
        manifest_path=manifest,
    )

    # Standard axioms pass
    receipt = LeanTheoremAdapter.verify_audit_output(
        ref,
        build_exit_code=0,
        axioms_output=(
            "'Formal.Stats.schur_spectral_bound' depends on axioms: "
            "[propext, Classical.choice, Quot.sound]"
        ),
        current_file_sha256=ref.file_sha256,
    )
    assert receipt.is_sealed is True
    assert receipt.status is TheoremLinkStatus.audited
    assert receipt.axioms_clean is True
    assert set(receipt.axioms_used) == ALLOWED_STANDARD_AXIOMS

    # Zero-axiom output passes
    receipt_zero = LeanTheoremAdapter.verify_audit_output(
        ref,
        build_exit_code=0,
        axioms_output="'Formal.Stats.schur_spectral_bound' does not depend on any axioms",
        current_file_sha256=ref.file_sha256,
    )
    assert receipt_zero.is_sealed is True
    assert receipt_zero.status is TheoremLinkStatus.audited
    assert receipt_zero.axioms_used == ()
    assert receipt_zero.axioms_clean is True


def test_lean_verify_audit_output_rejects_sorry_nonstandard_and_failures(tmp_path: Path) -> None:
    lean_file, _, _ = _write_sample_lean(tmp_path)
    ref = LeanTheoremAdapter.check_registered(lean_file, "Formal.Stats.schur_spectral_bound")

    # sorryAx is strictly forbidden
    with pytest.raises(ClaimError) as exc_sorry:
        LeanTheoremAdapter.verify_audit_output(
            ref,
            build_exit_code=0,
            axioms_output=(
                "'Formal.Stats.schur_spectral_bound' depends on axioms: [propext, sorryAx]"
            ),
            current_file_sha256=ref.file_sha256,
        )
    assert exc_sorry.value.code == "claim.theorem_unsound_axioms"

    # Custom/non-standard axiom is strictly forbidden
    with pytest.raises(ClaimError) as exc_custom:
        LeanTheoremAdapter.verify_audit_output(
            ref,
            build_exit_code=0,
            axioms_output=(
                "'Formal.Stats.schur_spectral_bound' depends on axioms: "
                "[propext, Lean.ofReduceBool]"
            ),
            current_file_sha256=ref.file_sha256,
        )
    assert exc_custom.value.code == "claim.theorem_unsound_axioms"

    # Non-zero build exit code rejected
    with pytest.raises(ClaimError) as exc_build:
        LeanTheoremAdapter.verify_audit_output(
            ref,
            build_exit_code=1,
            axioms_output="'Formal.Stats.schur_spectral_bound' does not depend on any axioms",
            current_file_sha256=ref.file_sha256,
        )
    assert exc_build.value.code == "claim.theorem_build_failed"

    # Bool exit code rejected
    with pytest.raises(ClaimError) as exc_bool:
        LeanTheoremAdapter.verify_audit_output(
            ref,
            build_exit_code=False,  # type: ignore[arg-type]
            axioms_output="'Formal.Stats.schur_spectral_bound' does not depend on any axioms",
            current_file_sha256=ref.file_sha256,
        )
    assert exc_bool.value.code == "claim.invalid"

    # Mismatched declaration in #print axioms output rejected
    with pytest.raises(ClaimError) as exc_mismatch:
        LeanTheoremAdapter.verify_audit_output(
            ref,
            build_exit_code=0,
            axioms_output="'Other.trivial_thm' does not depend on any axioms",
            current_file_sha256=ref.file_sha256,
        )
    assert exc_mismatch.value.code == "claim.theorem_unresolved"

    # Unparseable output rejected
    with pytest.raises(ClaimError) as exc_bad:
        LeanTheoremAdapter.verify_audit_output(
            ref,
            build_exit_code=0,
            axioms_output="error: unknown identifier",
            current_file_sha256=ref.file_sha256,
        )
    assert exc_bad.value.code == "claim.theorem_audit_failed"


def test_staleness_detection_and_demotion_without_crashing(tmp_path: Path) -> None:
    lean_file, _, _ = _write_sample_lean(tmp_path)
    ref = LeanTheoremAdapter.check_registered(lean_file, "Formal.Stats.schur_spectral_bound")

    # Hash mismatch during verify_audit_output mints a stale receipt
    stale_receipt = LeanTheoremAdapter.verify_audit_output(
        ref,
        build_exit_code=0,
        axioms_output="'Formal.Stats.schur_spectral_bound' does not depend on any axioms",
        current_file_sha256="f" * 64,
    )
    assert stale_receipt.is_sealed is True
    assert stale_receipt.status is TheoremLinkStatus.stale

    with pytest.raises(ClaimError) as exc_stale:
        promote_formal_claim("Stale claim", Exactness.exact, stale_receipt)
    assert exc_stale.value.code == "claim.theorem_stale"

    # Audited receipt becomes stale if upstream file changes on disk
    fresh_receipt = LeanTheoremAdapter.verify_audit_output(
        ref,
        build_exit_code=0,
        axioms_output="'Formal.Stats.schur_spectral_bound' does not depend on any axioms",
        current_file_sha256=ref.file_sha256,
    )
    assert LeanTheoremAdapter.check_staleness(fresh_receipt, lean_file) is TheoremLinkStatus.audited

    lean_file.write_text(lean_file.read_text(encoding="utf-8") + "\n-- edited\n", encoding="utf-8")
    assert LeanTheoremAdapter.check_staleness(fresh_receipt, lean_file) is TheoremLinkStatus.stale

    # Deleted file demotes gracefully to unresolved without raising
    lean_file.unlink()
    assert (
        LeanTheoremAdapter.check_staleness(fresh_receipt, lean_file) is TheoremLinkStatus.unresolved
    )


def test_torchlean_adapter_and_formal_promotion(tmp_path: Path) -> None:
    tl_file = tmp_path / "NetBound.lean"
    tl_file.write_text(
        "theorem mlp_bf16_lipschitz : True := trivial\n",
        encoding="utf-8",
    )
    ref = TorchLeanAdapter.check_registered(tl_file, "mlp_bf16_lipschitz")
    assert ref.source_kind == "torchlean"

    receipt = TorchLeanAdapter.verify_proof(
        ref,
        network_digest=NET_DIGEST,
        dtype="bfloat16",
        input_domain_digest=DOMAIN_DIGEST,
        property_name="linf_lipschitz_bound",
        build_exit_code=0,
        axioms_output="'mlp_bf16_lipschitz' depends on axioms: [propext, Quot.sound]",
    )
    assert receipt.is_sealed is True
    assert receipt.status is TheoremLinkStatus.audited
    assert receipt.precision_mode == "bfloat16"
    assert receipt.network_digest == NET_DIGEST
    assert receipt.input_domain_digest == DOMAIN_DIGEST
    assert receipt.property_name == "linf_lipschitz_bound"

    # Promote to Status.formal (approximate with error_bound)
    claim = promote_formal_claim(
        "BF16 MLP satisfies Linf Lipschitz bound over input domain",
        Exactness.approximate,
        receipt,
        error_bound=1e-3,
    )
    assert claim.status is Status.formal
    assert claim.exactness is Exactness.approximate
    assert claim.error_bound == 1e-3
    assert claim.evidence[0]["receipt_digest"] == receipt.receipt_digest
    assert claim.evidence[0]["precision_mode"] == "bfloat16"
    assert claim.evidence[0]["network_digest"] == NET_DIGEST

    # Claim JSON round-trip still demotes Status.formal -> Status.heuristic
    reloaded_claim = Claim.from_json(claim.to_json())
    assert reloaded_claim.status is Status.heuristic

    # Wrong adapter source_kind rejected
    with pytest.raises(ClaimError) as exc_kind:
        LeanTheoremAdapter.verify_audit_output(
            ref,
            build_exit_code=0,
            axioms_output="'mlp_bf16_lipschitz' does not depend on any axioms",
            current_file_sha256=ref.file_sha256,
        )
    assert exc_kind.value.code == "claim.invalid"


def test_receipt_sealing_forbids_direct_construction_replace_and_from_json_promotion(
    tmp_path: Path,
) -> None:
    lean_file, _, _ = _write_sample_lean(tmp_path)
    ref = LeanTheoremAdapter.check_registered(lean_file, "Formal.Stats.schur_spectral_bound")

    # 1. Direct construction refused
    with pytest.raises(ClaimError) as exc_direct:
        TheoremAuditReceipt(
            theorem_ref=ref,
            status=TheoremLinkStatus.audited,
            axioms_used=("propext",),
            axioms_clean=True,
            kernel_command="lake build",
            receipt_digest="a" * 64,
        )
    assert exc_direct.value.code == "claim.theorem_unsealed"

    # 2. dataclasses.replace refused
    receipt = LeanTheoremAdapter.verify_audit_output(
        ref,
        build_exit_code=0,
        axioms_output="'Formal.Stats.schur_spectral_bound' depends on axioms: [propext]",
        current_file_sha256=ref.file_sha256,
    )
    with pytest.raises(ClaimError) as exc_replace:
        dataclasses.replace(receipt, kernel_command="forged")
    assert exc_replace.value.code == "claim.theorem_unsealed"

    # 3. from_json demotes audited -> registered and unseals receipt
    raw_json = receipt.to_json()
    loaded = TheoremAuditReceipt.from_json(raw_json)
    assert loaded.is_sealed is False
    assert loaded.status is TheoremLinkStatus.registered

    with pytest.raises(ClaimError) as exc_unsealed:
        promote_formal_claim("Forged from JSON", Exactness.exact, loaded)
    assert exc_unsealed.value.code == "claim.theorem_unsealed"

    # 4. Tampered JSON digest refused by from_json
    tampered = dict(raw_json)
    tampered["kernel_command"] = "tampered build"
    with pytest.raises(ClaimError) as exc_tamper:
        TheoremAuditReceipt.from_json(tampered)
    assert exc_tamper.value.code == "claim.theorem_tampered"

    # 5. Strict validation in promote_formal_claim (bool/NaN/Inf/10**400/surrogates)
    for bad_bound in (True, float("nan"), float("inf"), -0.5, 0.0, 10**400):
        with pytest.raises(ClaimError):
            promote_formal_claim(
                "Bad bound",
                Exactness.approximate,
                receipt,
                error_bound=bad_bound,  # type: ignore[arg-type]
            )

    with pytest.raises(ClaimError):
        promote_formal_claim("Lone surrogate \ud800", Exactness.exact, receipt)

    # 6. Post-sealing digest tampering via object.__setattr__ is caught by is_sealed and promote
    object.__setattr__(receipt, "kernel_command", "mutated command")
    assert receipt.is_sealed is False
    with pytest.raises(ClaimError) as exc_mutated:
        promote_formal_claim("Tampered receipt", Exactness.exact, receipt)
    assert exc_mutated.value.code == "claim.theorem_tampered"

    # Corrupting a field type also fails closed in is_sealed without raising
    object.__setattr__(receipt, "theorem_ref", "corrupted")
    assert receipt.is_sealed is False


def test_exact_fqn_matching_blocks_namespace_spoofing(tmp_path: Path) -> None:
    lean_file = tmp_path / "SpoofTest.lean"
    lean_file.write_text(
        """theorem real_claim : True := sorry

namespace Formal.Stats
theorem helper_lemma : True := trivial
end Formal.Stats

namespace EvilOtherNamespace
theorem real_claim : True := trivial
end EvilOtherNamespace
""",
        encoding="utf-8",
    )

    # Top-level real_claim resolves with exact FQN 'real_claim' (no namespace prefix).
    ref_top = LeanTheoremAdapter.check_registered(lean_file, "real_claim")
    assert ref_top.declaration_name == "real_claim"

    # Spoofing top-level sorry theorem with EvilOtherNamespace.real_claim MUST be rejected.
    with pytest.raises(ClaimError) as exc_spoof:
        LeanTheoremAdapter.verify_audit_output(
            ref_top,
            build_exit_code=0,
            axioms_output="'EvilOtherNamespace.real_claim' does not depend on any axioms",
            current_file_sha256=ref_top.file_sha256,
        )
    assert exc_spoof.value.code == "claim.theorem_unresolved"

    # Unqualified local helper_lemma resolves to exact FQN 'Formal.Stats.helper_lemma'.
    ref_ns = LeanTheoremAdapter.check_registered(lean_file, "helper_lemma")
    assert ref_ns.declaration_name == "Formal.Stats.helper_lemma"

    # Exact FQN output verifies cleanly.
    receipt = LeanTheoremAdapter.verify_audit_output(
        ref_ns,
        build_exit_code=0,
        axioms_output="'Formal.Stats.helper_lemma' does not depend on any axioms",
        current_file_sha256=ref_ns.file_sha256,
    )
    assert receipt.is_sealed is True
    assert receipt.status is TheoremLinkStatus.audited

    # Different namespace suffix spoof is rejected.
    for spoofed in (
        "'Evil.helper_lemma' does not depend on any axioms",
        "'Outer.Formal.Stats.helper_lemma' does not depend on any axioms",
        "'helper_lemma' does not depend on any axioms",
    ):
        with pytest.raises(ClaimError) as exc_ns_spoof:
            LeanTheoremAdapter.verify_audit_output(
                ref_ns,
                build_exit_code=0,
                axioms_output=spoofed,
                current_file_sha256=ref_ns.file_sha256,
            )
        assert exc_ns_spoof.value.code == "claim.theorem_unresolved"

    # Ambiguous unqualified local declaration across two namespaces is rejected.
    ambig_file = tmp_path / "Ambig.lean"
    ambig_file.write_text(
        """namespace A
theorem dup_thm : True := trivial
end A
namespace B
theorem dup_thm : True := trivial
end B
""",
        encoding="utf-8",
    )
    with pytest.raises(ClaimError) as exc_ambig:
        LeanTheoremAdapter.check_registered(ambig_file, "dup_thm")
    assert exc_ambig.value.code == "claim.theorem_unresolved"


def test_lean_parser_unicode_universe_poly_char_literals_and_escaped_newlines(
    tmp_path: Path,
) -> None:
    lean_file = tmp_path / "UnicodeAndChars.lean"
    lean_file.write_text(
        "def quoteChar : Char := '\"'\n"
        "def escQuoteChar : Char := '\\''\n"
        'def multilineStr : String := "line1\\\n'
        'line2"\n'
        "\n"
        "theorem \u03b1_bound (x : Nat) : x = x := rfl\n"
        "theorem norm\u2082_bound (x : Nat) : x = x := rfl\n"
        "theorem bound' (x : Nat) : x = x := rfl\n"
        "theorem poly_id.{u} (\u03b1 : Type u) (a : \u03b1) : a = a := rfl\n",
        encoding="utf-8",
    )

    for decl_name in ("\u03b1_bound", "norm\u2082_bound", "bound'", "poly_id"):
        ref = LeanTheoremAdapter.check_registered(lean_file, decl_name)
        assert ref.declaration_name == decl_name
        receipt = LeanTheoremAdapter.verify_audit_output(
            ref,
            build_exit_code=0,
            axioms_output=f"'{decl_name}' does not depend on any axioms",
            current_file_sha256=ref.file_sha256,
        )
        assert receipt.is_sealed is True
        assert receipt.status is TheoremLinkStatus.audited


def test_torchlean_rejects_unsound_axioms_and_detects_staleness(tmp_path: Path) -> None:
    tl_file = tmp_path / "Net.lean"
    tl_file.write_text("theorem net_safe : True := trivial\n", encoding="utf-8")
    ref = TorchLeanAdapter.check_registered(tl_file, "net_safe")

    with pytest.raises(ClaimError) as exc_sorry:
        TorchLeanAdapter.verify_proof(
            ref,
            network_digest=NET_DIGEST,
            dtype="float16",
            input_domain_digest=DOMAIN_DIGEST,
            property_name="bounded_output",
            build_exit_code=0,
            axioms_output="'net_safe' depends on axioms: [sorryAx]",
        )
    assert exc_sorry.value.code == "claim.theorem_unsound_axioms"

    receipt = TorchLeanAdapter.verify_proof(
        ref,
        network_digest=NET_DIGEST,
        dtype="float16",
        input_domain_digest=DOMAIN_DIGEST,
        property_name="bounded_output",
        build_exit_code=0,
        axioms_output="'net_safe' does not depend on any axioms",
    )
    assert TorchLeanAdapter.check_staleness(receipt, tl_file) is TheoremLinkStatus.audited
    tl_file.write_text("theorem net_safe : True := by trivial\n", encoding="utf-8")
    assert TorchLeanAdapter.check_staleness(receipt, tl_file) is TheoremLinkStatus.stale


def test_parse_print_axioms_crlf_output(tmp_path: Path) -> None:
    lean_file = tmp_path / "CrlfAxioms.lean"
    lean_file.write_text("theorem crlf_thm : True := trivial\n", encoding="utf-8")
    ref = LeanTheoremAdapter.check_registered(lean_file, "crlf_thm")

    receipt_depends = LeanTheoremAdapter.verify_audit_output(
        ref,
        build_exit_code=0,
        axioms_output="'crlf_thm' depends on axioms: [propext, Classical.choice, Quot.sound]\r\n",
        current_file_sha256=ref.file_sha256,
    )
    assert receipt_depends.is_sealed is True
    assert receipt_depends.status is TheoremLinkStatus.audited
    assert receipt_depends.axioms_used == ("propext", "Classical.choice", "Quot.sound")

    receipt_none = LeanTheoremAdapter.verify_audit_output(
        ref,
        build_exit_code=0,
        axioms_output="'crlf_thm' does not depend on any axioms\r\n",
        current_file_sha256=ref.file_sha256,
    )
    assert receipt_none.is_sealed is True
    assert receipt_none.status is TheoremLinkStatus.audited
    assert receipt_none.axioms_used == ()


def test_multipart_section_pops_cleanly_without_trapping_outer_namespace(tmp_path: Path) -> None:
    lean_file = tmp_path / "MultiPartSection.lean"
    lean_file.write_text(
        """namespace Outer
section Sub.Sec
theorem inside_sec : True := trivial
end Sub.Sec
end Outer

theorem after_outer : True := trivial
""",
        encoding="utf-8",
    )

    ref_inside = LeanTheoremAdapter.check_registered(lean_file, "inside_sec")
    assert ref_inside.declaration_name == "Outer.inside_sec"

    ref_after = LeanTheoremAdapter.check_registered(lean_file, "after_outer")
    assert ref_after.declaration_name == "after_outer"
