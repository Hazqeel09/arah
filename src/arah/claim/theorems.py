"""Lean 4 and TorchLean theorem-source adapters and formal claim promotion (CLAIM.6).

Provides verifier-sealed theorem audit receipts and the sole bridge to ``Status.formal``:

* :class:`LeanTheoremAdapter`: bounded on-disk ``.lean`` declaration verification
  (``check_registered``), strict ``#print axioms`` audit verification
  (``verify_audit_output``), and file-hash staleness detection (``check_staleness``);
* :class:`TorchLeanAdapter`: finite-precision network-level formal proof receipt verification
  binding ``network_digest``, ``dtype``, ``input_domain_digest``, and ``property_name``;
* :func:`promote_formal_claim`: the only bridge to
  ``Claim._from_verified(..., status=Status.formal, token=_VERIFIER_TOKEN)``, refusing
  unsealed, ``registered``-only, ``stale``, or dirty-axiom receipts.
"""

from __future__ import annotations

import contextvars
import enum
import hashlib
import math
import numbers
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from arah._canonical import canonical_digest
from arah.claims import _VERIFIER_TOKEN, Claim, Exactness, Status, _enum
from arah.errors import ClaimError

__all__ = [
    "ALLOWED_STANDARD_AXIOMS",
    "DEFAULT_MAX_FILE_BYTES",
    "LeanTheoremAdapter",
    "TheoremAuditReceipt",
    "TheoremLinkStatus",
    "TheoremRef",
    "TorchLeanAdapter",
    "promote_formal_claim",
]

ALLOWED_STANDARD_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
"""Lean 4 standard axioms permitted in audited formal proofs (``sorryAx`` is always forbidden)."""

DEFAULT_MAX_FILE_BYTES: int = 10 * 1024 * 1024
"""Maximum bytes read from a single Lean source, toolchain, or manifest file (10 MiB)."""

_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

_THEOREM_SEAL_TOKEN = object()
_ALLOW_THEOREM_SEAL: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_theorem_allow_seal", default=None
)
_THEOREM_LOAD_TOKEN = object()
_ALLOW_THEOREM_LOAD: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_theorem_allow_load", default=None
)

_THEOREM_REF_KEYS = frozenset(
    {
        "source_kind",
        "repo_root_id",
        "file_path",
        "declaration_name",
        "statement_hash",
        "toolchain_hash",
        "manifest_hash",
        "file_sha256",
    }
)
_RECEIPT_KEYS = frozenset(
    {
        "theorem_ref",
        "status",
        "axioms_used",
        "axioms_clean",
        "kernel_command",
        "precision_mode",
        "network_digest",
        "input_domain_digest",
        "property_name",
        "receipt_digest",
    }
)

# Lean 4 `#print axioms` output patterns:
#   'Foo.bar' depends on axioms: [propext, Classical.choice, Quot.sound]
#   'Foo.bar' does not depend on any axioms
_AXIOMS_DEPENDS_RE = re.compile(
    r"^[ \t]*'(\S+)'[ \t]+depends[ \t]+on[ \t]+axioms:[ \t]*\[([^\]]*)\][ \t]*\r?$",
    re.MULTILINE,
)
_AXIOMS_NONE_RE = re.compile(
    r"^[ \t]*'(\S+)'[ \t]+does[ \t]+not[ \t]+depend[ \t]+on[ \t]+any[ \t]+axioms[ \t]*\r?$",
    re.MULTILINE,
)

# Lean 4 identifier patterns (Unicode letters, subscripts/superscripts, primes, !/?).
_LEAN_IDENT_START = r"[^\W\d]"
_LEAN_IDENT_REST = r"[\w'\u00b2\u00b3\u00b9\u1d62-\u1d6a\u2070-\u209f!?]"
_LEAN_ATOMIC_IDENT = rf"(?:{_LEAN_IDENT_START}{_LEAN_IDENT_REST}*)"
_LEAN_QUAL_IDENT = rf"{_LEAN_ATOMIC_IDENT}(?:\.{_LEAN_ATOMIC_IDENT})*"
_LEAN_IDENT_REST_CHAR_RE = re.compile(_LEAN_IDENT_REST)

# Lean 4 declaration header matching (after comment & string stripping).
_DECL_HEADER_RE = re.compile(
    r"^[ \t]*(?:@\[[^\]]*\][ \t]*)*"
    r"(?:(?:private|protected|noncomputable|unsafe|partial|scoped|local)[ \t]+)*"
    rf"(theorem|lemma|def)[ \t]+({_LEAN_QUAL_IDENT})(?=\s|[:(\[{{]|\.\{{|$)",
    re.MULTILINE,
)
_NAMESPACE_RE = re.compile(rf"^[ \t]*namespace[ \t]+({_LEAN_QUAL_IDENT})(?=\s|$)")
_END_RE = re.compile(rf"^[ \t]*end(?:[ \t]+({_LEAN_QUAL_IDENT}))?(?=\s|$)")
_SECTION_RE = re.compile(rf"^[ \t]*section(?:[ \t]+({_LEAN_QUAL_IDENT}))?(?=\s|$)")


class TheoremLinkStatus(enum.StrEnum):
    """Verification lifecycle status of a linked formal theorem."""

    registered = "registered"
    audited = "audited"
    stale = "stale"
    unresolved = "unresolved"


def _req_str(value: object, what: str) -> str:
    if type(value) is not str or not value.strip():
        raise ClaimError(
            f"{what} must be a non-empty str, got {value!r}",
            code="claim.invalid",
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ClaimError(
            f"{what} contains invalid UTF-8 surrogate code points",
            code="claim.invalid",
        ) from None
    return value


def _req_hex64(value: object, what: str) -> str:
    if type(value) is not str or _HEX64_RE.fullmatch(value) is None:
        raise ClaimError(
            f"{what} must be 64 lowercase hex characters, got {value!r}",
            code="claim.invalid",
        )
    return value


def _req_int(value: object, what: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or type(value) is not int:
        raise ClaimError(
            f"{what} must be an int (not bool), got {value!r}",
            code="claim.invalid",
        )
    if min_value is not None and value < min_value:
        raise ClaimError(
            f"{what} must be >= {min_value}, got {value!r}",
            code="claim.invalid",
        )
    return value


def _req_source_kind(value: object, what: str) -> Literal["lean4", "torchlean"]:
    if type(value) is not str or value not in ("lean4", "torchlean"):
        raise ClaimError(
            f"{what} must be 'lean4' or 'torchlean', got {value!r}",
            code="claim.invalid",
        )
    return value  # type: ignore[return-value]


def _req_link_status(value: object, what: str) -> TheoremLinkStatus:
    if isinstance(value, TheoremLinkStatus):
        return value
    if type(value) is str:
        try:
            return TheoremLinkStatus(value)
        except ValueError:
            pass
    raise ClaimError(
        f"{what} must be a valid TheoremLinkStatus, got {value!r}",
        code="claim.invalid",
    )


def _req_bounded_file_bytes(
    file_path: str | os.PathLike[str],
    *,
    what: str,
    max_file_bytes: int,
    missing_code: str = "claim.theorem_unresolved",
) -> bytes:
    _req_int(max_file_bytes, "max_file_bytes", min_value=1)
    if isinstance(file_path, str):
        _req_str(file_path, what)
        if "\x00" in file_path:
            raise ClaimError(f"{what} must not contain null bytes", code="claim.invalid")
        path = Path(file_path)
    elif isinstance(file_path, os.PathLike):
        raw_p = os.fspath(file_path)
        if not isinstance(raw_p, str):
            raise ClaimError(f"{what} path must be a str path", code="claim.invalid")
        _req_str(raw_p, what)
        if "\x00" in raw_p:
            raise ClaimError(f"{what} must not contain null bytes", code="claim.invalid")
        path = Path(raw_p)
    else:
        raise ClaimError(
            f"{what} must be a path or str, got {type(file_path).__name__}",
            code="claim.invalid",
        )

    try:
        st = path.stat()
    except OSError as exc:
        raise ClaimError(
            f"{what} could not be accessed ({path}): {exc}",
            code=missing_code,
        ) from None
    if not path.is_file():
        raise ClaimError(
            f"{what} is not a regular file: {path}",
            code=missing_code,
        )
    if st.st_size > max_file_bytes:
        raise ClaimError(
            f"{what} exceeds max_file_bytes ({st.st_size} > {max_file_bytes})",
            code="claim.theorem_file_too_large",
        )
    try:
        with path.open("rb") as fh:
            data = fh.read(max_file_bytes + 1)
    except OSError as exc:
        raise ClaimError(
            f"{what} could not be read ({path}): {exc}",
            code=missing_code,
        ) from None
    if len(data) > max_file_bytes:
        raise ClaimError(
            f"{what} exceeds max_file_bytes ({max_file_bytes})",
            code="claim.theorem_file_too_large",
        )
    return data


def _match_lean_char_literal(source: str, i: int) -> int:
    """Return length of a Lean 4 character literal starting at ``source[i] == \"'\"``, else 0."""
    n = len(source)
    if i + 1 < n and source[i + 1] == "\\":
        if (
            i + 5 < n
            and source[i + 2] == "x"
            and source[i + 5] == "'"
            and all(c in "0123456789abcdefABCDEF" for c in source[i + 3 : i + 5])
        ):
            return 6
        if (
            i + 7 < n
            and source[i + 2] == "u"
            and source[i + 7] == "'"
            and all(c in "0123456789abcdefABCDEF" for c in source[i + 3 : i + 7])
        ):
            return 8
        if i + 3 < n and source[i + 2] not in ("\n", "\r") and source[i + 3] == "'":
            return 4
        return 0
    if i + 2 < n and source[i + 1] not in ("\\", "'", "\n", "\r") and source[i + 2] == "'":
        return 3
    return 0


def _strip_lean_comments_and_strings(source: str) -> str:
    """Replace Lean 4 comments (``--``, nested ``/- -/``), strings, and char literals with spaces.

    Preserves line boundaries and exact character offsets so line-oriented namespace and
    declaration scans remain aligned with the original source.
    """
    out: list[str] = []
    n = len(source)
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            elif ch == "\r":
                out.append("\r")
            else:
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch in ("\n", "\r"):
                out.append(ch)
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append(" ")
                out.append(nxt if nxt in ("\n", "\r") else " ")
                i += 2
            elif ch == '"':
                in_string = False
                out.append(" ")
                i += 1
            elif ch in ("\n", "\r"):
                out.append(ch)
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            out.append("  ")
            i += 2
        elif ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
        elif ch == '"':
            in_string = True
            out.append(" ")
            i += 1
        elif ch == "'" and (i == 0 or _LEAN_IDENT_REST_CHAR_RE.fullmatch(source[i - 1]) is None):
            clen = _match_lean_char_literal(source, i)
            if clen > 0:
                out.append(" " * clen)
                i += clen
            else:
                out.append(ch)
                i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def _find_lean_declaration_statement(source: str, declaration_name: str) -> tuple[str, str] | None:
    """Locate an exact ``theorem`` / ``lemma`` / ``def`` matching ``declaration_name``.

    Supports both directly qualified declarations (``theorem Foo.bar``) and declarations
    nested inside ``namespace Foo ... end Foo`` blocks. Returns ``(resolved_fqn, stmt_text)``
    where ``resolved_fqn`` is the exact fully-qualified Lean declaration name, or ``None``
    if absent. Raises :class:`ClaimError` if an unqualified local name is ambiguous.
    """
    cleaned = _strip_lean_comments_and_strings(source)
    lines = cleaned.splitlines(keepends=True)
    orig_lines = source.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)

    # Track namespace/section scope stack: entries are ("ns", [parts]) or ("sec", [parts]).
    scope_stack: list[tuple[str, list[str]]] = []
    exact_matches: list[tuple[int, str]] = []
    local_matches: list[tuple[int, str]] = []

    for idx, line in enumerate(lines):
        ns_m = _NAMESPACE_RE.match(line)
        if ns_m is not None:
            scope_stack.append(("ns", ns_m.group(1).split(".")))
            continue

        sec_m = _SECTION_RE.match(line)
        if sec_m is not None:
            sec_name = sec_m.group(1)
            scope_stack.append(("sec", sec_name.split(".") if sec_name else []))
            continue

        end_m = _END_RE.match(line)
        if end_m is not None:
            end_name = end_m.group(1)
            if end_name is None:
                if scope_stack:
                    scope_stack.pop()
            else:
                end_parts = end_name.split(".")
                if scope_stack:
                    kind, parts = scope_stack[-1]
                    if parts == end_parts:
                        scope_stack.pop()
                    elif (
                        kind == "ns"
                        and len(parts) > len(end_parts)
                        and parts[-len(end_parts) :] == end_parts
                    ):
                        scope_stack[-1] = (kind, parts[: -len(end_parts)])
            continue

        decl_m = _DECL_HEADER_RE.match(line)
        if decl_m is not None:
            local_name = decl_m.group(2)
            if local_name.startswith("_root_."):
                qualified = local_name[len("_root_.") :]
            else:
                ns_parts = [p for kind, parts in scope_stack if kind == "ns" for p in parts]
                qualified = ".".join([*ns_parts, local_name]) if ns_parts else local_name
            if qualified == declaration_name:
                exact_matches.append((idx, qualified))
            elif local_name == declaration_name:
                local_matches.append((idx, qualified))

    if exact_matches:
        matched_line_idx, resolved_fqn = exact_matches[0]
    elif len(local_matches) == 1:
        matched_line_idx, resolved_fqn = local_matches[0]
    elif len(local_matches) > 1:
        candidates = [fqn for _, fqn in local_matches]
        raise ClaimError(
            f"unqualified declaration {declaration_name!r} is ambiguous (matches {candidates!r}); "
            "specify the fully-qualified name",
            code="claim.theorem_unresolved",
        )
    else:
        return None

    # Extract statement slice from matched header up to `:=` or next top-level declaration.
    start_offset = offsets[matched_line_idx]
    tail_clean = cleaned[start_offset:]
    tail_orig = source[start_offset:]

    end_pos = len(tail_clean)
    # Stop at next top-level declaration after line 0.
    first_nl = tail_clean.find("\n")
    if first_nl != -1:
        next_decl = _DECL_HEADER_RE.search(tail_clean, pos=first_nl + 1)
        if next_decl is not None:
            end_pos = min(end_pos, next_decl.start())
    # Stop before proof body `:=` if present within declaration span.
    assign_idx = tail_clean.find(":=", 0, end_pos)
    if assign_idx != -1:
        end_pos = assign_idx

    stmt = tail_orig[:end_pos].strip()
    if not stmt:
        stmt = orig_lines[matched_line_idx].strip()
    return resolved_fqn, stmt


def _parse_print_axioms(axioms_output: str, expected_fqn: str) -> tuple[str, ...]:
    """Strictly parse Lean 4 ``#print axioms <decl>`` output for exact ``expected_fqn``."""
    _req_str(axioms_output, "axioms_output")
    found_matches: list[tuple[str, tuple[str, ...]]] = []

    for m in _AXIOMS_DEPENDS_RE.finditer(axioms_output):
        decl = m.group(1).strip()
        raw_list = m.group(2).strip()
        if not raw_list:
            axioms: tuple[str, ...] = ()
        else:
            parts = [p.strip() for p in raw_list.split(",")]
            if any(not p for p in parts):
                raise ClaimError(
                    f"malformed axiom list in #print axioms output: {m.group(0)!r}",
                    code="claim.theorem_audit_failed",
                )
            axioms = tuple(parts)
        found_matches.append((decl, axioms))

    for m in _AXIOMS_NONE_RE.finditer(axioms_output):
        decl = m.group(1).strip()
        found_matches.append((decl, ()))

    if not found_matches:
        raise ClaimError(
            "could not parse any Lean '#print axioms' output line",
            code="claim.theorem_audit_failed",
        )

    matching = [axioms for decl, axioms in found_matches if decl == expected_fqn]
    if not matching:
        seen = [decl for decl, _ in found_matches]
        raise ClaimError(
            f"#print axioms output did not match declaration {expected_fqn!r} (found {seen!r})",
            code="claim.theorem_unresolved",
        )
    if len(matching) > 1:
        # Union all reported axioms if the same declaration appeared multiple times.
        combined: list[str] = []
        for grp in matching:
            for ax in grp:
                if ax not in combined:
                    combined.append(ax)
        return tuple(combined)
    return matching[0]


@dataclass(frozen=True)
class TheoremRef:
    """Content-addressed reference to a formal theorem declaration on disk."""

    source_kind: Literal["lean4", "torchlean"]
    repo_root_id: str
    file_path: str
    declaration_name: str
    statement_hash: str
    toolchain_hash: str
    manifest_hash: str
    file_sha256: str

    def __post_init__(self) -> None:
        sk = _req_source_kind(self.source_kind, "TheoremRef.source_kind")
        _req_str(self.repo_root_id, "TheoremRef.repo_root_id")
        _req_str(self.file_path, "TheoremRef.file_path")
        _req_str(self.declaration_name, "TheoremRef.declaration_name")
        _req_hex64(self.statement_hash, "TheoremRef.statement_hash")
        _req_hex64(self.toolchain_hash, "TheoremRef.toolchain_hash")
        _req_hex64(self.manifest_hash, "TheoremRef.manifest_hash")
        _req_hex64(self.file_sha256, "TheoremRef.file_sha256")
        object.__setattr__(self, "source_kind", sk)

    def to_json(self) -> dict[str, Any]:
        return {
            "source_kind": self.source_kind,
            "repo_root_id": self.repo_root_id,
            "file_path": self.file_path,
            "declaration_name": self.declaration_name,
            "statement_hash": self.statement_hash,
            "toolchain_hash": self.toolchain_hash,
            "manifest_hash": self.manifest_hash,
            "file_sha256": self.file_sha256,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> TheoremRef:
        if not isinstance(data, Mapping) or set(data) != _THEOREM_REF_KEYS:
            raise ClaimError(
                f"TheoremRef JSON must have exact keys {sorted(_THEOREM_REF_KEYS)}",
                code="claim.invalid",
            )
        return cls(
            source_kind=data["source_kind"],
            repo_root_id=data["repo_root_id"],
            file_path=data["file_path"],
            declaration_name=data["declaration_name"],
            statement_hash=data["statement_hash"],
            toolchain_hash=data["toolchain_hash"],
            manifest_hash=data["manifest_hash"],
            file_sha256=data["file_sha256"],
        )

    @property
    def ref_digest(self) -> str:
        """Canonical SHA-256 digest of this reference."""
        return canonical_digest(self.to_json())


@dataclass(frozen=True)
class TheoremAuditReceipt:
    """Verifier-sealed audit receipt for a Lean 4 or TorchLean theorem proof.

    Cannot be forged via direct construction, :func:`dataclasses.replace`, or
    :meth:`from_json`. Only :meth:`LeanTheoremAdapter.verify_audit_output` and
    :meth:`TorchLeanAdapter.verify_proof` hold the module-private sealing token.
    Deserialized receipts via :meth:`from_json` are always unsealed and demoted from
    ``audited`` to ``registered``.
    """

    theorem_ref: TheoremRef
    status: TheoremLinkStatus
    axioms_used: tuple[str, ...]
    axioms_clean: bool
    kernel_command: str
    precision_mode: str | None = None
    receipt_digest: str = ""
    network_digest: str | None = None
    input_domain_digest: str | None = None
    property_name: str | None = None
    _seal: object = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        is_minting = _ALLOW_THEOREM_SEAL.get() is _THEOREM_SEAL_TOKEN
        is_loading = _ALLOW_THEOREM_LOAD.get() is _THEOREM_LOAD_TOKEN
        if not is_minting and not is_loading:
            raise ClaimError(
                "TheoremAuditReceipt cannot be constructed directly; use "
                "LeanTheoremAdapter.verify_audit_output() or TorchLeanAdapter.verify_proof()",
                code="claim.theorem_unsealed",
            )

        if not isinstance(self.theorem_ref, TheoremRef):
            raise ClaimError(
                f"TheoremAuditReceipt.theorem_ref must be TheoremRef, "
                f"got {type(self.theorem_ref).__name__}",
                code="claim.invalid",
            )
        st = _req_link_status(self.status, "TheoremAuditReceipt.status")
        if is_loading and st is TheoremLinkStatus.audited:
            raise ClaimError(
                "loaded TheoremAuditReceipt cannot carry audited status",
                code="claim.theorem_unsealed",
            )

        if isinstance(self.axioms_used, str | bytes) or not isinstance(self.axioms_used, Sequence):
            raise ClaimError(
                "TheoremAuditReceipt.axioms_used must be a sequence of non-empty strings",
                code="claim.invalid",
            )
        axioms_tuple = tuple(
            _req_str(ax, f"TheoremAuditReceipt.axioms_used[{i}]")
            for i, ax in enumerate(self.axioms_used)
        )
        if type(self.axioms_clean) is not bool:
            raise ClaimError(
                "TheoremAuditReceipt.axioms_clean must be a bool",
                code="claim.invalid",
            )
        actual_clean = (
            "sorryAx" not in axioms_tuple and set(axioms_tuple) <= ALLOWED_STANDARD_AXIOMS
        )
        if self.axioms_clean != actual_clean:
            raise ClaimError(
                "TheoremAuditReceipt.axioms_clean does not match axioms_used",
                code="claim.theorem_unsound_axioms",
            )

        _req_str(self.kernel_command, "TheoremAuditReceipt.kernel_command")
        if self.precision_mode is not None:
            _req_str(self.precision_mode, "TheoremAuditReceipt.precision_mode")
        if self.network_digest is not None:
            _req_hex64(self.network_digest, "TheoremAuditReceipt.network_digest")
        if self.input_domain_digest is not None:
            _req_hex64(self.input_domain_digest, "TheoremAuditReceipt.input_domain_digest")
        if self.property_name is not None:
            _req_str(self.property_name, "TheoremAuditReceipt.property_name")
        _req_hex64(self.receipt_digest, "TheoremAuditReceipt.receipt_digest")

        object.__setattr__(self, "status", st)
        object.__setattr__(self, "axioms_used", axioms_tuple)
        object.__setattr__(self, "_seal", _THEOREM_SEAL_TOKEN if is_minting else None)

    @property
    def is_sealed(self) -> bool:
        """Whether this receipt was genuinely minted by a theorem verifier in this process."""
        if self._seal is not _THEOREM_SEAL_TOKEN:
            return False
        try:
            return self.receipt_digest == self._compute_digest()
        except Exception:
            return False

    def _compute_digest(self, *, status_override: TheoremLinkStatus | None = None) -> str:
        st = self.status if status_override is None else status_override
        return canonical_digest(
            {
                "theorem_ref": self.theorem_ref.to_json(),
                "status": st.value,
                "axioms_used": list(self.axioms_used),
                "axioms_clean": self.axioms_clean,
                "kernel_command": self.kernel_command,
                "precision_mode": self.precision_mode,
                "network_digest": self.network_digest,
                "input_domain_digest": self.input_domain_digest,
                "property_name": self.property_name,
            }
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "theorem_ref": self.theorem_ref.to_json(),
            "status": self.status.value,
            "axioms_used": list(self.axioms_used),
            "axioms_clean": self.axioms_clean,
            "kernel_command": self.kernel_command,
            "precision_mode": self.precision_mode,
            "network_digest": self.network_digest,
            "input_domain_digest": self.input_domain_digest,
            "property_name": self.property_name,
            "receipt_digest": self.receipt_digest,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> TheoremAuditReceipt:
        """Strictly deserialize a receipt; unsealed and demotes ``audited`` to ``registered``."""
        if not isinstance(data, Mapping) or set(data) != _RECEIPT_KEYS:
            raise ClaimError(
                f"TheoremAuditReceipt JSON must have exact keys {sorted(_RECEIPT_KEYS)}",
                code="claim.invalid",
            )
        ref = TheoremRef.from_json(data["theorem_ref"])
        stored_status = _req_link_status(data["status"], "TheoremAuditReceipt.status")
        raw_axioms = data["axioms_used"]
        if isinstance(raw_axioms, str | bytes) or not isinstance(raw_axioms, Sequence):
            raise ClaimError(
                "TheoremAuditReceipt.axioms_used must be a list of strings",
                code="claim.invalid",
            )
        axioms_tuple = tuple(
            _req_str(ax, f"TheoremAuditReceipt.axioms_used[{i}]") for i, ax in enumerate(raw_axioms)
        )
        axioms_clean = data["axioms_clean"]
        if type(axioms_clean) is not bool:
            raise ClaimError(
                "TheoremAuditReceipt.axioms_clean must be a bool", code="claim.invalid"
            )
        kernel_cmd = _req_str(data["kernel_command"], "TheoremAuditReceipt.kernel_command")
        precision = data["precision_mode"]
        if precision is not None:
            _req_str(precision, "TheoremAuditReceipt.precision_mode")
        net_dig = data["network_digest"]
        if net_dig is not None:
            _req_hex64(net_dig, "TheoremAuditReceipt.network_digest")
        dom_dig = data["input_domain_digest"]
        if dom_dig is not None:
            _req_hex64(dom_dig, "TheoremAuditReceipt.input_domain_digest")
        prop_name = data["property_name"]
        if prop_name is not None:
            _req_str(prop_name, "TheoremAuditReceipt.property_name")
        stored_digest = _req_hex64(data["receipt_digest"], "TheoremAuditReceipt.receipt_digest")

        expected_digest = canonical_digest(
            {
                "theorem_ref": ref.to_json(),
                "status": stored_status.value,
                "axioms_used": list(axioms_tuple),
                "axioms_clean": axioms_clean,
                "kernel_command": kernel_cmd,
                "precision_mode": precision,
                "network_digest": net_dig,
                "input_domain_digest": dom_dig,
                "property_name": prop_name,
            }
        )
        if stored_digest != expected_digest:
            raise ClaimError(
                "TheoremAuditReceipt receipt_digest does not match payload (tampered receipt)",
                code="claim.theorem_tampered",
            )

        # Loaded receipts are never sealed and never trusted as `audited`.
        demoted_status = (
            TheoremLinkStatus.registered
            if stored_status is TheoremLinkStatus.audited
            else stored_status
        )
        reset = _ALLOW_THEOREM_LOAD.set(_THEOREM_LOAD_TOKEN)
        try:
            return cls(
                theorem_ref=ref,
                status=demoted_status,
                axioms_used=axioms_tuple,
                axioms_clean=axioms_clean,
                kernel_command=kernel_cmd,
                precision_mode=precision,
                receipt_digest=stored_digest,
                network_digest=net_dig,
                input_domain_digest=dom_dig,
                property_name=prop_name,
            )
        finally:
            _ALLOW_THEOREM_LOAD.reset(reset)


def _mint_receipt(
    *,
    theorem_ref: TheoremRef,
    status: TheoremLinkStatus,
    axioms_used: tuple[str, ...],
    axioms_clean: bool,
    kernel_command: str,
    precision_mode: str | None = None,
    network_digest: str | None = None,
    input_domain_digest: str | None = None,
    property_name: str | None = None,
) -> TheoremAuditReceipt:
    digest = canonical_digest(
        {
            "theorem_ref": theorem_ref.to_json(),
            "status": status.value,
            "axioms_used": list(axioms_used),
            "axioms_clean": axioms_clean,
            "kernel_command": kernel_command,
            "precision_mode": precision_mode,
            "network_digest": network_digest,
            "input_domain_digest": input_domain_digest,
            "property_name": property_name,
        }
    )
    reset = _ALLOW_THEOREM_SEAL.set(_THEOREM_SEAL_TOKEN)
    try:
        return TheoremAuditReceipt(
            theorem_ref=theorem_ref,
            status=status,
            axioms_used=axioms_used,
            axioms_clean=axioms_clean,
            kernel_command=kernel_command,
            precision_mode=precision_mode,
            receipt_digest=digest,
            network_digest=network_digest,
            input_domain_digest=input_domain_digest,
            property_name=property_name,
        )
    finally:
        _ALLOW_THEOREM_SEAL.reset(reset)


def _register_lean_source(
    file_path: str | os.PathLike[str],
    declaration_name: str,
    *,
    source_kind: Literal["lean4", "torchlean"],
    toolchain_path: str | os.PathLike[str] | None = None,
    manifest_path: str | os.PathLike[str] | None = None,
    repo_root_id: str = "local",
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> TheoremRef:
    decl = _req_str(declaration_name, "declaration_name")
    root_id = _req_str(repo_root_id, "repo_root_id")

    raw_bytes = _req_bounded_file_bytes(
        file_path,
        what="file_path",
        max_file_bytes=max_file_bytes,
        missing_code="claim.theorem_unresolved",
    )
    try:
        source_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ClaimError(
            f"Lean file is not valid UTF-8: {exc}",
            code="claim.invalid",
        ) from None

    found = _find_lean_declaration_statement(source_text, decl)
    if found is None:
        raise ClaimError(
            f"declaration {decl!r} was not found in {os.fspath(file_path)!r}",
            code="claim.theorem_unresolved",
        )
    resolved_fqn, stmt = found

    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    statement_hash = hashlib.sha256(stmt.encode("utf-8")).hexdigest()

    if toolchain_path is not None:
        tc_bytes = _req_bounded_file_bytes(
            toolchain_path,
            what="toolchain_path",
            max_file_bytes=max_file_bytes,
            missing_code="claim.theorem_unresolved",
        )
        toolchain_hash = hashlib.sha256(tc_bytes).hexdigest()
    else:
        toolchain_hash = _EMPTY_SHA256

    if manifest_path is not None:
        mf_bytes = _req_bounded_file_bytes(
            manifest_path,
            what="manifest_path",
            max_file_bytes=max_file_bytes,
            missing_code="claim.theorem_unresolved",
        )
        manifest_hash = hashlib.sha256(mf_bytes).hexdigest()
    else:
        manifest_hash = _EMPTY_SHA256

    return TheoremRef(
        source_kind=source_kind,
        repo_root_id=root_id,
        file_path=os.fspath(file_path),
        declaration_name=resolved_fqn,
        statement_hash=statement_hash,
        toolchain_hash=toolchain_hash,
        manifest_hash=manifest_hash,
        file_sha256=file_sha256,
    )


def _check_file_staleness(
    receipt: TheoremAuditReceipt,
    current_file_path: str | os.PathLike[str],
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> TheoremLinkStatus:
    if not isinstance(receipt, TheoremAuditReceipt):
        raise ClaimError(
            f"receipt must be TheoremAuditReceipt, got {type(receipt).__name__}",
            code="claim.invalid",
        )
    try:
        raw_bytes = _req_bounded_file_bytes(
            current_file_path,
            what="current_file_path",
            max_file_bytes=max_file_bytes,
            missing_code="claim.theorem_unresolved",
        )
    except ClaimError as exc:
        if exc.code == "claim.theorem_unresolved":
            return TheoremLinkStatus.unresolved
        raise
    current_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if current_sha256 != receipt.theorem_ref.file_sha256:
        return TheoremLinkStatus.stale
    if not receipt.is_sealed:
        return (
            TheoremLinkStatus.registered
            if receipt.status is TheoremLinkStatus.audited
            else receipt.status
        )
    return receipt.status


class LeanTheoremAdapter:
    """Adapter for Lean 4 theorem files: registration, kernel axiom auditing, staleness."""

    @staticmethod
    def check_registered(
        file_path: str | os.PathLike[str],
        declaration_name: str,
        *,
        toolchain_path: str | os.PathLike[str] | None = None,
        manifest_path: str | os.PathLike[str] | None = None,
        repo_root_id: str = "local",
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> TheoremRef:
        """Read ``file_path`` safely and verify ``declaration_name`` exists as a real Lean decl.

        Static registration produces a :class:`TheoremRef` (status ``registered``); it NEVER
        produces an ``audited`` receipt or ``Status.formal`` claim.
        """
        return _register_lean_source(
            file_path,
            declaration_name,
            source_kind="lean4",
            toolchain_path=toolchain_path,
            manifest_path=manifest_path,
            repo_root_id=repo_root_id,
            max_file_bytes=max_file_bytes,
        )

    @staticmethod
    def verify_audit_output(
        theorem_ref: TheoremRef,
        *,
        build_exit_code: int,
        axioms_output: str,
        current_file_sha256: str,
        kernel_command: str = "lake build",
        precision_mode: str | None = None,
    ) -> TheoremAuditReceipt:
        """Verify Lean kernel build exit code, ``#print axioms`` cleanliness, and file freshness.

        Refuses non-zero build exit codes, unparseable or mismatched ``#print axioms`` output,
        ``sorryAx``, and any non-standard axiom outside :data:`ALLOWED_STANDARD_AXIOMS`.
        If ``current_file_sha256 != theorem_ref.file_sha256``, mints a ``stale`` receipt.
        """
        if not isinstance(theorem_ref, TheoremRef):
            raise ClaimError(
                f"theorem_ref must be TheoremRef, got {type(theorem_ref).__name__}",
                code="claim.invalid",
            )
        if theorem_ref.source_kind != "lean4":
            raise ClaimError(
                f"LeanTheoremAdapter requires source_kind='lean4', got {theorem_ref.source_kind!r}",
                code="claim.invalid",
            )
        exit_code = _req_int(build_exit_code, "build_exit_code")
        if exit_code != 0:
            raise ClaimError(
                f"Lean build failed with non-zero exit code {exit_code}",
                code="claim.theorem_build_failed",
            )
        cur_sha = _req_hex64(current_file_sha256, "current_file_sha256")
        cmd = _req_str(kernel_command, "kernel_command")
        if precision_mode is not None:
            _req_str(precision_mode, "precision_mode")

        axioms = _parse_print_axioms(axioms_output, theorem_ref.declaration_name)
        if "sorryAx" in axioms:
            raise ClaimError(
                f"theorem {theorem_ref.declaration_name!r} depends on 'sorryAx' (incomplete proof)",
                code="claim.theorem_unsound_axioms",
            )
        disallowed = sorted(set(axioms) - ALLOWED_STANDARD_AXIOMS)
        if disallowed:
            raise ClaimError(
                f"theorem {theorem_ref.declaration_name!r} depends on non-standard axioms: "
                f"{disallowed!r}",
                code="claim.theorem_unsound_axioms",
            )

        status = (
            TheoremLinkStatus.audited
            if cur_sha == theorem_ref.file_sha256
            else TheoremLinkStatus.stale
        )
        return _mint_receipt(
            theorem_ref=theorem_ref,
            status=status,
            axioms_used=axioms,
            axioms_clean=True,
            kernel_command=cmd,
            precision_mode=precision_mode,
        )

    @staticmethod
    def check_staleness(
        receipt: TheoremAuditReceipt,
        current_file_path: str | os.PathLike[str],
        *,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> TheoremLinkStatus:
        """Re-hash ``current_file_path`` and demote to ``stale``/``unresolved`` if changed."""
        return _check_file_staleness(
            receipt,
            current_file_path,
            max_file_bytes=max_file_bytes,
        )


class TorchLeanAdapter:
    """Adapter for TorchLean finite-precision network-level formal proofs."""

    @staticmethod
    def check_registered(
        file_path: str | os.PathLike[str],
        declaration_name: str,
        *,
        toolchain_path: str | os.PathLike[str] | None = None,
        manifest_path: str | os.PathLike[str] | None = None,
        repo_root_id: str = "local",
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> TheoremRef:
        """Read ``file_path`` safely and register a TorchLean declaration."""
        return _register_lean_source(
            file_path,
            declaration_name,
            source_kind="torchlean",
            toolchain_path=toolchain_path,
            manifest_path=manifest_path,
            repo_root_id=repo_root_id,
            max_file_bytes=max_file_bytes,
        )

    @staticmethod
    def verify_proof(
        theorem_ref: TheoremRef,
        *,
        network_digest: str,
        dtype: str,
        input_domain_digest: str,
        property_name: str,
        build_exit_code: int,
        axioms_output: str,
        current_file_sha256: str | None = None,
        kernel_command: str = "lake build",
    ) -> TheoremAuditReceipt:
        """Verify a TorchLean finite-precision network proof and mint a sealed audit receipt."""
        if not isinstance(theorem_ref, TheoremRef):
            raise ClaimError(
                f"theorem_ref must be TheoremRef, got {type(theorem_ref).__name__}",
                code="claim.invalid",
            )
        if theorem_ref.source_kind != "torchlean":
            raise ClaimError(
                f"TorchLeanAdapter requires source_kind='torchlean', "
                f"got {theorem_ref.source_kind!r}",
                code="claim.invalid",
            )
        net_dig = _req_hex64(network_digest, "network_digest")
        dtype_str = _req_str(dtype, "dtype")
        dom_dig = _req_hex64(input_domain_digest, "input_domain_digest")
        prop_str = _req_str(property_name, "property_name")
        exit_code = _req_int(build_exit_code, "build_exit_code")
        if exit_code != 0:
            raise ClaimError(
                f"TorchLean build failed with non-zero exit code {exit_code}",
                code="claim.theorem_build_failed",
            )
        cmd = _req_str(kernel_command, "kernel_command")
        cur_sha = (
            theorem_ref.file_sha256
            if current_file_sha256 is None
            else _req_hex64(current_file_sha256, "current_file_sha256")
        )

        axioms = _parse_print_axioms(axioms_output, theorem_ref.declaration_name)
        if "sorryAx" in axioms:
            raise ClaimError(
                f"TorchLean theorem {theorem_ref.declaration_name!r} depends on 'sorryAx'",
                code="claim.theorem_unsound_axioms",
            )
        disallowed = sorted(set(axioms) - ALLOWED_STANDARD_AXIOMS)
        if disallowed:
            raise ClaimError(
                f"TorchLean theorem {theorem_ref.declaration_name!r} depends on non-standard "
                f"axioms: {disallowed!r}",
                code="claim.theorem_unsound_axioms",
            )

        status = (
            TheoremLinkStatus.audited
            if cur_sha == theorem_ref.file_sha256
            else TheoremLinkStatus.stale
        )
        return _mint_receipt(
            theorem_ref=theorem_ref,
            status=status,
            axioms_used=axioms,
            axioms_clean=True,
            kernel_command=cmd,
            precision_mode=dtype_str,
            network_digest=net_dig,
            input_domain_digest=dom_dig,
            property_name=prop_str,
        )

    @staticmethod
    def check_staleness(
        receipt: TheoremAuditReceipt,
        current_file_path: str | os.PathLike[str],
        *,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> TheoremLinkStatus:
        """Re-hash ``current_file_path`` and demote to ``stale``/``unresolved`` if changed."""
        return _check_file_staleness(
            receipt,
            current_file_path,
            max_file_bytes=max_file_bytes,
        )


def promote_formal_claim(
    statement: str,
    exactness: Exactness | str,
    receipt: TheoremAuditReceipt,
    *,
    error_bound: float | None = None,
) -> Claim:
    """Promote a verified :class:`TheoremAuditReceipt` into a ``Status.formal`` :class:`Claim`.

    This is the SOLE bridge to ``Claim._from_verified(..., status=Status.formal)``.
    Refuses non-sealed, ``registered``-only, ``stale``, ``unresolved``, tampered, or
    dirty-axiom receipts with :class:`~arah.errors.ClaimError`.
    """
    stmt = _req_str(statement, "statement")
    ex: Exactness = _enum(Exactness, exactness, "exactness")

    bound_val: float | None = None
    if ex is Exactness.approximate:
        if isinstance(error_bound, bool) or not isinstance(error_bound, numbers.Real):
            raise ClaimError(
                f"approximate formal claim requires finite error_bound > 0, got {error_bound!r}",
                code="claim.invalid",
            )
        try:
            fbound = float(error_bound)
        except OverflowError:
            raise ClaimError(
                f"error_bound overflows float64, got {error_bound!r}",
                code="claim.overflow",
            ) from None
        if not math.isfinite(fbound) or fbound <= 0.0:
            raise ClaimError(
                f"approximate formal claim requires finite error_bound > 0, got {error_bound!r}",
                code="claim.invalid",
            )
        bound_val = fbound + 0.0
    elif error_bound is not None:
        raise ClaimError(
            f"error_bound is only allowed for approximate claims, got {error_bound!r}",
            code="claim.invalid",
        )

    if not isinstance(receipt, TheoremAuditReceipt):
        raise ClaimError(
            f"receipt must be TheoremAuditReceipt, got {type(receipt).__name__}",
            code="claim.theorem_unsealed",
        )
    if receipt._seal is not _THEOREM_SEAL_TOKEN:
        raise ClaimError(
            "cannot promote an unsealed or deserialized TheoremAuditReceipt to Status.formal",
            code="claim.theorem_unsealed",
        )
    try:
        computed_digest = receipt._compute_digest()
    except Exception:
        raise ClaimError(
            "TheoremAuditReceipt payload is corrupted (tampered receipt)",
            code="claim.theorem_tampered",
        ) from None
    if receipt.receipt_digest != computed_digest:
        raise ClaimError(
            "TheoremAuditReceipt receipt_digest mismatch (tampered receipt)",
            code="claim.theorem_tampered",
        )
    if not receipt.is_sealed:
        raise ClaimError(
            "cannot promote an unsealed or deserialized TheoremAuditReceipt to Status.formal",
            code="claim.theorem_unsealed",
        )
    if receipt.status is TheoremLinkStatus.stale:
        raise ClaimError(
            f"cannot promote stale theorem receipt for {receipt.theorem_ref.declaration_name!r}",
            code="claim.theorem_stale",
        )
    if receipt.status is not TheoremLinkStatus.audited:
        raise ClaimError(
            f"cannot promote theorem receipt with status {receipt.status.value!r} to Status.formal",
            code="claim.theorem_not_audited",
        )
    if (
        not receipt.axioms_clean
        or "sorryAx" in receipt.axioms_used
        or not (set(receipt.axioms_used) <= ALLOWED_STANDARD_AXIOMS)
    ):
        raise ClaimError(
            f"theorem receipt for {receipt.theorem_ref.declaration_name!r} has unsound axioms",
            code="claim.theorem_unsound_axioms",
        )

    evidence_entry: dict[str, Any] = {
        "kind": "theorem_audit_receipt",
        "source_kind": receipt.theorem_ref.source_kind,
        "repo_root_id": receipt.theorem_ref.repo_root_id,
        "file_path": receipt.theorem_ref.file_path,
        "declaration_name": receipt.theorem_ref.declaration_name,
        "statement_hash": receipt.theorem_ref.statement_hash,
        "toolchain_hash": receipt.theorem_ref.toolchain_hash,
        "manifest_hash": receipt.theorem_ref.manifest_hash,
        "file_sha256": receipt.theorem_ref.file_sha256,
        "axioms_used": list(receipt.axioms_used),
        "kernel_command": receipt.kernel_command,
        "precision_mode": receipt.precision_mode,
        "receipt_digest": receipt.receipt_digest,
    }
    if receipt.network_digest is not None:
        evidence_entry["network_digest"] = receipt.network_digest
    if receipt.input_domain_digest is not None:
        evidence_entry["input_domain_digest"] = receipt.input_domain_digest
    if receipt.property_name is not None:
        evidence_entry["property_name"] = receipt.property_name

    return Claim._from_verified(
        stmt,
        ex,
        Status.formal,
        evidence=[evidence_entry],
        error_bound=bound_val,
        token=_VERIFIER_TOKEN,
    )
