"""Provenance vocabulary shared by records and overlays: :class:`Basis` and its validators.

Every written value (a whole weight, or one overlay edit) says why it has the values it
has: a :class:`Basis`, with a ``citation`` for a published constant or a ``derivation`` for
a derived value, and optional :class:`~arah.claims.Claim` objects. The helpers here
validate that triple, claim sequences and free-text fields, raising
:class:`~arah.errors.AuthoringError` with an actionable message.
"""

from __future__ import annotations

import enum
from collections.abc import Sequence

from arah.claims import Claim
from arah.errors import AuthoringError

__all__ = ["Basis", "check_basis", "check_claims", "check_text", "text_problem"]


class Basis(enum.StrEnum):
    """Why a written weight (or overlay) has the values it has.

    * ``published_constant``: a value taken from a source; needs ``citation=``;
    * ``derived``: follows from other weights, claims or math; needs ``derivation=``;
    * ``author_choice``: the author picked it (the honest default); takes neither.
    """

    published_constant = "published_constant"
    derived = "derived"
    author_choice = "author_choice"


def text_problem(value: object) -> str | None:
    """Why ``value`` is not acceptable free text (a string with a non-blank character, valid
    as UTF-8), as a message fragment, or None if it is."""
    if not isinstance(value, str):
        return f"must be a non-empty string, got {type(value).__name__}"
    if not value.strip():
        return (
            "must not be empty or whitespace: every written weight and edit records why it "
            "was made and who made it"
        )
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return "contains a lone surrogate; it must be valid UTF-8"
    return None


def check_text(value: object, what: str) -> str:
    """``value`` if it is acceptable free text (:func:`text_problem`), else raise
    :class:`~arah.errors.AuthoringError` naming ``what``. The text is kept verbatim."""
    problem = text_problem(value)
    if problem is not None:
        raise AuthoringError(f"{what} {problem}")
    return str(value)


def check_basis(
    basis: object, citation: object, derivation: object, *, where: str = ""
) -> tuple[Basis, str | None, str | None]:
    """Validate and coerce a basis with its citation/derivation; raise ``AuthoringError``.

    ``where`` (for example ``"overlay 3: "``) prefixes every message.
    """
    if isinstance(basis, Basis):
        b = basis
    elif type(basis) is str and basis in Basis.__members__:
        b = Basis(basis)
    else:
        raise AuthoringError(
            f"{where}basis must be one of {[m.value for m in Basis]}, got {basis!r}; weights "
            "that were fitted to data are not written weights"
        )
    if b is Basis.published_constant:
        if derivation is not None:
            raise AuthoringError(
                f"{where}basis published_constant takes citation= only; drop derivation= or "
                "use basis=Basis.derived"
            )
        what = f"{where}citation (required for basis published_constant)"
        return b, check_text(citation, what), None
    if b is Basis.derived:
        if citation is not None:
            raise AuthoringError(
                f"{where}basis derived takes derivation= only; drop citation= or use "
                "basis=Basis.published_constant"
            )
        return b, None, check_text(derivation, f"{where}derivation (required for basis derived)")
    if citation is not None or derivation is not None:
        raise AuthoringError(
            f"{where}basis author_choice takes neither citation= nor derivation=; pass "
            "basis=Basis.published_constant with a citation, or basis=Basis.derived with a "
            "derivation"
        )
    return b, None, None


def check_claims(claims: object, *, where: str = "") -> tuple[Claim, ...]:
    """A tuple of the :class:`~arah.claims.Claim` objects in the sequence ``claims``."""
    if isinstance(claims, str | bytes) or not isinstance(claims, Sequence):
        raise AuthoringError(
            f"{where}claims must be a sequence of Claim, got {type(claims).__name__}"
        )
    out = tuple(claims)
    for i, c in enumerate(out):
        if not isinstance(c, Claim):
            raise AuthoringError(
                f"{where}claims[{i}] must be a Claim (use arah.claims.exact/approximate/...), "
                f"got {type(c).__name__}"
            )
    return out
