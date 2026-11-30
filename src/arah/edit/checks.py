"""What a commit is checked with besides audit and drift: claim verifiers and commit limits.

A transaction (:mod:`arah.edit.transaction`) runs every :class:`ClaimVerifier` it was given
on the records the edit changed, after the audit, drift and out-of-band checks and before
the :class:`CommitLimits`. A verifier sees a :class:`VerifyContext` (the model, the changed
records and the records they replace) and returns a :class:`VerifierResult`; ``fail``
refuses the commit (code ``edit.claims``) with the verifier's findings, and every outcome is
recorded in the commit's :class:`~arah.store.CheckResults`.

:data:`structural_claims` is the default verifier: it checks what can be checked without
running the model (claims survive serialisation, and no claim is silently dropped). Later
phases add verifiers that sample or prove claims; they implement the same protocol.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

from torch import nn

from arah.claims import Claim, Status
from arah.errors import ArahError, TransactionError
from arah.module import WeightRecord
from arah.store.objects import OBJECT_MAX_BYTES

__all__ = [
    "ClaimVerifier",
    "CommitLimits",
    "VerifierResult",
    "VerifyContext",
    "all_claims",
    "dropped_claims",
    "structural_claims",
]

_STATUSES = ("pass", "fail", "skipped")
_VERIFIED = (Status.checked, Status.formal)


def _invalid(message: str, path: str | None = None) -> TransactionError:
    return TransactionError(message, code="edit.invalid", path=path)


@dataclass(frozen=True)
class VerifyContext:
    """What a verifier sees.

    * ``model``: the model with the edit applied (read it; never write it);
    * ``changed``: ``{name: new record}`` for every tensor the edit writes, ``None`` for a
      deleted one (names as staged);
    * ``previous``: ``{name: record before the edit}`` for the same names, ``None`` when the
      tensor had no record (a first authoring).
    * ``withdrawn``: ``{name: reason}`` for each delete staged with
      ``tx.delete(name, withdraw=reason)`` (its claims go with it, withdrawn).
    """

    model: nn.Module
    changed: Mapping[str, WeightRecord | None]
    previous: Mapping[str, WeightRecord | None]
    withdrawn: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class VerifierResult:
    """A verifier's verdict: ``status`` (``pass``, ``fail`` or ``skipped``) and its
    ``findings`` (free text, in the order found; a list is accepted and kept as a tuple).
    Invalid fields raise :class:`~arah.errors.TransactionError` (``edit.invalid``)."""

    status: Literal["pass", "fail", "skipped"]
    findings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.status, str) or self.status not in _STATUSES:
            raise _invalid(f"VerifierResult.status must be one of {_STATUSES}, got {self.status!r}")
        findings = self.findings
        if isinstance(findings, str | bytes) or not isinstance(findings, tuple | list):
            raise _invalid(
                f"VerifierResult.findings must be a tuple of strings, got {type(findings).__name__}"
            )
        for f in findings:
            if not isinstance(f, str) or not f.strip():
                raise _invalid(f"VerifierResult.findings must hold non-empty strings, got {f!r}")
        object.__setattr__(self, "findings", tuple(findings))


@runtime_checkable
class ClaimVerifier(Protocol):
    """A commit check on claims: ``name`` and ``version`` (recorded with its outcome) and
    ``__call__(ctx) -> VerifierResult``.

    A verifier may also set ``kind`` (how strong the check is: ``structural``,
    ``sampled``, ``exhaustive``, ``bound_verified`` or ``model_checked``); without it the
    outcome is recorded as ``structural``. A verifier must not change the model. An
    exception it raises refuses the commit (the model is rolled back) and propagates.
    """

    @property
    def name(self) -> str:
        """The verifier's name (unique within one commit)."""
        ...

    @property
    def version(self) -> str:
        """The verifier's version."""
        ...

    def __call__(self, ctx: VerifyContext) -> VerifierResult:
        """Check ``ctx`` and return the verdict."""
        ...


# --------------------------------------------------------------------------- structural


def _round_trip_problem(c: Claim) -> str | None:
    """Why ``c`` does not survive ``Claim.from_json(c.to_json())``, or None.

    A ``checked`` or ``formal`` claim is never trusted on load: it reads back as
    ``heuristic`` with its evidence kept under ``"unverified_since_load"``, so it is compared
    at that level."""
    try:
        back = Claim.from_json(c.to_json())
    except ArahError as e:
        return f"does not read back from its JSON: {e}"
    if c.status in _VERIFIED:
        wrapped = (
            {"unverified_since_load": {"status": c.status.value, "evidence": [*c.evidence]}},
        )
        same = (
            back.statement == c.statement
            and back.exactness == c.exactness
            and back.error_bound == c.error_bound
            and back.status is Status.heuristic
            and back.evidence == wrapped
        )
    else:
        same = back == c
    return None if same else "reads back from its JSON as a different claim"


def all_claims(rec: WeightRecord) -> list[tuple[str, Claim]]:
    """Every claim of ``rec`` with where it sits: ``""`` for the record's own claims,
    ``" (overlay i)"`` for overlay ``i``'s."""
    out = [("", c) for c in rec.claims]
    for i, o in enumerate(rec.recipe.overlays):
        out.extend((f" (overlay {i})", c) for c in o.claims)
    return out


def _carried(c: Claim, new: list[Claim]) -> bool:
    """Whether the new claims keep ``c``: unchanged, or withdrawn from it (with a reason)."""
    for n in new:
        if n == c:
            return True
        if (
            n.is_withdrawn
            and n.withdrawn_reason is not None
            and n == c.withdraw(n.withdrawn_reason)
        ):
            return True
    return False


def dropped_claims(
    name: str,
    prev: WeightRecord | None,
    new: WeightRecord | None,
    withdraw: str | None = None,
) -> list[str]:
    """What an edit from ``prev`` to ``new`` drops without saying so (empty when nothing).

    Every claim of ``prev`` that is not withdrawn, on the record or on any of its overlays,
    must still be in ``new`` (on the record or any overlay, unchanged) or be there withdrawn
    (``claim.withdraw(reason)``). This covers a ``replace`` or re-declaration that drops an
    overlay with its claims. A delete (``new`` is None) drops every claim, so it needs the
    reason ``withdraw`` (``tx.delete(name, withdraw=reason)``) when ``prev`` has a claim that
    is not withdrawn. The transaction runs this for every changed tensor whatever its
    verifiers (code ``edit.claims``).
    """
    if prev is None:
        return []
    live = [(where, c) for where, c in all_claims(prev) if not c.is_withdrawn]
    if not live:
        return []
    if new is None:
        if withdraw is not None:
            return []
        shown = "; ".join(f"{c.summary()!r}{where}" for where, c in live[:5])
        return [
            f"{name}: deleting it drops {len(live)} claim(s) that are not withdrawn ({shown}); "
            "pass tx.delete(name, withdraw=reason)"
        ]
    kept = [c for _, c in all_claims(new)]
    return [
        f"{name}: the previous record's claim {c.summary()!r}{where} is dropped; carry it in "
        "claims= or pass claim.withdraw(reason)" + (" (or keep its overlay)" if where else "")
        for where, c in live
        if not _carried(c, kept)
    ]


class _StructuralClaims:
    """The default verifier (see :data:`structural_claims`)."""

    name = "structural_claims"
    version = "2"
    kind = "structural"

    def __call__(self, ctx: VerifyContext) -> VerifierResult:
        findings: list[str] = []
        notes: list[str] = []
        for name in sorted(ctx.changed):
            rec = ctx.changed[name]
            prev = ctx.previous.get(name)
            reason = ctx.withdrawn.get(name)
            findings.extend(dropped_claims(name, prev, rec, reason))
            if rec is None:
                if prev is not None and reason is not None:
                    n = sum(1 for _, c in all_claims(prev) if not c.is_withdrawn)
                    if n:
                        notes.append(f"{name}: deleted, withdrawing {n} claim(s): {reason}")
                continue
            for where, c in all_claims(rec):
                problem = _round_trip_problem(c)
                if problem is not None:
                    findings.append(f"{name}{where}: claim {c.summary()!r} {problem}")
        if findings:
            return VerifierResult("fail", tuple(findings))
        return VerifierResult("pass", tuple(notes))

    def __repr__(self) -> str:
        return "arah.edit.checks.structural_claims"


structural_claims: ClaimVerifier = _StructuralClaims()
"""The default :class:`ClaimVerifier`, ``structural`` in kind. It fails when

* a claim of a changed record, or of one of its overlays, does not read back equal from its
  JSON (``Claim.from_json(c.to_json()) == c``; ``checked`` and ``formal`` claims are
  compared at the ``heuristic`` level they load as);
* a claim is dropped without being withdrawn (:func:`dropped_claims`; the transaction also
  enforces this itself, before any verifier).

On a pass its findings list each delete that withdrew claims, with the reason, so the
commit records why they went.
"""


# --------------------------------------------------------------------------- limits


def _opt_limit(v: object, where: str, lo: int) -> int | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise _invalid(f"CommitLimits.{where} must be an int >= {lo} or None, got {v!r}", where)
    return int(v)


@dataclass(frozen=True)
class CommitLimits:
    """Bounds one commit must stay within (checked after the verifiers, code
    ``edit.limits``):

    * ``max_json_object_bytes``: the largest new JSON object (record, tree, changes part or
      commit), in canonical bytes; at most and by default the store's own cap,
      :data:`~arah.store.OBJECT_MAX_BYTES`;
    * ``max_new_blob_bytes``: the total size of the tensor blobs the commit adds to the
      store (pinned values and imported tensors not already stored); None: no bound;
    * ``max_changed_tensors``: the most tensors the commit may add, change or delete;
      None: no bound.
    """

    max_json_object_bytes: int = OBJECT_MAX_BYTES
    max_new_blob_bytes: int | None = None
    max_changed_tensors: int | None = None

    def __post_init__(self) -> None:
        cap = OBJECT_MAX_BYTES
        v = self.max_json_object_bytes
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= cap:
            raise _invalid(
                f"CommitLimits.max_json_object_bytes must be an int in [1, {cap}], got {v!r}",
                "max_json_object_bytes",
            )
        object.__setattr__(self, "max_json_object_bytes", int(v))
        for name in ("max_new_blob_bytes", "max_changed_tensors"):
            object.__setattr__(self, name, _opt_limit(getattr(self, name), name, 0))
