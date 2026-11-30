"""Claims: statements about what a written weight computes, with a status ladder.

The ladder is ``speculative -> heuristic -> checked -> formal`` plus the terminal
``withdrawn``. Only evidence that the tool itself verifies may raise a claim to ``checked``
or ``formal``; an author asserting it is not enough. Therefore:

* the public constructors (:func:`speculative`, :func:`exact`, :func:`approximate`,
  :func:`empirical`) never produce ``checked`` or ``formal``;
* building a :class:`Claim` directly (or via :func:`dataclasses.replace`) with those
  statuses raises :class:`~arah.errors.ClaimError`;
* the only way in is :meth:`Claim._from_verified`, which needs the module-private
  ``_VERIFIER_TOKEN`` reserved for verifiers (later phases);
* :meth:`Claim.from_json` never trusts a stored ``checked``/``formal`` status: it loads as
  ``heuristic`` and keeps the stored evidence under ``"unverified_since_load"``.

Withdrawal is a demotion and always allowed (once). The status a claim had is kept in
``withdrawn_from`` so history stays traceable.

JSON form (exact key set): ``statement``, ``exactness``, ``status``, ``error_bound``
(float or null), ``evidence`` (list of objects), ``withdrawn_reason`` (str or null),
``withdrawn_from`` (status name or null).
"""

import contextvars
import dataclasses
import enum
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from arah._canonical import canonical_dumps, canonical_loads
from arah.errors import ArahError, ClaimError


class Status(enum.StrEnum):
    """Position on the status ladder."""

    speculative = "speculative"
    heuristic = "heuristic"
    checked = "checked"
    formal = "formal"
    withdrawn = "withdrawn"


class Exactness(enum.StrEnum):
    """How tightly a claim says the weight matches its idealization."""

    exact = "exact"
    approximate = "approximate"
    empirical = "empirical"


_VERIFIED = frozenset({Status.checked, Status.formal})
_VERIFIER_TOKEN = object()
_ALLOW_VERIFIED: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "arah_claim_allow_verified", default=None
)
_KEYS = frozenset(
    {
        "statement",
        "exactness",
        "status",
        "error_bound",
        "evidence",
        "withdrawn_reason",
        "withdrawn_from",
    }
)


def _enum(cls: type[Any], value: object, what: str) -> Any:
    if isinstance(value, cls):
        return value
    if isinstance(value, str):
        try:
            return cls(value)
        except ValueError:
            pass
    raise ClaimError(f"{what} must be one of {[m.value for m in cls]}, got {value!r}")


def _encode_evidence(evidence: object) -> str:
    if isinstance(evidence, str | bytes) or not isinstance(evidence, Sequence):
        raise ClaimError(f"evidence must be a sequence of dicts, got {type(evidence).__name__}")
    for e in evidence:
        if not isinstance(e, Mapping):
            raise ClaimError(f"each evidence entry must be a dict, got {type(e).__name__}")
    try:
        return canonical_dumps([dict(e) for e in evidence])
    except ArahError as e:
        raise ClaimError(f"evidence is not canonical-JSON representable: {e}") from None


def _decode_evidence(text: str) -> tuple[dict[str, Any], ...]:
    return tuple(canonical_loads(text))


@dataclass(frozen=True)
class Claim:
    """A statement about a weight, its exactness, and its (non-self-promotable) status.

    ``evidence_json`` is the canonical JSON of the evidence list; read it via
    :attr:`evidence`, which returns fresh copies so stored evidence cannot be mutated.

    Persistence uses :meth:`to_json` / :meth:`from_json`. ``copy``, ``deepcopy`` and pickle
    round-trips of a legitimately verified claim preserve its status (they bypass
    ``__post_init__``); unpickling untrusted bytes is outside the trust model.

    ``withdrawn_from`` on a loaded withdrawn claim is history only, never a trusted status.
    """

    statement: str
    exactness: Exactness
    status: Status
    error_bound: float | None
    evidence_json: str = "[]"
    withdrawn_reason: str | None = None
    withdrawn_from: Status | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.statement, str) or not self.statement.strip():
            raise ClaimError("claim statement must be a non-empty string (not only whitespace)")
        set_ = object.__setattr__
        set_(self, "exactness", _enum(Exactness, self.exactness, "claim exactness"))
        set_(self, "status", _enum(Status, self.status, "claim status"))
        if self.status in _VERIFIED and _ALLOW_VERIFIED.get() is not _VERIFIER_TOKEN:
            raise ClaimError(
                f"a claim cannot be constructed with status {self.status.value!r}; only the "
                "tool's own verifiers can raise status (author-asserted status is not trusted)"
            )
        self._check_bound()
        if not isinstance(self.evidence_json, str):
            raise ClaimError("evidence_json must be a str")
        try:
            parsed = canonical_loads(self.evidence_json)
        except ArahError as e:
            raise ClaimError(f"evidence_json is not canonical JSON: {e}") from None
        if not isinstance(parsed, list) or not all(isinstance(e, dict) for e in parsed):
            raise ClaimError("evidence_json must encode a list of objects")
        self._check_withdrawal()

    def _check_bound(self) -> None:
        b = self.error_bound
        if self.exactness is Exactness.approximate:
            if (
                isinstance(b, bool)
                or not isinstance(b, numbers.Real)
                or not math.isfinite(b)
                or b <= 0
            ):
                raise ClaimError(
                    f"an approximate claim needs error_bound a finite number > 0, got {b!r}"
                )
            object.__setattr__(self, "error_bound", float(b))
        elif b is not None:
            raise ClaimError(
                f"error_bound is only allowed for approximate claims, got {b!r} "
                f"for {self.exactness.value}"
            )

    def _check_withdrawal(self) -> None:
        if self.status is Status.withdrawn:
            if not isinstance(self.withdrawn_reason, str) or not self.withdrawn_reason.strip():
                raise ClaimError("a withdrawn claim needs a non-empty withdrawn_reason")
            wf = self.withdrawn_from
            if wf is None:
                raise ClaimError("a withdrawn claim needs withdrawn_from (its prior status)")
            wf = _enum(Status, wf, "withdrawn_from")
            if wf is Status.withdrawn:
                raise ClaimError("withdrawn_from cannot be 'withdrawn'")
            object.__setattr__(self, "withdrawn_from", wf)
        elif self.withdrawn_reason is not None or self.withdrawn_from is not None:
            raise ClaimError("withdrawn_reason/withdrawn_from are only allowed on withdrawn claims")

    @property
    def evidence(self) -> tuple[dict[str, Any], ...]:
        """The evidence entries (a fresh copy on every access)."""
        return _decode_evidence(self.evidence_json)

    @property
    def is_withdrawn(self) -> bool:
        """Whether this claim has been withdrawn."""
        return self.status is Status.withdrawn

    def summary(self) -> str:
        """One-line audit form, e.g. ``[heuristic/exact] statement``."""
        return f"[{self.status.value}/{self.exactness.value}] {self.statement}"

    def withdraw(self, reason: str) -> "Claim":
        """Return this claim withdrawn (terminal). Allowed from any non-withdrawn status."""
        if self.is_withdrawn:
            raise ClaimError("claim is already withdrawn; withdrawal is terminal")
        return dataclasses.replace(
            self, status=Status.withdrawn, withdrawn_reason=reason, withdrawn_from=self.status
        )

    @classmethod
    def _from_verified(
        cls,
        statement: str,
        exactness: Exactness,
        status: Status,
        evidence: Sequence[Mapping[str, Any]],
        error_bound: float | None,
        token: object,
    ) -> "Claim":
        """Build a checked/formal claim. Reserved for verifiers holding the module token."""
        if token is not _VERIFIER_TOKEN:
            raise ClaimError("_from_verified requires the verifier token; status is not assertable")
        if status not in _VERIFIED:
            raise ClaimError(f"_from_verified only builds checked or formal claims, got {status!r}")
        if not evidence:
            raise ClaimError("a verified claim needs non-empty evidence")
        ev = _encode_evidence(evidence)
        reset = _ALLOW_VERIFIED.set(_VERIFIER_TOKEN)
        try:
            return cls(statement, exactness, status, error_bound, ev)
        finally:
            _ALLOW_VERIFIED.reset(reset)

    def to_json(self) -> dict[str, Any]:
        """Serialize to the exact key set documented in the module docstring."""
        return {
            "statement": self.statement,
            "exactness": self.exactness.value,
            "status": self.status.value,
            "error_bound": self.error_bound,
            "evidence": list(self.evidence),
            "withdrawn_reason": self.withdrawn_reason,
            "withdrawn_from": None if self.withdrawn_from is None else self.withdrawn_from.value,
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "Claim":
        """Strictly load a claim. ``checked``/``formal`` load as unverified ``heuristic``."""
        if not isinstance(d, dict):
            raise ClaimError(f"claim JSON must be an object, got {type(d).__name__}")
        if set(d) != _KEYS:
            raise ClaimError(
                f"claim JSON keys must be exactly {sorted(_KEYS)}; "
                f"missing {sorted(_KEYS - set(d))}, extra {sorted(set(d) - _KEYS)}"
            )
        for key in ("statement", "exactness", "status"):
            if not isinstance(d[key], str):
                raise ClaimError(f"claim {key} must be a str, got {type(d[key]).__name__}")
        bound = d["error_bound"]
        if bound is not None and (type(bound) is not float):
            raise ClaimError(f"claim error_bound must be a float or null, got {bound!r}")
        ev = d["evidence"]
        if not isinstance(ev, list):
            raise ClaimError(f"claim evidence must be a list, got {type(ev).__name__}")
        for key in ("withdrawn_reason", "withdrawn_from"):
            if d[key] is not None and not isinstance(d[key], str):
                raise ClaimError(f"claim {key} must be a str or null")
        status = _enum(Status, d["status"], "claim status")
        wfrom = (
            None
            if d["withdrawn_from"] is None
            else _enum(Status, d["withdrawn_from"], "withdrawn_from")
        )
        evidence_json = _encode_evidence(ev)
        if status in _VERIFIED:
            evidence_json = _encode_evidence(
                [{"unverified_since_load": {"status": status.value, "evidence": ev}}]
            )
            status = Status.heuristic
        return cls(
            d["statement"],
            d["exactness"],
            status,
            bound,
            evidence_json,
            d["withdrawn_reason"],
            wfrom,
        )


def speculative(
    statement: str,
    exactness: Exactness | str,
    evidence: Sequence[Mapping[str, Any]] = (),
    *,
    error_bound: float | None = None,
) -> Claim:
    """A speculative claim: stated, with no support yet.

    An ``approximate`` one needs ``error_bound`` (a finite number > 0), like
    :func:`approximate`; the other exactness kinds take none.
    """
    return Claim(
        statement,
        exactness,  # type: ignore[arg-type]  # coerced and validated by Claim
        Status.speculative,
        error_bound,
        _encode_evidence(evidence),
    )


def exact(statement: str, evidence: Sequence[Mapping[str, Any]] = ()) -> Claim:
    """An exact claim, starting as ``heuristic``."""
    return Claim(statement, Exactness.exact, Status.heuristic, None, _encode_evidence(evidence))


def approximate(statement: str, bound: float, evidence: Sequence[Mapping[str, Any]] = ()) -> Claim:
    """An approximate claim with a required finite ``bound`` > 0, starting as ``heuristic``."""
    return Claim(
        statement, Exactness.approximate, Status.heuristic, bound, _encode_evidence(evidence)
    )


def empirical(statement: str, evidence: Sequence[Mapping[str, Any]] = ()) -> Claim:
    """An empirical claim (observed, not derived), starting as ``heuristic``."""
    return Claim(statement, Exactness.empirical, Status.heuristic, None, _encode_evidence(evidence))
