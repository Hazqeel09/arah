import dataclasses
import math
import threading

import pytest

from arah import claims
from arah.claims import Claim, Exactness, Status
from arah.errors import ArahError, ClaimError


def test_cannot_construct_checked() -> None:
    for st in (Status.checked, Status.formal):
        with pytest.raises(ClaimError):
            Claim("x", Exactness.exact, st, None, evidence_json='[{"a":1}]')
    with pytest.raises(ClaimError):
        Claim("x", "exact", "checked", None)  # type: ignore[arg-type]


def test_replace_cannot_promote() -> None:
    c = claims.exact("x")
    with pytest.raises(ClaimError):
        dataclasses.replace(c, status=Status.checked)
    with pytest.raises(ClaimError):
        dataclasses.replace(c, status=Status.formal)


def test_from_verified_requires_token_and_evidence() -> None:
    ev = ({"proof": "p"},)
    with pytest.raises(ClaimError):
        Claim._from_verified("x", Exactness.exact, Status.checked, ev, None, object())
    tok = claims._VERIFIER_TOKEN
    with pytest.raises(ClaimError):
        Claim._from_verified("x", Exactness.exact, Status.checked, (), None, tok)
    with pytest.raises(ClaimError):
        Claim._from_verified("x", Exactness.exact, Status.heuristic, ev, None, tok)
    c = Claim._from_verified("x", Exactness.exact, Status.checked, ev, None, tok)
    assert c.status is Status.checked
    assert c.evidence == ({"proof": "p"},)
    # the allowance does not leak out of _from_verified
    with pytest.raises(ClaimError):
        Claim("x", Exactness.exact, Status.checked, None, evidence_json='[{"a":1}]')


def test_verified_allowance_is_thread_local() -> None:
    errors: list[BaseException] = []
    stop = threading.Event()

    def attacker() -> None:
        while not stop.is_set():
            try:
                Claim("x", Exactness.exact, Status.checked, None, evidence_json='[{"a":1}]')
            except ClaimError:
                continue
            errors.append(AssertionError("forged a checked claim"))
            return

    t = threading.Thread(target=attacker)
    t.start()
    try:
        for _ in range(2000):
            claims.Claim._from_verified(
                "x", Exactness.exact, Status.checked, ({"a": 1},), None, claims._VERIFIER_TOKEN
            )
    finally:
        stop.set()
        t.join()
    assert not errors


def test_loaded_checked_is_downgraded() -> None:
    d = {
        "statement": "s",
        "exactness": "exact",
        "status": "checked",
        "error_bound": None,
        "evidence": [{"proof": "p", "n": 1}],
        "withdrawn_reason": None,
        "withdrawn_from": None,
    }
    c = Claim.from_json(d)
    assert c.status is Status.heuristic
    assert c.evidence == (
        {"unverified_since_load": {"status": "checked", "evidence": [{"proof": "p", "n": 1}]}},
    )
    f = Claim.from_json({**d, "status": "formal"})
    assert f.status is Status.heuristic
    assert f.evidence[0]["unverified_since_load"]["status"] == "formal"


def test_loaded_withdrawn_stays_withdrawn() -> None:
    c = claims.exact("s").withdraw("wrong")
    assert Claim.from_json(c.to_json()) == c


def test_approximate_requires_positive_finite_bound() -> None:
    for bad in (0.0, -1.0, math.inf, math.nan, True, "1"):
        with pytest.raises(ClaimError):
            claims.approximate("s", bad)  # type: ignore[arg-type]
    assert claims.approximate("s", 1e-9).error_bound == 1e-9
    with pytest.raises(ClaimError):
        Claim("s", Exactness.approximate, Status.heuristic, None)
    with pytest.raises(ClaimError):
        Claim("s", Exactness.exact, Status.heuristic, 0.5)
    with pytest.raises(ClaimError):
        claims.empirical("s").__class__("s", "empirical", "heuristic", 1.0)


def test_withdraw_requires_reason_and_is_terminal() -> None:
    c = claims.exact("s")
    with pytest.raises(ClaimError):
        c.withdraw("")
    with pytest.raises(ClaimError):
        c.withdraw("   ")
    w = c.withdraw("found a counterexample")
    assert w.is_withdrawn
    assert w.status is Status.withdrawn
    assert w.withdrawn_reason == "found a counterexample"
    assert w.withdrawn_from is Status.heuristic
    assert not c.is_withdrawn
    with pytest.raises(ClaimError):
        w.withdraw("again")


def test_withdraw_from_checked_records_origin() -> None:
    c = Claim._from_verified(
        "s", Exactness.exact, Status.formal, ({"p": 1},), None, claims._VERIFIER_TOKEN
    )
    w = c.withdraw("retracted")
    assert w.withdrawn_from is Status.formal
    assert w.evidence == c.evidence


def test_withdrawn_fields_consistency() -> None:
    with pytest.raises(ClaimError):
        Claim("s", Exactness.exact, Status.withdrawn, None)
    with pytest.raises(ClaimError):
        Claim("s", Exactness.exact, Status.heuristic, None, withdrawn_reason="r")
    with pytest.raises(ClaimError):
        Claim("s", Exactness.exact, Status.heuristic, None, withdrawn_from=Status.heuristic)
    with pytest.raises(ClaimError):
        Claim(
            "s", Exactness.exact, Status.withdrawn, None,
            withdrawn_reason="r", withdrawn_from=Status.withdrawn,
        )  # fmt: skip


def test_json_roundtrip() -> None:
    cs = [
        claims.speculative("a", Exactness.empirical),
        claims.exact(" padded "),
        claims.approximate("b", 0.1, evidence=[{"x": 0.5, "y": [1, "z"]}]),
        claims.empirical("c"),
        claims.exact("d").withdraw("r"),
    ]
    for c in cs:
        j = c.to_json()
        assert set(j) == {
            "statement", "exactness", "status", "error_bound",
            "evidence", "withdrawn_reason", "withdrawn_from",
        }  # fmt: skip
        assert Claim.from_json(j) == c
    assert claims.exact(" padded ").statement == " padded "
    assert cs[2].to_json()["error_bound"] == 0.1


def test_constructor_statuses() -> None:
    assert claims.speculative("s", "exact").status is Status.speculative
    assert claims.exact("s").status is Status.heuristic
    assert claims.approximate("s", 1.0).status is Status.heuristic
    assert claims.empirical("s").status is Status.heuristic
    assert claims.empirical("s").exactness is Exactness.empirical


def test_empty_statement_raises() -> None:
    for bad in ("", "  \n\t"):
        with pytest.raises(ClaimError):
            claims.exact(bad)
    with pytest.raises(ClaimError):
        claims.exact(3)  # type: ignore[arg-type]


def test_evidence_is_immutable() -> None:
    src = {"k": [1, 2]}
    c = claims.exact("s", evidence=[src])
    src["k"].append(3)
    assert c.evidence == ({"k": [1, 2]},)
    c.evidence[0]["k"].append(9)
    assert c.evidence == ({"k": [1, 2]},)
    with pytest.raises(ClaimError):
        claims.exact("s", evidence=[{"k": object()}])
    with pytest.raises(ClaimError):
        claims.exact("s", evidence=["notadict"])  # type: ignore[list-item]
    with pytest.raises(ClaimError):
        claims.exact("s", evidence=[{1: 2}])  # type: ignore[list-item]


def test_summary() -> None:
    assert claims.exact("it is x").summary() == "[heuristic/exact] it is x"
    assert claims.exact("it").withdraw("r").summary() == "[withdrawn/exact] it"


def test_from_json_strict() -> None:
    good = claims.approximate("s", 0.5).to_json()
    bad_cases = [
        {k: v for k, v in good.items() if k != "evidence"},
        {**good, "extra": 1},
        {**good, "status": "bogus"},
        {**good, "exactness": 3},
        {**good, "statement": 3},
        {**good, "error_bound": 1},
        {**good, "error_bound": True},
        {**good, "error_bound": "0.5"},
        {**good, "evidence": ({"a": 1},)},
        {**good, "evidence": [3]},
        {**good, "withdrawn_reason": 3},
        {**good, "withdrawn_from": "bogus"},
        {**good, "withdrawn_from": "heuristic"},
        {**good, "error_bound": math.nan},
        [],
        "x",
    ]
    for bad in bad_cases:
        with pytest.raises(ClaimError):
            Claim.from_json(bad)  # type: ignore[arg-type]
    assert issubclass(ClaimError, ArahError)


def test_contextvar_flag_cannot_forge_checked() -> None:
    reset = claims._ALLOW_VERIFIED.set(True)  # type: ignore[arg-type]
    try:
        with pytest.raises(ClaimError):
            Claim("x", Exactness.exact, Status.checked, None, evidence_json='[{"a":1}]')
    finally:
        claims._ALLOW_VERIFIED.reset(reset)


def test_copy_deepcopy_pickle_preserve_verified_status() -> None:
    import copy
    import pickle

    c = Claim._from_verified(
        "s", Exactness.exact, Status.checked, ({"p": 1},), None, claims._VERIFIER_TOKEN
    )
    for d in (copy.copy(c), copy.deepcopy(c), pickle.loads(pickle.dumps(c))):
        assert d == c
        assert d.status is Status.checked
