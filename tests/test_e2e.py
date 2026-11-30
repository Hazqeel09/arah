"""End to end: author, audit, save, load, verify, drift, public surface."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

import arah
from arah import (
    Basis,
    audit,
    author,
    drift,
    load,
    records,
    save,
    verify,
    weight,
)
from arah.errors import ArahError
from arah.recipe import Overlay, Recipe, eye, full, imported, literal, zeros
from arah.region import Region


class Xor(arah.Module):
    """Two inputs, a hidden pair (a + b, relu(a + b - 1)), and one output."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(2, 2)
        self.out = nn.Linear(2, 1)
        author(
            self,
            {
                "hidden.weight": weight(
                    full(1.0, (2, 2)),
                    why="both hidden units read a + b",
                    author="alice",
                    basis=Basis.derived,
                    derivation="XOR(a, b) = (a + b) - 2 * relu(a + b - 1) on {0, 1}",
                ),
                "hidden.bias": weight(
                    literal([0.0, -1.0]),
                    why="unit 1 is the sum, unit 2 fires only when both inputs are 1",
                    author="alice",
                    basis=Basis.derived,
                    derivation="relu(a + b - 1) is 1 only for a = b = 1",
                ),
                "out.weight": weight(
                    literal([[1.0, -2.0]]),
                    why="sum minus twice the both-on detector",
                    author="alice",
                    basis=Basis.derived,
                    derivation="XOR(a, b) = (a + b) - 2 * relu(a + b - 1) on {0, 1}",
                ),
                "out.bias": weight(
                    zeros(),
                    why="no offset",
                    author="alice",
                    shape=(1,),
                    basis=Basis.author_choice,
                ),
            },
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.hidden(x)))


INPUTS = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR = torch.tensor([[0.0], [1.0], [1.0], [0.0]])


def test_small_authored_mlp_end_to_end(tmp_path: Path) -> None:
    model = Xor()
    assert torch.equal(model(INPUTS), XOR)
    assert audit(model).ok
    assert drift(model) == []

    man = save(model, tmp_path / "xor")
    fresh = Xor()
    fresh.hidden.weight.data.zero_()  # prove load, not construction, supplies the values
    load(fresh, tmp_path / "xor")
    assert torch.equal(fresh(INPUTS), XOR)
    assert verify(fresh).ok
    assert set(records(fresh)) == set(man.records)

    # one SGD step moves the weights off their recipes
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = ((model(INPUTS) - torch.tensor([[1.0], [1.0], [1.0], [1.0]])) ** 2).sum()
    loss.backward()
    opt.step()
    assert sorted(drift(model)) == ["hidden.bias", "hidden.weight", "out.bias", "out.weight"]
    assert not verify(model).ok
    with pytest.raises(ArahError):
        save(model, tmp_path / "drifted")
    assert not (tmp_path / "drifted").exists()

    # reloading from the checkpoint restores a clean model
    load(model, tmp_path / "xor")
    assert drift(model) == []
    assert verify(model).ok
    assert torch.equal(model(INPUTS), XOR)


class Table(arah.Module):
    def __init__(self, t: torch.Tensor) -> None:
        super().__init__()
        r = Recipe.of(
            imported(t, "pretrained table"),
            why="start from the pretrained table",
            author="alice",
            dtype=torch.float32,
        )
        r = r.with_overlay(
            Overlay(
                Region.parse((slice(0, 2), slice(0, 2)), (3, 3)),
                full(0.0, (2, 2)),
                "silence the first block",
                "bob",
            )
        )
        self.w = weight(r, why=r.why, author=r.author)


def test_imported_tensor_with_overlay_blame_roundtrip(tmp_path: Path) -> None:
    t = torch.arange(9, dtype=torch.float32).reshape(3, 3) + 1
    model = Table(t)
    rec = records(model)["w"]
    assert rec.origin == "imported"
    assert rec.recipe.blame((1, 1))[1].why == "silence the first block"
    assert rec.recipe.blame((2, 2)) is None  # untouched: it is the imported base
    assert model.w[0, 0] == 0.0
    assert model.w[2, 2] == 9.0
    assert audit(model).ok

    save(model, tmp_path / "t")
    fresh = Table(torch.zeros(3, 3))
    load(fresh, tmp_path / "t")
    assert torch.equal(fresh.w, model.w)
    assert verify(fresh).ok
    assert drift(fresh) == []
    assert records(fresh)["w"].recipe.blame((1, 1))[1].author == "bob"


def test_public_api_surface() -> None:
    expected = sorted(
        [
            "AuditReport",
            "Basis",
            "BufferDecl",
            "Claim",
            "DriftEntry",
            "EvalBudget",
            "Exactness",
            "Manifest",
            "Module",
            "Overlay",
            "Recipe",
            "Region",
            "Status",
            "VerifyReport",
            "WeightDecl",
            "WeightRecord",
            "__version__",
            "aliases",
            "approximate",
            "audit",
            "author",
            "buffer",
            "cast",
            "digest",
            "drift",
            "drift_report",
            "empirical",
            "errors",
            "exact",
            "load",
            "records",
            "recipe",
            "save",
            "speculative",
            "verify",
            "weight",
        ]
    )
    assert sorted(arah.__all__) == expected
    assert arah.__all__ == sorted(arah.__all__)
    for name in arah.__all__:
        assert hasattr(arah, name), name
    assert eye(2).__class__.__module__.startswith("arah.recipe")
