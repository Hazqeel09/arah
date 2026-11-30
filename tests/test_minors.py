"""Final-review minors: manifest size on save, speculative bounds, Region.parse shapes,
cast hint on load, naming, and error messages without memory addresses."""

from __future__ import annotations

import functools
import os
from pathlib import Path

import pytest
import torch

import arah
import arah.checkpoint as ckpt
from arah import Recipe, Region
from arah.claims import Exactness, speculative
from arah.errors import ArahError, CheckpointError, ClaimError, RecipeError, RegionError
from arah.recipe import Construction, dft, eye, from_function, full, givens, literal


def test_save_refuses_an_oversized_manifest_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The review probe: save wrote a manifest load() then refused."""
    m = arah.Module()
    m.w = arah.weight(
        literal([[float(i * 64 + j) / 7 for j in range(64)] for i in range(64)]), why="dump"
    )
    monkeypatch.setattr(ckpt, "MANIFEST_MAX_BYTES", 50_000)
    with pytest.raises(CheckpointError, match="MANIFEST_MAX_BYTES") as info:
        arah.save(m, tmp_path / "c")
    assert info.value.code == "checkpoint.manifest_too_large"
    assert os.listdir(tmp_path) == []
    monkeypatch.setattr(ckpt, "MANIFEST_MAX_BYTES", 10**9)
    arah.save(m, tmp_path / "c")


def test_speculative_supports_approximate() -> None:
    c = speculative("close to pi", "approximate", error_bound=1e-3)
    assert c.exactness is Exactness.approximate
    assert c.error_bound == 1e-3
    with pytest.raises(ClaimError, match="error_bound"):
        speculative("close to pi", "approximate")
    with pytest.raises(ClaimError, match="only allowed for approximate"):
        speculative("is pi", "exact", error_bound=1e-3)


@pytest.mark.parametrize("shape", [5, "ab", (2.5,), (True, 2), (-1,), None])
def test_region_parse_rejects_bad_shapes(shape: object) -> None:
    with pytest.raises(RegionError):
        Region.parse(0, shape)  # type: ignore[arg-type]


def test_region_parse_accepts_torch_size() -> None:
    assert Region.parse(1, torch.Size([3, 2])) == Region.parse(1, (3, 2))


class Casted(arah.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = arah.weight(1 / 3 * full(1.0, (8, 8)), why="third")
        self.f = arah.weight(dft(16, "real", "ortho"), why="dft")
        self.g = arah.buffer(givens(4, 0, 1, 0.3), why="rot")


def test_load_dtype_mismatch_suggests_cast(tmp_path: Path) -> None:
    """The review probe: a checkpoint saved after cast() failed to load into a fresh model
    without saying how to fix it."""
    m = Casted()
    arah.cast(m, torch.bfloat16)
    arah.save(m, tmp_path / "c")
    fresh = Casted()
    with pytest.raises(CheckpointError, match="dtype differs") as info:
        arah.load(fresh, tmp_path / "c")
    assert "arah.cast(model, torch.bfloat16)" in str(info.value)
    assert info.value.code == "checkpoint.mismatch"
    arah.cast(fresh, torch.bfloat16)
    arah.load(fresh, tmp_path / "c")
    assert arah.verify(fresh).ok


def test_naming() -> None:
    import arah.recipe as recipe_pkg

    assert not hasattr(recipe_pkg, "register_function")
    r = Recipe.of(eye(2), why="w", author="a")
    assert len(r.json_digest()) == 64
    assert not hasattr(r, "digest")
    assert eye(2).portable
    assert not hasattr(eye(2), "rebuild_bit_exact")
    assert r.portable


def _plain(shape: tuple[int, ...]) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.float64)


@pytest.mark.parametrize(
    "bad",
    [lambda: None, _plain, functools.partial(_plain), object(), print],
    ids=["lambda", "function", "partial", "object", "builtin"],
)
def test_error_messages_have_no_memory_addresses(bad: object) -> None:
    for call in (
        lambda: from_function(bad, (2,)),  # type: ignore[arg-type]
        lambda: full(bad),  # type: ignore[arg-type]
        lambda: arah.recipe.block([[bad]]),  # type: ignore[list-item]
        lambda: arah.recipe.Scale(1.0, bad),  # type: ignore[arg-type]
    ):
        with pytest.raises(ArahError) as info:
            call()
        assert "0x" not in str(info.value), str(info.value)


def test_named_callables_are_shown_by_qualified_name() -> None:
    with pytest.raises(RecipeError) as info:
        arah.recipe.Scale(1.0, _plain)  # type: ignore[arg-type]
    assert f"{__name__}:_plain" in str(info.value)
    assert isinstance(eye(2), Construction)
