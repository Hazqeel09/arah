"""Tests for arah._nan: the pinned canonical NaN table."""

from __future__ import annotations

import math

import pytest
import torch

from arah._nan import CANONICAL_NAN_BITS, canonical_nan, canonicalize_nan
from arah.errors import RecipeError

_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits(t: torch.Tensor) -> list[int]:
    size = t.element_size()
    mask = (1 << (8 * size)) - 1
    return [v & mask for v in t.reshape(-1).contiguous().view(_INT[size]).tolist()]


def test_table_contents() -> None:
    assert CANONICAL_NAN_BITS[torch.float64] == 0x7FF8000000000000
    assert CANONICAL_NAN_BITS[torch.float32] == 0x7FC00000
    assert CANONICAL_NAN_BITS[torch.float16] == 0x7E00
    assert CANONICAL_NAN_BITS[torch.bfloat16] == 0x7FC0
    for name, bits in [
        ("float8_e4m3fn", 0x7F),
        ("float8_e5m2", 0x7F),
        ("float8_e4m3fnuz", 0x80),
        ("float8_e5m2fnuz", 0x80),
    ]:
        if hasattr(torch, name):
            assert CANONICAL_NAN_BITS[getattr(torch, name)] == bits
    with pytest.raises(TypeError):
        CANONICAL_NAN_BITS[torch.float64] = 0  # type: ignore[index]


@pytest.mark.parametrize("dtype", list(CANONICAL_NAN_BITS))
def test_table_is_cpu_cast_of_canonical_f64(dtype: torch.dtype) -> None:
    canon = torch.tensor([math.nan], dtype=torch.float64)
    assert _bits(canon) == [0x7FF8000000000000]
    assert _bits(canon.to(dtype)) == [CANONICAL_NAN_BITS[dtype]]
    assert _bits(canonical_nan(dtype).reshape(1)) == [CANONICAL_NAN_BITS[dtype]]
    assert canonical_nan(dtype).dim() == 0


@pytest.mark.parametrize("dtype", list(CANONICAL_NAN_BITS))
def test_negative_and_payload_nans_map_to_table(dtype: torch.dtype) -> None:
    src = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    src.view(torch.int64)[0] = -(2**63) + 0x7FF8000000000000  # -NaN
    src.view(torch.int64)[1] = 0x7FF0000000000001  # signalling payload
    cast = src.to(dtype)
    out = canonicalize_nan(cast)
    assert _bits(out[:2]) == [CANONICAL_NAN_BITS[dtype]] * 2
    assert _bits(out[2:]) == _bits(cast[2:])


def test_canonicalize_is_out_of_place_and_noop_without_nan() -> None:
    t = torch.tensor([1.0, -0.0, math.inf])
    assert canonicalize_nan(t) is t
    ints = torch.tensor([1, 2])
    assert canonicalize_nan(ints) is ints
    n = torch.tensor([math.nan, 1.0], dtype=torch.float64)
    n.view(torch.int64)[0] = 0x7FF0000000000001
    before = _bits(n)
    out = canonicalize_nan(n)
    assert _bits(n) == before
    assert _bits(out)[0] == 0x7FF8000000000000


def test_unpinned_floating_dtype_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import arah._nan as nan_mod

    monkeypatch.setattr(nan_mod, "CANONICAL_NAN_BITS", {torch.float64: 0x7FF8000000000000})
    with pytest.raises(RecipeError, match="no canonical NaN"):
        nan_mod.canonicalize_nan(torch.ones(2, dtype=torch.float32))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_cast_nan_differs_and_is_fixed(dtype: torch.dtype) -> None:
    src = torch.tensor([math.nan, -math.nan], dtype=torch.float64, device="cuda")
    raw = src.to(dtype)
    # Raw CUDA casts are hardware/driver behaviour (0x7FFF on the cards tested); whatever
    # they give, canonicalize_nan must produce the pinned bits on the device.
    fixed = canonicalize_nan(raw)
    assert fixed.device.type == "cuda"
    assert _bits(fixed.cpu()) == [CANONICAL_NAN_BITS[dtype]] * 2


_FLOATS = list(CANONICAL_NAN_BITS)


@pytest.mark.parametrize("src", _FLOATS, ids=str)
@pytest.mark.parametrize("dst", _FLOATS, ids=str)
def test_every_cast_pair_canonicalizes_to_table(src: torch.dtype, dst: torch.dtype) -> None:
    # NaNs of every sign, made in the source dtype, cast to the destination on CPU.
    bits = [0x7FF8000000000000, 0x7FF0000000000001, 0x3FE0000000000000]  # NaN, sNaN, 0.5
    bits += [b - 2**63 for b in bits]  # the same with the sign bit set
    x = torch.tensor(bits, dtype=torch.int64).view(torch.float64).to(src)
    out = canonicalize_nan(x.to(dst))
    nan = out.isnan()
    assert int(nan.sum()) == 4
    assert _bits(out[nan]) == [CANONICAL_NAN_BITS[dst]] * 4
