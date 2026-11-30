import sys

import pytest
import torch

from arah import tensor_id
from arah.errors import RecipeError, UnsupportedPlatformError
from arah.tensor_id import TensorSpec, digest, dtype_from_name, dtype_name

GOLDEN_ARANGE4_F32 = "6f217d88f1c97c37181c52e0694f570c5177f67dfcbb486629646081c418a542"
GOLDEN_TRUE_FALSE = "1efd99ac957c7ac92cf53bd58e80a0e9e156f1400cf7388075988426631c992c"

ALL_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
    torch.complex64,
    torch.complex128,
]


def test_dtype_sensitive() -> None:
    a = torch.arange(6, dtype=torch.float32)
    assert digest(a) != digest(a.to(torch.float64))


def test_shape_sensitive() -> None:
    a = torch.arange(6)
    assert digest(a.reshape(2, 3)) != digest(a.reshape(3, 2))


def test_noncontiguous_equals_contiguous() -> None:
    t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert not t.T.is_contiguous()
    assert digest(t.T) == digest(t.T.contiguous())


def test_zero_size() -> None:
    a = digest(torch.empty(0))
    b = digest(torch.empty(0, 3))
    assert a != b
    assert a == digest(torch.empty(0))
    assert b == digest(torch.empty(0, 3))


@pytest.mark.parametrize("dtype", ALL_DTYPES)
def test_all_dtypes(dtype: torch.dtype) -> None:
    t = torch.arange(6).reshape(2, 3).to(dtype)
    d = digest(t)
    assert len(d) == 64
    assert d == digest(t.clone())


def test_golden_digests() -> None:
    assert digest(torch.arange(4, dtype=torch.float32)) == GOLDEN_ARANGE4_F32
    assert digest(torch.tensor([True, False])) == GOLDEN_TRUE_FALSE


def test_chunking_invariant(monkeypatch: pytest.MonkeyPatch) -> None:
    t = torch.arange(101, dtype=torch.float32).reshape(101)
    c = torch.arange(11, dtype=torch.float64).to(torch.complex128)
    expected = (digest(t), digest(c))
    monkeypatch.setattr(tensor_id, "CHUNK_BYTES", 7)
    assert (digest(t), digest(c)) == expected


@pytest.mark.cuda
def test_cuda_equals_cpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    t = torch.arange(100, dtype=torch.float32).reshape(10, 10)
    assert digest(t.cuda()) == digest(t)


def test_requires_grad_ignored() -> None:
    t = torch.arange(4, dtype=torch.float32)
    g = t.clone().requires_grad_(True)
    assert digest(g) == digest(t)
    assert digest(torch.nn.Parameter(t.clone())) == digest(t)


def test_big_endian_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "byteorder", "big")
    with pytest.raises(UnsupportedPlatformError):
        digest(torch.zeros(1))


def test_conj_view_resolved() -> None:
    t = torch.tensor([1 + 2j, 3 - 4j], dtype=torch.complex64)
    lazy = t.conj()
    assert lazy.is_conj()
    assert digest(lazy) == digest(torch.tensor([1 - 2j, 3 + 4j], dtype=torch.complex64))
    neg = torch.tensor([1.0, -2.0]).neg()
    assert digest(neg) == digest(torch.tensor([-1.0, 2.0]))


@pytest.mark.filterwarnings("ignore:torch.quantize_per_tensor")
def test_unsupported_tensors_rejected() -> None:
    with pytest.raises(RecipeError):
        digest(torch.empty(2, 2, device="meta"))
    with pytest.raises(RecipeError):
        digest(torch.eye(2).to_sparse())
    with pytest.raises(RecipeError):
        digest(torch.quantize_per_tensor(torch.zeros(2), 0.1, 0, torch.qint8))


def test_tensor_subclass_rejected() -> None:
    class Sub(torch.Tensor):
        pass

    with pytest.raises(RecipeError):
        digest(torch.zeros(2).as_subclass(Sub))


def test_dtype_names_roundtrip() -> None:
    for dt in ALL_DTYPES:
        assert dtype_from_name(dtype_name(dt)) is dt
    assert dtype_name(torch.float32) == "float32"
    with pytest.raises(RecipeError):
        dtype_from_name("float33")
    with pytest.raises(RecipeError):
        dtype_name(torch.qint8)


def test_tensorspec_json_roundtrip() -> None:
    s = TensorSpec((2, 3), torch.bfloat16)
    assert s.to_json() == {"shape": [2, 3], "dtype": "bfloat16"}
    assert TensorSpec.from_json(s.to_json()) == s
    assert TensorSpec((), torch.float32).to_json()["shape"] == []


@pytest.mark.parametrize("shape", [(-1,), (True,), (1.5,), ("2",)])
def test_tensorspec_rejects_bad_shape(shape: tuple[object, ...]) -> None:
    with pytest.raises(RecipeError):
        TensorSpec(shape, torch.float32)  # type: ignore[arg-type]


def test_tensorspec_from_json_rejects_bad() -> None:
    with pytest.raises(RecipeError):
        TensorSpec.from_json({"shape": [2], "dtype": "nope"})
    with pytest.raises(RecipeError):
        TensorSpec.from_json({"shape": "2", "dtype": "float32"})
    with pytest.raises(RecipeError):
        TensorSpec.from_json({"dtype": "float32"})
