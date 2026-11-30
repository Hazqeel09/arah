import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from arah import tensor_id
from arah._canonical import canonical_dumps
from arah.errors import RecipeError, UnsupportedPlatformError
from arah.tensor_id import TensorSpec, digest, dtype_from_name, dtype_name

GOLDEN_ARANGE4_F32 = "6f217d88f1c97c37181c52e0694f570c5177f67dfcbb486629646081c418a542"
GOLDEN_ZEROS_1E6_F32 = "7042ea9f746ee2e9b82f9b61d95a112629d1a7ed30298159c3c303510849b211"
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


LAZY_VIEW_GOLDEN = {
    "conj": "09326643c01d745d189186fb07589ebcef3c37ce81f4d7a25d73e55c81e4dd42",
    "conj_t": "6b9b18a0afae55af4f83ddb762f4565bace0aa7947f9dcdd0f0bcc48d8c9ecae",
    "conj_slice": "c82709bc428d3e294f2bfd410ef3a69285ca57de3077e0419c7b1401c3f1e64f",
    "neg_conj": "848388b422cb0053c6a7a6476dfc4a2ae887da1219fab80315c930c715dcf246",
    "neg_real": "d1663fa3358891015f5d751937ca7ba1b1a0fee76ea8f6b9ab40356a6fdb3317",
}
"""Digests of lazy conj/neg views, pinned from the whole-tensor-resolve implementation:
resolving per chunk must give the same bytes."""


@pytest.mark.parametrize("chunk_bytes", [None, 64, 200])
def test_lazy_views_resolved_per_chunk_same_digest(
    chunk_bytes: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if chunk_bytes is not None:
        monkeypatch.setattr(tensor_id, "CHUNK_BYTES", chunk_bytes)
    g = torch.Generator().manual_seed(7)
    z = torch.complex(torch.randn(37, 23, generator=g), torch.randn(37, 23, generator=g))
    cases = {
        "conj": z.conj(),
        "conj_t": z.t().conj(),
        "conj_slice": z.conj()[:, ::3],
        "neg_conj": torch._neg_view(z.conj()),
        "neg_real": torch._neg_view(torch.randn(41, 7, generator=g).t()),
    }
    for name, view in cases.items():
        assert view.is_conj() or view.is_neg()
        assert digest(view) == LAZY_VIEW_GOLDEN[name], name
        resolved = view.resolve_conj().resolve_neg()
        assert digest(resolved) == LAZY_VIEW_GOLDEN[name], name


_CONJ_MEM_SCRIPT = """
import json, resource
import torch
from arah.tensor_id import digest

n = 50_000_000  # 400 MB of complex64
z = torch.zeros(n, dtype=torch.complex64)
z.real.fill_(1.0)
lazy = z.conj()
digest(lazy[:1000])
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
digest(lazy)
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps({"delta_kib": after - before}))
"""


def test_conj_view_digest_memory_bounded() -> None:
    # resolving the whole conj view would copy 400 MB; per chunk it is one 16 MiB chunk
    out = subprocess.run(
        [sys.executable, "-c", _CONJ_MEM_SCRIPT], capture_output=True, text=True, check=True
    )
    delta = json.loads(out.stdout.strip().splitlines()[-1])["delta_kib"]
    assert delta < 100 * 1024, delta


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


@pytest.mark.parametrize(
    ("dtype", "chunk_bytes"),
    [(torch.float32, 40), (torch.float16, 6), (torch.int8, 7), (torch.complex64, 24)],
)
def test_chunk_sizes_multi_element_and_partial_tail(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, chunk_bytes: int
) -> None:
    t = torch.arange(101).to(dtype)
    m = torch.arange(7 * 13).reshape(7, 13).to(dtype).T  # non-contiguous
    expected = (digest(t), digest(m))
    monkeypatch.setattr(tensor_id, "CHUNK_BYTES", chunk_bytes)
    assert (digest(t), digest(m)) == expected


def test_storage_offset_strided_view_equals_contiguous() -> None:
    base = torch.arange(5 * 8, dtype=torch.float32).reshape(5, 8)
    v = base[1:, ::2]
    assert not v.is_contiguous()
    assert v.storage_offset() != 0
    assert digest(v) == digest(v.contiguous())


def test_noncontiguous_chunked_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    base = torch.arange(4 * 6 * 5, dtype=torch.float32).reshape(4, 6, 5)
    views = [base.permute(2, 0, 1), base[:, ::2, 1:], base.transpose(0, 2)]
    expected = [digest(v.contiguous()) for v in views]
    for cb in (4, 12, 40, 4000):
        monkeypatch.setattr(tensor_id, "CHUNK_BYTES", cb)
        assert [digest(v) for v in views] == expected


def test_large_expand_digest_streams_to_golden(monkeypatch: pytest.MonkeyPatch) -> None:
    # Multi-slab path (64 KiB chunks over a 4 MB expanded tensor); no memory is measured here.
    monkeypatch.setattr(tensor_id, "CHUNK_BYTES", 1 << 16)
    n = 10**6
    hdr = canonical_dumps(["arah-tensor-v1", "float32", [n], "le"]).encode() + b"\n"
    assert hashlib.sha256(hdr + bytes(4 * n)).hexdigest() == GOLDEN_ZEROS_1E6_F32
    assert digest(torch.zeros(1).expand(n)) == GOLDEN_ZEROS_1E6_F32


def _reference(t: torch.Tensor) -> str:
    name = dtype_name(t.dtype)
    hdr = canonical_dumps(["arah-tensor-v1", name, list(t.shape), "le"]).encode() + b"\n"
    raw = t.contiguous().clone().view(torch.uint8).numpy().tobytes() if t.numel() else b""
    return hashlib.sha256(hdr + raw).hexdigest()


def test_leftover_stride_guard_regressions() -> None:
    a = torch.zeros(1, dtype=torch.float64).expand(1, 1)
    assert digest(a) == _reference(torch.zeros(1, 1, dtype=torch.float64))
    b = torch.arange(6.0).bfloat16()[::2][1:2]
    assert b.is_contiguous()
    assert b.stride(-1) != 1
    assert digest(b) == _reference(torch.tensor([2.0], dtype=torch.bfloat16))


@pytest.mark.cuda
def test_cuda_transposed_digest_bounded_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    base = torch.arange(10 * 12, dtype=torch.float32).reshape(10, 12)
    expected = digest(base.T)
    monkeypatch.setattr(tensor_id, "CHUNK_BYTES", 40)
    assert digest(base.cuda().T) == expected
    monkeypatch.undo()
    big = torch.zeros(8192, 8192, device="cuda").T  # 256 MiB, non-contiguous
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    digest(big)
    growth = torch.cuda.max_memory_allocated() - before
    assert growth < 4 * tensor_id.CHUNK_BYTES


def test_zero_dim_and_expanded_scalar() -> None:
    assert digest(torch.tensor(3.0)) == digest(torch.tensor([3.0]).reshape(()))
    assert digest(torch.tensor(3.0).expand(2, 2)) == digest(torch.full((2, 2), 3.0))


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"shape": [2]},
        {"dtype": "float32"},
        {"shape": [2], "dtype": "float32", "extra": 1},
        {"shape": [2.0], "dtype": "float32"},
        {"shape": [True], "dtype": "float32"},
        {"shape": [-1], "dtype": "float32"},
        {"shape": [10**30], "dtype": "float32"},
        {"shape": [None], "dtype": "float32"},
        {"shape": [[1]], "dtype": "float32"},
        {"shape": (2,), "dtype": "float32"},
        {"shape": 5, "dtype": "float32"},
        {"shape": None, "dtype": "float32"},
        {"shape": [2], "dtype": 5},
        {"shape": [2], "dtype": None},
        {"shape": [2], "dtype": ["float32"]},
        {"shape": [2], "dtype": {}},
    ],
)
def test_tensorspec_from_json_hostile(bad: dict[str, object]) -> None:
    with pytest.raises(RecipeError):
        TensorSpec.from_json(bad)


def test_tensorspec_from_json_non_mapping() -> None:
    for bad in (None, [1], "shape", 3):
        with pytest.raises(RecipeError):
            TensorSpec.from_json(bad)  # type: ignore[arg-type]


def test_tensorspec_coerces_numpy_ints() -> None:
    s = TensorSpec((np.int64(2), np.int32(3)), torch.float32)  # type: ignore[arg-type]
    assert s.shape == (2, 3)
    assert all(type(d) is int for d in s.shape)
    assert s.to_json() == {"shape": [2, 3], "dtype": "float32"}
    assert hash(s) == hash(TensorSpec((2, 3), torch.float32))


def test_tensorspec_rejects_huge_and_non_tuple() -> None:
    with pytest.raises(RecipeError):
        TensorSpec((2**63,), torch.float32)
    with pytest.raises(RecipeError):
        TensorSpec([2], torch.float32)  # type: ignore[arg-type]
    with pytest.raises(RecipeError):
        TensorSpec((2,), "float32")  # type: ignore[arg-type]
