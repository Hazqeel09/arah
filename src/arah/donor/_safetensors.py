"""Strict safetensors header parsing for donors, and sharded-model indexes.

A header is read with positioned reads on a file descriptor: the 8-byte little-endian
length, then the JSON header. Nothing past the header is read. Every entry must have
exactly ``dtype``, ``shape`` and ``data_offsets``; the tensors must tile the data section
exactly (no gap, no overlap, nothing after the last tensor), as the safetensors format
requires, so two names can never alias the same bytes.

JSON is parsed by arah's own iterative, memory-bounded UTF-8 parser (zero recursion, strict
RFC 8259, duplicate-key rejection, bounded digits and nesting depth, and an exact live
allocation budget that also accounts for PEP 393 UCS-2/UCS-4 string widening before
materialising large strings).
"""

from __future__ import annotations

import math
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from arah import _io
from arah._io import ST_DTYPE_BITS, ST_READ_DTYPE
from arah.donor._pickle import (
    A_DICT,
    A_DICT_ENTRY,
    A_DICT_FIRST,
    A_LIST,
    A_LIST_FIRST,
    A_LIST_SLOT,
    A_NUMBER,
    ALLOC_UNIT,
    WalkBudget,
    _buf_alloc,
    show,
)
from arah.errors import DonorError, UnsafeFormatError
from arah.recipe.base import MAX_RANK

__all__ = [
    "MAX_INDEX_BYTES",
    "ST_MAX_ALLOC_BYTES",
    "ST_MAX_HEADER_BYTES",
    "SafetensorsIndex",
    "TensorInfo",
    "pread_exact",
    "read_index",
    "read_safetensors_header",
]

ST_MAX_HEADER_BYTES: int = _io.ST_MAX_HEADER_BYTES
"""Largest header accepted (the safetensors reader's own limit); tests may lower it."""

MAX_INDEX_BYTES: int = 64 * 1024 * 1024
"""Largest ``*.safetensors.index.json`` accepted."""

ST_MAX_ALLOC_BYTES: int = 256 * 1024 * 1024
"""Default live-structure allocation cap (256 MiB) for safetensors header and index
parsing; override with ``budget=WalkBudget(max_alloc_units=...)`` for trusted larger files."""

MAX_OFFSET = 2**63 - 1
MAX_INT_DIGITS = 20
"""Longest JSON integer accepted (2**63 has 19 digits); longer ones are refused before
Python converts them (which is quadratic, and raises ValueError past 4300 digits)."""
MAX_FLOAT_CHARS = 64
MAX_JSON_DEPTH = 64
_STR_DECODE_CHUNK = 1_048_576  # 1 MiB chunks when widening might exceed remaining budget
_PEEK_BYTES = 4096

_ST_TO_DTYPE: dict[str, torch.dtype] = dict(ST_READ_DTYPE)
_ST_DTYPE_BITS: dict[str, int] = dict(ST_DTYPE_BITS)
_ENTRY_KEYS = frozenset({"dtype", "shape", "data_offsets"})
_SHARD_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*\.safetensors")

# Constant schema tokens reused by reference so huge real shards (e.g. 200k tensors) do not
# keep hundreds of thousands of duplicate "dtype"/"shape"/"data_offsets"/"F32" strings.
_INTERN_STRINGS: dict[str, str] = {
    s: s
    for s in (
        "__metadata__",
        "dtype",
        "shape",
        "data_offsets",
        "metadata",
        "weight_map",
        *_ST_TO_DTYPE,
    )
}

_WS = re.compile(rb"[ \t\r\n]*")
_STR_CHUNK = re.compile(rb'["\\\x00-\x1f]')
_NUMBER = re.compile(rb"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_HEX4 = re.compile(rb"[0-9A-Fa-f]{4}")
_NUM_DELIMS = frozenset(b" \t\r\n,}]")
_NON_OBJ_STARTERS = frozenset(b'["-0123456789tfn')
_ESCAPES: dict[int, str] = {
    ord('"'): '"',
    ord("\\"): "\\",
    ord("/"): "/",
    ord("b"): "\b",
    ord("f"): "\f",
    ord("n"): "\n",
    ord("r"): "\r",
    ord("t"): "\t",
}
_UCS2_HDR = sys.getsizeof("\u0100") - 2
_UCS4_HDR = sys.getsizeof("\U0001f600") - 4


@dataclass(frozen=True, slots=True)
class TensorInfo:
    """Where one donor tensor's bytes are, without the bytes.

    ``file`` indexes the donor's files (shards); ``offset`` is the absolute byte offset of
    the element at index ``(0, ..., 0)``; ``stride`` is in elements (never negative).
    ``raw_dtype`` records the original safetensors header dtype tag when known (for example
    ``"F8_E8M0"`` or ``"F4"``), or ``""`` when omitted (for backwards compatibility with older
    callers and torch archives).
    ``raw_shape`` records the original logical element shape from the safetensors header for
    sub-byte packed dtypes (such as ``"F4"``, where ``shape`` holds the packed byte-storage
    shape and ``raw_shape`` preserves the unpacked logical dimensions like ``(2, 3)`` vs
    ``(6,)``), or ``None`` when identical to ``shape`` or omitted.
    ``nbytes`` is the tensor's logical size, ``numel * itemsize``; it is **not** a read
    range: a strided view (zero strides, transposes, slices) touches ``extent_bytes``
    bytes starting at ``offset``, which can be more or fewer than ``nbytes`` (``0`` for an
    empty tensor). Bounds checks and reads use ``offset`` and ``extent_bytes``. Tensors
    that share bytes share ``storage_key`` (in a torch file, views of one storage; in
    safetensors, never: the key is the tensor's own name).
    """

    name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    file: int
    offset: int
    nbytes: int
    stride: tuple[int, ...]
    storage_key: str
    extent_bytes: int
    raw_dtype: str = ""
    raw_shape: tuple[int, ...] | None = None

    @property
    def numel(self) -> int:
        """Total number of elements in the tensor."""
        return math.prod(self.shape)


@dataclass(frozen=True, slots=True)
class SafetensorsIndex:
    """A sharded model's index: shard paths in first-use order and, per tensor, the
    position of its shard in ``shards``."""

    shards: tuple[Path, ...]
    weight_map: dict[str, int]


def _invalid(message: str, path: str | None = None) -> DonorError:
    return DonorError(
        message,
        code="donor.invalid",
        path=path,
        hint="the donor file is damaged or not what its name says; re-download it",
    )


def _str_width(s: str) -> int:
    """PEP 393 bytes per character (1, 2, or 4) in O(1) for large strings."""
    n = len(s)
    if n == 0:
        return 1
    if n <= 16:
        pm = ord(max(s))
        return 1 if pm <= 0xFF else (2 if pm <= 0xFFFF else 4)
    sz = sys.getsizeof(s)
    if sz <= _UCS2_HDR + n + 8:
        return 1
    if sz <= _UCS4_HDR + 2 * n + 8:
        return 2
    return 4


def _check_top_object_prefix(buf: bytes, what: str) -> None:
    """Reject a non-object top-level JSON value (or invalid leading UTF-8) from a small
    prefix before reading a multi-megabyte buffer into memory."""
    m = _WS.match(buf, 0)
    assert m is not None
    pos = m.end()
    if pos >= len(buf):
        return
    b = buf[pos]
    if b == ord("{"):
        return
    if b in _NON_OBJ_STARTERS:
        raise _invalid(f"{what} must be a JSON object")
    if b >= 0x80:
        try:
            buf[pos : pos + 4].decode("utf-8")
        except UnicodeDecodeError:
            raise _invalid(f"{what} is not UTF-8") from None
    raise _invalid(f"{what} is not valid JSON: expected '{{' at byte {pos}")


def pread_exact(fd: int, n: int, offset: int, what: str) -> bytes:
    """Read exactly ``n`` bytes at ``offset`` (looping over short reads); a file that ends
    early raises :class:`~arah.errors.DonorError` naming ``what``."""
    parts: list[bytes] = []
    got = 0
    while got < n:
        try:
            b = os.pread(fd, n - got, offset + got)
        except OSError as exc:
            raise DonorError(f"cannot read {what}: {exc}", code="donor.io") from None
        if not b:
            raise _invalid(f"{what} runs past the end of the file")
        parts.append(b)
        got += len(b)
    return b"".join(parts)


_STR_SMALL_FLUSH = 4096
"""Flush small escaped-string pieces into one chunk at this count so ``small`` cannot
accumulate millions of tiny Python ``str`` objects (~350 KiB transient cap)."""


class _JsonReader:
    """Iterative, strict RFC 8259 UTF-8 JSON object parser with an exact live allocation
    budget and zero recursion."""

    __slots__ = ("alloc_bytes", "end", "max_alloc_bytes", "max_depth", "pos", "raw", "what")

    def __init__(
        self,
        raw: bytes,
        what: str,
        max_alloc_bytes: int,
        max_depth: int = MAX_JSON_DEPTH,
    ) -> None:
        self.raw = raw
        self.pos = 0
        self.end = len(raw)
        self.what = what
        self.alloc_bytes = 0
        self.max_alloc_bytes = max_alloc_bytes
        self.max_depth = max_depth
        self.charge(_buf_alloc(raw))

    def charge(self, nbytes: int) -> None:
        self.alloc_bytes += nbytes
        if self.alloc_bytes > self.max_alloc_bytes:
            units = self.max_alloc_bytes // ALLOC_UNIT
            raise UnsafeFormatError(
                f"{self.what} builds more than {units} alloc units "
                f"({self.max_alloc_bytes} bytes) of live structure",
                code="donor.budget",
                hint=(
                    "do not raise max_alloc_units for untrusted files; for a trusted very "
                    "large file, pass WalkBudget(max_alloc_units=...)"
                ),
            )

    def _skip_ws(self) -> None:
        m = _WS.match(self.raw, self.pos)
        assert m is not None
        self.pos = m.end()

    def _check_utf8_at_pos(self) -> None:
        if self.pos < self.end and self.raw[self.pos] >= 0x80:
            try:
                self.raw[self.pos : self.pos + 4].decode("utf-8")
            except UnicodeDecodeError:
                raise _invalid(f"{self.what} is not UTF-8") from None

    def _decode_plain_string(self, start: int, stop: int) -> str:
        raw_len = stop - start
        remaining = self.max_alloc_bytes - self.alloc_bytes
        # Even pure ASCII needs at least 41 + raw_len + 16 bytes.
        if 57 + raw_len > remaining:
            self.charge(57 + raw_len)
        if raw_len <= _STR_DECODE_CHUNK or 92 + 4 * raw_len <= remaining:
            try:
                s = self.raw[start:stop].decode("utf-8")
            except UnicodeDecodeError:
                raise _invalid(f"{self.what} is not UTF-8") from None
            interned = _INTERN_STRINGS.get(s)
            if interned is not None:
                return interned
            self.charge(_buf_alloc(s))
            return s
        # Large string where UCS-2/UCS-4 widening could overshoot remaining budget: decode
        # in 1 MiB UTF-8-aligned chunks and check the widened size BEFORE "".join().
        parts: list[str] = []
        total_chars = 0
        max_w = 1
        cur = start
        while cur < stop:
            nxt = min(cur + _STR_DECODE_CHUNK, stop)
            if nxt < stop:
                while nxt > cur and (self.raw[nxt] & 0xC0) == 0x80:
                    nxt -= 1
                if nxt == cur:
                    raise _invalid(f"{self.what} is not UTF-8")
            try:
                piece = self.raw[cur:nxt].decode("utf-8")
            except UnicodeDecodeError:
                raise _invalid(f"{self.what} is not UTF-8") from None
            cur = nxt
            if piece:
                total_chars += len(piece)
                w = _str_width(piece)
                if w > max_w:
                    max_w = w
                est = 76 + max_w * total_chars + 16
                if self.alloc_bytes + est > self.max_alloc_bytes:
                    self.charge(est)
                parts.append(piece)
        s = "".join(parts)
        self.charge(_buf_alloc(s))
        return s

    def _append_piece(
        self,
        chunks: list[str],
        small: list[str],
        piece: str,
        total_chars: int,
        max_w: int,
    ) -> tuple[int, int]:
        if not piece:
            return total_chars, max_w
        total_chars += len(piece)
        w = _str_width(piece)
        if w > max_w:
            max_w = w
        est = 76 + max_w * total_chars + 16
        # Account for chunks held live while building and joining the final string.
        peak = est + (est if chunks else 0)
        if self.alloc_bytes + peak > self.max_alloc_bytes:
            self.charge(peak)
        small.append(piece)
        if len(small) >= _STR_SMALL_FLUSH:
            chunks.append("".join(small))
            small.clear()
        return total_chars, max_w

    def _decode_chunked_span(
        self,
        start: int,
        stop: int,
        chunks: list[str],
        small: list[str],
        total_chars: int,
        max_w: int,
    ) -> tuple[int, int]:
        cur = start
        while cur < stop:
            nxt = min(cur + _STR_DECODE_CHUNK, stop)
            if nxt < stop:
                while nxt > cur and (self.raw[nxt] & 0xC0) == 0x80:
                    nxt -= 1
                if nxt == cur:
                    raise _invalid(f"{self.what} is not UTF-8")
            try:
                piece = self.raw[cur:nxt].decode("utf-8")
            except UnicodeDecodeError:
                raise _invalid(f"{self.what} is not UTF-8") from None
            cur = nxt
            total_chars, max_w = self._append_piece(chunks, small, piece, total_chars, max_w)
        return total_chars, max_w

    def _read_hex4(self) -> int:
        m = _HEX4.match(self.raw, self.pos)
        if m is None:
            raise _invalid(f"{self.what} is not valid JSON: invalid \\u escape at byte {self.pos}")
        self.pos += 4
        return int(m.group(0), 16)

    def _read_string(self) -> str:
        # Caller verified self.raw[self.pos] == ord('"')
        self.pos += 1
        start = self.pos
        m = _STR_CHUNK.search(self.raw, self.pos)
        if m is None:
            raise _invalid(f"{self.what} is not valid JSON: unterminated string")
        hit = self.raw[m.start()]
        if hit == ord('"'):
            self.pos = m.end()
            return self._decode_plain_string(start, m.start())
        if hit < 0x20:
            raise _invalid(
                f"{self.what} is not valid JSON: unescaped control character at byte {m.start()}"
            )
        # Escaped string: two-level chunking keeps tiny piece objects bounded while
        # checking widened size before joining.
        chunks: list[str] = []
        small: list[str] = []
        total_chars = 0
        max_w = 1
        cur = start
        while True:
            if m.start() > cur:
                total_chars, max_w = self._decode_chunked_span(
                    cur, m.start(), chunks, small, total_chars, max_w
                )
            hit = self.raw[m.start()]
            if hit == ord('"'):
                self.pos = m.end()
                if small:
                    chunks.append("".join(small))
                    small.clear()
                s = chunks[0] if len(chunks) == 1 else "".join(chunks)
                chunks.clear()
                interned = _INTERN_STRINGS.get(s)
                if interned is not None:
                    return interned
                self.charge(_buf_alloc(s))
                return s
            if hit < 0x20:
                raise _invalid(
                    f"{self.what} is not valid JSON: unescaped control character "
                    f"at byte {m.start()}"
                )
            # Backslash escape
            esc_pos = m.start() + 1
            if esc_pos >= self.end:
                raise _invalid(f"{self.what} is not valid JSON: unterminated escape")
            esc = self.raw[esc_pos]
            simple = _ESCAPES.get(esc)
            if simple is not None:
                total_chars, max_w = self._append_piece(chunks, small, simple, total_chars, max_w)
                cur = esc_pos + 1
            elif esc == ord("u"):
                self.pos = esc_pos + 1
                cp = self._read_hex4()
                if 0xD800 <= cp <= 0xDBFF:
                    if self.raw[self.pos : self.pos + 2] != b"\\u":
                        raise _invalid(
                            f"{self.what} is not valid JSON: lone high surrogate at byte {esc_pos}"
                        )
                    self.pos += 2
                    lo = self._read_hex4()
                    if not 0xDC00 <= lo <= 0xDFFF:
                        raise _invalid(
                            f"{self.what} is not valid JSON: invalid low surrogate "
                            f"at byte {esc_pos}"
                        )
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                elif 0xDC00 <= cp <= 0xDFFF:
                    raise _invalid(
                        f"{self.what} is not valid JSON: lone low surrogate at byte {esc_pos}"
                    )
                total_chars, max_w = self._append_piece(chunks, small, chr(cp), total_chars, max_w)
                cur = self.pos
            else:
                raise _invalid(f"{self.what} is not valid JSON: invalid escape at byte {esc_pos}")
            m = _STR_CHUNK.search(self.raw, cur)
            if m is None:
                raise _invalid(f"{self.what} is not valid JSON: unterminated string")

    def _read_key_colon(self) -> str:
        self._skip_ws()
        if self.pos >= self.end or self.raw[self.pos] != ord('"'):
            self._check_utf8_at_pos()
            raise _invalid(f"{self.what} is not valid JSON: expected string key at byte {self.pos}")
        key = self._read_string()
        self._skip_ws()
        if self.pos >= self.end or self.raw[self.pos] != ord(":"):
            raise _invalid(f"{self.what} is not valid JSON: expected ':' at byte {self.pos}")
        self.pos += 1
        return key

    def _read_number(self) -> int | float:
        m = _NUMBER.match(self.raw, self.pos)
        if m is None:
            raise _invalid(f"{self.what} is not valid JSON: invalid number at byte {self.pos}")
        num = m.group(0)
        self.pos = m.end()
        if self.pos < self.end and self.raw[self.pos] not in _NUM_DELIMS:
            raise _invalid(f"{self.what} is not valid JSON: invalid number at byte {self.pos}")
        if b"." in num or b"e" in num or b"E" in num:
            if len(num) > MAX_FLOAT_CHARS:
                raise _invalid(f"a JSON number is longer than {MAX_FLOAT_CHARS} characters")
            val = float(num)
            if not math.isfinite(val):
                raise _invalid(f"{self.what} is not valid JSON: non-finite number")
            self.charge(A_NUMBER)
            return val
        digits = len(num) - (1 if num[0] == ord("-") else 0)
        if digits > MAX_INT_DIGITS:
            raise _invalid(f"a JSON integer has more than {MAX_INT_DIGITS} digits")
        self.charge(A_NUMBER)
        return int(num)

    def parse_object(self) -> dict[str, Any]:
        """Parse a strict JSON top-level object iteratively (zero recursion)."""
        self._skip_ws()
        if self.pos >= self.end:
            raise _invalid(f"{self.what} is not valid JSON: unexpected end of input")
        b0 = self.raw[self.pos]
        if b0 != ord("{"):
            if b0 in _NON_OBJ_STARTERS:
                raise _invalid(f"{self.what} must be a JSON object")
            self._check_utf8_at_pos()
            raise _invalid(f"{self.what} is not valid JSON: expected '{{' at byte {self.pos}")

        # Explicit container stack: ("obj", dict, pending_key) or ("arr", list, None).
        stack: list[tuple[str, Any, str | None]] = []
        val: Any = None
        while True:
            # Parse one JSON value.
            self._skip_ws()
            if self.pos >= self.end:
                raise _invalid(f"{self.what} is not valid JSON: unexpected end of input")
            b = self.raw[self.pos]
            if b == ord("{"):
                if len(stack) >= self.max_depth:
                    raise _invalid(
                        f"{self.what} is not valid JSON: nesting deeper than {self.max_depth}"
                    )
                self.pos += 1
                self.charge(A_DICT)
                d: dict[str, Any] = {}
                self._skip_ws()
                if self.pos < self.end and self.raw[self.pos] == ord("}"):
                    self.pos += 1
                    val = d
                else:
                    key = self._read_key_colon()
                    stack.append(("obj", d, key))
                    continue
            elif b == ord("["):
                if len(stack) >= self.max_depth:
                    raise _invalid(
                        f"{self.what} is not valid JSON: nesting deeper than {self.max_depth}"
                    )
                self.pos += 1
                self.charge(A_LIST)
                lst: list[Any] = []
                self._skip_ws()
                if self.pos < self.end and self.raw[self.pos] == ord("]"):
                    self.pos += 1
                    val = lst
                else:
                    stack.append(("arr", lst, None))
                    continue
            elif b == ord('"'):
                val = self._read_string()
            elif b == ord("t") and self.raw[self.pos : self.pos + 4] == b"true":
                self.pos += 4
                val = True
            elif b == ord("f") and self.raw[self.pos : self.pos + 5] == b"false":
                self.pos += 5
                val = False
            elif b == ord("n") and self.raw[self.pos : self.pos + 4] == b"null":
                self.pos += 4
                val = None
            elif b == ord("-") or ord("0") <= b <= ord("9"):
                val = self._read_number()
            else:
                self._check_utf8_at_pos()
                raise _invalid(
                    f"{self.what} is not valid JSON: unexpected token at byte {self.pos}"
                )

            # Attach ``val`` to the enclosing container, popping completed ones.
            while stack:
                kind, container, pending_key = stack[-1]
                if kind == "arr":
                    first = A_LIST_FIRST if not container else 0
                    self.charge(first + A_LIST_SLOT)
                    container.append(val)
                    self._skip_ws()
                    if self.pos >= self.end:
                        raise _invalid(f"{self.what} is not valid JSON: unterminated array")
                    c = self.raw[self.pos]
                    if c == ord(","):
                        self.pos += 1
                        break
                    if c == ord("]"):
                        self.pos += 1
                        val = container
                        stack.pop()
                        continue
                    raise _invalid(
                        f"{self.what} is not valid JSON: expected ',' or ']' at byte {self.pos}"
                    )
                assert pending_key is not None
                if pending_key in container:
                    raise _invalid(f"{self.what} has a duplicate key {show(pending_key)}")
                first = A_DICT_FIRST if not container else 0
                self.charge(first + A_DICT_ENTRY)
                container[pending_key] = val
                self._skip_ws()
                if self.pos >= self.end:
                    raise _invalid(f"{self.what} is not valid JSON: unterminated object")
                c = self.raw[self.pos]
                if c == ord(","):
                    self.pos += 1
                    nxt_key = self._read_key_colon()
                    stack[-1] = ("obj", container, nxt_key)
                    break
                if c == ord("}"):
                    self.pos += 1
                    val = container
                    stack.pop()
                    continue
                raise _invalid(
                    f"{self.what} is not valid JSON: expected ',' or '}}' at byte {self.pos}"
                )
            else:
                # Stack is empty: top-level object complete; check no trailing garbage.
                self._skip_ws()
                if self.pos != self.end:
                    raise _invalid(
                        f"{self.what} is not valid JSON: trailing data at byte {self.pos}"
                    )
                assert type(val) is dict
                return val


def _strict_json_object(raw: bytes, what: str, budget: WalkBudget | None = None) -> dict[str, Any]:
    max_alloc = ST_MAX_ALLOC_BYTES if budget is None else budget.max_alloc_units * ALLOC_UNIT
    return _JsonReader(raw, what, max_alloc).parse_object()


def _shape(v: object, where: str) -> tuple[int, ...]:
    if type(v) is not list or len(v) > MAX_RANK:
        raise _invalid(f"{where}: shape must be a list of at most {MAX_RANK} ints", where)
    for d in v:
        if type(d) is not int or d < 0 or d > MAX_OFFSET:
            raise _invalid(
                f"{where}: shape entries must be non-negative ints, got {show(v)}", where
            )
    return tuple(v)


def read_safetensors_header(
    fd: int, *, file: int = 0, budget: WalkBudget | None = None
) -> dict[str, TensorInfo]:
    """Parse and check the header of the safetensors file open on ``fd``.

    Returns one :class:`TensorInfo` per tensor (``file`` is copied into each). Refused,
    with :class:`~arah.errors.DonorError` (code ``donor.invalid`` or ``donor.budget``):
    a header length above :data:`ST_MAX_HEADER_BYTES` or past the end of the file,
    non-strict JSON (duplicate keys, NaN, deep nesting, oversized numbers), live structure
    exceeding :data:`ST_MAX_ALLOC_BYTES` (or ``budget``), entries without exactly
    ``dtype``/``shape``/``data_offsets``, unknown dtypes, ``nbytes != numel * itemsize``,
    and offsets that leave a gap, overlap, or do not end exactly at the end of the file.
    """
    try:
        size = os.fstat(fd).st_size
    except OSError as exc:
        raise DonorError(f"cannot stat the safetensors file: {exc}", code="donor.io") from None
    if size < 8:
        raise _invalid(f"the file is too short ({size} bytes) to be safetensors")
    (n,) = struct.unpack("<Q", pread_exact(fd, 8, 0, "the header length"))
    if n > ST_MAX_HEADER_BYTES:
        raise _invalid(
            f"the header claims {n} bytes, larger than the {ST_MAX_HEADER_BYTES}-byte limit"
        )
    if 8 + n > size:
        raise _invalid(f"the header claims {n} bytes, past the end of the {size}-byte file")
    if n > _PEEK_BYTES:
        _check_top_object_prefix(pread_exact(fd, _PEEK_BYTES, 8, "the header"), "the header")
    raw = pread_exact(fd, n, 8, "the header")
    header = _strict_json_object(raw, "the header", budget=budget)
    del raw  # release header bytes before building TensorInfo descriptors
    data_start = 8 + n
    data_len = size - data_start
    out: dict[str, TensorInfo] = {}
    spans: list[tuple[int, int, str]] = []
    # Pop entries as we convert them so header and out are never both fully resident.
    while header:
        name, e = header.popitem()
        if name == "__metadata__":
            if type(e) is not dict or any(type(v) is not str for v in e.values()):
                raise _invalid("__metadata__ must map strings to strings", "__metadata__")
            continue
        where = show(name)
        if type(e) is not dict or set(e) != _ENTRY_KEYS:
            got = sorted(e) if type(e) is dict else type(e).__name__
            raise _invalid(f"{where}: needs exactly the keys {sorted(_ENTRY_KEYS)}, got {got}")
        dt = e["dtype"]
        if type(dt) is not str or dt not in _ST_TO_DTYPE:
            raise _invalid(f"{where}: unknown dtype {show(dt)}", where)
        dtype = _ST_TO_DTYPE[dt]
        bits = _ST_DTYPE_BITS[dt]
        raw_shape = _shape(e["shape"], where)
        offs = e["data_offsets"]
        if (
            type(offs) is not list
            or len(offs) != 2
            or any(type(o) is not int for o in offs)
            or not 0 <= offs[0] <= offs[1] <= MAX_OFFSET
        ):
            raise _invalid(f"{where}: data_offsets must be [begin, end] with begin <= end", where)
        numel = 1
        for d in raw_shape:
            numel *= d
        nbytes = offs[1] - offs[0]
        if bits < 8:
            # Sub-byte packed safetensors dtype (e.g. OCP FP4 "F4", 4 bits/element, 2/byte).
            # Per the safetensors specification, shape counts logical elements, total bits
            # must end on an exact byte boundary, and data_offsets spans total_bits // 8 bytes.
            total_bits = numel * bits
            if total_bits % 8 != 0:
                raise _invalid(
                    f"{where}: sub-byte dtype {dt} with shape {list(raw_shape)} "
                    f"({total_bits} bits) does not end on a byte boundary",
                    where,
                )
            expected_nbytes = total_bits // 8
            if nbytes != expected_nbytes:
                raise _invalid(
                    f"{where}: data_offsets span {nbytes} bytes but shape {list(raw_shape)} of "
                    f"{dt} needs {expected_nbytes}",
                    where,
                )
            pack_factor = 8 // bits
            if raw_shape and raw_shape[-1] % pack_factor == 0:
                shape = (*raw_shape[:-1], raw_shape[-1] // pack_factor)
            else:
                shape = (nbytes,)
        else:
            expected_nbytes = numel * (bits // 8)
            if nbytes != expected_nbytes:
                raise _invalid(
                    f"{where}: data_offsets span {nbytes} bytes but shape {list(raw_shape)} of "
                    f"{dt} needs {expected_nbytes}",
                    where,
                )
            shape = raw_shape
        stride: list[int] = []
        acc = 1
        for d in reversed(shape):
            stride.append(acc)
            acc *= max(d, 1)
        out[name] = TensorInfo(
            name=name,
            dtype=dtype,
            shape=shape,
            file=file,
            offset=data_start + offs[0],
            nbytes=nbytes,
            stride=tuple(reversed(stride)),
            storage_key=name,
            extent_bytes=nbytes,  # contiguous: the view covers exactly its bytes
            raw_dtype=dt,
            raw_shape=raw_shape if bits < 8 else None,
        )
        spans.append((offs[0], offs[1], name))
    spans.sort()
    pos = 0
    for begin, end, name in spans:
        if begin < pos:
            raise _invalid(f"{show(name)} overlaps the tensor before it (data_offsets)", show(name))
        if begin > pos:
            raise _invalid(f"a gap of {begin - pos} bytes precedes {show(name)}", show(name))
        pos = end
    if pos > data_len:
        raise _invalid(f"the tensors end at {pos} bytes, past the end of the data ({data_len})")
    if pos < data_len:
        raise _invalid(f"{data_len - pos} trailing bytes after the last tensor")
    return out


def read_index(path: Path, *, budget: WalkBudget | None = None) -> SafetensorsIndex:
    """Read a ``*.safetensors.index.json`` (``{"metadata"?: {...}, "weight_map": {...}}``).

    Shard names must be plain file names ending in ``.safetensors`` (no directories, no
    ``..``); they are resolved next to the index.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(_PEEK_BYTES)
            if head:
                _check_top_object_prefix(head, "the index")
            if len(head) < _PEEK_BYTES:
                raw = head
            else:
                rest = f.read(MAX_INDEX_BYTES - len(head) + 1)
                raw = head + rest
    except OSError as exc:
        raise DonorError(f"cannot read the index {path.name}: {exc}", code="donor.io") from None
    if len(raw) > MAX_INDEX_BYTES:
        raise _invalid(f"the index is larger than {MAX_INDEX_BYTES} bytes")
    d = _strict_json_object(raw, "the index", budget=budget)
    del raw
    if "weight_map" not in d or not set(d) <= {"metadata", "weight_map"}:
        raise _invalid(
            f"the index needs the keys weight_map and optionally metadata, got {sorted(d)}"
        )
    if "metadata" in d and type(d["metadata"]) is not dict:
        raise _invalid("the index metadata must be a JSON object")
    wm = d["weight_map"]
    if type(wm) is not dict:
        raise _invalid("weight_map must be a JSON object")
    shards: list[Path] = []
    pos: dict[str, int] = {}
    out: dict[str, int] = {}
    for name, shard in wm.items():
        if type(shard) is not str or not _SHARD_NAME.fullmatch(shard) or ".." in shard:
            raise _invalid(f"weight_map[{show(name)}]: {show(shard)} is not a shard file name")
        if shard not in pos:
            pos[shard] = len(shards)
            shards.append(path.parent / shard)
        out[name] = pos[shard]
    return SafetensorsIndex(shards=tuple(shards), weight_map=out)
