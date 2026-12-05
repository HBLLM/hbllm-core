"""BLAKE3 cryptographic substrate with native PyO3 acceleration and pure-Python fallback."""

from __future__ import annotations

import struct
from collections.abc import Sequence

try:
    from hbllm_hcir_graph import blake3_hash as _native_blake3_hash
except ImportError:
    _native_blake3_hash = None

# ═══════════════════════════════════════════════════════════════════════════
# BLAKE3 Substrate (Native PyO3 + Pure-Python Spec Parity Fallback)
# ═══════════════════════════════════════════════════════════════════════════

_BLAKE3_IV: tuple[int, ...] = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)
_BLAKE3_MSG_PERM: tuple[int, ...] = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_B3_CHUNK_START = 1 << 0
_B3_CHUNK_END = 1 << 1
_B3_PARENT = 1 << 2
_B3_ROOT = 1 << 3
_B3_BLOCK_LEN = 64
_B3_CHUNK_LEN = 1024
_MASK32 = 0xFFFFFFFF


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & _MASK32


def _b3_g(st: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    st[a] = (st[a] + st[b] + mx) & _MASK32
    st[d] = _rotr32(st[d] ^ st[a], 16)
    st[c] = (st[c] + st[d]) & _MASK32
    st[b] = _rotr32(st[b] ^ st[c], 12)
    st[a] = (st[a] + st[b] + my) & _MASK32
    st[d] = _rotr32(st[d] ^ st[a], 8)
    st[c] = (st[c] + st[d]) & _MASK32
    st[b] = _rotr32(st[b] ^ st[c], 7)


def _b3_round(st: list[int], m: Sequence[int]) -> None:
    _b3_g(st, 0, 4, 8, 12, m[0], m[1])
    _b3_g(st, 1, 5, 9, 13, m[2], m[3])
    _b3_g(st, 2, 6, 10, 14, m[4], m[5])
    _b3_g(st, 3, 7, 11, 15, m[6], m[7])
    _b3_g(st, 0, 5, 10, 15, m[8], m[9])
    _b3_g(st, 1, 6, 11, 12, m[10], m[11])
    _b3_g(st, 2, 7, 8, 13, m[12], m[13])
    _b3_g(st, 3, 4, 9, 14, m[14], m[15])


def _b3_compress(
    cv: tuple[int, ...], block_words: list[int], counter: int, block_len: int, flags: int
) -> list[int]:
    st = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        _BLAKE3_IV[0],
        _BLAKE3_IV[1],
        _BLAKE3_IV[2],
        _BLAKE3_IV[3],
        counter & _MASK32,
        (counter >> 32) & _MASK32,
        block_len,
        flags,
    ]
    m = list(block_words)
    for round_idx in range(7):
        _b3_round(st, m)
        if round_idx < 6:
            m = [m[i] for i in _BLAKE3_MSG_PERM]
    for i in range(8):
        st[i] ^= st[i + 8]
        st[i + 8] ^= cv[i]
    return st


def _b3_words_from_bytes(block: bytes) -> list[int]:
    padded = block + b"\x00" * (_B3_BLOCK_LEN - len(block))
    return list(struct.unpack("<16I", padded))


def _b3_parent_output(
    left_cv: tuple[int, ...], right_cv: tuple[int, ...]
) -> tuple[tuple[int, ...], list[int], int, int, int]:
    return _BLAKE3_IV, list(left_cv) + list(right_cv), 0, _B3_BLOCK_LEN, _B3_PARENT


def _b3_chunk_compress(chunk: bytes, chunk_counter: int, is_root: bool) -> tuple[int, ...]:
    cv = _BLAKE3_IV
    n = len(chunk)
    offset = 0
    blocks_compressed = 0
    while True:
        block = chunk[offset : offset + _B3_BLOCK_LEN]
        is_first = blocks_compressed == 0
        is_last = offset + _B3_BLOCK_LEN >= n
        flags = (
            (_B3_CHUNK_START if is_first else 0)
            | (_B3_CHUNK_END if is_last else 0)
            | (_B3_ROOT if (is_root and is_last) else 0)
        )
        words = _b3_words_from_bytes(block)
        out = _b3_compress(cv, words, chunk_counter, len(block), flags)
        if is_last:
            return tuple(out[:8])
        cv = tuple(out[:8])
        blocks_compressed += 1
        offset += _B3_BLOCK_LEN


def _py_blake3_hex(data: bytes) -> str:
    """Pure-Python BLAKE3 (32-byte digest) matching `hbllm_hcir_graph.blake3_hash`."""
    total_len = len(data)
    if total_len <= _B3_CHUNK_LEN:
        cv = _b3_chunk_compress(data, 0, is_root=True)
        return struct.pack("<8I", *cv).hex()

    cv_stack: list[tuple[int, ...]] = []
    chunk_counter = 0
    pos = 0
    while pos + _B3_CHUNK_LEN < total_len:
        chunk_cv = _b3_chunk_compress(data[pos : pos + _B3_CHUNK_LEN], chunk_counter, is_root=False)
        chunk_counter += 1
        total_chunks = chunk_counter
        while total_chunks & 1 == 0:
            left_cv = cv_stack.pop()
            p_cv, p_words, p_ctr, p_len, p_flags = _b3_parent_output(left_cv, chunk_cv)
            chunk_cv = tuple(_b3_compress(p_cv, p_words, p_ctr, p_len, p_flags)[:8])
            total_chunks >>= 1
        cv_stack.append(chunk_cv)
        pos += _B3_CHUNK_LEN

    last_cv = _b3_chunk_compress(data[pos:], chunk_counter, is_root=False)
    while len(cv_stack) > 1:
        left_cv = cv_stack.pop()
        p_cv, p_words, p_ctr, p_len, p_flags = _b3_parent_output(left_cv, last_cv)
        last_cv = tuple(_b3_compress(p_cv, p_words, p_ctr, p_len, p_flags)[:8])
    left_cv = cv_stack.pop()
    p_cv, p_words, p_ctr, p_len, p_flags = _b3_parent_output(left_cv, last_cv)
    root_cv = tuple(_b3_compress(p_cv, p_words, p_ctr, p_len, p_flags | _B3_ROOT)[:8])
    return struct.pack("<8I", *root_cv).hex()


def blake3_hex(data: bytes) -> str:
    """Compute a 64-character BLAKE3 hex digest using the Rust substrate or Python fallback."""
    if _native_blake3_hash is not None:
        return str(_native_blake3_hash(data))
    return _py_blake3_hex(data)
