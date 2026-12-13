"""
zllm.codecs — Pluggable Lossless BF16 Weight Codecs.

Splits BFloat16 (1 sign | 8 exponent | 7 mantissa) into:
  - exp (uint8): 8-bit exponent (low entropy ~2.5-2.7 bits in trained LLMs)
  - sm  (uint8): 1-bit sign + 7-bit mantissa (high entropy ~7.7-8.0 bits)
"""

import heapq
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np


def split_bf16(w_u16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    exp = ((w_u16 >> 7) & 0xFF).astype(np.uint8)
    sm = (((w_u16 >> 8) & 0x80) | (w_u16 & 0x7F)).astype(np.uint8)
    return exp, sm


def merge_bf16(exp: np.ndarray, sm: np.ndarray) -> np.ndarray:
    e16 = exp.astype(np.uint16)
    s16 = sm.astype(np.uint16)
    return ((s16 & 0x80) << 8) | (e16 << 7) | (s16 & 0x7F)


def analyze_entropy(w_u16: np.ndarray) -> Dict[str, float]:
    n = w_u16.size
    exp, sm = split_bf16(w_u16)

    def _h(arr: np.ndarray) -> float:
        c = np.bincount(arr.ravel(), minlength=256)
        p = c[c > 0] / n
        return float(-np.sum(p * np.log2(p)))

    h_exp = _h(exp)
    h_sm = _h(sm)
    exp_counts = np.bincount(exp.ravel(), minlength=256)
    sorted_c = np.sort(exp_counts)[::-1]
    return {
        "num_weights": int(n),
        "unique_exponents": int(np.count_nonzero(exp_counts)),
        "entropy_exp_bits": h_exp,
        "entropy_sm_bits": h_sm,
        "theoretical_min_bits": h_exp + h_sm,
        "theoretical_savings_pct": (1.0 - (h_exp + h_sm) / 16.0) * 100.0,
        "top15_coverage_pct": float(sorted_c[:15].sum() / n * 100.0),
    }


@dataclass
class LUT4Tensor:
    shape: Tuple[int, int]
    sm: np.ndarray
    exp_packed: np.ndarray
    lut: np.ndarray
    row_outlier_offsets: np.ndarray
    outlier_cols: np.ndarray
    outlier_exps: np.ndarray

    @property
    def original_bytes(self) -> int:
        return self.shape[0] * self.shape[1] * 2

    @property
    def compressed_bytes(self) -> int:
        return (
            self.sm.nbytes
            + self.exp_packed.nbytes
            + self.lut.nbytes
            + self.row_outlier_offsets.nbytes
            + self.outlier_cols.nbytes
            + self.outlier_exps.nbytes
        )

    @property
    def bits_per_weight(self) -> float:
        return (self.compressed_bytes * 8.0) / (self.shape[0] * self.shape[1])


def encode_lut4(w_u16: np.ndarray) -> LUT4Tensor:
    assert w_u16.ndim == 2 and w_u16.dtype == np.uint16
    M, K = w_u16.shape
    assert K % 8 == 0, f"K={K} must be divisible by 8 for 8-wide vectorized LUT4 kernel"

    exp, sm = split_bf16(w_u16)
    counts = np.bincount(exp.ravel(), minlength=256)
    top15 = np.argsort(counts)[::-1][:15].astype(np.uint8)

    lut = np.zeros(16, dtype=np.uint8)
    lut[:15] = top15

    inv_lut = np.full(256, 15, dtype=np.uint8)
    for idx, e_val in enumerate(top15):
        inv_lut[e_val] = idx

    codes = inv_lut[exp]
    exp_packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)

    escape_mask = codes == 15
    row_counts = escape_mask.sum(axis=1, dtype=np.uint32)
    row_outlier_offsets = np.zeros(M + 1, dtype=np.uint32)
    np.cumsum(row_counts, out=row_outlier_offsets[1:])

    rows, cols = np.nonzero(escape_mask)
    return LUT4Tensor(
        shape=(M, K),
        sm=np.ascontiguousarray(sm),
        exp_packed=np.ascontiguousarray(exp_packed),
        lut=lut,
        row_outlier_offsets=row_outlier_offsets,
        outlier_cols=np.ascontiguousarray(cols.astype(np.uint16)),
        outlier_exps=np.ascontiguousarray(exp[rows, cols].astype(np.uint8)),
    )


def decode_lut4_cpu(t: LUT4Tensor) -> np.ndarray:
    M, K = t.shape
    codes = np.empty((M, K), dtype=np.uint8)
    codes[:, 0::2] = t.exp_packed & 0x0F
    codes[:, 1::2] = (t.exp_packed >> 4) & 0x0F
    exp = t.lut[codes]
    for r in range(M):
        s, e = int(t.row_outlier_offsets[r]), int(t.row_outlier_offsets[r + 1])
        if s < e:
            exp[r, t.outlier_cols[s:e]] = t.outlier_exps[s:e]
    return merge_bf16(exp, t.sm)


def _build_canonical_huffman(counts: np.ndarray, max_bits: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    symbols = np.nonzero(counts)[0]
    if len(symbols) == 0:
        return np.zeros(256, dtype=np.uint8), np.zeros(256, dtype=np.uint32)
    if len(symbols) == 1:
        lengths = np.zeros(256, dtype=np.uint8)
        codes = np.zeros(256, dtype=np.uint32)
        lengths[symbols[0]] = 1
        return lengths, codes

    heap = [(int(counts[s]), int(s), None, None) for s in symbols]
    heapq.heapify(heap)
    uid = 256
    while len(heap) > 1:
        f1, s1, l1, r1 = heapq.heappop(heap)
        f2, s2, l2, r2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, uid, (s1, l1, r1), (s2, l2, r2)))
        uid += 1

    lengths = np.zeros(256, dtype=np.int32)

    def _walk(node, depth):
        sym, left, right = node
        if left is None and right is None:
            lengths[sym] = max(1, depth)
        else:
            _walk(left, depth + 1)
            _walk(right, depth + 1)

    _, s, l, r = heap[0]
    _walk((s, l, r), 0)

    if lengths.max() > max_bits:
        lengths = np.minimum(lengths, max_bits)
        active = sorted(symbols.tolist(), key=lambda x: (-int(counts[x]), x))
        kraft_max = 1 << max_bits
        while sum(1 << (max_bits - int(lengths[s])) for s in active) > kraft_max:
            for s in reversed(active):
                if lengths[s] < max_bits:
                    lengths[s] += 1
                    break

    active_sorted = sorted(symbols.tolist(), key=lambda s: (int(lengths[s]), s))
    codes = np.zeros(256, dtype=np.uint32)
    code = 0
    prev_len = int(lengths[active_sorted[0]])
    for s in active_sorted:
        cur_len = int(lengths[s])
        code <<= cur_len - prev_len
        codes[s] = code
        code += 1
        prev_len = cur_len
    return lengths.astype(np.uint8), codes


@dataclass
class HuffmanTensor:
    shape: Tuple[int, int]
    tile_size: int
    max_bits: int
    sm: np.ndarray
    bitstream: np.ndarray
    tile_bit_offsets: np.ndarray
    lut_sym: np.ndarray
    lut_len: np.ndarray

    @property
    def original_bytes(self) -> int:
        return self.shape[0] * self.shape[1] * 2

    @property
    def compressed_bytes(self) -> int:
        return (
            self.sm.nbytes
            + self.bitstream.nbytes
            + self.tile_bit_offsets.nbytes
            + self.lut_sym.nbytes
            + self.lut_len.nbytes
        )

    @property
    def bits_per_weight(self) -> float:
        return (self.compressed_bytes * 8.0) / (self.shape[0] * self.shape[1])


def encode_huffman(w_u16: np.ndarray, tile_size: int = 128, max_bits: int = 10) -> HuffmanTensor:
    assert w_u16.ndim == 2 and w_u16.dtype == np.uint16
    M, K = w_u16.shape
    assert K % tile_size == 0, f"K={K} must be divisible by tile_size={tile_size}"

    exp, sm = split_bf16(w_u16)
    counts = np.bincount(exp.ravel(), minlength=256)
    lengths, codes = _build_canonical_huffman(counts, max_bits=max_bits)

    lut_size = 1 << max_bits
    lut_sym = np.zeros(lut_size, dtype=np.uint8)
    lut_len = np.zeros(lut_size, dtype=np.uint8)
    for sym in range(256):
        l = int(lengths[sym])
        if l > 0:
            c = int(codes[sym])
            shift = max_bits - l
            lut_sym[c << shift : (c + 1) << shift] = sym
            lut_len[c << shift : (c + 1) << shift] = l

    flat_exp = exp.ravel()
    elem_lens = lengths[flat_exp].astype(np.uint64)
    elem_codes = codes[flat_exp].astype(np.uint64)

    cum_bits = np.empty(flat_exp.size + 1, dtype=np.uint64)
    cum_bits[0] = 0
    np.cumsum(elem_lens, out=cum_bits[1:])

    total_bits = int(cum_bits[-1])
    tile_bit_offsets = cum_bits[0 : flat_exp.size : tile_size].astype(np.uint32)

    num_words = (total_bits + 31) // 32 + 2
    bitstream = np.zeros(num_words, dtype=np.uint32)

    bit_pos = cum_bits[:-1]
    word_idx = (bit_pos >> 5).astype(np.int64)
    bit_in_word = (bit_pos & 31).astype(np.uint64)

    shifted = elem_codes << (64 - bit_in_word - elem_lens)
    np.bitwise_or.at(bitstream, word_idx, (shifted >> 32).astype(np.uint32))
    np.bitwise_or.at(bitstream, word_idx + 1, (shifted & 0xFFFFFFFF).astype(np.uint32))

    return HuffmanTensor(
        shape=(M, K),
        tile_size=tile_size,
        max_bits=max_bits,
        sm=np.ascontiguousarray(sm),
        bitstream=bitstream,
        tile_bit_offsets=tile_bit_offsets,
        lut_sym=lut_sym,
        lut_len=lut_len,
    )
