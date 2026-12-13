"""
Lossless BF16 Weight Compression Algorithms for On-the-Fly GPU Kernel Decompression.

BF16 layout (16 bits): [sign: 1 bit (bit 15)] [exponent: 8 bits (bits 14..7)] [mantissa: 7 bits (bits 6..0)]
We split each BF16 uint16 into:
  - exp (uint8): (w >> 7) & 0xFF
  - sm  (uint8): ((w >> 8) & 0x80) | (w & 0x7F)   # bit 7 = sign, bits 6..0 = mantissa
Reconstruction (exact bit-for-bit):
  w = ((uint16(sm) & 0x80) << 8) | (uint16(exp) << 7) | (uint16(sm) & 0x7F)

Supported lossless methods:
  1. exp_lut4_escape: 4-bit exponent LUT (15 most frequent exponents + escape=15 for rare outliers).
     - Packed 2 exponents per byte -> 12 bits/weight (+ tiny outlier table).
     - O(1) random access, near-branchless GPU decode.
  2. huffman_tile: Canonical Huffman coding on exponents, partitioned into independent fixed-size
     tiles (e.g., 64 or 128 weights per tile) for massively parallel GPU decoding (DFloat11-style).
     - ~10.5 - 11.2 bits/weight (~30-34% VRAM reduction).
     - Fast 2-level or direct LUT (max code len <= 12) in Metal threadgroup memory.
"""

import heapq
import math
from dataclasses import dataclass
from typing import Dict, Tuple, Optional
import numpy as np


def split_bf16(w_u16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split uint16 BF16 array into (exp: uint8, sm: uint8)."""
    exp = ((w_u16 >> 7) & 0xFF).astype(np.uint8)
    sm = (((w_u16 >> 8) & 0x80) | (w_u16 & 0x7F)).astype(np.uint8)
    return exp, sm


def merge_bf16(exp: np.ndarray, sm: np.ndarray) -> np.ndarray:
    """Reconstruct exact uint16 BF16 array from (exp: uint8, sm: uint8)."""
    e16 = exp.astype(np.uint16)
    s16 = sm.astype(np.uint16)
    return ((s16 & 0x80) << 8) | (e16 << 7) | (s16 & 0x7F)


def analyze_bf16_entropy(w_u16: np.ndarray) -> Dict[str, float]:
    """Compute Shannon entropy of exponent, sign+mantissa, and full 16-bit BF16."""
    n = w_u16.size
    exp, sm = split_bf16(w_u16)

    def _entropy(arr: np.ndarray, bins: int) -> float:
        counts = np.bincount(arr.ravel(), minlength=bins)
        probs = counts[counts > 0] / n
        return float(-np.sum(probs * np.log2(probs)))

    h_exp = _entropy(exp, 256)
    h_sm = _entropy(sm, 256)
    unique_exp = int(np.count_nonzero(np.bincount(exp.ravel(), minlength=256)))

    # Coverage of top-15 and top-31 exponents
    exp_counts = np.bincount(exp.ravel(), minlength=256)
    sorted_counts = np.sort(exp_counts)[::-1]
    top15_cov = float(sorted_counts[:15].sum() / n)
    top31_cov = float(sorted_counts[:31].sum() / n)

    return {
        "num_weights": int(n),
        "unique_exponents": unique_exp,
        "entropy_exp_bits": h_exp,
        "entropy_sm_bits": h_sm,
        "theoretical_min_bits": h_exp + h_sm,
        "theoretical_compression_ratio": 16.0 / (h_exp + h_sm),
        "theoretical_vram_savings_pct": (1.0 - (h_exp + h_sm) / 16.0) * 100.0,
        "top15_exp_coverage_pct": top15_cov * 100.0,
        "top31_exp_coverage_pct": top31_cov * 100.0,
    }


# ---------------------------------------------------------------------------
# Method 1: 4-bit Exponent LUT + Escape (12 bits/weight + sparse outliers)
# ---------------------------------------------------------------------------
@dataclass
class CompressedLUT4:
    shape: Tuple[int, int]          # (out_features, in_features)
    sm: np.ndarray                  # uint8 [M, K] (8 bits/weight)
    exp_packed: np.ndarray          # uint8 [M, K // 2] (4 bits/weight, 2 per byte)
    lut: np.ndarray                 # uint8 [16] (entries 0..14 = top-15 exps, 15 = escape)
    # Per-row outlier CSR for exact lossless reconstruction of rare exponents
    row_outlier_offsets: np.ndarray # uint32 [M + 1]
    outlier_cols: np.ndarray        # uint16 [num_outliers]
    outlier_exps: np.ndarray        # uint8  [num_outliers]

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
    def original_bytes(self) -> int:
        return self.shape[0] * self.shape[1] * 2

    @property
    def bits_per_weight(self) -> float:
        return (self.compressed_bytes * 8.0) / (self.shape[0] * self.shape[1])


def compress_lut4(w_u16: np.ndarray) -> CompressedLUT4:
    """Losslessly compress 2D uint16 BF16 weight matrix [M, K] (K even) using 4-bit Exp LUT + Escape."""
    assert w_u16.ndim == 2 and w_u16.dtype == np.uint16
    M, K = w_u16.shape
    assert K % 2 == 0, "K must be even for 4-bit packing"

    exp, sm = split_bf16(w_u16)
    counts = np.bincount(exp.ravel(), minlength=256)
    top15 = np.argsort(counts)[::-1][:15].astype(np.uint8)

    lut = np.zeros(16, dtype=np.uint8)
    lut[:15] = top15

    # Map each exponent 0..255 -> 0..14 or 15 (escape)
    inv_lut = np.full(256, 15, dtype=np.uint8)
    for idx, e_val in enumerate(top15):
        inv_lut[e_val] = idx

    codes = inv_lut[exp]  # uint8 [M, K] with values in 0..15
    # Pack 2 x 4-bit codes per byte: low nibble = even col, high nibble = odd col
    exp_packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)

    # Extract outliers (codes == 15) in CSR format per row
    escape_mask = (codes == 15)
    row_counts = escape_mask.sum(axis=1, dtype=np.uint32)
    row_outlier_offsets = np.zeros(M + 1, dtype=np.uint32)
    np.cumsum(row_counts, out=row_outlier_offsets[1:])

    rows, cols = np.nonzero(escape_mask)
    outlier_cols = cols.astype(np.uint16)
    outlier_exps = exp[rows, cols].astype(np.uint8)

    return CompressedLUT4(
        shape=(M, K),
        sm=np.ascontiguousarray(sm),
        exp_packed=np.ascontiguousarray(exp_packed),
        lut=lut,
        row_outlier_offsets=row_outlier_offsets,
        outlier_cols=np.ascontiguousarray(outlier_cols),
        outlier_exps=np.ascontiguousarray(outlier_exps),
    )


def decompress_lut4_cpu(c: CompressedLUT4) -> np.ndarray:
    """Reference CPU decompressor for CompressedLUT4 (for exactness verification)."""
    M, K = c.shape
    codes = np.empty((M, K), dtype=np.uint8)
    codes[:, 0::2] = c.exp_packed & 0x0F
    codes[:, 1::2] = (c.exp_packed >> 4) & 0x0F
    exp = c.lut[codes]
    # Patch outliers
    for r in range(M):
        s, e = int(c.row_outlier_offsets[r]), int(c.row_outlier_offsets[r + 1])
        if s < e:
            exp[r, c.outlier_cols[s:e]] = c.outlier_exps[s:e]
    return merge_bf16(exp, c.sm)


# ---------------------------------------------------------------------------
# Method 2: Canonical Huffman on Exponents (DFloat11-style, Tile-Parallel)
# ---------------------------------------------------------------------------
def build_length_limited_huffman(counts: np.ndarray, max_bits: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build Canonical Huffman code lengths (capped at max_bits) and codes for 256 symbols.
    Returns:
      code_lengths: uint8[256] (0 if symbol unused)
      codes: uint32[256] (MSB-first canonical Huffman code)
    """
    symbols = np.nonzero(counts)[0]
    if len(symbols) == 0:
        return np.zeros(256, dtype=np.uint8), np.zeros(256, dtype=np.uint32)
    if len(symbols) == 1:
        lengths = np.zeros(256, dtype=np.uint8)
        codes = np.zeros(256, dtype=np.uint32)
        lengths[symbols[0]] = 1
        codes[symbols[0]] = 0
        return lengths, codes

    # Standard Huffman tree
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

    # Length-limiting to max_bits via Kraft inequality adjustment
    if lengths.max() > max_bits:
        # Clamp and fix Kraft sum <= 2^max_bits
        lengths = np.minimum(lengths, max_bits)
        # Sort active symbols by frequency descending (shorter codes for more frequent)
        active = sorted(symbols.tolist(), key=lambda x: (-int(counts[x]), x))
        kraft_max = 1 << max_bits
        while True:
            kraft = sum(1 << (max_bits - int(lengths[s])) for s in active)
            if kraft <= kraft_max:
                break
            # Increase length of least frequent symbol with length < max_bits
            for s in reversed(active):
                if lengths[s] < max_bits:
                    lengths[s] += 1
                    break

    # Assign canonical codes (MSB-first)
    active_sorted = sorted(symbols.tolist(), key=lambda s: (int(lengths[s]), s))
    codes = np.zeros(256, dtype=np.uint32)
    code = 0
    prev_len = int(lengths[active_sorted[0]])
    for s in active_sorted:
        cur_len = int(lengths[s])
        code <<= (cur_len - prev_len)
        codes[s] = code
        code += 1
        prev_len = cur_len

    return lengths.astype(np.uint8), codes


@dataclass
class CompressedHuffman:
    shape: Tuple[int, int]          # (M, K)
    tile_size: int                  # weights per independent tile (e.g. 64)
    max_bits: int                   # max Huffman code length (<= 12)
    sm: np.ndarray                  # uint8 [M, K] (8 bits/weight)
    bitstream: np.ndarray           # uint32 [num_words] (packed Huffman bits, MSB-first per 32-bit word)
    tile_bit_offsets: np.ndarray    # uint32 [num_tiles] (starting bit offset in bitstream for each tile)
    lut_sym: np.ndarray             # uint8  [1 << max_bits] (direct lookup: top max_bits -> symbol)
    lut_len: np.ndarray             # uint8  [1 << max_bits] (direct lookup: top max_bits -> code length)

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
    def original_bytes(self) -> int:
        return self.shape[0] * self.shape[1] * 2

    @property
    def bits_per_weight(self) -> float:
        return (self.compressed_bytes * 8.0) / (self.shape[0] * self.shape[1])


def compress_huffman(w_u16: np.ndarray, tile_size: int = 64, max_bits: int = 10) -> CompressedHuffman:
    """
    Losslessly compress 2D uint16 BF16 weight matrix [M, K] using Canonical Huffman on exponents.
    Each tile of `tile_size` weights has an entry in `tile_bit_offsets` for parallel GPU decoding.
    `max_bits` <= 10 keeps the direct decode LUT at just 2 KB (fits easily in Metal threadgroup memory!).
    """
    assert w_u16.ndim == 2 and w_u16.dtype == np.uint16
    M, K = w_u16.shape
    assert K % tile_size == 0, f"K={K} must be divisible by tile_size={tile_size}"

    exp, sm = split_bf16(w_u16)
    counts = np.bincount(exp.ravel(), minlength=256)
    lengths, codes = build_length_limited_huffman(counts, max_bits=max_bits)

    # Build direct decode LUT of size 2^max_bits
    lut_size = 1 << max_bits
    lut_sym = np.zeros(lut_size, dtype=np.uint8)
    lut_len = np.zeros(lut_size, dtype=np.uint8)
    for sym in range(256):
        l = int(lengths[sym])
        if l > 0:
            c = int(codes[sym])
            shift = max_bits - l
            start = c << shift
            end = (c + 1) << shift
            lut_sym[start:end] = sym
            lut_len[start:end] = l

    # Vectorized bit-packing!
    flat_exp = exp.ravel()
    elem_lens = lengths[flat_exp].astype(np.uint64)
    elem_codes = codes[flat_exp].astype(np.uint64)

    # Compute bit offset of every element
    cum_bits = np.empty(flat_exp.size + 1, dtype=np.uint64)
    cum_bits[0] = 0
    np.cumsum(elem_lens, out=cum_bits[1:])

    total_bits = int(cum_bits[-1])
    num_tiles = flat_exp.size // tile_size
    tile_bit_offsets = cum_bits[0:flat_exp.size:tile_size].astype(np.uint32)

    # Pack bits into uint32 array (MSB-first within each 32-bit word)
    # Add 2 extra padding words so GPU 64-bit peek never reads out of bounds
    num_words = (total_bits + 31) // 32 + 2
    bitstream = np.zeros(num_words, dtype=np.uint32)

    bit_pos = cum_bits[:-1]
    word_idx = (bit_pos >> 5).astype(np.int64)
    bit_in_word = (bit_pos & 31).astype(np.uint64)

    # Shift code to MSB-aligned position inside a 64-bit container spanning (word_idx, word_idx+1)
    # Top 32 bits go to word_idx, bottom 32 bits go to word_idx + 1
    shift64 = 64 - bit_in_word - elem_lens
    shifted = elem_codes << shift64
    hi = (shifted >> 32).astype(np.uint32)
    lo = (shifted & 0xFFFFFFFF).astype(np.uint32)

    np.bitwise_or.at(bitstream, word_idx, hi)
    np.bitwise_or.at(bitstream, word_idx + 1, lo)

    return CompressedHuffman(
        shape=(M, K),
        tile_size=tile_size,
        max_bits=max_bits,
        sm=np.ascontiguousarray(sm),
        bitstream=bitstream,
        tile_bit_offsets=tile_bit_offsets,
        lut_sym=lut_sym,
        lut_len=lut_len,
    )


def decompress_huffman_cpu(c: CompressedHuffman) -> np.ndarray:
    """Reference CPU decompressor for CompressedHuffman (verifies bit-exactness)."""
    M, K = c.shape
    total = M * K
    exp_out = np.empty(total, dtype=np.uint8)
    bs = c.bitstream
    max_bits = c.max_bits
    mask = (1 << max_bits) - 1
    lut_sym = c.lut_sym
    lut_len = c.lut_len
    ts = c.tile_size

    for t in range(len(c.tile_bit_offsets)):
        bit_pos = int(c.tile_bit_offsets[t])
        base = t * ts
        for i in range(ts):
            w_idx = bit_pos >> 5
            b_off = bit_pos & 31
            val64 = (int(bs[w_idx]) << 32) | int(bs[w_idx + 1])
            peek = (val64 >> (64 - b_off - max_bits)) & mask
            exp_out[base + i] = lut_sym[peek]
            bit_pos += int(lut_len[peek])

    return merge_bf16(exp_out.reshape(M, K), c.sm)
