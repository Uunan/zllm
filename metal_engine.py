"""
Apple Silicon Metal GPU Engine for Lossless Compressed LLM Inference.

Implements fused on-the-fly decompression + GEMV (y = W @ x) Metal Shading Language (MSL) kernels:
  1. gemv_bf16:    Baseline uncompressed BF16 (16 bits/weight)
  2. gemv_lut4:    4-bit Exponent LUT + Escape + 8-bit SM (~12 bits/weight, 25% VRAM reduction)
  3. gemv_huffman: Tile-parallel Canonical Huffman on Exponents + 8-bit SM (~10.8-11.2 bits/weight, ~30% VRAM reduction)
                   Uses threadgroup shared memory for the 10-bit direct Huffman LUT (2 KB total)
                   and a 64-bit register bit-buffer for low-overhead decoding.
"""

import ctypes
import time
from typing import Tuple
import numpy as np
import Metal

from compressor import CompressedLUT4, CompressedHuffman


MSL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

inline float bf16_bits_to_float(uint16_t bits) {
    uint32_t f32 = uint32_t(bits) << 16;
    return as_type<float>(f32);
}

inline float reconstruct_bf16(uint8_t exp_val, uint8_t sm_val) {
    uint16_t bits = ((uint16_t(sm_val) & 0x80u) << 8)
                  | (uint16_t(exp_val) << 7)
                  | (uint16_t(sm_val) & 0x7Fu);
    return as_type<float>(uint32_t(bits) << 16);
}

// =========================================================================
// 1. Baseline Uncompressed BF16 GEMV: y[M] = W[M, K] @ x[K]
//    One SIMD-group (32 threads) per output row.
// =========================================================================
kernel void gemv_bf16(
    device const uint16_t* W   [[buffer(0)]],
    device const float*    x   [[buffer(1)]],
    device float*          y   [[buffer(2)]],
    constant uint32_t&     M   [[buffer(3)]],
    constant uint32_t&     K   [[buffer(4)]],
    uint tid_in_simd           [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]],
    uint tg_id                 [[threadgroup_position_in_grid]],
    uint simds_per_tg          [[simdgroups_per_threadgroup]]
) {
    uint row = tg_id * simds_per_tg + simd_id;
    if (row >= M) return;

    device const uint16_t* w_row = W + row * K;
    float acc = 0.0f;
    // Vectorized 4-wide loop for high memory throughput
    uint k = tid_in_simd * 4;
    uint stride = 32 * 4;
    for (; k + 3 < K; k += stride) {
        ushort4 w4 = *(device const ushort4*)(w_row + k);
        float4 x4 = *(device const float4*)(x + k);
        acc += bf16_bits_to_float(w4.x) * x4.x
             + bf16_bits_to_float(w4.y) * x4.y
             + bf16_bits_to_float(w4.z) * x4.z
             + bf16_bits_to_float(w4.w) * x4.w;
    }
    for (; k < K; k += 32) {
        acc += bf16_bits_to_float(w_row[k]) * x[k];
    }
    acc = simd_sum(acc);
    if (tid_in_simd == 0) {
        y[row] = acc;
    }
}

// =========================================================================
// 2. Method 1: 4-bit Exponent LUT + Sparse Escape GEMV (12 bits/weight)
//    One SIMD-group (32 threads) per output row.
//    Each thread processes 2 weights per byte of exp_packed (4 weights per iter).
// =========================================================================
kernel void gemv_lut4(
    device const uint8_t*  sm                  [[buffer(0)]],
    device const uint8_t*  exp_packed          [[buffer(1)]],
    device const uint8_t*  lut                 [[buffer(2)]],
    device const uint32_t* row_outlier_offsets [[buffer(3)]],
    device const uint16_t* outlier_cols        [[buffer(4)]],
    device const uint8_t*  outlier_exps        [[buffer(5)]],
    device const float*    x                   [[buffer(6)]],
    device float*          y                   [[buffer(7)]],
    constant uint32_t&     M                   [[buffer(8)]],
    constant uint32_t&     K                   [[buffer(9)]],
    uint tid_in_simd                           [[thread_index_in_simdgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]],
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint simds_per_tg                          [[simdgroups_per_threadgroup]]
) {
    uint row = tg_id * simds_per_tg + simd_id;
    if (row >= M) return;

    // Load 16-byte LUT into registers
    uint8_t local_lut[16];
    for (uint i = 0; i < 16; ++i) local_lut[i] = lut[i];

    uint half_K = K >> 1;
    device const uint8_t* sm_row = sm + row * K;
    device const uint8_t* ep_row = exp_packed + row * half_K;

    float acc = 0.0f;
    // Each thread processes 2 bytes of exp_packed (4 weights) per iteration
    for (uint bk = tid_in_simd * 2; bk + 1 < half_K; bk += 64) {
        uint8_t b0 = ep_row[bk];
        uint8_t b1 = ep_row[bk + 1];
        uint k = bk * 2;
        uchar4 sm4 = *(device const uchar4*)(sm_row + k);
        float4 x4  = *(device const float4*)(x + k);

        uint8_t c0 = b0 & 0x0Fu;
        uint8_t c1 = b0 >> 4;
        uint8_t c2 = b1 & 0x0Fu;
        uint8_t c3 = b1 >> 4;

        // If code == 15 (escape), local_lut[15] == 0; we will correct outliers below.
        // To avoid adding the wrong contribution for escape codes, mask with (c != 15).
        float w0 = (c0 != 15u) ? reconstruct_bf16(local_lut[c0], sm4.x) : 0.0f;
        float w1 = (c1 != 15u) ? reconstruct_bf16(local_lut[c1], sm4.y) : 0.0f;
        float w2 = (c2 != 15u) ? reconstruct_bf16(local_lut[c2], sm4.z) : 0.0f;
        float w3 = (c3 != 15u) ? reconstruct_bf16(local_lut[c3], sm4.w) : 0.0f;

        acc += w0 * x4.x + w1 * x4.y + w2 * x4.z + w3 * x4.w;
    }

    // Handle sparse outliers for this row (typically 0 to a few per row)
    uint o_start = row_outlier_offsets[row];
    uint o_end   = row_outlier_offsets[row + 1];
    for (uint o = o_start + tid_in_simd; o < o_end; o += 32) {
        uint16_t col = outlier_cols[o];
        uint8_t exp_val = outlier_exps[o];
        uint8_t sm_val  = sm_row[col];
        acc += reconstruct_bf16(exp_val, sm_val) * x[col];
    }

    acc = simd_sum(acc);
    if (tid_in_simd == 0) {
        y[row] = acc;
    }
}

// =========================================================================
// 3. Method 2: Tile-Parallel Canonical Huffman GEMV (DFloat11-style)
//    One SIMD-group (32 threads) per output row.
//    Each thread decodes independent tiles of `tile_size` weights along K.
//    Direct 10-bit Huffman LUT (1024 entries = 2 KB) cached in threadgroup memory!
// =========================================================================
kernel void gemv_huffman(
    device const uint8_t*  sm               [[buffer(0)]],
    device const uint32_t* bitstream        [[buffer(1)]],
    device const uint32_t* tile_bit_offsets [[buffer(2)]],
    device const uint8_t*  lut_sym          [[buffer(3)]],
    device const uint8_t*  lut_len          [[buffer(4)]],
    device const float*    x                [[buffer(5)]],
    device float*          y                [[buffer(6)]],
    constant uint32_t&     M                [[buffer(7)]],
    constant uint32_t&     K                [[buffer(8)]],
    constant uint32_t&     tile_size        [[buffer(9)]],
    constant uint32_t&     max_bits         [[buffer(10)]],
    uint tid_in_tg                          [[thread_index_in_threadgroup]],
    uint tg_size                            [[threads_per_threadgroup]],
    uint tid_in_simd                        [[thread_index_in_simdgroup]],
    uint simd_id                            [[simdgroup_index_in_threadgroup]],
    uint tg_id                              [[threadgroup_position_in_grid]],
    uint simds_per_tg                       [[simdgroups_per_threadgroup]]
) {
    // Cooperatively load Huffman LUT into fast threadgroup shared memory
    threadgroup uint8_t s_sym[1024];
    threadgroup uint8_t s_len[1024];
    uint lut_n = 1u << max_bits;
    for (uint i = tid_in_tg; i < lut_n; i += tg_size) {
        s_sym[i] = lut_sym[i];
        s_len[i] = lut_len[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tg_id * simds_per_tg + simd_id;
    if (row >= M) return;

    uint tiles_per_row = K / tile_size;
    uint row_tile_base = row * tiles_per_row;
    device const uint8_t* sm_row = sm + row * K;
    uint mask = lut_n - 1u;
    uint shift_base = 64u - max_bits;

    float acc = 0.0f;
    for (uint t = tid_in_simd; t < tiles_per_row; t += 32) {
        uint bit_pos = tile_bit_offsets[row_tile_base + t];
        uint k_base  = t * tile_size;

        // Initialize 64-bit register bit-buffer
        uint w_idx = bit_pos >> 5;
        uint b_off = bit_pos & 31u;
        uint64_t buf = (uint64_t(bitstream[w_idx]) << 32) | uint64_t(bitstream[w_idx + 1]);
        buf <<= b_off;
        uint bits_left = 64u - b_off;
        w_idx += 2u;

        for (uint i = 0; i < tile_size; ++i) {
            if (bits_left < 32u) {
                uint32_t next_w = bitstream[w_idx++];
                buf |= uint64_t(next_w) << (32u - bits_left);
                bits_left += 32u;
            }
            uint peek = uint(buf >> shift_base) & mask;
            uint8_t exp_val = s_sym[peek];
            uint8_t clen    = s_len[peek];
            buf <<= clen;
            bits_left -= clen;

            uint k = k_base + i;
            acc += reconstruct_bf16(exp_val, sm_row[k]) * x[k];
        }
    }

    acc = simd_sum(acc);
    if (tid_in_simd == 0) {
        y[row] = acc;
    }
}

// =========================================================================
// 4. Exact Decompression Verification Kernel (for bit-exactness test)
// =========================================================================
kernel void decompress_huffman_only(
    device const uint8_t*  sm               [[buffer(0)]],
    device const uint32_t* bitstream        [[buffer(1)]],
    device const uint32_t* tile_bit_offsets [[buffer(2)]],
    device const uint8_t*  lut_sym          [[buffer(3)]],
    device const uint8_t*  lut_len          [[buffer(4)]],
    device uint16_t*       out_bf16         [[buffer(5)]],
    constant uint32_t&     num_tiles        [[buffer(6)]],
    constant uint32_t&     tile_size        [[buffer(7)]],
    constant uint32_t&     max_bits         [[buffer(8)]],
    uint tid                                [[thread_position_in_grid]]
) {
    if (tid >= num_tiles) return;
    uint bit_pos = tile_bit_offsets[tid];
    uint base = tid * tile_size;
    uint mask = (1u << max_bits) - 1u;
    uint shift_base = 64u - max_bits;

    uint w_idx = bit_pos >> 5;
    uint b_off = bit_pos & 31u;
    uint64_t buf = (uint64_t(bitstream[w_idx]) << 32) | uint64_t(bitstream[w_idx + 1]);
    buf <<= b_off;
    uint bits_left = 64u - b_off;
    w_idx += 2u;

    for (uint i = 0; i < tile_size; ++i) {
        if (bits_left < 32u) {
            uint32_t next_w = bitstream[w_idx++];
            buf |= uint64_t(next_w) << (32u - bits_left);
            bits_left += 32u;
        }
        uint peek = uint(buf >> shift_base) & mask;
        uint8_t exp_val = lut_sym[peek];
        uint8_t clen    = lut_len[peek];
        buf <<= clen;
        bits_left -= clen;

        uint8_t sm_val = sm[base + i];
        out_bf16[base + i] = ((uint16_t(sm_val) & 0x80u) << 8)
                           | (uint16_t(exp_val) << 7)
                           | (uint16_t(sm_val) & 0x7Fu);
    }
}

// =========================================================================
// 5. Method 1 v2: Vectorized 8-wide LUT4 + Pre-shifted FP32 Exponent LUT
// =========================================================================
inline float fast_bf16_from_shifted_exp(uint32_t exp_shifted, uint8_t sm_val) {
    uint32_t f32 = ((uint32_t(sm_val) & 0x80u) << 24)
                 | exp_shifted
                 | ((uint32_t(sm_val) & 0x7Fu) << 16);
    return as_type<float>(f32);
}

kernel void gemv_lut4_v2(
    device const uint8_t*  sm                  [[buffer(0)]],
    device const uint32_t* exp_packed32        [[buffer(1)]],
    device const uint8_t*  lut                 [[buffer(2)]],
    device const uint32_t* row_outlier_offsets [[buffer(3)]],
    device const uint16_t* outlier_cols        [[buffer(4)]],
    device const uint8_t*  outlier_exps        [[buffer(5)]],
    device const float*    x                   [[buffer(6)]],
    device float*          y                   [[buffer(7)]],
    constant uint32_t&     M                   [[buffer(8)]],
    constant uint32_t&     K                   [[buffer(9)]],
    uint tid_in_simd                           [[thread_index_in_simdgroup]],
    uint simd_id                               [[simdgroup_index_in_threadgroup]],
    uint tg_id                                 [[threadgroup_position_in_grid]],
    uint simds_per_tg                          [[simdgroups_per_threadgroup]]
) {
    uint row = tg_id * simds_per_tg + simd_id;
    if (row >= M) return;

    uint32_t lut_s[16];
    for (uint i = 0; i < 15; ++i) lut_s[i] = uint32_t(lut[i]) << 23;
    lut_s[15] = 0u;

    uint words_per_row = K >> 3; // 8 weights per uint32
    device const uint8_t*  sm_row = sm + row * K;
    device const uint32_t* ep_row = exp_packed32 + row * words_per_row;

    float acc = 0.0f;
    for (uint wk = tid_in_simd; wk < words_per_row; wk += 32) {
        uint32_t p = ep_row[wk];
        uint k = wk << 3;
        uchar4 sm0 = *(device const uchar4*)(sm_row + k);
        uchar4 sm1 = *(device const uchar4*)(sm_row + k + 4);
        float4 x0  = *(device const float4*)(x + k);
        float4 x1  = *(device const float4*)(x + k + 4);

        uint c0 = (p      ) & 0xFu;
        uint c1 = (p >>  4) & 0xFu;
        uint c2 = (p >>  8) & 0xFu;
        uint c3 = (p >> 12) & 0xFu;
        uint c4 = (p >> 16) & 0xFu;
        uint c5 = (p >> 20) & 0xFu;
        uint c6 = (p >> 24) & 0xFu;
        uint c7 = (p >> 28) & 0xFu;

        acc += ((c0 != 15u) ? fast_bf16_from_shifted_exp(lut_s[c0], sm0.x) : 0.0f) * x0.x
             + ((c1 != 15u) ? fast_bf16_from_shifted_exp(lut_s[c1], sm0.y) : 0.0f) * x0.y
             + ((c2 != 15u) ? fast_bf16_from_shifted_exp(lut_s[c2], sm0.z) : 0.0f) * x0.z
             + ((c3 != 15u) ? fast_bf16_from_shifted_exp(lut_s[c3], sm0.w) : 0.0f) * x0.w
             + ((c4 != 15u) ? fast_bf16_from_shifted_exp(lut_s[c4], sm1.x) : 0.0f) * x1.x
             + ((c5 != 15u) ? fast_bf16_from_shifted_exp(lut_s[c5], sm1.y) : 0.0f) * x1.y
             + ((c6 != 15u) ? fast_bf16_from_shifted_exp(lut_s[c6], sm1.z) : 0.0f) * x1.z
             + ((c7 != 15u) ? fast_bf16_from_shifted_exp(lut_s[c7], sm1.w) : 0.0f) * x1.w;
    }

    uint o_start = row_outlier_offsets[row];
    uint o_end   = row_outlier_offsets[row + 1];
    for (uint o = o_start + tid_in_simd; o < o_end; o += 32) {
        uint16_t col = outlier_cols[o];
        acc += reconstruct_bf16(outlier_exps[o], sm_row[col]) * x[col];
    }

    acc = simd_sum(acc);
    if (tid_in_simd == 0) {
        y[row] = acc;
    }
}

// =========================================================================
// 6. Method 2 v2: Optimized Huffman GEMV
//    - Single packed uint16_t threadgroup LUT: (exp << 8) | len
//    - Pure 32-bit bit-buffer (avoids slow 64-bit shifts on M1 ALU)
//    - 4-wide unrolled uchar4/float4 loads
// =========================================================================
kernel void gemv_huffman_v2(
    device const uint8_t*  sm               [[buffer(0)]],
    device const uint32_t* bitstream        [[buffer(1)]],
    device const uint32_t* tile_bit_offsets [[buffer(2)]],
    device const uint8_t*  lut_sym          [[buffer(3)]],
    device const uint8_t*  lut_len          [[buffer(4)]],
    device const float*    x                [[buffer(5)]],
    device float*          y                [[buffer(6)]],
    constant uint32_t&     M                [[buffer(7)]],
    constant uint32_t&     K                [[buffer(8)]],
    constant uint32_t&     tile_size        [[buffer(9)]],
    constant uint32_t&     max_bits         [[buffer(10)]],
    uint tid_in_tg                          [[thread_index_in_threadgroup]],
    uint tg_size                            [[threads_per_threadgroup]],
    uint tid_in_simd                        [[thread_index_in_simdgroup]],
    uint simd_id                            [[simdgroup_index_in_threadgroup]],
    uint tg_id                              [[threadgroup_position_in_grid]],
    uint simds_per_tg                       [[simdgroups_per_threadgroup]]
) {
    threadgroup uint16_t s_lut[1024];
    uint lut_n = 1u << max_bits;
    for (uint i = tid_in_tg; i < lut_n; i += tg_size) {
        s_lut[i] = (uint16_t(lut_sym[i]) << 8) | uint16_t(lut_len[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = tg_id * simds_per_tg + simd_id;
    if (row >= M) return;

    uint tiles_per_row = K / tile_size;
    uint row_tile_base = row * tiles_per_row;
    device const uint8_t* sm_row = sm + row * K;
    uint shift32 = 32u - max_bits;

    float acc = 0.0f;
    for (uint t = tid_in_simd; t < tiles_per_row; t += 32) {
        uint bit_pos = tile_bit_offsets[row_tile_base + t];
        uint k_base  = t * tile_size;

        uint w_idx = bit_pos >> 5;
        uint b_off = bit_pos & 31u;
        uint32_t w0 = bitstream[w_idx];
        uint32_t w1 = bitstream[w_idx + 1];
        // Current 32-bit window aligned at MSB, plus remaining bits in next_w
        uint32_t cur = (b_off == 0u) ? w0 : ((w0 << b_off) | (w1 >> (32u - b_off)));
        uint32_t nxt = w1 << b_off;
        uint nxt_bits = 32u - b_off;
        w_idx += 2u;

        for (uint i = 0; i < tile_size; i += 4) {
            uint k = k_base + i;
            uchar4 sm4 = *(device const uchar4*)(sm_row + k);
            float4 x4  = *(device const float4*)(x + k);

            // Decode 4 symbols using 32-bit operations
            #define DECODE_ONE(OUT_EXP) \
                { \
                    uint16_t entry = s_lut[cur >> shift32]; \
                    OUT_EXP = uint8_t(entry >> 8); \
                    uint clen = uint(entry & 0xFFu); \
                    cur = (cur << clen) | (nxt >> (32u - clen)); \
                    nxt <<= clen; \
                    if (nxt_bits <= clen) { \
                        uint deficit = clen - nxt_bits; \
                        uint32_t nw = bitstream[w_idx++]; \
                        if (deficit > 0u) { \
                            cur |= (nw >> (32u - deficit)); \
                        } \
                        nxt = nw << deficit; \
                        nxt_bits = 32u - deficit; \
                    } else { \
                        nxt_bits -= clen; \
                    } \
                }

            uint8_t e0, e1, e2, e3;
            DECODE_ONE(e0);
            DECODE_ONE(e1);
            DECODE_ONE(e2);
            DECODE_ONE(e3);
            #undef DECODE_ONE

            acc += reconstruct_bf16(e0, sm4.x) * x4.x
                 + reconstruct_bf16(e1, sm4.y) * x4.y
                 + reconstruct_bf16(e2, sm4.z) * x4.z
                 + reconstruct_bf16(e3, sm4.w) * x4.w;
        }
    }

    acc = simd_sum(acc);
    if (tid_in_simd == 0) {
        y[row] = acc;
    }
}
"""


class MetalEngine:
    """Manages Apple M1 Metal device, compiled kernels, and VRAM buffers."""

    def __init__(self):
        self.device = Metal.MTLCreateSystemDefaultDevice()
        if self.device is None:
            raise RuntimeError("No Metal GPU device found")
        self.queue = self.device.newCommandQueue()
        lib, err = self.device.newLibraryWithSource_options_error_(MSL_SOURCE, None, None)
        if err is not None:
            raise RuntimeError(f"Metal shader compilation failed: {err}")
        self.lib = lib
        self.psos = {}
        for name in [
            "gemv_bf16",
            "gemv_lut4",
            "gemv_lut4_v2",
            "gemv_huffman",
            "gemv_huffman_v2",
            "decompress_huffman_only",
        ]:
            fn = lib.newFunctionWithName_(name)
            pso, err = self.device.newComputePipelineStateWithFunction_error_(fn, None)
            if err is not None:
                raise RuntimeError(f"Pipeline creation failed for {name}: {err}")
            self.psos[name] = pso

    def make_buffer(self, arr: np.ndarray):
        """Allocate a Metal shared-memory VRAM buffer from a contiguous numpy array."""
        arr = np.ascontiguousarray(arr)
        nbytes = max(arr.nbytes, 4)
        if arr.nbytes == 0:
            return self.device.newBufferWithLength_options_(4, Metal.MTLResourceStorageModeShared)
        return self.device.newBufferWithBytes_length_options_(
            arr.tobytes(), nbytes, Metal.MTLResourceStorageModeShared
        )

    def make_empty_buffer(self, nbytes: int):
        return self.device.newBufferWithLength_options_(max(nbytes, 4), Metal.MTLResourceStorageModeShared)

    @staticmethod
    def read_buffer(buf, shape, dtype) -> np.ndarray:
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.frombuffer(buf.contents().as_buffer(nbytes), dtype=dtype).reshape(shape).copy()

    def _dispatch_gemv(self, pso_name: str, buffers, constants, M: int, simds_per_tg: int = 4):
        pso = self.psos[pso_name]
        cb = self.queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(pso)
        idx = 0
        for b in buffers:
            enc.setBuffer_offset_atIndex_(b, 0, idx)
            idx += 1
        for c in constants:
            val = ctypes.c_uint32(c)
            enc.setBytes_length_atIndex_(bytes(val), 4, idx)
            idx += 1

        threads_per_tg = simds_per_tg * 32
        num_tgs = (M + simds_per_tg - 1) // simds_per_tg
        enc.dispatchThreadgroups_threadsPerThreadgroup_(
            Metal.MTLSizeMake(num_tgs, 1, 1),
            Metal.MTLSizeMake(threads_per_tg, 1, 1),
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

    def run_gemv_bf16(self, buf_w, buf_x, buf_y, M: int, K: int):
        self._dispatch_gemv("gemv_bf16", [buf_w, buf_x, buf_y], [M, K], M)

    def run_gemv_lut4(self, bufs, buf_x, buf_y, M: int, K: int):
        self._dispatch_gemv("gemv_lut4", list(bufs) + [buf_x, buf_y], [M, K], M)

    def run_gemv_lut4_v2(self, bufs, buf_x, buf_y, M: int, K: int):
        self._dispatch_gemv("gemv_lut4_v2", list(bufs) + [buf_x, buf_y], [M, K], M)

    def run_gemv_huffman(self, bufs, buf_x, buf_y, M: int, K: int, tile_size: int, max_bits: int):
        self._dispatch_gemv(
            "gemv_huffman",
            list(bufs) + [buf_x, buf_y],
            [M, K, tile_size, max_bits],
            M,
        )

    def run_gemv_huffman_v2(self, bufs, buf_x, buf_y, M: int, K: int, tile_size: int, max_bits: int):
        self._dispatch_gemv(
            "gemv_huffman_v2",
            list(bufs) + [buf_x, buf_y],
            [M, K, tile_size, max_bits],
            M,
        )

    def upload_lut4(self, c: CompressedLUT4):
        return (
            self.make_buffer(c.sm),
            self.make_buffer(c.exp_packed),
            self.make_buffer(c.lut),
            self.make_buffer(c.row_outlier_offsets),
            self.make_buffer(c.outlier_cols),
            self.make_buffer(c.outlier_exps),
        )

    def upload_huffman(self, c: CompressedHuffman):
        return (
            self.make_buffer(c.sm),
            self.make_buffer(c.bitstream),
            self.make_buffer(c.tile_bit_offsets),
            self.make_buffer(c.lut_sym),
            self.make_buffer(c.lut_len),
        )

    def verify_huffman_gpu_decompress(self, c: CompressedHuffman) -> np.ndarray:
        bufs = self.upload_huffman(c)
        M, K = c.shape
        out_buf = self.make_empty_buffer(M * K * 2)
        num_tiles = len(c.tile_bit_offsets)
        cb = self.queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(self.psos["decompress_huffman_only"])
        for i, b in enumerate(bufs):
            enc.setBuffer_offset_atIndex_(b, 0, i)
        enc.setBuffer_offset_atIndex_(out_buf, 0, 5)
        for j, val in enumerate([num_tiles, c.tile_size, c.max_bits]):
            enc.setBytes_length_atIndex_(bytes(ctypes.c_uint32(val)), 4, 6 + j)
        tg = 64
        grid = ((num_tiles + tg - 1) // tg) * tg
        enc.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSizeMake(grid, 1, 1),
            Metal.MTLSizeMake(tg, 1, 1),
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        return self.read_buffer(out_buf, (M, K), np.uint16)
