// zllm — Zero-Loss LLM Engine Metal Shading Language (MSL) Kernel Library
// Native Apple Silicon GPU kernels for lossless compressed VRAM inference:
//   - gemv_bf16:    Baseline uncompressed BF16 GEMV
//   - gemv_lut4:    Lossless 4-bit Exp LUT + Escape (8-wide vectorized, -25% VRAM)
//   - gemv_huffman: Lossless Tile-Parallel Canonical Huffman (-32% VRAM, TG LUT + 32-bit bit-buf)
//   - decompress_huffman: Bit-exact GPU decompression verification kernel
//   - rmsnorm:      Fused RMSNorm
//   - silu_mul:     Fused SwiGLU (silu(gate) * up)
//   - vec_add:      Residual connection (y = a + b)

#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(uint16_t bits) {
    return as_type<float>(uint32_t(bits) << 16);
}

inline float reconstruct_bf16(uint8_t exp_val, uint8_t sm_val) {
    uint16_t bits = ((uint16_t(sm_val) & 0x80u) << 8)
                  | (uint16_t(exp_val) << 7)
                  | (uint16_t(sm_val) & 0x7Fu);
    return as_type<float>(uint32_t(bits) << 16);
}

inline float fast_bf16_shifted(uint32_t exp_shifted, uint8_t sm_val) {
    uint32_t f32 = ((uint32_t(sm_val) & 0x80u) << 24)
                 | exp_shifted
                 | ((uint32_t(sm_val) & 0x7Fu) << 16);
    return as_type<float>(f32);
}

// -------------------------------------------------------------------------
// 1. Baseline Uncompressed BF16 GEMV
// -------------------------------------------------------------------------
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
    uint k = tid_in_simd * 4;
    for (; k + 3 < K; k += 128) {
        ushort4 w4 = *(device const ushort4*)(w_row + k);
        float4  x4 = *(device const float4*)(x + k);
        acc += bf16_to_f32(w4.x) * x4.x
             + bf16_to_f32(w4.y) * x4.y
             + bf16_to_f32(w4.z) * x4.z
             + bf16_to_f32(w4.w) * x4.w;
    }
    for (; k < K; k += 32) {
        acc += bf16_to_f32(w_row[k]) * x[k];
    }
    acc = simd_sum(acc);
    if (tid_in_simd == 0) y[row] = acc;
}

// -------------------------------------------------------------------------
// 2. Lossless LUT4 + Escape GEMV (8-wide vectorized, -25% VRAM, ~93% speed)
// -------------------------------------------------------------------------
kernel void gemv_lut4(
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

    uint words_per_row = K >> 3;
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

        acc += ((c0 != 15u) ? fast_bf16_shifted(lut_s[c0], sm0.x) : 0.0f) * x0.x
             + ((c1 != 15u) ? fast_bf16_shifted(lut_s[c1], sm0.y) : 0.0f) * x0.y
             + ((c2 != 15u) ? fast_bf16_shifted(lut_s[c2], sm0.z) : 0.0f) * x0.z
             + ((c3 != 15u) ? fast_bf16_shifted(lut_s[c3], sm0.w) : 0.0f) * x0.w
             + ((c4 != 15u) ? fast_bf16_shifted(lut_s[c4], sm1.x) : 0.0f) * x1.x
             + ((c5 != 15u) ? fast_bf16_shifted(lut_s[c5], sm1.y) : 0.0f) * x1.y
             + ((c6 != 15u) ? fast_bf16_shifted(lut_s[c6], sm1.z) : 0.0f) * x1.z
             + ((c7 != 15u) ? fast_bf16_shifted(lut_s[c7], sm1.w) : 0.0f) * x1.w;
    }

    uint o_start = row_outlier_offsets[row];
    uint o_end   = row_outlier_offsets[row + 1];
    for (uint o = o_start + tid_in_simd; o < o_end; o += 32) {
        uint16_t col = outlier_cols[o];
        acc += reconstruct_bf16(outlier_exps[o], sm_row[col]) * x[col];
    }

    acc = simd_sum(acc);
    if (tid_in_simd == 0) y[row] = acc;
}

// -------------------------------------------------------------------------
// 3. Lossless Canonical Huffman GEMV (DFloat11-style, -32% VRAM)
// -------------------------------------------------------------------------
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
        uint32_t cur = (b_off == 0u) ? w0 : ((w0 << b_off) | (w1 >> (32u - b_off)));
        uint32_t nxt = w1 << b_off;
        uint nxt_bits = 32u - b_off;
        w_idx += 2u;

        for (uint i = 0; i < tile_size; i += 4) {
            uint k = k_base + i;
            uchar4 sm4 = *(device const uchar4*)(sm_row + k);
            float4 x4  = *(device const float4*)(x + k);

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
                        if (deficit > 0u) cur |= (nw >> (32u - deficit)); \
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
    if (tid_in_simd == 0) y[row] = acc;
}

// -------------------------------------------------------------------------
// 4. Bit-Exact Huffman Verification Kernel
// -------------------------------------------------------------------------
kernel void decompress_huffman(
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

// -------------------------------------------------------------------------
// 5. Fused GPU Transformer Primitives (RMSNorm, SwiGLU, Residual Add)
// -------------------------------------------------------------------------
kernel void rmsnorm(
    device const float* x     [[buffer(0)]],
    device const float* w     [[buffer(1)]],
    device float*       y     [[buffer(2)]],
    constant uint32_t&  N     [[buffer(3)]],
    constant float&     eps   [[buffer(4)]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tg_size              [[threads_per_threadgroup]]
) {
    threadgroup float partial[32];
    float ss = 0.0f;
    for (uint i = tid; i < N; i += tg_size) {
        float v = x[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31u) == 0u) partial[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (tid < 32u) {
        uint num_simds = (tg_size + 31u) >> 5;
        total = (tid < num_simds) ? partial[tid] : 0.0f;
        total = simd_sum(total);
        if (tid == 0u) partial[0] = rsqrt(total / float(N) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = partial[0];
    for (uint i = tid; i < N; i += tg_size) {
        y[i] = x[i] * inv_rms * w[i];
    }
}

kernel void silu_mul(
    device const float* gate  [[buffer(0)]],
    device const float* up    [[buffer(1)]],
    device float*       out   [[buffer(2)]],
    constant uint32_t&  N     [[buffer(3)]],
    uint tid                  [[thread_position_in_grid]]
) {
    if (tid >= N) return;
    float g = gate[tid];
    out[tid] = (g / (1.0f + exp(-g))) * up[tid];
}

kernel void vec_add(
    device const float* a     [[buffer(0)]],
    device const float* b     [[buffer(1)]],
    device float*       out   [[buffer(2)]],
    constant uint32_t&  N     [[buffer(3)]],
    uint tid                  [[thread_position_in_grid]]
) {
    if (tid >= N) return;
    out[tid] = a[tid] + b[tid];
}
