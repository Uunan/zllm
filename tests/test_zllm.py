"""
Automated Test Suite for zllm (Zero-Loss LLM Engine).
Verifies:
  1. Bit-for-bit lossless roundtrip for LUT4 and Canonical Huffman codecs
  2. Metal GPU GEMV exactness (gemv_bf16, gemv_lut4, gemv_huffman) vs FP32 reference
  3. Metal GPU fused primitives (rmsnorm, silu_mul, vec_add)
  4. Direct .safetensors mmap -> Metal VRAM streaming on real Qwen3.5-2B weights (if present)
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from zllm import (
    ZLLMConfig,
    MetalRuntime,
    SafetensorsMmapLoader,
    encode_lut4,
    decode_lut4_cpu,
    encode_huffman,
)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    return (f32.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def test_codecs_bit_exact():
    rng = np.random.default_rng(7)
    w_f32 = (rng.standard_normal((512, 512)) * 0.02).astype(np.float32)
    w_u16 = f32_to_bf16_u16(w_f32)

    # LUT4 bit-exactness
    t_lut4 = encode_lut4(w_u16)
    assert np.array_equal(w_u16, decode_lut4_cpu(t_lut4)), "LUT4 CPU decode mismatch!"
    assert t_lut4.bits_per_weight < 12.2, f"Unexpected LUT4 bpw: {t_lut4.bits_per_weight}"

    # Huffman GPU bit-exactness
    rt = MetalRuntime()
    t_huff = encode_huffman(w_u16, tile_size=128, max_bits=10)
    dec_gpu = rt.decompress_huffman_gpu(t_huff)
    assert np.array_equal(w_u16, dec_gpu), "Huffman GPU decode mismatch!"
    assert t_huff.bits_per_weight < 11.5, f"Unexpected Huffman bpw: {t_huff.bits_per_weight}"
    print("[PASS] test_codecs_bit_exact (LUT4 & Huffman 100% bit-for-bit lossless)")


def test_metal_gemv_kernels():
    rt = MetalRuntime()
    M, K = 1024, 1024
    rng = np.random.default_rng(99)
    w_u16 = f32_to_bf16_u16((rng.standard_normal((M, K)) * 0.02).astype(np.float32))
    x = rng.standard_normal(K).astype(np.float32)
    y_ref = bf16_u16_to_f32(w_u16) @ x

    buf_x = rt.make_buffer(x)
    buf_y = rt.make_empty_buffer(M * 4)

    # 1. BF16
    buf_w = rt.make_buffer(w_u16)
    rt.gemv_bf16(buf_w, buf_x, buf_y, M, K)
    y_bf16 = rt.read_buffer(buf_y, (M,), np.float32)
    assert np.max(np.abs(y_bf16 - y_ref)) < 1e-4

    # 2. LUT4
    t_lut4 = encode_lut4(w_u16)
    rt.gemv_lut4(rt.upload_lut4(t_lut4), buf_x, buf_y, M, K)
    y_lut4 = rt.read_buffer(buf_y, (M,), np.float32)
    assert np.max(np.abs(y_lut4 - y_bf16)) < 1e-5

    # 3. Huffman
    t_huff = encode_huffman(w_u16, tile_size=128, max_bits=10)
    rt.gemv_huffman(rt.upload_huffman(t_huff), buf_x, buf_y, M, K, t_huff.tile_size, t_huff.max_bits)
    y_huff = rt.read_buffer(buf_y, (M,), np.float32)
    assert np.max(np.abs(y_huff - y_bf16)) < 1e-5

    print("[PASS] test_metal_gemv_kernels (bf16, lut4, huffman match within <1e-5)")


def test_metal_fused_primitives():
    rt = MetalRuntime()
    N = 2048
    rng = np.random.default_rng(11)
    x = rng.standard_normal(N).astype(np.float32)
    w = rng.uniform(0.5, 1.5, N).astype(np.float32)
    b = rng.standard_normal(N).astype(np.float32)

    buf_x, buf_w, buf_b = rt.make_buffer(x), rt.make_buffer(w), rt.make_buffer(b)
    buf_out = rt.make_empty_buffer(N * 4)

    # RMSNorm
    rt.rmsnorm(buf_x, buf_w, buf_out, N, eps=1e-6)
    y_rms = rt.read_buffer(buf_out, (N,), np.float32)
    ref_rms = x / np.sqrt(np.mean(x * x) + 1e-6) * w
    assert np.max(np.abs(y_rms - ref_rms)) < 1e-5

    # SwiGLU (silu(x) * b)
    rt.silu_mul(buf_x, buf_b, buf_out, N)
    y_silu = rt.read_buffer(buf_out, (N,), np.float32)
    ref_silu = (x / (1.0 + np.exp(-x))) * b
    assert np.max(np.abs(y_silu - ref_silu)) < 1e-5

    # Residual vec_add
    rt.vec_add(buf_x, buf_b, buf_out, N)
    y_add = rt.read_buffer(buf_out, (N,), np.float32)
    assert np.max(np.abs(y_add - (x + b))) < 1e-6

    print("[PASS] test_metal_fused_primitives (rmsnorm, silu_mul, vec_add)")


def test_direct_safetensors_mmap():
    model_dir = "/Users/unan/Desktop/zip/models/Qwen3.5-2B"
    if not os.path.isdir(model_dir):
        print("[SKIP] test_direct_safetensors_mmap (local Qwen3.5-2B not found)")
        return

    rt = MetalRuntime()
    with SafetensorsMmapLoader(model_dir) as loader:
        tensors = [
            (n, s) for n, s in loader.list_bf16_2d_tensors()
            if s[1] % 128 == 0 and "visual" not in n and "lm_head" not in n
        ]
        assert len(tensors) > 0
        name, (M, K) = tensors[0]

        for codec in ("lut4", "huffman"):
            cfg = ZLLMConfig(codec=codec, tile_size=128, verify_bit_exact=True)
            gt = loader.load_to_vram(name, rt, cfg)
            assert gt.vram_savings_pct > 20.0, f"Expected >20% VRAM savings, got {gt.vram_savings_pct:.2f}%"
            print(
                f"[PASS] direct .safetensors mmap -> Metal VRAM ({codec}): "
                f"{name} {M}x{K} | -{gt.vram_savings_pct:.2f}% VRAM | 100% BIT-EXACT"
            )


if __name__ == "__main__":
    test_codecs_bit_exact()
    test_metal_gemv_kernels()
    test_metal_fused_primitives()
    test_direct_safetensors_mmap()
    print("\nALL zllm TESTS PASSED!")
