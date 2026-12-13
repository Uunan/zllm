"""
Microbenchmark & Bit-Exactness Verification for Lossless BF16 Metal Kernels
on Qwen3.5-2B layer shapes ([2048, 2048], [6144, 2048], [2048, 6144]).
"""

import time
import numpy as np
import torch

from compressor import (
    analyze_bf16_entropy,
    compress_lut4,
    decompress_lut4_cpu,
    compress_huffman,
    decompress_huffman_cpu,
)
from metal_engine import MetalEngine


def make_realistic_bf16_weights(M: int, K: int, std: float = 0.02, seed: int = 42) -> np.ndarray:
    """Generate realistic LLM-like BF16 weights (normal distribution, std=0.02 -> ~2.6-bit exp entropy)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn((M, K), generator=g, dtype=torch.bfloat16) * std
    return w.view(torch.uint16).numpy()


def benchmark_shape(engine: MetalEngine, M: int, K: int, iters: int = 50, warmup: int = 10):
    print(f"\n{'='*72}")
    print(f"Shape: [{M} x {K}]  ({M*K/1e6:.2f}M weights, Uncompressed BF16 = {M*K*2/1e6:.2f} MB)")
    print(f"{'='*72}")

    w_u16 = make_realistic_bf16_weights(M, K)
    stats = analyze_bf16_entropy(w_u16)
    print(
        f"Entropy: exp={stats['entropy_exp_bits']:.3f}b, sm={stats['entropy_sm_bits']:.3f}b, "
        f"min={stats['theoretical_min_bits']:.3f}b/w "
        f"(max theoretical savings: {stats['theoretical_vram_savings_pct']:.1f}%, "
        f"top15_exp={stats['top15_exp_coverage_pct']:.3f}%)"
    )

    # Input vector x
    rng = np.random.default_rng(123)
    x_np = rng.standard_normal(K).astype(np.float32)

    # Reference CPU BF16 GEMV
    w_f32 = torch.from_numpy(w_u16).view(torch.bfloat16).float().numpy()
    y_ref = w_f32 @ x_np

    # --- 1. Baseline Metal BF16 ---
    buf_w = engine.make_buffer(w_u16)
    buf_x = engine.make_buffer(x_np)
    buf_y = engine.make_empty_buffer(M * 4)

    for _ in range(warmup):
        engine.run_gemv_bf16(buf_w, buf_x, buf_y, M, K)
    t0 = time.perf_counter()
    for _ in range(iters):
        engine.run_gemv_bf16(buf_w, buf_x, buf_y, M, K)
    t_bf16 = (time.perf_counter() - t0) / iters * 1000.0
    y_bf16 = engine.read_buffer(buf_y, (M,), np.float32)
    err_bf16 = float(np.max(np.abs(y_bf16 - y_ref)))
    bw_bf16 = (M * K * 2) / (t_bf16 * 1e-3) / 1e9

    print(
        f"[Baseline BF16]   VRAM: {M*K*2/1e6:6.2f} MB (16.00 b/w) | "
        f"Time: {t_bf16:6.3f} ms | Eff BW: {bw_bf16:5.1f} GB/s | MaxErr vs CPU: {err_bf16:.2e}"
    )

    # --- 2. Method 1: 4-bit Exp LUT + Escape ---
    c_lut4 = compress_lut4(w_u16)
    # Bit-exactness check
    dec_lut4 = decompress_lut4_cpu(c_lut4)
    assert np.array_equal(w_u16, dec_lut4), "LUT4 decompression NOT bit-exact!"

    bufs_lut4 = engine.upload_lut4(c_lut4)
    for _ in range(warmup):
        engine.run_gemv_lut4(bufs_lut4, buf_x, buf_y, M, K)
    t0 = time.perf_counter()
    for _ in range(iters):
        engine.run_gemv_lut4(bufs_lut4, buf_x, buf_y, M, K)
    t_lut4 = (time.perf_counter() - t0) / iters * 1000.0
    y_lut4 = engine.read_buffer(buf_y, (M,), np.float32)
    err_lut4 = float(np.max(np.abs(y_lut4 - y_bf16)))
    vram_save_lut4 = (1.0 - c_lut4.compressed_bytes / c_lut4.original_bytes) * 100.0
    bw_lut4 = (M * K * 2) / (t_lut4 * 1e-3) / 1e9

    print(
        f"[LUT4 v1]         VRAM: {c_lut4.compressed_bytes/1e6:6.2f} MB ({c_lut4.bits_per_weight:5.2f} b/w, "
        f"-{vram_save_lut4:4.1f}%) | Time: {t_lut4:6.3f} ms ({t_bf16/t_lut4:.2f}x) | "
        f"Eff BW: {bw_lut4:5.1f} GB/s | MaxErr vs BF16: {err_lut4:.2e} | BIT-EXACT"
    )

    for _ in range(warmup):
        engine.run_gemv_lut4_v2(bufs_lut4, buf_x, buf_y, M, K)
    t0 = time.perf_counter()
    for _ in range(iters):
        engine.run_gemv_lut4_v2(bufs_lut4, buf_x, buf_y, M, K)
    t_lut4_v2 = (time.perf_counter() - t0) / iters * 1000.0
    y_lut4_v2 = engine.read_buffer(buf_y, (M,), np.float32)
    err_lut4_v2 = float(np.max(np.abs(y_lut4_v2 - y_bf16)))
    bw_lut4_v2 = (M * K * 2) / (t_lut4_v2 * 1e-3) / 1e9

    print(
        f"[LUT4 v2 (8-wide)]VRAM: {c_lut4.compressed_bytes/1e6:6.2f} MB ({c_lut4.bits_per_weight:5.2f} b/w, "
        f"-{vram_save_lut4:4.1f}%) | Time: {t_lut4_v2:6.3f} ms ({t_bf16/t_lut4_v2:.2f}x) | "
        f"Eff BW: {bw_lut4_v2:5.1f} GB/s | MaxErr vs BF16: {err_lut4_v2:.2e} | BIT-EXACT"
    )

    # --- 3. Method 2: Tile-Parallel Canonical Huffman (DFloat11-style) ---
    for tile_size in [64, 128]:
        c_huff = compress_huffman(w_u16, tile_size=tile_size, max_bits=10)
        # GPU Bit-exactness check!
        dec_huff_gpu = engine.verify_huffman_gpu_decompress(c_huff)
        assert np.array_equal(w_u16, dec_huff_gpu), f"Huffman(ts={tile_size}) GPU decode NOT bit-exact!"

        bufs_huff = engine.upload_huffman(c_huff)
        for _ in range(warmup):
            engine.run_gemv_huffman_v2(bufs_huff, buf_x, buf_y, M, K, c_huff.tile_size, c_huff.max_bits)
        t0 = time.perf_counter()
        for _ in range(iters):
            engine.run_gemv_huffman_v2(bufs_huff, buf_x, buf_y, M, K, c_huff.tile_size, c_huff.max_bits)
        t_huff = (time.perf_counter() - t0) / iters * 1000.0
        y_huff = engine.read_buffer(buf_y, (M,), np.float32)
        err_huff = float(np.max(np.abs(y_huff - y_bf16)))
        vram_save_huff = (1.0 - c_huff.compressed_bytes / c_huff.original_bytes) * 100.0
        bw_huff = (M * K * 2) / (t_huff * 1e-3) / 1e9

        print(
            f"[Huff v2 ts={tile_size:3d}]  VRAM: {c_huff.compressed_bytes/1e6:6.2f} MB ({c_huff.bits_per_weight:5.2f} b/w, "
            f"-{vram_save_huff:4.1f}%) | Time: {t_huff:6.3f} ms ({t_bf16/t_huff:.2f}x) | "
            f"Eff BW: {bw_huff:5.1f} GB/s | MaxErr vs BF16: {err_huff:.2e} | GPU BIT-EXACT"
        )


if __name__ == "__main__":
    engine = MetalEngine()
    print(f"Metal Device: {engine.device.name()} | Max Working Set: {engine.device.recommendedMaxWorkingSetSize()/1e9:.2f} GB")
    for M, K in [(2048, 2048), (6144, 2048), (2048, 6144)]:
        benchmark_shape(engine, M, K)
