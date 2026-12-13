"""
zllm.cli — Command-Line Interface for zllm (Zero-Loss LLM Engine).

Commands:
  zllm info   <model_dir>                     Inspect .safetensors BF16 tensors & Shannon entropy
  zllm bench  <model_dir> [--codec lut4|...]  Direct mmap -> Metal VRAM lossless benchmark (no GGUF)
  zllm verify <model_dir> [--codec lut4|...]  Bit-for-bit lossless verification on real model layers
"""

import argparse
import time
import numpy as np

from zllm.codecs import analyze_entropy
from zllm.config import ZLLMConfig
from zllm.loader import SafetensorsMmapLoader
from zllm.metal_runtime import MetalRuntime


def cmd_info(args):
    with SafetensorsMmapLoader(args.model_dir) as loader:
        tensors = loader.list_bf16_2d_tensors()
        total_bytes = sum(m * k * 2 for _, (m, k) in tensors)
        print(f"Model directory: {args.model_dir}")
        print(f"BF16 2D tensors: {len(tensors)} ({total_bytes / 1e6:.2f} MB uncompressed)")
        print("\nSample Shannon Entropy Analysis (first 5 tensors):")
        for name, shape in tensors[:5]:
            w = loader.read_bf16_view(name)
            st = analyze_entropy(w)
            print(
                f"  {name:55s} {str(shape):14s} | "
                f"exp={st['entropy_exp_bits']:.2f}b sm={st['entropy_sm_bits']:.2f}b | "
                f"max_save={st['theoretical_savings_pct']:.1f}% | top15={st['top15_coverage_pct']:.2f}%"
            )


def cmd_bench(args):
    cfg = ZLLMConfig(codec=args.codec, tile_size=args.tile_size, verify_bit_exact=args.verify)
    rt = MetalRuntime()
    print(f"zllm v0.1.0 | Device: {rt.device_name} ({rt.max_vram_gb:.2f} GB VRAM) | Codec: {cfg.codec}")

    with SafetensorsMmapLoader(args.model_dir) as loader:
        tensors = [
            (n, s) for n, s in loader.list_bf16_2d_tensors()
            if s[1] % max(cfg.tile_size, 8) == 0
            and not any(p in n for p in cfg.skip_layer_patterns)
        ]
        if args.limit > 0:
            tensors = tensors[: args.limit]

        print(f"Streaming {len(tensors)} BF16 tensors directly from .safetensors mmap -> Metal VRAM...")
        t0 = time.perf_counter()
        gpu_tensors = [loader.load_to_vram(n, rt, cfg) for n, _ in tensors]
        load_s = time.perf_counter() - t0

        orig_mb = sum(t.original_bytes for t in gpu_tensors) / 1e6
        vram_mb = sum(t.vram_bytes for t in gpu_tensors) / 1e6
        save_pct = (1.0 - vram_mb / max(orig_mb, 1e-9)) * 100.0
        bpw = (sum(t.vram_bytes for t in gpu_tensors) * 8.0) / max(sum(t.original_bytes // 2 for t in gpu_tensors), 1)
        print(f"Loaded & compressed in {load_s:.2f}s")
        print(f"VRAM Footprint: {orig_mb:.2f} MB -> {vram_mb:.2f} MB ({bpw:.2f} bits/weight, -{save_pct:.2f}% VRAM)")

        # Benchmark pure batched GPU GEMV on the largest tensor
        largest = max(gpu_tensors, key=lambda t: t.original_bytes)
        M, K = largest.shape
        x_np = np.random.default_rng(42).standard_normal(K).astype(np.float32)
        buf_x = rt.make_buffer(x_np)
        buf_y = rt.make_empty_buffer(M * 4)

        if cfg.codec == "bf16":
            ms = rt.bench_batched_gemv("gemv_bf16", (largest.buffers[0], buf_x, buf_y), (M, K), M, iters=args.iters)
        elif cfg.codec == "lut4":
            ms = rt.bench_batched_gemv("gemv_lut4", (*largest.buffers, buf_x, buf_y), (M, K), M, iters=args.iters)
        else:
            ms = rt.bench_batched_gemv(
                "gemv_huffman",
                (*largest.buffers, buf_x, buf_y),
                (M, K, largest.tile_size, largest.max_bits),
                M,
                iters=args.iters,
            )

        eff_bw = largest.original_bytes / (ms * 1e-3) / 1e9
        print(f"Peak Pure GPU GEMV [{largest.name} {M}x{K}]: {ms:.3f} ms | Eff BW: {eff_bw:.1f} GB/s")


def main():
    parser = argparse.ArgumentParser(prog="zllm", description="zllm — Zero-Loss LLM Engine for Apple Silicon Metal")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Inspect .safetensors BF16 tensors and Shannon entropy")
    p_info.add_argument("model_dir", help="Path to model directory or .safetensors file")
    p_info.set_defaults(func=cmd_info)

    p_bench = sub.add_parser("bench", help="Benchmark direct mmap -> lossless Metal VRAM execution")
    p_bench.add_argument("model_dir", help="Path to model directory or .safetensors file")
    p_bench.add_argument("--codec", choices=["bf16", "lut4", "huffman"], default="lut4")
    p_bench.add_argument("--tile-size", type=int, default=128)
    p_bench.add_argument("--limit", type=int, default=10, help="Max tensors to load (0 = all)")
    p_bench.add_argument("--iters", type=int, default=50, help="Batched GPU benchmark iterations")
    p_bench.add_argument("--verify", action="store_true", help="Verify bit-for-bit lossless reconstruction")
    p_bench.set_defaults(func=cmd_bench)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
