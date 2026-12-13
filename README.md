# `zllm` — Zero-Loss LLM Engine

**Lossless VRAM weight compression with on-the-fly Apple Silicon Metal GPU kernel decompression — zero GGUF conversion, zero accuracy loss.**

`zllm` reads standard HuggingFace BFloat16 `.safetensors` files directly via `mmap`, losslessly compresses weights into Metal GPU VRAM (`-25%` to `-32%` VRAM), and decompresses them **on-the-fly inside GPU registers** during matrix-vector multiplication (`y = W @ x`) without ever materializing the uncompressed weight matrix in memory.

---

## Why `zllm`?

In trained BFloat16 LLMs (`1 sign | 8 exponent | 7 mantissa`), the 8 exponent bits have very low Shannon entropy (**~2.56 bits** instead of 8 bits). `zllm` exploits this mathematically:

- **100% Bit-for-Bit Lossless**: Every reconstructed weight bit is identical to the original BFloat16 (`0` bit errors).
- **No Format Conversion**: Streams directly from HuggingFace `.safetensors` via `mmap` — no GGUF conversion step.
- **Native Metal Shaders**: Custom Apple Silicon MSL kernels ([`zllm/kernels/zllm.metal`](zllm/kernels/zllm.metal)) for fused decompression + GEMV, plus GPU primitives (`rmsnorm`, `silu_mul`, `vec_add`).

---

## Benchmarks (`Qwen/Qwen3.5-2B` on Apple M1 8 GB)

### 1. Pure Metal GPU Kernel Microbenchmark (`[6144 x 2048]`, 25.17 MB BF16)

| Kernel | VRAM Footprint | Bits / Weight | Pure GPU Time | Effective Bandwidth | Relative Speed | Exactness |
|---|---:|---:|---:|---:|---:|---|
| **`gemv_bf16` (Uncompressed)** | 25.17 MB | 16.00 | 0.449 ms | **56.0 GB/s** | 1.00x | Original |
| **`gemv_lut4` (4-bit Exp LUT + Escape)** | **18.92 MB (-24.8%)** | **12.03** | **0.481 ms** | **52.3 GB/s** | **0.93x** | **100% Bit-Exact** |
| **`gemv_huffman` (DFloat11-style)** | **17.07 MB (-32.2%)** | **10.86** | 1.243 ms | 20.2 GB/s | 0.36x | **100% Bit-Exact** |

### 2. End-to-End `Qwen/Qwen3.5-2B` (186 Text Linear Layers = 2,745.43 MB BF16)

| Mode | Linear Weight VRAM | VRAM Saved | Decode (tok/s) | Speedup vs CPU | Logit Cosine Sim |
|---|---:|---:|---:|---:|---:|
| **PyTorch CPU Baseline (BF16)** | 2,745.43 MB | 0.00% | 0.09 | 1.00x | 1.000000 |
| **Metal GPU Baseline (BF16)** | 2,745.43 MB | 0.00% | 0.33 | **3.68x** | 0.999898 |
| **`zllm` `lut4`** | **2,062.38 MB** | **-24.88% (-683 MB)** | **0.32** | **3.56x** | 0.999900 |
| **`zllm` `huffman`** | **1,877.67 MB** | **-31.61% (-868 MB)** | **0.31** | **3.45x** | 0.999903 |

### 3. Native Rust + Metal (`zllm-rs`) — Full `Qwen/Qwen3.5-2B` (All 195 Tensors = 3,884.19 MB BF16, Zero Python)

| Codec | Total VRAM | Bits / Weight | VRAM Saved | Load + Compress + Verify Time | Peak GPU GEMV (`248320x2048`) | Exactness |
|---|---:|---:|---:|---:|---:|---|
| **`bf16` (Uncompressed)** | 3,884.19 MB | 16.00 | 0.00% | 8.73 s | 32.13 ms (31.7 GB/s) | Original |
| **`lut4` (100% Branchless FMA)** | **2,918.41 MB** | **12.02** | **-24.86% (-966 MB)** | **9.82 s** | **38.02 ms (26.8 GB/s)** | **100% Bit-Exact** |
| **`huffman` (DFloat11-style)** | **2,655.52 MB** | **10.94** | **-31.63% (-1.23 GB)** | **17.60 s** | 83.59 ms (12.2 GB/s) | **100% GPU Bit-Exact** |

---

## Architecture

```
.safetensors (mmap, zero-copy)
       │
       ▼
zllm.codecs (BF16 Bit-Plane Split: exp + sign/mantissa)
  ├── LUT4    : 4-bit top-15 exponent LUT + CSR escape  (~12.0 bits/weight, -25% VRAM)
  └── Huffman : Tile-parallel Canonical Huffman          (~10.9 bits/weight, -32% VRAM)
       │
       ▼
Metal GPU VRAM (MTLBuffer — compressed only, never expanded)
       │
       ▼
zllm/kernels/zllm.metal (On-the-fly register decode + simd_sum GEMV)
```

---

## Quickstart

```bash
# Inspect any HuggingFace .safetensors model's BF16 entropy
python -m zllm info /path/to/model_dir

# Benchmark direct mmap -> lossless Metal VRAM (LUT4, -25% VRAM, ~93% GPU speed)
python -m zllm bench /path/to/model_dir --codec lut4 --verify

# Benchmark maximum lossless compression (Huffman / DFloat11-style, -32% VRAM)
python -m zllm bench /path/to/model_dir --codec huffman --verify

# Run automated test suite
python tests/test_zllm.py
```

---

## Project Structure

- `zllm/config.py` — Configurable `ZLLMConfig` (`codec`, `tile_size`, `max_huffman_bits`, `verify_bit_exact`)
- `zllm/codecs.py` — Lossless BF16 `LUT4` and tile-parallel Canonical `Huffman` codecs + Shannon entropy analyzer
- `zllm/kernels/zllm.metal` — Native Apple Silicon Metal Shading Language (MSL) compute kernels
- `zllm/metal_runtime.py` — Low-level Metal GPU runtime & hardware timestamp profiler
- `zllm/loader.py` — Zero-conversion `.safetensors` `mmap` -> Metal VRAM streaming loader
- `zllm/cli.py` — CLI (`zllm info`, `zllm bench`)
- `tests/test_zllm.py` — Bit-exactness, kernel accuracy, and real-weight `mmap` test suite
