# `zllm` — Zero-Loss LLM Engine

**Run BFloat16 LLMs with 25%–32% less VRAM, 0% quality loss, and up to `1.40x` FASTER GPU speed than uncompressed BF16 — in a single Rust + Metal binary with zero Python.**

Just like `.zip` losslessly shrinks a document, `zllm` losslessly compresses LLM weights into VRAM and decompresses them **on-the-fly inside GPU registers** during matrix multiplication — the uncompressed model **never** exists in memory.

- **Dead-Simple Single File (`.zllm`)**: Like `.gguf`, but **100% bit-for-bit lossless** — packs compressed weights, norms, config, and tokenizer into one file that boots in **`0.06s`**.
- **Zero Conversion Required**: Also runs directly on raw HuggingFace `.safetensors` directories via `mmap`.
- **Faster Than Uncompressed**: `lut4` hits **`77.1 GB/s`** effective bandwidth (**`1.40x` faster** than uncompressed BF16 on Apple M1's 68.25 GB/s DRAM!) and **`12.78 tok/s`** end-to-end on an 8 GB M1 MacBook Air.

---

## 30-Second Quickstart

### 1. Build & Install (macOS Apple Silicon, Rust)
```bash
git clone https://github.com/Uunan/zllm.git
cd zllm/zllm-rs
cargo build --release --bin zllm
cp target/release/zllm /opt/homebrew/bin/zllm   # optional: use `zllm` from anywhere
```

### 2. Run Directly From ANY HuggingFace `.safetensors` Model (No GGUF!)
Supports **Llama 2/3/3.2**, **Qwen 2/2.5/3/3.5**, **Mistral**, **SmolLM/SmolLM2**, **Gemma**, **DeepSeek** — auto-detected from `config.json`:
```bash
# Pass either a model folder OR a .safetensors file directly!
zllm run /path/to/model_dir --prompt "Explain lossless compression:"
zllm run /path/to/model.safetensors --prompt "The capital of France is"
```

### 3. Or Pack Once Into a Single `.zllm` File & Boot in `0.04s–0.06s`!
```bash
# Pack once: -25% smaller on disk, 100% lossless, self-contained (includes tokenizer & config!)
zllm pack /path/to/Qwen3.5-2B Qwen3.5-2B-lut4.zllm --codec lut4

# Run anywhere with ONE command — no flags, no model folder, no Python!
zllm run Qwen3.5-2B-lut4.zllm --prompt "Explain lossless compression:"
```

Sample output on an **8 GB Apple M1 MacBook Air**:
```text
zllm v1.1.0 [ZERO-PYTHON RUST+METAL] | Device: Apple M1 | Arch: qwen3_5 (hybrid DeltaNet + GQA) | Codec: Lut4
Loaded in 0.06s | Weight VRAM: 3762.55 MB -> 2826.99 MB (12.02 b/w, -24.87% VRAM)
Decode: 78.26 ms/tok (12.78 tok/s)
```

---

## CLI Cheat Sheet

| Command | What It Does |
|---|---|
| `zllm run model.zllm --prompt "..."` | Run any self-contained `.zllm` file (`0.04–0.06s` load, arch & codec auto-detected) |
| `zllm run /path/model.safetensors --prompt "..."` | Run directly from a `.safetensors` file or HuggingFace directory (zero GGUF) |
| `zllm pack /hf/model_dir out.zllm --codec lut4` | Pack any supported model into one self-contained `.zllm` file (`lut4` or `huffman`) |
| `zllm info /hf/model_dir` | Inspect BF16 tensors & Shannon entropy compression ceiling of **any** HF model |
| `zllm bench /hf/model_dir --codec lut4 --verify` | Benchmark VRAM savings, GPU bandwidth & bit-exactness on **any** HF model |
| `zllm kv-bench` | Benchmark lossless BF16 KV-Cache compression across 4K / 16K / 32K contexts |

**Useful flags for `zllm run`:** `--max-tokens 512` (default `512`), `--max-seq 2048` (default `2048`), `--codec lut4|huffman|bf16`, `--verify`.

---

## Which Codec Should I Choose?

| Codec | VRAM Saved | GPU Speed vs Uncompressed BF16 | Exactness | Best For |
|---|---:|---:|---|---|
| **`lut4`** *(Default)* | **-24.9%** | **1.09x–1.40x FASTER** (`77.1 GB/s`) | **100% Bit-Exact** | **Everyday use** — less VRAM *and* faster than BF16! |
| **`huffman`** | **-30.7% to -32.4%** | `0.74x–0.88x` (`44.6 GB/s`) | **100% Bit-Exact (`0.0000000` diff!)** | **Tight VRAM** — squeezes an extra 6–7% VRAM with zero quality loss |

---

## Benchmarks (Apple M1 8 GB, Zero Python, Zero GGUF)

### 1. End-to-End Universal Inference (`zllm run` — Verified on 2 Distinct Architectures)

| Model (Architecture) | Mode | Weight VRAM | VRAM Saved | Cold Load | Decode Speed | Output Match |
|---|---|---:|---:|---:|---:|---|
| **`SmolLM2-135M`** *(Llama 30L)* | `zllm bf16` | 268.96 MB | 0.00% | 0.11 s | 134.20 tok/s | Reference |
| **`SmolLM2-135M`** *(Llama 30L)* | **`zllm lut4`** | **202.70 MB** | **-24.63%** | **0.04 s** (`.zllm`) | **146.47 tok/s** (**1.09x > BF16!**) | **100% Identical** |
| **`Qwen3.5-2B`** *(Hybrid 24L)* | PyTorch CPU | 3,762.55 MB | 0.00% | 2.63 s | 0.09 tok/s | Reference |
| **`Qwen3.5-2B`** *(Hybrid 24L)* | `zllm bf16` | 3,762.55 MB | 0.00% | 6.87 s | 8.11 tok/s | CosSim `0.999958` |
| **`Qwen3.5-2B`** *(Hybrid 24L)* | **`zllm huffman`** | **2,605.87 MB** | **-30.74% (-1.16 GB)** | **0.10 s** (`.zllm`) | 6.50 tok/s | **`0.0000000` max diff!** |
| **`Qwen3.5-2B`** *(Hybrid 24L)* | **`zllm lut4`** | **2,826.99 MB** | **-24.87% (-936 MB)** | **0.06 s** (`.zllm`) | **10.98–12.78 tok/s** (**142x > CPU**) | **100% Bit-Exact** |

### 2. Pure Metal GPU Kernel Microbenchmarks (Real `Qwen/Qwen3.5-2B` Tensors)

| Real Layer (BF16 Size) | Best Uncompressed BF16 | `zllm lut4` (-24.9% VRAM) | Speedup vs BF16 | `zllm huffman` (-31–32% VRAM) |
|---|---:|---:|---:|---:|
| `gate_proj [6144x2048]` (25.17 MB) | 0.469 ms (53.7 GB/s) | **0.347 ms (`72.6 GB/s`)** | **1.35x FASTER** | 0.564 ms (`44.6 GB/s`, 0.88x) |
| `down_proj [2048x6144]` (25.17 MB) | 0.467 ms (53.9 GB/s) | **0.365 ms (`69.0 GB/s`)** | **1.28x FASTER** | 0.688 ms (`36.6 GB/s`, 0.68x) |
| `q_proj [4096x2048]` (16.78 MB) | 0.320 ms (52.5 GB/s) | **0.234 ms (`71.6 GB/s`)** | **1.36x FASTER** | 0.448 ms (`37.4 GB/s`, 0.71x) |
| `embed_tokens [248320x2048]` (1,017 MB) | 18.473 ms (55.1 GB/s) | **13.186 ms (`77.1 GB/s`)** | **1.40x FASTER** | 24.925 ms (`40.8 GB/s`, 0.74x) |

### 3. Lossless BF16 KV-Cache & Consumer NVIDIA GPU Fit (`zllm-rs/kernels/zllm.cu`)

- **KV-Cache (`zllm kv-bench`, 24 layers @ 32K context = 1,610.6 MB BF16)**: `lut4` saves **399 MB (-24.8%, bit-exact)**; `huffman` saves **477 MB (-29.6%, GPU bit-exact)**.
- **NVIDIA CUDA Port ([`zllm-rs/kernels/zllm.cu`](zllm-rs/kernels/zllm.cu))**: Losslessly fits **8B BF16 (16 GB → 10.9 GB)** on a 12 GB RTX 3060/4070, **14B BF16 (28 GB → 19.2 GB)** on a 24 GB RTX 3090/4090, and **32B BF16 (64 GB → 43.8 GB)** on a single 48 GB GPU with zero quantization!

---

## How It Works

```
Single .zllm file (or raw HuggingFace .safetensors)
       │  OS mmap + Apple Silicon new_buffer_with_bytes_no_copy (0.06s load, 0 memcpy!)
       ▼
Compressed Weights in Metal VRAM (NEVER expanded in memory!)
  ├── LUT4    : Top-15 4-bit exponent LUT + zeroed-sm branchless escape (12.02 b/w)
  └── Huffman : Warp-Coalesced 32-Lane 8-Bit Canonical Huffman + u16 offsets (11.08 b/w)
       │
       ▼
zllm-rs/kernels/zllm.metal (On-the-fly register decode + FMA inside 1 Command Buffer/token)
  ├── gemv_lut4    : 64B Threadgroup SRAM LUT + 100% branchless FMA -> 77.1 GB/s!
  └── gemv_huffman : 1KB Pre-Shifted FP32 SRAM LUT + 1 refill / 4 syms -> 44.6 GB/s!
```

See [`BENCHMARKS.md`](BENCHMARKS.md) for the complete ablation studies (what worked, what didn't, and Shannon entropy analysis).
