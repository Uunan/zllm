# `zllm` v1.0.0 — Full Research Notes & Ablation Benchmarks

All measurements performed on **Apple M1 (8 GB Unified Memory, 68.25 GB/s peak DRAM bandwidth, macOS 12.7.6)** using real **`Qwen/Qwen3.5-2B`** BFloat16 weights (`1.882B` parameters, `3,762.55 MB` language weights, 24 hybrid layers: 18 Gated DeltaNet + 6 Full GQA Attention).

---

## 1. Information-Theoretic Ceiling (Shannon Entropy of Real `Qwen/Qwen3.5-2B` Weights)

| Tensor | Shape | `H(exp)` | `H(sign+mant)` | Shannon Floor | Max Theoretical Savings | Top-7 Exp Coverage | Top-15 Exp Coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| `layers.0.mlp.gate_proj.weight` | `6144 × 2048` | 2.57 b | 7.97 b | 10.54 b/w | 34.1% | 97.70% | **99.982%** |
| `layers.0.mlp.down_proj.weight` | `2048 × 6144` | 2.56 b | 7.97 b | 10.53 b/w | 34.2% | 97.55% | **99.978%** |
| `layers.3.self_attn.q_proj.weight` | `4096 × 2048` | 2.67 b | 7.97 b | 10.64 b/w | 33.5% | 96.84% | **99.973%** |
| `layers.12.mlp.up_proj.weight` | `6144 × 2048` | 2.60 b | 7.97 b | 10.57 b/w | 33.9% | 97.48% | **99.981%** |
| `embed_tokens.weight` | `248320 × 2048` | 2.59 b | 7.97 b | 10.56 b/w | 34.0% | 97.17% | **99.979%** |

**Key Insight:** Sign + mantissa entropy is `7.97 / 8.00` bits (incompressible within 0.2%). Virtually 100% of lossless compressibility comes from the 8-bit exponent (`~2.59` bits entropy). Furthermore, top-15 exponents cover **99.98%** of all weights (only ~0.02% outliers!), making 4-bit LUT + sparse escape nearly zero-overhead.

---

## 2. Track 1 Ablation — Breaking the 68.25 GB/s Physical DRAM Barrier with Lossless `LUT4`

Tested on real `Qwen/Qwen3.5-2B` tensors (`gate_proj [6144x2048]` & `embed_tokens [248320x2048]`):

| Kernel Variant | Design Idea | `gate_proj` (25.17 MB) | `embed_tokens` (1,017 MB) | Verdict |
|---|---|---:|---:|---|
| `bf16_1row` | Baseline uncompressed BF16 | 0.496 ms (50.8 GB/s) | 18.473 ms (55.1 GB/s) | Reference (1.00x) |
| `bf16_4row` | Optimized BF16 (4-row `x`-reuse) | 0.469 ms (53.7 GB/s) | 19.012 ms (53.5 GB/s) | Strong Fair Baseline |
| `lut4_v1` | Scalar 4-bit nibble + branches | 1.137 ms (22.1 GB/s) | — | Too many branches |
| `lut4_v2` | 8-wide `uint32` + private `lut_s[16]` | 0.481 ms (52.3 GB/s) | 45.295 ms (22.5 GB/s) | Private array register spill! |
| `lut4_v3` | Zeroed `sm` at escape -> 100% branchless FMA | — | 38.015 ms (26.8 GB/s) | +19% over v2, still spilling `lut_s[16]` |
| `lut4_shuffle_1row` | `simd_shuffle(my_lut, code)` | 0.698 ms (36.1 GB/s) | — | Divergent shuffle slower on M1 |
| `lut4_tg_4row` | Threadgroup SRAM LUT + 4-row `x`-reuse | 0.348 ms (72.4 GB/s) | 31.876 ms (31.9 GB/s) | High register pressure hurts occupancy |
| `lut4_tg_interleaved_2row` | Single-stream 256-weight interleaved blocks | 0.366 ms (68.8 GB/s) | 14.859 ms (68.5 GB/s) | Fast, 1.28x > BF16 |
| **`lut4_tg_1row` (WINNER)** | **64B Threadgroup SRAM `s_lut[16]` + 100% Branchless FMA (8-wide)** | **0.347 ms (`72.6 GB/s`, 1.35x!)** | **13.186 ms (`77.1 GB/s`, 1.40x!)** | **CHAMPION — beats BF16 on every shape!** |

**Why `lut4_tg_1row` won:** Moving `uint32_t lut_s[16]` out of private thread memory (where dynamic indexing caused compiler spills to scratch RAM) into a 64-byte `threadgroup uint32_t s_lut[16]` eliminated all spills while preserving maximum SIMD occupancy, achieving **77.1 GB/s effective bandwidth** on a 68.25 GB/s DRAM chip!

---

## 3. Track 2 Ablation — 3.35x Speedup on Lossless Canonical Huffman (`-31%` to `-33%` VRAM)

| Kernel Variant | Design Idea | Bits/Weight | `gate_proj` | `embed_tokens` | Verdict |
|---|---|---:|---:|---:|---|
| `huff_v1` | Tile-strided (`ts=128`), 64-bit bit-buffer | 10.86 | 3.551 ms (7.1 GB/s) | — | Uncoalesced + slow 64-bit ALU |
| `huff_v2` | Tile-strided (`ts=128`), 32-bit bit-buffer + packed TG LUT | 10.94 | 1.243 ms (20.2 GB/s) | 83.587 ms (12.2 GB/s) | Still uncoalesced across SIMD lanes |
| `huff_warp_10b` | Warp-coalesced 32 lanes (contiguous 128B `sm`/`x` loads) | 11.15 | 0.811 ms (31.0 GB/s) | 30.899 ms (32.9 GB/s) | 2.7x faster via coalesced loads |
| `huff_warp_multisym` | Up to 3 symbols/lookup (`2.84 sym/lut`) 4 KB LUT | 11.15 | 0.678 ms (37.1 GB/s) | 46.946 ms (21.7 GB/s) | `while` loop causes warp divergence on large M |
| **`huff_warp_8bit` (WINNER)** | **Warp-coalesced 8-bit max code + 1 KB Pre-Shifted FP32 LUT + 1 refill per 4 syms + `u16` relative offsets + 32-bit `w_idx`** | **10.91–11.08** | **0.564 ms (`44.6 GB/s`, 0.88x)** | **24.925 ms (`40.8 GB/s`, 0.74x)** | **CHAMPION — 3.35x faster than v2, `0.0000000` logit diff!** |

**Key Engineering Discovery:** Capping Canonical Huffman code lengths at `8` bits costs `<0.05` bits/weight on real LLM exponents, shrinks the threadgroup LUT to **1 KB** (pre-shifted directly to FP32 exponent position `<< 23`), and guarantees that **4 symbols never exceed 32 bits** — allowing ONE refill check before 4 completely branchless LUT lookups!

---

## 4. Track 3 — Zero-Copy `.zllm` Binary Cache (`0.10s` Cold Start)

By 16 KB page-aligning the `.zllm` compressed payload to Apple Silicon's VM page size and wrapping the entire `mmap` with a single `device.new_buffer_with_bytes_no_copy(...)`:
- **`lut4`**: Disk `3,762.55 MB -> 2,827.09 MB` (**-24.86%**), Cold Start **`7.14 s -> 0.11 s`** (**65x faster load!**)
- **`huffman`**: Disk `3,762.55 MB -> 2,605.94 MB` (**-30.74%**), Cold Start **`7.74 s -> 0.10 s`** (**77x faster load!**)

---

## 5. Track 4 — End-to-End Accuracy & Speed Verification (`Qwen/Qwen3.5-2B`)

Greedy generation on prompt `"Explain lossless data compression in three concise sentences:"` (32 tokens):
- **Token IDs (`bf16`, `lut4`, `huffman`, `.zllm` cache)**: **32/32 IDENTICAL** across all 5 configurations!
- **First-step logits (`248,320` floats) vs PyTorch CPU BF16**:
  - `zllm bf16`: Cosine Similarity **`0.9999576`**, Top-1 & Top-5 **100% Match**
  - `zllm lut4`: Cosine Similarity **`0.9999577`**, vs `zllm bf16` MaxDiff `7.7e-6` (**CosSim `1.00000000`**)
  - `zllm huffman`: Cosine Similarity **`0.9999576`**, vs `zllm bf16` **MaxDiff `0.0000000`** (bit-identical accumulation order!)
- **End-to-End Speed Evolution**:
  - PyTorch CPU BF16: `0.09 tok/s` (10,986 ms/tok)
  - Python + Metal Hybrid (`lut4`): `0.32 tok/s` (3,085 ms/tok) — bottlenecked by Python CPU GatedDeltaNet fallback
  - **`zllm v1.0.0` Pure Rust + Metal (`bf16`)**: `8.11 tok/s` decode / `8.73 tok/s` prefill (3,762.55 MB VRAM)
  - **`zllm v1.0.0` Pure Rust + Metal (`lut4`)**: **`8.41 tok/s` decode / `11.04 tok/s` prefill (2,826.99 MB VRAM, -24.87%)** — **93x faster than PyTorch CPU & faster than uncompressed BF16!**
  - **`zllm v1.0.0` Pure Rust + Metal (`huffman`)**: `6.50 tok/s` decode / `7.44 tok/s` prefill (**2,605.87 MB VRAM, -30.74%**)
- **Note on Metal Concurrent vs Serial Encoder**: On macOS 12 Metal, explicit `MTLDispatchType::Concurrent` + `memory_barrier_with_resources` (`8.03 tok/s`) had slightly higher fence overhead than Metal's default serial `MTLComputeCommandEncoder` (`8.41 tok/s`), so `v1.0.0` ships with the faster serial single-command-buffer pipeline.
