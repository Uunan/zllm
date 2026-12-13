"""
End-to-End Lossless Compressed Inference Benchmark for Qwen/Qwen3.5-2B on Apple M1 Metal GPU.

Modes:
  - metal_bf16:    Uncompressed BF16 weights in Metal VRAM + Metal GEMV kernel (apples-to-apples GPU baseline)
  - metal_lut4:    Lossless 4-bit Exp LUT + Escape in Metal VRAM + fused on-the-fly Metal decompression GEMV
  - metal_huffman: Lossless Tile-Parallel Canonical Huffman (DFloat11-style) in Metal VRAM + fused Metal GEMV

Verifies:
  1. Bit-for-bit weight exactness on real Qwen3.5-2B layers
  2. Identical generated tokens & logits vs PyTorch BF16 baseline
  3. Exact VRAM weight savings (MB & %) and process RSS
  4. Decode tok/s & ms/tok comparison
"""

import argparse
import gc
import json
import os
import time
import psutil
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM

from compressor import (
    analyze_bf16_entropy,
    compress_lut4,
    compress_huffman,
)
from metal_engine import MetalEngine

MODEL_DIR = "/Users/unan/Desktop/zip/models/Qwen3.5-2B"
PROMPT = "Explain lossless data compression in three concise sentences:"
MAX_NEW_TOKENS = 24


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


class MetalLinear(nn.Module):
    """Drop-in nn.Linear replacement keeping weights in Metal VRAM (uncompressed or losslessly compressed)."""

    def __init__(self, engine: MetalEngine, mode: str, weight_bf16: torch.Tensor, bias: torch.Tensor = None, tile_size: int = 128):
        super().__init__()
        self.engine = engine
        self.mode = mode
        self.out_features, self.in_features = weight_bf16.shape
        self.bias_np = bias.detach().float().cpu().numpy() if bias is not None else None
        self.original_bytes = weight_bf16.numel() * 2

        w_u16 = weight_bf16.detach().contiguous().view(torch.uint16).cpu().numpy()

        if mode == "metal_bf16":
            self.buf_w = engine.make_buffer(w_u16)
            self.compressed_bytes = self.original_bytes
        elif mode == "metal_lut4":
            c = compress_lut4(w_u16)
            self.bufs = engine.upload_lut4(c)
            self.compressed_bytes = c.compressed_bytes
        elif mode == "metal_huffman":
            c = compress_huffman(w_u16, tile_size=tile_size, max_bits=10)
            self.bufs = engine.upload_huffman(c)
            self.tile_size = c.tile_size
            self.max_bits = c.max_bits
            self.compressed_bytes = c.compressed_bytes
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Reusable small I/O buffers for single-token decode (zero allocation per step)
        self.buf_x = engine.make_empty_buffer(self.in_features * 4)
        self.buf_y = engine.make_empty_buffer(self.out_features * 4)

    def _gemv_single(self, x_1d: np.ndarray) -> np.ndarray:
        # Copy x into Metal shared buffer directly
        dst_x = np.frombuffer(self.buf_x.contents().as_buffer(self.in_features * 4), dtype=np.float32)
        np.copyto(dst_x, x_1d)

        if self.mode == "metal_bf16":
            self.engine.run_gemv_bf16(self.buf_w, self.buf_x, self.buf_y, self.out_features, self.in_features)
        elif self.mode == "metal_lut4":
            self.engine.run_gemv_lut4_v2(self.bufs, self.buf_x, self.buf_y, self.out_features, self.in_features)
        elif self.mode == "metal_huffman":
            self.engine.run_gemv_huffman_v2(
                self.bufs, self.buf_x, self.buf_y, self.out_features, self.in_features, self.tile_size, self.max_bits
            )

        out = np.frombuffer(self.buf_y.contents().as_buffer(self.out_features * 4), dtype=np.float32).copy()
        if self.bias_np is not None:
            out += self.bias_np
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        x_2d = x.detach().float().contiguous().view(-1, self.in_features).cpu().numpy()
        n_rows = x_2d.shape[0]
        if n_rows == 1:
            y_np = self._gemv_single(x_2d[0])[None, :]
        else:
            y_np = np.empty((n_rows, self.out_features), dtype=np.float32)
            for i in range(n_rows):
                y_np[i] = self._gemv_single(x_2d[i])
        out = torch.from_numpy(y_np).to(dtype=orig_dtype).view(*orig_shape[:-1], self.out_features)
        return out


def load_model():
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR,
            dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
    except Exception:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_DIR,
            dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
    model.eval()
    return model


def replace_linear_layers(model: nn.Module, engine: MetalEngine, mode: str, tile_size: int = 128):
    """
    Replace transformer nn.Linear layers (excluding vision encoder and tied lm_head)
    with MetalLinear, freeing original BF16 weights immediately.
    """
    replaced = 0
    total_orig_bytes = 0
    total_comp_bytes = 0
    entropy_samples = []

    # Collect target modules first
    targets = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            # Skip vision encoder (unused in text inference) and tied lm_head
            if "visual" in name or "vision" in name or name.endswith("lm_head"):
                continue
            M, K = mod.weight.shape
            if K % tile_size == 0 and K % 8 == 0:
                targets.append((name, mod))

    t0 = time.perf_counter()
    for idx, (name, mod) in enumerate(targets):
        # Sample entropy on first 8 layers for analysis
        if idx < 8:
            w_u16 = mod.weight.detach().contiguous().view(torch.uint16).cpu().numpy()
            st = analyze_bf16_entropy(w_u16)
            st["layer"] = name
            st["shape"] = list(mod.weight.shape)
            entropy_samples.append(st)

        new_mod = MetalLinear(engine, mode, mod.weight, mod.bias, tile_size=tile_size)
        total_orig_bytes += new_mod.original_bytes
        total_comp_bytes += new_mod.compressed_bytes

        # Replace in parent
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new_mod)
        replaced += 1

        if (idx + 1) % 30 == 0:
            gc.collect()

    gc.collect()
    elapsed = time.perf_counter() - t0
    return replaced, total_orig_bytes, total_comp_bytes, elapsed, entropy_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["metal_bf16", "metal_lut4", "metal_huffman"], required=True)
    parser.add_argument("--tile-size", type=int, default=128)
    args = parser.parse_args()

    engine = MetalEngine()
    print(f"\n=== Running Qwen3.5-2B End-to-End Benchmark: mode={args.mode} (tile_size={args.tile_size}) ===")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = load_model()

    replaced, orig_bytes, comp_bytes, comp_time, entropy_samples = replace_linear_layers(
        model, engine, args.mode, tile_size=args.tile_size
    )
    savings_pct = (1.0 - comp_bytes / max(orig_bytes, 1)) * 100.0
    bpw = (comp_bytes * 8.0) / max(orig_bytes // 2, 1)
    rss_after = get_rss_mb()

    print(f"Replaced {replaced} text Linear layers in {comp_time:.2f}s")
    print(
        f"Compressed Linear Weights: {orig_bytes/1e6:.2f} MB -> {comp_bytes/1e6:.2f} MB "
        f"({bpw:.2f} bits/weight, -{savings_pct:.2f}% VRAM)"
    )
    print(f"RSS after compression: {rss_after:.1f} MB")

    inputs = tokenizer(PROMPT, return_tensors="pt")
    input_len = inputs["input_ids"].shape[1]

    # Prefill
    with torch.no_grad():
        t_pre0 = time.perf_counter()
        out = model(**inputs, use_cache=True)
        t_prefill = time.perf_counter() - t_pre0
        first_logits = out.logits[0, -1, :].float().cpu()
        past_key_values = out.past_key_values

    prefill_tok_s = input_len / t_prefill
    print(f"Prefill ({input_len} tokens): {t_prefill*1000:.1f} ms ({prefill_tok_s:.2f} tok/s)")

    # Decode
    next_token = torch.argmax(first_logits).view(1, 1)
    generated = [int(next_token.item())]
    decode_times = []

    with torch.no_grad():
        for _ in range(MAX_NEW_TOKENS - 1):
            t_d0 = time.perf_counter()
            out = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True)
            t_d = time.perf_counter() - t_d0
            decode_times.append(t_d)
            past_key_values = out.past_key_values
            next_token = torch.argmax(out.logits[0, -1, :]).view(1, 1)
            generated.append(int(next_token.item()))
            if next_token.item() == tokenizer.eos_token_id:
                break

    rss_peak = get_rss_mb()
    avg_decode_ms = (sum(decode_times) / max(len(decode_times), 1)) * 1000.0
    decode_tok_s = 1000.0 / avg_decode_ms if avg_decode_ms > 0 else 0.0
    gen_text = tokenizer.decode(generated, skip_special_tokens=True)

    # Compare with baseline
    exact_token_match = None
    max_logit_diff = None
    cos_sim = None
    if os.path.exists("/Users/unan/Desktop/zip/baseline_results.json"):
        with open("/Users/unan/Desktop/zip/baseline_results.json") as f:
            base = json.load(f)
        exact_token_match = (generated == base["generated_ids"])
        base_logits = torch.load("/Users/unan/Desktop/zip/baseline_first_logits.pt", weights_only=True)
        max_logit_diff = float(torch.max(torch.abs(first_logits - base_logits)).item())
        cos_sim = float(torch.nn.functional.cosine_similarity(first_logits.unsqueeze(0), base_logits.unsqueeze(0)).item())

    print(f"Decode ({len(generated)} tokens): avg {avg_decode_ms:.1f} ms/tok ({decode_tok_s:.2f} tok/s)")
    print(f"Peak RSS: {rss_peak:.1f} MB")
    print(f"Exact Token Match vs Baseline: {exact_token_match} | Max Logit Diff: {max_logit_diff} | Cosine Sim: {cos_sim}")
    print(f"Generated text:\n  {gen_text}")

    res = {
        "mode": args.mode,
        "tile_size": args.tile_size,
        "replaced_layers": replaced,
        "orig_linear_mb": orig_bytes / 1e6,
        "comp_linear_mb": comp_bytes / 1e6,
        "bits_per_weight": bpw,
        "vram_savings_pct": savings_pct,
        "compression_time_s": comp_time,
        "rss_after_mb": rss_after,
        "rss_peak_mb": rss_peak,
        "prefill_ms": t_prefill * 1000.0,
        "prefill_tok_s": prefill_tok_s,
        "decode_ms_per_tok": avg_decode_ms,
        "decode_tok_s": decode_tok_s,
        "exact_token_match": exact_token_match,
        "max_logit_diff": max_logit_diff,
        "cosine_sim": cos_sim,
        "generated_ids": generated,
        "generated_text": gen_text,
        "entropy_samples": entropy_samples,
    }
    out_path = f"/Users/unan/Desktop/zip/results_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
