"""
Baseline Benchmark for Qwen/Qwen3.5-2B (Uncompressed BF16).
Measures:
  - Weight footprint (MB), Process RSS (GB) before/after load & peak
  - Prefill & Decode tok/s (greedy, deterministic)
  - Saves reference generated tokens & first-step logits for exactness verification
"""

import gc
import json
import os
import time
import psutil
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "/Users/unan/Desktop/zip/models/Qwen3.5-2B"
PROMPT = "Explain lossless data compression in three concise sentences:"
MAX_NEW_TOKENS = 24


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def load_model():
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR,
            dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
    except Exception as e:
        print(f"AutoModelForCausalLM failed ({e}), trying AutoModelForImageTextToText...")
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_DIR,
            dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
    model.eval()
    return model


def main():
    rss_start = get_rss_mb()
    print(f"Loading tokenizer & model from {MODEL_DIR} ...")
    print(f"Initial RSS: {rss_start:.1f} MB")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = load_model()
    load_time = time.perf_counter() - t0
    rss_loaded = get_rss_mb()

    # Count parameters and linear layer weights
    total_params = sum(p.numel() for p in model.parameters())
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    linear_params = 0
    linear_bytes = 0
    linear_count = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            linear_count += 1
            linear_params += mod.weight.numel()
            linear_bytes += mod.weight.numel() * mod.weight.element_size()

    print(f"Loaded in {load_time:.2f}s | RSS: {rss_loaded:.1f} MB (delta: +{rss_loaded - rss_start:.1f} MB)")
    print(f"Total params: {total_params/1e9:.3f}B ({total_bytes/1e6:.1f} MB)")
    print(f"Linear layers: {linear_count} ({linear_params/1e9:.3f}B params, {linear_bytes/1e6:.1f} MB)")

    inputs = tokenizer(PROMPT, return_tensors="pt")
    input_len = inputs["input_ids"].shape[1]

    # 1. Measure prefill (single forward pass) + capture reference logits
    with torch.no_grad():
        t_pre0 = time.perf_counter()
        out = model(**inputs, use_cache=True)
        t_prefill = time.perf_counter() - t_pre0
        first_logits = out.logits[0, -1, :].float().cpu()
        past_key_values = out.past_key_values

    prefill_tok_s = input_len / t_prefill
    print(f"Prefill ({input_len} tokens): {t_prefill*1000:.1f} ms ({prefill_tok_s:.2f} tok/s)")

    # 2. Measure greedy decode step-by-step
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

    print(f"Decode ({len(generated)} tokens): avg {avg_decode_ms:.1f} ms/tok ({decode_tok_s:.2f} tok/s)")
    print(f"Peak RSS: {rss_peak:.1f} MB")
    print(f"Generated text:\n  {gen_text}")

    results = {
        "model": "Qwen/Qwen3.5-2B",
        "dtype": "bfloat16",
        "device": "cpu_pytorch",
        "load_time_s": load_time,
        "rss_start_mb": rss_start,
        "rss_loaded_mb": rss_loaded,
        "rss_peak_mb": rss_peak,
        "total_params": total_params,
        "total_weight_mb": total_bytes / 1e6,
        "linear_count": linear_count,
        "linear_params": linear_params,
        "linear_weight_mb": linear_bytes / 1e6,
        "prompt": PROMPT,
        "input_tokens": input_len,
        "prefill_ms": t_prefill * 1000.0,
        "prefill_tok_s": prefill_tok_s,
        "decode_tokens": len(generated),
        "decode_ms_per_tok": avg_decode_ms,
        "decode_tok_s": decode_tok_s,
        "generated_ids": generated,
        "generated_text": gen_text,
    }
    with open("/Users/unan/Desktop/zip/baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    torch.save(first_logits, "/Users/unan/Desktop/zip/baseline_first_logits.pt")
    print("Saved baseline_results.json and baseline_first_logits.pt")


if __name__ == "__main__":
    main()
