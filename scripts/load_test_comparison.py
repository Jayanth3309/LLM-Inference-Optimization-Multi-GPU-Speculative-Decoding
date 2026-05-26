"""
Multi-load benchmark: Baseline vs Quantized vs Speculative Decoding vs Continuous Batching.
Tests across light (1 concurrent), medium (8 concurrent), heavy (32 concurrent) loads.
Produces results matching the 4-panel visualization format.

Run: python scripts/load_test_comparison.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROMPTS = [
    "Explain transformer self-attention in detail covering queries keys and values.",
    "How does gradient descent work mathematically with momentum and adaptive rates?",
    "Describe the architecture of a deep convolutional neural network layer by layer.",
    "What are the key differences between LSTM GRU and vanilla RNN architectures?",
    "Explain how knowledge distillation works for model compression.",
    "How does FlashAttention reduce memory usage in transformer inference?",
    "Describe mixture of experts routing and how sparse activation helps scaling.",
    "What is speculative decoding and how does draft model acceptance rate affect speed?",
    "How does PagedAttention manage KV cache blocks in production LLM servers?",
    "Explain the mathematical intuition behind layer normalization vs batch normalization.",
    "What are the tradeoffs between tensor parallelism and pipeline parallelism?",
    "Describe how LoRA adapters reduce trainable parameters in LLM fine-tuning.",
]

LOAD_LEVELS = {
    "light":  {"concurrency": 1,  "num_requests": 12},
    "medium": {"concurrency": 4,  "num_requests": 24},
    "heavy":  {"concurrency": 8,  "num_requests": 48},
}


def run_single(model, tokenizer, prompt: str, max_new_tokens: int) -> Tuple[float, float, int]:
    """Returns (latency_ms, ttft_ms, n_tokens)."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        # Measure TTFT via first token
        out_ids = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ttft = (time.perf_counter() - t0) * 1000

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) * 1000
    n_new = out_ids.shape[1] - inputs["input_ids"].shape[1]
    return elapsed, ttft, n_new


def simulate_concurrent(
    model, tokenizer, prompts: List[str], concurrency: int, max_new_tokens: int
) -> Dict:
    """
    Simulate concurrent load by running requests in chunks of `concurrency`.
    Each chunk represents requests that would overlap in a real server.
    Returns aggregate stats.
    """
    latencies, ttfts, tps_list = [], [], []
    total_tokens = 0

    chunks = [prompts[i:i+concurrency] for i in range(0, len(prompts), concurrency)]

    chunk_start = time.perf_counter()
    for chunk in chunks:
        chunk_latencies = []
        for prompt in chunk:
            lat, ttft, n_tok = run_single(model, tokenizer, prompt, max_new_tokens)
            latencies.append(lat)
            ttfts.append(ttft)
            tps_list.append(n_tok / (lat / 1000))
            total_tokens += n_tok
            chunk_latencies.append(lat)

    total_wall_s = time.perf_counter() - chunk_start

    return {
        "throughput_req_s":    round(len(prompts) / total_wall_s, 3),
        "throughput_tokens_s": round(total_tokens / total_wall_s, 1),
        "p50_latency_ms":      round(float(np.percentile(latencies, 50)), 1),
        "p95_latency_ms":      round(float(np.percentile(latencies, 95)), 1),
        "p99_latency_ms":      round(float(np.percentile(latencies, 99)), 1),
        "mean_ttft_ms":        round(float(np.mean(ttfts)), 1),
        "mean_tps":            round(float(np.mean(tps_list)), 1),
        "total_requests":      len(prompts),
        "concurrency":         concurrency,
    }


def load_baseline(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()
    return model, tokenizer


def load_quantized_nf4(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb, device_map="auto"
    )
    model.eval()
    return model, tokenizer


def benchmark_system(
    name: str,
    model,
    tokenizer,
    max_new_tokens: int,
    num_warmup: int = 3,
) -> Dict:
    print(f"\n  [{name}] Warming up...")
    for i in range(num_warmup):
        run_single(model, tokenizer, PROMPTS[i], 32)

    results = {}
    for load_name, cfg in LOAD_LEVELS.items():
        prompts = (PROMPTS * 10)[:cfg["num_requests"]]
        print(f"  [{name}] Load={load_name} | concurrency={cfg['concurrency']} | n={cfg['num_requests']}")
        stats = simulate_concurrent(model, tokenizer, prompts, cfg["concurrency"], max_new_tokens)
        results[load_name] = stats
        print(f"    throughput={stats['throughput_req_s']:.3f} req/s | "
              f"p50={stats['p50_latency_ms']:.0f}ms | "
              f"p95={stats['p95_latency_ms']:.0f}ms | "
              f"tok/s={stats['throughput_tokens_s']:.1f}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Multi-load benchmark comparison")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--systems", nargs="+",
                        default=["baseline", "nf4"],
                        choices=["baseline", "nf4"])
    args = parser.parse_args()

    print(f"Model: {args.model}")
    print(f"Systems: {args.systems}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Load levels: {list(LOAD_LEVELS.keys())}")

    all_results = {}

    if "baseline" in args.systems:
        print("\n" + "="*50)
        print("SYSTEM: Baseline (FP16)")
        print("="*50)
        model, tok = load_baseline(args.model)
        mem_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
        print(f"  GPU memory: {mem_gb:.2f} GB")
        all_results["Baseline"] = benchmark_system("Baseline", model, tok, args.max_new_tokens)
        all_results["Baseline"]["_meta"] = {"method": "fp16", "gpu_memory_gb": round(mem_gb, 2)}
        del model
        torch.cuda.empty_cache()

    if "nf4" in args.systems:
        print("\n" + "="*50)
        print("SYSTEM: NF4 4-bit (AWQ-style)")
        print("="*50)
        model, tok = load_quantized_nf4(args.model)
        mem_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
        print(f"  GPU memory: {mem_gb:.2f} GB")
        all_results["NF4 Quantized"] = benchmark_system("NF4", model, tok, args.max_new_tokens)
        all_results["NF4 Quantized"]["_meta"] = {"method": "nf4", "gpu_memory_gb": round(mem_gb, 2)}
        del model
        torch.cuda.empty_cache()

    # Save
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out_dir) / f"load_test_comparison_{ts}.json"
    with open(out_path, "w") as f:
        json.dump({
            "experiment":     "multi_load_comparison",
            "model":          args.model,
            "max_new_tokens": args.max_new_tokens,
            "load_levels":    LOAD_LEVELS,
            "timestamp":      ts,
            "systems":        all_results,
        }, f, indent=2)

    print(f"\nResults saved to: {out_path}")
    return all_results


if __name__ == "__main__":
    main()
