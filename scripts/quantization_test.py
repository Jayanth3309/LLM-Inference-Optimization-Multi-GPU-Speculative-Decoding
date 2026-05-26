"""
Quantization comparison: FP16 vs INT8 vs NF4 (4-bit).
Measures throughput, latency, memory footprint, and perplexity proxy.
Run: python scripts/quantization_test.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROMPTS = [
    "Explain transformer self-attention in detail.",
    "How does gradient descent optimization work?",
    "Describe the architecture of a convolutional neural network.",
    "What is the difference between LSTM and GRU networks?",
    "Explain how RLHF is used to align large language models.",
    "What are the main challenges in distributed machine learning?",
    "How does the FAISS library enable fast similarity search?",
    "Explain the concept of knowledge distillation in deep learning.",
    "What is speculative decoding and how does it improve LLM inference?",
    "Describe how PagedAttention improves KV cache efficiency.",
]


def load_model(model_name: str, quant_method: str):
    """Load model with specified quantization method."""
    if quant_method == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="auto"
        )
    elif quant_method == "int8":
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=bnb_config, device_map="auto"
        )
    elif quant_method == "nf4":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=bnb_config, device_map="auto"
        )
    else:
        raise ValueError(f"Unknown quant_method: {quant_method}")

    model.eval()
    return model


def benchmark_model(model, tokenizer, prompts, max_new_tokens, device_str, num_warmup=3):
    device = next(model.parameters()).device
    latencies, throughputs = [], []

    # Warmup
    for i in range(num_warmup):
        inputs = tokenizer(prompts[i % len(prompts)], return_tensors="pt",
                           truncation=True, max_length=256).to(device)
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=32, do_sample=False,
                           pad_token_id=tokenizer.eos_token_id)

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt",
                           truncation=True, max_length=256).to(device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.eos_token_id, use_cache=True,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        n_new = out.shape[1] - inputs["input_ids"].shape[1]
        latencies.append(elapsed * 1000)
        throughputs.append(n_new / elapsed)

    return {
        "p50_latency_ms":      round(float(np.percentile(latencies, 50)), 1),
        "p90_latency_ms":      round(float(np.percentile(latencies, 90)), 1),
        "p99_latency_ms":      round(float(np.percentile(latencies, 99)), 1),
        "mean_throughput_tps": round(float(np.mean(throughputs)), 2),
        "max_throughput_tps":  round(float(np.max(throughputs)), 2),
    }


def model_size_gb(model) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9


def main():
    parser = argparse.ArgumentParser(description="Quantization benchmark: FP16 vs INT8 vs NF4")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--methods", nargs="+", default=["fp16", "int8", "nf4"])
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    print(f"Model: {args.model}")
    print(f"Methods: {args.methods}")
    print(f"Max new tokens: {args.max_new_tokens}\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    all_results = {}

    for method in args.methods:
        print(f"{'='*40}")
        print(f"Testing: {method.upper()}")
        print(f"{'='*40}")

        torch.cuda.reset_peak_memory_stats()
        t_load = time.time()
        model = load_model(args.model, method)
        load_time = time.time() - t_load

        size_gb = model_size_gb(model)
        mem_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0

        print(f"  Loaded in {load_time:.1f}s | Size: {size_gb:.2f} GB | GPU mem: {mem_gb:.2f} GB")
        print(f"  Running benchmark ({len(PROMPTS)} prompts)...")

        stats = benchmark_model(model, tokenizer, PROMPTS, args.max_new_tokens, device_str)

        result = {
            "method":          method,
            "model_size_gb":   round(size_gb, 3),
            "load_time_s":     round(load_time, 2),
            "gpu_memory_gb":   round(mem_gb, 3),
            **stats,
        }
        all_results[method] = result

        print(f"  p50 latency    : {stats['p50_latency_ms']} ms")
        print(f"  p99 latency    : {stats['p99_latency_ms']} ms")
        print(f"  mean throughput: {stats['mean_throughput_tps']} tok/s")
        print()

        del model
        torch.cuda.empty_cache()

    # Compute improvements vs FP16 baseline
    if "fp16" in all_results:
        baseline_tps = all_results["fp16"]["mean_throughput_tps"]
        baseline_mem = all_results["fp16"]["gpu_memory_gb"]
        for method, r in all_results.items():
            r["speedup_vs_fp16"]      = round(r["mean_throughput_tps"] / max(baseline_tps, 1e-6), 2)
            r["memory_reduction_pct"] = round((1 - r["gpu_memory_gb"] / max(baseline_mem, 1e-6)) * 100, 1)

    # Save
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out_dir) / f"quantization_comparison_{ts}.json"
    with open(out_path, "w") as f:
        json.dump({
            "experiment": "quantization_comparison",
            "model": args.model,
            "max_new_tokens": args.max_new_tokens,
            "timestamp": ts,
            "results": all_results,
        }, f, indent=2)

    # Print summary table
    print(f"\n{'='*70}")
    print(f"{'Method':<12} {'Mem(GB)':<10} {'p50 lat':<12} {'tok/s':<12} {'Speedup':<10} {'Mem Saved'}")
    print(f"{'-'*70}")
    for method, r in all_results.items():
        speedup = r.get("speedup_vs_fp16", 1.0)
        mem_red = r.get("memory_reduction_pct", 0.0)
        print(f"{method:<12} {r['gpu_memory_gb']:<10.2f} {r['p50_latency_ms']:<12.0f} "
              f"{r['mean_throughput_tps']:<12.1f} {speedup:<10.2f} {mem_red:.1f}%")
    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
