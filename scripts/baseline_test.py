"""
Baseline inference test — single GPU, FP16, no optimization.
Run: python scripts/baseline_test.py --model meta-llama/Llama-2-7b-chat-hf
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "Explain the transformer architecture in detail, covering self-attention, positional encoding, and feed-forward layers.",
    "Write a Python implementation of quicksort with detailed comments explaining each step.",
    "What are the key differences between supervised, unsupervised, and reinforcement learning? Give examples.",
    "Describe how backpropagation works mathematically in a neural network with two hidden layers.",
    "Explain the CAP theorem and its implications for distributed database design.",
    "How does the PageRank algorithm work? Describe the math behind it.",
    "What is gradient descent and how do Adam, RMSProp, and SGD differ?",
    "Explain how attention mechanisms in transformers differ from RNN-based sequence models.",
    "Describe the architecture of BERT and how masked language modeling works.",
    "How does Docker containerization differ from virtual machines at the OS level?",
]


def run_single(model, tokenizer, prompt, max_new_tokens, device):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    return elapsed, n_new


def main():
    parser = argparse.ArgumentParser(description="Baseline FP16 inference benchmark")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--num-warmup", type=int, default=3)
    parser.add_argument("--num-runs", type=int, default=10)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print(f"\nLoading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token

    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    mem_model_gb = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0
    print(f"Model loaded. GPU memory: {mem_model_gb:.2f} GB")

    # Warmup
    print(f"\nWarming up ({args.num_warmup} runs)...")
    for i in range(args.num_warmup):
        run_single(model, tokenizer, PROMPTS[i % len(PROMPTS)], args.max_new_tokens, device)

    # Benchmark
    print(f"\nBenchmarking ({args.num_runs} runs, max_new_tokens={args.max_new_tokens})...")
    latencies, throughputs = [], []

    for i in range(args.num_runs):
        prompt = PROMPTS[i % len(PROMPTS)]
        elapsed, n_tokens = run_single(model, tokenizer, prompt, args.max_new_tokens, device)
        tps = n_tokens / elapsed
        latencies.append(elapsed * 1000)
        throughputs.append(tps)
        print(f"  [{i+1:2d}/{args.num_runs}] latency={elapsed*1000:.0f}ms  tok/s={tps:.1f}  tokens={n_tokens}")

    mem_peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0

    result = {
        "experiment":          "baseline_fp16",
        "model":               args.model,
        "device":              str(device),
        "gpu_name":            torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "optimization":        "none",
        "max_new_tokens":      args.max_new_tokens,
        "num_runs":            args.num_runs,
        "p50_latency_ms":      round(float(np.percentile(latencies, 50)), 1),
        "p90_latency_ms":      round(float(np.percentile(latencies, 90)), 1),
        "p99_latency_ms":      round(float(np.percentile(latencies, 99)), 1),
        "mean_latency_ms":     round(float(np.mean(latencies)), 1),
        "mean_throughput_tps": round(float(np.mean(throughputs)), 2),
        "p50_throughput_tps":  round(float(np.percentile(throughputs, 50)), 2),
        "gpu_memory_peak_gb":  round(mem_peak_gb, 2),
        "gpu_memory_model_gb": round(mem_model_gb, 2),
        "timestamp":           time.strftime("%Y%m%d_%H%M%S"),
    }

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out_dir) / f"baseline_{result['timestamp']}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*50}")
    print(f"BASELINE RESULTS")
    print(f"{'='*50}")
    print(f"  p50 latency  : {result['p50_latency_ms']} ms")
    print(f"  p99 latency  : {result['p99_latency_ms']} ms")
    print(f"  mean thr/put : {result['mean_throughput_tps']} tok/s")
    print(f"  GPU memory   : {result['gpu_memory_peak_gb']} GB")
    print(f"  Saved to     : {out_path}")


if __name__ == "__main__":
    main()
