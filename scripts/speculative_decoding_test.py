"""
Speculative decoding benchmark.
Tests draft model (small) + target model (large) vs autoregressive baseline.
Sweeps K (draft tokens per step) from 1 to 12 and measures speedup + acceptance rate.
Run: python scripts/speculative_decoding_test.py
"""

import argparse
import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "Explain in detail how the attention mechanism in transformers works, covering queries, keys, and values.",
    "Write a comprehensive explanation of how gradient descent optimization finds minima in loss landscapes.",
    "Describe the complete process of training a large language model from data collection to RLHF alignment.",
    "How does PagedAttention improve KV cache memory management in LLM inference systems?",
    "Explain the mathematical foundations of backpropagation through time in recurrent neural networks.",
    "What are the engineering challenges of deploying LLMs at scale and how are they solved?",
    "Describe how mixture-of-experts models achieve better parameter efficiency than dense transformers.",
    "Explain speculative decoding: why does it work and what determines the acceptance rate?",
]


def load_models(draft_name: str, target_name: str):
    print(f"Loading target model: {target_name}")
    tokenizer = AutoTokenizer.from_pretrained(target_name)
    tokenizer.pad_token = tokenizer.eos_token

    target = AutoModelForCausalLM.from_pretrained(
        target_name, torch_dtype=torch.float16, device_map="auto"
    )
    target.eval()

    print(f"Loading draft model: {draft_name}")
    draft = AutoModelForCausalLM.from_pretrained(
        draft_name, torch_dtype=torch.float16, device_map={"": 0}
    )
    draft.eval()
    return tokenizer, draft, target


@torch.no_grad()
def autoregressive_baseline(model, tokenizer, prompt: str, max_new_tokens: int) -> Tuple[str, float, int]:
    """Standard autoregressive generation — token by token."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(next(model.parameters()).device) for k, v in inputs.items()}

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens,
        do_sample=False, pad_token_id=tokenizer.eos_token_id, use_cache=True,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text, elapsed, n_new


@torch.no_grad()
def speculative_decode(
    draft_model, target_model, tokenizer,
    prompt: str, max_new_tokens: int, K: int
) -> Tuple[str, float, int, float, float]:
    """
    Speculative decoding: draft proposes K tokens, target verifies in one pass.
    Returns: (text, elapsed_s, n_tokens_generated, acceptance_rate, mean_accepted_per_step)
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    device = next(target_model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    generated = inputs["input_ids"].clone()
    total_generated = 0
    total_proposed = 0
    total_accepted = 0
    steps = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    while total_generated < max_new_tokens:
        k = min(K, max_new_tokens - total_generated)

        # --- Draft: autoregressively generate K tokens ---
        draft_tokens, draft_probs = [], []
        cur = generated
        for _ in range(k):
            logits = draft_model(cur.to(next(draft_model.parameters()).device)).logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            token = torch.argmax(probs, dim=-1, keepdim=True)
            draft_tokens.append(token.to(device))
            draft_probs.append(probs.to(device))
            cur = torch.cat([cur.to(next(draft_model.parameters()).device), token], dim=-1)

        draft_ids = torch.cat(draft_tokens, dim=-1).squeeze(0)   # [K]
        draft_p   = torch.stack(draft_probs, dim=0).squeeze(1)   # [K, vocab]

        # --- Target: verify all K draft tokens in one forward pass ---
        candidate = torch.cat([generated, draft_ids.unsqueeze(0)], dim=-1)
        target_logits = target_model(candidate).logits
        target_p_all = F.softmax(target_logits[0, -(k+1):-1, :], dim=-1)   # [K, vocab]

        # --- Accept/reject each draft token ---
        accepted, n_accepted = [], 0
        for i in range(k):
            t_i = draft_ids[i].item()
            p_t = target_p_all[i, t_i].item()
            p_d = draft_p[i, t_i].item() + 1e-9
            if torch.rand(1).item() < min(1.0, p_t / p_d):
                accepted.append(draft_ids[i].unsqueeze(0))
                n_accepted += 1
            else:
                # Resample from adjusted distribution
                adj = torch.clamp(target_p_all[i] - draft_p[i], min=0)
                adj /= adj.sum() + 1e-9
                accepted.append(torch.multinomial(adj, 1))
                break

        # If all K accepted, bonus token from target
        if n_accepted == k:
            bonus_p = F.softmax(target_logits[0, -1, :], dim=-1)
            accepted.append(torch.multinomial(bonus_p, 1))

        new_tokens = torch.cat(accepted)
        generated = torch.cat([generated, new_tokens.unsqueeze(0)], dim=-1)
        n_new = new_tokens.shape[0]
        total_generated += n_new
        total_proposed += k
        total_accepted += n_accepted
        steps.append(n_accepted)

        if tokenizer.eos_token_id in new_tokens.tolist():
            break

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    text = tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    acceptance_rate = total_accepted / total_proposed if total_proposed > 0 else 0
    mean_accepted = float(np.mean(steps)) if steps else 0

    return text, elapsed, total_generated, acceptance_rate, mean_accepted


def main():
    parser = argparse.ArgumentParser(description="Speculative decoding benchmark")
    parser.add_argument("--target-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                        help="Target (large) model")
    parser.add_argument("--draft-model",  default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                        help="Draft (small) model — use a smaller one in practice")
    parser.add_argument("--k-values", nargs="+", type=int, default=[1, 3, 5, 8],
                        help="Draft token counts to sweep")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    tokenizer, draft_model, target_model = load_models(args.draft_model, args.target_model)
    prompts = PROMPTS[:args.num_prompts]

    # --- Autoregressive baseline ---
    print("\nRunning autoregressive baseline...")
    ar_latencies, ar_tps = [], []
    for prompt in prompts:
        _, elapsed, n_tok = autoregressive_baseline(target_model, tokenizer, prompt, args.max_new_tokens)
        ar_latencies.append(elapsed * 1000)
        ar_tps.append(n_tok / elapsed)
    baseline_tps = float(np.mean(ar_tps))
    print(f"  Baseline: {baseline_tps:.1f} tok/s | p50={np.percentile(ar_latencies,50):.0f}ms")

    # --- Speculative decoding sweep over K ---
    all_results = {
        "autoregressive_baseline": {
            "mean_throughput_tps": round(baseline_tps, 2),
            "p50_latency_ms":      round(float(np.percentile(ar_latencies, 50)), 1),
            "p99_latency_ms":      round(float(np.percentile(ar_latencies, 99)), 1),
            "speedup_x":           1.0,
            "acceptance_rate":     "N/A",
        }
    }

    print(f"\nSweeping K values: {args.k_values}")
    print(f"{'K':<5} {'acc_rate':>10} {'tok/s':>10} {'speedup':>10} {'p50_ms':>10} {'mean_acc/step':>15}")
    print("-" * 65)

    for K in args.k_values:
        latencies, tps_list, acc_rates, mean_acc_steps = [], [], [], []

        for prompt in prompts:
            _, elapsed, n_tok, acc_rate, mean_acc = speculative_decode(
                draft_model, target_model, tokenizer, prompt, args.max_new_tokens, K
            )
            latencies.append(elapsed * 1000)
            tps_list.append(n_tok / elapsed)
            acc_rates.append(acc_rate)
            mean_acc_steps.append(mean_acc)

        mean_tps     = float(np.mean(tps_list))
        speedup      = mean_tps / baseline_tps
        mean_acc_r   = float(np.mean(acc_rates))
        p50_lat      = float(np.percentile(latencies, 50))
        mean_acc_stp = float(np.mean(mean_acc_steps))

        all_results[f"speculative_K{K}"] = {
            "K":                        K,
            "mean_throughput_tps":      round(mean_tps, 2),
            "p50_latency_ms":           round(p50_lat, 1),
            "p99_latency_ms":           round(float(np.percentile(latencies, 99)), 1),
            "speedup_x":                round(speedup, 2),
            "mean_acceptance_rate":     round(mean_acc_r, 4),
            "mean_accepted_per_step":   round(mean_acc_stp, 2),
        }

        print(f"{K:<5} {mean_acc_r:>10.3f} {mean_tps:>10.1f} {speedup:>10.2f}x {p50_lat:>10.0f} {mean_acc_stp:>15.2f}")

    # Save results
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out_dir) / f"speculative_decoding_{ts}.json"
    with open(out_path, "w") as f:
        json.dump({
            "experiment":    "speculative_decoding_sweep",
            "target_model":  args.target_model,
            "draft_model":   args.draft_model,
            "max_new_tokens": args.max_new_tokens,
            "timestamp":     ts,
            "results":       all_results,
        }, f, indent=2)

    print(f"\nResults saved to: {out_path}")


if __name__ == "__main__":
    main()
