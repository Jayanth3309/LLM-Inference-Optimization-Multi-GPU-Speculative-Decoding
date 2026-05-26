"""
Master benchmark runner.
Runs all optimization experiments sequentially and produces a
unified comparison report with charts.

Run: python scripts/run_all_benchmarks.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def run_script(script: str, extra_args: list = []):
    cmd = [sys.executable, script] + extra_args
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0


def load_latest_result(results_dir: str, prefix: str) -> dict:
    results_path = Path(results_dir)
    files = sorted(results_path.glob(f"{prefix}_*.json"))
    if not files:
        return {}
    with open(files[-1]) as f:
        return json.load(f)


def generate_comparison_report(results_dir: str, model_name: str):
    """Compile all results into a single comparison report."""
    print("\n\nGenerating unified comparison report...")

    baseline = load_latest_result(results_dir, "baseline")
    quant    = load_latest_result(results_dir, "quantization_comparison")
    spec     = load_latest_result(results_dir, "speculative_decoding")
    kv       = load_latest_result(results_dir, "kv_cache")

    report = {
        "model": model_name,
        "timestamp": time.strftime("%Y%m%d_%H%M%S"),
        "summary": {},
        "raw": {
            "baseline":     baseline,
            "quantization": quant,
            "speculative":  spec,
            "kv_cache":     kv,
        }
    }

    # Extract key metrics for summary
    if baseline:
        report["summary"]["baseline"] = {
            "throughput_tps": baseline.get("mean_throughput_tps"),
            "p50_latency_ms": baseline.get("p50_latency_ms"),
            "gpu_memory_gb":  baseline.get("gpu_memory_peak_gb"),
        }

    if quant and "results" in quant:
        best_quant = max(
            quant["results"].items(),
            key=lambda x: x[1].get("mean_throughput_tps", 0)
        )
        report["summary"]["best_quantization"] = {
            "method":          best_quant[0],
            "throughput_tps":  best_quant[1].get("mean_throughput_tps"),
            "speedup_vs_fp16": best_quant[1].get("speedup_vs_fp16"),
            "memory_reduction_pct": best_quant[1].get("memory_reduction_pct"),
        }

    if spec and "results" in spec:
        best_spec = max(
            {k: v for k, v in spec["results"].items() if k != "autoregressive_baseline"}.items(),
            key=lambda x: x[1].get("speedup_x", 0),
            default=(None, {})
        )
        if best_spec[0]:
            report["summary"]["best_speculative_decoding"] = {
                "config":            best_spec[0],
                "K":                 best_spec[1].get("K"),
                "speedup_x":         best_spec[1].get("speedup_x"),
                "acceptance_rate":   best_spec[1].get("mean_acceptance_rate"),
                "throughput_tps":    best_spec[1].get("mean_throughput_tps"),
            }

    if kv and "cache_vs_nocache" in kv:
        max_ctx = str(max(int(k) for k in kv["cache_vs_nocache"].keys()))
        best_kv = kv["cache_vs_nocache"].get(max_ctx, {})
        report["summary"]["kv_cache"] = {
            "max_speedup_x":     best_kv.get("speedup_from_cache"),
            "at_context_length": int(max_ctx),
            "prefix_overhead_eliminated_pct": kv.get("prefix_caching", {}).get("prefix_overhead_pct"),
        }

    # Save unified report
    out_path = Path(results_dir) / "unified_benchmark_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    # Print summary table
    print(f"\n{'='*65}")
    print(f"OPTIMIZATION RESULTS SUMMARY — {model_name}")
    print(f"{'='*65}")

    s = report["summary"]
    if "baseline" in s:
        b = s["baseline"]
        print(f"\nBaseline (FP16, no optimization):")
        print(f"  Throughput : {b['throughput_tps']} tok/s")
        print(f"  p50 latency: {b['p50_latency_ms']} ms")
        print(f"  GPU memory : {b['gpu_memory_gb']} GB")

    if "best_quantization" in s:
        q = s["best_quantization"]
        print(f"\nBest Quantization ({q['method'].upper()}):")
        print(f"  Throughput : {q['throughput_tps']} tok/s")
        print(f"  Speedup    : {q['speedup_vs_fp16']}x vs FP16")
        print(f"  Mem saved  : {q['memory_reduction_pct']}%")

    if "best_speculative_decoding" in s:
        sp = s["best_speculative_decoding"]
        print(f"\nBest Speculative Decoding (K={sp['K']}):")
        print(f"  Throughput    : {sp['throughput_tps']} tok/s")
        print(f"  Speedup       : {sp['speedup_x']}x vs autoregressive")
        print(f"  Acceptance rate: {sp['acceptance_rate']:.2%}")

    if "kv_cache" in s:
        kvc = s["kv_cache"]
        print(f"\nKV Cache Optimization:")
        print(f"  Max speedup       : {kvc['max_speedup_x']}x (at ctx={kvc['at_context_length']})")
        print(f"  Prefix overhead   : {kvc['prefix_overhead_eliminated_pct']}% (eliminated by prefix caching)")

    print(f"\n{'='*65}")
    print(f"Full report: {out_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run all LLM inference optimization benchmarks")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--skip-quant",  action="store_true")
    parser.add_argument("--skip-spec",   action="store_true")
    parser.add_argument("--skip-kvcache",action="store_true")
    args = parser.parse_args()

    common = ["--model", args.model, "--out-dir", args.out_dir,
              "--max-new-tokens", str(args.max_new_tokens)]

    print(f"Running full benchmark suite on: {args.model}")
    print(f"Output directory: {args.out_dir}")

    # 1. Baseline
    run_script("scripts/baseline_test.py", common)

    # 2. Quantization comparison
    if not args.skip_quant:
        run_script("scripts/quantization_test.py",
                   common + ["--methods", "fp16", "int8", "nf4"])

    # 3. Speculative decoding sweep
    if not args.skip_spec:
        run_script("scripts/speculative_decoding_test.py",
                   ["--target-model", args.model,
                    "--draft-model",  args.model,   # same model for demo; use smaller in practice
                    "--max-new-tokens", str(args.max_new_tokens),
                    "--out-dir", args.out_dir])

    # 4. KV cache deep benchmark
    if not args.skip_kvcache:
        run_script("scripts/kv_cache_test.py", common)

    # Generate unified report
    generate_comparison_report(args.out_dir, args.model)


if __name__ == "__main__":
    main()
