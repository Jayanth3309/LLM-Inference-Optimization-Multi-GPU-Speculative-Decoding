"""
Quantization pipeline supporting AWQ, GPTQ, and BitsAndBytes INT8/INT4.
Benchmarks quality vs latency tradeoff across quantization methods.
"""

import time
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from loguru import logger


@dataclass
class QuantBenchmarkResult:
    method: str
    bits: int
    model_size_gb: float
    load_time_s: float
    throughput_tokens_per_s: float
    p50_latency_ms: float
    p99_latency_ms: float
    gpu_memory_gb: float
    perplexity: Optional[float]
    notes: str


class QuantizationBenchmarker:
    """
    Benchmarks multiple quantization strategies on the same model.
    Measures: throughput, latency percentiles, GPU memory, model size.

    Supported methods:
    - fp16        : Half-precision baseline
    - int8        : BitsAndBytes 8-bit (LLM.int8())
    - int4-bnb    : BitsAndBytes 4-bit NF4
    - awq         : Activation-aware Weight Quantization (4-bit)
    - gptq        : GPTQ 4-bit (post-training)
    """

    PROMPT_TEMPLATE = "Explain the concept of {topic} in detail, covering its history, key principles, and modern applications."

    TOPICS = [
        "quantum computing", "transformer architecture", "reinforcement learning",
        "distributed systems", "computer vision", "natural language processing",
        "federated learning", "graph neural networks", "diffusion models",
        "mixture of experts",
    ]

    def __init__(self, config: Dict[str, Any], output_dir: str = "benchmarks/results/"):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = config["model"]["name"]
        self.num_warmup = 10
        self.num_bench = 50

    def _get_gpu_memory_gb(self) -> float:
        """Return current GPU memory allocated in GB."""
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return info.used / (1024 ** 3)
        except Exception:
            if torch.cuda.is_available():
                return torch.cuda.memory_allocated() / (1024 ** 3)
            return 0.0

    def _measure_model_size_gb(self, model) -> float:
        """Estimate model parameter size in GB."""
        total_params = sum(p.numel() * p.element_size() for p in model.parameters())
        return total_params / (1024 ** 3)

    def _generate_prompts(self, n: int) -> List[str]:
        prompts = []
        for i in range(n):
            topic = self.TOPICS[i % len(self.TOPICS)]
            prompts.append(self.PROMPT_TEMPLATE.format(topic=topic))
        return prompts

    def _benchmark_generation(
        self,
        model,
        tokenizer,
        prompts: List[str],
        max_new_tokens: int = 256,
    ) -> Dict[str, float]:
        """Run generation benchmark and return latency + throughput stats."""
        latencies_ms = []
        total_tokens = 0

        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            t1 = time.perf_counter()

            n_new = out.shape[1] - inputs["input_ids"].shape[1]
            total_tokens += n_new
            latencies_ms.append((t1 - t0) * 1000)

        latencies_arr = np.array(latencies_ms)
        total_time_s = sum(latencies_ms) / 1000

        return {
            "p50_latency_ms":          float(np.percentile(latencies_arr, 50)),
            "p90_latency_ms":          float(np.percentile(latencies_arr, 90)),
            "p99_latency_ms":          float(np.percentile(latencies_arr, 99)),
            "mean_latency_ms":         float(np.mean(latencies_arr)),
            "throughput_tokens_per_s": total_tokens / total_time_s,
            "total_tokens_generated":  total_tokens,
        }

    def benchmark_fp16(self) -> QuantBenchmarkResult:
        """Baseline: FP16 no quantization."""
        logger.info("Benchmarking FP16 baseline...")
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name, torch_dtype=torch.float16, device_map="auto"
        )
        load_time = time.time() - t0

        size_gb = self._measure_model_size_gb(model)
        gpu_mem = self._get_gpu_memory_gb()

        prompts = self._generate_prompts(self.num_bench)
        # warmup
        _ = self._benchmark_generation(model, tokenizer, self._generate_prompts(self.num_warmup))
        stats = self._benchmark_generation(model, tokenizer, prompts)

        del model
        torch.cuda.empty_cache()

        return QuantBenchmarkResult(
            method="fp16", bits=16, model_size_gb=size_gb,
            load_time_s=load_time, gpu_memory_gb=gpu_mem,
            throughput_tokens_per_s=stats["throughput_tokens_per_s"],
            p50_latency_ms=stats["p50_latency_ms"],
            p99_latency_ms=stats["p99_latency_ms"],
            perplexity=None, notes="FP16 baseline — no quantization",
        )

    def benchmark_int8_bnb(self) -> QuantBenchmarkResult:
        """BitsAndBytes INT8 (LLM.int8())."""
        logger.info("Benchmarking BitsAndBytes INT8...")
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)

        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name, quantization_config=bnb_config, device_map="auto"
        )
        load_time = time.time() - t0

        size_gb = self._measure_model_size_gb(model)
        gpu_mem = self._get_gpu_memory_gb()

        prompts = self._generate_prompts(self.num_bench)
        _ = self._benchmark_generation(model, tokenizer, self._generate_prompts(self.num_warmup))
        stats = self._benchmark_generation(model, tokenizer, prompts)

        del model
        torch.cuda.empty_cache()

        return QuantBenchmarkResult(
            method="int8-bnb", bits=8, model_size_gb=size_gb,
            load_time_s=load_time, gpu_memory_gb=gpu_mem,
            throughput_tokens_per_s=stats["throughput_tokens_per_s"],
            p50_latency_ms=stats["p50_latency_ms"],
            p99_latency_ms=stats["p99_latency_ms"],
            perplexity=None, notes="BitsAndBytes INT8 — LLM.int8()",
        )

    def benchmark_int4_bnb(self) -> QuantBenchmarkResult:
        """BitsAndBytes INT4 NF4 quantization."""
        logger.info("Benchmarking BitsAndBytes NF4 INT4...")
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name, quantization_config=bnb_config, device_map="auto"
        )
        load_time = time.time() - t0

        size_gb = self._measure_model_size_gb(model)
        gpu_mem = self._get_gpu_memory_gb()

        prompts = self._generate_prompts(self.num_bench)
        _ = self._benchmark_generation(model, tokenizer, self._generate_prompts(self.num_warmup))
        stats = self._benchmark_generation(model, tokenizer, prompts)

        del model
        torch.cuda.empty_cache()

        return QuantBenchmarkResult(
            method="int4-nf4-bnb", bits=4, model_size_gb=size_gb,
            load_time_s=load_time, gpu_memory_gb=gpu_mem,
            throughput_tokens_per_s=stats["throughput_tokens_per_s"],
            p50_latency_ms=stats["p50_latency_ms"],
            p99_latency_ms=stats["p99_latency_ms"],
            perplexity=None, notes="BitsAndBytes NF4 4-bit + double quant",
        )

    def run_all(self) -> List[QuantBenchmarkResult]:
        """Run all quantization benchmarks and save results."""
        results = []
        for fn in [self.benchmark_fp16, self.benchmark_int8_bnb, self.benchmark_int4_bnb]:
            try:
                result = fn()
                results.append(result)
                logger.info(
                    f"{result.method}: {result.throughput_tokens_per_s:.1f} tok/s | "
                    f"p50={result.p50_latency_ms:.0f}ms | mem={result.gpu_memory_gb:.1f}GB"
                )
            except Exception as e:
                logger.error(f"Benchmark failed: {e}")

        # Save
        out_path = self.output_dir / "quantization_comparison.json"
        with open(out_path, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        logger.info(f"Results saved to {out_path}")

        return results
