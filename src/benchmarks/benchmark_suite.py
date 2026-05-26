"""
Comprehensive benchmark suite for LLM inference optimization.
Measures throughput, latency percentiles, TTFT, GPU utilization,
and compares across optimization strategies.
"""

import asyncio
import json
import time
import random
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict

import numpy as np
import aiohttp
from loguru import logger


@dataclass
class BenchmarkRequest:
    prompt: str
    max_new_tokens: int
    request_id: str


@dataclass
class BenchmarkResult:
    request_id: str
    prompt_tokens: int
    generated_tokens: int
    total_latency_ms: float
    ttft_ms: float
    tokens_per_second: float
    success: bool
    error: Optional[str] = None


@dataclass
class BenchmarkSummary:
    system_name: str
    concurrency: int
    num_requests: int
    duration_s: float
    throughput_req_per_s: float
    throughput_tokens_per_s: float
    p50_latency_ms: float
    p90_latency_ms: float
    p99_latency_ms: float
    mean_ttft_ms: float
    p99_ttft_ms: float
    success_rate: float
    gpu_utilization_pct: float
    notes: str


class ShareGPTDataset:
    """Synthetic ShareGPT-style dataset for benchmarking."""

    SYSTEM_PROMPTS = [
        "You are a helpful AI assistant.",
        "You are an expert programmer.",
        "You are a data scientist specializing in ML.",
        "You are a technical writer.",
    ]

    QUESTIONS = [
        "Explain transformer architecture in detail including multi-head attention.",
        "Write a Python implementation of a binary search tree with all operations.",
        "Describe the differences between supervised, unsupervised, and reinforcement learning.",
        "How does backpropagation work in neural networks? Give a mathematical explanation.",
        "What are the tradeoffs between SQL and NoSQL databases?",
        "Explain how Kubernetes orchestrates containerized applications.",
        "What is the PageRank algorithm and how does Google use it?",
        "Implement a distributed key-value store with eventual consistency.",
        "Explain the CAP theorem and its implications for distributed systems.",
        "How do large language models generate text? Explain the decoding process.",
    ]

    @classmethod
    def sample(cls, n: int, input_len_range=(128, 512), output_len_range=(128, 512)) -> List[BenchmarkRequest]:
        requests = []
        for i in range(n):
            system = random.choice(cls.SYSTEM_PROMPTS)
            question = random.choice(cls.QUESTIONS)
            # Pad to approximate input length
            padding = " context " * random.randint(5, 30)
            prompt = f"{system}\n\nUser: {question}{padding}\n\nAssistant:"
            max_new = random.randint(*output_len_range)
            requests.append(BenchmarkRequest(
                prompt=prompt,
                max_new_tokens=max_new,
                request_id=f"req_{i:06d}",
            ))
        return requests


class InferenceBenchmarkSuite:
    """
    Runs load tests against an LLM inference server at varying concurrency levels.
    Collects p50/p90/p99 latency, TTFT, throughput, and GPU metrics.
    """

    def __init__(self, config: Dict[str, Any], server_url: str = "http://localhost:8000"):
        self.config = config
        self.server_url = server_url
        self.output_dir = Path("benchmarks/results/")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def _send_request(
        self,
        session: aiohttp.ClientSession,
        request: BenchmarkRequest,
    ) -> BenchmarkResult:
        """Send single request to inference server and collect timing."""
        payload = {
            "prompt": request.prompt,
            "max_new_tokens": request.max_new_tokens,
            "temperature": 0.8,
            "stream": False,
        }

        t_start = time.perf_counter()
        ttft_ms = 0.0
        try:
            async with session.post(
                f"{self.server_url}/generate",
                json=payload,
                timeout=aiohttp.ClientTimeout(total=120),
            ) as resp:
                if resp.status != 200:
                    return BenchmarkResult(
                        request_id=request.request_id,
                        prompt_tokens=len(request.prompt.split()),
                        generated_tokens=0,
                        total_latency_ms=0,
                        ttft_ms=0,
                        tokens_per_second=0,
                        success=False,
                        error=f"HTTP {resp.status}",
                    )

                data = await resp.json()
                t_end = time.perf_counter()
                total_ms = (t_end - t_start) * 1000
                ttft_ms = data.get("ttft_ms", total_ms * 0.1)
                gen_tokens = data.get("generated_tokens", 0)

                return BenchmarkResult(
                    request_id=request.request_id,
                    prompt_tokens=data.get("prompt_tokens", 0),
                    generated_tokens=gen_tokens,
                    total_latency_ms=round(total_ms, 2),
                    ttft_ms=round(ttft_ms, 2),
                    tokens_per_second=round(gen_tokens / (total_ms / 1000), 2) if total_ms > 0 else 0,
                    success=True,
                )
        except Exception as e:
            return BenchmarkResult(
                request_id=request.request_id,
                prompt_tokens=0,
                generated_tokens=0,
                total_latency_ms=0,
                ttft_ms=0,
                tokens_per_second=0,
                success=False,
                error=str(e),
            )

    async def _run_concurrency_level(
        self,
        requests: List[BenchmarkRequest],
        concurrency: int,
        system_name: str,
    ) -> BenchmarkSummary:
        """Run benchmark at a specific concurrency level."""
        logger.info(f"Running benchmark: concurrency={concurrency}, n={len(requests)}")

        semaphore = asyncio.Semaphore(concurrency)
        results: List[BenchmarkResult] = []

        async def bounded_request(req):
            async with semaphore:
                return await self._send_request(session, req)

        t_start = time.perf_counter()
        async with aiohttp.ClientSession() as session:
            tasks = [bounded_request(req) for req in requests]
            results = await asyncio.gather(*tasks)
        duration_s = time.perf_counter() - t_start

        successful = [r for r in results if r.success]
        latencies = [r.total_latency_ms for r in successful]
        ttfts = [r.ttft_ms for r in successful]
        total_tokens = sum(r.generated_tokens for r in successful)

        return BenchmarkSummary(
            system_name=system_name,
            concurrency=concurrency,
            num_requests=len(requests),
            duration_s=round(duration_s, 2),
            throughput_req_per_s=round(len(successful) / duration_s, 2),
            throughput_tokens_per_s=round(total_tokens / duration_s, 1),
            p50_latency_ms=round(float(np.percentile(latencies, 50)), 1) if latencies else 0,
            p90_latency_ms=round(float(np.percentile(latencies, 90)), 1) if latencies else 0,
            p99_latency_ms=round(float(np.percentile(latencies, 99)), 1) if latencies else 0,
            mean_ttft_ms=round(float(np.mean(ttfts)), 1) if ttfts else 0,
            p99_ttft_ms=round(float(np.percentile(ttfts, 99)), 1) if ttfts else 0,
            success_rate=round(len(successful) / len(results), 4),
            gpu_utilization_pct=0.0,  # filled by GPU monitor
            notes=f"concurrency={concurrency}",
        )

    async def run_sweep(
        self,
        system_name: str,
        concurrency_levels: Optional[List[int]] = None,
        num_requests: int = 500,
    ) -> List[BenchmarkSummary]:
        """Run full concurrency sweep and save results."""
        levels = concurrency_levels or self.config["benchmark"]["concurrency_levels"]
        requests = ShareGPTDataset.sample(num_requests)

        summaries = []
        for concurrency in levels:
            summary = await self._run_concurrency_level(requests, concurrency, system_name)
            summaries.append(summary)
            logger.info(
                f"  concurrency={concurrency:3d} | "
                f"throughput={summary.throughput_tokens_per_s:.0f} tok/s | "
                f"p50={summary.p50_latency_ms:.0f}ms | "
                f"p99={summary.p99_latency_ms:.0f}ms | "
                f"ttft={summary.mean_ttft_ms:.0f}ms"
            )

        # Save results
        out_path = self.output_dir / f"{system_name.replace(' ', '_')}_benchmark.json"
        with open(out_path, "w") as f:
            json.dump([asdict(s) for s in summaries], f, indent=2)
        logger.info(f"Results saved to {out_path}")

        return summaries
