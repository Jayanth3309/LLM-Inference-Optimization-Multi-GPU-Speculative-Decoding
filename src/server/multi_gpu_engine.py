"""
Multi-GPU inference engine using tensor parallelism via vLLM.

Tensor parallelism splits each attention head and MLP weight matrix
across N GPUs — each GPU processes 1/N of the heads in parallel.
For a 13B model across 4xA100-80GB:
  - Each GPU holds 13B/4 ≈ 3.25B parameters
  - All-reduce after each layer fuses partial results
  - Linear scaling of memory, near-linear scaling of throughput

This engine wraps vLLM's AsyncLLMEngine for async continuous batching
with full tensor + pipeline parallelism support.
"""

import asyncio
import time
import uuid
from typing import AsyncIterator, Dict, List, Optional, Any

from loguru import logger

try:
    from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams
    from vllm.outputs import RequestOutput
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    logger.warning("vLLM not installed. Using mock engine for development.")


class MultiGPUInferenceEngine:
    """
    Production LLM inference engine with:
    - Tensor parallelism across N GPUs (vLLM backend)
    - Continuous batching (iteration-level scheduling)
    - PagedAttention KV cache management
    - Async request handling with streaming support
    - Speculative decoding (optional)
    - Full metrics collection
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_name = config["model"]["name"]
        self.tensor_parallel_size = config["hardware"]["tensor_parallel_size"]
        self.dtype = config["model"]["dtype"]
        self.max_model_len = config["model"]["max_model_len"]
        self.gpu_memory_utilization = config["hardware"]["gpu_memory_utilization"]
        self.enable_spec_decode = config["speculative_decoding"]["enabled"]

        self._engine: Optional[Any] = None
        self._stats = {
            "total_requests": 0,
            "total_tokens_generated": 0,
            "request_latencies_ms": [],
            "ttft_ms_list": [],
            "start_time": time.time(),
        }

        logger.info(
            f"Initializing MultiGPUInferenceEngine: "
            f"model={self.model_name}, "
            f"tensor_parallel={self.tensor_parallel_size}, "
            f"dtype={self.dtype}"
        )

    def initialize(self):
        """Build vLLM engine. Call once before serving."""
        if not VLLM_AVAILABLE:
            logger.warning("vLLM unavailable — running in mock mode")
            return

        engine_args_kwargs = dict(
            model=self.model_name,
            tensor_parallel_size=self.tensor_parallel_size,
            dtype=self.dtype,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            trust_remote_code=self.config["model"]["trust_remote_code"],
            block_size=self.config["kv_cache"]["block_size"],
            swap_space=self.config["kv_cache"]["swap_space_gb"],
            disable_log_requests=False,
        )

        # Add speculative decoding if enabled
        if self.enable_spec_decode:
            engine_args_kwargs["speculative_model"] = self.config["model"]["draft_model"]
            engine_args_kwargs["num_speculative_tokens"] = (
                self.config["speculative_decoding"]["num_speculative_tokens"]
            )
            logger.info(
                f"Speculative decoding enabled: "
                f"draft={self.config['model']['draft_model']}, "
                f"K={self.config['speculative_decoding']['num_speculative_tokens']}"
            )

        engine_args = AsyncEngineArgs(**engine_args_kwargs)
        self._engine = AsyncLLMEngine.from_engine_args(engine_args)
        logger.info("vLLM AsyncLLMEngine initialized")

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.8,
        top_p: float = 0.95,
        stream: bool = False,
        request_id: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """
        Async generator yielding tokens as they are produced.
        Supports both streaming and non-streaming modes.
        """
        request_id = request_id or str(uuid.uuid4())
        t_start = time.perf_counter()
        first_token_time = None

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
        ) if VLLM_AVAILABLE else None

        self._stats["total_requests"] += 1

        if not VLLM_AVAILABLE or self._engine is None:
            # Mock response for dev/test
            mock_response = f"[MOCK] Response for: {prompt[:50]}..."
            if stream:
                for token in mock_response.split():
                    yield token + " "
                    await asyncio.sleep(0.01)
            else:
                yield mock_response
            return

        prev_text = ""
        async for output in self._engine.generate(prompt, sampling_params, request_id):
            output: RequestOutput
            if not output.outputs:
                continue

            current_text = output.outputs[0].text
            new_text = current_text[len(prev_text):]
            prev_text = current_text

            if new_text and first_token_time is None:
                first_token_time = time.perf_counter()
                ttft = (first_token_time - t_start) * 1000
                self._stats["ttft_ms_list"].append(ttft)

            if stream and new_text:
                yield new_text

            if output.finished:
                total_latency = (time.perf_counter() - t_start) * 1000
                n_tokens = len(output.outputs[0].token_ids)
                self._stats["total_tokens_generated"] += n_tokens
                self._stats["request_latencies_ms"].append(total_latency)

                if not stream:
                    yield current_text
                break

    async def abort(self, request_id: str):
        """Abort an in-flight request."""
        if self._engine:
            await self._engine.abort(request_id)

    def get_stats(self) -> Dict[str, Any]:
        import numpy as np
        latencies = self._stats["request_latencies_ms"]
        ttfts = self._stats["ttft_ms_list"]
        elapsed = time.time() - self._stats["start_time"]

        return {
            "total_requests":             self._stats["total_requests"],
            "total_tokens_generated":     self._stats["total_tokens_generated"],
            "throughput_req_per_s":       round(self._stats["total_requests"] / max(elapsed, 1), 2),
            "throughput_tokens_per_s":    round(self._stats["total_tokens_generated"] / max(elapsed, 1), 1),
            "p50_latency_ms":             round(float(np.percentile(latencies, 50)), 1) if latencies else 0,
            "p90_latency_ms":             round(float(np.percentile(latencies, 90)), 1) if latencies else 0,
            "p99_latency_ms":             round(float(np.percentile(latencies, 99)), 1) if latencies else 0,
            "mean_ttft_ms":               round(float(np.mean(ttfts)), 1) if ttfts else 0,
            "p99_ttft_ms":                round(float(np.percentile(ttfts, 99)), 1) if ttfts else 0,
            "tensor_parallel_size":       self.tensor_parallel_size,
            "speculative_decoding":       self.enable_spec_decode,
        }
