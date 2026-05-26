"""
Production LLM inference API.
Supports streaming and non-streaming generation,
exposes Prometheus metrics, and handles concurrent requests
via vLLM's continuous batching engine.
"""

import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from starlette.responses import PlainTextResponse
from loguru import logger

from src.server.multi_gpu_engine import MultiGPUInferenceEngine
from src.monitoring.gpu_monitor import GPUMonitor


# ── Globals ───────────────────────────────────────────────────────────────────
engine: MultiGPUInferenceEngine = None
gpu_monitor: GPUMonitor = None

REQUESTS_TOTAL    = Counter("llm_requests_total", "Total inference requests", ["status"])
TOKENS_GENERATED  = Counter("llm_tokens_generated_total", "Total tokens generated")
LATENCY_HIST      = Histogram("llm_latency_ms", "Request latency in ms",
                               buckets=[50, 100, 200, 500, 1000, 2000, 5000])
TTFT_HIST         = Histogram("llm_ttft_ms", "Time to first token in ms",
                               buckets=[10, 25, 50, 100, 200, 500, 1000])
QUEUE_GAUGE       = Gauge("llm_queue_depth", "Current request queue depth")
GPU_UTIL_GAUGE    = Gauge("llm_gpu_utilization_pct", "GPU utilization %", ["gpu_id"])
GPU_MEM_GAUGE     = Gauge("llm_gpu_memory_used_gb", "GPU memory used GB", ["gpu_id"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, gpu_monitor

    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)

    engine = MultiGPUInferenceEngine(config)
    engine.initialize()

    gpu_monitor = GPUMonitor(config, GPU_UTIL_GAUGE, GPU_MEM_GAUGE)
    await gpu_monitor.start()

    logger.info("LLM inference API ready")
    yield

    await gpu_monitor.stop()
    logger.info("Shutdown complete")


app = FastAPI(
    title="Multi-GPU LLM Inference API",
    description="Production LLM serving with tensor parallelism, speculative decoding, and continuous batching",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ── Schemas ───────────────────────────────────────────────────────────────────
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8192)
    max_new_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    stream: bool = False
    request_id: Optional[str] = None


class GenerateResponse(BaseModel):
    request_id: str
    generated_text: str
    prompt_tokens: int
    generated_tokens: int
    latency_ms: float
    ttft_ms: float
    tokens_per_second: float


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    stats = engine.get_stats() if engine else {}
    return {"status": "healthy", **stats}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    return generate_latest()


@app.post("/generate")
async def generate(req: GenerateRequest, request: Request):
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    request_id = req.request_id or str(uuid.uuid4())
    REQUESTS_TOTAL.labels(status="started").inc()
    t_start = time.perf_counter()
    first_token_time = None

    if req.stream:
        async def stream_generator() -> AsyncIterator[str]:
            nonlocal first_token_time
            try:
                async for token in engine.generate(
                    prompt=req.prompt,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    stream=True,
                    request_id=request_id,
                ):
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                        TTFT_HIST.observe((first_token_time - t_start) * 1000)
                    yield f"data: {token}\n\n"
                yield "data: [DONE]\n\n"
                REQUESTS_TOTAL.labels(status="success").inc()
            except Exception as e:
                logger.error(f"Stream error: {e}")
                REQUESTS_TOTAL.labels(status="error").inc()
                yield f"data: [ERROR] {str(e)}\n\n"

        return StreamingResponse(stream_generator(), media_type="text/event-stream")

    # Non-streaming
    generated_text = ""
    try:
        async for chunk in engine.generate(
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            stream=False,
            request_id=request_id,
        ):
            generated_text = chunk
            if first_token_time is None:
                first_token_time = time.perf_counter()
    except Exception as e:
        REQUESTS_TOTAL.labels(status="error").inc()
        raise HTTPException(status_code=500, detail=str(e))

    total_ms = (time.perf_counter() - t_start) * 1000
    ttft_ms = (first_token_time - t_start) * 1000 if first_token_time else total_ms
    gen_tokens = len(generated_text.split())

    LATENCY_HIST.observe(total_ms)
    TTFT_HIST.observe(ttft_ms)
    TOKENS_GENERATED.inc(gen_tokens)
    REQUESTS_TOTAL.labels(status="success").inc()

    return GenerateResponse(
        request_id=request_id,
        generated_text=generated_text,
        prompt_tokens=len(req.prompt.split()),
        generated_tokens=gen_tokens,
        latency_ms=round(total_ms, 2),
        ttft_ms=round(ttft_ms, 2),
        tokens_per_second=round(gen_tokens / (total_ms / 1000), 2),
    )


@app.delete("/requests/{request_id}")
async def abort_request(request_id: str):
    if engine:
        await engine.abort(request_id)
    return {"status": "aborted", "request_id": request_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False, workers=1)
