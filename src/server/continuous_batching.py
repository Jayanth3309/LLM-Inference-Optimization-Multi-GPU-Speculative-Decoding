"""
Continuous batching server (iteration-level scheduling).

Unlike static batching (wait for full batch → process → return),
continuous batching inserts new requests mid-flight at every decode step.
Sequences that finish are immediately replaced by waiting requests.

This matches vLLM's scheduling approach and is the key reason
modern LLM servers achieve 2-4× higher throughput than naive batching.
"""

import asyncio
import time
import uuid
from enum import Enum
from typing import Dict, List, Optional, AsyncIterator
from dataclasses import dataclass, field

import torch
from loguru import logger


class RequestStatus(Enum):
    WAITING    = "waiting"
    PREFILLING = "prefilling"
    DECODING   = "decoding"
    FINISHED   = "finished"
    ABORTED    = "aborted"


@dataclass
class InferenceRequest:
    request_id: str
    prompt: str
    input_ids: List[int]
    max_new_tokens: int
    temperature: float = 1.0
    top_p: float = 0.9
    stream: bool = False
    status: RequestStatus = RequestStatus.WAITING
    generated_ids: List[int] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    first_token_at: Optional[float] = None
    finished_at: Optional[float] = None
    num_prompt_tokens: int = 0

    def __post_init__(self):
        self.num_prompt_tokens = len(self.input_ids)

    @property
    def is_finished(self) -> bool:
        return self.status in (RequestStatus.FINISHED, RequestStatus.ABORTED)

    @property
    def ttft_ms(self) -> Optional[float]:
        """Time to first token in ms."""
        if self.first_token_at:
            return (self.first_token_at - self.created_at) * 1000
        return None

    @property
    def total_latency_ms(self) -> Optional[float]:
        if self.finished_at:
            return (self.finished_at - self.created_at) * 1000
        return None

    @property
    def tokens_per_second(self) -> Optional[float]:
        if self.finished_at and len(self.generated_ids) > 0:
            elapsed = self.finished_at - (self.first_token_at or self.created_at)
            return len(self.generated_ids) / max(elapsed, 1e-9)
        return None


class ContinuousBatchScheduler:
    """
    Iteration-level (continuous) batch scheduler.

    At each decode step:
    1. All currently decoding sequences generate one token
    2. Finished sequences are removed
    3. Waiting sequences are promoted to fill freed capacity
    4. Prefill is done for newly added sequences

    This ensures GPU is always running at max_num_seqs capacity,
    eliminating the idle time of static batching.
    """

    def __init__(self, config: Dict):
        self.max_num_seqs      = config["batching"]["max_num_seqs"]
        self.max_batch_tokens  = config["batching"]["max_waiting_tokens"]
        self.coalescing_window = config["batching"]["coalescing_window_ms"] / 1000

        self.waiting:  List[InferenceRequest] = []
        self.decoding: Dict[str, InferenceRequest] = {}
        self.finished: List[InferenceRequest] = []

        self._lock = asyncio.Lock()
        self._request_events: Dict[str, asyncio.Event] = {}

        self._stats = {
            "total_requests": 0,
            "total_tokens_generated": 0,
            "total_prefill_tokens": 0,
            "scheduler_steps": 0,
            "mean_batch_size": 0.0,
            "batch_size_samples": [],
        }

        logger.info(
            f"ContinuousBatchScheduler initialized: "
            f"max_num_seqs={self.max_num_seqs}"
        )

    async def add_request(self, request: InferenceRequest) -> asyncio.Event:
        """Add a request to the waiting queue. Returns an event signaled on completion."""
        async with self._lock:
            self.waiting.append(request)
            self._stats["total_requests"] += 1
            event = asyncio.Event()
            self._request_events[request.request_id] = event
            logger.debug(f"Request {request.request_id} added. Queue: {len(self.waiting)}")
        return event

    async def abort_request(self, request_id: str):
        async with self._lock:
            for req in self.waiting:
                if req.request_id == request_id:
                    req.status = RequestStatus.ABORTED
                    self.waiting.remove(req)
                    return
            if request_id in self.decoding:
                self.decoding[request_id].status = RequestStatus.ABORTED

    def _schedule_step(self) -> List[InferenceRequest]:
        """
        Promote waiting requests into the decoding batch.
        Called at every iteration step.
        Returns list of newly added requests (need prefill).
        """
        newly_added = []
        available_slots = self.max_num_seqs - len(self.decoding)

        while self.waiting and available_slots > 0:
            req = self.waiting.pop(0)
            if req.status == RequestStatus.ABORTED:
                continue
            req.status = RequestStatus.DECODING
            self.decoding[req.request_id] = req
            newly_added.append(req)
            available_slots -= 1
            self._stats["total_prefill_tokens"] += req.num_prompt_tokens

        return newly_added

    def _remove_finished(self):
        """Remove completed sequences from the decoding batch."""
        finished_ids = [
            rid for rid, req in self.decoding.items()
            if req.is_finished or len(req.generated_ids) >= req.max_new_tokens
        ]
        for rid in finished_ids:
            req = self.decoding.pop(rid)
            req.status = RequestStatus.FINISHED
            req.finished_at = time.time()
            self.finished.append(req)
            self._stats["total_tokens_generated"] += len(req.generated_ids)
            if rid in self._request_events:
                self._request_events[rid].set()
            logger.debug(
                f"Request {rid} finished: {len(req.generated_ids)} tokens, "
                f"latency={req.total_latency_ms:.0f}ms, "
                f"ttft={req.ttft_ms:.0f}ms"
            )

    def step(self, eos_token_id: int, new_tokens: Dict[str, int]):
        """
        Process one decode step:
        1. Append generated tokens
        2. Mark EOS sequences as finished
        3. Remove finished, promote waiting
        """
        for req_id, token_id in new_tokens.items():
            if req_id not in self.decoding:
                continue
            req = self.decoding[req_id]
            if req.first_token_at is None:
                req.first_token_at = time.time()
            req.generated_ids.append(token_id)
            if token_id == eos_token_id or len(req.generated_ids) >= req.max_new_tokens:
                req.status = RequestStatus.FINISHED

        self._remove_finished()
        newly_added = self._schedule_step()

        batch_size = len(self.decoding)
        self._stats["scheduler_steps"] += 1
        self._stats["batch_size_samples"].append(batch_size)

        return newly_added

    def get_current_batch(self) -> List[InferenceRequest]:
        return list(self.decoding.values())

    def stats(self) -> Dict:
        samples = self._stats["batch_size_samples"]
        import numpy as np
        return {
            "total_requests":          self._stats["total_requests"],
            "total_tokens_generated":  self._stats["total_tokens_generated"],
            "total_prefill_tokens":    self._stats["total_prefill_tokens"],
            "scheduler_steps":         self._stats["scheduler_steps"],
            "waiting_queue_size":      len(self.waiting),
            "current_batch_size":      len(self.decoding),
            "mean_batch_size":         round(float(np.mean(samples)), 2) if samples else 0.0,
            "p99_batch_size":          int(np.percentile(samples, 99)) if samples else 0,
        }
