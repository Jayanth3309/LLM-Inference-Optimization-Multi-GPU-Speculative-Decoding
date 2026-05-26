"""
KV Cache optimization utilities.
Implements PagedAttention-style block management, cache eviction policies,
sliding window cache, and prefix caching for shared prompt prefixes.
"""

import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import torch
import numpy as np
from loguru import logger


@dataclass
class CacheBlock:
    block_id: int
    seq_id: str
    layer_idx: int
    token_start: int
    token_end: int
    key_cache: torch.Tensor    # [num_heads, block_size, head_dim]
    value_cache: torch.Tensor  # [num_heads, block_size, head_dim]
    last_accessed: float = field(default_factory=time.time)
    ref_count: int = 0


class PagedKVCacheManager:
    """
    PagedAttention-inspired KV cache manager.

    Instead of pre-allocating contiguous memory per sequence (wasteful),
    uses fixed-size blocks that can be assigned and reclaimed dynamically.
    Enables much higher GPU utilization by eliminating internal fragmentation.

    Key features:
    - Block-level allocation and deallocation
    - LRU eviction when GPU memory is full
    - Prefix caching: shared prompt prefixes reuse the same blocks
    - CPU offloading for evicted blocks (swap space)
    """

    def __init__(self, config: Dict[str, Any], num_layers: int, num_heads: int, head_dim: int):
        self.block_size     = config["kv_cache"]["block_size"]
        self.num_gpu_blocks = config["kv_cache"]["num_gpu_blocks"] or self._compute_gpu_blocks(config)
        self.swap_space_gb  = config["kv_cache"]["swap_space_gb"]
        self.num_layers     = num_layers
        self.num_heads      = num_heads
        self.head_dim       = head_dim

        self.free_blocks: List[int] = list(range(self.num_gpu_blocks))
        self.used_blocks: Dict[int, CacheBlock] = {}
        self.seq_to_blocks: Dict[str, List[int]] = {}
        self.prefix_cache: OrderedDict[str, List[int]] = OrderedDict()

        # CPU swap space for evicted blocks
        self.cpu_blocks: Dict[int, CacheBlock] = {}
        self.num_cpu_blocks = int(self.swap_space_gb * 1024 / self._block_size_mb())

        self._stats = {
            "total_allocations": 0,
            "cache_hits": 0,
            "evictions": 0,
            "swaps_to_cpu": 0,
        }

        logger.info(
            f"KV Cache Manager initialized: "
            f"{self.num_gpu_blocks} GPU blocks, "
            f"{self.num_cpu_blocks} CPU blocks, "
            f"block_size={self.block_size}"
        )

    def _block_size_mb(self) -> float:
        """Memory per block in MB: 2 (K+V) * layers * heads * block_size * head_dim * 2 bytes (fp16)."""
        return 2 * self.num_layers * self.num_heads * self.block_size * self.head_dim * 2 / (1024 ** 2)

    def _compute_gpu_blocks(self, config: Dict[str, Any]) -> int:
        """Auto-compute number of GPU blocks from available memory."""
        if not torch.cuda.is_available():
            return 1000
        total_mem = torch.cuda.get_device_properties(0).total_memory
        model_mem = total_mem * (1 - config["hardware"]["gpu_memory_utilization"])
        block_mb = self._block_size_mb()
        return max(100, int(model_mem / (block_mb * 1024 * 1024)))

    def _allocate_block(self, seq_id: str, layer_idx: int, token_start: int) -> Optional[int]:
        """Allocate a free GPU block. Evict LRU block if necessary."""
        if not self.free_blocks:
            evicted = self._evict_lru()
            if evicted is None:
                return None

        block_id = self.free_blocks.pop(0)
        block = CacheBlock(
            block_id=block_id,
            seq_id=seq_id,
            layer_idx=layer_idx,
            token_start=token_start,
            token_end=token_start + self.block_size,
            key_cache=torch.zeros(self.num_heads, self.block_size, self.head_dim,
                                  dtype=torch.float16, device="cuda"),
            value_cache=torch.zeros(self.num_heads, self.block_size, self.head_dim,
                                    dtype=torch.float16, device="cuda"),
            last_accessed=time.time(),
            ref_count=1,
        )
        self.used_blocks[block_id] = block
        self._stats["total_allocations"] += 1
        return block_id

    def _evict_lru(self) -> Optional[int]:
        """Evict the least recently used block to CPU swap or free it."""
        if not self.used_blocks:
            return None

        # Find LRU block with ref_count == 0 (not currently being decoded)
        lru_block_id = min(
            (bid for bid, b in self.used_blocks.items() if b.ref_count == 0),
            key=lambda bid: self.used_blocks[bid].last_accessed,
            default=None,
        )
        if lru_block_id is None:
            return None

        block = self.used_blocks.pop(lru_block_id)

        # Try to swap to CPU
        if len(self.cpu_blocks) < self.num_cpu_blocks:
            cpu_block = CacheBlock(
                block_id=lru_block_id,
                seq_id=block.seq_id,
                layer_idx=block.layer_idx,
                token_start=block.token_start,
                token_end=block.token_end,
                key_cache=block.key_cache.cpu(),
                value_cache=block.value_cache.cpu(),
                last_accessed=block.last_accessed,
            )
            self.cpu_blocks[lru_block_id] = cpu_block
            self._stats["swaps_to_cpu"] += 1
        else:
            # Just free it
            pass

        self._stats["evictions"] += 1
        self.free_blocks.append(lru_block_id)
        return lru_block_id

    def allocate_sequence(self, seq_id: str, num_tokens: int) -> List[int]:
        """Allocate all blocks needed for a sequence of num_tokens."""
        num_blocks = (num_tokens + self.block_size - 1) // self.block_size
        block_ids = []
        for i in range(num_blocks):
            bid = self._allocate_block(seq_id, layer_idx=0, token_start=i * self.block_size)
            if bid is None:
                logger.warning(f"OOM: could not allocate block {i} for seq {seq_id}")
                break
            block_ids.append(bid)
        self.seq_to_blocks[seq_id] = block_ids
        return block_ids

    def free_sequence(self, seq_id: str):
        """Return all blocks for a finished sequence to the free pool."""
        block_ids = self.seq_to_blocks.pop(seq_id, [])
        for bid in block_ids:
            if bid in self.used_blocks:
                self.used_blocks[bid].ref_count = 0
                del self.used_blocks[bid]
                self.free_blocks.append(bid)

    def get_prefix_cache(self, prefix_hash: str) -> Optional[List[int]]:
        """Check if a prompt prefix is already cached. Returns block IDs if hit."""
        if prefix_hash in self.prefix_cache:
            self._stats["cache_hits"] += 1
            self.prefix_cache.move_to_end(prefix_hash)  # LRU update
            return self.prefix_cache[prefix_hash]
        return None

    def store_prefix_cache(self, prefix_hash: str, block_ids: List[int]):
        """Store block IDs for a completed prefix."""
        self.prefix_cache[prefix_hash] = block_ids
        if len(self.prefix_cache) > 512:  # max prefix cache entries
            self.prefix_cache.popitem(last=False)

    def stats(self) -> Dict[str, Any]:
        hit_rate = (
            self._stats["cache_hits"] /
            max(self._stats["total_allocations"], 1)
        )
        return {
            **self._stats,
            "free_blocks": len(self.free_blocks),
            "used_blocks": len(self.used_blocks),
            "cpu_blocks":  len(self.cpu_blocks),
            "prefix_cache_entries": len(self.prefix_cache),
            "cache_hit_rate": round(hit_rate, 4),
            "gpu_memory_used_gb": round(
                len(self.used_blocks) * self._block_size_mb() / 1024, 2
            ),
        }
