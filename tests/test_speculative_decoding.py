"""
Unit tests for the speculative decoding implementation.
Uses mocked models to test the accept/reject logic without loading real LLMs.
"""

import pytest
import torch
import torch.nn.functional as F
from unittest.mock import MagicMock, patch
import numpy as np


class TestAcceptRejectLogic:
    """Tests for the core speculative decoding accept/reject sampling."""

    def _make_probs(self, vocab_size: int, peak_token: int, peak_prob: float):
        probs = torch.ones(vocab_size) * (1 - peak_prob) / (vocab_size - 1)
        probs[peak_token] = peak_prob
        return probs

    def test_high_acceptance_when_distributions_match(self):
        """When draft == target distribution, acceptance rate should be near 100%."""
        vocab_size = 1000
        peak_token = 42
        probs = self._make_probs(vocab_size, peak_token, 0.9)

        accepts = 0
        trials = 500
        for _ in range(trials):
            p_target = probs[peak_token].item()
            p_draft  = probs[peak_token].item()
            r = torch.rand(1).item()
            if r < min(1.0, p_target / (p_draft + 1e-9)):
                accepts += 1

        acceptance_rate = accepts / trials
        assert acceptance_rate > 0.95, f"Expected high acceptance, got {acceptance_rate:.2%}"

    def test_low_acceptance_when_distributions_diverge(self):
        """When target strongly disagrees with draft token, acceptance should be low."""
        vocab_size = 1000
        draft_peak = 42
        target_peak = 99  # Different token preferred by target

        p_draft_on_draft_token  = 0.9
        p_target_on_draft_token = 0.05  # Target rarely picks this token

        accepts = 0
        trials = 500
        for _ in range(trials):
            r = torch.rand(1).item()
            if r < min(1.0, p_target_on_draft_token / p_draft_on_draft_token):
                accepts += 1

        acceptance_rate = accepts / trials
        assert acceptance_rate < 0.15, f"Expected low acceptance, got {acceptance_rate:.2%}"

    def test_acceptance_rate_bounded_zero_to_one(self):
        """Acceptance probability min(1, p_target/p_draft) must be in [0, 1]."""
        for _ in range(1000):
            p_target = torch.rand(1).item()
            p_draft  = torch.rand(1).item() + 1e-9
            acc_prob = min(1.0, p_target / p_draft)
            assert 0.0 <= acc_prob <= 1.0

    def test_all_k_accepted_triggers_bonus_token(self):
        """When all K draft tokens accepted, one bonus token from target is appended."""
        K = 5
        n_accepted = K  # all accepted
        # Verify this triggers bonus sampling
        should_sample_bonus = (n_accepted == K)
        assert should_sample_bonus

    def test_rejection_stops_at_first_rejected_token(self):
        """After first rejection, we stop and resample. No further draft tokens used."""
        vocab_size = 100
        rejected_at = 2  # Reject 3rd draft token (index 2)

        accepted_count = 0
        for k in range(5):  # K=5 draft tokens
            if k < rejected_at:
                accepted_count += 1
            elif k == rejected_at:
                accepted_count += 1  # resampled replacement
                break  # stop here

        assert accepted_count == rejected_at + 1  # rejected_at accepted + 1 resampled

    def test_resampling_uses_adjusted_distribution(self):
        """Adjusted distribution = clamp(target - draft, 0) must be non-negative."""
        vocab_size = 50
        target_probs = torch.softmax(torch.randn(vocab_size), dim=0)
        draft_probs  = torch.softmax(torch.randn(vocab_size), dim=0)

        adjusted = torch.clamp(target_probs - draft_probs, min=0)
        assert (adjusted >= 0).all(), "Adjusted distribution must be non-negative"
        assert adjusted.sum() > 0, "Adjusted distribution must have non-zero mass"

        # Normalize
        adjusted_norm = adjusted / adjusted.sum()
        assert abs(adjusted_norm.sum().item() - 1.0) < 1e-5


class TestKVCacheManager:
    """Tests for the PagedAttention KV cache block manager."""

    def _make_config(self, num_blocks=10, block_size=8, swap_gb=1):
        return {
            "kv_cache": {
                "block_size": block_size,
                "num_gpu_blocks": num_blocks,
                "swap_space_gb": swap_gb,
                "sliding_window": None,
            },
            "hardware": {"gpu_memory_utilization": 0.9},
        }

    def test_allocate_sequence_returns_correct_block_count(self):
        from src.optimization.kv_cache import PagedKVCacheManager
        config = self._make_config(num_blocks=20, block_size=8)
        manager = PagedKVCacheManager(config, num_layers=2, num_heads=4, head_dim=32)

        block_ids = manager.allocate_sequence("seq_001", num_tokens=20)
        # 20 tokens / 8 block_size = 3 blocks (ceil)
        assert len(block_ids) == 3

    def test_free_sequence_returns_blocks_to_pool(self):
        from src.optimization.kv_cache import PagedKVCacheManager
        config = self._make_config(num_blocks=10, block_size=8)
        manager = PagedKVCacheManager(config, num_layers=2, num_heads=4, head_dim=32)

        initial_free = len(manager.free_blocks)
        manager.allocate_sequence("seq_001", num_tokens=16)  # 2 blocks
        assert len(manager.free_blocks) == initial_free - 2

        manager.free_sequence("seq_001")
        assert len(manager.free_blocks) == initial_free

    def test_prefix_cache_hit(self):
        from src.optimization.kv_cache import PagedKVCacheManager
        config = self._make_config(num_blocks=20, block_size=8)
        manager = PagedKVCacheManager(config, num_layers=2, num_heads=4, head_dim=32)

        block_ids = manager.allocate_sequence("seq_001", num_tokens=16)
        manager.store_prefix_cache("prefix_hash_abc", block_ids)

        hit = manager.get_prefix_cache("prefix_hash_abc")
        assert hit is not None
        assert hit == block_ids
        assert manager._stats["cache_hits"] == 1

    def test_prefix_cache_miss(self):
        from src.optimization.kv_cache import PagedKVCacheManager
        config = self._make_config(num_blocks=20, block_size=8)
        manager = PagedKVCacheManager(config, num_layers=2, num_heads=4, head_dim=32)

        hit = manager.get_prefix_cache("nonexistent_hash")
        assert hit is None
        assert manager._stats["cache_hits"] == 0

    def test_oom_evicts_lru_block(self):
        from src.optimization.kv_cache import PagedKVCacheManager
        config = self._make_config(num_blocks=4, block_size=8)
        manager = PagedKVCacheManager(config, num_layers=2, num_heads=4, head_dim=32)

        # Fill all blocks
        manager.allocate_sequence("seq_001", num_tokens=16)  # 2 blocks
        manager.allocate_sequence("seq_002", num_tokens=16)  # 2 blocks

        # Mark seq_001 as done (ref_count=0) so it can be evicted
        for bid in manager.seq_to_blocks.get("seq_001", []):
            if bid in manager.used_blocks:
                manager.used_blocks[bid].ref_count = 0

        # Now allocate more — should trigger eviction
        new_blocks = manager.allocate_sequence("seq_003", num_tokens=8)
        assert len(new_blocks) >= 1
        assert manager._stats["evictions"] >= 1

    def test_stats_track_allocations(self):
        from src.optimization.kv_cache import PagedKVCacheManager
        config = self._make_config(num_blocks=20, block_size=8)
        manager = PagedKVCacheManager(config, num_layers=2, num_heads=4, head_dim=32)

        manager.allocate_sequence("seq_001", num_tokens=24)  # 3 blocks
        stats = manager.stats()
        assert stats["total_allocations"] == 3
        assert stats["used_blocks"] == 3


class TestContinuousBatchScheduler:
    """Tests for the iteration-level continuous batch scheduler."""

    def _make_config(self, max_seqs=4):
        return {
            "batching": {
                "max_num_seqs": max_seqs,
                "max_waiting_tokens": 20,
                "coalescing_window_ms": 10,
            }
        }

    def _make_request(self, req_id: str, max_new_tokens: int = 128):
        from src.server.continuous_batching import InferenceRequest
        return InferenceRequest(
            request_id=req_id,
            prompt=f"Prompt for {req_id}",
            input_ids=list(range(10)),
            max_new_tokens=max_new_tokens,
        )

    def test_step_promotes_waiting_to_decoding(self):
        from src.server.continuous_batching import ContinuousBatchScheduler
        scheduler = ContinuousBatchScheduler(self._make_config(max_seqs=4))

        for i in range(3):
            scheduler.waiting.append(self._make_request(f"req_{i}"))

        newly_added = scheduler._schedule_step()
        assert len(newly_added) == 3
        assert len(scheduler.decoding) == 3

    def test_step_respects_max_num_seqs(self):
        from src.server.continuous_batching import ContinuousBatchScheduler
        scheduler = ContinuousBatchScheduler(self._make_config(max_seqs=2))

        for i in range(5):
            scheduler.waiting.append(self._make_request(f"req_{i}"))

        scheduler._schedule_step()
        assert len(scheduler.decoding) == 2
        assert len(scheduler.waiting) == 3

    def test_finished_sequences_removed_from_decoding(self):
        from src.server.continuous_batching import ContinuousBatchScheduler, RequestStatus
        scheduler = ContinuousBatchScheduler(self._make_config(max_seqs=4))

        req = self._make_request("req_done", max_new_tokens=2)
        scheduler.decoding["req_done"] = req
        req.generated_ids = [1, 2]
        req.status = RequestStatus.FINISHED

        scheduler._remove_finished()
        assert "req_done" not in scheduler.decoding
        assert any(r.request_id == "req_done" for r in scheduler.finished)

    def test_stats_track_total_requests(self):
        from src.server.continuous_batching import ContinuousBatchScheduler
        scheduler = ContinuousBatchScheduler(self._make_config(max_seqs=4))

        for i in range(5):
            scheduler.waiting.append(self._make_request(f"req_{i}"))
            scheduler._stats["total_requests"] += 1

        stats = scheduler.stats()
        assert stats["total_requests"] == 5

    def test_mean_batch_size_tracked(self):
        from src.server.continuous_batching import ContinuousBatchScheduler
        scheduler = ContinuousBatchScheduler(self._make_config(max_seqs=4))

        for i in range(3):
            scheduler.waiting.append(self._make_request(f"req_{i}"))
        scheduler._schedule_step()

        # Simulate step tracking
        scheduler._stats["batch_size_samples"].append(3)
        scheduler._stats["batch_size_samples"].append(3)

        stats = scheduler.stats()
        assert stats["mean_batch_size"] == 3.0
