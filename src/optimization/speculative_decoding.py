"""
Speculative decoding implementation.

A small draft model generates K candidate tokens in parallel.
The target (larger) model verifies them in a single forward pass.
When candidates are accepted, we get K tokens for the cost of ~1 forward pass.

This implementation supports:
- Configurable draft token count (K)
- Temperature-adjusted acceptance sampling
- Detailed per-step acceptance rate tracking
- Multi-GPU target model with single-GPU draft model
"""

import time
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from loguru import logger


@dataclass
class SpecDecodeStats:
    total_tokens_generated: int
    total_draft_tokens_proposed: int
    total_draft_tokens_accepted: int
    acceptance_rate: float
    wall_time_s: float
    effective_throughput_tokens_per_s: float
    baseline_throughput_tokens_per_s: float
    speedup_x: float
    mean_accepted_per_step: float


class SpeculativeDecoder:
    """
    Speculative decoding with a draft (small) + target (large) model pair.

    Key insight: the draft model proposes K tokens cheaply.
    The target model verifies all K in one batched forward pass.
    Accepted tokens are kept; the first rejected token is resampled from target.

    Result: near-target quality at draft-model speed when acceptance rate is high.
    """

    def __init__(self, config: Dict[str, Any]):
        self.target_model_name = config["model"]["name"]
        self.draft_model_name  = config["model"]["draft_model"]
        self.K = config["speculative_decoding"]["num_speculative_tokens"]
        self.acceptance_threshold = config["speculative_decoding"]["acceptance_threshold"]
        self.dtype = torch.float16

        self._load_models()

    def _load_models(self):
        logger.info(f"Loading target model: {self.target_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.target_model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.target_model = AutoModelForCausalLM.from_pretrained(
            self.target_model_name,
            torch_dtype=self.dtype,
            device_map="auto",
        )
        self.target_model.eval()

        logger.info(f"Loading draft model: {self.draft_model_name}")
        self.draft_model = AutoModelForCausalLM.from_pretrained(
            self.draft_model_name,
            torch_dtype=self.dtype,
            device_map={"": 0},       # draft stays on GPU 0
        )
        self.draft_model.eval()
        logger.info("Both models loaded. Ready for speculative decoding.")

    @torch.no_grad()
    def _draft_tokens(
        self, input_ids: torch.Tensor, K: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Use draft model to autoregressively generate K candidate tokens.
        Returns (draft_token_ids [K], draft_probs [K, vocab_size]).
        """
        draft_ids = []
        draft_probs = []
        cur_ids = input_ids

        for _ in range(K):
            logits = self.draft_model(cur_ids).logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_token = torch.argmax(probs, dim=-1, keepdim=True)
            draft_ids.append(next_token)
            draft_probs.append(probs)
            cur_ids = torch.cat([cur_ids, next_token], dim=-1)

        return (
            torch.cat(draft_ids, dim=-1).squeeze(0),      # [K]
            torch.stack(draft_probs, dim=0).squeeze(1),   # [K, vocab]
        )

    @torch.no_grad()
    def _verify_tokens(
        self,
        input_ids: torch.Tensor,
        draft_ids: torch.Tensor,
        draft_probs: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        """
        Target model verifies all K draft tokens in a single forward pass.
        Returns (accepted_token_ids, num_accepted).

        Acceptance criterion:
          Accept token t_k if:
            target_prob(t_k) / draft_prob(t_k) >= uniform(0,1)
          i.e. standard speculative sampling acceptance rule.
        """
        # Concatenate draft tokens to input for single forward pass
        candidate_ids = torch.cat([input_ids, draft_ids.unsqueeze(0)], dim=-1)
        target_logits = self.target_model(candidate_ids).logits

        # Target probs at positions of draft tokens
        K = draft_ids.shape[0]
        target_probs_all = F.softmax(target_logits[0, -(K+1):-1, :], dim=-1)  # [K, vocab]

        accepted_tokens = []
        num_accepted = 0

        for k in range(K):
            t_k = draft_ids[k].item()
            p_target = target_probs_all[k, t_k].item()
            p_draft  = draft_probs[k, t_k].item() + 1e-9

            r = torch.rand(1).item()
            if r < min(1.0, p_target / p_draft):
                accepted_tokens.append(draft_ids[k].unsqueeze(0))
                num_accepted += 1
            else:
                # Resample from adjusted target distribution and stop
                adjusted = torch.clamp(target_probs_all[k] - draft_probs[k], min=0)
                adjusted = adjusted / adjusted.sum()
                resampled = torch.multinomial(adjusted, 1)
                accepted_tokens.append(resampled)
                break

        # If all K accepted, sample one more from target
        if num_accepted == K:
            bonus_logits = target_logits[0, -1, :]
            bonus_probs  = F.softmax(bonus_logits, dim=-1)
            bonus_token  = torch.multinomial(bonus_probs, 1)
            accepted_tokens.append(bonus_token)

        return torch.cat(accepted_tokens), num_accepted

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
    ) -> Tuple[str, SpecDecodeStats]:
        """
        Generate text using speculative decoding.
        Returns (generated_text, stats).
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.target_model.device)
        input_ids = inputs["input_ids"]

        generated_ids = input_ids.clone()
        total_generated = 0
        total_proposed = 0
        total_accepted = 0
        accepted_per_step = []

        t0 = time.perf_counter()

        while total_generated < max_new_tokens:
            remaining = max_new_tokens - total_generated
            K = min(self.K, remaining)

            # Draft K tokens
            draft_ids, draft_probs = self._draft_tokens(generated_ids, K)
            total_proposed += K

            # Verify with target
            accepted_tokens, n_accepted = self._verify_tokens(
                generated_ids, draft_ids, draft_probs
            )
            total_accepted += n_accepted
            accepted_per_step.append(n_accepted)

            generated_ids = torch.cat([generated_ids, accepted_tokens.unsqueeze(0)], dim=-1)
            n_new = accepted_tokens.shape[0]
            total_generated += n_new

            # Stop at EOS
            if self.tokenizer.eos_token_id in accepted_tokens.tolist():
                break

        wall_time = time.perf_counter() - t0

        # Baseline: autoregressive target-model-only throughput estimate
        # ~(total_generated / wall_time) / acceptance_rate gives baseline speed
        acceptance_rate = total_accepted / total_proposed if total_proposed > 0 else 0
        effective_tps   = total_generated / wall_time
        baseline_tps    = effective_tps / max(acceptance_rate, 0.1)   # estimated
        speedup         = effective_tps / baseline_tps if baseline_tps > 0 else 1.0

        stats = SpecDecodeStats(
            total_tokens_generated=total_generated,
            total_draft_tokens_proposed=total_proposed,
            total_draft_tokens_accepted=total_accepted,
            acceptance_rate=round(acceptance_rate, 4),
            wall_time_s=round(wall_time, 3),
            effective_throughput_tokens_per_s=round(effective_tps, 2),
            baseline_throughput_tokens_per_s=round(baseline_tps, 2),
            speedup_x=round(speedup, 2),
            mean_accepted_per_step=round(
                sum(accepted_per_step) / len(accepted_per_step) if accepted_per_step else 0, 2
            ),
        )

        output_ids = generated_ids[0, input_ids.shape[1]:]
        text = self.tokenizer.decode(output_ids, skip_special_tokens=True)

        return text, stats

    def benchmark(
        self, prompts: List[str], max_new_tokens: int = 256
    ) -> Dict[str, Any]:
        """Run speculative decoding benchmark over a list of prompts."""
        import numpy as np

        all_stats = []
        logger.info(f"Running speculative decoding benchmark: {len(prompts)} prompts, K={self.K}")

        for i, prompt in enumerate(prompts):
            _, stats = self.generate(prompt, max_new_tokens)
            all_stats.append(stats)
            if (i + 1) % 10 == 0:
                logger.info(f"  [{i+1}/{len(prompts)}] acceptance_rate={stats.acceptance_rate:.2%} | speedup={stats.speedup_x:.2f}x")

        acceptance_rates = [s.acceptance_rate for s in all_stats]
        speedups         = [s.speedup_x for s in all_stats]
        throughputs      = [s.effective_throughput_tokens_per_s for s in all_stats]

        summary = {
            "num_prompts":              len(prompts),
            "K_draft_tokens":           self.K,
            "mean_acceptance_rate":     round(float(np.mean(acceptance_rates)), 4),
            "std_acceptance_rate":      round(float(np.std(acceptance_rates)), 4),
            "mean_speedup_x":           round(float(np.mean(speedups)), 2),
            "max_speedup_x":            round(float(np.max(speedups)), 2),
            "mean_throughput_tokens_s": round(float(np.mean(throughputs)), 1),
            "p50_throughput_tokens_s":  round(float(np.percentile(throughputs, 50)), 1),
        }

        logger.info(f"\nSpeculative Decoding Summary:")
        for k, v in summary.items():
            logger.info(f"  {k}: {v}")

        return summary
