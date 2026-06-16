from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.profiler.cost_model import CostModel, ModelConfig
from src.router.policies import InstanceState


@dataclass
class AdmissionResult:
    admitted: bool
    reason: str
    estimated_memory_bytes: int = 0
    estimated_prefill_ms: float = 0.0


class AdmissionController:
    """Memory-aware admission control for LLM serving.

    Estimates GPU memory required for a new request and rejects it
    if the target instance cannot accommodate it.
    """

    def __init__(
        self,
        cost_model: Optional[CostModel] = None,
        memory_headroom_ratio: float = 0.1,
        max_queue_depth: int = 128,
    ):
        self.cost_model = cost_model or CostModel()
        self.memory_headroom_ratio = memory_headroom_ratio
        self.max_queue_depth = max_queue_depth

    def estimate_memory(self, prompt_tokens: int,
                        max_output_tokens: int,
                        cache_hit_tokens: int = 0) -> int:
        """Estimate peak GPU memory for this request.
        Only new tokens (not cached) consume additional KV cache memory.
        """
        new_tokens = prompt_tokens - cache_hit_tokens + max_output_tokens
        return self.cost_model.kv_cache_bytes(max(0, new_tokens))

    def check_admission(
        self,
        prompt_tokens: int,
        max_output_tokens: int,
        cache_hit_tokens: int,
        instance_state: InstanceState,
    ) -> AdmissionResult:
        if instance_state.active_requests >= self.max_queue_depth:
            return AdmissionResult(
                admitted=False,
                reason="queue_depth_exceeded",
            )

        est_memory = self.estimate_memory(
            prompt_tokens, max_output_tokens, cache_hit_tokens
        )
        headroom = int(instance_state.gpu_free_bytes * self.memory_headroom_ratio)
        available = instance_state.gpu_free_bytes - headroom

        if est_memory > available:
            return AdmissionResult(
                admitted=False,
                reason="insufficient_gpu_memory",
                estimated_memory_bytes=est_memory,
            )

        est_prefill = self.cost_model.prefill_time_ms(
            prompt_tokens, cache_hit_tokens
        )

        return AdmissionResult(
            admitted=True,
            reason="admitted",
            estimated_memory_bytes=est_memory,
            estimated_prefill_ms=est_prefill,
        )
