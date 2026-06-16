from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import AsyncIterator, Optional

from src.cache.prefix_tree import CacheTier, PrefixTree
from src.cache.session_cache import SessionManager
from src.cache.tiered_store import TieredStore
from src.profiler.cost_model import CostModel
from src.profiler.tracer import RequestPhase


@dataclass
class InstanceConfig:
    instance_id: int
    gpu_memory_gb: float = 80.0
    model_name: str = "meta-llama/Llama-3-8B"


@dataclass
class GenerationResult:
    request_id: str
    output_tokens: list[int]
    output_text: str
    prompt_tokens: int
    cache_hit_tokens: int
    prefill_ms: float
    decode_ms: float
    total_ms: float


class VLLMBackend:
    """Wraps a single vLLM instance (or simulates one for testing).

    In production, this would hold an AsyncLLMEngine. For the simulator,
    it uses the CostModel to estimate latencies.
    """

    def __init__(
        self,
        config: InstanceConfig,
        cost_model: Optional[CostModel] = None,
        tiered_store: Optional[TieredStore] = None,
        simulate: bool = True,
    ):
        self.config = config
        self.cost_model = cost_model or CostModel()
        self.store = tiered_store or TieredStore(
            instance_id=config.instance_id,
            kv_cache_bytes_per_token=self.cost_model.model_config.kv_cache_bytes_per_token,
        )
        self.simulate = simulate
        self._engine = None  # vllm.AsyncLLMEngine when not simulating

        self._active_requests: int = 0

    @property
    def instance_id(self) -> int:
        return self.config.instance_id

    @property
    def active_requests(self) -> int:
        return self._active_requests

    @property
    def gpu_free_bytes(self) -> int:
        return self.store.gpu_free_bytes()

    async def generate(
        self,
        request_id: str,
        tokens: tuple[int, ...],
        cache_hit_tokens: int = 0,
        max_output_tokens: int = 256,
    ) -> GenerationResult:
        self._active_requests += 1

        try:
            if self.simulate:
                return await self._simulate_generate(
                    request_id, tokens, cache_hit_tokens, max_output_tokens
                )
            else:
                raise NotImplementedError(
                    "Real vLLM integration requires vllm package. "
                    "Install with: pip install memserve[serving]"
                )
        finally:
            self._active_requests -= 1

    async def _simulate_generate(
        self,
        request_id: str,
        tokens: tuple[int, ...],
        cache_hit_tokens: int,
        max_output_tokens: int,
    ) -> GenerationResult:
        prompt_tokens = len(tokens)
        prefill_ms = self.cost_model.prefill_time_ms(prompt_tokens, cache_hit_tokens)
        decode_ms = self.cost_model.decode_time_ms(max_output_tokens)

        # simulate latency
        await asyncio.sleep(prefill_ms / 1000.0)
        await asyncio.sleep(decode_ms / 1000.0)

        fake_output = list(range(max_output_tokens))
        return GenerationResult(
            request_id=request_id,
            output_tokens=fake_output,
            output_text=f"[simulated output: {max_output_tokens} tokens]",
            prompt_tokens=prompt_tokens,
            cache_hit_tokens=cache_hit_tokens,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            total_ms=prefill_ms + decode_ms,
        )

    def get_tier_utilization(self) -> dict[CacheTier, float]:
        return self.store.get_tier_utilization()
