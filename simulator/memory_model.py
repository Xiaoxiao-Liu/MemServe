from __future__ import annotations

from dataclasses import dataclass

from src.profiler.cost_model import ModelConfig


@dataclass
class MemoryModel:
    """Models KV Cache memory consumption for simulation."""

    model_config: ModelConfig

    @staticmethod
    def from_model_name(name: str = "llama3-8b") -> MemoryModel:
        configs = {
            "llama3-8b": ModelConfig.llama3_8b(),
            "llama3-70b": ModelConfig.llama3_70b(),
        }
        return MemoryModel(model_config=configs.get(name, ModelConfig.llama3_8b()))

    @property
    def bytes_per_token(self) -> int:
        return self.model_config.kv_cache_bytes_per_token

    def tokens_to_bytes(self, num_tokens: int) -> int:
        return num_tokens * self.bytes_per_token

    def tokens_to_mb(self, num_tokens: int) -> float:
        return self.tokens_to_bytes(num_tokens) / (1024 * 1024)

    def tokens_to_gb(self, num_tokens: int) -> float:
        return self.tokens_to_bytes(num_tokens) / (1024 ** 3)

    def max_tokens_in_memory(self, memory_bytes: int) -> int:
        if self.bytes_per_token == 0:
            return 0
        return memory_bytes // self.bytes_per_token

    def max_tokens_in_gpu(self, gpu_memory_gb: float,
                          model_weight_gb: float = 16.0,
                          overhead_ratio: float = 0.1) -> int:
        """Max tokens that fit in GPU after model weights and overhead."""
        available = gpu_memory_gb - model_weight_gb
        available *= (1.0 - overhead_ratio)
        available_bytes = int(available * 1024 ** 3)
        return self.max_tokens_in_memory(max(0, available_bytes))
