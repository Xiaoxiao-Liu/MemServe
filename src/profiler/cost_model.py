from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    num_layers: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2  # fp16

    @property
    def kv_cache_bytes_per_token(self) -> int:
        """Memory for one token's KV cache across all layers.
        KV cache = 2 (K+V) * num_layers * num_kv_heads * head_dim * dtype_bytes
        """
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes

    @staticmethod
    def llama3_8b() -> ModelConfig:
        return ModelConfig(num_layers=32, num_kv_heads=8, head_dim=128, dtype_bytes=2)

    @staticmethod
    def llama3_70b() -> ModelConfig:
        return ModelConfig(num_layers=80, num_kv_heads=8, head_dim=128, dtype_bytes=2)


class CostModel:
    """Models latency and memory costs for LLM inference.

    Used by the router, scheduler, and eviction policy to make
    cost-informed decisions.
    """

    def __init__(self, model_config: Optional[ModelConfig] = None):
        self.model_config = model_config or ModelConfig.llama3_8b()

        # Calibrated from public A100 benchmarks (vLLM throughput reports,
        # NVIDIA A100 datasheet: 2TB/s HBM, 600GB/s NVLink, PCIe Gen4).
        # Prefill base rate ~0.04ms/token matches vLLM profiling for Llama-3-8B
        # at batch_size=1. Quadratic term models O(n^2) attention overhead.
        # Decode rate ~12ms/token reflects autoregressive generation latency.
        self._prefill_ms_per_token_base = 0.04
        self._prefill_quadratic_factor = 1e-7
        self._decode_ms_per_token = 12.0
        self._cpu_to_gpu_bandwidth_gbps = 32.0   # PCIe Gen4 x16
        self._disk_to_cpu_bandwidth_gbps = 3.0    # NVMe SSD sequential read

    def prefill_time_ms(self, num_tokens: int,
                        cache_hit_tokens: int = 0) -> float:
        """Time to prefill a prompt, accounting for cached prefix.

        With cache_hit_tokens, only (num_tokens - cache_hit_tokens) need
        actual computation. The saved work is the main value proposition.
        """
        compute_tokens = max(0, num_tokens - cache_hit_tokens)
        if compute_tokens == 0:
            return 0.0

        linear = self._prefill_ms_per_token_base * compute_tokens
        quadratic = self._prefill_quadratic_factor * compute_tokens * num_tokens
        return linear + quadratic

    def decode_time_ms(self, num_tokens: int) -> float:
        return self._decode_ms_per_token * num_tokens

    def total_inference_time_ms(self, prompt_tokens: int,
                                output_tokens: int,
                                cache_hit_tokens: int = 0) -> float:
        prefill = self.prefill_time_ms(prompt_tokens, cache_hit_tokens)
        decode = self.decode_time_ms(output_tokens)
        return prefill + decode

    def kv_cache_bytes(self, num_tokens: int) -> int:
        return num_tokens * self.model_config.kv_cache_bytes_per_token

    def kv_cache_mb(self, num_tokens: int) -> float:
        return self.kv_cache_bytes(num_tokens) / (1024 * 1024)

    def recompute_cost_ms(self, num_tokens: int) -> float:
        """Cost of recomputing KV cache from scratch if evicted."""
        return self.prefill_time_ms(num_tokens, cache_hit_tokens=0)

    def restore_from_cpu_ms(self, num_tokens: int) -> float:
        """Time to restore KV cache from CPU memory to GPU."""
        size_bytes = self.kv_cache_bytes(num_tokens)
        size_gb = size_bytes / (1024**3)
        return (size_gb / self._cpu_to_gpu_bandwidth_gbps) * 1000

    def restore_from_disk_ms(self, num_tokens: int) -> float:
        """Time to restore KV cache from disk to CPU then to GPU."""
        size_bytes = self.kv_cache_bytes(num_tokens)
        size_gb = size_bytes / (1024**3)
        disk_time = (size_gb / self._disk_to_cpu_bandwidth_gbps) * 1000
        cpu_time = self.restore_from_cpu_ms(num_tokens)
        return disk_time + cpu_time

    def cache_miss_penalty_ms(self, num_tokens: int) -> float:
        """The penalty for not having this prefix cached at all."""
        return self.recompute_cost_ms(num_tokens)

    def cache_benefit_ratio(self, num_tokens: int) -> float:
        """Ratio of recompute time to restore-from-CPU time.
        Higher = more benefit from caching (don't evict this).
        """
        recompute = self.recompute_cost_ms(num_tokens)
        restore = self.restore_from_cpu_ms(num_tokens)
        if restore == 0:
            return float("inf")
        return recompute / restore
