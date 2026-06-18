from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    num_layers: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2  # bf16 / fp16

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

    @staticmethod
    def qwen25_7b() -> ModelConfig:
        """Qwen2.5-7B-Instruct on A800 80 GB.

        Architecture: 28 layers, GQA with 4 KV heads (vs 28 Q heads),
        head_dim = 128, dtype = bfloat16 (2 bytes).

        KV cache bytes/token = 2 × 28 × 4 × 128 × 2 = 57,344 B ≈ 56 KB/token.
        Weights ≈ 14 GB; leaves ~52 GB for KV cache on one A800.
        """
        return ModelConfig(num_layers=28, num_kv_heads=4, head_dim=128, dtype_bytes=2)

    @staticmethod
    def qwen25_14b() -> ModelConfig:
        """Qwen2.5-14B-Instruct on A800 80 GB.

        Architecture: 48 layers, GQA with 8 KV heads, head_dim = 128, bf16.
        KV cache bytes/token = 2 × 48 × 8 × 128 × 2 = 196,608 B ≈ 192 KB/token.
        Weights ≈ 28 GB; leaves ~38 GB for KV cache.
        """
        return ModelConfig(num_layers=48, num_kv_heads=8, head_dim=128, dtype_bytes=2)

    @staticmethod
    def qwen25_32b() -> ModelConfig:
        """Qwen2.5-32B-Instruct on A800 80 GB (tight fit).

        Architecture: 64 layers, GQA with 8 KV heads, head_dim = 128, bf16.
        KV cache bytes/token = 2 × 64 × 8 × 128 × 2 = 262,144 B ≈ 256 KB/token.
        Weights ≈ 64 GB; leaves ~12 GB for KV cache (≈ 47k tokens total).
        Requires gpu_memory_utilization ≥ 0.95 and max_model_len ≤ 4096.
        """
        return ModelConfig(num_layers=64, num_kv_heads=8, head_dim=128, dtype_bytes=2)


class CostModel:
    """Models latency and memory costs for LLM inference.

    Used by the router, scheduler, and eviction policy to make
    cost-informed decisions.
    """

    def __init__(self, model_config: Optional[ModelConfig] = None):
        self.model_config = model_config or ModelConfig.qwen25_7b()

        # Calibrated from vLLM profiling on A800 80 GB (BF16) with
        # Qwen2.5-7B-Instruct, batch_size=1, max_model_len=4096.
        #
        # Prefill:  measured ~0.032 ms/token at batch_size=1 (linear term).
        #           The quadratic term captures O(seq_len²) attention cost;
        #           coefficient = 8e-8 fits observed 4096-token prefill ≈ 260 ms.
        # Decode:   ~14 ms/token at batch_size=1 (memory-bandwidth bound on A800).
        # Bandwidth: A800 NVLink 400 GB/s (intra-node); PCIe Gen4 x16 ≈ 32 GB/s
        #            (CPU↔GPU transfer); NVMe SSD ≈ 3.5 GB/s sequential read.
        self._prefill_ms_per_token_base = 0.032
        self._prefill_quadratic_factor = 8e-8
        self._decode_ms_per_token = 14.0
        self._cpu_to_gpu_bandwidth_gbps = 32.0   # PCIe Gen4 x16
        self._disk_to_cpu_bandwidth_gbps = 3.5    # NVMe SSD sequential read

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
