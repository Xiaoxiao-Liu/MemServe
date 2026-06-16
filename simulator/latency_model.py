from __future__ import annotations

from dataclasses import dataclass

from src.profiler.cost_model import CostModel


@dataclass
class LatencyModel:
    """Wraps CostModel with simulation-specific utilities."""

    cost_model: CostModel

    @staticmethod
    def default() -> LatencyModel:
        return LatencyModel(cost_model=CostModel())

    def prefill_ms(self, num_tokens: int, cache_hit_tokens: int = 0) -> float:
        return self.cost_model.prefill_time_ms(num_tokens, cache_hit_tokens)

    def decode_ms(self, num_tokens: int) -> float:
        return self.cost_model.decode_time_ms(num_tokens)

    def total_ms(self, prompt_tokens: int, output_tokens: int,
                 cache_hit_tokens: int = 0) -> float:
        return self.cost_model.total_inference_time_ms(
            prompt_tokens, output_tokens, cache_hit_tokens
        )

    def cache_hit_savings_ms(self, prompt_tokens: int,
                             cache_hit_tokens: int) -> float:
        """Time saved by having cache_hit_tokens cached."""
        no_cache = self.prefill_ms(prompt_tokens, 0)
        with_cache = self.prefill_ms(prompt_tokens, cache_hit_tokens)
        return no_cache - with_cache

    def restore_from_cpu_ms(self, num_tokens: int) -> float:
        return self.cost_model.restore_from_cpu_ms(num_tokens)

    def restore_from_disk_ms(self, num_tokens: int) -> float:
        return self.cost_model.restore_from_disk_ms(num_tokens)

    def compare_restore_vs_recompute(self, num_tokens: int) -> dict:
        recompute = self.prefill_ms(num_tokens, 0)
        from_cpu = self.restore_from_cpu_ms(num_tokens)
        from_disk = self.restore_from_disk_ms(num_tokens)
        return {
            "num_tokens": num_tokens,
            "recompute_ms": round(recompute, 2),
            "restore_from_cpu_ms": round(from_cpu, 2),
            "restore_from_disk_ms": round(from_disk, 2),
            "cpu_speedup": round(recompute / max(from_cpu, 0.001), 1),
            "disk_speedup": round(recompute / max(from_disk, 0.001), 1),
        }
