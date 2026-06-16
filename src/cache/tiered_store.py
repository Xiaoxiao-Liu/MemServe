from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from .prefix_tree import CacheEntry, CacheTier


@dataclass
class TierConfig:
    capacity_bytes: int
    restore_latency_ms: float

    @staticmethod
    def default_gpu(memory_gb: float = 80.0) -> TierConfig:
        return TierConfig(
            capacity_bytes=int(memory_gb * 1024**3),
            restore_latency_ms=0.0,
        )

    @staticmethod
    def default_cpu(memory_gb: float = 256.0) -> TierConfig:
        return TierConfig(
            capacity_bytes=int(memory_gb * 1024**3),
            restore_latency_ms=5.0,
        )

    @staticmethod
    def default_disk(capacity_gb: float = 1000.0) -> TierConfig:
        return TierConfig(
            capacity_bytes=int(capacity_gb * 1024**3),
            restore_latency_ms=100.0,
        )


@dataclass
class TierState:
    config: TierConfig
    used_bytes: int = 0
    entries: dict[tuple[int, ...], CacheEntry] = field(default_factory=dict)

    @property
    def free_bytes(self) -> int:
        return self.config.capacity_bytes - self.used_bytes

    @property
    def utilization(self) -> float:
        if self.config.capacity_bytes == 0:
            return 1.0
        return self.used_bytes / self.config.capacity_bytes


class TieredStore:
    """Manages KV Cache across GPU -> CPU -> Disk tiers for a single instance."""

    def __init__(
        self,
        instance_id: int,
        kv_cache_bytes_per_token: int = 524288,  # ~0.5MB for Llama-3-8B
        gpu_config: Optional[TierConfig] = None,
        cpu_config: Optional[TierConfig] = None,
        disk_config: Optional[TierConfig] = None,
    ):
        self.instance_id = instance_id
        self.kv_cache_bytes_per_token = kv_cache_bytes_per_token

        self.tiers: dict[CacheTier, TierState] = {
            CacheTier.GPU: TierState(config=gpu_config or TierConfig.default_gpu()),
            CacheTier.CPU: TierState(config=cpu_config or TierConfig.default_cpu()),
            CacheTier.DISK: TierState(config=disk_config or TierConfig.default_disk()),
        }

    def token_to_bytes(self, num_tokens: int) -> int:
        return num_tokens * self.kv_cache_bytes_per_token

    def can_admit(self, num_tokens: int, tier: CacheTier = CacheTier.GPU) -> bool:
        return self.tiers[tier].free_bytes >= self.token_to_bytes(num_tokens)

    def admit(self, entry: CacheEntry) -> bool:
        size = self.token_to_bytes(entry.num_tokens)
        tier_state = self.tiers[entry.tier]

        if tier_state.free_bytes < size:
            return False

        tier_state.used_bytes += size
        tier_state.entries[entry.tokens] = entry
        return True

    def release(self, entry: CacheEntry) -> bool:
        tier_state = self.tiers[entry.tier]
        if entry.tokens not in tier_state.entries:
            return False

        size = self.token_to_bytes(entry.num_tokens)
        tier_state.used_bytes -= size
        del tier_state.entries[entry.tokens]
        return True

    def demote(self, entry: CacheEntry) -> bool:
        """Move entry to a lower tier (GPU->CPU or CPU->Disk)."""
        tier_order = [CacheTier.GPU, CacheTier.CPU, CacheTier.DISK]
        current_idx = tier_order.index(entry.tier)
        if current_idx >= len(tier_order) - 1:
            return False

        target_tier = tier_order[current_idx + 1]
        size = self.token_to_bytes(entry.num_tokens)

        if self.tiers[target_tier].free_bytes < size:
            return False

        self.release(entry)
        entry.tier = target_tier
        self.admit(entry)
        return True

    def promote(self, entry: CacheEntry) -> bool:
        """Move entry to a higher tier (Disk->CPU or CPU->GPU)."""
        tier_order = [CacheTier.GPU, CacheTier.CPU, CacheTier.DISK]
        current_idx = tier_order.index(entry.tier)
        if current_idx <= 0:
            return False

        target_tier = tier_order[current_idx - 1]
        size = self.token_to_bytes(entry.num_tokens)

        if self.tiers[target_tier].free_bytes < size:
            return False

        self.release(entry)
        entry.tier = target_tier
        self.admit(entry)
        return True

    def get_restore_latency_ms(self, entry: CacheEntry) -> float:
        return self.tiers[entry.tier].config.restore_latency_ms

    def get_tier_utilization(self) -> dict[CacheTier, float]:
        return {tier: state.utilization for tier, state in self.tiers.items()}

    def get_all_entries(self, tier: Optional[CacheTier] = None) -> list[CacheEntry]:
        if tier is not None:
            return list(self.tiers[tier].entries.values())
        result = []
        for state in self.tiers.values():
            result.extend(state.entries.values())
        return result

    def gpu_free_bytes(self) -> int:
        return self.tiers[CacheTier.GPU].free_bytes

    def total_cached_tokens(self) -> int:
        total = 0
        for state in self.tiers.values():
            for entry in state.entries.values():
                total += entry.num_tokens
        return total
