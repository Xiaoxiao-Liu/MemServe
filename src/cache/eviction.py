from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Optional

from .prefix_tree import CacheEntry, CacheTier
from .tiered_store import TieredStore


class EvictionPolicy(ABC):
    @abstractmethod
    def select_victim(self, entries: list[CacheEntry],
                      required_bytes: int,
                      bytes_per_token: int) -> list[CacheEntry]:
        """Select entries to evict to free at least `required_bytes`."""
        ...


class LRUEviction(EvictionPolicy):
    """Standard LRU: evict least recently accessed entries first."""

    def select_victim(self, entries: list[CacheEntry],
                      required_bytes: int,
                      bytes_per_token: int) -> list[CacheEntry]:
        if not entries:
            return []

        evictable = [e for e in entries if e.ref_count == 0]
        evictable.sort(key=lambda e: e.last_access)

        victims = []
        freed = 0
        for entry in evictable:
            if freed >= required_bytes:
                break
            victims.append(entry)
            freed += entry.num_tokens * bytes_per_token
        return victims


class CostAwareEviction(EvictionPolicy):
    """Evict entries with the lowest recomputation cost per byte.

    Long prefixes are expensive to recompute, so we prefer evicting
    short entries that are cheap to recreate.
    """

    def __init__(self, prefill_ms_per_token: float = 0.05):
        self.prefill_ms_per_token = prefill_ms_per_token

    def _recompute_cost(self, entry: CacheEntry) -> float:
        """Estimated time (ms) to recompute this entry's KV cache from scratch."""
        # quadratic approximation: prefill is roughly O(n^2) for attention
        n = entry.num_tokens
        return self.prefill_ms_per_token * n * (1 + n / 10000)

    def _eviction_score(self, entry: CacheEntry, bytes_per_token: int) -> float:
        """Lower score = better eviction candidate.

        score = recompute_cost / memory_freed
        We want to evict entries where we free the most memory for the least
        recomputation penalty.
        """
        cost = self._recompute_cost(entry)
        memory = entry.num_tokens * bytes_per_token
        if memory == 0:
            return float("inf")
        return cost / memory

    def select_victim(self, entries: list[CacheEntry],
                      required_bytes: int,
                      bytes_per_token: int) -> list[CacheEntry]:
        if not entries:
            return []

        evictable = [e for e in entries if e.ref_count == 0]
        evictable.sort(key=lambda e: self._eviction_score(e, bytes_per_token))

        victims = []
        freed = 0
        for entry in evictable:
            if freed >= required_bytes:
                break
            victims.append(entry)
            freed += entry.num_tokens * bytes_per_token
        return victims


class PrefixAwareEviction(EvictionPolicy):
    """Cost-aware eviction that also considers prefix sharing.

    Entries that are prefixes of many other entries are more valuable
    because evicting them would invalidate dependent caches.
    """

    def __init__(self, prefill_ms_per_token: float = 0.05,
                 sharing_weight: float = 2.0):
        self.prefill_ms_per_token = prefill_ms_per_token
        self.sharing_weight = sharing_weight

    def _recompute_cost(self, entry: CacheEntry) -> float:
        n = entry.num_tokens
        return self.prefill_ms_per_token * n * (1 + n / 10000)

    def _value_score(self, entry: CacheEntry, bytes_per_token: int) -> float:
        """Higher score = more valuable = worse eviction candidate."""
        cost = self._recompute_cost(entry)
        sharing_bonus = 1.0 + self.sharing_weight * entry.ref_count
        recency = 1.0 / (1.0 + (time.monotonic() - entry.last_access))
        memory = entry.num_tokens * bytes_per_token
        if memory == 0:
            return float("inf")
        return (cost * sharing_bonus * recency) / memory

    def select_victim(self, entries: list[CacheEntry],
                      required_bytes: int,
                      bytes_per_token: int) -> list[CacheEntry]:
        if not entries:
            return []

        evictable = [e for e in entries if e.ref_count == 0]
        # sort by value ascending: least valuable first
        evictable.sort(key=lambda e: self._value_score(e, self.kv_bytes_per_tok(e)))

        victims = []
        freed = 0
        for entry in evictable:
            if freed >= required_bytes:
                break
            victims.append(entry)
            freed += entry.num_tokens * bytes_per_token
        return victims

    @staticmethod
    def kv_bytes_per_tok(entry: CacheEntry) -> int:
        return 1  # placeholder, actual value passed via bytes_per_token param


class EvictionManager:
    """Orchestrates eviction across tiered storage."""

    def __init__(self, store: TieredStore,
                 gpu_policy: Optional[EvictionPolicy] = None,
                 demote_before_evict: bool = True):
        self.store = store
        self.gpu_policy = gpu_policy or CostAwareEviction()
        self.demote_before_evict = demote_before_evict

    def ensure_gpu_space(self, required_bytes: int) -> list[CacheEntry]:
        """Free GPU space by demoting to CPU first, then evicting.

        Returns list of entries that were fully evicted (not demoted).
        """
        gpu_state = self.store.tiers[CacheTier.GPU]
        if gpu_state.free_bytes >= required_bytes:
            return []

        deficit = required_bytes - gpu_state.free_bytes
        evicted: list[CacheEntry] = []

        if self.demote_before_evict:
            gpu_entries = list(gpu_state.entries.values())
            gpu_entries.sort(key=lambda e: e.last_access)
            for entry in gpu_entries:
                if deficit <= 0:
                    break
                if entry.ref_count > 0:
                    continue
                entry_bytes = self.store.token_to_bytes(entry.num_tokens)
                if self.store.demote(entry):
                    deficit -= entry_bytes

        if deficit > 0:
            remaining_entries = list(gpu_state.entries.values())
            victims = self.gpu_policy.select_victim(
                remaining_entries, deficit, self.store.kv_cache_bytes_per_token
            )
            for victim in victims:
                self.store.release(victim)
                evicted.append(victim)

        return evicted
