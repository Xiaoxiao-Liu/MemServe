from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from src.cache.prefix_tree import CacheEntry
from src.profiler.cost_model import CostModel


@dataclass
class PreemptionCandidate:
    request_id: str
    cache_entry: CacheEntry
    recompute_cost_ms: float
    memory_freed_bytes: int

    @property
    def cost_per_byte(self) -> float:
        if self.memory_freed_bytes == 0:
            return float("inf")
        return self.recompute_cost_ms / self.memory_freed_bytes


class PreemptionPolicy(ABC):
    @abstractmethod
    def select_victims(
        self,
        candidates: list[PreemptionCandidate],
        required_bytes: int,
    ) -> list[PreemptionCandidate]:
        ...


class CostAwarePreemption(PreemptionPolicy):
    """Preempt requests with lowest recomputation cost per byte freed.

    Prefer preempting short/cheap requests to preserve expensive long-context
    requests.
    """

    def select_victims(
        self,
        candidates: list[PreemptionCandidate],
        required_bytes: int,
    ) -> list[PreemptionCandidate]:
        sorted_candidates = sorted(candidates, key=lambda c: c.cost_per_byte)

        victims = []
        freed = 0
        for candidate in sorted_candidates:
            if freed >= required_bytes:
                break
            victims.append(candidate)
            freed += candidate.memory_freed_bytes
        return victims


class FIFOPreemption(PreemptionPolicy):
    """Preempt oldest requests first (baseline)."""

    def select_victims(
        self,
        candidates: list[PreemptionCandidate],
        required_bytes: int,
    ) -> list[PreemptionCandidate]:
        sorted_candidates = sorted(
            candidates, key=lambda c: c.cache_entry.created_at
        )

        victims = []
        freed = 0
        for candidate in sorted_candidates:
            if freed >= required_bytes:
                break
            victims.append(candidate)
            freed += candidate.memory_freed_bytes
        return victims


class PreemptionManager:
    """Orchestrates preemption decisions."""

    def __init__(
        self,
        cost_model: Optional[CostModel] = None,
        policy: Optional[PreemptionPolicy] = None,
    ):
        self.cost_model = cost_model or CostModel()
        self.policy = policy or CostAwarePreemption()

    def build_candidates(
        self,
        active_entries: dict[str, CacheEntry],
    ) -> list[PreemptionCandidate]:
        candidates = []
        for req_id, entry in active_entries.items():
            candidates.append(PreemptionCandidate(
                request_id=req_id,
                cache_entry=entry,
                recompute_cost_ms=self.cost_model.recompute_cost_ms(entry.num_tokens),
                memory_freed_bytes=self.cost_model.kv_cache_bytes(entry.num_tokens),
            ))
        return candidates

    def preempt_for_memory(
        self,
        active_entries: dict[str, CacheEntry],
        required_bytes: int,
    ) -> list[PreemptionCandidate]:
        candidates = self.build_candidates(active_entries)
        return self.policy.select_victims(candidates, required_bytes)
