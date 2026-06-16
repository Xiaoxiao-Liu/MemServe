from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from src.cache.prefix_tree import CacheEntry, PrefixTree


@dataclass
class InstanceState:
    instance_id: int
    active_requests: int = 0
    gpu_free_bytes: int = 0
    total_cached_tokens: int = 0

    @property
    def load_score(self) -> float:
        return float(self.active_requests)


@dataclass
class RoutingDecision:
    instance_id: int
    cache_hit_tokens: int = 0
    reason: str = ""


class RoutingPolicy(ABC):
    @abstractmethod
    def select_instance(
        self,
        tokens: tuple[int, ...],
        prefix_tree: PrefixTree,
        instance_states: dict[int, InstanceState],
        session_affinity_instance: Optional[int] = None,
    ) -> RoutingDecision:
        ...


class RoundRobinPolicy(RoutingPolicy):
    """Baseline: round-robin with no cache awareness."""

    def __init__(self):
        self._counter = 0

    def select_instance(
        self,
        tokens: tuple[int, ...],
        prefix_tree: PrefixTree,
        instance_states: dict[int, InstanceState],
        session_affinity_instance: Optional[int] = None,
    ) -> RoutingDecision:
        ids = sorted(instance_states.keys())
        if not ids:
            raise ValueError("No instances available")
        instance_id = ids[self._counter % len(ids)]
        self._counter += 1

        hit_tokens = 0
        match = prefix_tree.match_best(tokens)
        if match and match[1].instance_id == instance_id:
            hit_tokens = match[0]

        return RoutingDecision(
            instance_id=instance_id,
            cache_hit_tokens=hit_tokens,
            reason="round_robin",
        )


class PrefixAffinityPolicy(RoutingPolicy):
    """Route to the instance with the longest cached prefix match."""

    def select_instance(
        self,
        tokens: tuple[int, ...],
        prefix_tree: PrefixTree,
        instance_states: dict[int, InstanceState],
        session_affinity_instance: Optional[int] = None,
    ) -> RoutingDecision:
        if not instance_states:
            raise ValueError("No instances available")

        if session_affinity_instance is not None and session_affinity_instance in instance_states:
            match = prefix_tree.match_best(tokens)
            if match and match[1].instance_id == session_affinity_instance:
                return RoutingDecision(
                    instance_id=session_affinity_instance,
                    cache_hit_tokens=match[0],
                    reason="session_affinity",
                )

        matches = prefix_tree.match(tokens)
        if matches:
            for match_len, entry in matches:
                if entry.instance_id in instance_states:
                    return RoutingDecision(
                        instance_id=entry.instance_id,
                        cache_hit_tokens=match_len,
                        reason="prefix_match",
                    )

        least_loaded = min(instance_states.values(), key=lambda s: s.load_score)
        return RoutingDecision(
            instance_id=least_loaded.instance_id,
            cache_hit_tokens=0,
            reason="no_match_least_loaded",
        )


class LoadAwarePolicy(RoutingPolicy):
    """Route to the least loaded instance, ignoring cache state."""

    def select_instance(
        self,
        tokens: tuple[int, ...],
        prefix_tree: PrefixTree,
        instance_states: dict[int, InstanceState],
        session_affinity_instance: Optional[int] = None,
    ) -> RoutingDecision:
        if not instance_states:
            raise ValueError("No instances available")
        least_loaded = min(instance_states.values(), key=lambda s: s.load_score)
        hit_tokens = 0
        match = prefix_tree.match_best(tokens)
        if match and match[1].instance_id == least_loaded.instance_id:
            hit_tokens = match[0]
        return RoutingDecision(
            instance_id=least_loaded.instance_id,
            cache_hit_tokens=hit_tokens,
            reason="least_loaded",
        )


class HybridPolicy(RoutingPolicy):
    """Weighted combination of prefix affinity and load awareness.

    alpha=1.0 → pure prefix affinity
    alpha=0.0 → pure load-based
    """

    def __init__(self, alpha: float = 0.7):
        self.alpha = alpha

    def _score_instance(self, instance_id: int, match_len: int,
                        state: InstanceState, max_match: int) -> float:
        cache_score = match_len / max(max_match, 1)
        load_score = 1.0 / (1.0 + state.active_requests)
        return self.alpha * cache_score + (1 - self.alpha) * load_score

    def select_instance(
        self,
        tokens: tuple[int, ...],
        prefix_tree: PrefixTree,
        instance_states: dict[int, InstanceState],
        session_affinity_instance: Optional[int] = None,
    ) -> RoutingDecision:
        if not instance_states:
            raise ValueError("No instances available")

        matches = prefix_tree.match(tokens)
        match_by_instance: dict[int, int] = {}
        for match_len, entry in matches:
            iid = entry.instance_id
            if iid in instance_states:
                match_by_instance[iid] = max(match_by_instance.get(iid, 0), match_len)

        max_match = max(match_by_instance.values()) if match_by_instance else len(tokens)

        best_id = -1
        best_score = -1.0
        best_hit = 0

        for iid, state in instance_states.items():
            ml = match_by_instance.get(iid, 0)
            score = self._score_instance(iid, ml, state, max_match)
            if score > best_score:
                best_score = score
                best_id = iid
                best_hit = ml

        return RoutingDecision(
            instance_id=best_id,
            cache_hit_tokens=best_hit,
            reason=f"hybrid_alpha={self.alpha}",
        )
