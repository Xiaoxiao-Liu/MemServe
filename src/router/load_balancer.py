from __future__ import annotations

from typing import Optional

from src.cache.prefix_tree import PrefixTree
from .policies import InstanceState


class LoadBalancer:
    """Monitors instance load and provides load-aware utilities."""

    def __init__(self, prefix_tree: PrefixTree):
        self.prefix_tree = prefix_tree
        self._instance_states: dict[int, InstanceState] = {}
        self._max_requests_per_instance: int = 64

    def update_states(self, states: dict[int, InstanceState]) -> None:
        self._instance_states = dict(states)

    def is_overloaded(self, instance_id: int) -> bool:
        state = self._instance_states.get(instance_id)
        if state is None:
            return True
        return state.active_requests >= self._max_requests_per_instance

    def get_least_loaded(self, exclude: Optional[set[int]] = None) -> Optional[int]:
        candidates = self._instance_states
        if exclude:
            candidates = {k: v for k, v in candidates.items() if k not in exclude}
        if not candidates:
            return None
        return min(candidates.values(), key=lambda s: s.load_score).instance_id

    def get_load_distribution(self) -> dict[int, float]:
        total = sum(s.active_requests for s in self._instance_states.values())
        if total == 0:
            return {iid: 0.0 for iid in self._instance_states}
        return {
            iid: s.active_requests / total
            for iid, s in self._instance_states.items()
        }

    def get_cache_distribution(self) -> dict[int, int]:
        """Return total cached tokens per instance."""
        dist: dict[int, int] = {}
        for entry in self.prefix_tree.all_entries():
            iid = entry.instance_id
            dist[iid] = dist.get(iid, 0) + entry.num_tokens
        return dist

    def recommend_rebalance(self) -> list[tuple[int, int]]:
        """Suggest request migrations: list of (from_instance, to_instance).
        Only suggests when load imbalance exceeds 2x.
        """
        if len(self._instance_states) < 2:
            return []

        loads = sorted(self._instance_states.values(),
                       key=lambda s: s.active_requests, reverse=True)
        suggestions = []

        for heavy in loads:
            for light in reversed(loads):
                if heavy.instance_id == light.instance_id:
                    continue
                if heavy.active_requests > 2 * max(light.active_requests, 1):
                    suggestions.append((heavy.instance_id, light.instance_id))
                    break

        return suggestions
