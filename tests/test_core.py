"""Tests for the prefix tree (radix tree) implementation."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.cache.prefix_tree import PrefixTree, CacheTier


class TestPrefixTree:
    def test_insert_and_match(self):
        tree = PrefixTree()
        tokens = (1, 2, 3, 4, 5)
        tree.insert(tokens, instance_id=0)

        result = tree.match_best((1, 2, 3, 4, 5, 6, 7))
        assert result is not None
        match_len, entry = result
        assert match_len == 5
        assert entry.instance_id == 0

    def test_no_match(self):
        tree = PrefixTree()
        tree.insert((1, 2, 3), instance_id=0)
        result = tree.match_best((4, 5, 6))
        assert result is None

    def test_longest_prefix_match(self):
        tree = PrefixTree()
        tree.insert((1, 2, 3), instance_id=0)
        tree.insert((1, 2, 3, 4, 5), instance_id=1)

        result = tree.match_best((1, 2, 3, 4, 5, 6))
        assert result is not None
        match_len, entry = result
        assert match_len == 5
        assert entry.instance_id == 1

    def test_multiple_matches_different_instances(self):
        tree = PrefixTree()
        tree.insert((1, 2, 3), instance_id=0)
        tree.insert((1, 2, 3, 4), instance_id=1)

        results = tree.match((1, 2, 3, 4, 5))
        assert len(results) == 2
        assert results[0][0] == 4  # longest match first
        assert results[1][0] == 3

    def test_remove(self):
        tree = PrefixTree()
        tree.insert((1, 2, 3), instance_id=0)
        assert tree.size == 1

        removed = tree.remove((1, 2, 3))
        assert removed is True
        assert tree.size == 0
        assert tree.match_best((1, 2, 3)) is None

    def test_remove_nonexistent(self):
        tree = PrefixTree()
        assert tree.remove((1, 2, 3)) is False

    def test_find_by_instance(self):
        tree = PrefixTree()
        tree.insert((1, 2, 3), instance_id=0)
        tree.insert((4, 5, 6), instance_id=0)
        tree.insert((7, 8, 9), instance_id=1)

        entries_0 = tree.find_by_instance(0)
        assert len(entries_0) == 2

        entries_1 = tree.find_by_instance(1)
        assert len(entries_1) == 1

    def test_evict_by_instance(self):
        tree = PrefixTree()
        tree.insert((1, 2, 3), instance_id=0)
        tree.insert((4, 5, 6), instance_id=0)
        tree.insert((7, 8, 9), instance_id=1)

        count = tree.evict_by_instance(0)
        assert count == 2
        assert tree.size == 1

    def test_shared_prefix(self):
        tree = PrefixTree()
        tree.insert((1, 2, 3, 10, 11), instance_id=0)
        tree.insert((1, 2, 3, 20, 21), instance_id=1)

        result = tree.match_best((1, 2, 3, 10, 11, 99))
        assert result is not None
        assert result[0] == 5
        assert result[1].instance_id == 0

    def test_exact_match(self):
        tree = PrefixTree()
        tree.insert((1, 2, 3), instance_id=0)
        result = tree.match_best((1, 2, 3))
        assert result is not None
        assert result[0] == 3

    def test_size(self):
        tree = PrefixTree()
        assert tree.size == 0
        tree.insert((1, 2), instance_id=0)
        assert tree.size == 1
        tree.insert((3, 4), instance_id=0)
        assert tree.size == 2


class TestTieredStore:
    def test_admit_and_release(self):
        from src.cache.tiered_store import TieredStore, TierConfig
        from src.cache.prefix_tree import CacheEntry

        store = TieredStore(
            instance_id=0,
            kv_cache_bytes_per_token=1000,
            gpu_config=TierConfig(capacity_bytes=100000, restore_latency_ms=0),
        )

        entry = CacheEntry(tokens=(1, 2, 3, 4, 5), instance_id=0)
        assert store.can_admit(5, CacheTier.GPU)
        assert store.admit(entry)
        assert store.gpu_free_bytes() == 95000

        store.release(entry)
        assert store.gpu_free_bytes() == 100000

    def test_demote(self):
        from src.cache.tiered_store import TieredStore, TierConfig
        from src.cache.prefix_tree import CacheEntry

        store = TieredStore(
            instance_id=0,
            kv_cache_bytes_per_token=1000,
            gpu_config=TierConfig(capacity_bytes=100000, restore_latency_ms=0),
            cpu_config=TierConfig(capacity_bytes=1000000, restore_latency_ms=5),
        )

        entry = CacheEntry(tokens=(1, 2, 3), instance_id=0, tier=CacheTier.GPU)
        store.admit(entry)
        assert store.demote(entry)
        assert entry.tier == CacheTier.CPU
        assert store.gpu_free_bytes() == 100000


class TestEviction:
    def test_lru_eviction(self):
        import time
        from src.cache.prefix_tree import CacheEntry
        from src.cache.eviction import LRUEviction

        policy = LRUEviction()
        entries = [
            CacheEntry(tokens=(1,) * 100, instance_id=0),
            CacheEntry(tokens=(2,) * 100, instance_id=0),
            CacheEntry(tokens=(3,) * 100, instance_id=0),
        ]
        entries[0].last_access = 1.0
        entries[1].last_access = 3.0
        entries[2].last_access = 2.0

        victims = policy.select_victim(entries, required_bytes=200, bytes_per_token=1)
        assert len(victims) == 2
        assert victims[0].tokens == (1,) * 100  # oldest first

    def test_cost_aware_eviction(self):
        from src.cache.prefix_tree import CacheEntry
        from src.cache.eviction import CostAwareEviction

        policy = CostAwareEviction()
        short_entry = CacheEntry(tokens=tuple(range(10)), instance_id=0)
        long_entry = CacheEntry(tokens=tuple(range(10000)), instance_id=0)

        victims = policy.select_victim(
            [short_entry, long_entry], required_bytes=100, bytes_per_token=1
        )
        # should prefer evicting short entry (lower recompute cost per byte)
        assert victims[0] is short_entry


class TestCostModel:
    def test_prefill_time(self):
        from src.profiler.cost_model import CostModel
        model = CostModel()
        no_cache = model.prefill_time_ms(10000, cache_hit_tokens=0)
        with_cache = model.prefill_time_ms(10000, cache_hit_tokens=8000)
        assert with_cache < no_cache

    def test_cache_benefit_ratio(self):
        from src.profiler.cost_model import CostModel
        model = CostModel()
        ratio_short = model.cache_benefit_ratio(100)
        ratio_long = model.cache_benefit_ratio(100000)
        # longer sequences should have higher benefit ratio
        assert ratio_long > ratio_short

    def test_kv_cache_size(self):
        from src.profiler.cost_model import CostModel, ModelConfig
        config = ModelConfig.llama3_8b()
        model = CostModel(config)
        size = model.kv_cache_mb(1000)
        assert size > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
