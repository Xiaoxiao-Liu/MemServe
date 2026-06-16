"""Tests for the simulator."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from simulator.cluster_sim import ClusterConfig, ClusterSimulator
from simulator.memory_model import MemoryModel
from simulator.latency_model import LatencyModel
from simulator.workloads import (
    generate_long_doc_qa,
    generate_multi_turn_chat,
    generate_multi_tenant_agent,
)


class TestMemoryModel:
    def test_bytes_per_token(self):
        model = MemoryModel.from_model_name("llama3-8b")
        bpt = model.bytes_per_token
        # 2 (KV) * 32 layers * 8 heads * 128 dim * 2 bytes = 131072
        assert bpt == 131072

    def test_max_tokens_in_gpu(self):
        model = MemoryModel.from_model_name("llama3-8b")
        max_tok = model.max_tokens_in_gpu(gpu_memory_gb=80.0, model_weight_gb=16.0)
        assert max_tok > 0
        assert max_tok < 1_000_000


class TestLatencyModel:
    def test_cache_hit_savings(self):
        model = LatencyModel.default()
        savings = model.cache_hit_savings_ms(10000, cache_hit_tokens=8000)
        assert savings > 0

    def test_restore_vs_recompute(self):
        model = LatencyModel.default()
        comparison = model.compare_restore_vs_recompute(50000)
        assert comparison["cpu_speedup"] > 1.0


class TestWorkloads:
    def test_long_doc_qa(self):
        requests = generate_long_doc_qa(
            num_documents=2, questions_per_doc=5, doc_length_range=(100, 200)
        )
        assert len(requests) == 10
        # all questions for same doc should share prefix
        doc0_requests = [r for r in requests if r.request_id.startswith("doc0")]
        assert len(doc0_requests) == 5
        prefix_len = min(len(r.tokens) for r in doc0_requests) - 100
        for r in doc0_requests:
            assert r.tokens[:prefix_len] == doc0_requests[0].tokens[:prefix_len]

    def test_multi_turn_chat(self):
        requests = generate_multi_turn_chat(
            num_sessions=3, turns_range=(3, 3), tokens_per_turn=10
        )
        assert len(requests) == 9
        # each turn should have growing context
        s0_requests = [r for r in requests if r.session_id == "session_0"]
        lengths = [len(r.tokens) for r in s0_requests]
        assert lengths == sorted(lengths)  # monotonically increasing

    def test_multi_tenant_agent(self):
        requests = generate_multi_tenant_agent(
            num_agents=4, requests_per_agent=3
        )
        assert len(requests) == 12


class TestClusterSimulator:
    def test_basic_simulation(self):
        config = ClusterConfig(num_instances=2, routing_policy="round_robin")
        sim = ClusterSimulator(config)
        requests = generate_long_doc_qa(
            num_documents=2, questions_per_doc=5, doc_length_range=(100, 500)
        )
        result = sim.run(requests)
        assert result.metrics["total_requests"] == 10
        assert 0.0 <= result.metrics["overall_cache_hit_rate"] <= 1.0

    def test_prefix_affinity_beats_round_robin(self):
        requests = generate_long_doc_qa(
            num_documents=2, questions_per_doc=10, doc_length_range=(500, 1000)
        )

        rr_config = ClusterConfig(num_instances=2, routing_policy="round_robin")
        rr_sim = ClusterSimulator(rr_config)
        rr_result = rr_sim.run(requests)

        pa_config = ClusterConfig(num_instances=2, routing_policy="prefix_affinity")
        pa_sim = ClusterSimulator(pa_config)
        pa_result = pa_sim.run(requests)

        assert (pa_result.metrics["overall_cache_hit_rate"]
                >= rr_result.metrics["overall_cache_hit_rate"])

    def test_reset(self):
        config = ClusterConfig(num_instances=2)
        sim = ClusterSimulator(config)
        requests = generate_long_doc_qa(
            num_documents=1, questions_per_doc=3, doc_length_range=(100, 200)
        )
        sim.run(requests)
        sim.reset()
        assert sim.prefix_tree.size == 0
        assert sim.metrics.summary()["total_requests"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
