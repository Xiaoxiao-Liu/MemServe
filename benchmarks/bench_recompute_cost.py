"""Benchmark: Cost-Aware vs LRU Eviction under memory pressure.

Compares eviction strategies on the multi_tenant_agent workload
which creates high memory pressure with many concurrent agents.
"""
from __future__ import annotations

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator.cluster_sim import ClusterConfig, ClusterSimulator
from simulator.workloads import generate_multi_tenant_agent


def run_benchmark():
    requests = generate_multi_tenant_agent(
        num_agents=30,
        requests_per_agent=15,
        seed=42,
    )
    print(f"Workload: multi_tenant_agent, {len(requests)} requests\n")

    configs = {
        "lru": ClusterConfig(
            num_instances=4,
            routing_policy="prefix_affinity",
            eviction_policy="lru",
        ),
        "cost_aware": ClusterConfig(
            num_instances=4,
            routing_policy="prefix_affinity",
            eviction_policy="cost_aware",
        ),
    }

    results = {}
    for name, config in configs.items():
        sim = ClusterSimulator(config)
        result = sim.run(requests, verbose=False)

        metrics = result.metrics
        results[name] = {
            "cache_hit_rate": metrics["overall_cache_hit_rate"],
            "latency_p50": metrics["latency"]["p50"],
            "latency_p99": metrics["latency"]["p99"],
            "ttft_p50": metrics["ttft"]["p50"],
            "ttft_p99": metrics["ttft"]["p99"],
        }

        print(f"--- {name} ---")
        print(result.summary)
        print()

    output_path = os.path.join(os.path.dirname(__file__), "plots", "recompute_cost.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    run_benchmark()
