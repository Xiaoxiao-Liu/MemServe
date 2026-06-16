"""Benchmark: Tiered Storage vs Evict-and-Recompute.

Compares latency impact of offloading to CPU vs full recomputation
on the multi_turn_chat workload.
"""
from __future__ import annotations

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator.cluster_sim import ClusterConfig, ClusterSimulator
from simulator.workloads import generate_multi_turn_chat


def run_benchmark():
    requests = generate_multi_turn_chat(
        num_sessions=50,
        turns_range=(5, 15),
        tokens_per_turn=300,
        seed=42,
    )
    print(f"Workload: multi_turn_chat, {len(requests)} requests\n")

    configs = {
        "evict_only": ClusterConfig(
            num_instances=4,
            routing_policy="hybrid",
            eviction_policy="lru",
            enable_tiered_storage=False,
        ),
        "tiered_lru": ClusterConfig(
            num_instances=4,
            routing_policy="hybrid",
            eviction_policy="lru",
            enable_tiered_storage=True,
        ),
        "tiered_cost_aware": ClusterConfig(
            num_instances=4,
            routing_policy="hybrid",
            eviction_policy="cost_aware",
            enable_tiered_storage=True,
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
            "latency_p95": metrics["latency"]["p95"],
            "latency_p99": metrics["latency"]["p99"],
            "ttft_p50": metrics["ttft"]["p50"],
            "ttft_p99": metrics["ttft"]["p99"],
        }

        print(f"--- {name} ---")
        print(result.summary)
        print()

    print("=" * 60)
    print("Summary Table:")
    print(f"{'Config':<25} {'Hit Rate':<12} {'Lat P50':<10} {'Lat P99':<10} {'TTFT P99':<10}")
    print("-" * 67)
    for name, r in results.items():
        print(
            f"{name:<25} "
            f"{r['cache_hit_rate']:<12.4f} "
            f"{r['latency_p50']:<10.1f} "
            f"{r['latency_p99']:<10.1f} "
            f"{r['ttft_p99']:<10.1f}"
        )

    output_path = os.path.join(os.path.dirname(__file__), "plots", "tiered_storage.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    run_benchmark()
