"""Benchmark: Cache Hit Rate vs Routing Policy.

Compares round_robin, prefix_affinity, load_aware, and hybrid routing
on the long_doc_qa workload.
"""
from __future__ import annotations

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator.cluster_sim import ClusterConfig, ClusterSimulator
from simulator.workloads import generate_long_doc_qa


def run_benchmark():
    policies = ["round_robin", "prefix_affinity", "load_aware", "hybrid"]
    requests = generate_long_doc_qa(
        num_documents=5,
        doc_length_range=(8000, 32000),
        questions_per_doc=30,
        seed=42,
    )
    print(f"Workload: long_doc_qa, {len(requests)} requests\n")

    results = {}
    for policy in policies:
        config = ClusterConfig(
            num_instances=4,
            gpu_memory_gb=80.0,
            routing_policy=policy,
            eviction_policy="cost_aware",
        )
        sim = ClusterSimulator(config)
        result = sim.run(requests, verbose=False)

        metrics = result.metrics
        results[policy] = {
            "cache_hit_rate_token": metrics["overall_cache_hit_rate"],
            "cache_hit_rate_request": metrics["request_level_hit_rate"],
            "latency_p50": metrics["latency"]["p50"],
            "latency_p99": metrics["latency"]["p99"],
            "ttft_p50": metrics["ttft"]["p50"],
            "ttft_p99": metrics["ttft"]["p99"],
            "load_balance_cv": metrics["load_balance_cv"],
        }

        print(f"--- {policy} ---")
        print(result.summary)
        print()

    print("=" * 60)
    print("Summary Table:")
    print(f"{'Policy':<20} {'Hit Rate':<12} {'P50 (ms)':<12} {'P99 (ms)':<12} {'Balance CV':<12}")
    print("-" * 68)
    for policy, r in results.items():
        print(
            f"{policy:<20} "
            f"{r['cache_hit_rate_token']:<12.4f} "
            f"{r['latency_p50']:<12.1f} "
            f"{r['latency_p99']:<12.1f} "
            f"{r['load_balance_cv']:<12.4f}"
        )

    output_path = os.path.join(os.path.dirname(__file__), "plots", "cache_hit_rate.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    run_benchmark()
