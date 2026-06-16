"""Benchmark: Scalability — varying instance count and session count."""
from __future__ import annotations

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulator.cluster_sim import ClusterConfig, ClusterSimulator
from simulator.workloads import generate_multi_turn_chat


def run_benchmark():
    instance_counts = [1, 2, 4, 8]
    session_counts = [50, 100, 200]

    results = {}

    for n_inst in instance_counts:
        for n_sess in session_counts:
            key = f"inst{n_inst}_sess{n_sess}"
            print(f"Running: {n_inst} instances, {n_sess} sessions...")

            requests = generate_multi_turn_chat(
                num_sessions=n_sess,
                turns_range=(3, 8),
                tokens_per_turn=200,
                seed=42,
            )

            config = ClusterConfig(
                num_instances=n_inst,
                routing_policy="hybrid",
                eviction_policy="cost_aware",
            )
            sim = ClusterSimulator(config)
            result = sim.run(requests, verbose=False)

            metrics = result.metrics
            results[key] = {
                "instances": n_inst,
                "sessions": n_sess,
                "total_requests": metrics["total_requests"],
                "cache_hit_rate": metrics["overall_cache_hit_rate"],
                "latency_p50": metrics["latency"]["p50"],
                "latency_p99": metrics["latency"]["p99"],
                "ttft_p50": metrics["ttft"]["p50"],
                "ttft_p99": metrics["ttft"]["p99"],
                "load_balance_cv": metrics["load_balance_cv"],
            }

    print("\n" + "=" * 80)
    print("Scalability Results:")
    print(f"{'Config':<20} {'Requests':<10} {'Hit Rate':<10} {'P50 (ms)':<10} {'P99 (ms)':<10} {'Balance':<10}")
    print("-" * 70)
    for key, r in results.items():
        print(
            f"{key:<20} "
            f"{r['total_requests']:<10} "
            f"{r['cache_hit_rate']:<10.4f} "
            f"{r['latency_p50']:<10.1f} "
            f"{r['latency_p99']:<10.1f} "
            f"{r['load_balance_cv']:<10.4f}"
        )

    output_path = os.path.join(os.path.dirname(__file__), "plots", "scalability.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    run_benchmark()
