"""Generate plots from benchmark results."""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")


def plot_cache_hit_rate():
    path = os.path.join(PLOTS_DIR, "cache_hit_rate.json")
    if not os.path.exists(path):
        print(f"Skipping cache_hit_rate plot: {path} not found")
        return

    with open(path) as f:
        data = json.load(f)

    policies = list(data.keys())
    hit_rates = [data[p]["cache_hit_rate_token"] for p in policies]
    p99s = [data[p]["latency_p99"] for p in policies]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    bars = ax1.bar(policies, hit_rates, color=["#ff6b6b", "#4ecdc4", "#45b7d1", "#96ceb4"])
    ax1.set_ylabel("Token-Level Cache Hit Rate")
    ax1.set_title("Cache Hit Rate by Routing Policy")
    ax1.set_ylim(0, 1.0)
    for bar, val in zip(bars, hit_rates):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.2%}", ha="center", fontsize=10)

    bars2 = ax2.bar(policies, p99s, color=["#ff6b6b", "#4ecdc4", "#45b7d1", "#96ceb4"])
    ax2.set_ylabel("P99 Latency (ms)")
    ax2.set_title("P99 Latency by Routing Policy")

    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "cache_hit_rate.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_tiered_storage():
    path = os.path.join(PLOTS_DIR, "tiered_storage.json")
    if not os.path.exists(path):
        print(f"Skipping tiered_storage plot: {path} not found")
        return

    with open(path) as f:
        data = json.load(f)

    configs = list(data.keys())
    metrics = ["latency_p50", "latency_p99", "ttft_p99"]
    labels = ["Latency P50", "Latency P99", "TTFT P99"]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(configs))
    width = 0.25

    for i, (metric, label) in enumerate(zip(metrics, labels)):
        values = [data[c][metric] for c in configs]
        ax.bar([xi + i * width for xi in x], values, width, label=label)

    ax.set_xlabel("Configuration")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Tiered Storage vs Evict-and-Recompute")
    ax.set_xticks([xi + width for xi in x])
    ax.set_xticklabels(configs, rotation=15)
    ax.legend()

    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "tiered_storage.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def plot_scalability():
    path = os.path.join(PLOTS_DIR, "scalability.json")
    if not os.path.exists(path):
        print(f"Skipping scalability plot: {path} not found")
        return

    with open(path) as f:
        data = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    session_counts = sorted(set(v["sessions"] for v in data.values()))
    colors = ["#ff6b6b", "#4ecdc4", "#45b7d1"]

    for ax_idx, (metric, label) in enumerate([
        ("cache_hit_rate", "Cache Hit Rate"),
        ("latency_p50", "Latency P50 (ms)"),
        ("latency_p99", "Latency P99 (ms)"),
    ]):
        ax = axes[ax_idx]
        for ci, n_sess in enumerate(session_counts):
            points = [(v["instances"], v[metric])
                      for v in data.values() if v["sessions"] == n_sess]
            points.sort()
            xs, ys = zip(*points)
            ax.plot(xs, ys, "o-", label=f"{n_sess} sessions", color=colors[ci])
        ax.set_xlabel("Number of Instances")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.legend()

    plt.tight_layout()
    out = os.path.join(PLOTS_DIR, "scalability.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved: {out}")


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_cache_hit_rate()
    plot_tiered_storage()
    plot_scalability()
    print("\nAll plots generated.")


if __name__ == "__main__":
    main()
