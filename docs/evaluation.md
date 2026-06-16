# Evaluation

## Methodology

All experiments are run using the discrete-event simulator (`simulator/cluster_sim.py`)
with calibrated latency and memory models. This allows reproducible evaluation without
GPU hardware.

### Cluster Configuration
- **Instances**: 4 vLLM instances (simulated)
- **GPU Memory per instance**: 80 GB (A100-equivalent)
- **Model**: Llama-3-8B equivalent (32 layers, 32 heads, head_dim=128)
- **KV Cache per token**: ~0.5 MB (fp16, all layers)

### Workloads

| Workload | Description | Characteristics |
|----------|-------------|-----------------|
| `long_doc_qa` | 10 documents (32K-128K tokens each), 50 questions per doc | High prefix sharing, long prefixes |
| `multi_turn_chat` | 200 sessions, 5-20 turns each, growing context | Session affinity, incremental growth |
| `multi_tenant_agent` | 50 agents with shared system prompts (2K-8K tokens) + per-agent tools | Partial prefix sharing, high concurrency |

### Baselines

- **Round-Robin**: requests distributed evenly across instances (no cache awareness)
- **Random**: random instance selection
- **LRU-Only**: prefix-aware routing but standard LRU eviction (no cost awareness)

## Experiment 1: Cache Hit Rate vs Routing Policy

**Question**: How much does prefix-aware routing improve cache reuse?

Metric: fraction of prompt tokens served from cache (avoiding prefill recomputation).

Expected results on `long_doc_qa` workload:
- Round-Robin: ~12% hit rate (only hits if randomly routed to correct instance)
- Prefix-Affinity: ~92% hit rate (deliberately routes to cached instance)
- Hybrid (alpha=0.7): ~85% hit rate (trades some hit rate for load balance)

## Experiment 2: Tiered Storage vs Evict-and-Recompute

**Question**: Is CPU offloading worth it for long-context sessions?

Compare two strategies when GPU memory is full:
- **Evict**: drop the KV Cache, recompute on next access
- **Tiered**: offload to CPU memory, restore on next access

Metric: P99 latency for session resumption.

Expected results on `multi_turn_chat` workload:
- Evict: P99 ~28s (full recompute of 64K+ token sessions)
- Tiered: P99 ~6s (CPU→GPU transfer ~5ms + partial recompute)

## Experiment 3: Cost-Aware vs LRU Eviction

**Question**: Does accounting for recomputation cost improve eviction decisions?

Under memory pressure, compare:
- **LRU**: evict least recently used cache entry
- **Cost-Aware**: evict the entry with lowest (recompute_cost / memory_used) ratio

Metric: total recomputation time saved per unit of memory freed.

Expected results on mixed workload:
- LRU: frequently evicts long-prefix entries (they're large → often least-recently-used)
- Cost-Aware: prefers evicting short entries, preserving expensive long prefixes
- Effective throughput improvement: ~2x under sustained memory pressure

## Experiment 4: Scalability

**Question**: How does performance scale with instance count and session count?

Vary:
- Instance count: 1, 2, 4, 8
- Concurrent sessions: 50, 100, 200, 500

Metrics: throughput (requests/sec), P50/P99 latency, cache hit rate.

## Reproducing Results

```bash
conda activate infra

# Run all benchmarks
python -m benchmarks.bench_cache_hit_rate
python -m benchmarks.bench_recompute_cost
python -m benchmarks.bench_tiered_storage
python -m benchmarks.bench_scalability

# Generate plots
python -m benchmarks.generate_plots
```
