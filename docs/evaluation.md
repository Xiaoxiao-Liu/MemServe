# Evaluation

## Methodology

MemServe is evaluated at two levels:

1. **Simulator-based benchmarks** (`simulator/cluster_sim.py`, `benchmarks/`) —
   calibrated latency and memory models for reproducible evaluation without GPU hardware.
2. **Real A800 experiments** (`experiments/`) — vLLM on single A800 80 GB with
   2233 hospital consultation sessions from 深圳市龙岗区人民医院.

### Simulator Cluster Configuration
- **Instances**: 4 vLLM instances (simulated)
- **GPU Memory per instance**: 80 GB (A100-equivalent)
- **Model**: Llama-3-8B equivalent (32 layers, 32 heads, head_dim=128)
- **KV Cache per token**: ~0.5 MB (fp16, all layers)

### Real GPU Configuration
- **Hardware**: 1 × NVIDIA A800 80 GB
- **Model**: Qwen2.5-7B-Instruct (default), 14B and 32B also supported
- **Dataset**: 2233 real medical consultation sessions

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

## Real GPU Experiments (A800)

### Exp 1 — System-Prompt Prefix Caching (TTFT)

**Question**: How much does system-prompt caching reduce TTFT?

All 2233 sessions share a fixed system prompt (~130 tokens). Two conditions
(100 requests each, same prompts) on one A800 with `enable_prefix_caching`
toggled. Expected: ~50% TTFT reduction.

### Exp 2 — Multi-Turn Session Prefix Caching

**Question**: How does TTFT evolve across turns of the same session?

50 sessions with ≥ 2 patient messages replayed turn by turn. With prefix
caching, turn k+1 reuses KV cache from turns 1..k → TTFT stays flat.
Without caching, TTFT grows linearly with turn number.

### Exp 3 — Cost-Aware vs LRU Eviction (Real Profiling)

**Question**: Which eviction policy preserves more value under memory pressure?

Step 1 profiles real A800 prefill ms/token. Steps 2–3 simulate 200 sessions
through MemServe's prefix tree under constrained GPU KV-cache budget (50k tokens).
Four conditions: LRU / CostAware × GPU-only / GPU+CPU tiered.

### Exp 4 — End-to-End API Integration

**Question**: Does the full serving stack preserve cache benefits over HTTP?

Remote client sends requests via httpx → MemServe API (FastAPI + vLLM).
Phase 1: single-turn (system-prompt reuse). Phase 2: multi-turn sessions
with session_id affinity. Phase 3: server metrics snapshot.
Validates that routing, caching, and session management work end-to-end.

## Reproducing Results

### Simulator benchmarks (no GPU)
```bash
conda activate infra

python -m benchmarks.bench_tiered_storage
python -m benchmarks.bench_scalability
```

### Real GPU experiments (A800)
```bash
conda activate infra
cd MemServe
pip install -e .[serving]

# All local experiments (Exp1-3)
python -m experiments.run_all

# Include Exp4 (needs running API server)
python -m experiments.run_all --with-exp4

# Exp4 only (remote setup)
bash remote/server/start_server.sh --real        # GPU host
python remote/client/run_exp4.py                 # client
```
