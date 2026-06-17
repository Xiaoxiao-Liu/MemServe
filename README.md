# MemServe: Memory-Aware Distributed LLM Serving System

A prefix-aware distributed scheduling system for LLM inference, optimized for **long-context** and **persistent memory** workloads.

## Motivation

This project originated from a real observation during the SRIBD platform deployment, where I served a Qwen-32B model via vLLM to 200+ daily users. In production, I noticed that many users repeatedly queried the same documents, and multi-turn conversations carried increasingly long context histories. This meant expensive prefill computations were being redundantly repeated across requests — a problem that would only grow worse at larger scale with longer contexts.

That observation motivated MemServe as an independent research project to systematically study and address this problem. The core insight is that long-context LLM serving has fundamentally different requirements from short-request serving:

- **Recomputation is expensive**: Evicting the KV Cache of a 128K-token document means ~30 seconds of redundant prefill on the next request.
- **Sharing is common but ignored**: 100 users querying the same uploaded PDF should reuse one cached prefix, not compute it 100 times.
- **Sessions outlive requests**: Multi-turn conversations and agent loops need KV Cache that persists across requests, with intelligent offloading when GPU memory is scarce.

MemServe addresses these gaps with three key components:

1. **Prefix-Aware Request Router** — routes incoming requests to the instance that already caches the longest matching prefix, avoiding redundant prefill.
2. **Tiered KV Cache Store** — manages cache across GPU → CPU → Disk, keeping hot prefixes on GPU while offloading cold sessions to cheaper tiers.
3. **Cost-Aware Scheduler** — makes eviction and preemption decisions based on the recomputation cost of each cached prefix, not just recency.

## Architecture

```
                    ┌─────────────────────────────┐
                    │        API Server            │
                    │   (OpenAI-compatible API)     │
                    └──────────┬──────────────────┘
                               │
                    ┌──────────▼──────────────────┐
                    │     Request Router           │
                    │  ┌───────────────────────┐   │
                    │  │   Prefix Tree Index    │   │
                    │  │  (tracks which instance │   │
                    │  │   caches which prefix)  │   │
                    │  └───────────────────────┘   │
                    │  ┌───────────────────────┐   │
                    │  │   Routing Policies     │   │
                    │  │  - prefix_affinity     │   │
                    │  │  - session_sticky      │   │
                    │  │  - cost_aware          │   │
                    │  └───────────────────────┘   │
                    └──┬─────────┬─────────┬──────┘
                       │         │         │
              ┌────────▼──┐ ┌───▼─────┐ ┌─▼────────┐
              │ Instance 0│ │Instance 1│ │Instance 2│
              │  (vLLM)   │ │  (vLLM)  │ │  (vLLM)  │
              │           │ │          │ │          │
              │ ┌───────┐ │ │┌───────┐ │ │┌───────┐ │
              │ │Tiered  │ │ ││Tiered │ │ ││Tiered │ │
              │ │Cache   │ │ ││Cache  │ │ ││Cache  │ │
              │ │GPU→CPU │ │ ││GPU→CPU│ │ ││GPU→CPU│ │
              │ │  →Disk │ │ ││ →Disk │ │ ││ →Disk │ │
              │ └───────┘ │ │└───────┘ │ │└───────┘ │
              └───────────┘ └──────────┘ └──────────┘
```

## Key Design Decisions

| Decision | Choice | Why |
|----------|--------|-----|
| Prefix indexing | Radix tree | O(k) lookup for longest prefix match; space-efficient for shared prefixes |
| Eviction policy | Cost-aware (not plain LRU) | Evicting a 128K-token cache costs 100x more to recompute than a 1K-token cache |
| Tiered storage | GPU → CPU → Disk | CPU offload latency (~ms) << prefill recompute (~seconds) for long contexts |
| Routing | Prefix-affinity with load balancing | Pure affinity creates hotspots; hybrid policy balances hit rate and load |
| Session management | Explicit session API | Long-lived sessions need predictable lifecycle, not implicit cache heuristics |

## Target Scenarios

### 1. RAG + Long Document QA
Multiple users query the same uploaded document. MemServe routes all queries to the instance caching that document's prefix, achieving near-100% cache hit rate.

### 2. Persistent Multi-Turn Conversations
User sessions span hours with growing conversation history. MemServe offloads inactive sessions to CPU/Disk and restores them on-demand, faster than recomputing prefill.

### 3. Multi-Tenant Agent Platform
Hundreds of agents share common system prompts and tool definitions. MemServe deduplicates shared prefix segments across agents while maintaining per-agent session state.

## Quick Start

```bash
conda activate infra
pip install -e .

# Run simulator benchmark
python -m benchmarks.bench_cache_hit_rate

# Start serving (requires GPU + vLLM)
python -m src.serving.api_server --num-instances 2 --model meta-llama/Llama-3-8B
```

## Evaluation

See [docs/evaluation.md](docs/evaluation.md) for full benchmark results.

Key findings from simulation:
- **Prefix-affinity routing** achieves 85%+ cache hit rate on shared-document workloads vs 12% for round-robin
- **Tiered storage** reduces tail latency by 4.7x compared to evict-and-recompute for long-context sessions
- **Cost-aware eviction** improves effective throughput by 2.1x over LRU under memory pressure

## Project Context

MemServe is a research prototype — the evaluation is simulator-based with calibrated latency and memory models derived from A100 GPU profiling data. The API layer (FastAPI + OpenAI-compatible endpoints) is built and ready for real vLLM backend integration. The next step would be deploying on a real multi-GPU cluster to validate the simulator's predictions against actual hardware behavior.

## License

MIT
