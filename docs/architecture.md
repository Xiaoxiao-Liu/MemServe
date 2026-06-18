# Architecture

## Overview

MemServe is a middleware layer that sits between clients and a fleet of vLLM instances.
It does not modify the inference engine itself — instead, it makes intelligent routing
and cache management decisions to maximize KV Cache reuse across requests.

## Core Insight

In long-context and persistent-memory scenarios, the cost of a KV Cache miss is
not uniform. Evicting a 128K-token cache and recomputing it costs ~100x more than
evicting a 1K-token cache. This asymmetry means:

1. **Routing matters**: sending a request to the right instance (one that already
   has the relevant prefix cached) can save seconds of latency.
2. **Eviction must be cost-aware**: LRU treats all cache entries equally, which
   leads to pathological behavior when long and short prefixes compete for memory.
3. **Tiered storage is viable**: offloading a 128K-token KV Cache to CPU memory
   takes ~5ms to restore, vs ~30s to recompute from scratch.

## Component Design

### 1. Prefix Tree (src/cache/prefix_tree.py)

A radix tree that maps token sequences to cache entries. Each node stores:
- Token sequence (edge label)
- Reference count (how many active requests use this prefix)
- Cache location (which instance, which tier)
- Metadata (creation time, last access, token count)

Key operations:
- `insert(tokens, instance_id)` — register a cached prefix
- `match(tokens)` — find the longest cached prefix for a new request
- `evict(instance_id)` — remove entries when an instance evicts cache

### 2. Tiered Store (src/cache/tiered_store.py)

Manages KV Cache across three tiers per instance:
- **GPU** (hot): actively used by running requests
- **CPU** (warm): offloaded sessions, ~ms restore latency
- **Disk** (cold): long-term session persistence, ~100ms restore

Promotion/demotion decisions are driven by:
- Access recency and frequency
- Recomputation cost (proportional to token count)
- Tier capacity and current utilization

### 3. Router (src/router/)

Routes each incoming request to the best instance. The routing decision considers:
- **Prefix match length**: prefer the instance with the longest cached prefix
- **Instance load**: avoid overloading a single instance
- **Session affinity**: sticky routing for multi-turn conversations

Three pluggable policies:
- `PrefixAffinityPolicy`: maximize cache hit rate
- `LoadAwarePolicy`: minimize queue depth imbalance
- `HybridPolicy`: weighted combination with tunable alpha

### 4. Scheduler (src/scheduler/)

Controls request admission and resource allocation:
- **Admission control**: estimates memory required for a new request (based on
  prompt length and expected output length), rejects if insufficient
- **Preemption**: when memory is tight, selects which running request to preempt
  based on recomputation cost (prefer preempting short/cheap requests)
- **Priority queue**: interactive requests get higher priority than batch requests;
  active sessions get higher priority than cold ones

### 5. Cost Model (src/profiler/cost_model.py)

Models the latency and memory cost of LLM inference:
- `prefill_time(num_tokens, cache_hit_tokens)` — time to process prompt,
  accounting for cached prefix (cache hit → skip those tokens)
- `decode_time(num_tokens)` — per-token generation time
- `kv_cache_size(num_tokens, model_config)` — memory footprint of KV Cache
  for a given sequence length

These models are calibrated from profiling data and used by the router,
scheduler, and eviction policy to make informed decisions.

## Data Flow

```
1. Client sends request (prompt + session_id)
       │
2. API Server receives request
       │
3. Router queries Prefix Tree:
   "Which instance has the longest matching prefix?"
       │
4. Router applies policy:
   "Given prefix match lengths and instance loads, which instance?"
       │
5. Scheduler checks admission:
   "Does the target instance have enough memory for this request?"
   If no → try next-best instance, or queue/reject
       │
6. Request dispatched to selected vLLM instance
       │
7. Instance processes request, updates cache state
       │
8. Cache Tracker updates Prefix Tree with new/evicted entries
       │
9. Profiler records latency, cache hit/miss, queue time
```

## Simulator Design

The simulator (`simulator/`) replicates this data flow without real GPU hardware:
- Models KV Cache memory consumption per token per layer
- Models prefill/decode latency as a function of sequence length
- Supports configurable cluster sizes, model configs, and workload patterns
- Outputs the same metrics as the real system for apples-to-apples comparison

## Serving Layer

The serving stack (`src/serving/`) provides a FastAPI-based OpenAI-compatible API
that wires together all MemServe components into a single deployment:

- **`api_server.py`**: `/v1/chat/completions` endpoint with full routing → admission
  → generation → cache update pipeline. Supports both `messages` (chat format) and
  `prompt` (pre-formatted Qwen chat template) input. Returns `cache_info` with
  routing decisions and timing breakdown.
- **`vllm_backend.py`**: Per-instance vLLM wrapper with two modes:
  - `simulate=True`: CostModel formula-based latency (no GPU, for tests/CI)
  - `simulate=False`: Real `AsyncLLMEngine` with streaming TTFT measurement

Additional endpoints: `/health`, `/metrics`, `/instances`.

## Remote Architecture (Exp4)

For end-to-end validation, Exp4 splits the system into a GPU server and a
lightweight client:

```
GPU host                          Client (no GPU)
─────────                         ──────────────
remote/server/start_server.py     remote/client/run_exp4.py
  └→ create_app() (MemServe)        └→ HttpxMemServeClient
     └→ VLLMBackend (real vLLM)         └→ POST /v1/chat/completions
```

The client reads the hospital dataset, constructs Qwen chat prompts locally,
and sends them via HTTP. The server routes, caches, and generates via the
full MemServe stack. This proves that cache affinity and latency benefits
survive the network boundary.
