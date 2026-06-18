# MemServe: Memory-Aware Distributed LLM Serving System

A prefix-aware distributed scheduling system for LLM inference, optimised for
**long-context** and **persistent-memory** workloads.

---

## Motivation

| Mechanism | What it does |
|-----------|-------------|
| **Prefix-Aware Router** | Routes requests to the instance that already caches the longest matching prefix (radix-tree index), avoiding redundant prefill. |
| **Tiered KV Cache** | Manages cache across GPU → CPU → Disk; offloads cold sessions to cheaper tiers rather than evicting them entirely. |
| **Cost-Aware Eviction** | Use **recomputation cost** (proportional to prefix length), not recency alone — protecting long, expensive prefixes from being discarded. |

---

## Dataset

Experiments use **2233 real consultation sessions** from local hospital.

| Column | Content |
|--------|---------|
| `session_time` | Timestamp |
| `content` | Multi-turn dialogue (patient ↔ GPT triage assistant) |
| `userId` | WeChat user identifier |
| `his_dep_name` | Actual department visited (ground truth) |
| `recommend_depart` | Departments recommended by the system + click feedback |
| `mqzd` | Final diagnosis in HIS |

Key dataset statistics:

- **2 233 sessions**, **2 083 unique users**
- **Average turns per session**: 3.7 (patient + assistant)
- **Top departments**: 呼吸与危重症医学科 (241), 消化内科 (198), 普外科 (174)
- **Prefix caching opportunity**: all sessions share the same system prompt
  (≈ 130 tokens for Qwen2.5-7B) — eliminating this computation for every
  request after the first one.

---

## Quick Start (Real GPU Experiments)

### Requirements

- 1 × NVIDIA A800 80 GB (or A100 80 GB)
- Python 3.10+
- CUDA 12.1+

### Install

```bash
conda activate infra          # or your venv
cd MemServe
pip install -e .[serving]     # installs vllm + pandas + openpyxl
```

### Run all experiments

```bash
# Default: Qwen/Qwen2.5-7B-Instruct, dataset auto-detected
python -m experiments.run_all

# Custom model and dataset
python -m experiments.run_all \
    --model Qwen/Qwen2.5-14B-Instruct \
    --data /path/to/原始数据.xlsx \
    --results-dir experiments/results

# Run individual experiments
python -m experiments.exp1_prefix_caching
python -m experiments.exp2_multiturn_session
python -m experiments.exp3_cost_eviction

# Run Exp4 (API integration) — requires a running MemServe server
python -m experiments.run_all --exp4-only
python -m experiments.run_all --with-exp4   # run Exp1-3, then Exp4
```

Results are saved to `experiments/results/`.

### Run Exp4 remotely (client/server split)

Exp4 supports separating the GPU server from the experiment client:

```bash
# On GPU host: start MemServe API server
bash remote/server/start_server.sh --real

# On client machine (no GPU needed):
bash remote/setup.sh               # one-time venv setup
source .venv-remote/bin/activate
export MEMSERVE_API_URL=http://<gpu-host>:8000
export MEMSERVE_DATA=/path/to/原始数据.xlsx
python remote/client/run_exp4.py
```

See `remote/README.md` for detailed instructions.

### Model selection for A800 80 GB

| Model | Weights | KV cache room | Recommended? |
|-------|---------|---------------|--------------|
| Qwen2.5-7B-Instruct | ≈ 14 GB | ≈ 52 GB | **Yes — default** |
| Qwen2.5-14B-Instruct | ≈ 28 GB | ≈ 38 GB | Yes |
| Qwen2.5-32B-Instruct | ≈ 64 GB | ≈ 12 GB | Tight — set `max_model_len=2048` |

Override via `experiments/config.py` or environment variable `MEMSERVE_MODEL`.

---

## Experiments

### Exp 1 — System-Prompt Prefix Caching (TTFT)

**Question:** How much does system-prompt caching reduce TTFT?

All medical consultation sessions share a fixed system prompt (≈ 130 tokens).
When `enable_prefix_caching=True`, vLLM computes the system-prompt KV cache
once and reuses it for every subsequent request.

Two conditions — same 100 requests each:

| Condition | `enable_prefix_caching` | Expected TTFT |
|-----------|------------------------|---------------|
| no_cache  | False | Full prompt prefill every request |
| with_cache | True | Only patient-message tokens need prefill after warmup |

**Expected result**: TTFT drops by ≈ (system_prompt_tokens / total_tokens) × 100%.
For a 130-token system prompt and a 250-token average prompt, expected ≈ 50% reduction.

---

### Exp 2 — Multi-Turn Session Prefix Caching

**Question:** How does TTFT evolve across turns of the same session?

50 sessions with ≥ 2 patient messages are replayed turn by turn on the same
engine. With prefix caching, turn k+1 reuses the KV cache of turns 1..k.

| Turn | no_cache TTFT | with_cache TTFT |
|------|---------------|-----------------|
| 0 (first) | baseline | baseline |
| 1 | 1.5× baseline | ≈ same as turn 0 |
| 2 | 2× baseline | ≈ same as turn 0 |
| … | grows linearly | stays flat |

---

### Exp 3 — Cost-Aware vs LRU Eviction

**Question:** Which eviction policy preserves more value when GPU KV cache is full?

Step 1 profiles the real prefill ms/token on the A800 (replaces the formula
in CostModel with a measured coefficient). Steps 2-3 simulate 200 sessions
through MemServe's prefix tree under a constrained cache budget, comparing:

| Policy | GPU-only | GPU + CPU tier |
|--------|----------|----------------|
| LRU | baseline | baseline |
| Cost-Aware | better hit rate | best |

Cost-aware eviction is expected to save ≈ 2× more aggregate prefill time than
LRU under moderate memory pressure, by retaining long (expensive) prefixes
and evicting short (cheap) ones.

---

### Exp 4 — End-to-End API Integration

**Question:** Does the full MemServe serving stack preserve measurable cache
affinity when driven over HTTP from a remote client?

Architecture:

```
GPU host (server)                 Remote machine (client, no GPU)
─────────────────                 ──────────────────────────────
remote/server/start_server.py ← HTTP ← remote/client/run_exp4.py
(MemServe API + vLLM)             (httpx → /v1/chat/completions)
```

Four phases:

| Phase | Protocol |
|-------|----------|
| 0 — Health | `/health` check: server reachable, model loaded |
| 1 — Single-turn | 50 requests (+ warmup): system-prompt prefix reuse across requests |
| 2 — Multi-turn | 20 sessions replayed turn by turn with `session_id` affinity |
| 3 — Server metrics | `/metrics` and `/instances` snapshot |

The client measures end-to-end latency (network + queue + inference); the
server returns `cache_info` with routing decisions and server-side
prefill/decode breakdown.

**Expected result**: Phase 1 shows growing cache hit rate after warmup;
Phase 2 shows stable or decreasing client latency as turns progress
(session-affinity routing reuses cached context).

---

## License

MIT
