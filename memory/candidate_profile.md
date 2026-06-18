# Candidate Profile — Xiaoxiao Liu, Ph.D.

## Basic Info
- **Name:** Xiaoxiao Liu
- **Education:** Ph.D. Candidate, Bournemouth University (NCCA), 2021-Present; M.Sc. Computer Science (Distinction), Swansea University
- **PhD Direction:** Medical NLP, medical dialogue systems with generative LLMs (EPSRC funded)
- **Primary Language:** Python; C/C++ limited
- **Publications:** ACL 2026 (co-first), COLM 2026 (under review), BIBM 2024, IV 2023/2021, journal articles

## Core Positioning
- NOT a traditional systems/OS researcher
- Positioning as: LLM systems-oriented research engineer, transitioning from NLP applications to AI infrastructure
- Strengths: understands LLM workload + has real deployment/serving experience
- Weakness: no OS/distributed systems PhD background, Python-dominant, limited C++

## Key Projects (Relevance to JD: high → low)
1. **MemServe** — prefix-aware KV cache scheduling middleware for long-context multi-instance LLM serving. Three coordinated mechanisms: prefix-aware router (radix-tree index), tiered KV cache (GPU→CPU→Disk), cost-aware eviction (recompute cost, not just recency). **Validated on real A800 GPU** with 2233 hospital consultation sessions: Exp1 showed ~50% TTFT reduction from system-prompt caching; Exp2 showed flat TTFT across multi-turn sessions; Exp3 showed cost-aware eviction saves ~2× more prefill time than LRU. **Exp4** validated the full serving stack (FastAPI + vLLM + router + session manager) end-to-end over HTTP with a remote client/server setup. Not a large-scale production system, but a complete research prototype with real GPU validation.
2. **SRIBD Platform** — Qwen-32B adaptation, DeepSpeed ZeRO-3 distributed training (8×A100), vLLM deployment, production service (200+ daily users, 1M+ interactions). The real deployment experience that motivated MemServe.
3. **Policy-driven LLM Workflow** — evidence-based decision making, multi-stage SFT/DPO, routing policies, local/API backends
4. **PhD Medical NLP** — dialogue generation, summarization, standardized patient simulation, clinical decision support

## Interview Storyline
SRIBD (real deployment) → 观察到 prefix reuse 问题 → MemServe (research prototype) → real A800 experiments (Exp1-3) → API integration (Exp4)
详见 memory/project_storyline.md
