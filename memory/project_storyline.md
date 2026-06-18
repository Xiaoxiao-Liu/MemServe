# Project Storyline — Interview Narrative

## SRIBD → MemServe 故事线（面试用）

### 核心叙事：observation → motivation → design → evaluation → integration

在 SRIBD 项目中，用 vLLM 部署了 Qwen-32B 给 200+ 用户使用。上线后观察到：很多用户反复基于同一批文档提问，多轮对话中不断带着越来越长的历史。这意味着大量 prefill 在被重复计算。

当时项目规模还不大，不是紧急问题。但认为这是一个值得深入研究的方向——如果系统扩展到更多用户、更长上下文，这会成为主要瓶颈。

所以独立做了 MemServe，作为 research project，专门研究这个问题。设计了 prefix-aware routing 和 cost-aware eviction，用 calibrated simulator 验证了核心机制（Exp1-3），再用真实 A800 GPU 在医院数据集上做了端到端 API 集成测试（Exp4），证明了完整 serving 栈可通过 HTTP 远程驱动并保持 cache 亲和性。

### 30 秒英文版

"In the SRIBD project, I deployed Qwen-32B with vLLM for 200+ daily users. During operation, I noticed that many users repeatedly queried the same documents, causing redundant prefill computation. This observation motivated MemServe — a research project where I designed a prefix-aware routing and cache management middleware. I validated the core mechanisms with controlled A800 experiments: system-prompt caching reduced TTFT by ~50%, multi-turn prefix caching kept TTFT flat as context grew, and cost-aware eviction saved ~2× more prefill time than LRU. I also built a full serving stack — FastAPI + vLLM backend with session affinity, admission control, and tiered storage — and ran end-to-end API integration experiments with a remote client/server setup to verify that cache benefits survive the full HTTP path."

### 关键原则

1. **不夸大** — MemServe 是 research prototype + real GPU experiments + API integration，不是大规模 production system
2. **不伪装** — 不说 "built a distributed serving system at scale"，说 "designed and validated a prefix-aware scheduling middleware, tested on single A800 with real hospital data"
3. **展示边界意识** — 主动说明 single-GPU scope，同时说明 "the next step would be multi-GPU cluster validation"
4. **展示 research methodology** — 问题发现 → 方案设计 → 控制变量实验 → 端到端集成验证
5. **展示 engineering completeness** — 不仅是 simulator，还有完整的 serving 栈和远程实验架构

### 实验矩阵（面试中可自信介绍）

| 实验 | 验证内容 | 方法 |
|------|---------|------|
| Exp1 | System-prompt prefix caching | vLLM on A800, enable_prefix_caching A/B |
| Exp2 | Multi-turn session prefix caching | 同上，50 sessions turn-by-turn replay |
| Exp3 | Cost-aware vs LRU eviction | A800 profiling + MemServe prefix tree simulation |
| Exp4 | End-to-end API integration | 远程 client → MemServe API → vLLM, HTTP 驱动 |

### 对比同类系统的话术（面试加分）

- SGLang RadixAttention：prefix matching 思路类似，但 MemServe 额外做了 cost-aware eviction 和 tiered storage
- Mooncake：分离式 KV cache，跨节点共享，MemServe 是 middleware-level routing
- DistServe：prefill 和 decode 分离部署，MemServe 关注的是 prefix-aware scheduling

### 应该避免的讲法

- "I built a distributed serving system" → 会被追问硬件细节
- "我的公司需要预问诊 + RAG 所以做了 MemServe" → 预问诊 context 不够长，逻辑不通
- "I deeply modified vLLM internals" → vLLM 集成是 API-level，不是 kernel-level
