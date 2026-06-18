# MemServe Exp4 — 远程端到端 API 集成实验

Exp4 验证完整的 MemServe serving 栈（路由 → 准入 → vLLM → prefix tree → session）能否通过 HTTP 被远程驱动，并收集 cache hit、延迟等指标。

## 架构

```
┌─────────────────────────┐         HTTP          ┌──────────────────────────┐
│  GPU 机器（服务端）        │  ◄──────────────────  │  无 GPU 机器（客户端）       │
│  remote/server/         │   /v1/chat/completions │  remote/client/run_exp4  │
│  start_server.sh --real │                        │  + 原始数据.xlsx          │
└─────────────────────────┘                        └──────────────────────────┘
```

- **服务端**：加载 vLLM 模型，暴露 OpenAI 兼容 API（默认端口 8000）
- **客户端**：读取医院数据集，构造 Qwen chat prompt，发 HTTP 请求，写 `experiments/results/exp4_api_integration.json`

## 快速开始

### 1. GPU 机器 — 启动服务

```bash
cd src/task/MemServe
pip install -e ".[serving]"

# 真实推理（单卡 A800，推荐 num_instances=1）
bash remote/server/start_server.sh --real \
    --model Qwen/Qwen2.5-7B-Instruct

# 或无 GPU 干跑（CostModel 模拟，用于联调）
bash remote/server/start_server.sh
```

32B 模型示例：

```bash
export MEMSERVE_MODEL=/path/to/model/Qwen3-32B
bash remote/server/start_server.sh --real --enforce-eager --max-model-len 2048
```

确保防火墙放行 **8000** 端口，或做 SSH 隧道：

```bash
# 在客户端机器上
ssh -L 8000:localhost:8000 user@gpu-host
export MEMSERVE_API_URL=http://127.0.0.1:8000
```

### 2. 远程机器 — 安装客户端

```bash
cd src/task/MemServe
bash remote/setup.sh
source .venv-remote/bin/activate

export MEMSERVE_API_URL=http://<gpu-host-ip>:8000
export MEMSERVE_DATA=/path/to/原始数据.xlsx
export MEMSERVE_RESULTS_DIR=./experiments/results
```

数据集需要拷贝到客户端（或挂载共享路径），因为 prompt 在客户端构造。

### 3. 运行 Exp4

```bash
python remote/client/run_exp4.py
```

小规模 smoke test：

```bash
python remote/client/run_exp4.py \
    --api-url http://192.168.1.100:8000 \
    --num-single-turn 10 \
    --warmup-single-turn 2 \
    --num-multiturn-sessions 5
```

## 实验阶段

| 阶段 | 内容 |
|------|------|
| Phase 0 | `/health` 检查服务可达 |
| Phase 1 | 单轮请求（测 system-prompt prefix 复用） |
| Phase 2 | 多轮 session（同一 `session_id` 顺序发 turn） |
| Phase 3 | 拉取 `/metrics` 和 `/instances` 快照 |

## 输出

`experiments/results/exp4_api_integration.json` 包含：

- `phases.single_turn` — 客户端延迟、cache hit rate
- `phases.multiturn.by_turn` — 按 turn 聚合的延迟与命中率
- `summary` — 关键指标摘要

## 与 Exp1/2/3 的区别

| | Exp1/2 | Exp4 |
|---|--------|------|
| 调用方式 | 进程内 AsyncLLMEngine | HTTP API |
| 测量 | 纯 TTFT（streaming） | 端到端 client latency + server cache_info |
| 中间件 | 无（直连 vLLM） | 完整 MemServe 栈 |
| 运行位置 | 必须 GPU 本机 | 客户端可无 GPU |

## GPU 需求

| 场景 | GPU |
|------|-----|
| 服务端 `--real`，`num_instances=1` | **1 块** |
| 服务端 simulate 模式 | **0 块**（联调用） |
| 客户端跑 Exp4 | **0 块** |
| 服务端 `num_instances=2` + `--real` | **2 块**（每实例一卡） |

## 环境变量

| 变量 | 说明 |
|------|------|
| `MEMSERVE_API_URL` | 客户端：API 地址 |
| `MEMSERVE_MODEL` | 服务端：模型路径 |
| `MEMSERVE_DATA` | 客户端：数据集路径 |
| `MEMSERVE_RESULTS_DIR` | 结果输出目录 |

## 单机本地测试（无需第二台机器）

```bash
# 终端 A
python remote/server/start_server.py

# 终端 B
python remote/client/run_exp4.py --api-url http://127.0.0.1:8000
```

## 注意事项

1. API 路由层使用 hash 近似 tokenizer（与 MemServe 设计一致），真实 vLLM 推理使用完整 Qwen chat prompt（通过 `prompt` 字段传入）。
2. 真实模式下服务端启动时会预加载 vLLM，首次请求前需等待模型 ready。
3. Exp4 不与 Exp1 同时占用同一块 GPU；请先停掉其他 vLLM 进程再启动服务端。
