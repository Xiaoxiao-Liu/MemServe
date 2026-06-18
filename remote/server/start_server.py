#!/usr/bin/env python3
"""Start MemServe API server on the GPU machine.

Examples:
    # Simulate mode (no GPU, for dry-run / CI):
    python remote/server/start_server.py

    # Real vLLM on single A800:
    python remote/server/start_server.py --real \\
        --model /path/to/Qwen3-32B \\
        --max-model-len 2048 \\
        --enforce-eager

    # Environment overrides (same as experiments):
    MEMSERVE_MODEL=Qwen/Qwen2.5-7B-Instruct python remote/server/start_server.py --real
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _memserve_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ensure_import_path() -> None:
    root = str(_memserve_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MemServe API server (GPU host)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--real",
        action="store_true",
        help="Load real vLLM (requires GPU + pip install -e .[serving])",
    )
    p.add_argument("--num-instances", type=int, default=1)
    p.add_argument("--model", default=None, help="Override MEMSERVE_MODEL")
    p.add_argument("--max-model-len", type=int, default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=None)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument(
        "--routing-policy",
        default="hybrid",
        choices=["hybrid", "prefix_affinity", "round_robin", "load_aware", "session_sticky"],
    )
    return p.parse_args()


def main() -> None:
    _ensure_import_path()

    import uvicorn

    from experiments.config import ExperimentConfig
    from src.serving.api_server import create_app

    args = _parse_args()
    cfg = ExperimentConfig.from_env()

    if args.model:
        cfg.model_name = args.model
    if args.max_model_len:
        cfg.max_model_len = args.max_model_len
    if args.gpu_memory_utilization:
        cfg.gpu_memory_utilization = args.gpu_memory_utilization
    if args.enforce_eager:
        cfg.enforce_eager = True

    cfg.log_model_adaptations()
    simulate = not args.real

    app = create_app(
        num_instances=args.num_instances,
        simulate=simulate,
        routing_policy_name=args.routing_policy,
        model_name=cfg.model_name,
        max_model_len=cfg.max_model_len,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        dtype=cfg.dtype,
        enable_prefix_caching=not args.no_prefix_caching,
        cpu_offload_gb=cfg.cpu_offload_gb,
        enforce_eager=cfg.enforce_eager,
    )

    mode = "simulate" if simulate else "real vLLM"
    print("=" * 60)
    print(f"MemServe server ({mode})")
    print(f"  listen:  {args.host}:{args.port}")
    print(f"  model:   {cfg.model_name}")
    print(f"  instances: {args.num_instances}")
    print(f"  routing: {args.routing_policy}")
    print("=" * 60)

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
