#!/usr/bin/env python3
"""Run Exp4 from a remote machine (no GPU required).

Usage:
    # 1) On GPU server: bash remote/server/start_server.sh --real
    # 2) On this machine:
    export MEMSERVE_API_URL=http://<gpu-host>:8000
    export MEMSERVE_DATA=/path/to/原始数据.xlsx
    python remote/client/run_exp4.py

Dry-run against simulate server (no GPU anywhere):
    python remote/server/start_server.py          # terminal A
    python remote/client/run_exp4.py --api-url http://localhost:8000
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path


def _memserve_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ensure_import_path() -> None:
    root = str(_memserve_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MemServe Exp4 remote client")
    p.add_argument(
        "--api-url",
        default=None,
        help="MemServe API base URL (or set MEMSERVE_API_URL)",
    )
    p.add_argument(
        "--data",
        default=None,
        help="Path to 原始数据.xlsx (or set MEMSERVE_DATA)",
    )
    p.add_argument(
        "--results-dir",
        default=None,
        help="Directory for exp4_api_integration.json",
    )
    p.add_argument("--num-single-turn", type=int, default=None)
    p.add_argument("--warmup-single-turn", type=int, default=None)
    p.add_argument("--num-multiturn-sessions", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--timeout", type=float, default=None, help="HTTP timeout seconds")
    return p.parse_args()


async def main() -> None:
    _ensure_import_path()

    from experiments.config import ExperimentConfig
    from experiments.exp4_api_integration import run_exp4
    from remote.client.api_client import HttpxMemServeClient

    args = _parse_args()
    cfg = ExperimentConfig.from_env()

    if args.api_url:
        cfg.exp4_api_url = args.api_url
    if args.data:
        cfg.data_path = args.data
    if args.results_dir:
        cfg.results_dir = args.results_dir
    if args.num_single_turn is not None:
        cfg.exp4_num_single_turn = args.num_single_turn
    if args.warmup_single_turn is not None:
        cfg.exp4_warmup_single_turn = args.warmup_single_turn
    if args.num_multiturn_sessions is not None:
        cfg.exp4_num_multiturn_sessions = args.num_multiturn_sessions
    if args.max_tokens is not None:
        cfg.exp4_max_tokens = args.max_tokens
    if args.timeout is not None:
        cfg.exp4_request_timeout_s = args.timeout

    client = HttpxMemServeClient(
        base_url=cfg.exp4_api_url,
        timeout_s=cfg.exp4_request_timeout_s,
    )
    await run_exp4(cfg, client=client)


if __name__ == "__main__":
    asyncio.run(main())
