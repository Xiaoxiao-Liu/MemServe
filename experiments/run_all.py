"""Run all three MemServe experiments sequentially on a single A800.

Usage:
    # Default config (reads ExperimentConfig defaults):
    python -m experiments.run_all

    # Override model and dataset via flags:
    python -m experiments.run_all \\
        --model Qwen/Qwen2.5-7B-Instruct \\
        --data /path/to/原始数据.xlsx \\
        --results-dir experiments/results

    # Override via environment variables:
    MEMSERVE_MODEL=Qwen/Qwen2.5-14B-Instruct \\
    MEMSERVE_DATA=/data/原始数据.xlsx \\
    python -m experiments.run_all

Experiment order:
    Exp1 — System-prompt prefix caching (TTFT reduction)
    Exp2 — Multi-turn session prefix caching (per-turn TTFT)
    Exp3 — Cost-aware vs LRU eviction (cache hit rate under pressure)

Each experiment saves its results to experiments/results/expN_*.json.
A combined report is written to experiments/results/report.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run all MemServe experiments on A800")
    p.add_argument(
        "--model",
        default=None,
        help="Model name or path (default: Qwen/Qwen2.5-7B-Instruct)",
    )
    p.add_argument(
        "--data",
        default=None,
        help="Path to 原始数据.xlsx",
    )
    p.add_argument(
        "--results-dir",
        default=None,
        help="Directory for result JSON files",
    )
    p.add_argument(
        "--skip-exp1", action="store_true",
        help="Skip Experiment 1 (prefix caching)"
    )
    p.add_argument(
        "--skip-exp2", action="store_true",
        help="Skip Experiment 2 (multi-turn session)"
    )
    p.add_argument(
        "--skip-exp3", action="store_true",
        help="Skip Experiment 3 (cost eviction)"
    )
    p.add_argument(
        "--exp4-only", action="store_true",
        help="Run only Experiment 4 (API integration; needs running server)"
    )
    p.add_argument(
        "--with-exp4", action="store_true",
        help="Also run Experiment 4 after Exp1-3 (needs running API server)"
    )
    p.add_argument(
        "--skip-exp4", action="store_true",
        help="Skip Experiment 4 (API integration)"
    )
    p.add_argument(
        "--api-url", default=None,
        help="MemServe API URL for Exp4 (default: http://localhost:8000)"
    )
    p.add_argument(
        "--exp1-requests", type=int, default=None,
        help="Number of requests for Exp1 (default: 100)"
    )
    p.add_argument(
        "--exp2-sessions", type=int, default=None,
        help="Number of sessions for Exp2 (default: 50)"
    )
    p.add_argument(
        "--exp3-sessions", type=int, default=None,
        help="Number of sessions for Exp3 (default: 200)"
    )
    p.add_argument(
        "--max-model-len", type=int, default=None,
        help="vLLM max_model_len (default: 4096; auto-reduced for 32B models)"
    )
    p.add_argument(
        "--gpu-memory-utilization", type=float, default=None,
        help="Fraction of GPU memory for vLLM (default: 0.85)"
    )
    return p.parse_args()


async def main() -> None:
    args = _parse_args()

    from experiments.config import ExperimentConfig
    cfg = ExperimentConfig.from_env()

    # Apply CLI overrides
    if args.model:
        cfg.model_name = args.model
    if args.data:
        cfg.data_path = args.data
    if args.results_dir:
        import os
        cfg.results_dir = args.results_dir
        os.makedirs(cfg.results_dir, exist_ok=True)
    if args.exp1_requests:
        cfg.exp1_num_requests = args.exp1_requests
    if args.exp2_sessions:
        cfg.exp2_num_sessions = args.exp2_sessions
    if args.exp3_sessions:
        cfg.exp3_num_sessions = args.exp3_sessions
    if args.max_model_len:
        cfg.max_model_len = args.max_model_len
    if args.gpu_memory_utilization:
        cfg.gpu_memory_utilization = args.gpu_memory_utilization
    if args.api_url:
        cfg.exp4_api_url = args.api_url

    adapt_notes = cfg.adapt_for_model()

    print("\n" + "=" * 60)
    print("MemServe Experiment Suite")
    print("=" * 60)
    print(f"  Model:       {cfg.model_name}")
    print(f"  Dataset:     {cfg.data_path}")
    print(f"  Results dir: {cfg.results_dir}")
    print(f"  max_model_len: {cfg.max_model_len}")
    print(f"  GPU memory:  {cfg.gpu_memory_utilization * 100:.0f}% utilization")
    print(f"  enforce_eager: {cfg.enforce_eager}")
    print(f"  dtype:       {cfg.dtype}")
    if adapt_notes:
        print("  Auto-tuned for large model:")
        for note in adapt_notes:
            print(f"    - {note}")
    print("=" * 60)

    report: dict = {
        "model": cfg.model_name,
        "data": cfg.data_path,
        "experiments": {},
    }
    t_suite_start = time.time()

    # ── Experiment 1 ──────────────────────────────────────────────────────
    if not args.skip_exp1 and not args.exp4_only:
        from experiments.exp1_prefix_caching import run_exp1
        t0 = time.time()
        try:
            res1 = await run_exp1(cfg)
            report["experiments"]["exp1"] = res1.get("summary", {})
            report["experiments"]["exp1"]["wall_time_s"] = round(time.time() - t0, 1)
        except Exception as e:
            print(f"\n[ERROR] Exp1 failed: {e}")
            report["experiments"]["exp1"] = {"error": str(e)}
    else:
        print("\n[Skipped] Experiment 1")

    # ── Experiment 2 ──────────────────────────────────────────────────────
    if not args.skip_exp2 and not args.exp4_only:
        from experiments.exp2_multiturn_session import run_exp2
        t0 = time.time()
        try:
            res2 = await run_exp2(cfg)
            report["experiments"]["exp2"] = res2.get("summary", {})
            report["experiments"]["exp2"]["wall_time_s"] = round(time.time() - t0, 1)
        except Exception as e:
            print(f"\n[ERROR] Exp2 failed: {e}")
            report["experiments"]["exp2"] = {"error": str(e)}
    else:
        print("\n[Skipped] Experiment 2")

    # ── Experiment 3 ──────────────────────────────────────────────────────
    if not args.skip_exp3 and not args.exp4_only:
        from experiments.exp3_cost_eviction import run_exp3
        t0 = time.time()
        try:
            res3 = await run_exp3(cfg)
            report["experiments"]["exp3"] = res3.get("summary", [])
            report["experiments"]["exp3_wall_time_s"] = round(time.time() - t0, 1)
        except Exception as e:
            print(f"\n[ERROR] Exp3 failed: {e}")
            report["experiments"]["exp3"] = {"error": str(e)}
    else:
        print("\n[Skipped] Experiment 3")

    # ── Experiment 4 ──────────────────────────────────────────────────────
    if (args.exp4_only or args.with_exp4) and not args.skip_exp4:
        from experiments.exp4_api_integration import run_exp4
        t0 = time.time()
        try:
            res4 = await run_exp4(cfg)
            report["experiments"]["exp4"] = res4.get("summary", {})
            report["experiments"]["exp4"]["wall_time_s"] = round(time.time() - t0, 1)
        except Exception as e:
            print(f"\n[ERROR] Exp4 failed: {e}")
            report["experiments"]["exp4"] = {"error": str(e)}
    else:
        print("\n[Skipped] Experiment 4")

    report["total_wall_time_s"] = round(time.time() - t_suite_start, 1)

    # ── Save combined report ──────────────────────────────────────────────
    report_path = Path(cfg.results_dir) / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("All experiments complete.")
    print(f"Total wall time: {report['total_wall_time_s']}s")
    print(f"Combined report: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
