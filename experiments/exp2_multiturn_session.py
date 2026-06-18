"""Experiment 2 — Multi-Turn Session Prefix Caching on A800.

Hypothesis
----------
In a multi-turn medical consultation, each patient reply extends the shared
context from previous turns. With prefix caching enabled, vLLM retains the
KV cache of turns 1..k when processing turn k+1, so only the new tokens need
fresh prefill. TTFT should decrease monotonically as the session progresses.

Without prefix caching every turn must prefill the entire accumulated history,
making TTFT grow linearly with turn number.

Protocol
--------
We replay 50 multi-turn sessions from the dataset. For each session we send
turns sequentially to the SAME engine instance, simulating how a real user
session would be handled. Two conditions:

  Condition A — no_cache  (enable_prefix_caching=False)
      Each turn pays full prefill cost for the complete accumulated prompt.

  Condition B — with_cache (enable_prefix_caching=True)
      Turn 1 pays full prefill; turns 2, 3, … benefit from cached history.

Within each condition the sessions are replayed in a fixed order so that
results are directly comparable.

Metrics collected per turn
--------------------------
  session_id    — which session
  turn_idx      — 0-based turn number (0 = first patient message)
  prompt_chars  — character length of the accumulated prompt
  ttft_ms       — time to first output token
  total_ms      — end-to-end generation time

Saved to: experiments/results/exp2_multiturn_session.json
"""
from __future__ import annotations

import asyncio
import gc
import json
import time
import uuid
from pathlib import Path
from typing import Optional

from .config import ExperimentConfig, DEFAULT_CONFIG


# ── vLLM helpers (reused from exp1) ─────────────────────────────────────────

def _build_engine(cfg: ExperimentConfig, enable_prefix_caching: bool):
    from vllm import AsyncLLMEngine
    from vllm.engine.arg_utils import AsyncEngineArgs

    args = AsyncEngineArgs(
        model=cfg.model_name,
        max_model_len=cfg.max_model_len,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        enable_prefix_caching=enable_prefix_caching,
        dtype=cfg.dtype,
        trust_remote_code=True,
        tensor_parallel_size=1,
        enforce_eager=cfg.enforce_eager,
        enable_chunked_prefill=False,
    )
    return AsyncLLMEngine.from_engine_args(args)


def _destroy_engine(engine) -> None:
    if engine is not None:
        engine.shutdown()
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


async def _measure_ttft(engine, prompt: str, max_tokens: int = 64) -> dict:
    from vllm import SamplingParams

    request_id = str(uuid.uuid4())
    sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)

    t_start = time.perf_counter()
    ttft_ms: Optional[float] = None
    n_output_tokens = 0

    async for output in engine.generate(prompt, sampling_params, request_id=request_id):
        completion = output.outputs[0]
        if ttft_ms is None and len(completion.token_ids) >= 1:
            ttft_ms = (time.perf_counter() - t_start) * 1000
        n_output_tokens = len(completion.token_ids)

    total_ms = (time.perf_counter() - t_start) * 1000
    if ttft_ms is None:
        ttft_ms = total_ms

    return {
        "ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2),
        "output_tokens": n_output_tokens,
        "prompt_chars": len(prompt),
    }


# ── Session replay ─────────────────────────────────────────────────────────

async def _replay_sessions(
    engine,
    session_prompts_list,
    condition_name: str,
) -> list[dict]:
    """Replay all sessions turn by turn and collect per-turn metrics."""
    records: list[dict] = []
    total_sessions = len(session_prompts_list)

    print(f"\n[Exp2] Condition: {condition_name} — replaying {total_sessions} sessions")

    for s_idx, sp in enumerate(session_prompts_list):
        session_records: list[dict] = []

        for turn_idx, prompt in enumerate(sp.incremental_prompts):
            rec = await _measure_ttft(engine, prompt)
            rec.update({
                "session_id": sp.session_id,
                "condition": condition_name,
                "turn_idx": turn_idx,
                "session_idx": s_idx,
            })
            session_records.append(rec)

        records.extend(session_records)

        if (s_idx + 1) % 10 == 0:
            # Progress report: TTFT by turn across completed sessions
            by_turn: dict[int, list[float]] = {}
            for r in records:
                t = r["turn_idx"]
                by_turn.setdefault(t, []).append(r["ttft_ms"])
            turn_summary = {
                t: round(sum(v) / len(v), 1)
                for t, v in sorted(by_turn.items())
            }
            print(f"  [{s_idx+1}/{total_sessions}] avg TTFT by turn: {turn_summary}")

    return records


# ── Main entry point ──────────────────────────────────────────────────────────

async def run_exp2(cfg: ExperimentConfig = DEFAULT_CONFIG) -> dict:
    """Run Experiment 2 and return the results dict."""
    import numpy as np
    from data.loader import load_multiturn_sessions
    from data.preprocessor import build_session_prompts

    print("=" * 60)
    print("Experiment 2: Multi-Turn Session Prefix Caching")
    print("=" * 60)
    cfg.log_model_adaptations()

    # ── Load multi-turn sessions ───────────────────────────────────────────
    print(f"\nLoading multi-turn sessions (min {cfg.exp2_min_patient_turns} patient turns)...")
    sessions = load_multiturn_sessions(
        cfg.data_path,
        min_patient_turns=cfg.exp2_min_patient_turns,
        max_sessions=cfg.exp2_num_sessions,
    )
    print(f"  Found {len(sessions)} qualifying sessions")

    session_prompts = build_session_prompts(sessions)
    # Keep only sessions with ≥ 2 incremental prompts (i.e. ≥ 2 patient turns)
    session_prompts = [sp for sp in session_prompts if len(sp.incremental_prompts) >= 2]
    print(f"  Using {len(session_prompts)} sessions for replay")

    results = {
        "experiment": "exp2_multiturn_session",
        "config": {
            "model": cfg.model_name,
            "num_sessions": len(session_prompts),
            "min_patient_turns": cfg.exp2_min_patient_turns,
        },
        "conditions": {},
    }

    # ── Condition A: no cache ─────────────────────────────────────────────
    print("\n[Exp2] Building engine — no_cache...")
    engine_a = _build_engine(cfg, enable_prefix_caching=False)
    records_a = await _replay_sessions(engine_a, session_prompts, "no_cache")
    _destroy_engine(engine_a)

    # ── Condition B: with cache ───────────────────────────────────────────
    print("\n[Exp2] Building engine — with_cache...")
    engine_b = _build_engine(cfg, enable_prefix_caching=True)
    records_b = await _replay_sessions(engine_b, session_prompts, "with_cache")
    _destroy_engine(engine_b)

    # ── Aggregate by turn number ──────────────────────────────────────────
    def _by_turn_stats(records: list[dict]) -> dict:
        by_turn: dict[int, list[float]] = {}
        for r in records:
            by_turn.setdefault(r["turn_idx"], []).append(r["ttft_ms"])
        return {
            str(t): {
                "mean_ttft_ms": round(float(sum(v) / len(v)), 2),
                "p50_ttft_ms": round(float(sorted(v)[len(v) // 2]), 2),
                "n_samples": len(v),
            }
            for t, v in sorted(by_turn.items())
        }

    results["conditions"]["no_cache"] = {
        "by_turn": _by_turn_stats(records_a),
        "raw_records": records_a,
    }
    results["conditions"]["with_cache"] = {
        "by_turn": _by_turn_stats(records_b),
        "raw_records": records_b,
    }

    # ── Summary: speedup at each turn ─────────────────────────────────────
    turns_a = results["conditions"]["no_cache"]["by_turn"]
    turns_b = results["conditions"]["with_cache"]["by_turn"]
    summary_rows = []
    for t_key in sorted(turns_a.keys(), key=int):
        if t_key not in turns_b:
            continue
        ttft_a = turns_a[t_key]["mean_ttft_ms"]
        ttft_b = turns_b[t_key]["mean_ttft_ms"]
        speedup = ttft_a / max(ttft_b, 0.1)
        summary_rows.append({
            "turn": int(t_key),
            "no_cache_mean_ttft_ms": ttft_a,
            "with_cache_mean_ttft_ms": ttft_b,
            "speedup": round(speedup, 2),
        })

    results["summary"] = {"by_turn_speedup": summary_rows}

    print("\n[Exp2] TTFT speedup by turn number:")
    print(f"  {'Turn':>5}  {'No-Cache (ms)':>15}  {'With-Cache (ms)':>16}  {'Speedup':>8}")
    for row in summary_rows:
        print(f"  {row['turn']:>5}  {row['no_cache_mean_ttft_ms']:>15.1f}  "
              f"{row['with_cache_mean_ttft_ms']:>16.1f}  {row['speedup']:>7.2f}×")

    # ── Save ──────────────────────────────────────────────────────────────
    out_path = Path(cfg.results_dir) / "exp2_multiturn_session.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved → {out_path}")

    return results


if __name__ == "__main__":
    cfg = ExperimentConfig.from_env()
    asyncio.run(run_exp2(cfg))
