"""Experiment 1 — System-Prompt Prefix Caching on A800.

Hypothesis
----------
Every medical consultation request begins with the same system prompt. 
When vLLM prefix caching is enabled,
the system prompt's KV cache is computed once and reused for all
subsequent requests, substantially reducing TTFT.

Protocol
--------
Two conditions, each using the same 100 single-turn requests drawn from
the hospital dataset:

  Condition A — no_cache
      vLLM engine with enable_prefix_caching=False.
      Every request recomputes the full prompt (system + patient message).

  Condition B — with_cache
      vLLM engine with enable_prefix_caching=True.
      After the first request, the system-prompt KV cache is retained and
      reused; only the patient-specific tokens need fresh prefill.

Because two engines cannot coexist on a single GPU, condition A is run
first, the engine is deleted and GPU memory is freed, then condition B runs.

Metrics collected
-----------------
  ttft_ms      — time from prompt submission to first output token (streaming)
  prefill_ms   — same as ttft_ms at batch_size=1
  total_ms     — end-to-end generation time (ttft + decode)
  prompt_tokens — number of tokens in the prompt

Saved to: experiments/results/exp1_prefix_caching.json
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


# ── vLLM helpers ─────────────────────────────────────────────────────────────

def _build_engine(cfg: ExperimentConfig, enable_prefix_caching: bool):
    """Create and return a vLLM AsyncLLMEngine with the given caching setting."""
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
        # Disable chunked prefill so that the full prefill runs atomically;
        # this gives the cleanest TTFT numbers for benchmarking.
        enable_chunked_prefill=False,
    )
    return AsyncLLMEngine.from_engine_args(args)


def _destroy_engine(engine) -> None:
    """Tear down the engine and release GPU memory.

    vLLM 0.8+ runs inference in a separate EngineCore subprocess. A plain
    ``del`` + ``empty_cache()`` does not kill that process, so loading a
    second engine on the same GPU will OOM.
    """
    if engine is not None:
        engine.shutdown()
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


# ── Core measurement ─────────────────────────────────────────────────────────

async def _measure_ttft(
    engine,
    prompt: str,
    max_tokens: int = 64,
) -> dict:
    """Send one request and return timing information."""
    from vllm import SamplingParams

    request_id = str(uuid.uuid4())
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
    )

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
        "decode_ms": round(total_ms - ttft_ms, 2),
        "output_tokens": n_output_tokens,
        "prompt_chars": len(prompt),
    }


async def _run_condition(
    engine,
    prompts: list[str],
    warmup_count: int,
    condition_name: str,
) -> list[dict]:
    """Run warmup + measurement for one engine condition."""
    print(f"\n[Exp1] Condition: {condition_name}")

    # Warmup — not recorded
    print(f"  Warmup: {warmup_count} requests...")
    for i, p in enumerate(prompts[:warmup_count]):
        await _measure_ttft(engine, p)
        print(f"    warmup {i+1}/{warmup_count} done")

    # Measurement
    records: list[dict] = []
    measure_prompts = prompts[warmup_count:]
    print(f"  Measuring: {len(measure_prompts)} requests...")
    for i, p in enumerate(measure_prompts):
        rec = await _measure_ttft(engine, p)
        rec["request_idx"] = i
        rec["condition"] = condition_name
        records.append(rec)
        if (i + 1) % 20 == 0:
            ttft_vals = [r["ttft_ms"] for r in records]
            avg = sum(ttft_vals) / len(ttft_vals)
            print(f"    [{i+1}/{len(measure_prompts)}] avg_ttft={avg:.1f} ms")

    return records


# ── Main entry point ──────────────────────────────────────────────────────────

async def run_exp1(cfg: ExperimentConfig = DEFAULT_CONFIG) -> dict:
    """Run Experiment 1 and return the results dict."""
    import numpy as np
    from data.loader import load_sessions, session_stats
    from data.preprocessor import build_session_prompts, analyse_prefix_sharing

    print("=" * 60)
    print("Experiment 1: System-Prompt Prefix Caching")
    print("=" * 60)
    cfg.log_model_adaptations()

    # ── Load data ─────────────────────────────────────────────────────────
    print(f"\nLoading dataset: {cfg.data_path}")
    sessions = load_sessions(cfg.data_path, max_sessions=cfg.exp1_num_requests + cfg.exp1_warmup_requests + 10)
    print(f"  Loaded {len(sessions)} sessions")
    print(f"  Stats: {session_stats(sessions)}")

    session_prompts = build_session_prompts(sessions)
    prefix_analysis = analyse_prefix_sharing(session_prompts)
    print(f"\nPrefix sharing analysis:\n  {prefix_analysis}")

    # Use single-turn prompts for Exp1 (system + first patient message only)
    all_prompts = [sp.single_turn_prompt for sp in session_prompts]
    total_needed = cfg.exp1_num_requests + cfg.exp1_warmup_requests
    if len(all_prompts) < total_needed:
        # Repeat prompts if dataset is smaller than needed
        all_prompts = (all_prompts * ((total_needed // len(all_prompts)) + 2))[:total_needed]
    else:
        all_prompts = all_prompts[:total_needed]

    results = {
        "experiment": "exp1_prefix_caching",
        "config": {
            "model": cfg.model_name,
            "num_requests": cfg.exp1_num_requests,
            "warmup_requests": cfg.exp1_warmup_requests,
        },
        "prefix_analysis": prefix_analysis,
        "conditions": {},
    }

    # ── Condition A: no cache ─────────────────────────────────────────────
    print("\n[Exp1] Building engine — no_cache (enable_prefix_caching=False)...")
    engine_a = _build_engine(cfg, enable_prefix_caching=False)
    records_a = await _run_condition(engine_a, all_prompts, cfg.exp1_warmup_requests, "no_cache")
    _destroy_engine(engine_a)

    # ── Condition B: with cache ───────────────────────────────────────────
    print("\n[Exp1] Building engine — with_cache (enable_prefix_caching=True)...")
    engine_b = _build_engine(cfg, enable_prefix_caching=True)
    records_b = await _run_condition(engine_b, all_prompts, cfg.exp1_warmup_requests, "with_cache")
    _destroy_engine(engine_b)

    # ── Aggregate statistics ──────────────────────────────────────────────
    def _stats(records: list[dict], key: str) -> dict:
        vals = [r[key] for r in records]
        arr = np.array(vals)
        return {
            "mean": round(float(arr.mean()), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
        }

    for cond_name, records in [("no_cache", records_a), ("with_cache", records_b)]:
        results["conditions"][cond_name] = {
            "ttft_ms": _stats(records, "ttft_ms"),
            "total_ms": _stats(records, "total_ms"),
            "raw_records": records,
        }

    # ── Compute speedup ───────────────────────────────────────────────────
    ttft_no_cache = results["conditions"]["no_cache"]["ttft_ms"]["p50"]
    ttft_with_cache = results["conditions"]["with_cache"]["ttft_ms"]["p50"]
    speedup = ttft_no_cache / max(ttft_with_cache, 0.1)
    ttft_reduction_pct = (1 - ttft_with_cache / max(ttft_no_cache, 0.1)) * 100

    results["summary"] = {
        "ttft_p50_no_cache_ms": ttft_no_cache,
        "ttft_p50_with_cache_ms": ttft_with_cache,
        "ttft_speedup": round(speedup, 2),
        "ttft_reduction_pct": round(ttft_reduction_pct, 1),
    }

    print("\n[Exp1] Results:")
    print(f"  TTFT P50 (no cache):   {ttft_no_cache:.1f} ms")
    print(f"  TTFT P50 (with cache): {ttft_with_cache:.1f} ms")
    print(f"  Speedup: {speedup:.2f}×  ({ttft_reduction_pct:.1f}% reduction)")

    # ── Save ──────────────────────────────────────────────────────────────
    out_path = Path(cfg.results_dir) / "exp1_prefix_caching.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved → {out_path}")

    return results


if __name__ == "__main__":
    cfg = ExperimentConfig.from_env()
    asyncio.run(run_exp1(cfg))
