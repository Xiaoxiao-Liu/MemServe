"""Experiment 4 — End-to-End MemServe API Integration.

Hypothesis
----------
The full MemServe serving stack (router → admission → vLLM backend → prefix
tree → session manager) can be driven over HTTP from a remote client, while
preserving measurable cache affinity and latency characteristics observed in
Exp1/Exp2.

Architecture
------------
  GPU machine (server)                Remote machine (client, no GPU)
  ─────────────────────               ───────────────────────────────
  remote/server/start_server.py  ←──  remote/client/run_exp4.py
  (MemServe API + vLLM)               (httpx → /v1/chat/completions)

Protocol
--------
  Phase 0 — Health check (/health)
  Phase 1 — Single-turn workload (system-prompt prefix reuse across requests)
  Phase 2 — Multi-turn sessions (same session_id per consultation)
  Phase 3 — Server metrics snapshot (/metrics, /instances)

The client measures end-to-end latency (network + queue + inference). Server
returns cache_info with routing decisions and server-side prefill/decode times.

Saved to: experiments/results/exp4_api_integration.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .config import ExperimentConfig, DEFAULT_CONFIG


@runtime_checkable
class MemServeApiClient(Protocol):
    """Minimal client interface used by Exp4 (implemented in remote/client)."""

    async def health(self) -> dict: ...

    async def chat_completion(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        max_tokens: int = 64,
    ) -> dict: ...

    async def metrics(self) -> dict: ...

    async def instances(self) -> dict: ...

    async def aclose(self) -> None: ...


def _stats(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "n": 0}
    arr = np.array(values)
    return {
        "mean": round(float(arr.mean()), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "n": len(values),
    }


async def _send_and_record(
    client: MemServeApiClient,
    prompt: str,
    *,
    session_id: str | None,
    max_tokens: int,
    meta: dict,
) -> dict:
    t0 = time.perf_counter()
    resp = await client.chat_completion(
        prompt, session_id=session_id, max_tokens=max_tokens
    )
    client_ms = (time.perf_counter() - t0) * 1000

    cache_info = resp.get("cache_info", {})
    record = {
        **meta,
        "client_latency_ms": round(client_ms, 2),
        "server_prefill_ms": cache_info.get("prefill_ms"),
        "server_total_ms": cache_info.get("total_ms"),
        "cache_hit_tokens": cache_info.get("cache_hit_tokens", 0),
        "cache_hit_rate": cache_info.get("cache_hit_rate", 0.0),
        "routed_instance": cache_info.get("routed_instance"),
        "routing_reason": cache_info.get("routing_reason"),
        "prompt_chars": len(prompt),
        "completion_tokens": resp.get("usage", {}).get("completion_tokens", 0),
    }
    return record


async def run_exp4(
    cfg: ExperimentConfig = DEFAULT_CONFIG,
    client: MemServeApiClient | None = None,
) -> dict:
    """Run Experiment 4 against a MemServe API server.

    If *client* is None, imports and constructs the default httpx client
    from ``remote.client.api_client`` (for local single-machine runs).
    """
    from data.loader import load_multiturn_sessions, load_sessions
    from data.preprocessor import analyse_prefix_sharing, build_session_prompts

    owns_client = client is None
    if owns_client:
        from remote.client.api_client import HttpxMemServeClient

        client = HttpxMemServeClient(
            base_url=cfg.exp4_api_url,
            timeout_s=cfg.exp4_request_timeout_s,
        )

    print("=" * 60)
    print("Experiment 4: End-to-End API Integration")
    print("=" * 60)
    print(f"  API URL: {cfg.exp4_api_url}")

    results: dict = {
        "experiment": "exp4_api_integration",
        "config": {
            "api_url": cfg.exp4_api_url,
            "num_single_turn": cfg.exp4_num_single_turn,
            "warmup_single_turn": cfg.exp4_warmup_single_turn,
            "num_multiturn_sessions": cfg.exp4_num_multiturn_sessions,
            "max_tokens": cfg.exp4_max_tokens,
        },
        "phases": {},
    }

    try:
        # ── Phase 0: health ───────────────────────────────────────────────
        print("\n[Exp4 Phase 0] Health check...")
        health = await client.health()
        print(f"  status={health.get('status')}  simulate={health.get('simulate')}  "
              f"instances={health.get('instances')}")
        results["phases"]["health"] = health
        if health.get("status") != "ok":
            raise RuntimeError(f"Server unhealthy: {health}")

        # ── Load dataset ──────────────────────────────────────────────────
        print(f"\nLoading dataset: {cfg.data_path}")
        total_single = cfg.exp4_num_single_turn + cfg.exp4_warmup_single_turn + 5
        sessions = load_sessions(cfg.data_path, max_sessions=total_single)
        session_prompts = build_session_prompts(sessions)
        prefix_analysis = analyse_prefix_sharing(session_prompts)
        results["prefix_analysis"] = prefix_analysis
        print(f"  Loaded {len(session_prompts)} sessions")

        single_prompts = [sp.single_turn_prompt for sp in session_prompts]
        needed = cfg.exp4_num_single_turn + cfg.exp4_warmup_single_turn
        if len(single_prompts) < needed:
            single_prompts = (
                single_prompts * ((needed // max(len(single_prompts), 1)) + 2)
            )[:needed]
        else:
            single_prompts = single_prompts[:needed]

        # ── Phase 1: single-turn ──────────────────────────────────────────
        print(f"\n[Exp4 Phase 1] Single-turn workload "
              f"(warmup={cfg.exp4_warmup_single_turn}, "
              f"measure={cfg.exp4_num_single_turn})...")
        phase1_records: list[dict] = []

        for i, prompt in enumerate(single_prompts[: cfg.exp4_warmup_single_turn]):
            await _send_and_record(
                client, prompt, session_id=None,
                max_tokens=cfg.exp4_max_tokens,
                meta={"phase": "single_turn_warmup", "request_idx": i},
            )
            print(f"  warmup {i + 1}/{cfg.exp4_warmup_single_turn} done")

        measure_prompts = single_prompts[cfg.exp4_warmup_single_turn :]
        for i, prompt in enumerate(measure_prompts):
            rec = await _send_and_record(
                client, prompt, session_id=None,
                max_tokens=cfg.exp4_max_tokens,
                meta={"phase": "single_turn", "request_idx": i},
            )
            phase1_records.append(rec)
            if (i + 1) % 10 == 0:
                avg = sum(r["client_latency_ms"] for r in phase1_records) / len(phase1_records)
                print(f"  [{i + 1}/{len(measure_prompts)}] avg_client_latency={avg:.1f} ms")

        results["phases"]["single_turn"] = {
            "records": phase1_records,
            "client_latency_ms": _stats([r["client_latency_ms"] for r in phase1_records]),
            "cache_hit_rate": _stats([r["cache_hit_rate"] for r in phase1_records]),
            "server_prefill_ms": _stats([
                r["server_prefill_ms"] for r in phase1_records
                if r["server_prefill_ms"] is not None
            ]),
        }

        # ── Phase 2: multi-turn sessions ──────────────────────────────────
        print(f"\n[Exp4 Phase 2] Multi-turn sessions "
              f"(n={cfg.exp4_num_multiturn_sessions})...")
        mt_sessions = load_multiturn_sessions(
            cfg.data_path,
            min_patient_turns=cfg.exp4_min_patient_turns,
            max_sessions=cfg.exp4_num_multiturn_sessions,
        )
        mt_prompts = build_session_prompts(mt_sessions)
        mt_prompts = [sp for sp in mt_prompts if len(sp.incremental_prompts) >= 2]
        print(f"  Replaying {len(mt_prompts)} sessions")

        phase2_records: list[dict] = []
        for s_idx, sp in enumerate(mt_prompts):
            for turn_idx, prompt in enumerate(sp.incremental_prompts):
                rec = await _send_and_record(
                    client, prompt,
                    session_id=sp.session_id,
                    max_tokens=cfg.exp4_max_tokens,
                    meta={
                        "phase": "multiturn",
                        "session_id": sp.session_id,
                        "session_idx": s_idx,
                        "turn_idx": turn_idx,
                    },
                )
                phase2_records.append(rec)

            if (s_idx + 1) % 5 == 0:
                print(f"  [{s_idx + 1}/{len(mt_prompts)}] sessions done")

        by_turn: dict[int, list[dict]] = {}
        for r in phase2_records:
            by_turn.setdefault(r["turn_idx"], []).append(r)

        turn_summary = {}
        for t, recs in sorted(by_turn.items()):
            turn_summary[str(t)] = {
                "client_latency_ms": _stats([x["client_latency_ms"] for x in recs]),
                "cache_hit_rate": _stats([x["cache_hit_rate"] for x in recs]),
                "n_samples": len(recs),
            }

        results["phases"]["multiturn"] = {
            "num_sessions": len(mt_prompts),
            "by_turn": turn_summary,
            "records": phase2_records,
        }

        # ── Phase 3: server metrics ───────────────────────────────────────
        print("\n[Exp4 Phase 3] Server metrics snapshot...")
        server_metrics = await client.metrics()
        server_instances = await client.instances()
        results["phases"]["server_metrics"] = server_metrics
        results["phases"]["server_instances"] = server_instances
        print(f"  metrics keys: {list(server_metrics.get('metrics', server_metrics).keys())}")

        # ── Summary ───────────────────────────────────────────────────────
        p1 = results["phases"]["single_turn"]
        first_turn = results["phases"]["multiturn"]["by_turn"].get("0", {})
        last_turn_key = max(results["phases"]["multiturn"]["by_turn"], key=int, default="0")
        last_turn = results["phases"]["multiturn"]["by_turn"].get(last_turn_key, {})

        results["summary"] = {
            "server_simulate": health.get("simulate"),
            "single_turn_client_latency_p50_ms": p1["client_latency_ms"]["p50"],
            "single_turn_mean_cache_hit_rate": p1["cache_hit_rate"]["mean"],
            "multiturn_turn0_client_latency_p50_ms": first_turn.get(
                "client_latency_ms", {}
            ).get("p50"),
            "multiturn_last_turn_client_latency_p50_ms": last_turn.get(
                "client_latency_ms", {}
            ).get("p50"),
            "multiturn_last_turn_mean_cache_hit_rate": last_turn.get(
                "cache_hit_rate", {}
            ).get("mean"),
        }

        print("\n[Exp4] Summary:")
        for k, v in results["summary"].items():
            print(f"  {k}: {v}")

    finally:
        if owns_client and client is not None:
            await client.aclose()

    out_path = Path(cfg.results_dir) / "exp4_api_integration.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved → {out_path}")

    return results


if __name__ == "__main__":
    import asyncio

    from .config import ExperimentConfig

    cfg = ExperimentConfig.from_env()
    asyncio.run(run_exp4(cfg))
