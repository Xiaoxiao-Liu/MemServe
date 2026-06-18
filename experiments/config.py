"""Shared configuration for all MemServe experiments.

Edit this file to point at the correct model path and dataset before running.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExperimentConfig:
    # ── Model ────────────────────────────────────────────────────────────────
    # Model path or HuggingFace repo-id.
    # Recommended for single A800 (80 GB):
    #   "Qwen/Qwen2.5-7B-Instruct"   ≈ 14 GB  — fastest, most KV cache room
    #   "Qwen/Qwen2.5-14B-Instruct"  ≈ 28 GB  — better quality, still fits
    #   "Qwen/Qwen2.5-32B-Instruct"  ≈ 64 GB  — tight; reduce max_model_len
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    max_model_len: int = 4096
    # Fraction of GPU memory allocated to vLLM.
    # Keep < 0.95 to leave headroom for CUDA kernels.
    gpu_memory_utilization: float = 0.85
    # bf16 is preferred on A800 (full BF16 throughput); fp16 also works.
    dtype: str = "bfloat16"
    # CPU KV cache offload (GB). Set > 0 to test tiered storage in Exp3.
    # Each extra GB of CPU cache holds ≈ 17k tokens for Qwen2.5-7B.
    cpu_offload_gb: float = 0.0
    # Skip CUDA graphs — saves GPU memory on tight single-GPU 32B runs.
    enforce_eager: bool = False

    # ── Dataset ───────────────────────────────────────────────────────────────
    # Absolute or relative path to 原始数据.xlsx.
    data_path: str = str(
        Path(__file__).parents[3] / "dataset" / "inputs" / "latest" / "原始数据.xlsx"
    )

    # ── Experiment scope ──────────────────────────────────────────────────────
    # Exp1 — number of single-turn requests sent per condition (no-cache / cache).
    exp1_num_requests: int = 100
    # Exp1 — number of warmup requests (not measured) sent before each condition.
    exp1_warmup_requests: int = 5

    # Exp2 — number of multi-turn sessions to replay.
    exp2_num_sessions: int = 50
    # Exp2 — only use sessions with at least this many patient turns.
    exp2_min_patient_turns: int = 2

    # Exp3 — number of sessions to use for the eviction comparison.
    exp3_num_sessions: int = 200
    # Exp3 — simulated GPU KV-cache capacity (tokens). Setting this below the
    # total tokens seen triggers eviction decisions.
    # Default: 50 000 tokens ≈ 2.8 GB for Qwen2.5-7B.
    exp3_gpu_kv_capacity_tokens: int = 50_000
    # Exp3 — simulated CPU offload capacity (tokens) for tiered storage.
    exp3_cpu_kv_capacity_tokens: int = 200_000

    # Exp4 — end-to-end API integration (client drives remote MemServe server)
    exp4_api_url: str = "http://localhost:8000"
    exp4_num_single_turn: int = 50
    exp4_warmup_single_turn: int = 3
    exp4_num_multiturn_sessions: int = 20
    exp4_min_patient_turns: int = 2
    exp4_max_tokens: int = 64
    exp4_request_timeout_s: float = 300.0

    # ── Output ────────────────────────────────────────────────────────────────
    results_dir: str = str(Path(__file__).parent / "results")

    def __post_init__(self) -> None:
        os.makedirs(self.results_dir, exist_ok=True)

    def adapt_for_model(self) -> list[str]:
        """Tune memory settings for large local models on a single A800 80 GB.

        Returns human-readable notes about any adjustments made.
        """
        notes: list[str] = []
        arch = _read_model_arch(self.model_name)
        if arch is None:
            return notes

        layers = arch.get("num_hidden_layers", 0)
        hidden = arch.get("hidden_size", 0)
        model_type = arch.get("model_type", "")

        # Heuristic: 32B-class models (Qwen2.5-32B, Qwen3-32B, …) use ~60+ GiB
        # weights in bf16 and leave almost no room for KV cache at max_model_len=4096.
        is_large = layers >= 48 or (layers >= 40 and hidden >= 5120)
        if not is_large:
            return notes

        if self.max_model_len > 2048:
            notes.append(
                f"large model detected ({model_type}, {layers}L/{hidden}H): "
                f"max_model_len {self.max_model_len} → 2048"
            )
            self.max_model_len = 2048

        if self.gpu_memory_utilization < 0.95:
            old = self.gpu_memory_utilization
            self.gpu_memory_utilization = 0.95
            notes.append(
                f"gpu_memory_utilization {old:.2f} → {self.gpu_memory_utilization:.2f}"
            )

        if not self.enforce_eager:
            self.enforce_eager = True
            notes.append("enforce_eager=True (skip CUDA graphs to save VRAM)")

        return notes

    def log_model_adaptations(self) -> None:
        """Apply and print auto-tuning for the current model."""
        notes = self.adapt_for_model()
        if not notes:
            return
        print("\nAuto-tuned for large model on single A800:")
        for note in notes:
            print(f"  - {note}")
        print(
            f"  → max_model_len={self.max_model_len}, "
            f"gpu_memory_utilization={self.gpu_memory_utilization}, "
            f"enforce_eager={self.enforce_eager}"
        )

    @classmethod
    def from_env(cls) -> "ExperimentConfig":
        """Load config, allowing environment-variable overrides.

        Supported env vars:
            MEMSERVE_MODEL        — model_name
            MEMSERVE_DATA         — data_path
            MEMSERVE_RESULTS_DIR  — results_dir
            MEMSERVE_API_URL      — exp4_api_url
        """
        cfg = cls()
        if m := os.environ.get("MEMSERVE_MODEL"):
            cfg.model_name = m
        if d := os.environ.get("MEMSERVE_DATA"):
            cfg.data_path = d
        if r := os.environ.get("MEMSERVE_RESULTS_DIR"):
            cfg.results_dir = r
            os.makedirs(r, exist_ok=True)
        if u := os.environ.get("MEMSERVE_API_URL"):
            cfg.exp4_api_url = u
        cfg.adapt_for_model()
        return cfg


def _read_model_arch(model_name: str) -> dict | None:
    """Return config.json contents for a local model path, if available."""
    path = Path(model_name)
    if path.is_dir():
        cfg_file = path / "config.json"
        if cfg_file.is_file():
            with cfg_file.open(encoding="utf-8") as f:
                return json.load(f)
    return None


# Default singleton used by experiment scripts.
DEFAULT_CONFIG = ExperimentConfig()
