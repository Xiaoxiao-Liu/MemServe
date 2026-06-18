"""Real vLLM backend for a single GPU instance.

Replaces the formula-based simulation with actual vLLM inference on a
single A800 (80 GB). Two modes are available:

  simulate=True  — used by the existing unit tests and CI (no GPU required).
                   Latency is computed by CostModel formulas.
  simulate=False — real vLLM inference. Requires:
                     pip install vllm
                   and a model present at `config.model_name`.

TTFT measurement (real mode)
-----------------------------
vLLM's synchronous LLM.generate() blocks until all output tokens are
produced. To measure Time-to-First-Token we send a probe request with
max_tokens=1, then send the real generation request separately.

For proper streaming TTFT use experiments/exp1_prefix_caching.py which
drives the engine via AsyncLLMEngine.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from src.cache.prefix_tree import CacheTier, PrefixTree
from src.cache.session_cache import SessionManager
from src.cache.tiered_store import TieredStore
from src.profiler.cost_model import CostModel
from src.profiler.tracer import RequestPhase


@dataclass
class InstanceConfig:
    instance_id: int
    gpu_memory_gb: float = 80.0
    # Model path or HuggingFace repo-id.
    # On a single A800 (80 GB):
    #   Qwen/Qwen2.5-7B-Instruct   ≈ 14 GB weights  → very comfortable
    #   Qwen/Qwen2.5-14B-Instruct  ≈ 28 GB weights  → comfortable
    #   Qwen/Qwen2.5-32B-Instruct  ≈ 64 GB weights  → tight but fits
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.85
    enable_prefix_caching: bool = True
    # CPU offload for KV cache tiers (set > 0 to enable tiered storage)
    cpu_offload_gb: float = 0.0
    dtype: str = "bfloat16"
    enforce_eager: bool = False


@dataclass
class GenerationResult:
    request_id: str
    output_tokens: list[int]
    output_text: str
    prompt_tokens: int
    cache_hit_tokens: int
    ttft_ms: float       # time to first token
    prefill_ms: float    # full prefill duration (= ttft - queue wait)
    decode_ms: float
    total_ms: float


class VLLMBackend:
    """Wraps a single vLLM engine instance.

    In simulate=True mode the engine is never initialised; CostModel
    formulas provide the latency estimates used by the simulator.
    In simulate=False mode, a real vLLM AsyncLLMEngine is created on the
    first call to :meth:`initialize` (lazy initialisation avoids GPU memory
    allocation during import time).
    """

    def __init__(
        self,
        config: InstanceConfig,
        cost_model: Optional[CostModel] = None,
        tiered_store: Optional[TieredStore] = None,
        simulate: bool = True,
    ):
        self.config = config
        self.cost_model = cost_model or CostModel()
        self.store = tiered_store or TieredStore(
            instance_id=config.instance_id,
            kv_cache_bytes_per_token=self.cost_model.model_config.kv_cache_bytes_per_token,
        )
        self.simulate = simulate
        self._engine = None           # vllm.AsyncLLMEngine (real mode)
        self._active_requests: int = 0

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def instance_id(self) -> int:
        return self.config.instance_id

    @property
    def active_requests(self) -> int:
        return self._active_requests

    @property
    def gpu_free_bytes(self) -> int:
        return self.store.gpu_free_bytes()

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def initialize(self) -> None:
        """Start the vLLM engine (real mode only).

        Call this once before sending requests. Requires the vllm package and
        a CUDA-capable GPU.
        """
        if self.simulate:
            return
        if self._engine is not None:
            return

        try:
            from vllm import AsyncLLMEngine
            from vllm.engine.arg_utils import AsyncEngineArgs
        except ImportError as exc:
            raise RuntimeError(
                "vllm is not installed. Install with: pip install vllm"
            ) from exc

        args = AsyncEngineArgs(
            model=self.config.model_name,
            max_model_len=self.config.max_model_len,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            enable_prefix_caching=self.config.enable_prefix_caching,
            cpu_offload_gb=self.config.cpu_offload_gb,
            dtype=self.config.dtype,
            trust_remote_code=True,
            # Single-GPU: no tensor parallelism needed for 7B / 14B models.
            tensor_parallel_size=1,
            enforce_eager=self.config.enforce_eager,
            enable_chunked_prefill=False,
        )
        self._engine = AsyncLLMEngine.from_engine_args(args)

    def shutdown(self) -> None:
        """Destroy the engine and release GPU memory."""
        if self._engine is not None:
            del self._engine
            self._engine = None
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass

    # ── Generation ────────────────────────────────────────────────────────

    async def generate(
        self,
        request_id: str,
        tokens: tuple[int, ...],
        cache_hit_tokens: int = 0,
        max_output_tokens: int = 256,
        prompt_text: Optional[str] = None,
    ) -> GenerationResult:
        """Generate a response for the given token sequence.

        Args:
            request_id: Unique identifier for deduplication.
            tokens: Prompt token IDs (used for cache lookup and simulate mode).
            cache_hit_tokens: How many leading tokens are cache hits.
            max_output_tokens: Maximum tokens to generate.
            prompt_text: Raw prompt string (required in real mode, optional in
                simulate mode). When provided in simulate mode it is ignored.

        Returns:
            :class:`GenerationResult` with timing breakdown.
        """
        self._active_requests += 1
        try:
            if self.simulate:
                return await self._simulate_generate(
                    request_id, tokens, cache_hit_tokens, max_output_tokens
                )
            else:
                if prompt_text is None:
                    raise ValueError(
                        "prompt_text must be provided in real (non-simulate) mode"
                    )
                return await self._real_generate(
                    request_id, tokens, cache_hit_tokens,
                    max_output_tokens, prompt_text
                )
        finally:
            self._active_requests -= 1

    # ── Simulate mode ─────────────────────────────────────────────────────

    async def _simulate_generate(
        self,
        request_id: str,
        tokens: tuple[int, ...],
        cache_hit_tokens: int,
        max_output_tokens: int,
    ) -> GenerationResult:
        prompt_tokens = len(tokens)
        prefill_ms = self.cost_model.prefill_time_ms(prompt_tokens, cache_hit_tokens)
        decode_ms = self.cost_model.decode_time_ms(max_output_tokens)

        await asyncio.sleep((prefill_ms + decode_ms) / 1000.0)

        return GenerationResult(
            request_id=request_id,
            output_tokens=list(range(max_output_tokens)),
            output_text=f"[simulated: {max_output_tokens} tokens]",
            prompt_tokens=prompt_tokens,
            cache_hit_tokens=cache_hit_tokens,
            ttft_ms=prefill_ms,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            total_ms=prefill_ms + decode_ms,
        )

    # ── Real vLLM mode ────────────────────────────────────────────────────

    async def _real_generate(
        self,
        request_id: str,
        tokens: tuple[int, ...],
        cache_hit_tokens: int,
        max_output_tokens: int,
        prompt_text: str,
    ) -> GenerationResult:
        """Stream tokens from the AsyncLLMEngine and capture TTFT."""
        if self._engine is None:
            self.initialize()

        try:
            from vllm import SamplingParams
        except ImportError as exc:
            raise RuntimeError("vllm is not installed") from exc

        sampling_params = SamplingParams(
            max_tokens=max_output_tokens,
            temperature=0.0,   # greedy — deterministic for benchmarking
        )

        t_start = time.perf_counter()
        ttft_ms: Optional[float] = None
        output_text = ""
        output_token_ids: list[int] = []

        async for output in self._engine.generate(
            prompt_text, sampling_params, request_id=request_id
        ):
            completion = output.outputs[0]
            # Detect first token: token_ids grows from 0 to 1
            if ttft_ms is None and len(completion.token_ids) >= 1:
                ttft_ms = (time.perf_counter() - t_start) * 1000
            output_text = completion.text
            output_token_ids = list(completion.token_ids)

        total_ms = (time.perf_counter() - t_start) * 1000
        if ttft_ms is None:
            ttft_ms = total_ms

        # Prefill = TTFT; decode = time after first token
        prefill_ms = ttft_ms
        decode_ms = total_ms - ttft_ms

        return GenerationResult(
            request_id=request_id,
            output_tokens=output_token_ids,
            output_text=output_text,
            prompt_tokens=len(tokens),
            cache_hit_tokens=cache_hit_tokens,
            ttft_ms=ttft_ms,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            total_ms=total_ms,
        )

    # ── Utilities ─────────────────────────────────────────────────────────

    def get_tier_utilization(self) -> dict[CacheTier, float]:
        return self.store.get_tier_utilization()
