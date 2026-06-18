from __future__ import annotations

import argparse
import uuid
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, model_validator

from src.cache.prefix_tree import PrefixTree
from src.cache.session_cache import SessionManager
from src.profiler.cost_model import CostModel
from src.profiler.metrics import MetricsCollector
from src.profiler.tracer import RequestPhase, RequestTracer
from src.router.policies import (
    HybridPolicy,
    LoadAwarePolicy,
    PrefixAffinityPolicy,
    RoundRobinPolicy,
    RoutingPolicy,
)
from src.router.router import IncomingRequest, RequestRouter
from src.scheduler.admission import AdmissionController
from src.scheduler.priority import PriorityScheduler
from .vllm_backend import InstanceConfig, VLLMBackend


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "default"
    messages: list[ChatMessage] = []
    max_tokens: int = 256
    session_id: Optional[str] = None
    priority: int = 0
    # Pre-formatted Qwen chat prompt (from data/preprocessor). When set,
    # overrides message formatting — required for real vLLM inference.
    prompt: Optional[str] = None

    @model_validator(mode="after")
    def _require_prompt_or_messages(self) -> "ChatCompletionRequest":
        if not self.prompt and not self.messages:
            raise ValueError("Either 'prompt' or non-empty 'messages' is required")
        return self


class ChatCompletionResponse(BaseModel):
    id: str
    model: str
    choices: list[dict]
    usage: dict
    cache_info: dict


class HealthResponse(BaseModel):
    status: str
    instances: int
    active_requests: int
    simulate: bool


class MetricsResponse(BaseModel):
    metrics: dict


def routing_policy_from_name(name: str) -> RoutingPolicy:
    policies = {
        "hybrid": HybridPolicy(alpha=0.7),
        "prefix_affinity": PrefixAffinityPolicy(),
        "round_robin": RoundRobinPolicy(),
        "load_aware": LoadAwarePolicy(),
        # alias: multi-turn sessions benefit from prefix + session affinity
        "session_sticky": PrefixAffinityPolicy(),
    }
    key = name.lower().replace("-", "_")
    if key not in policies:
        raise ValueError(
            f"Unknown routing policy '{name}'. "
            f"Choose from: {', '.join(policies)}"
        )
    return policies[key]


def create_app(
    num_instances: int = 1,
    gpu_memory_gb: float = 80.0,
    simulate: bool = True,
    routing_policy: Optional[RoutingPolicy] = None,
    routing_policy_name: str = "hybrid",
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    max_model_len: int = 4096,
    gpu_memory_utilization: float = 0.85,
    dtype: str = "bfloat16",
    enable_prefix_caching: bool = True,
    cpu_offload_gb: float = 0.0,
    enforce_eager: bool = False,
) -> FastAPI:
    app = FastAPI(title="MemServe", version="0.2.0")

    policy = routing_policy or routing_policy_from_name(routing_policy_name)
    cost_model = CostModel()
    prefix_tree = PrefixTree()
    session_manager = SessionManager()
    tracer = RequestTracer()
    metrics = MetricsCollector()
    admission = AdmissionController(cost_model=cost_model)
    scheduler = PriorityScheduler()

    router = RequestRouter(
        prefix_tree=prefix_tree,
        session_manager=session_manager,
        tracer=tracer,
        policy=policy,
    )

    backends: dict[int, VLLMBackend] = {}
    for i in range(num_instances):
        config = InstanceConfig(
            instance_id=i,
            gpu_memory_gb=gpu_memory_gb,
            model_name=model_name,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            enable_prefix_caching=enable_prefix_caching,
            cpu_offload_gb=cpu_offload_gb,
            enforce_eager=enforce_eager,
        )
        backend = VLLMBackend(config=config, cost_model=cost_model, simulate=simulate)
        backends[i] = backend
        router.register_instance(i, gpu_free_bytes=backend.gpu_free_bytes)

    def tokenize(text: str) -> tuple[int, ...]:
        return tuple(hash(text[i : i + 4]) % 100_000 for i in range(0, len(text), 4))

    @app.on_event("startup")
    async def _warmup_backends() -> None:
        if simulate:
            return
        for backend in backends.values():
            backend.initialize()

    @app.get("/health", response_model=HealthResponse)
    async def health():
        total_active = sum(b.active_requests for b in backends.values())
        return HealthResponse(
            status="ok",
            instances=len(backends),
            active_requests=total_active,
            simulate=simulate,
        )

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def chat_completions(req: ChatCompletionRequest):
        request_id = str(uuid.uuid4())
        if req.prompt:
            prompt_text = req.prompt
        else:
            prompt_text = "\n".join(f"{m.role}: {m.content}" for m in req.messages)
        tokens = tokenize(prompt_text)

        incoming = IncomingRequest(
            request_id=request_id,
            tokens=tokens,
            session_id=req.session_id,
            priority=req.priority,
            max_output_tokens=req.max_tokens,
        )

        scheduler.enqueue(incoming)
        dequeued = scheduler.dequeue()
        if dequeued is None:
            raise HTTPException(status_code=503, detail="Queue full")

        decision, trace = router.route(dequeued)

        instance_state = router.get_instance_states().get(decision.instance_id)
        if instance_state:
            result = admission.check_admission(
                prompt_tokens=len(tokens),
                max_output_tokens=req.max_tokens,
                cache_hit_tokens=decision.cache_hit_tokens,
                instance_state=instance_state,
            )
            if not result.admitted:
                metrics.record_rejection()
                raise HTTPException(status_code=503, detail=result.reason)

        backend = backends[decision.instance_id]

        trace.begin_phase(RequestPhase.PREFILL)
        gen_result = await backend.generate(
            request_id=request_id,
            tokens=tokens,
            cache_hit_tokens=decision.cache_hit_tokens,
            max_output_tokens=req.max_tokens,
            prompt_text=prompt_text,
        )
        trace.end_phase()

        prefix_tree.insert(tokens, decision.instance_id)

        if req.session_id:
            session = session_manager.get_session(req.session_id)
            if session is None:
                session_manager.create_session(
                    req.session_id, decision.instance_id, tokens
                )
            else:
                output_tokens = tuple(gen_result.output_tokens)
                session_manager.update_session(req.session_id, output_tokens)

        completed_trace = router.complete_request(
            request_id, decision.instance_id, len(gen_result.output_tokens)
        )
        if completed_trace:
            metrics.record_trace(completed_trace)

        return ChatCompletionResponse(
            id=request_id,
            model=req.model,
            choices=[{
                "index": 0,
                "message": {"role": "assistant", "content": gen_result.output_text},
                "finish_reason": "stop",
            }],
            usage={
                "prompt_tokens": gen_result.prompt_tokens,
                "completion_tokens": len(gen_result.output_tokens),
                "total_tokens": gen_result.prompt_tokens + len(gen_result.output_tokens),
            },
            cache_info={
                "cache_hit_tokens": gen_result.cache_hit_tokens,
                "cache_hit_rate": round(
                    gen_result.cache_hit_tokens / max(gen_result.prompt_tokens, 1), 4
                ),
                "routed_instance": decision.instance_id,
                "routing_reason": decision.reason,
                "prefill_ms": round(gen_result.prefill_ms, 2),
                "decode_ms": round(gen_result.decode_ms, 2),
                "total_ms": round(gen_result.total_ms, 2),
            },
        )

    @app.get("/metrics", response_model=MetricsResponse)
    async def get_metrics():
        return MetricsResponse(metrics=metrics.summary())

    @app.get("/instances")
    async def list_instances():
        return {
            iid: {
                "active_requests": b.active_requests,
                "gpu_free_bytes": b.gpu_free_bytes,
                "simulate": b.simulate,
                "tier_utilization": {
                    k.value: round(v, 4)
                    for k, v in b.get_tier_utilization().items()
                },
            }
            for iid, b in backends.items()
        }

    return app


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MemServe API server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--real",
        action="store_true",
        help="Load real vLLM engine (requires GPU + pip install -e .[serving])",
    )
    p.add_argument("--num-instances", type=int, default=1)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--cpu-offload-gb", type=float, default=0.0)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument(
        "--routing-policy",
        default="hybrid",
        choices=["hybrid", "prefix_affinity", "round_robin", "load_aware", "session_sticky"],
    )
    return p.parse_args()


def main():
    import uvicorn

    args = _parse_args()
    simulate = not args.real

    app = create_app(
        num_instances=args.num_instances,
        simulate=simulate,
        routing_policy_name=args.routing_policy,
        model_name=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        enable_prefix_caching=not args.no_prefix_caching,
        cpu_offload_gb=args.cpu_offload_gb,
        enforce_eager=args.enforce_eager,
    )
    mode = "simulate" if simulate else "real vLLM"
    print(f"MemServe API server ({mode}) on {args.host}:{args.port}")
    print(f"  model={args.model}  instances={args.num_instances}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
