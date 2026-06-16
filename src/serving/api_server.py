from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.cache.prefix_tree import PrefixTree
from src.cache.session_cache import SessionManager
from src.profiler.cost_model import CostModel
from src.profiler.metrics import MetricsCollector
from src.profiler.tracer import RequestPhase, RequestTracer
from src.router.policies import HybridPolicy, RoutingPolicy
from src.router.router import IncomingRequest, RequestRouter
from src.scheduler.admission import AdmissionController
from src.scheduler.priority import PriorityScheduler
from .vllm_backend import InstanceConfig, VLLMBackend


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "default"
    messages: list[ChatMessage]
    max_tokens: int = 256
    session_id: Optional[str] = None
    priority: int = 0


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


class MetricsResponse(BaseModel):
    metrics: dict


def create_app(
    num_instances: int = 2,
    gpu_memory_gb: float = 80.0,
    simulate: bool = True,
    routing_policy: Optional[RoutingPolicy] = None,
) -> FastAPI:
    app = FastAPI(title="MemServe", version="0.1.0")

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
        policy=routing_policy or HybridPolicy(alpha=0.7),
    )

    backends: dict[int, VLLMBackend] = {}
    for i in range(num_instances):
        config = InstanceConfig(
            instance_id=i,
            gpu_memory_gb=gpu_memory_gb,
        )
        backend = VLLMBackend(config=config, cost_model=cost_model, simulate=simulate)
        backends[i] = backend
        router.register_instance(i, gpu_free_bytes=backend.gpu_free_bytes)

    def tokenize(text: str) -> tuple[int, ...]:
        return tuple(hash(text[i:i+4]) % 100000 for i in range(0, len(text), 4))

    @app.get("/health", response_model=HealthResponse)
    async def health():
        total_active = sum(b.active_requests for b in backends.values())
        return HealthResponse(
            status="ok",
            instances=len(backends),
            active_requests=total_active,
        )

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def chat_completions(req: ChatCompletionRequest):
        request_id = str(uuid.uuid4())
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
                "cache_hit_rate": round(gen_result.cache_hit_tokens / max(gen_result.prompt_tokens, 1), 4),
                "routed_instance": decision.instance_id,
                "routing_reason": decision.reason,
                "prefill_ms": round(gen_result.prefill_ms, 2),
                "decode_ms": round(gen_result.decode_ms, 2),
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
                "tier_utilization": {
                    k.value: round(v, 4)
                    for k, v in b.get_tier_utilization().items()
                },
            }
            for iid, b in backends.items()
        }

    return app


def main():
    import uvicorn
    app = create_app(num_instances=2, simulate=True)
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
