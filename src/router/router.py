from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from src.cache.prefix_tree import PrefixTree
from src.cache.session_cache import SessionManager
from src.profiler.tracer import RequestTrace, RequestTracer, RequestPhase
from .policies import (
    InstanceState,
    RoutingDecision,
    RoutingPolicy,
    HybridPolicy,
)


@dataclass
class IncomingRequest:
    request_id: str
    tokens: tuple[int, ...]
    session_id: Optional[str] = None
    priority: int = 0
    max_output_tokens: int = 256


class RequestRouter:
    """Routes incoming requests to the best vLLM instance."""

    def __init__(
        self,
        prefix_tree: PrefixTree,
        session_manager: SessionManager,
        tracer: RequestTracer,
        policy: Optional[RoutingPolicy] = None,
    ):
        self.prefix_tree = prefix_tree
        self.session_manager = session_manager
        self.tracer = tracer
        self.policy = policy or HybridPolicy(alpha=0.7)

        self._instance_states: dict[int, InstanceState] = {}

    def register_instance(self, instance_id: int,
                          gpu_free_bytes: int = 0) -> None:
        self._instance_states[instance_id] = InstanceState(
            instance_id=instance_id,
            gpu_free_bytes=gpu_free_bytes,
        )

    def unregister_instance(self, instance_id: int) -> None:
        self._instance_states.pop(instance_id, None)

    def update_instance_state(self, instance_id: int,
                              active_requests: Optional[int] = None,
                              gpu_free_bytes: Optional[int] = None) -> None:
        state = self._instance_states.get(instance_id)
        if state is None:
            return
        if active_requests is not None:
            state.active_requests = active_requests
        if gpu_free_bytes is not None:
            state.gpu_free_bytes = gpu_free_bytes

    def route(self, request: IncomingRequest) -> tuple[RoutingDecision, RequestTrace]:
        trace = self.tracer.start_trace(
            request_id=request.request_id,
            session_id=request.session_id,
            prompt_tokens=len(request.tokens),
        )

        trace.begin_phase(RequestPhase.ROUTING)

        session_instance = None
        if request.session_id:
            session_instance = self.session_manager.get_preferred_instance(
                request.session_id
            )

        decision = self.policy.select_instance(
            tokens=request.tokens,
            prefix_tree=self.prefix_tree,
            instance_states=self._instance_states,
            session_affinity_instance=session_instance,
        )

        trace.cache_hit_tokens = decision.cache_hit_tokens
        trace.routed_instance = decision.instance_id
        trace.end_phase()

        state = self._instance_states.get(decision.instance_id)
        if state:
            state.active_requests += 1

        return decision, trace

    def complete_request(self, request_id: str, instance_id: int,
                         output_tokens: int = 0) -> Optional[RequestTrace]:
        state = self._instance_states.get(instance_id)
        if state:
            state.active_requests = max(0, state.active_requests - 1)

        trace = self.tracer.finish_trace(request_id)
        if trace:
            trace.output_tokens = output_tokens
        return trace

    @property
    def instance_count(self) -> int:
        return len(self._instance_states)

    def get_instance_states(self) -> dict[int, InstanceState]:
        return dict(self._instance_states)
