from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from src.cache.eviction import CostAwareEviction, EvictionManager, EvictionPolicy, LRUEviction
from src.cache.prefix_tree import CacheTier, PrefixTree
from src.cache.session_cache import SessionManager
from src.cache.tiered_store import TierConfig, TieredStore
from src.profiler.cost_model import CostModel, ModelConfig
from src.profiler.metrics import MetricsCollector
from src.profiler.tracer import RequestPhase, RequestTrace, RequestTracer
from src.router.policies import (
    HybridPolicy,
    InstanceState,
    LoadAwarePolicy,
    PrefixAffinityPolicy,
    RoundRobinPolicy,
    RoutingPolicy,
)
from .latency_model import LatencyModel
from .memory_model import MemoryModel
from .workloads.generators import SimRequest


@dataclass
class SimInstanceState:
    instance_id: int
    store: TieredStore
    eviction_manager: EvictionManager
    active_requests: int = 0
    total_processed: int = 0


@dataclass
class ClusterConfig:
    num_instances: int = 4
    gpu_memory_gb: float = 80.0
    cpu_memory_gb: float = 256.0
    model_name: str = "llama3-8b"
    model_weight_gb: float = 16.0
    routing_policy: str = "hybrid"
    hybrid_alpha: float = 0.7
    eviction_policy: str = "cost_aware"
    enable_tiered_storage: bool = True


@dataclass
class SimulationResult:
    config: ClusterConfig
    metrics: dict
    per_request_traces: list[dict]
    summary: str = ""


class ClusterSimulator:
    """Discrete-event simulator for a MemServe cluster.

    Simulates request routing, cache management, and inference latency
    without real GPU hardware.
    """

    def __init__(self, config: Optional[ClusterConfig] = None):
        self.config = config or ClusterConfig()

        model_config = {
            "llama3-8b": ModelConfig.llama3_8b(),
            "llama3-70b": ModelConfig.llama3_70b(),
        }.get(self.config.model_name, ModelConfig.llama3_8b())

        self.cost_model = CostModel(model_config)
        self.memory_model = MemoryModel(model_config)
        self.latency_model = LatencyModel(self.cost_model)

        self.prefix_tree = PrefixTree()
        self.session_manager = SessionManager()
        self.tracer = RequestTracer()
        self.metrics = MetricsCollector()

        self._routing_policy = self._make_routing_policy()
        self._eviction_policy = self._make_eviction_policy()

        self.instances: dict[int, SimInstanceState] = {}
        self._init_instances()

        self._current_time_ms: float = 0.0

    def _make_routing_policy(self) -> RoutingPolicy:
        policies = {
            "round_robin": RoundRobinPolicy,
            "prefix_affinity": PrefixAffinityPolicy,
            "load_aware": LoadAwarePolicy,
            "hybrid": lambda: HybridPolicy(alpha=self.config.hybrid_alpha),
        }
        factory = policies.get(self.config.routing_policy, lambda: HybridPolicy())
        return factory()

    def _make_eviction_policy(self) -> EvictionPolicy:
        policies = {
            "lru": LRUEviction,
            "cost_aware": CostAwareEviction,
        }
        cls = policies.get(self.config.eviction_policy, CostAwareEviction)
        return cls()

    def _init_instances(self) -> None:
        available_gpu = self.config.gpu_memory_gb - self.config.model_weight_gb
        available_gpu_bytes = int(available_gpu * 0.9 * 1024**3)

        for i in range(self.config.num_instances):
            gpu_config = TierConfig(
                capacity_bytes=available_gpu_bytes,
                restore_latency_ms=0.0,
            )
            cpu_config = TierConfig.default_cpu(self.config.cpu_memory_gb)
            disk_config = TierConfig.default_disk()

            store = TieredStore(
                instance_id=i,
                kv_cache_bytes_per_token=self.memory_model.bytes_per_token,
                gpu_config=gpu_config,
                cpu_config=cpu_config if self.config.enable_tiered_storage else TierConfig(0, 0),
                disk_config=disk_config if self.config.enable_tiered_storage else TierConfig(0, 0),
            )

            eviction_mgr = EvictionManager(
                store=store,
                gpu_policy=self._eviction_policy,
                demote_before_evict=self.config.enable_tiered_storage,
            )

            self.instances[i] = SimInstanceState(
                instance_id=i,
                store=store,
                eviction_manager=eviction_mgr,
            )

    def _get_instance_states(self) -> dict[int, InstanceState]:
        return {
            iid: InstanceState(
                instance_id=iid,
                active_requests=state.active_requests,
                gpu_free_bytes=state.store.gpu_free_bytes(),
                total_cached_tokens=state.store.total_cached_tokens(),
            )
            for iid, state in self.instances.items()
        }

    def _process_request(self, request: SimRequest) -> RequestTrace:
        self._current_time_ms = request.arrival_time_ms

        trace = RequestTrace(
            request_id=request.request_id,
            session_id=request.session_id,
            prompt_tokens=len(request.tokens),
            created_at=self._current_time_ms,
        )

        # routing phase
        trace.begin_phase(RequestPhase.ROUTING, self._current_time_ms)
        session_instance = None
        if request.session_id:
            session_instance = self.session_manager.get_preferred_instance(
                request.session_id
            )

        instance_states = self._get_instance_states()
        decision = self._routing_policy.select_instance(
            tokens=request.tokens,
            prefix_tree=self.prefix_tree,
            instance_states=instance_states,
            session_affinity_instance=session_instance,
        )
        trace.cache_hit_tokens = decision.cache_hit_tokens
        trace.routed_instance = decision.instance_id
        routing_time = 0.1  # ~0.1ms routing overhead
        self._current_time_ms += routing_time
        trace.end_phase(self._current_time_ms)

        inst = self.instances[decision.instance_id]
        inst.active_requests += 1

        # ensure GPU space
        required_bytes = self.memory_model.tokens_to_bytes(
            len(request.tokens) - decision.cache_hit_tokens + request.max_output_tokens
        )
        inst.eviction_manager.ensure_gpu_space(required_bytes)

        # prefill phase
        trace.begin_phase(RequestPhase.PREFILL, self._current_time_ms)

        # account for restore latency if cache is on CPU/disk
        restore_ms = 0.0
        if decision.cache_hit_tokens > 0:
            match = self.prefix_tree.match_best(request.tokens)
            if match and match[1].tier == CacheTier.CPU:
                restore_ms = self.latency_model.restore_from_cpu_ms(decision.cache_hit_tokens)
            elif match and match[1].tier == CacheTier.DISK:
                restore_ms = self.latency_model.restore_from_disk_ms(decision.cache_hit_tokens)

        prefill_ms = self.latency_model.prefill_ms(
            len(request.tokens), decision.cache_hit_tokens
        ) + restore_ms
        self._current_time_ms += prefill_ms
        trace.end_phase(self._current_time_ms)

        # decode phase
        trace.begin_phase(RequestPhase.DECODE, self._current_time_ms)
        decode_ms = self.latency_model.decode_ms(request.max_output_tokens)
        self._current_time_ms += decode_ms
        trace.end_phase(self._current_time_ms)
        trace.output_tokens = request.max_output_tokens

        # update cache state
        self.prefix_tree.insert(request.tokens, decision.instance_id)

        # update session
        if request.session_id:
            session = self.session_manager.get_session(request.session_id)
            if session is None:
                self.session_manager.create_session(
                    request.session_id, decision.instance_id, request.tokens
                )
            else:
                self.session_manager.update_session(request.session_id, ())

        inst.active_requests -= 1
        inst.total_processed += 1

        return trace

    def run(self, requests: list[SimRequest],
            verbose: bool = False) -> SimulationResult:
        self.metrics.reset()

        for i, request in enumerate(requests):
            trace = self._process_request(request)
            self.metrics.record_trace(trace)

            if verbose and (i + 1) % 100 == 0:
                hit_rate = self.metrics.overall_cache_hit_rate
                print(f"  [{i+1}/{len(requests)}] cache_hit_rate={hit_rate:.4f}")

        summary = self.metrics.summary()
        traces = [t.to_dict() for t in self.tracer.get_all_traces()]

        result = SimulationResult(
            config=self.config,
            metrics=summary,
            per_request_traces=traces,
        )

        instance_info = []
        for iid, inst in self.instances.items():
            util = inst.store.get_tier_utilization()
            instance_info.append(
                f"  Instance {iid}: processed={inst.total_processed}, "
                f"gpu_util={util[CacheTier.GPU]:.2%}, "
                f"cached_tokens={inst.store.total_cached_tokens()}"
            )

        result.summary = (
            f"Policy: {self.config.routing_policy}\n"
            f"Requests: {len(requests)}\n"
            f"Cache hit rate (token-level): {summary['overall_cache_hit_rate']:.4f}\n"
            f"Cache hit rate (request-level): {summary['request_level_hit_rate']:.4f}\n"
            f"Latency P50: {summary['latency']['p50']:.1f}ms\n"
            f"Latency P99: {summary['latency']['p99']:.1f}ms\n"
            f"TTFT P50: {summary['ttft']['p50']:.1f}ms\n"
            f"TTFT P99: {summary['ttft']['p99']:.1f}ms\n"
            f"Load balance CV: {summary['load_balance_cv']:.4f}\n"
            f"Instances:\n" + "\n".join(instance_info)
        )

        return result

    def reset(self) -> None:
        self.prefix_tree = PrefixTree()
        self.session_manager = SessionManager()
        self.tracer = RequestTracer()
        self.metrics = MetricsCollector()
        self._init_instances()
        self._current_time_ms = 0.0
