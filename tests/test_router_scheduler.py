"""Tests for the router and scheduler components."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.cache.prefix_tree import PrefixTree
from src.cache.session_cache import SessionManager
from src.profiler.tracer import RequestTracer
from src.router.policies import (
    InstanceState,
    RoundRobinPolicy,
    PrefixAffinityPolicy,
    HybridPolicy,
)
from src.router.router import IncomingRequest, RequestRouter
from src.scheduler.admission import AdmissionController
from src.scheduler.priority import PriorityScheduler, PriorityLevel


class TestRoutingPolicies:
    def setup_method(self):
        self.prefix_tree = PrefixTree()
        self.states = {
            0: InstanceState(instance_id=0, active_requests=5, gpu_free_bytes=10**9),
            1: InstanceState(instance_id=1, active_requests=2, gpu_free_bytes=10**9),
            2: InstanceState(instance_id=2, active_requests=8, gpu_free_bytes=10**9),
        }

    def test_round_robin(self):
        policy = RoundRobinPolicy()
        decisions = [
            policy.select_instance((1, 2, 3), self.prefix_tree, self.states)
            for _ in range(6)
        ]
        instance_ids = [d.instance_id for d in decisions]
        assert 0 in instance_ids
        assert 1 in instance_ids
        assert 2 in instance_ids

    def test_prefix_affinity(self):
        self.prefix_tree.insert((1, 2, 3, 4, 5), instance_id=1)
        policy = PrefixAffinityPolicy()

        decision = policy.select_instance(
            (1, 2, 3, 4, 5, 6, 7), self.prefix_tree, self.states
        )
        assert decision.instance_id == 1
        assert decision.cache_hit_tokens == 5

    def test_prefix_affinity_no_match(self):
        policy = PrefixAffinityPolicy()
        decision = policy.select_instance(
            (1, 2, 3), self.prefix_tree, self.states
        )
        # should route to least loaded (instance 1)
        assert decision.instance_id == 1
        assert decision.cache_hit_tokens == 0

    def test_hybrid_policy(self):
        self.prefix_tree.insert((1, 2, 3, 4, 5), instance_id=2)  # high-load instance
        policy = HybridPolicy(alpha=0.5)

        decision = policy.select_instance(
            (1, 2, 3, 4, 5, 6), self.prefix_tree, self.states
        )
        # with alpha=0.5, should balance between cache hit (inst 2) and load (inst 1)
        assert decision.instance_id in (1, 2)


class TestRequestRouter:
    def test_basic_routing(self):
        tree = PrefixTree()
        session_mgr = SessionManager()
        tracer = RequestTracer()
        router = RequestRouter(tree, session_mgr, tracer)

        router.register_instance(0, gpu_free_bytes=10**9)
        router.register_instance(1, gpu_free_bytes=10**9)

        request = IncomingRequest(
            request_id="req1",
            tokens=(1, 2, 3, 4, 5),
        )
        decision, trace = router.route(request)
        assert decision.instance_id in (0, 1)
        assert trace.request_id == "req1"

    def test_session_affinity(self):
        tree = PrefixTree()
        session_mgr = SessionManager()
        tracer = RequestTracer()
        router = RequestRouter(tree, session_mgr, tracer,
                               policy=PrefixAffinityPolicy())

        router.register_instance(0, gpu_free_bytes=10**9)
        router.register_instance(1, gpu_free_bytes=10**9)

        session_mgr.create_session("s1", instance_id=1)
        tree.insert((10, 20, 30), instance_id=1)

        request = IncomingRequest(
            request_id="req1",
            tokens=(10, 20, 30, 40),
            session_id="s1",
        )
        decision, _ = router.route(request)
        assert decision.instance_id == 1


class TestAdmissionController:
    def test_admit(self):
        controller = AdmissionController()
        state = InstanceState(instance_id=0, active_requests=5, gpu_free_bytes=10**10)

        result = controller.check_admission(
            prompt_tokens=1000,
            max_output_tokens=256,
            cache_hit_tokens=0,
            instance_state=state,
        )
        assert result.admitted

    def test_reject_no_memory(self):
        controller = AdmissionController()
        state = InstanceState(instance_id=0, active_requests=5, gpu_free_bytes=100)

        result = controller.check_admission(
            prompt_tokens=10000,
            max_output_tokens=256,
            cache_hit_tokens=0,
            instance_state=state,
        )
        assert not result.admitted
        assert result.reason == "insufficient_gpu_memory"

    def test_reject_queue_full(self):
        controller = AdmissionController(max_queue_depth=10)
        state = InstanceState(instance_id=0, active_requests=10, gpu_free_bytes=10**10)

        result = controller.check_admission(
            prompt_tokens=100,
            max_output_tokens=256,
            cache_hit_tokens=0,
            instance_state=state,
        )
        assert not result.admitted
        assert result.reason == "queue_depth_exceeded"


class TestPriorityScheduler:
    def test_priority_ordering(self):
        scheduler = PriorityScheduler(active_session_ids={"s1"})

        batch_req = IncomingRequest(
            request_id="batch", tokens=(1,), priority=2
        )
        interactive_req = IncomingRequest(
            request_id="interactive", tokens=(2,), session_id="s1"
        )

        scheduler.enqueue(batch_req)
        scheduler.enqueue(interactive_req)

        first = scheduler.dequeue()
        assert first.request_id == "interactive"

    def test_fifo_within_priority(self):
        scheduler = PriorityScheduler()

        req1 = IncomingRequest(request_id="r1", tokens=(1,), priority=1)
        req2 = IncomingRequest(request_id="r2", tokens=(2,), priority=1)

        scheduler.enqueue(req1)
        scheduler.enqueue(req2)

        first = scheduler.dequeue()
        assert first.request_id == "r1"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
