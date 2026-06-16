from __future__ import annotations

import math
from dataclasses import dataclass, field

from .tracer import RequestTrace


@dataclass
class LatencyStats:
    values: list[float] = field(default_factory=list)

    def add(self, v: float) -> None:
        self.values.append(v)

    @property
    def count(self) -> int:
        return len(self.values)

    @property
    def mean(self) -> float:
        if not self.values:
            return 0.0
        return sum(self.values) / len(self.values)

    def percentile(self, p: float) -> float:
        if not self.values:
            return 0.0
        sorted_v = sorted(self.values)
        idx = int(math.ceil(p / 100.0 * len(sorted_v))) - 1
        return sorted_v[max(0, idx)]

    @property
    def p50(self) -> float:
        return self.percentile(50)

    @property
    def p95(self) -> float:
        return self.percentile(95)

    @property
    def p99(self) -> float:
        return self.percentile(99)

    def summary(self) -> dict:
        return {
            "count": self.count,
            "mean": round(self.mean, 2),
            "p50": round(self.p50, 2),
            "p95": round(self.p95, 2),
            "p99": round(self.p99, 2),
        }


class MetricsCollector:
    """Aggregates cluster-level metrics from request traces."""

    def __init__(self):
        self.total_latency = LatencyStats()
        self.ttft = LatencyStats()
        self.tpot = LatencyStats()
        self.queue_time = LatencyStats()
        self.cache_hit_rates: list[float] = []

        self._total_requests = 0
        self._total_cache_hits = 0
        self._total_prompt_tokens = 0
        self._total_output_tokens = 0
        self._total_cache_hit_tokens = 0
        self._rejected_requests = 0

        self._per_instance_requests: dict[int, int] = {}

    def record_trace(self, trace: RequestTrace) -> None:
        self._total_requests += 1
        self._total_prompt_tokens += trace.prompt_tokens
        self._total_output_tokens += trace.output_tokens
        self._total_cache_hit_tokens += trace.cache_hit_tokens

        if trace.cache_hit_tokens > 0:
            self._total_cache_hits += 1

        self.total_latency.add(trace.total_latency_ms)
        self.ttft.add(trace.ttft_ms)
        if trace.tpot_ms > 0:
            self.tpot.add(trace.tpot_ms)
        self.queue_time.add(trace.queue_time_ms)
        self.cache_hit_rates.append(trace.cache_hit_rate)

        inst = trace.routed_instance
        self._per_instance_requests[inst] = self._per_instance_requests.get(inst, 0) + 1

    def record_rejection(self) -> None:
        self._rejected_requests += 1

    @property
    def overall_cache_hit_rate(self) -> float:
        if self._total_prompt_tokens == 0:
            return 0.0
        return self._total_cache_hit_tokens / self._total_prompt_tokens

    @property
    def request_level_hit_rate(self) -> float:
        if self._total_requests == 0:
            return 0.0
        return self._total_cache_hits / self._total_requests

    @property
    def throughput_rps(self) -> float:
        if not self.total_latency.values:
            return 0.0
        total_time_s = sum(self.total_latency.values) / 1000.0
        if total_time_s == 0:
            return 0.0
        return self._total_requests / total_time_s

    @property
    def load_balance_score(self) -> float:
        """Coefficient of variation of per-instance request counts.
        Lower = more balanced. 0 = perfectly balanced.
        """
        if not self._per_instance_requests:
            return 0.0
        counts = list(self._per_instance_requests.values())
        mean = sum(counts) / len(counts)
        if mean == 0:
            return 0.0
        variance = sum((c - mean) ** 2 for c in counts) / len(counts)
        return math.sqrt(variance) / mean

    def summary(self) -> dict:
        return {
            "total_requests": self._total_requests,
            "rejected_requests": self._rejected_requests,
            "total_prompt_tokens": self._total_prompt_tokens,
            "total_output_tokens": self._total_output_tokens,
            "overall_cache_hit_rate": round(self.overall_cache_hit_rate, 4),
            "request_level_hit_rate": round(self.request_level_hit_rate, 4),
            "load_balance_cv": round(self.load_balance_score, 4),
            "latency": self.total_latency.summary(),
            "ttft": self.ttft.summary(),
            "tpot": self.tpot.summary(),
            "queue_time": self.queue_time.summary(),
            "per_instance_requests": dict(self._per_instance_requests),
        }

    def reset(self) -> None:
        self.__init__()
