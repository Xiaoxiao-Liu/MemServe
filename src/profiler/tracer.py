from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class RequestPhase(Enum):
    QUEUED = "queued"
    ROUTING = "routing"
    CACHE_LOOKUP = "cache_lookup"
    PREFILL = "prefill"
    DECODE = "decode"
    COMPLETED = "completed"
    REJECTED = "rejected"


@dataclass
class SpanRecord:
    phase: RequestPhase
    start_ms: float
    end_ms: float = 0.0

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms


@dataclass
class RequestTrace:
    request_id: str
    session_id: Optional[str] = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    cache_hit_tokens: int = 0
    routed_instance: int = -1

    spans: list[SpanRecord] = field(default_factory=list)
    _current_span: Optional[SpanRecord] = field(default=None, repr=False)
    created_at: float = field(default_factory=lambda: time.monotonic() * 1000)

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens == 0:
            return 0.0
        return self.cache_hit_tokens / self.prompt_tokens

    @property
    def total_latency_ms(self) -> float:
        if not self.spans:
            return 0.0
        return self.spans[-1].end_ms - self.spans[0].start_ms

    @property
    def ttft_ms(self) -> float:
        """Time to first token: from request arrival to first decode token."""
        for span in self.spans:
            if span.phase == RequestPhase.PREFILL:
                return span.end_ms - self.created_at
        return 0.0

    @property
    def tpot_ms(self) -> float:
        """Time per output token during decode."""
        for span in self.spans:
            if span.phase == RequestPhase.DECODE:
                if self.output_tokens > 0:
                    return span.duration_ms / self.output_tokens
        return 0.0

    @property
    def queue_time_ms(self) -> float:
        for span in self.spans:
            if span.phase == RequestPhase.QUEUED:
                return span.duration_ms
        return 0.0

    def begin_phase(self, phase: RequestPhase, timestamp_ms: Optional[float] = None) -> None:
        if self._current_span is not None:
            self.end_phase(timestamp_ms)
        ts = timestamp_ms if timestamp_ms is not None else time.monotonic() * 1000
        self._current_span = SpanRecord(phase=phase, start_ms=ts)

    def end_phase(self, timestamp_ms: Optional[float] = None) -> None:
        if self._current_span is None:
            return
        ts = timestamp_ms if timestamp_ms is not None else time.monotonic() * 1000
        self._current_span.end_ms = ts
        self.spans.append(self._current_span)
        self._current_span = None

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "session_id": self.session_id,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "routed_instance": self.routed_instance,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "ttft_ms": round(self.ttft_ms, 2),
            "tpot_ms": round(self.tpot_ms, 2),
            "queue_time_ms": round(self.queue_time_ms, 2),
            "phases": [
                {"phase": s.phase.value, "duration_ms": round(s.duration_ms, 2)}
                for s in self.spans
            ],
        }


class RequestTracer:
    """Collects per-request traces for profiling and analysis."""

    def __init__(self):
        self._traces: list[RequestTrace] = []
        self._active: dict[str, RequestTrace] = {}

    def start_trace(self, request_id: str, session_id: Optional[str] = None,
                    prompt_tokens: int = 0) -> RequestTrace:
        trace = RequestTrace(
            request_id=request_id,
            session_id=session_id,
            prompt_tokens=prompt_tokens,
        )
        self._active[request_id] = trace
        return trace

    def finish_trace(self, request_id: str) -> Optional[RequestTrace]:
        trace = self._active.pop(request_id, None)
        if trace is not None:
            trace.end_phase()
            self._traces.append(trace)
        return trace

    def get_all_traces(self) -> list[RequestTrace]:
        return list(self._traces)

    def clear(self) -> None:
        self._traces.clear()
        self._active.clear()

    @property
    def completed_count(self) -> int:
        return len(self._traces)

    @property
    def active_count(self) -> int:
        return len(self._active)
