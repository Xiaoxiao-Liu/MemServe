from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

from src.router.router import IncomingRequest


class PriorityLevel(IntEnum):
    CRITICAL = 0
    INTERACTIVE = 1
    BATCH = 2
    BACKGROUND = 3


@dataclass(order=True)
class PriorityItem:
    priority: int
    sequence: int
    request: IncomingRequest = field(compare=False)


class PriorityScheduler:
    """Multi-priority request queue.

    Interactive requests (low latency SLO) get higher priority than batch
    requests. Active sessions get a boost over cold requests.
    """

    def __init__(self, active_session_ids: Optional[set[str]] = None):
        self._heap: list[PriorityItem] = []
        self._sequence = 0
        self._active_sessions = active_session_ids or set()
        self._size = 0

    def update_active_sessions(self, session_ids: set[str]) -> None:
        self._active_sessions = session_ids

    def classify_priority(self, request: IncomingRequest) -> PriorityLevel:
        if request.priority == 0:
            if request.session_id and request.session_id in self._active_sessions:
                return PriorityLevel.INTERACTIVE
            return PriorityLevel.BATCH

        mapping = {
            0: PriorityLevel.CRITICAL,
            1: PriorityLevel.INTERACTIVE,
            2: PriorityLevel.BATCH,
            3: PriorityLevel.BACKGROUND,
        }
        return mapping.get(request.priority, PriorityLevel.BATCH)

    def enqueue(self, request: IncomingRequest) -> PriorityLevel:
        priority = self.classify_priority(request)
        item = PriorityItem(
            priority=int(priority),
            sequence=self._sequence,
            request=request,
        )
        heapq.heappush(self._heap, item)
        self._sequence += 1
        self._size += 1
        return priority

    def dequeue(self) -> Optional[IncomingRequest]:
        while self._heap:
            item = heapq.heappop(self._heap)
            self._size -= 1
            return item.request
        return None

    def peek(self) -> Optional[IncomingRequest]:
        if self._heap:
            return self._heap[0].request
        return None

    @property
    def size(self) -> int:
        return self._size

    @property
    def empty(self) -> bool:
        return self._size == 0

    def get_queue_depths(self) -> dict[str, int]:
        counts: dict[str, int] = {level.name: 0 for level in PriorityLevel}
        for item in self._heap:
            level = PriorityLevel(item.priority)
            counts[level.name] += 1
        return counts
