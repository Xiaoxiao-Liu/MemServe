from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .prefix_tree import CacheEntry, CacheTier
from .tiered_store import TieredStore


class SessionState(Enum):
    ACTIVE = "active"
    IDLE = "idle"
    SUSPENDED = "suspended"


@dataclass
class Session:
    session_id: str
    instance_id: int
    tokens: tuple[int, ...] = ()
    cache_entry: Optional[CacheEntry] = None
    state: SessionState = SessionState.ACTIVE
    created_at: float = field(default_factory=time.monotonic)
    last_active: float = field(default_factory=time.monotonic)
    turn_count: int = 0

    @property
    def context_length(self) -> int:
        return len(self.tokens)

    def touch(self) -> None:
        self.last_active = time.monotonic()
        self.state = SessionState.ACTIVE

    def append_tokens(self, new_tokens: tuple[int, ...]) -> None:
        self.tokens = self.tokens + new_tokens
        self.turn_count += 1
        self.touch()


class SessionManager:
    """Manages session lifecycle and cache affinity for multi-turn conversations."""

    def __init__(self, idle_timeout_s: float = 300.0,
                 suspend_timeout_s: float = 1800.0):
        self.idle_timeout_s = idle_timeout_s
        self.suspend_timeout_s = suspend_timeout_s
        self._sessions: dict[str, Session] = {}

    def create_session(self, session_id: str, instance_id: int,
                       initial_tokens: tuple[int, ...] = ()) -> Session:
        session = Session(
            session_id=session_id,
            instance_id=instance_id,
            tokens=initial_tokens,
        )
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        return self._sessions.get(session_id)

    def remove_session(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def update_session(self, session_id: str,
                       new_tokens: tuple[int, ...],
                       cache_entry: Optional[CacheEntry] = None) -> Optional[Session]:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        session.append_tokens(new_tokens)
        if cache_entry is not None:
            session.cache_entry = cache_entry
        return session

    def get_preferred_instance(self, session_id: str) -> Optional[int]:
        """Return the instance this session has affinity to, if any."""
        session = self._sessions.get(session_id)
        if session is None:
            return None
        return session.instance_id

    def update_timeouts(self, current_time: Optional[float] = None) -> dict[str, SessionState]:
        """Check all sessions and update states based on timeouts.
        Returns dict of session_id -> new_state for sessions that changed.
        """
        now = current_time or time.monotonic()
        changes: dict[str, SessionState] = {}

        for sid, session in self._sessions.items():
            if session.state == SessionState.ACTIVE:
                if now - session.last_active > self.idle_timeout_s:
                    session.state = SessionState.IDLE
                    changes[sid] = SessionState.IDLE
            elif session.state == SessionState.IDLE:
                if now - session.last_active > self.suspend_timeout_s:
                    session.state = SessionState.SUSPENDED
                    changes[sid] = SessionState.SUSPENDED

        return changes

    def get_sessions_by_state(self, state: SessionState) -> list[Session]:
        return [s for s in self._sessions.values() if s.state == state]

    def get_sessions_by_instance(self, instance_id: int) -> list[Session]:
        return [s for s in self._sessions.values()
                if s.instance_id == instance_id]

    @property
    def active_count(self) -> int:
        return sum(1 for s in self._sessions.values()
                   if s.state == SessionState.ACTIVE)

    @property
    def total_count(self) -> int:
        return len(self._sessions)

    def get_coldest_sessions(self, instance_id: int, n: int) -> list[Session]:
        """Return the n least recently active sessions for an instance."""
        sessions = self.get_sessions_by_instance(instance_id)
        sessions.sort(key=lambda s: s.last_active)
        return sessions[:n]
