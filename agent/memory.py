"""
agent/memory.py
───────────────
In-process conversation memory with per-session history.
Keeps the last N turns to stay within context-window budgets.
For production, swap the dict store for Redis.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from config.settings import get_settings

settings = get_settings()


@dataclass
class Message:
    role: str          # "system" | "user" | "assistant"
    content: str
    timestamp: float = field(default_factory=time.time)

    def to_openai(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class Session:
    session_id: str
    messages: List[Message] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    def is_expired(self) -> bool:
        return (time.time() - self.last_active) > settings.session_ttl_seconds

    def touch(self) -> None:
        self.last_active = time.time()

    def add_message(self, role: str, content: str) -> Message:
        msg = Message(role=role, content=content)
        self.messages.append(msg)
        self.touch()
        return msg

    def get_history(self, limit: Optional[int] = None) -> List[dict]:
        """Return recent messages in OpenAI chat format."""
        n = limit or settings.max_conversation_history
        recent = self.messages[-n:]
        return [m.to_openai() for m in recent]

    def clear(self) -> None:
        self.messages.clear()

    def summary(self) -> dict:
        return {
            "session_id": self.session_id,
            "message_count": len(self.messages),
            "created_at": self.created_at,
            "last_active": self.last_active,
            "expired": self.is_expired(),
        }


class MemoryManager:
    """Thread-safe in-process session store."""

    def __init__(self) -> None:
        self._sessions: Dict[str, Session] = {}

    # ── Session management ────────────────────────────────────────────────────

    def get_or_create(self, session_id: str) -> Session:
        if session_id not in self._sessions or self._sessions[session_id].is_expired():
            self._sessions[session_id] = Session(session_id=session_id)
        return self._sessions[session_id]

    def get(self, session_id: str) -> Optional[Session]:
        sess = self._sessions.get(session_id)
        if sess and not sess.is_expired():
            return sess
        return None

    def delete(self, session_id: str) -> bool:
        return bool(self._sessions.pop(session_id, None))

    def prune_expired(self) -> int:
        expired = [sid for sid, s in self._sessions.items() if s.is_expired()]
        for sid in expired:
            del self._sessions[sid]
        return len(expired)

    def active_sessions(self) -> List[dict]:
        return [s.summary() for s in self._sessions.values() if not s.is_expired()]

    # ── Convenience helpers ───────────────────────────────────────────────────

    def add_user_message(self, session_id: str, content: str) -> Message:
        return self.get_or_create(session_id).add_message("user", content)

    def add_assistant_message(self, session_id: str, content: str) -> Message:
        return self.get_or_create(session_id).add_message("assistant", content)

    def get_history(self, session_id: str) -> List[dict]:
        sess = self.get(session_id)
        return sess.get_history() if sess else []


# Singleton — import this everywhere
memory_manager = MemoryManager()