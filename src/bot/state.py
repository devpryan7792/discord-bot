"""Persistent conversation and daily budget state for #lounge."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

MAX_STORED_HISTORY = 20


class ChatMessage(BaseModel):
    """Single message record stored in rolling lounge history."""

    message_id: str
    speaker: str
    content: str
    reply_to_message_id: str | None = None
    timestamp: str
    is_tech: bool = True
    tone: str = "neutral"
    reactions: list[str] = Field(default_factory=list)


class PendingHandoff(BaseModel):
    """Lock representing a bot waiting for a required responder before continuing."""

    waiting_bot: str
    required_responder: str
    message_id: str
    topic: str = ""


class LoungeState(BaseModel):
    """Serializable state committed back to git between scheduled runs."""

    date_str: str = ""
    messages_today: int = 0
    bursts_today: int = 0
    last_burst_at: str = ""
    tech_streak: int = 0
    last_speaker: str | None = None
    last_message_id: str | None = None
    pending_handoff: PendingHandoff | None = None
    history: list[ChatMessage] = Field(default_factory=list)

    def sync_date(self, now: datetime, timezone_name: str) -> None:
        """Reset daily counters when local date rolls over."""
        local_dt = now.astimezone(ZoneInfo(timezone_name))
        today = local_dt.date().isoformat()
        if self.date_str != today:
            self.date_str = today
            self.messages_today = 0
            self.bursts_today = 0

    def record_burst_completed(self, now: datetime, timezone_name: str) -> None:
        """Record a completed live lounge burst for daily shift pacing."""
        self.sync_date(now, timezone_name)
        self.bursts_today += 1
        self.last_burst_at = now.astimezone(ZoneInfo(timezone_name)).isoformat()

    def append_message(self, msg: ChatMessage) -> None:
        """Append a message and trim rolling history to keep state compact."""
        self.history.append(msg)
        if len(self.history) > MAX_STORED_HISTORY:
            self.history = self.history[-MAX_STORED_HISTORY:]
        self.last_speaker = msg.speaker
        self.last_message_id = msg.message_id

    @classmethod
    def load(cls, path: str | Path) -> "LoungeState":
        """Load state from disk, or return a fresh state if the file does not exist."""
        state_path = Path(path)
        if not state_path.is_file():
            return cls()
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def save(self, path: str | Path) -> None:
        """Atomically persist state JSON to disk."""
        state_path = Path(path)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = state_path.with_suffix(".tmp")
        tmp_path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, state_path)


class LatestRadarHook(BaseModel):
    """Handoff file allowing decoupled radar and lounge workflows to share a topic."""

    topic: str
    created_at: str

    @classmethod
    def load(cls, path: str | Path) -> "LatestRadarHook | None":
        hook_path = Path(path)
        if not hook_path.is_file():
            return None
        raw = json.loads(hook_path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def save(self, path: str | Path) -> None:
        hook_path = Path(path)
        hook_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = hook_path.with_suffix(".tmp")
        tmp_path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, hook_path)

    @staticmethod
    def clear(path: str | Path) -> None:
        hook_path = Path(path)
        if hook_path.exists():
            hook_path.unlink()
