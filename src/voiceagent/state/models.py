"""Call state and user memory records. All text stored here is already PII-redacted."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    text: str
    ts: float = field(default_factory=time.time)
    route: str = ""
    interrupted: bool = False
    citations: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)  # KB doc titles used for this answer
    flagged: bool = False


@dataclass
class CallRecord:
    call_id: str
    user_id: str
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    turns: list[Turn] = field(default_factory=list)
    rolling_summary: str = ""
    summarized_upto: int = 0
    flagged_turns: int = 0
    reask_count: int = 0
    handoff_offered: bool = False
    handoff_open: bool = False
    language: str = "en"
    remember: bool = True
    ended: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> CallRecord:
        data = dict(data)
        data["turns"] = [Turn(**t) for t in data.get("turns", [])]
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def status(self) -> dict:
        """Small view without turns (stored as the call row in SQLite)."""
        d = self.to_dict()
        d.pop("turns")
        return d


@dataclass
class UserSummary:
    user_id: str
    call_id: str
    text: str
    created_at: float = field(default_factory=time.time)
    language: str = "en"
    topics: list[str] = field(default_factory=list)
    handoff_open: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> UserSummary:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
