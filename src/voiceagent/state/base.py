"""StateStore interface. Two backends (SQLite, Redis) share one contract test file."""

from __future__ import annotations

from abc import ABC, abstractmethod

from voiceagent.state.models import CallRecord, UserSummary


class StoreError(Exception):
    """Raised when the backing store fails after retries."""


class StateStore(ABC):
    backend: str = "base"

    @abstractmethod
    async def ping(self) -> bool: ...

    # --- calls (present conversation, used for resume)
    @abstractmethod
    async def save_call(self, record: CallRecord, ttl_s: float) -> None: ...

    @abstractmethod
    async def load_call(self, call_id: str) -> CallRecord | None: ...

    @abstractmethod
    async def delete_call(self, call_id: str) -> None: ...

    # --- user summaries (previous conversations)
    @abstractmethod
    async def add_summary(self, summary: UserSummary, max_items: int, ttl_days: float) -> None:
        """Insert or replace the summary for (user_id, call_id); keep only the newest max_items."""

    @abstractmethod
    async def get_summaries(self, user_id: str, k: int) -> list[UserSummary]:
        """Newest first, expired entries excluded."""

    @abstractmethod
    async def delete_user(self, user_id: str, keep_call_id: str | None = None) -> int:
        """Forget-me: remove summaries and stored calls of a user. Returns the number of items removed."""

    # --- global session count (max_sessions across replicas)
    @abstractmethod
    async def acquire_session(self, session_id: str, limit: int, stale_s: float) -> bool: ...

    @abstractmethod
    async def heartbeat(self, session_id: str) -> None: ...

    @abstractmethod
    async def release_session(self, session_id: str) -> None: ...

    @abstractmethod
    async def active_sessions(self, stale_s: float) -> int: ...

    @abstractmethod
    async def cleanup(self) -> int:
        """Retention: remove expired rows. Returns rows removed."""

    async def close(self) -> None:  # noqa: B027 - optional hook
        pass
