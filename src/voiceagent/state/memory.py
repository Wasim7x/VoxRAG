"""Memory manager: loads past-call summaries at call start, saves call state in the background,
writes a short summary at call end. Never blocks the audio path; store failures degrade gracefully."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

from voiceagent.config import Settings
from voiceagent.guardrails.input_guard import InputGuard
from voiceagent.llm.prompts import SUMMARY_SYSTEM, build_summary_messages
from voiceagent.llm.router import LLMRouter
from voiceagent.pii import redact
from voiceagent.state.base import StateStore
from voiceagent.state.models import CallRecord, UserSummary

log = logging.getLogger(__name__)


class MemoryManager:
    def __init__(
        self, store: StateStore, settings: Settings, guard: InputGuard, router: LLMRouter | None = None
    ):
        self.store = store
        self.s = settings
        self.guard = guard
        self.router = router
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=settings.memory.save_queue_size)
        self.pending: dict[str, CallRecord] = {}
        self.degraded = False
        self.last_error = ""
        self.dropped = 0
        self.saves = 0
        self.save_ms: list[float] = []
        self._writer: asyncio.Task | None = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self._writer is None:
            self._writer = asyncio.create_task(self._write_loop(), name="state-writer")

    async def stop(self) -> None:
        await self.flush(timeout=5)
        if self._writer:
            self._writer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._writer
            self._writer = None

    def _fail(self, what: str, err: Exception) -> None:
        if not self.degraded:
            log.error("state store degraded (%s): %s", what, err)
        self.degraded = True
        self.last_error = f"{what}: {type(err).__name__}"

    def _ok(self) -> None:
        if self.degraded:
            log.info("state store recovered")
        self.degraded = False

    def status(self) -> dict:
        return {
            "backend": self.store.backend,
            "state": "degraded" if self.degraded else "ok",
            "last_error": self.last_error,
            "queue_depth": self.queue.qsize(),
            "dropped": self.dropped,
            "saves": self.saves,
        }

    # ------------------------------------------------------------------ call state (background)
    def save_async(self, record: CallRecord) -> None:
        """Non-blocking. Coalesces repeated saves of the same call; the writer stores the latest."""
        self.pending[record.call_id] = record
        try:
            self.queue.put_nowait(record.call_id)
        except asyncio.QueueFull:
            self.dropped += 1

    async def _write_loop(self) -> None:
        while True:
            call_id = await self.queue.get()
            try:
                record = self.pending.pop(call_id, None)
                if record is not None:
                    t0 = time.perf_counter()
                    await self.store.save_call(record, self.s.memory.call_ttl_s)
                    self.save_ms.append((time.perf_counter() - t0) * 1000)
                    self.save_ms = self.save_ms[-1000:]
                    self.saves += 1
                    self._ok()
            except Exception as e:  # noqa: BLE001 - store failures must never kill the writer
                self._fail("save_call", e)
            finally:
                self.queue.task_done()

    async def flush(self, timeout: float = 2.0) -> None:
        if self._writer is None:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.queue.join(), timeout)

    # ------------------------------------------------------------------ loading
    async def load_past(self, user_id: str, remember: bool = True) -> list[UserSummary]:
        mem = self.s.memory
        if not (mem.enabled and remember):
            return []
        try:
            out = await asyncio.wait_for(
                self.store.get_summaries(user_id, mem.load_last_k), mem.load_timeout_s
            )
            self._ok()
            return out
        except Exception as e:  # noqa: BLE001
            self._fail("get_summaries", e)
            return []

    async def load_call(self, call_id: str, user_id: str) -> CallRecord | None:
        """Resume: only the same user may resume a call, and only before the call TTL ends."""
        try:
            rec = await asyncio.wait_for(self.store.load_call(call_id), self.s.memory.load_timeout_s)
            self._ok()
        except Exception as e:  # noqa: BLE001
            self._fail("load_call", e)
            return None
        if rec is None or rec.user_id != user_id or rec.ended:
            return None
        return rec

    # ------------------------------------------------------------------ end of call
    def _transcript(self, record: CallRecord) -> str:
        lines = []
        for t in record.turns:
            if t.flagged:
                continue  # blocked or poisoning attempts never reach the summary
            who = "User" if t.role == "user" else "Agent"
            lines.append(f"{who}: {t.text[:300]}")
        return "\n".join(lines[-30:])

    def rule_summary(self, record: CallRecord) -> str:
        topics = list(dict.fromkeys(tp for t in record.turns if t.role == "assistant" for tp in t.topics))
        user_turns = [t for t in record.turns if t.role == "user" and not t.flagged]
        answered = sum(1 for t in record.turns if t.role == "assistant" and t.route == "answer")
        parts = [f"Topics asked: {', '.join(topics[:5])}." if topics else "No KB topics were answered."]
        parts.append(f"Answered {answered} of {len(user_turns)} caller turns.")
        if record.handoff_offered:
            parts.append(
                "A human handoff was offered" + (" and is still open." if record.handoff_open else ".")
            )
        return " ".join(parts)

    async def summarize(self, record: CallRecord) -> str:
        text = ""
        if self.router is not None:
            try:
                msgs = build_summary_messages(self._transcript(record))
                text = await asyncio.wait_for(self.router.complete(msgs, SUMMARY_SYSTEM, max_tokens=120), 15)
            except Exception as e:  # noqa: BLE001
                log.warning("LLM summary failed, using rule-based summary: %s", e)
                text = ""
        text = redact(" ".join(text.split()))[:400]
        # Memory is untrusted: the summary passes the input guard before it is stored.
        if not text or self.guard.check(text).flagged or text.startswith(("NO_ANSWER", "OUT_OF_SCOPE")):
            text = self.rule_summary(record)
        return text

    async def finish_call(self, record: CallRecord) -> UserSummary | None:
        mem = self.s.memory
        self.save_async(record)
        if not (mem.enabled and record.remember):
            return None
        if not any(t.role == "user" and not t.flagged for t in record.turns):
            return None
        topics = list(dict.fromkeys(tp for t in record.turns if t.role == "assistant" for tp in t.topics))
        summary = UserSummary(
            user_id=record.user_id,
            call_id=record.call_id,
            text=await self.summarize(record),
            language=record.language,
            topics=topics[:8],
            handoff_open=record.handoff_open,
        )
        try:
            await self.store.add_summary(summary, mem.max_summaries_per_user, mem.ttl_days)
            self._ok()
        except Exception as e:  # noqa: BLE001
            self._fail("add_summary", e)
            return None
        return summary

    async def forget(self, user_id: str, keep_call_id: str | None = None) -> int:
        try:
            n = await self.store.delete_user(user_id, keep_call_id)
            self._ok()
            return n
        except Exception as e:  # noqa: BLE001
            self._fail("delete_user", e)
            raise
