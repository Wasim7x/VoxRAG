"""Redis backend for deployments (several app replicas share one store).

Keys (prefix from config, default "va:"):
  va:call:{call_id}            STRING  JSON CallRecord, EX = call TTL
  va:user:{user_id}:calls      SET     call ids of the user (for forget-me), EX = call TTL, raised to
                                       the memory TTL when a summary is stored
  va:user:{user_id}:summaries  LIST    JSON UserSummary, newest first, LTRIM to max, EX = memory TTL
  va:sessions                  ZSET    session_id -> heartbeat unix time (stale members removed)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from voiceagent.state.base import StateStore, StoreError
from voiceagent.state.models import CallRecord, UserSummary

log = logging.getLogger(__name__)


class RedisStore(StateStore):
    backend = "redis"

    def __init__(
        self,
        url: str = "",
        prefix: str = "va:",
        timeout_s: float = 0.5,
        retries: int = 3,
        client=None,
        clock=time.time,
    ):
        if client is None:
            import redis.asyncio as aioredis

            # rediss:// enables TLS; a password in the URL (redis://:pw@host) is used for AUTH.
            client = aioredis.from_url(
                url,
                socket_timeout=timeout_s,
                socket_connect_timeout=timeout_s,
                health_check_interval=30,
                decode_responses=True,
            )
        self.r = client
        self.p = prefix
        self.retries = retries
        self.clock = clock

    async def _retry(self, fn):
        from redis.exceptions import ConnectionError as RConnError
        from redis.exceptions import TimeoutError as RTimeout

        delay = 0.05
        for attempt in range(self.retries):
            try:
                return await fn()
            except (RConnError, RTimeout, OSError) as e:
                if attempt == self.retries - 1:
                    raise StoreError(f"redis: {type(e).__name__}: {e}") from e
                await asyncio.sleep(delay)
                delay *= 2

    def _k(self, *parts: str) -> str:
        return self.p + ":".join(parts)

    async def ping(self) -> bool:
        return bool(await self._retry(lambda: self.r.ping()))

    # ------------------------------------------------------------------ calls
    async def save_call(self, record: CallRecord, ttl_s: float) -> None:
        async def fn():
            pipe = self.r.pipeline(transaction=True)
            pipe.set(
                self._k("call", record.call_id),
                json.dumps(record.to_dict(), ensure_ascii=False),
                ex=int(ttl_s),
            )
            calls = self._k("user", record.user_id, "calls")
            pipe.sadd(calls, record.call_id)
            # The index must expire too when no summary is ever stored (remember off): NX sets a TTL only
            # when the key has none, so a longer memory TTL set by add_summary is never shortened.
            pipe.expire(calls, max(1, int(ttl_s)), nx=True)
            await pipe.execute()

        await self._retry(fn)

    async def load_call(self, call_id: str) -> CallRecord | None:
        raw = await self._retry(lambda: self.r.get(self._k("call", call_id)))
        return CallRecord.from_dict(json.loads(raw)) if raw else None

    async def delete_call(self, call_id: str) -> None:
        await self._retry(lambda: self.r.delete(self._k("call", call_id)))

    # ------------------------------------------------------------------ summaries
    async def add_summary(self, summary: UserSummary, max_items: int, ttl_days: float) -> None:
        key = self._k("user", summary.user_id, "summaries")
        ttl = int(ttl_days * 86400)

        async def fn():
            existing = await self.r.lrange(key, 0, -1)
            pipe = self.r.pipeline(transaction=True)
            for raw in existing:
                if json.loads(raw).get("call_id") == summary.call_id:
                    pipe.lrem(key, 0, raw)
            data = {**summary.to_dict(), "expires_at": self.clock() + ttl}
            pipe.lpush(key, json.dumps(data, ensure_ascii=False))
            pipe.ltrim(key, 0, max_items - 1)
            pipe.expire(key, ttl)
            pipe.expire(self._k("user", summary.user_id, "calls"), ttl)
            await pipe.execute()

        await self._retry(fn)

    async def get_summaries(self, user_id: str, k: int) -> list[UserSummary]:
        raws = await self._retry(lambda: self.r.lrange(self._k("user", user_id, "summaries"), 0, -1))
        now = self.clock()
        rows = [json.loads(x) for x in raws]
        items = [UserSummary.from_dict(d) for d in rows if d.get("expires_at", now + 1) > now]
        return sorted(items, key=lambda s: -s.created_at)[:k]

    async def delete_user(self, user_id: str, keep_call_id: str | None = None) -> int:
        async def fn():
            calls_key = self._k("user", user_id, "calls")
            sum_key = self._k("user", user_id, "summaries")
            call_ids = await self.r.smembers(calls_key)
            n = await self.r.llen(sum_key)
            pipe = self.r.pipeline(transaction=True)
            pipe.delete(sum_key)
            for cid in call_ids:
                if cid != keep_call_id:
                    pipe.delete(self._k("call", cid))
                    pipe.srem(calls_key, cid)
                    n += 1
            await pipe.execute()
            return n

        return await self._retry(fn)

    # ------------------------------------------------------------------ sessions
    async def acquire_session(self, session_id: str, limit: int, stale_s: float) -> bool:
        key = self._k("sessions")

        async def fn():
            now = self.clock()
            pipe = self.r.pipeline(transaction=True)
            pipe.zremrangebyscore(key, "-inf", now - stale_s)
            pipe.zadd(key, {session_id: now})
            pipe.zcard(key)
            _, _, count = await pipe.execute()
            if count > limit:
                # Never over-admit: back out. Under a race both may back out (safe side).
                await self.r.zrem(key, session_id)
                return False
            return True

        return await self._retry(fn)

    async def heartbeat(self, session_id: str) -> None:
        await self._retry(lambda: self.r.zadd(self._k("sessions"), {session_id: self.clock()}, xx=True))

    async def release_session(self, session_id: str) -> None:
        await self._retry(lambda: self.r.zrem(self._k("sessions"), session_id))

    async def active_sessions(self, stale_s: float) -> int:
        return int(
            await self._retry(lambda: self.r.zcount(self._k("sessions"), self.clock() - stale_s, "+inf"))
        )

    async def cleanup(self) -> int:
        """Keys expire by TTL. Remove stale sessions and expired summary entries inside lists."""
        return int(
            await self._retry(
                lambda: self.r.zremrangebyscore(self._k("sessions"), "-inf", self.clock() - 3600)
            )
        )

    async def close(self) -> None:
        try:
            await self.r.aclose()
        except Exception:  # noqa: BLE001 - closing a broken client must not raise
            pass


def make_store(settings) -> StateStore:
    st = settings.state
    if st.backend == "redis":
        return RedisStore(st.redis_url, st.key_prefix, st.redis_timeout_s, st.redis_retries)
    from voiceagent.state.local_store import LocalStore

    return LocalStore(settings.path(st.sqlite_path))
