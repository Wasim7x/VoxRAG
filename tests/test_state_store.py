"""StateStore contract: the same tests run on SQLite, fakeredis and (CI / REDIS_URL) a real Redis."""

from __future__ import annotations

import asyncio
import os
import time
import uuid

import pytest

from voiceagent.state.local_store import LocalStore
from voiceagent.state.models import CallRecord, Turn, UserSummary
from voiceagent.state.redis_store import RedisStore

BACKENDS = ["local", "fakeredis", pytest.param("redis", marks=pytest.mark.redis)]


@pytest.fixture(params=BACKENDS)
async def store(request, tmp_path):
    if request.param == "local":
        s = LocalStore(tmp_path / "state.db")
    elif request.param == "fakeredis":
        import fakeredis

        s = RedisStore(
            client=fakeredis.FakeAsyncRedis(decode_responses=True), prefix=f"t{uuid.uuid4().hex[:6]}:"
        )
    else:
        url = os.environ.get("REDIS_URL", "redis://localhost:6379/15")
        s = RedisStore(url, prefix=f"test{uuid.uuid4().hex[:6]}:")
        try:
            await s.ping()
        except Exception:
            pytest.skip("no Redis server reachable at REDIS_URL")
    yield s
    await s.close()


def make_call(call_id="c1", user="u1", n=3) -> CallRecord:
    rec = CallRecord(call_id=call_id, user_id=user, language="hinglish", flagged_turns=1)
    for i in range(n):
        rec.turns.append(Turn("user", f"question {i}", route="answer", topics=["Roaming"]))
        rec.turns.append(Turn("assistant", f"answer {i}", route="answer", citations=[f"doc#{i:02d}"]))
    return rec


async def test_call_roundtrip(store):
    rec = make_call()
    await store.save_call(rec, ttl_s=60)
    got = await store.load_call("c1")
    assert got is not None
    assert got.user_id == "u1" and got.language == "hinglish" and got.flagged_turns == 1
    assert [t.text for t in got.turns] == [t.text for t in rec.turns]
    assert got.turns[1].citations == ["doc#00"]
    assert await store.load_call("missing") is None


async def test_save_overwrites_and_truncated_history_is_kept(store):
    rec = make_call(n=2)
    await store.save_call(rec, 60)
    rec.turns[-1].text = "answer 1 cut..."
    rec.turns[-1].interrupted = True
    await store.save_call(rec, 60)
    got = await store.load_call("c1")
    assert got.turns[-1].text == "answer 1 cut..." and got.turns[-1].interrupted


async def test_summaries_newest_first_capped_and_replaced(store):
    for i in range(5):
        await store.add_summary(
            UserSummary("u1", f"call{i}", f"summary {i}", created_at=time.time() + i), 3, 30
        )
    got = await store.get_summaries("u1", 10)
    assert [s.call_id for s in got] == ["call4", "call3", "call2"]
    await store.add_summary(UserSummary("u1", "call4", "updated", created_at=time.time() + 10), 3, 30)
    got = await store.get_summaries("u1", 10)
    assert got[0].text == "updated" and len(got) == 3
    assert await store.get_summaries("other", 3) == []


async def test_ttl_and_retention(store):
    await store.save_call(make_call("short"), ttl_s=1)
    await store.add_summary(UserSummary("u2", "x", "old"), 5, ttl_days=1 / 86400)
    await asyncio.sleep(1.3)
    await store.cleanup()
    assert await store.load_call("short") is None
    assert await store.get_summaries("u2", 5) == []


async def test_forget_me_keeps_current_call(store):
    await store.save_call(make_call("old", "u3"), 60)
    await store.save_call(make_call("current", "u3"), 60)
    await store.add_summary(UserSummary("u3", "old", "s"), 5, 30)
    removed = await store.delete_user("u3", keep_call_id="current")
    assert removed >= 2
    assert await store.get_summaries("u3", 5) == []
    assert await store.load_call("old") is None
    assert await store.load_call("current") is not None


async def test_session_limit_and_release(store):
    assert await store.acquire_session("s1", limit=2, stale_s=30)
    assert await store.acquire_session("s2", limit=2, stale_s=30)
    assert not await store.acquire_session("s3", limit=2, stale_s=30)
    assert await store.active_sessions(30) == 2
    await store.release_session("s1")
    assert await store.acquire_session("s3", limit=2, stale_s=30)


async def test_stale_sessions_do_not_count(store):
    assert await store.acquire_session("crashed", limit=1, stale_s=1)
    await asyncio.sleep(1.2)
    assert await store.acquire_session("fresh", limit=1, stale_s=1), "a crashed instance must not hold a slot"
    await store.heartbeat("fresh")
    assert await store.active_sessions(1) == 1


async def test_redis_user_call_index_expires_without_summaries(store):
    """remember=off: only call records are written; the per-user call index must not live forever."""
    if not isinstance(store, RedisStore):
        pytest.skip("Redis key layout")
    await store.save_call(make_call("c-noremember", "u-noremember"), ttl_s=60)
    key = store._k("user", "u-noremember", "calls")
    ttl = await store.r.ttl(key)
    assert 0 < ttl <= 60
    # a stored summary raises it to the memory TTL, and a later short call TTL does not lower it again
    await store.add_summary(
        UserSummary("u-noremember", "c-noremember", "topics: roaming", language="en"), 5, ttl_days=1
    )
    assert await store.r.ttl(key) > 3600
    await store.save_call(make_call("c-later", "u-noremember"), ttl_s=60)
    assert await store.r.ttl(key) > 3600
