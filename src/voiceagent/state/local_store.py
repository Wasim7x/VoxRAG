"""SQLite backend (default). WAL mode; blocking calls run in a worker thread."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path

from voiceagent.state.base import StateStore, StoreError
from voiceagent.state.models import CallRecord, Turn, UserSummary

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    call_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, status TEXT NOT NULL,
    updated_at REAL NOT NULL, expires_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS calls_user ON calls(user_id);
CREATE TABLE IF NOT EXISTS turns (
    call_id TEXT NOT NULL, idx INTEGER NOT NULL, data TEXT NOT NULL, PRIMARY KEY (call_id, idx));
CREATE TABLE IF NOT EXISTS user_summaries (
    user_id TEXT NOT NULL, call_id TEXT NOT NULL, data TEXT NOT NULL,
    created_at REAL NOT NULL, expires_at REAL NOT NULL, PRIMARY KEY (user_id, call_id));
CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, heartbeat REAL NOT NULL);
"""


class LocalStore(StateStore):
    backend = "local"

    def __init__(self, path: str | Path, clock=time.time):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None, timeout=5)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)

    async def _run(self, fn, *args):
        def locked():
            with self._lock:
                return fn(*args)

        try:
            return await asyncio.to_thread(locked)
        except sqlite3.Error as e:
            raise StoreError(f"sqlite: {e}") from e

    async def ping(self) -> bool:
        await self._run(lambda: self._db.execute("SELECT 1").fetchone())
        return True

    # ------------------------------------------------------------------ calls
    def _save_call(self, rec: CallRecord, ttl_s: float) -> None:
        now = self.clock()
        db = self._db
        db.execute("BEGIN")
        try:
            db.execute(
                "INSERT INTO calls VALUES (?,?,?,?,?) ON CONFLICT(call_id) DO UPDATE SET "
                "status=excluded.status, updated_at=excluded.updated_at, expires_at=excluded.expires_at",
                (rec.call_id, rec.user_id, json.dumps(rec.status()), now, now + ttl_s),
            )
            db.execute("DELETE FROM turns WHERE call_id=?", (rec.call_id,))
            db.executemany(
                "INSERT INTO turns VALUES (?,?,?)",
                [
                    (rec.call_id, i, json.dumps(t.__dict__, ensure_ascii=False))
                    for i, t in enumerate(rec.turns)
                ],
            )
            db.execute("COMMIT")
        except Exception:
            db.execute("ROLLBACK")
            raise

    async def save_call(self, record: CallRecord, ttl_s: float) -> None:
        await self._run(self._save_call, record, ttl_s)

    def _load_call(self, call_id: str) -> CallRecord | None:
        row = self._db.execute(
            "SELECT status FROM calls WHERE call_id=? AND expires_at>?", (call_id, self.clock())
        ).fetchone()
        if not row:
            return None
        data = json.loads(row[0])
        turns = self._db.execute("SELECT data FROM turns WHERE call_id=? ORDER BY idx", (call_id,)).fetchall()
        data["turns"] = [json.loads(t[0]) for t in turns]
        rec = CallRecord.from_dict(data)
        rec.turns = [t if isinstance(t, Turn) else Turn(**t) for t in rec.turns]
        return rec

    async def load_call(self, call_id: str) -> CallRecord | None:
        return await self._run(self._load_call, call_id)

    async def delete_call(self, call_id: str) -> None:
        def fn():
            self._db.execute("DELETE FROM calls WHERE call_id=?", (call_id,))
            self._db.execute("DELETE FROM turns WHERE call_id=?", (call_id,))

        await self._run(fn)

    # ------------------------------------------------------------------ summaries
    def _add_summary(self, s: UserSummary, max_items: int, ttl_days: float) -> None:
        now = self.clock()
        self._db.execute(
            "INSERT OR REPLACE INTO user_summaries VALUES (?,?,?,?,?)",
            (
                s.user_id,
                s.call_id,
                json.dumps(s.to_dict(), ensure_ascii=False),
                s.created_at,
                now + ttl_days * 86400,
            ),
        )
        self._db.execute(
            "DELETE FROM user_summaries WHERE user_id=? AND call_id NOT IN (SELECT call_id FROM user_summaries "
            "WHERE user_id=? ORDER BY created_at DESC LIMIT ?)",
            (s.user_id, s.user_id, max_items),
        )

    async def add_summary(self, summary: UserSummary, max_items: int, ttl_days: float) -> None:
        await self._run(self._add_summary, summary, max_items, ttl_days)

    async def get_summaries(self, user_id: str, k: int) -> list[UserSummary]:
        def fn():
            rows = self._db.execute(
                "SELECT data FROM user_summaries WHERE user_id=? AND expires_at>? ORDER BY created_at DESC LIMIT ?",
                (user_id, self.clock(), k),
            ).fetchall()
            return [UserSummary.from_dict(json.loads(r[0])) for r in rows]

        return await self._run(fn)

    async def delete_user(self, user_id: str, keep_call_id: str | None = None) -> int:
        def fn():
            n = self._db.execute("DELETE FROM user_summaries WHERE user_id=?", (user_id,)).rowcount
            ids = [r[0] for r in self._db.execute("SELECT call_id FROM calls WHERE user_id=?", (user_id,))]
            for cid in ids:
                if cid != keep_call_id:
                    self._db.execute("DELETE FROM calls WHERE call_id=?", (cid,))
                    self._db.execute("DELETE FROM turns WHERE call_id=?", (cid,))
                    n += 1
            return n

        return await self._run(fn)

    # ------------------------------------------------------------------ sessions
    async def acquire_session(self, session_id: str, limit: int, stale_s: float) -> bool:
        def fn():
            now = self.clock()
            db = self._db
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("DELETE FROM sessions WHERE heartbeat<?", (now - stale_s,))
                count = db.execute(
                    "SELECT COUNT(*) FROM sessions WHERE session_id<>?", (session_id,)
                ).fetchone()[0]
                ok = count < limit
                if ok:
                    db.execute("INSERT OR REPLACE INTO sessions VALUES (?,?)", (session_id, now))
                db.execute("COMMIT")
                return ok
            except Exception:
                db.execute("ROLLBACK")
                raise

        return await self._run(fn)

    async def heartbeat(self, session_id: str) -> None:
        await self._run(
            lambda: self._db.execute(
                "UPDATE sessions SET heartbeat=? WHERE session_id=?", (self.clock(), session_id)
            )
        )

    async def release_session(self, session_id: str) -> None:
        await self._run(lambda: self._db.execute("DELETE FROM sessions WHERE session_id=?", (session_id,)))

    async def active_sessions(self, stale_s: float) -> int:
        return await self._run(
            lambda: self._db.execute(
                "SELECT COUNT(*) FROM sessions WHERE heartbeat>=?", (self.clock() - stale_s,)
            ).fetchone()[0]
        )

    async def cleanup(self) -> int:
        def fn():
            now = self.clock()
            expired = [
                r[0] for r in self._db.execute("SELECT call_id FROM calls WHERE expires_at<=?", (now,))
            ]
            for cid in expired:
                self._db.execute("DELETE FROM turns WHERE call_id=?", (cid,))
            n = self._db.execute("DELETE FROM calls WHERE expires_at<=?", (now,)).rowcount
            n += self._db.execute("DELETE FROM user_summaries WHERE expires_at<=?", (now,)).rowcount
            return n

        return await self._run(fn)

    async def close(self) -> None:
        with self._lock:
            self._db.close()
