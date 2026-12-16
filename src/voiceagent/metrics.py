"""Prometheus metrics, per-turn / per-call JSONL logs (PII-redacted) and an event-loop lag probe."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from voiceagent.pii import redact_obj

LAT_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0)
STAGE_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4)


class Metrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.sessions_active = Gauge("va_sessions_active", "Active call sessions", registry=r)
        self.sessions_total = Counter("va_sessions_total", "Call sessions started", registry=r)
        self.busy_total = Counter("va_busy_rejections_total", "Sessions rejected with busy", registry=r)
        self.turns = Counter("va_turns_total", "Turns by route", ["route"], registry=r)
        self.v2v = Histogram(
            "va_voice_to_voice_seconds", "Endpoint to first audio sent", buckets=LAT_BUCKETS, registry=r
        )
        self.stage = Histogram(
            "va_stage_seconds", "Per-stage time from endpoint", ["stage"], buckets=STAGE_BUCKETS, registry=r
        )
        self.barge_in = Counter("va_barge_in_total", "Barge-in events", registry=r)
        self.barge_in_stop = Histogram(
            "va_barge_in_stop_seconds", "Speech onset to audio stop", buckets=LAT_BUCKETS, registry=r
        )
        self.fallbacks = Counter("va_llm_fallbacks_total", "LLM provider fallbacks", ["provider"], registry=r)
        self.guard_hits = Counter("va_guard_hits_total", "Guard hits by layer", ["layer"], registry=r)
        self.asr_queue_wait = Histogram(
            "va_asr_queue_wait_seconds", "Wait for an ASR worker", buckets=STAGE_BUCKETS, registry=r
        )
        self.asr_conf = Histogram(
            "va_asr_avg_logprob",
            "ASR avg log-probability",
            buckets=(-3, -2, -1.5, -1, -0.7, -0.5, -0.3, -0.1, 0),
            registry=r,
        )
        self.reasks = Counter("va_asr_reasks_total", "Re-ask prompts for unclear audio", registry=r)
        self.state_queue = Gauge("va_state_save_queue_depth", "Pending state writes", registry=r)
        self.state_degraded = Gauge("va_state_degraded", "1 when the state store is failing", registry=r)
        self.memory_load = Histogram(
            "va_memory_load_seconds", "Previous-call memory load", buckets=STAGE_BUCKETS, registry=r
        )
        self.loop_lag = Gauge("va_event_loop_lag_seconds", "Last measured event-loop lag", registry=r)
        self.errors = Counter("va_errors_total", "Errors by kind", ["kind"], registry=r)

    def render(self) -> bytes:
        return generate_latest(self.registry)


class JsonlLog:
    """Append-only JSONL file; every record passes PII redaction first. Thread-safe, never raises."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        if not self.path:
            return
        line = json.dumps(redact_obj(record), ensure_ascii=False, default=str)
        try:
            with self._lock, self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


class LoopLagProbe:
    """Measures how late a periodic sleep wakes up (event-loop lag)."""

    def __init__(self, metrics: Metrics, interval_s: float = 0.25):
        self.metrics = metrics
        self.interval_s = interval_s
        self.samples: list[float] = []
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="loop-lag")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(self.interval_s)
            lag = max(0.0, time.perf_counter() - t0 - self.interval_s)
            self.metrics.loop_lag.set(lag)
            self.samples.append(lag)
            if len(self.samples) > 10000:
                self.samples = self.samples[-5000:]
