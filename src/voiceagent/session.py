"""One phone call: audio in -> VAD/endpointing -> ASR -> agent turn -> TTS -> paced audio out.

The session owns a small set of asyncio tasks (receiver, sender, silence watchdog, heartbeat, and the
current turn). Barge-in cancels the current turn (LLM stream and TTS), tells the client to flush its
playback queue, and keeps only the text that was actually played in the call history.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass, field

import numpy as np

from voiceagent.agent import Agent, CallContext, TurnEvent, TurnResult
from voiceagent.asr.base import ASR, ASRResult
from voiceagent.audio.endpointing import BargeInDetector, Endpointer, EndpointEvent
from voiceagent.audio.vad import VAD, pcm16_to_float
from voiceagent.config import Settings
from voiceagent.metrics import JsonlLog, Metrics
from voiceagent.pii import redact
from voiceagent.state.memory import MemoryManager
from voiceagent.state.models import CallRecord
from voiceagent.state_machine import CallState, StateMachine
from voiceagent.text import detect_style
from voiceagent.transport.base import Transport
from voiceagent.tts.base import TTS

log = logging.getLogger("voiceagent.session")
USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
STAGES = (
    "asr_final",
    "input_guard_done",
    "retrieval_done",
    "llm_first_token",
    "first_sentence_ready",
    "output_guard_done",
    "tts_first_chunk",
    "first_audio_sent",
)


@dataclass
class Services:
    """Everything shared by all calls: models load once at startup."""

    settings: Settings
    agent: Agent
    asr: ASR
    tts: TTS
    vad_factory: Callable[[], VAD]
    memory: MemoryManager
    metrics: Metrics
    asr_pool: Executor
    tts_pool: Executor
    fixed_audio: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    turn_log: JsonlLog = field(default_factory=lambda: JsonlLog(None))
    call_log: JsonlLog = field(default_factory=lambda: JsonlLog(None))
    sessions: dict[str, CallSession] = field(default_factory=dict)
    background: set[asyncio.Task] = field(default_factory=set)
    asr_waits: list[float] = field(default_factory=list)

    def spawn(self, coro, name: str) -> asyncio.Task:
        task = asyncio.create_task(coro, name=name)
        self.background.add(task)
        task.add_done_callback(self.background.discard)
        return task


async def build_fixed_audio(tts: TTS, replies: dict[str, dict[str, str]], executor: Executor | None) -> dict:
    """Pre-synthesise every fixed reply (both language styles) once at startup."""
    loop = asyncio.get_running_loop()
    out = {}
    for key, by_lang in replies.items():
        for lang, text in by_lang.items():
            out[(key, lang)] = await loop.run_in_executor(executor, tts.synthesize_all, text, lang)
    return out


@dataclass
class Spoken:
    """Audio timeline of one agent turn, used to find what was actually heard on barge-in."""

    parts: list[tuple[str, float, float]] = field(default_factory=list)  # (text, start_s, duration_s)
    total_s: float = 0.0
    play_start: float | None = None

    def add(self, text: str, duration_s: float) -> None:
        self.parts.append((text, self.total_s, duration_s))
        self.total_s += duration_s

    def played_s(self, now: float) -> float:
        return 0.0 if self.play_start is None else min(self.total_s, now - self.play_start)

    def heard_text(self, now: float) -> str:
        played = self.played_s(now)
        out = []
        for text, start, dur in self.parts:
            if played >= start + dur:
                out.append(text)
            elif played > start and dur > 0:
                words = text.split()
                n = int(len(words) * (played - start) / dur)
                if n:
                    out.append(" ".join(words[:n]) + " ...")
                break
            else:
                break
        return " ".join(out)


class CallSession:
    def __init__(self, svc: Services, transport: Transport):
        self.svc = svc
        self.s = svc.settings
        self.t = transport
        self.session_id = uuid.uuid4().hex
        self.sm = StateMachine(on_change=self._on_state)
        e = self.s.endpointing
        self.vad = svc.vad_factory()
        self.endpointer = Endpointer(
            self.vad, self.s.vad.threshold, self.s.vad.neg_threshold, e.hangover_ms, e.min_speech_ms,
            e.max_utterance_s, e.preroll_ms,
        )  # fmt: skip
        self.barge = BargeInDetector(self.s.barge_in.threshold, self.s.barge_in.min_speech_ms)
        self.out: asyncio.Queue = asyncio.Queue()
        # Bounded inbound audio queue between the socket reader and VAD/endpointing. When processing falls
        # behind, the oldest frame is dropped (and counted) instead of letting latency grow without bound.
        self.inq: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=self.s.server.inbound_queue_frames)
        self.dropped_frames = 0
        self.ctx: CallContext | None = None
        self.user_id = ""
        self.seq = 0
        self.turn_id = 0
        self.turn_task: asyncio.Task | None = None
        self.partial_task: asyncio.Task | None = None
        self.tasks: set[asyncio.Task] = set()
        self.dead_turns: set[int] = set()
        self.hints: list[str] = []  # scripted transcripts for MockASR (tests, load test)
        self.asr_language: str | None = None  # detected on the first clear turn, then reused
        self.speech_started_while_speaking = False
        self.pending_prefix = ""  # transcript of a turn cut off before any audio was played
        self.pending_audio: np.ndarray | None = None  # same, when it was cut off before ASR finished
        self.last_activity = time.monotonic()
        self.silence_stage = 0
        self.reasks = 0
        self.barge_ins: list[dict] = []
        self.turns_done = 0
        self.closed = asyncio.Event()
        self.end_reason = ""
        self.acquired = False
        self.started = time.time()

    # ------------------------------------------------------------------ outbound
    def _on_state(self, old: CallState, new: CallState) -> None:
        self.out.put_nowait(("json", {"type": "state", "state": new.value}, None))

    def send(self, message: dict) -> None:
        self.out.put_nowait(("json", message, None))

    async def _sender(self) -> None:
        while True:
            kind, payload, meta = await self.out.get()
            if kind == "json":
                await self.t.send_json(payload)
            elif kind == "audio":
                turn_id, sr, on_sent = meta
                if turn_id in self.dead_turns:
                    continue
                self.seq += 1
                await self.t.send_audio(self.seq, sr, payload)
                if on_sent:
                    on_sent()
            elif kind == "close":
                return

    # ------------------------------------------------------------------ lifecycle
    async def run(self) -> None:
        sender = asyncio.create_task(self._sender(), name=f"send-{self.session_id[:6]}")
        try:
            if not await self._handshake():
                return
            self._spawn(self._receiver(), "recv")
            self._spawn(self._audio_worker(), "audio")
            self._spawn(self._silence_watchdog(), "silence")
            self._spawn(self._heartbeat(), "heartbeat")
            await self.closed.wait()
        finally:
            await self._shutdown()
            self.out.put_nowait(("close", None, None))
            with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
                await asyncio.wait_for(sender, 2.0)
            if not sender.done():
                sender.cancel()
            await self.t.close()

    def _spawn(self, coro, name: str) -> asyncio.Task:
        task = asyncio.create_task(coro, name=f"{name}-{self.session_id[:6]}")
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def _handshake(self) -> bool:
        try:
            first = await asyncio.wait_for(self.t.receive(), 10)
        except TimeoutError:
            self.send({"type": "error", "code": "hello_timeout"})
            return False
        msg = first.message or {}
        if first.closed or msg.get("type") != "hello":
            self.send({"type": "error", "code": "expected_hello"})
            return False
        user_id = str(msg.get("user_id", ""))
        if not USER_ID_RE.match(user_id):
            self.send({"type": "error", "code": "bad_user_id"})
            return False
        self.user_id = user_id
        if not await self._acquire():
            lang = "hinglish" if msg.get("lang") == "hinglish" else "en"
            text = self.svc.agent.reply_text("busy", lang)
            self.svc.metrics.busy_total.inc()
            self.send({"type": "notice", "kind": "busy", "text": text})
            await self._play_fixed("busy", lang, self.turn_id)
            await asyncio.sleep(0.05)
            return False
        self.svc.metrics.sessions_total.inc()
        self.svc.metrics.sessions_active.inc()
        mem = self.svc.memory
        remember = bool(msg.get("remember", True))
        t0 = time.perf_counter()
        record, resumed = None, False
        if msg.get("call_id"):
            record = await mem.load_call(str(msg["call_id"]), user_id)
            resumed = record is not None
        if record is None:
            record = CallRecord(call_id=uuid.uuid4().hex, user_id=user_id, remember=remember)
        record.remember = remember
        past = await mem.load_past(user_id, remember)
        self.svc.metrics.memory_load.observe(time.perf_counter() - t0)
        self.ctx = CallContext(record, past)
        router = self.svc.agent.router.status()
        self.send(
            {
                "type": "hello",
                "call_id": record.call_id,
                "resumed": resumed,
                "remember": remember,
                "memory": {"enabled": self.s.memory.enabled, "previous_calls": len(past), **mem.status()},
                "provider": router["effective"],
                "sample_rate_in": self.s.audio.sample_rate,
                "sample_rate_out": self.svc.tts.sample_rate,
            }
        )
        self.sm.to(CallState.LISTENING)
        if not resumed:
            self._start_turn_task(self._speak_fixed_turn("greeting", "en"))
        self.last_activity = time.monotonic()
        return True

    async def _acquire(self) -> bool:
        limit = self.s.server.max_sessions
        if len(self.svc.sessions) >= limit:
            return False
        try:
            ok = await asyncio.wait_for(
                self.svc.memory.store.acquire_session(self.session_id, limit, self.s.server.session_stale_s),
                1.0,
            )
        except Exception as e:  # noqa: BLE001 - store down: fall back to the local count only
            log.warning("session store unavailable, using local session count: %s", e)
            ok = True
        if ok:
            self.svc.sessions[self.session_id] = self
            self.acquired = True
        return ok

    async def _heartbeat(self) -> None:
        while True:
            await asyncio.sleep(max(1.0, self.s.server.session_stale_s / 3))
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.svc.memory.store.heartbeat(self.session_id), 1.0)

    def end(self, reason: str) -> None:
        if not self.end_reason:
            self.end_reason = reason
        self.closed.set()

    async def _shutdown(self) -> None:
        for task in list(self.tasks) + [t for t in (self.turn_task, self.partial_task) if t]:
            task.cancel()
        for task in list(self.tasks) + [t for t in (self.turn_task, self.partial_task) if t]:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if not self.sm.ended and self.sm.state != CallState.IDLE:
            self.sm.to(CallState.ENDED)
        if self.acquired:
            self.svc.sessions.pop(self.session_id, None)
            self.svc.metrics.sessions_active.dec()
            self.svc.spawn(self._release(), "release")
        if self.ctx is not None:
            # The end-of-call summary uses the LLM; it runs in the background and never blocks audio.
            self.svc.spawn(self._finish(), "finish-call")

    async def _release(self) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.svc.memory.store.release_session(self.session_id), 2.0)

    async def _finish(self) -> None:
        rec = self.ctx.record
        ended = self.end_reason not in ("disconnect", "")
        rec.ended = ended
        try:
            if ended:
                await self.svc.memory.finish_call(rec)
            else:
                # A dropped connection may resume with the same call_id within the call TTL.
                self.svc.memory.save_async(rec)
        except Exception as e:  # noqa: BLE001
            log.warning("finish_call failed: %s", e)
        self.svc.call_log.write(
            {
                "call_id": rec.call_id,
                "user_id": rec.user_id,
                "started": self.started,
                "duration_s": round(time.time() - self.started, 2),
                "turns": self.turns_done,
                "end_reason": self.end_reason or "disconnect",
                "barge_ins": self.barge_ins,
                "dropped_inbound_frames": self.dropped_frames,
                "flagged_turns": rec.flagged_turns,
                "handoff_offered": rec.handoff_offered,
                "language": rec.language,
                "state_backend": self.svc.memory.status(),
            }
        )

    # ------------------------------------------------------------------ inbound
    async def _receiver(self) -> None:
        while True:
            inc = await self.t.receive()
            if inc.closed:
                self.end("disconnect")
                return
            if inc.audio is not None:
                if len(inc.audio) % 2:
                    continue
                if self.inq.full():
                    self.inq.get_nowait()
                    self.dropped_frames += 1
                    self.svc.metrics.errors.labels("inbound_frame_dropped").inc()
                self.inq.put_nowait(pcm16_to_float(inc.audio))
            elif inc.message is not None:
                await self._on_message(inc.message)

    async def _on_message(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "text":
            text = str(msg.get("text", ""))[: self.s.guardrails.max_utterance_chars]
            if text.strip():
                self.last_activity, self.silence_stage = time.monotonic(), 0
                self._interrupt_if_busy(onset_wall=None)
                self._start_turn_task(self._turn(text=text, t_end=time.perf_counter()))
        elif kind == "mock_transcript":
            self.hints.append(str(msg.get("text", "")))
        elif kind == "remember":
            self.ctx.record.remember = bool(msg.get("value", True))
            self.send({"type": "notice", "kind": "remember", "value": self.ctx.record.remember})
        elif kind == "forget":
            await self._forget()
        elif kind in ("end", "hangup"):
            self.end("client_hangup")
        elif kind == "ping":
            self.send({"type": "pong", "t": msg.get("t")})

    async def _audio_worker(self) -> None:
        while True:
            samples = await self.inq.get()
            self._on_audio(samples)

    def _on_audio(self, samples: np.ndarray) -> None:
        for ev in self.endpointer.push(samples, on_window=self._on_window):
            self._on_endpoint(ev)

    def _on_window(self, prob: float, t: float) -> None:
        if self.sm.state in (CallState.SPEAKING, CallState.THINKING) and self.s.barge_in.enabled:
            onset = self.barge.push(prob, t)
            if onset is not None:
                lag = self.endpointer.now - onset
                self._interrupt_if_busy(onset_wall=time.perf_counter() - lag)
        else:
            self.barge.reset()

    def _busy(self) -> bool:
        """A turn is running and was not interrupted."""
        return (
            self.turn_task is not None and not self.turn_task.done() and self.turn_id not in self.dead_turns
        )

    def _on_endpoint(self, ev: EndpointEvent) -> None:
        if ev.kind == "start":
            self.last_activity, self.silence_stage = time.monotonic(), 0
            busy = self._busy()
            self.speech_started_while_speaking = busy
            if not busy and self.s.asr.partials:
                self.partial_task = self._spawn(self._partials(), "partials")
            return
        # end of utterance
        if self.partial_task:
            self.partial_task.cancel()
        self.last_activity = time.monotonic()
        if self._busy() or self.speech_started_while_speaking:
            # Speech that overlapped agent audio without triggering barge-in: treated as echo or noise.
            log.debug("utterance ignored while speaking")
            self.speech_started_while_speaking = False
            return
        hangover_s = ev.t - ev.speech_end
        t_end = time.perf_counter()
        self._start_turn_task(self._turn(audio=ev.audio, t_end=t_end, hangover_s=hangover_s))

    async def _partials(self) -> None:
        loop = asyncio.get_running_loop()
        interval = self.s.asr.partial_interval_ms / 1000
        last = ""
        while self.endpointer.in_speech:
            await asyncio.sleep(interval)
            audio = self.endpointer.utterance_audio()
            if len(audio) < 8000:
                continue
            hint = self.hints[0] if self.hints else None
            res = await loop.run_in_executor(
                self.svc.asr_pool, self.svc.asr.transcribe, audio, True, hint, self.asr_language
            )
            if res.text and res.text != last and self.endpointer.in_speech:
                last = res.text
                self.send({"type": "partial_transcript", "text": redact(res.text)})

    # ------------------------------------------------------------------ barge-in
    def _interrupt_if_busy(self, onset_wall: float | None) -> None:
        task = self.turn_task
        if task is None or task.done():
            return
        self.dead_turns.add(self.turn_id)
        task.cancel()
        msg = {"type": "interrupt", "turn": self.turn_id}
        if onset_wall is not None:
            stop_s = time.perf_counter() - onset_wall
            msg["server_stop_ms"] = round(stop_s * 1000, 1)
        self.send(msg)
        if onset_wall is not None:
            self.svc.metrics.barge_in.inc()
            self.svc.metrics.barge_in_stop.observe(stop_s)
            self.barge_ins.append({"turn": self.turn_id, "server_stop_ms": round(stop_s * 1000, 1)})
        self.barge.reset()
        # This utterance started during agent speech but did trigger barge-in: process it normally.
        self.speech_started_while_speaking = False

    # ------------------------------------------------------------------ turns
    def _start_turn_task(self, coro) -> None:
        self.turn_id += 1
        self.turn_task = asyncio.create_task(coro, name=f"turn{self.turn_id}-{self.session_id[:6]}")

    async def _speak_fixed_turn(self, key: str, lang: str) -> None:
        turn_id = self.turn_id
        try:
            text = self.svc.agent.reply_text(key, lang)
            self.send({"type": "agent_text", "text": text, "fixed": key, "turn": turn_id})
            self.sm.to(CallState.SPEAKING)
            spoken = Spoken()
            await self._play_fixed(key, lang, turn_id, spoken)
            await self._wait_played(spoken)
        finally:
            if not self.sm.ended and self.turn_task is asyncio.current_task():
                self.sm.to(CallState.LISTENING)
                self.last_activity = time.monotonic()

    async def _play_fixed(self, key: str, lang: str, turn_id: int, spoken: Spoken | None = None) -> None:
        audio = self.svc.fixed_audio.get((key, lang))
        if audio is None:
            audio = self.svc.fixed_audio.get((key, "en"))
        if audio is None:
            return
        text = self.svc.agent.reply_text(key, lang)
        await self._play(audio, self.svc.tts.sample_rate, turn_id, spoken, text)

    async def _play(
        self, pcm: np.ndarray, sr: int, turn_id: int, spoken: Spoken | None, text: str, on_first=None
    ) -> None:
        """Queue audio in chunk_ms pieces, paced to stay at most lead_ms ahead of real-time playback."""
        step = max(1, int(sr * self.s.tts.chunk_ms / 1000))
        lead = self.s.tts.lead_ms / 1000
        spoken = spoken or Spoken()
        spoken.add(text, len(pcm) / sr)
        first = True
        for i in range(0, len(pcm), step):
            piece = pcm[i : i + step]
            if spoken.play_start is None:
                spoken.play_start = time.perf_counter()
            ahead = spoken.parts[-1][1] + i / sr - spoken.played_s(time.perf_counter())
            if ahead > lead:
                await asyncio.sleep(ahead - lead)
            cb = on_first if first else None
            first = False
            self.out.put_nowait(("audio", piece.astype(np.int16).tobytes(), (turn_id, sr, cb)))

    async def _wait_played(self, spoken: Spoken) -> None:
        remaining = spoken.total_s - spoken.played_s(time.perf_counter())
        if remaining > 0:
            await asyncio.sleep(remaining)

    async def _transcribe(self, audio: np.ndarray) -> tuple[ASRResult, float]:
        loop = asyncio.get_running_loop()
        submitted = time.perf_counter()
        started: list[float] = []
        hint = self.hints.pop(0) if self.hints else None

        lang = self.asr_language
        cfg = self.s.asr

        def job() -> ASRResult:
            started.append(time.perf_counter())
            res = self.svc.asr.transcribe(audio, False, hint, lang)
            if lang is not None and res.low_confidence(cfg.min_avg_logprob, cfg.max_no_speech_prob):
                # maybe the caller switched language: decode again with detection
                res = self.svc.asr.transcribe(audio, False, hint, None)
            return res

        res = await loop.run_in_executor(self.svc.asr_pool, job)
        if cfg.sticky_language and not res.low_confidence(cfg.min_avg_logprob, cfg.max_no_speech_prob):
            self.asr_language = res.language
        wait = (started[0] - submitted) if started else 0.0
        self.svc.metrics.asr_queue_wait.observe(wait)
        self.svc.asr_waits.append(wait)
        return res, wait

    async def _turn(
        self,
        audio: np.ndarray | None = None,
        text: str | None = None,
        t_end: float = 0.0,
        hangover_s: float = 0.0,
    ) -> None:
        turn_id = self.turn_id
        res = TurnResult(t0=t_end or time.perf_counter())
        spoken = Spoken()
        heard_complete = False
        asr: ASRResult | None = None
        asr_wait = 0.0
        user_text = ""
        record = {
            "turn": turn_id,
            "input": "audio" if audio is not None else "text",
            "hangover_ms": hangover_s * 1000,
        }
        self.sm.to(CallState.THINKING)
        if audio is not None and self.pending_audio is not None:
            # the previous utterance was cut off by this one before it was transcribed: decode both together
            cap = int(self.s.endpointing.max_utterance_s * 16000)
            audio = np.concatenate([self.pending_audio, audio])[-cap:]
        self.pending_audio = None
        try:
            if audio is not None:
                asr, asr_wait = await self._transcribe(audio)
                res.mark("asr_final")
                self.svc.metrics.asr_conf.observe(asr.avg_logprob)
                if asr.low_confidence(self.s.asr.min_avg_logprob, self.s.asr.max_no_speech_prob):
                    await self._reask(res, turn_id, spoken)
                    heard_complete = True
                    return
                self.reasks = 0
                user_text = asr.text
            else:
                user_text = text or ""
            if self.pending_prefix:
                user_text = f"{self.pending_prefix} {user_text}".strip()
                self.pending_prefix = ""
            self.send({"type": "final_transcript", "text": redact(user_text), "turn": turn_id,
                       "confidence": None if asr is None else round(asr.avg_logprob, 3)})  # fmt: skip
            await self._run_agent(user_text, res, turn_id, spoken)
            await self._wait_played(spoken)
            heard_complete = True
        except asyncio.CancelledError:
            if spoken.play_start is None and not res.sentences:
                # Cut off before any audio (usually the caller paused mid-sentence and went on): keep the
                # words, or the audio if ASR had not finished, so the next utterance continues them.
                if user_text:
                    self.pending_prefix = user_text
                    user_text = ""
                elif asr is None and audio is not None:
                    self.pending_audio = audio
            raise
        finally:
            self._after_turn(user_text, res, spoken, heard_complete, asr, asr_wait, record)

    async def _reask(self, res: TurnResult, turn_id: int, spoken: Spoken) -> None:
        self.reasks += 1
        self.svc.metrics.reasks.inc()
        lang = self.ctx.language
        if self.reasks > self.s.asr.max_reasks:
            self.reasks = 0
            res.route, res.fixed_key = "reask", "handoff"
            self.ctx.record.handoff_offered = self.ctx.record.handoff_open = True
            self.send({"type": "handoff", "reason": "unclear_audio", "turn": turn_id})
        else:
            res.route, res.fixed_key = "reask", "reask"
        text = self.svc.agent.reply_text(res.fixed_key, lang)
        res.sentences.append(text)
        self.send({"type": "agent_text", "text": text, "fixed": res.fixed_key, "turn": turn_id})
        self.sm.to(CallState.SPEAKING)
        await self._play_fixed(res.fixed_key, lang, turn_id, spoken)
        await self._wait_played(spoken)

    async def _run_agent(self, user_text: str, res: TurnResult, turn_id: int, spoken: Spoken) -> None:
        """Agent events feed a queue; a speaker task synthesises and plays them, so the LLM keeps
        streaming while earlier sentences are being spoken."""
        queue: asyncio.Queue[TurnEvent | None] = asyncio.Queue()
        end_call = False

        def first_audio() -> None:
            res.mark("first_audio_sent")

        async def speaker() -> None:
            while True:
                ev = await queue.get()
                if ev is None:
                    return
                if ev.kind == "fixed":
                    self.sm.to(CallState.SPEAKING)
                    lang = res.language
                    audio = self.svc.fixed_audio.get((ev.key, lang))
                    if audio is None:
                        audio = self.svc.fixed_audio.get((ev.key, "en"))
                    if audio is not None:
                        res.mark("tts_first_chunk")
                        await self._play(
                            audio, self.svc.tts.sample_rate, turn_id, spoken, ev.text, first_audio
                        )
                    else:  # a fixed reply with filled-in text (memory answers): synthesise it
                        await self._speak_text(ev.text, res, turn_id, spoken, first_audio)
                elif ev.kind == "sentence":
                    await self._speak_text(ev.text, res, turn_id, spoken, first_audio)

        speak_task = asyncio.create_task(speaker(), name=f"speaker{turn_id}")
        try:
            async for ev in self.svc.agent.run_turn(user_text, self.ctx, res):
                if ev.kind in ("fixed", "sentence"):
                    self.send({"type": "agent_text", "text": ev.text, "turn": turn_id,
                               **({"fixed": ev.key} if ev.kind == "fixed" else {})})  # fmt: skip
                    queue.put_nowait(ev)
                elif ev.kind == "citations":
                    self.send({"type": "citations", "turn": turn_id, **ev.data})
                elif ev.kind == "handoff":
                    self.send({"type": "handoff", "reason": ev.key, "turn": turn_id})
                elif ev.kind == "notice":
                    self.send({"type": "notice", "kind": ev.key, "turn": turn_id})
                elif ev.kind == "action" and ev.key == "end_call":
                    end_call = True
                elif ev.kind == "action" and ev.key == "forget_memory":
                    await self._forget(announce=False)
            queue.put_nowait(None)
            await speak_task
        finally:
            if not speak_task.done():
                speak_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await speak_task
        if end_call:
            await self._wait_played(spoken)
            self.end("agent_goodbye" if res.route != "blocked" else "blocked")

    async def _speak_text(self, text: str, res: TurnResult, turn_id: int, spoken: Spoken, on_first) -> None:
        self.sm.to(CallState.SPEAKING)
        lang = res.language if detect_style(text) != "hinglish" else "hinglish"
        parts = []
        async for chunk in self.svc.tts.synthesize_stream(text, lang, self.svc.tts_pool):
            res.mark("tts_first_chunk")
            parts.append(chunk)
        if parts:
            pcm = np.concatenate(parts)
            await self._play(pcm, self.svc.tts.sample_rate, turn_id, spoken, text, on_first)

    def _after_turn(
        self, user_text, res: TurnResult, spoken: Spoken, complete: bool, asr, asr_wait, record
    ) -> None:
        if self.sm.ended:
            pass
        elif self.turn_task is asyncio.current_task():
            self.sm.to(CallState.LISTENING)
        self.last_activity = time.monotonic()
        if not user_text and not res.sentences:
            return
        heard = res.reply if complete else spoken.heard_text(time.perf_counter())
        interrupted = not complete
        if user_text:
            self.svc.agent.record_turn(user_text, self.ctx, res, spoken=heard, interrupted=interrupted)
        else:
            self.ctx.add_assistant(heard, res.route, interrupted=interrupted)
        self.svc.memory.save_async(self.ctx.record)
        self.turns_done += 1
        self._log_turn(res, asr, asr_wait, interrupted, heard, record)

    def _log_turn(
        self, res: TurnResult, asr: ASRResult | None, asr_wait: float, interrupted, heard, record
    ) -> None:
        m = self.svc.metrics
        timings = res.timings_ms()
        route = res.route or "none"
        m.turns.labels(route).inc()
        for stage in STAGES:
            if stage in timings:
                m.stage.labels(stage).observe(timings[stage] / 1000)
        if "first_audio_sent" in timings:
            m.v2v.observe(timings["first_audio_sent"] / 1000)
        for layer in ("input", "kb", "output"):
            if layer in res.guard_hits:
                m.guard_hits.labels(layer).inc()
        for fb in res.fallbacks:
            m.fallbacks.labels(str(fb.get("from", "?"))).inc()
        mem = self.svc.memory.status()
        m.state_queue.set(mem["queue_depth"])
        m.state_degraded.set(1 if mem["state"] == "degraded" else 0)
        self.send(
            {
                "type": "turn_metrics",
                "turn": record["turn"],
                "route": route,
                "interrupted": interrupted,
                "timings_ms": timings,
                "hangover_ms": round(record["hangover_ms"], 1),
                "provider": res.provider,
                "asr_queue_wait_ms": round(asr_wait * 1000, 1),
                "asr_decode_ms": None if asr is None else round(asr.decode_ms, 1),
                "asr_avg_logprob": None if asr is None else round(asr.avg_logprob, 3),
                "guard_hits": res.guard_hits,
                "top_score": None if res.top_score is None else round(res.top_score, 4),
                "fallbacks": res.fallbacks,
                "language": res.language,
            }
        )
        self.svc.turn_log.write(
            {
                **record,
                "ts": time.time(),
                "call_id": self.ctx.record.call_id,
                "user_id": self.user_id,
                "route": route,
                "language": res.language,
                "interrupted": interrupted,
                "timings_ms": timings,
                "v2v_endpoint_ms": timings.get("first_audio_sent"),
                "v2v_true_end_ms": (timings["first_audio_sent"] + record["hangover_ms"])
                if "first_audio_sent" in timings and record["input"] == "audio"
                else None,
                "asr": None
                if asr is None
                else {
                    "model": self.svc.asr.model,
                    "avg_logprob": round(asr.avg_logprob, 3),
                    "no_speech_prob": round(asr.no_speech_prob, 3),
                    "language": asr.language,
                    "decode_ms": round(asr.decode_ms, 1),
                    "queue_wait_ms": round(asr_wait * 1000, 1),
                },  # fmt: skip
                "top_score": res.top_score,
                "domain_sim": res.domain_sim,
                "guard_hits": res.guard_hits,
                "provider": res.provider,
                "fallbacks": res.fallbacks,
                "citations": res.citations,
                "rewritten": res.rewritten,
                "state": mem,
                "heard_chars": len(heard),
            }
        )

    # ------------------------------------------------------------------ silence and memory controls
    async def _silence_watchdog(self) -> None:
        sil = self.s.silence
        while True:
            await asyncio.sleep(0.25)
            if self._busy() or self.endpointer.in_speech or self.sm.state != CallState.LISTENING:
                continue
            idle = time.monotonic() - self.last_activity
            if self.silence_stage == 0 and idle >= sil.still_there_s:
                self.silence_stage = 1
                self._start_turn_task(self._speak_fixed_turn("still_there", self.ctx.language))
            elif self.silence_stage == 1 and idle >= sil.hangup_s:
                self.silence_stage = 2
                self._start_turn_task(self._speak_fixed_turn("goodbye", self.ctx.language))
                await self.turn_task
                self.end("silence")
                return

    async def _forget(self, announce: bool = True) -> None:
        try:
            n = await self.svc.memory.forget(self.user_id, keep_call_id=self.ctx.record.call_id)
            self.ctx.past = []
            self.send({"type": "notice", "kind": "forgotten", "deleted": n})
        except Exception:  # noqa: BLE001
            self.send({"type": "error", "code": "forget_failed"})
