"""Simulated caller over WebSocket, used by the latency bench, barge-in bench, end-to-end eval and load test.

The caller streams 16 kHz PCM16 in 20 ms frames at real-time pace (like a microphone), keeps sending
silence between utterances, and timestamps everything on its own clock:
  - true speech end: when the last voiced sample of the utterance was sent (known from the audio file)
  - first audio: when the first agent audio frame of the reply arrived
Voice-to-voice latency from true speech end = first audio - true speech end (client measured).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from dataclasses import dataclass, field

import numpy as np

FRAME = 320  # 20 ms at 16 kHz
SILENCE_FRAME = np.zeros(FRAME, dtype=np.int16).tobytes()


@dataclass
class TurnRecord:
    text: str
    true_end: float = 0.0
    onset: float = 0.0
    first_audio: float | None = None
    final_transcript: str = ""
    reply: list[str] = field(default_factory=list)
    route: str = ""
    server: dict = field(default_factory=dict)
    done: float | None = None
    interrupted_at: float | None = None
    server_stop_ms: float | None = None
    audio_after_interrupt: int = 0
    notices: list[str] = field(default_factory=list)
    handoff: bool = False
    error: str = ""

    @property
    def v2v_ms(self) -> float | None:
        return None if self.first_audio is None else (self.first_audio - self.true_end) * 1000


class SimCaller:
    def __init__(self, url: str, user_id: str, remember: bool = True):
        self.url = url
        self.user_id = user_id
        self.remember = remember
        self.ws = None
        self.state = "idle"
        self.hello: dict = {}
        self.turns: list[TurnRecord] = []
        self.current: TurnRecord | None = None
        self.events: list[tuple[float, dict]] = []
        self.audio_frames = 0
        self._send_lock = asyncio.Lock()
        self._mic_audio: list[tuple[bytes, object]] = []  # (frame, callback) queued for the microphone
        self._tasks: list[asyncio.Task] = []
        self._state_event = asyncio.Event()
        self.busy = False
        self.closed = asyncio.Event()
        # Audio belongs to the turn that was current when the agent last entered "speaking"; frames of an
        # interrupted reply that still arrive after `interrupt` are counted as late, never as a new reply.
        self._speaking_for: TurnRecord | None = None
        self._late = False
        self.late_frames = 0

    # ------------------------------------------------------------------ connection
    async def connect(self, timeout: float = 30) -> None:
        from websockets.asyncio.client import connect

        self.ws = await connect(self.url, max_size=None, open_timeout=timeout, compression=None)
        await self.ws.send(json.dumps({"type": "hello", "user_id": self.user_id, "remember": self.remember}))
        self._tasks = [asyncio.create_task(self._recv()), asyncio.create_task(self._mic())]
        t0 = time.monotonic()
        while not self.hello and not self.busy and time.monotonic() - t0 < timeout:
            if self.closed.is_set():
                break
            await asyncio.sleep(0.01)

    async def close(self) -> None:
        if self.ws is not None:
            with contextlib.suppress(Exception):
                await self.ws.send(json.dumps({"type": "end"}))
            with contextlib.suppress(Exception):
                await self.ws.close()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t

    # ------------------------------------------------------------------ microphone: real-time pacing
    async def _mic(self) -> None:
        """Send one 20 ms frame every 20 ms: queued speech, else silence. A queued frame may carry a
        callback that runs right after that frame was sent (used to timestamp onset and true end)."""
        start = time.perf_counter()
        n = 0
        while True:
            frame, cb = self._mic_audio.pop(0) if self._mic_audio else (SILENCE_FRAME, None)
            await self.ws.send(frame)
            if cb is not None:
                cb()
            n += 1
            delay = start + n * 0.02 - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)

    async def speak(
        self, audio: np.ndarray, speech_end_s: float, text: str = "", hint: str | None = None
    ) -> TurnRecord:
        """Queue an utterance on the microphone; returns once its last voiced frame was sent."""
        if hint is not None:
            await self.ws.send(json.dumps({"type": "mock_transcript", "text": hint}))
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        frames = [pcm[i : i + 2 * FRAME] for i in range(0, len(pcm), 2 * FRAME)]
        if len(frames[-1]) < 2 * FRAME:
            frames[-1] = frames[-1] + b"\x00" * (2 * FRAME - len(frames[-1]))
        end_idx = max(0, min(len(frames), int(np.ceil(speech_end_s / 0.02))) - 1)
        rec = TurnRecord(text=text)
        sent = asyncio.Event()

        def on_first() -> None:
            rec.onset = time.perf_counter()

        def on_end() -> None:
            rec.true_end = time.perf_counter()
            sent.set()

        queued = [(f, None) for f in frames]
        queued[0] = (frames[0], on_first)
        queued[end_idx] = (
            (frames[end_idx], on_end) if end_idx else (frames[0], lambda: (on_first(), on_end()))
        )
        self.current = rec
        self.turns.append(rec)
        self._mic_audio = queued
        await sent.wait()
        return rec

    async def say_text(self, text: str) -> TurnRecord:
        rec = TurnRecord(text=text, true_end=time.perf_counter())
        self.current = rec
        self.turns.append(rec)
        await self.ws.send(json.dumps({"type": "text", "text": text}))
        return rec

    # ------------------------------------------------------------------ receive
    async def _recv(self) -> None:
        try:
            async for msg in self.ws:
                now = time.perf_counter()
                if isinstance(msg, bytes):
                    self.audio_frames += 1
                    cur = self.current
                    if self._late:
                        self.late_frames += 1
                        if cur is not None:
                            cur.audio_after_interrupt += 1
                    elif (
                        cur is not None
                        and self._speaking_for is cur
                        and cur.first_audio is None
                        and cur.true_end
                        and now >= cur.true_end
                    ):
                        cur.first_audio = now
                    continue
                d = json.loads(msg)
                self.events.append((now, d))
                kind = d.get("type")
                cur = self.current
                if kind == "hello":
                    self.hello = d
                elif kind == "state":
                    self.state = d["state"]
                    if self.state == "speaking":
                        self._speaking_for = cur
                        self._late = False
                    self._state_event.set()
                elif kind == "interrupt":
                    self._late = True
                    if cur is not None:
                        cur.interrupted_at = now
                        cur.server_stop_ms = d.get("server_stop_ms")
                elif kind == "notice" and d.get("kind") == "busy":
                    self.busy = True
                elif cur is None:
                    continue
                elif kind == "final_transcript":
                    cur.final_transcript = d["text"]
                elif kind == "agent_text":
                    cur.reply.append(d["text"])
                elif kind == "notice":
                    cur.notices.append(d.get("kind", ""))
                elif kind == "handoff":
                    cur.handoff = True
                elif kind == "turn_metrics":
                    cur.server = d
                    cur.route = d.get("route", "")
                    cur.done = now
                elif kind == "error":
                    cur.error = d.get("code", "error")
        except Exception:  # noqa: BLE001 - connection closed
            pass
        finally:
            self.closed.set()

    async def wait_state(self, state: str, timeout: float = 60) -> bool:
        t0 = time.monotonic()
        while self.state != state:
            if self.closed.is_set() or time.monotonic() - t0 > timeout:
                return False
            self._state_event.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._state_event.wait(), 0.2)
        return True

    async def wait_turn_done(self, rec: TurnRecord, timeout: float = 60) -> bool:
        """Turn finished (server sent turn_metrics) and the agent is listening again."""
        t0 = time.monotonic()
        while rec.done is None or self.state != "listening":
            if self.closed.is_set() or time.monotonic() - t0 > timeout:
                return False
            await asyncio.sleep(0.02)
        return True

    async def wait_greeting(self, timeout: float = 30) -> bool:
        """The greeting is the first agent turn; wait until it was played and the agent listens."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout and not self.closed.is_set():
            spoke = any(
                d.get("type") == "agent_text" and d.get("fixed") == "greeting" for _, d in self.events
            )
            if spoke and self.state == "listening":
                return True
            await asyncio.sleep(0.02)
        return False


def load_wav(path) -> np.ndarray:
    import soundfile as sf

    a, sr = sf.read(path, dtype="float32")
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz")
    return a
