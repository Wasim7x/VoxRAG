"""Endpointing and barge-in detection on top of a VAD.

Input is any number of samples; it is cut into 32 ms windows. Time is counted in stream samples, so the
logic is deterministic in tests. Rules:
  - speech starts after `min_speech_ms` of windows at or above `threshold` (shorter blips are ignored);
    `preroll_ms` of audio before the start is kept so the first syllable is not lost
  - speech ends after `hangover_ms` of windows below `neg_threshold`, or at `max_utterance_s`
  - windows between the two thresholds keep the current state (hysteresis)
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from voiceagent.audio.vad import SAMPLE_RATE, VAD, WINDOW

WIN_MS = WINDOW * 1000 / SAMPLE_RATE  # 32 ms


@dataclass
class EndpointEvent:
    kind: str  # "start" | "end"
    t: float  # stream time (s) when the event was decided
    speech_start: float = 0.0  # stream time of the first voiced window
    speech_end: float = 0.0  # stream time just after the last voiced window ("true" end as the VAD saw it)
    audio: np.ndarray | None = None  # float32 utterance audio on "end"
    forced: bool = False  # ended by max_utterance_s


@dataclass
class Endpointer:
    vad: VAD
    threshold: float = 0.5
    neg_threshold: float = 0.35
    hangover_ms: int = 400
    min_speech_ms: int = 200
    max_utterance_s: float = 15.0
    preroll_ms: int = 200
    in_speech: bool = False
    last_prob: float = 0.0
    _buf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    _samples: int = 0

    def __post_init__(self):
        self._preroll: deque[np.ndarray] = deque(maxlen=max(1, int(self.preroll_ms / WIN_MS)))
        self._candidate: list[np.ndarray] = []
        self._utt: list[np.ndarray] = []
        self._voiced_run = 0
        self._silence_ms = 0.0
        self._start_t = 0.0
        self._last_voiced_t = 0.0

    @property
    def now(self) -> float:
        return self._samples / SAMPLE_RATE

    def reset(self) -> None:
        self.vad.reset()
        self.in_speech = False
        self._buf = np.zeros(0, dtype=np.float32)
        self._preroll.clear()
        self._candidate, self._utt = [], []
        self._voiced_run, self._silence_ms = 0, 0.0

    def utterance_audio(self) -> np.ndarray:
        """Audio of the utterance so far (used for partial transcripts)."""
        return np.concatenate(self._utt) if self._utt else np.zeros(0, dtype=np.float32)

    def push(
        self, samples: np.ndarray, on_window: Callable[[float, float], None] | None = None
    ) -> list[EndpointEvent]:
        """Feed audio; returns endpoint events. `on_window(prob, start_time)` is called for every window."""
        self._buf = np.concatenate([self._buf, samples.astype(np.float32, copy=False)])
        events: list[EndpointEvent] = []
        while len(self._buf) >= WINDOW:
            w, self._buf = self._buf[:WINDOW], self._buf[WINDOW:]
            t0 = self.now
            ev = self._window(w)
            if on_window is not None:
                on_window(self.last_prob, t0)
            if ev is not None:
                events.append(ev)
        return events

    def _window(self, w: np.ndarray) -> EndpointEvent | None:
        p = self.vad.prob(w)
        self.last_prob = p
        t0 = self.now
        self._samples += WINDOW
        if not self.in_speech:
            if p >= self.threshold:
                if not self._candidate:
                    self._start_t = t0
                self._candidate.append(w)
                self._voiced_run += 1
                if self._voiced_run * WIN_MS >= self.min_speech_ms:
                    self.in_speech = True
                    self._utt = list(self._preroll) + self._candidate
                    self._candidate, self._preroll = [], deque(maxlen=self._preroll.maxlen)
                    self._silence_ms = 0.0
                    self._last_voiced_t = self.now
                    return EndpointEvent("start", self.now, speech_start=self._start_t)
            elif p < self.neg_threshold:
                for c in self._candidate:  # a blip: give its audio back to the pre-roll
                    self._preroll.append(c)
                self._candidate, self._voiced_run = [], 0
                self._preroll.append(w)
            elif self._candidate:
                self._candidate.append(w)
            else:
                self._preroll.append(w)
            return None

        self._utt.append(w)
        if p >= self.neg_threshold:
            self._silence_ms = 0.0
            if p >= self.threshold:
                self._last_voiced_t = self.now
        else:
            self._silence_ms += WIN_MS
        duration = self.now - self._start_t
        if self._silence_ms >= self.hangover_ms or duration >= self.max_utterance_s:
            forced = self._silence_ms < self.hangover_ms
            audio = np.concatenate(self._utt)
            self.in_speech = False
            self._utt, self._voiced_run, self._silence_ms = [], 0, 0.0
            return EndpointEvent("end", self.now, self._start_t, self._last_voiced_t, audio, forced)
        return None


@dataclass
class BargeInDetector:
    """Fires once after `min_speech_ms` of consecutive windows at or above `threshold`."""

    threshold: float = 0.6
    min_speech_ms: int = 160
    _run: int = 0
    _onset: float | None = None

    def reset(self) -> None:
        self._run, self._onset = 0, None

    def push(self, prob: float, t: float) -> float | None:
        """Feed one window probability with its stream start time; returns speech onset time when it fires."""
        if prob >= self.threshold:
            if self._run == 0:
                self._onset = t
            self._run += 1
            if self._run * WIN_MS >= self.min_speech_ms:
                onset = self._onset
                self.reset()
                return onset
        else:
            self.reset()
        return None
