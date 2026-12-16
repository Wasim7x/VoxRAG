"""ASR interface. Implementations are synchronous (CPU bound) and run in the shared ASR thread pool."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class ASRResult:
    text: str
    language: str = "en"
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    duration_s: float = 0.0
    decode_ms: float = 0.0

    @property
    def rtf(self) -> float:
        return (self.decode_ms / 1000) / self.duration_s if self.duration_s else 0.0

    def low_confidence(self, min_avg_logprob: float, max_no_speech_prob: float) -> bool:
        if not self.text.strip():
            return True
        return self.avg_logprob < min_avg_logprob or self.no_speech_prob > max_no_speech_prob


class ASR(ABC):
    name: str
    model: str = ""

    @abstractmethod
    def transcribe(
        self, audio: np.ndarray, partial: bool = False, hint: str | None = None, language: str | None = None
    ) -> ASRResult:
        """Decode float32 16 kHz mono audio. `partial` asks for the cheapest settings.

        `language` skips language detection (the session passes the language detected earlier in the call).
        `hint` is only used by MockASR (a scripted transcript sent by a test or load-test client)."""

    def warmup(self) -> None:
        self.transcribe(np.zeros(16000, dtype=np.float32))


class MockASR(ASR):
    """Returns the scripted transcript (`hint`) or a default text. "<noise>" simulates unclear audio."""

    name = "mock"
    model = "mock"

    def __init__(self, default_text: str = "How much does a replacement SIM cost?", delay_s: float = 0.0):
        self.default_text = default_text
        self.delay_s = delay_s

    def transcribe(
        self, audio: np.ndarray, partial: bool = False, hint: str | None = None, language: str | None = None
    ) -> ASRResult:
        import time

        if self.delay_s:
            time.sleep(self.delay_s * (0.3 if partial else 1.0))
        dur = len(audio) / 16000
        text = hint or self.default_text
        if partial:
            words = [] if text == "<noise>" else text.split()
            return ASRResult(" ".join(words[: max(1, int(dur * 2.5))]), duration_s=dur)
        if text == "<noise>":
            return ASRResult("", avg_logprob=-2.0, no_speech_prob=0.9, duration_s=dur)
        return ASRResult(text, avg_logprob=-0.2, no_speech_prob=0.01, duration_s=dur)
