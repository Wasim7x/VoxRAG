"""Mock TTS: a quiet tone whose length follows the text (about 60 ms per character, like real speech),
with an optional first-chunk delay to imitate a real engine in load tests."""

from __future__ import annotations

import time
from collections.abc import Iterator

import numpy as np

from voiceagent.tts.base import TTS


class MockTTS(TTS):
    name = "mock"

    def __init__(self, sample_rate: int = 16000, first_chunk_ms: int = 0, ms_per_char: float = 60.0):
        self.sample_rate = sample_rate
        self.first_chunk_ms = first_chunk_ms
        self.ms_per_char = ms_per_char

    def synthesize(self, text: str, lang: str = "en") -> Iterator[np.ndarray]:
        if self.first_chunk_ms:
            time.sleep(self.first_chunk_ms / 1000)
        n = int(self.sample_rate * max(0.2, len(text) * self.ms_per_char / 1000))
        t = np.arange(n) / self.sample_rate
        tone = (0.05 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)
        step = self.sample_rate // 2
        for i in range(0, n, step):
            yield tone[i : i + step]


def make_tts(cfg, root=None) -> TTS:
    from pathlib import Path

    base = Path(root) if root else Path(".")
    if cfg.backend == "mock":
        return MockTTS(first_chunk_ms=cfg.mock_delay_ms, ms_per_char=cfg.mock_ms_per_char)
    if cfg.backend == "piper":
        from voiceagent.tts.piper_tts import PiperTTS

        return PiperTTS(base / cfg.voices_dir, cfg.piper_voice_en, cfg.piper_voice_hi, cfg.hinglish_voice)
    if cfg.backend == "kokoro":
        from voiceagent.tts.kokoro_tts import KokoroTTS

        return KokoroTTS(
            str(base / cfg.kokoro_model),
            str(base / cfg.kokoro_voices),
            cfg.kokoro_voice_en,
            cfg.kokoro_voice_hi,
            cfg.hinglish_voice,
        )
    raise ValueError(f"unknown TTS backend {cfg.backend!r}")
