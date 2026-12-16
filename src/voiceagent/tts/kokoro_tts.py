"""Kokoro TTS via kokoro-onnx (alternative backend; 24 kHz; has Hindi voices)."""

from __future__ import annotations

import threading
from collections.abc import Iterator

import numpy as np

from voiceagent.tts.base import TTS, voice_for

DEVANAGARI = range(0x0900, 0x0980)


class KokoroTTS(TTS):
    name = "kokoro"
    sample_rate = 24000

    def __init__(
        self, model_path: str, voices_path: str, voice_en: str, voice_hi: str, hinglish_voice: str = "en"
    ):
        from kokoro_onnx import Kokoro

        self.kokoro = Kokoro(model_path, voices_path)
        self.voice = {"en": (voice_en, "en-us"), "hi": (voice_hi, "hi")}
        self.hinglish_voice = hinglish_voice
        self._lock = threading.Lock()

    def synthesize(self, text: str, lang: str = "en") -> Iterator[np.ndarray]:
        key = "hi" if any(ord(ch) in DEVANAGARI for ch in text) else voice_for(lang, self.hinglish_voice)
        voice, code = self.voice.get(key, self.voice["en"])
        with self._lock:
            samples, sr = self.kokoro.create(text, voice=voice, lang=code)
        if sr != self.sample_rate:
            idx = np.arange(0, len(samples), sr / self.sample_rate)
            samples = np.interp(idx, np.arange(len(samples)), samples)
        yield (np.clip(samples, -1, 1) * 32767).astype(np.int16)
