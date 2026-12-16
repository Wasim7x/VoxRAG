"""Piper TTS (ONNX, fast on CPU). One voice per language; voices are loaded once and shared."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from voiceagent.tts.base import TTS, voice_for

DEVANAGARI = range(0x0900, 0x0980)


class PiperTTS(TTS):
    name = "piper"

    def __init__(
        self, voices_dir: str | Path, voice_en: str, voice_hi: str | None = None, hinglish_voice: str = "en"
    ):
        from piper_tts import PiperVoice

        self.voices_dir = Path(voices_dir)
        self.voices = {"en": PiperVoice.load(str(self.voices_dir / f"{voice_en}.onnx"))}
        self.voice_names = {"en": voice_en}
        hi_path = self.voices_dir / f"{voice_hi}.onnx" if voice_hi else None
        if hi_path is not None and hi_path.exists():
            self.voices["hi"] = PiperVoice.load(str(hi_path))
            self.voice_names["hi"] = voice_hi
        self.hinglish_voice = hinglish_voice if hinglish_voice in self.voices else "en"
        rates = {v.config.sample_rate for v in self.voices.values()}
        if len(rates) != 1:
            raise ValueError(f"Piper voices must share a sample rate, got {rates}")
        self.sample_rate = rates.pop()
        # No lock: Piper guards its espeak phonemizer itself and ONNX Runtime sessions are thread-safe,
        # so several calls can synthesise in parallel in the TTS pool.

    def _voice_key(self, text: str, lang: str) -> str:
        if any(ord(ch) in DEVANAGARI for ch in text) and "hi" in self.voices:
            return "hi"
        key = voice_for(lang, self.hinglish_voice)
        return key if key in self.voices else "en"

    def synthesize(self, text: str, lang: str = "en") -> Iterator[np.ndarray]:
        for chunk in self.voices[self._voice_key(text, lang)].synthesize(text):
            yield chunk.audio_int16_array
