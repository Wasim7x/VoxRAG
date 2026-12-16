"""faster-whisper (CTranslate2) ASR: int8 on CPU, float16 on GPU, multilingual model.

Greedy decoding with a single temperature (no fallback re-decodes) keeps the latency predictable.
Language: auto-detect, restricted to `languages` (default English and Hindi). If Whisper detects another
language (it often does on short or noisy clips), the clip is decoded again with the most likely
allowed language.
"""

from __future__ import annotations

import time

import numpy as np

from voiceagent.asr.base import ASR, ASRResult


class FasterWhisperASR(ASR):
    name = "faster_whisper"

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 4,
        beam_size: int = 1,
        language: str | None = None,
        languages: tuple[str, ...] = ("en", "hi"),
        num_workers: int = 1,
    ):
        from faster_whisper import WhisperModel

        self.model = model_size
        self.beam_size = beam_size
        self.language = language
        self.languages = languages
        self.whisper = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=num_workers,
        )

    def _decode(self, audio: np.ndarray, language: str | None, beam: int):
        return self.whisper.transcribe(
            audio,
            language=language,
            beam_size=beam,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
        )

    def transcribe(
        self, audio: np.ndarray, partial: bool = False, hint: str | None = None, language: str | None = None
    ) -> ASRResult:
        t0 = time.perf_counter()
        audio = audio.astype(np.float32, copy=False)
        beam = 1 if partial else self.beam_size
        forced = self.language or (language if language in self.languages else None)
        # Language detection costs a second encoder pass (about 2x decode time for short turns), so a
        # known language is passed straight to the decoder.
        segments, info = self._decode(audio, forced, beam)
        lang = forced or info.language
        if forced is None and self.languages and lang not in self.languages:
            probs = dict(info.all_language_probs or [])
            lang = max(self.languages, key=lambda code: probs.get(code, 0.0))
            segments, info = self._decode(audio, lang, beam)
        segs = list(segments)
        text = " ".join(s.text.strip() for s in segs).strip()
        n_tok = sum(max(1, len(s.tokens)) for s in segs)
        avg_lp = sum(s.avg_logprob * max(1, len(s.tokens)) for s in segs) / n_tok if segs else -5.0
        no_speech = max((s.no_speech_prob for s in segs), default=1.0)
        return ASRResult(
            text=text,
            language=lang,
            avg_logprob=float(avg_lp),
            no_speech_prob=float(no_speech),
            duration_s=len(audio) / 16000,
            decode_ms=(time.perf_counter() - t0) * 1000,
        )


def make_asr(cfg) -> ASR:
    if cfg.backend == "mock":
        from voiceagent.asr.base import MockASR

        return MockASR(delay_s=cfg.mock_delay_ms / 1000)
    if cfg.backend == "faster_whisper":
        return FasterWhisperASR(
            cfg.model_size,
            cfg.device,
            cfg.compute_type,
            cfg.cpu_threads,
            cfg.beam_size,
            cfg.language,
            tuple(cfg.languages),
        )
    raise ValueError(f"unknown ASR backend {cfg.backend!r}")
