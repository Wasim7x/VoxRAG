"""Synthetic audio for tests: 'speech' is a loud tone burst (energy VAD), silence is near-zero noise."""

from __future__ import annotations

import numpy as np

SR = 16000


def silence(ms: float, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    return (rng.standard_normal(int(SR * ms / 1000)) * 1e-4).astype(np.float32)


def speech(ms: float, freq: float = 220.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(SR * ms / 1000)) / SR
    # amplitude-modulated tone: varies like syllables but stays above the energy threshold
    env = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 3 * t))
    return (amp * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def concat(*parts: np.ndarray) -> np.ndarray:
    return np.concatenate(parts).astype(np.float32)


def to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()


def frames(x: np.ndarray, ms: int = 20) -> list[bytes]:
    n = SR * ms // 1000
    pcm = to_pcm16(x)
    return [pcm[i : i + 2 * n] for i in range(0, len(pcm), 2 * n)]
