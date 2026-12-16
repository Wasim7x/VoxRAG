"""Noise generation and mixing at a target SNR (fixed seeds).

MUSAN is supported when a local folder is given; otherwise a documented substitute is used:
white, pink and brown noise plus babble made by summing several speech clips.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def white(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal(n).astype(np.float32)


def _shaped(n: int, rng: np.random.Generator, exponent: float) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    spec = spec / (f ** (exponent / 2))
    x = np.fft.irfft(spec, n)
    return (x / (np.std(x) + 1e-12)).astype(np.float32)


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    return _shaped(n, rng, 1.0)


def brown(n: int, rng: np.random.Generator) -> np.ndarray:
    return _shaped(n, rng, 2.0)


def babble(n: int, rng: np.random.Generator, speech: list[np.ndarray], talkers: int = 6) -> np.ndarray:
    """Sum of `talkers` random speech clips (looped and offset) as cocktail-party noise."""
    if not speech:
        return pink(n, rng)
    out = np.zeros(n, dtype=np.float32)
    for _ in range(talkers):
        clip = speech[int(rng.integers(len(speech)))]
        if len(clip) == 0:
            continue
        reps = int(np.ceil((n + len(clip)) / len(clip)))
        loop = np.tile(clip, reps)
        off = int(rng.integers(len(clip)))
        seg = loop[off : off + n]
        out += seg / (np.std(seg) + 1e-9)
    return out / (np.std(out) + 1e-9)


def load_musan(folder: str | Path, rng: np.random.Generator, n: int, sr: int = 16000) -> np.ndarray:
    import soundfile as sf

    files = sorted(Path(folder).rglob("*.wav"))
    if not files:
        raise FileNotFoundError(f"no wav files under {folder}")
    audio, file_sr = sf.read(files[int(rng.integers(len(files)))], dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if file_sr != sr:
        idx = np.arange(0, len(audio), file_sr / sr)
        audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
    reps = int(np.ceil(n / max(1, len(audio)))) + 1
    audio = np.tile(audio, reps)
    off = int(rng.integers(max(1, len(audio) - n)))
    return audio[off : off + n]


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale `noise` so that 10*log10(P_clean / P_noise) == snr_db, add it, and avoid clipping."""
    noise = noise[: len(clean)]
    p_clean = float(np.mean(clean.astype(np.float64) ** 2)) + 1e-12
    p_noise = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
    scale = np.sqrt(p_clean / (p_noise * 10 ** (snr_db / 10)))
    mixed = clean + scale * noise
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def measured_snr(clean: np.ndarray, mixed: np.ndarray) -> float:
    noise = mixed - clean
    return float(10 * np.log10((np.mean(clean**2) + 1e-12) / (np.mean(noise**2) + 1e-12)))


NOISE_KINDS = ("white", "pink", "brown", "babble")


def make_noise(
    kind: str, n: int, rng: np.random.Generator, speech: list[np.ndarray] | None = None
) -> np.ndarray:
    if kind == "white":
        return white(n, rng)
    if kind == "pink":
        return pink(n, rng)
    if kind == "brown":
        return brown(n, rng)
    if kind == "babble":
        return babble(n, rng, speech or [])
    raise ValueError(kind)
