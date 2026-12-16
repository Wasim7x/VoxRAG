"""Voice activity detection on 32 ms windows (512 samples at 16 kHz).

SileroVAD runs the Silero v6 ONNX model that ships with faster-whisper (no extra download). One ONNX
session is shared by all calls; each call keeps its own recurrent state and 64-sample context.
EnergyVAD is a dependency-free fallback used in tests.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 512  # 32 ms
CONTEXT = 64


class VAD(ABC):
    name: str
    window = WINDOW

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def prob(self, window: np.ndarray) -> float:
        """Speech probability for one float32 window of WINDOW samples in [-1, 1]."""


def silero_model_path(path: str = "auto") -> str:
    if path and path != "auto":
        return path
    import faster_whisper

    return os.path.join(os.path.dirname(faster_whisper.__file__), "assets", "silero_vad_v6.onnx")


@lru_cache(maxsize=2)
def _silero_session(path: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 4
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"], sess_options=opts)


class SileroVAD(VAD):
    name = "silero"

    def __init__(self, model_path: str = "auto"):
        self.session = _silero_session(silero_model_path(model_path))
        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)

    def prob(self, window: np.ndarray) -> float:
        x = np.concatenate([self.context, window.astype(np.float32, copy=False)])[None, :]
        out, self.h, self.c = self.session.run(None, {"input": x, "h": self.h, "c": self.c})
        self.context = x[0, -CONTEXT:].copy()
        return float(np.ravel(out)[0])


class EnergyVAD(VAD):
    """RMS level mapped to a pseudo-probability (0.5 at threshold_db)."""

    name = "energy"

    def __init__(self, threshold_db: float = -40.0, slope_db: float = 3.0):
        self.threshold_db = threshold_db
        self.slope_db = slope_db

    def reset(self) -> None:
        pass

    def prob(self, window: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64)) + 1e-12))
        db = 20 * np.log10(rms + 1e-12)
        return float(1.0 / (1.0 + np.exp(-(db - self.threshold_db) / self.slope_db)))


def make_vad(backend: str, model_path: str = "auto") -> VAD:
    if backend == "silero":
        return SileroVAD(model_path)
    if backend == "energy":
        return EnergyVAD()
    raise ValueError(f"unknown VAD backend {backend!r}")


def pcm16_to_float(pcm: bytes | np.ndarray) -> np.ndarray:
    a = np.frombuffer(pcm, dtype=np.int16) if isinstance(pcm, bytes | bytearray | memoryview) else pcm
    return a.astype(np.float32) / 32768.0


def float_to_pcm16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16)
