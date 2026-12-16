"""Transport interface: how a call session talks to one client.

Upstream: 16 kHz mono PCM16 audio (any frame size; the browser sends 20 ms) and JSON control messages.
Downstream: audio chunks with a header and JSON control messages.

Downstream audio frame layout (little endian): uint32 sequence number, uint32 sample rate, then PCM16 mono.
"""

from __future__ import annotations

import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass

AUDIO_HEADER = struct.Struct("<II")


@dataclass
class Incoming:
    audio: bytes | None = None
    message: dict | None = None
    closed: bool = False


def pack_audio(seq: int, sample_rate: int, pcm: bytes) -> bytes:
    return AUDIO_HEADER.pack(seq, sample_rate) + pcm


def unpack_audio(frame: bytes) -> tuple[int, int, bytes]:
    seq, sr = AUDIO_HEADER.unpack_from(frame)
    return seq, sr, frame[AUDIO_HEADER.size :]


class Transport(ABC):
    name: str

    @abstractmethod
    async def receive(self) -> Incoming:
        """Next audio frame or control message; Incoming(closed=True) when the client is gone."""

    @abstractmethod
    async def send_json(self, message: dict) -> None: ...

    @abstractmethod
    async def send_audio(self, seq: int, sample_rate: int, pcm: bytes) -> None: ...

    @abstractmethod
    async def close(self, code: int = 1000) -> None: ...
