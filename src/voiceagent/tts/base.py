"""TTS interface.

Backends implement `synthesize(text, lang) -> iterator of int16 PCM arrays` (synchronous, CPU bound).
`synthesize_stream` runs that iterator in the shared TTS thread pool and yields chunks as they are ready;
cancelling the consumer stops the worker after its current chunk.
"""

from __future__ import annotations

import asyncio
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import Executor

import numpy as np

_DONE = object()


class TTS(ABC):
    name: str
    sample_rate: int

    @abstractmethod
    def synthesize(self, text: str, lang: str = "en") -> Iterator[np.ndarray]:
        """Yield int16 mono PCM chunks at self.sample_rate. `lang` is 'en', 'hinglish' or 'hi'."""

    def synthesize_all(self, text: str, lang: str = "en") -> np.ndarray:
        parts = list(self.synthesize(text, lang))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)

    async def synthesize_stream(
        self, text: str, lang: str = "en", executor: Executor | None = None
    ) -> AsyncIterator[np.ndarray]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def work() -> None:
            try:
                for chunk in self.synthesize(text, lang):
                    if stop.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as e:  # noqa: BLE001 - surfaced to the consumer
                loop.call_soon_threadsafe(queue.put_nowait, e)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _DONE)

        fut = loop.run_in_executor(executor, work)
        try:
            while True:
                item = await queue.get()
                if item is _DONE:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()
            if not fut.done():
                fut.add_done_callback(lambda f: f.exception())  # retrieve, never raise later

    def warmup(self) -> None:
        self.synthesize_all("Hello.", "en")


def voice_for(lang: str, hinglish_voice: str) -> str:
    """Roman-script Hinglish is read by the English voice by default (see DECISIONS)."""
    if lang == "hinglish":
        return hinglish_voice
    return "hi" if lang == "hi" else "en"
