"""Ollama native chat API (/api/chat, NDJSON stream). Thinking is turned off with think=false."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from voiceagent.config import ProviderConfig
from voiceagent.llm.base import HTTPProvider, LLMError, Message


class OllamaProvider(HTTPProvider):
    def __init__(self, cfg: ProviderConfig, client: httpx.AsyncClient | None = None):
        super().__init__("ollama", cfg, client)

    def availability(self) -> tuple[bool, str]:
        if not self.model:
            return False, "no OLLAMA_MODEL"
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            names = {m.get("name") for m in r.json().get("models", [])}
        except (httpx.HTTPError, ValueError) as e:
            return False, f"ollama not reachable at {self.base_url} ({type(e).__name__})"
        if self.model not in names and f"{self.model}:latest" not in names:
            return False, f"model {self.model} not pulled"
        return True, "ok"

    async def load(self, timeout: float = 120.0) -> None:
        """Load the model into memory (an empty messages list only loads it). A cold load of a larger model
        can take longer than the first-token timeout, so servers and benchmarks call this once first."""
        async with httpx.AsyncClient(timeout=timeout) as c:
            r = await c.post(
                f"{self.base_url}/api/chat",
                json={"model": self.model, "messages": [], "keep_alive": self.cfg.keep_alive},
            )
            r.raise_for_status()

    def build_payload(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> dict:
        msgs = [{"role": "system", "content": system}] + [
            {"role": m.role, "content": m.content} for m in messages
        ]
        payload: dict = {
            "model": self.model,
            "messages": msgs,
            "stream": True,
            "think": False,
            "keep_alive": self.cfg.keep_alive,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        payload.update(self.cfg.extra_body)
        return payload

    async def stream(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        payload = self.build_payload(messages, system, max_tokens, temperature)
        in_think = False
        async for line in self._lines(f"{self.base_url}/api/chat", {}, payload):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in event:
                raise LLMError("server", self.name, str(event["error"])[:200])
            text = (event.get("message") or {}).get("content") or ""
            # Some model builds still emit <think> blocks inline; never pass them on.
            if "<think>" in text:
                in_think = True
            if in_think:
                if "</think>" in text:
                    in_think = False
                    text = text.split("</think>", 1)[1]
                else:
                    continue
            if text:
                yield text
            if event.get("done"):
                return
