"""OpenAI Chat Completions over HTTP (stream=true, SSE)."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from voiceagent.config import ProviderConfig
from voiceagent.llm.base import HTTPProvider, LLMError, Message


class OpenAIChatProvider(HTTPProvider):
    """POST {base_url}/chat/completions. Also used for any OpenAI-compatible endpoint (see grok_llm.py)."""

    def __init__(self, cfg: ProviderConfig, name: str = "openai", client: httpx.AsyncClient | None = None):
        super().__init__(name, cfg, client)

    def build_payload(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> dict:
        msgs = [{"role": "system", "content": system}] + [
            {"role": m.role, "content": m.content} for m in messages
        ]
        payload: dict = {"model": self.model, "messages": msgs, "stream": True}
        payload[self.cfg.max_tokens_param] = max_tokens
        if self.cfg.send_temperature:
            payload["temperature"] = temperature
        payload.update(self.cfg.extra_body)
        return payload

    async def stream(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = self.build_payload(messages, system, max_tokens, temperature)
        async for event in self._sse_json(f"{self.base_url}/chat/completions", headers, payload):
            if "error" in event:
                raise LLMError("server", self.name, str(event["error"])[:200])
            for choice in event.get("choices") or []:
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield text
