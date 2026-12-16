"""Google Gemini over REST: models/{model}:streamGenerateContent?alt=sse with x-goog-api-key."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from voiceagent.config import ProviderConfig
from voiceagent.llm.base import HTTPProvider, LLMError, Message


class GeminiProvider(HTTPProvider):
    def __init__(self, cfg: ProviderConfig, client: httpx.AsyncClient | None = None):
        super().__init__("gemini", cfg, client)

    def build_payload(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> dict:
        contents = [
            {"role": "model" if m.role == "assistant" else "user", "parts": [{"text": m.content}]}
            for m in messages
        ]
        payload: dict = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": system}]},
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        extra = dict(self.cfg.extra_body)
        if "generationConfig" in extra:
            payload["generationConfig"].update(extra.pop("generationConfig"))
        payload.update(extra)
        return payload

    async def stream(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?alt=sse"
        headers = {"x-goog-api-key": self.api_key}
        payload = self.build_payload(messages, system, max_tokens, temperature)
        async for event in self._sse_json(url, headers, payload):
            if "error" in event:
                raise LLMError("server", self.name, str(event["error"])[:200])
            for cand in event.get("candidates") or []:
                for part in (cand.get("content") or {}).get("parts") or []:
                    if part.get("thought"):
                        continue
                    text = part.get("text")
                    if text:
                        yield text
