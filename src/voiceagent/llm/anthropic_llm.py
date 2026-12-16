"""Anthropic Messages API over HTTP (stream=true, SSE content_block_delta events)."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx

from voiceagent.config import ProviderConfig
from voiceagent.llm.base import HTTPProvider, LLMError, Message

API_VERSION = "2023-06-01"


class AnthropicProvider(HTTPProvider):
    def __init__(self, cfg: ProviderConfig, client: httpx.AsyncClient | None = None):
        super().__init__("anthropic", cfg, client)

    @staticmethod
    def _merge_roles(messages: list[Message]) -> list[dict]:
        """The API needs alternating roles starting with user; merge consecutive same-role turns."""
        out: list[dict] = []
        for m in messages:
            role = "assistant" if m.role == "assistant" else "user"
            if out and out[-1]["role"] == role:
                out[-1]["content"] += "\n" + m.content
            else:
                out.append({"role": role, "content": m.content})
        if out and out[0]["role"] != "user":
            out.insert(0, {"role": "user", "content": "(call started)"})
        return out

    def build_payload(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> dict:
        payload: dict = {
            "model": self.model,
            "system": system,
            "messages": self._merge_roles(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        payload.update(self.cfg.extra_body)
        return payload

    async def stream(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        headers = {"x-api-key": self.api_key, "anthropic-version": API_VERSION}
        payload = self.build_payload(messages, system, max_tokens, temperature)
        async for event in self._sse_json(f"{self.base_url}/messages", headers, payload):
            etype = event.get("type")
            if etype == "error":
                err = event.get("error") or {}
                kind = (
                    "rate_limit" if err.get("type") in ("rate_limit_error", "overloaded_error") else "server"
                )
                raise LLMError(kind, self.name, str(err.get("message", ""))[:200])
            if etype == "content_block_delta":
                delta = event.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    yield delta["text"]
            elif etype == "message_stop":
                return
