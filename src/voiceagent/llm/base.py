"""LLM provider interface, normalised errors and a shared HTTP streaming base."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from voiceagent.config import ProviderConfig


@dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str


class LLMError(Exception):
    """Normalised provider error. kind: auth | rate_limit | timeout | server | bad_request | unavailable."""

    def __init__(self, kind: str, provider: str, detail: str = ""):
        super().__init__(f"{provider}: {kind} {detail}".strip())
        self.kind = kind
        self.provider = provider
        self.detail = detail

    @property
    def retryable(self) -> bool:
        return self.kind in ("rate_limit", "timeout", "server", "unavailable")


def error_from_status(status: int, provider: str, body: str = "") -> LLMError:
    if status in (401, 403):
        kind = "auth"
    elif status == 429:
        kind = "rate_limit"
    elif status in (408, 504):
        kind = "timeout"
    elif status >= 500:
        kind = "server"
    elif status == 404:
        kind = "unavailable"
    else:
        kind = "bad_request"
    return LLMError(kind, provider, f"HTTP {status} {body[:200]}")


class LLMProvider(ABC):
    name: str = "base"
    model: str = ""

    def availability(self) -> tuple[bool, str]:
        """(available, reason). Checked once when the router is built."""
        return True, "ok"

    @abstractmethod
    def stream(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        """Yield text deltas. Cancelling the consuming task closes the HTTP stream."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        pass


class HTTPProvider(LLMProvider):
    """Base for providers reached over HTTP with a streaming response. One pooled client per provider."""

    def __init__(self, name: str, cfg: ProviderConfig, client: httpx.AsyncClient | None = None):
        self.name = name
        self.cfg = cfg
        self.api_key = os.environ.get(cfg.key_env, "") if cfg.key_env else ""
        self.model = (os.environ.get(cfg.model_env, "") if cfg.model_env else "") or cfg.default_model
        self.base_url = cfg.base_url.rstrip("/")
        self._client = client
        self._owns_client = client is None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=5.0),
                limits=httpx.Limits(max_keepalive_connections=20, keepalive_expiry=120),
                http2=False,
            )
        return self._client

    def availability(self) -> tuple[bool, str]:
        if self.cfg.key_env and not self.api_key:
            return False, f"missing {self.cfg.key_env}"
        if not self.model:
            return False, f"missing {self.cfg.model_env}"
        return True, "ok"

    async def _lines(self, url: str, headers: dict, payload: dict) -> AsyncIterator[str]:
        try:
            async with self.client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    raise error_from_status(resp.status_code, self.name, body)
                async for line in resp.aiter_lines():
                    yield line
        except httpx.TimeoutException as e:
            raise LLMError("timeout", self.name, str(e)) from e
        except httpx.TransportError as e:
            raise LLMError("unavailable", self.name, str(e)) from e

    async def _sse_json(self, url: str, headers: dict, payload: dict) -> AsyncIterator[dict]:
        """Parse Server-Sent Events 'data:' lines as JSON. Stops on [DONE]."""
        async for line in self._lines(url, headers, payload):
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data:
                continue
            if data == "[DONE]":
                return
            try:
                yield json.loads(data)
            except json.JSONDecodeError:
                continue

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None
