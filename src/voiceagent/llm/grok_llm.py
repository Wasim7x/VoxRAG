"""xAI Grok. xAI documents its Chat Completions endpoint (https://api.x.ai/v1/chat/completions) as
OpenAI-compatible, with Bearer auth from XAI_API_KEY and the same SSE stream format, so this reuses
the OpenAI provider with a different base URL, key and token parameter name (see DECISIONS)."""

from __future__ import annotations

import httpx

from voiceagent.config import ProviderConfig
from voiceagent.llm.openai_llm import OpenAIChatProvider


class GrokProvider(OpenAIChatProvider):
    def __init__(self, cfg: ProviderConfig, client: httpx.AsyncClient | None = None):
        super().__init__(cfg, name="grok", client=client)
