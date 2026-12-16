"""Groq (GroqCloud). Groq documents an OpenAI-compatible API at https://api.groq.com/openai/v1 with Bearer
auth (GROQ_API_KEY) and `max_completion_tokens` (`max_tokens` is deprecated), so this reuses the OpenAI
provider. Reasoning models stream their reasoning in a separate `reasoning` delta field, which is ignored:
only `content` is spoken (checked live on 2026-12-17, see DECISIONS D-039). Not to be confused with xAI
Grok (grok_llm.py)."""

from __future__ import annotations

import httpx

from voiceagent.config import ProviderConfig
from voiceagent.llm.openai_llm import OpenAIChatProvider


class GroqProvider(OpenAIChatProvider):
    def __init__(self, cfg: ProviderConfig, client: httpx.AsyncClient | None = None):
        super().__init__(cfg, name="groq", client=client)
