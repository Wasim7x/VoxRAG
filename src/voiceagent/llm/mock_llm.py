"""Mock LLM: extractive and deterministic. Picks the context sentences that best match the question.

Used in tests, CI and the mock-mode load test. Delays are configurable to imitate a real provider.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator

from voiceagent.llm.base import LLMProvider, Message
from voiceagent.llm.prompts import KB_BLOCK_RE, QUESTION_RE
from voiceagent.text import content_words

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


class MockLLM(LLMProvider):
    name = "mock"
    model = "extractive-mock"

    def __init__(self, first_token_ms: int = 0, token_ms: int = 0):
        self.first_token_ms = first_token_ms
        self.token_ms = token_ms
        self.calls = 0

    def respond(self, messages: list[Message], system: str) -> str:
        last = messages[-1].content if messages else ""
        if "<<TRANSCRIPT_" in last:
            return self._summary(last)
        kb = KB_BLOCK_RE.search(last)
        qm = QUESTION_RE.search(last)
        question = qm.group(1).strip() if qm else last
        if not kb or kb.group(2).strip() == "(empty)":
            return "NO_ANSWER"
        q = set(content_words(question))
        best: list[tuple[float, str]] = []
        for line in kb.group(2).splitlines():
            text = re.sub(r"^\[\d+\] [^:]*: ", "", line)
            for sent in SENT_SPLIT.split(text):
                words = set(content_words(sent))
                if words and q:
                    best.append((len(q & words) / len(q), sent.strip()))
        best.sort(key=lambda x: -x[0])
        if not best or best[0][0] < 0.34:
            return "NO_ANSWER"
        out = [best[0][1]]
        if len(best) > 1 and best[1][0] >= 0.5 and best[1][1] != best[0][1]:
            out.append(best[1][1])
        return " ".join(out)

    @staticmethod
    def _summary(block: str) -> str:
        users = [ln[len("User: ") :] for ln in block.splitlines() if ln.startswith("User: ")]
        topics = "; ".join(u[:60] for u in users[:4]) or "no questions"
        return f"Caller asked about: {topics}."

    async def stream(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        self.calls += 1
        text = self.respond(messages, system)
        words = text.split(" ")
        for i, w in enumerate(words[:max_tokens]):
            delay = self.first_token_ms if i == 0 else self.token_ms
            if delay:
                await asyncio.sleep(delay / 1000)
            yield w if i == 0 else " " + w
