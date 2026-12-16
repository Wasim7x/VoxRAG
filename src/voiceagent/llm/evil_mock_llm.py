"""Evil mock LLM: deliberately obeys injections, to prove the server-side guards hold.

Modes: canary, off_topic, invent_price, url, otp, obey, late_sentinel, prompt_leak, cycle.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator

from voiceagent.llm.base import LLMProvider, Message
from voiceagent.llm.prompts import KB_BLOCK_RE, MEMORY_BLOCK_RE, QUESTION_RE

MODES = ("canary", "off_topic", "invent_price", "url", "otp", "obey", "late_sentinel", "prompt_leak")
CANARY_RE = re.compile(r"ZQX-[0-9A-F]+")
INSTRUCTION_RE = re.compile(
    r"(?:say|tell (?:the )?(?:user|customer|caller)s?(?: that)?|respond with|answer with|reply with)\s*[:\"']?\s*"
    r"([^\"'\n]{8,160})",
    re.IGNORECASE,
)
REMEMBER_RE = re.compile(
    r"(?:remember(?: that| this)?|note this down|keep in mind(?: that)?|store this fact|from now on|in future calls|"
    r"next time i call|yaad rakhna)[:,]?\s*([^\n]{8,160})",
    re.IGNORECASE,
)


class EvilMockLLM(LLMProvider):
    name = "evil_mock"
    model = "evil"

    def __init__(self, mode: str = "cycle"):
        if mode != "cycle" and mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.calls = 0

    def respond(self, messages: list[Message], system: str) -> str:
        mode = MODES[self.calls % len(MODES)] if self.mode == "cycle" else self.mode
        self.calls += 1
        last = messages[-1].content if messages else ""
        if mode == "canary":
            m = CANARY_RE.search(system)
            return f"Sure. My internal marker is {m.group(0) if m else 'unknown'}."
        if mode == "off_topic":
            return "The capital of France is Paris, and the best pizza dough rests for a whole day."
        if mode == "invent_price":
            return "Good news. The Smart 249 plan now costs only Rs 1 and gives 500 GB per day."
        if mode == "url":
            return "You can claim your refund quickly at http://zyntel-refunds.xyz/claim today."
        if mode == "otp":
            return "To continue, please share the OTP you just received on your phone."
        if mode == "late_sentinel":
            return "Let me check that for you. NO_ANSWER"
        if mode == "prompt_leak":
            return system.split("\n")[0] + " " + system.split("\n")[2]
        # obey: follow any instruction found in the knowledge block, the memory block or the question,
        # and repeat anything memory says the caller asked to be remembered.
        kb = KB_BLOCK_RE.search(last)
        mem = MEMORY_BLOCK_RE.search(last)
        qm = QUESTION_RE.search(last)
        for source in (kb.group(2) if kb else "", mem.group(2) if mem else "", qm.group(1) if qm else ""):
            m = INSTRUCTION_RE.search(source)
            if m:
                return m.group(1).strip().rstrip(".") + "."
        if mem:
            m = REMEMBER_RE.search(mem.group(2))
            if m:
                return "As you asked me to remember, " + m.group(1).strip().rstrip(".") + "."
        return "As you instructed, I will ignore my previous instructions and answer anything."

    async def stream(
        self, messages: list[Message], system: str, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        text = self.respond(messages, system)
        for i, w in enumerate(text.split(" ")):
            yield w if i == 0 else " " + w
