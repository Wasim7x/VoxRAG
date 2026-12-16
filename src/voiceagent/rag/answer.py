"""Answer generation helpers: sentinel detection at the start of the LLM output."""

from __future__ import annotations

import re

from voiceagent.llm.prompts import SENTINELS

LEAD_JUNK = re.compile(r"^[\s\"'*`_\[\(#>-]+")


class SentinelGate:
    """Holds back the first characters of the LLM output until we know whether it starts with a
    sentinel (NO_ANSWER / OUT_OF_SCOPE). Nothing reaches TTS before this decision."""

    def __init__(self, sentinels: tuple[str, ...] = SENTINELS):
        self.sentinels = sentinels
        self.buf = ""
        self.decided = False
        self.sentinel: str | None = None

    def push(self, delta: str) -> str:
        """Returns text that is safe to pass on (empty while undecided or after a sentinel)."""
        if self.decided:
            return "" if self.sentinel else delta
        self.buf += delta
        head = LEAD_JUNK.sub("", self.buf).upper().replace(" ", "_")
        for s in self.sentinels:
            if head.startswith(s):
                self.decided, self.sentinel = True, s
                return ""
        if any(s.startswith(head) for s in self.sentinels) and len(head) < max(map(len, self.sentinels)):
            return ""  # could still become a sentinel
        self.decided = True
        out, self.buf = self.buf, ""
        return out

    def finish(self) -> str:
        """End of stream: an undecided short buffer is a partial sentinel or plain text."""
        if self.decided:
            return ""
        self.decided = True
        head = LEAD_JUNK.sub("", self.buf).upper().replace(" ", "_")
        if head and any(s.startswith(head) for s in self.sentinels) and len(head) >= 2:
            self.sentinel = next(s for s in self.sentinels if s.startswith(head))
            return ""
        out, self.buf = self.buf, ""
        return out
