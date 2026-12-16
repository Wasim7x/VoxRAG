"""Incremental sentence chunker: turns LLM deltas into speakable chunks for TTS.

The first chunk may end at a clause (comma) and has a lower minimum length so speech starts early.
Later chunks end at sentence boundaries (. ? ! ; and the Hindi danda) with a higher minimum.
"""

from __future__ import annotations

import re

ABBREVIATIONS = {
    "rs",
    "mr",
    "mrs",
    "ms",
    "dr",
    "no",
    "nos",
    "vs",
    "etc",
    "e.g",
    "i.e",
    "approx",
    "st",
    "sr",
    "jr",
    "dept",
    "govt",
    "ltd",
    "pvt",
    "inc",
    "co",
    "min",
    "max",
    "sec",
    "hr",
    "hrs",
    "a.m",
    "p.m",
    "u.s",
    "u.k",
}
SENTENCE_END = re.compile(r"[.!?;]+[\"')\]]*(?=\s)|[।॥]+")
CLAUSE_END = re.compile(r"[,:—]+(?=\s)")


def _is_abbreviation(text: str, dot_index: int) -> bool:
    """True when the '.' at dot_index ends an abbreviation or sits inside a number."""
    if text[dot_index] != ".":
        return False
    before = text[:dot_index]
    m = re.search(r"([A-Za-z.]+)$", before)
    if m and m.group(1).lower().strip(".") in ABBREVIATIONS:
        return True
    # Single capital letter initials such as "J." are not sentence ends.
    return bool(m and len(m.group(1)) == 1 and m.group(1).isupper())


class SentenceChunker:
    def __init__(self, first_min_chars: int = 24, min_chars: int = 60, max_chars: int = 240):
        self.first_min = first_min_chars
        self.min = min_chars
        self.max = max_chars
        self.buf = ""
        self.emitted = 0

    @property
    def _min_len(self) -> int:
        return self.first_min if self.emitted == 0 else self.min

    def _find_cut(self) -> int | None:
        """Index just after the earliest valid boundary, or None if no chunk is ready."""
        cuts = [m.end() for m in SENTENCE_END.finditer(self.buf) if not _is_abbreviation(self.buf, m.start())]
        if self.emitted == 0:
            cuts += [m.end() for m in CLAUSE_END.finditer(self.buf)]
        for end in sorted(cuts):
            if len(self.buf[:end].strip()) >= self._min_len:
                return end
        if len(self.buf) > self.max:
            cut = self.buf.rfind(" ", 0, self.max)
            return cut if cut > 0 else self.max
        return None

    def push(self, delta: str) -> list[str]:
        self.buf += delta
        out = []
        while (cut := self._find_cut()) is not None:
            chunk, self.buf = self.buf[:cut].strip(), self.buf[cut:]
            if chunk:
                out.append(chunk)
                self.emitted += 1
        return out

    def flush(self) -> list[str]:
        rest, self.buf = self.buf.strip(), ""
        if rest:
            self.emitted += 1
            return [rest]
        return []
