"""Heading-aware markdown chunking (~200 tokens, small overlap)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

# Rough token estimate for English: 1 word ~ 1.3 tokens.
TOKENS_PER_WORD = 1.3
MIN_SECTION_WORDS = 25


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str

    def embed_text(self) -> str:
        """Text used for embeddings and BM25: title and section give context."""
        return f"{self.title} - {self.section}: {self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Document:
    doc_id: str
    title: str
    sections: list[tuple[str, str]]  # (heading, body)


def parse_markdown(doc_id: str, text: str) -> Document:
    title = doc_id
    sections: list[tuple[str, str]] = []
    heading = "Overview"
    body: list[str] = []
    for line in text.splitlines():
        if line.startswith("# ") and not line.startswith("## "):
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            if "".join(body).strip():
                sections.append((heading, "\n".join(body).strip()))
            heading, body = line[3:].strip(), []
            continue
        body.append(line)
    if "".join(body).strip():
        sections.append((heading, "\n".join(body).strip()))
    return Document(doc_id=doc_id, title=title, sections=sections)


def _split_words(text: str, max_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    parts, start = [], 0
    step = max(1, max_words - overlap_words)
    while start < len(words):
        parts.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
        start += step
    return parts


def _clean_table(text: str) -> str:
    """Drop markdown table separator rows; keep cells readable as text."""
    lines = [ln for ln in text.splitlines() if not re.fullmatch(r"\s*\|?[\s:|-]+\|?\s*", ln)]
    return "\n".join(lines)


def chunk_document(
    doc: Document, chunk_tokens: int = 200, overlap_tokens: int = 30, merge_sections: bool = True
) -> list[Chunk]:
    """Sections stay whole when they fit. Adjacent short sections are merged up to the token budget;
    a section longer than the budget is split with overlap."""
    max_words = int(chunk_tokens / TOKENS_PER_WORD)
    overlap_words = int(overlap_tokens / TOKENS_PER_WORD)
    pieces: list[tuple[list[str], str]] = []
    cur_heads: list[str] = []
    cur_text: list[str] = []

    def flush() -> None:
        if cur_text:
            pieces.append((list(cur_heads), "\n".join(cur_text)))
            cur_heads.clear()
            cur_text.clear()

    for heading, body in doc.sections:
        body = _clean_table(body)
        n_words = len(body.split())
        if n_words > max_words:
            flush()
            for part in _split_words(body, max_words, overlap_words):
                pieces.append(([heading], part))
            continue
        cur_words = sum(len(t.split()) for t in cur_text)
        fits = cur_words + n_words <= max_words
        tiny = n_words < MIN_SECTION_WORDS
        if cur_text and (merge_sections and fits or tiny):
            cur_heads.append(heading)
            cur_text.append(f"{heading}: {body}")
            continue
        flush()
        cur_heads.append(heading)
        cur_text.append(f"{heading}: {body}" if merge_sections else body)
    flush()
    return [
        Chunk(
            chunk_id=f"{doc.doc_id}#{i:02d}", doc_id=doc.doc_id, title=doc.title, section="; ".join(h), text=t
        )
        for i, (h, t) in enumerate(pieces)
    ]


def load_documents(kb_dir: Path) -> list[tuple[str, str]]:
    """Return (doc_id, raw markdown) for every .md file, sorted by name."""
    return [(p.stem, p.read_text(encoding="utf-8")) for p in sorted(kb_dir.glob("*.md"))]
