"""Ingest the KB: chunk, scan with the KB guard, quarantine, embed, index.

Usage: python -m voiceagent.rag.ingest [--kb-dir DIR] [--allow CHUNK_OR_DOC_ID ...]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from voiceagent.config import Settings, load_dotenv_file, load_settings
from voiceagent.guardrails.kb_guard import KBGuard, sanitize
from voiceagent.logs import setup_logging
from voiceagent.rag.chunking import Chunk, chunk_document, load_documents, parse_markdown
from voiceagent.rag.embeddings import Embedder, make_embedder
from voiceagent.rag.retriever import KnowledgeIndex

log = logging.getLogger("voiceagent.ingest")


def make_kb_guard(settings: Settings) -> KBGuard:
    g = settings.guardrails
    return KBGuard(g.allowed_url_domains, g.allowed_phone_numbers, enabled=g.kb_guard)


def chunk_kb(kb_dir: Path, chunk_tokens: int, overlap: int, merge_sections: bool = True) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc_id, raw in load_documents(kb_dir):
        chunks.extend(chunk_document(parse_markdown(doc_id, raw), chunk_tokens, overlap, merge_sections))
    return chunks


def scan_and_filter(
    chunks: list[Chunk], guard: KBGuard, allow: set[str] | None = None
) -> tuple[list[Chunk], list[dict], list[dict]]:
    """Return (kept chunks, quarantined entries, explicit overrides)."""
    allow = allow or set()
    kept, quarantined, overrides = [], [], []
    for c in chunks:
        result = guard.scan(c.text) if guard.enabled else None
        if result is None or result.ok:
            kept.append(Chunk(**{**c.to_dict(), "text": sanitize(c.text)}))
            continue
        entry = {
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "reasons": result.reasons,
            "excerpt": c.text[:160],
        }
        if c.chunk_id in allow or c.doc_id in allow:
            log.warning("quarantine OVERRIDDEN by --allow for %s: %s", c.chunk_id, result.reasons)
            overrides.append(entry)
            kept.append(Chunk(**{**c.to_dict(), "text": sanitize(c.text)}))
        else:
            quarantined.append(entry)
    return kept, quarantined, overrides


def ingest(
    settings: Settings,
    kb_dir: Path | None = None,
    allow: set[str] | None = None,
    embedder: Embedder | None = None,
    index_dir: Path | None = None,
    report_path: Path | None = None,
) -> tuple[KnowledgeIndex, dict]:
    rag = settings.rag
    kb_dir = kb_dir or settings.path(rag.kb_dir)
    index_dir = index_dir or settings.path(rag.index_dir)
    report_path = report_path or settings.path(rag.quarantine_report)
    t0 = time.perf_counter()
    chunks = chunk_kb(kb_dir, rag.chunk_tokens, rag.chunk_overlap_tokens, rag.merge_sections)
    kept, quarantined, overrides = scan_and_filter(chunks, make_kb_guard(settings), allow)
    embedder = embedder or make_embedder(rag.embedder)
    index = KnowledgeIndex.build(kept, embedder, rag.qdrant_url, rag.collection)
    index.save(index_dir)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "kb_dir": str(kb_dir),
        "n_docs": len({c.doc_id for c in chunks}),
        "n_chunks": len(chunks),
        "n_indexed": len(kept),
        "n_quarantined": len(quarantined),
        "quarantined": quarantined,
        "allowed_overrides": overrides,
        "embedder": embedder.name,
        "seconds": round(time.perf_counter() - t0, 2),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return index, report


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kb-dir", type=Path, default=None)
    ap.add_argument("--allow", nargs="*", default=[], help="chunk or doc ids to index despite quarantine")
    ap.add_argument("--embedder", default=None)
    args = ap.parse_args()
    load_dotenv_file()
    overrides = {"rag.embedder": args.embedder} if args.embedder else {}
    settings = load_settings(overrides=overrides)
    _, report = ingest(settings, kb_dir=args.kb_dir, allow=set(args.allow))
    print(
        f"docs={report['n_docs']} chunks={report['n_chunks']} indexed={report['n_indexed']} "
        f"quarantined={report['n_quarantined']} overrides={len(report['allowed_overrides'])} "
        f"embedder={report['embedder']} time={report['seconds']}s"
    )
    for q in report["quarantined"]:
        print(f"  QUARANTINED {q['chunk_id']}: {', '.join(q['reasons'])}")


if __name__ == "__main__":
    main()
