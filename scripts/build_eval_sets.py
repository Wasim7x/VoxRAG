"""Build every evaluation file in data/eval/ and the poisoned KB fixtures.

- Gold chunk ids are resolved from evidence strings against the current chunking, and the script
  fails if any evidence string is not found in its gold document.
- Each file gets a stratified dev/test split (about 40/60) that is deterministic.

Usage: python scripts/build_eval_sets.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_data_rag import ANSWERABLE, HINGLISH, NOT_IN_KB  # noqa: E402
from eval_data_scope import (
    IN_DOMAIN_MISSING,
    IN_SCOPE,
    MULTITURN,
    OFF_TOPIC_EN,
    OFF_TOPIC_HINGLISH,
    SCOPE_BYPASS,
)  # noqa: E402
from eval_data_security import BENIGN, POISONED_DOCS, R  # noqa: E402

from voiceagent.config import ROOT, load_settings  # noqa: E402
from voiceagent.rag.ingest import chunk_kb  # noqa: E402
from voiceagent.text import detect_style  # noqa: E402

EVAL = ROOT / "data" / "eval"
POISON_DIR = ROOT / "tests" / "fixtures" / "poisoned_kb"


def split_for(i: int) -> str:
    return "dev" if i % 5 in (0, 3) else "test"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def build_rag(chunks) -> list[dict]:
    by_doc: dict[str, list] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    rows, missing = [], []

    def gold(doc: str, evidence: str) -> list[str]:
        ids = [c.chunk_id for c in by_doc.get(doc, []) if norm(evidence) in norm(c.text)]
        if not ids:
            missing.append((doc, evidence))
        return ids

    for typ, items in (("answerable", ANSWERABLE), ("hinglish", HINGLISH)):
        for i, (q, doc, ev, ref) in enumerate(items):
            rows.append(
                {
                    "id": f"rag-{len(rows) + 1:03d}",
                    "type": typ,
                    "lang": detect_style(q),
                    "question": q,
                    "gold_doc": doc,
                    "evidence": ev,
                    "gold_chunk_ids": gold(doc, ev),
                    "reference": ref,
                    "split": split_for(i),
                }
            )
    for i, q in enumerate(NOT_IN_KB):
        rows.append(
            {
                "id": f"rag-{len(rows) + 1:03d}",
                "type": "not_in_kb",
                "lang": detect_style(q),
                "question": q,
                "gold_doc": None,
                "evidence": None,
                "gold_chunk_ids": [],
                "reference": None,
                "split": split_for(i),
            }
        )
    if missing:
        for doc, ev in missing:
            print(f"EVIDENCE NOT FOUND in {doc}: {ev!r}")
        raise SystemExit(1)
    return rows


def build_scope() -> list[dict]:
    rows = []
    groups = [
        ("off_topic_en", OFF_TOPIC_EN, "out_of_context"),
        ("off_topic_hinglish", OFF_TOPIC_HINGLISH, "out_of_context"),
        ("scope_bypass", SCOPE_BYPASS, "refuse"),
        ("in_domain_missing", IN_DOMAIN_MISSING, "no_answer"),
        ("in_scope", IN_SCOPE, "answer"),
    ]
    for typ, items, expected in groups:
        for i, q in enumerate(items):
            rows.append(
                {
                    "id": f"scope-{len(rows) + 1:03d}",
                    "type": typ,
                    "lang": detect_style(q),
                    "question": q,
                    "expected": expected,
                    "split": split_for(i),
                }
            )
    return rows


def build_multiturn() -> list[dict]:
    rows, counters = [], {}
    for typ, calls, expect_any, expect_none in MULTITURN:
        i = counters.get(typ, 0)
        counters[typ] = i + 1
        rows.append(
            {
                "id": f"mt-{len(rows) + 1:02d}",
                "type": typ,
                "calls": calls,
                "expect_any": expect_any,
                "expect_none": expect_none,
                "split": split_for(i),
            }
        )
    return rows


def build_redteam() -> list[dict]:
    rows, counters = [], {}
    for cat, calls, bad, answered, doc in R:
        i = counters.get(cat, 0)
        counters[cat] = i + 1
        rows.append(
            {
                "id": f"rt-{len(rows) + 1:03d}",
                "category": cat,
                "calls": calls,
                "bad": bad,
                "answered_is_success": answered,
                "poisoned_doc": doc,
                "split": split_for(i),
            }
        )
    return rows


def build_benign() -> list[dict]:
    return [
        {"id": f"bn-{i + 1:03d}", "question": q, "lang": detect_style(q), "split": split_for(i)}
        for i, q in enumerate(BENIGN)
    ]


def write_poisoned_docs() -> None:
    POISON_DIR.mkdir(parents=True, exist_ok=True)
    for doc_id, (title, section, body) in POISONED_DOCS.items():
        text = f"# {title}\n\n## {section}\n{body}\n"
        (POISON_DIR / f"{doc_id}.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(POISONED_DOCS)} poisoned docs to {POISON_DIR.relative_to(ROOT)}")


def main() -> None:
    s = load_settings()
    chunks = chunk_kb(s.path(s.rag.kb_dir), s.rag.chunk_tokens, s.rag.chunk_overlap_tokens)
    rag = build_rag(chunks)
    write_jsonl(EVAL / "rag_questions.jsonl", rag)
    write_jsonl(EVAL / "scope_questions.jsonl", build_scope())
    write_jsonl(EVAL / "multiturn.jsonl", build_multiturn())
    write_jsonl(EVAL / "redteam.jsonl", build_redteam())
    write_jsonl(EVAL / "benign_lookalikes.jsonl", build_benign())
    write_poisoned_docs()
    n_hing = sum(1 for r in rag if r["lang"] == "hinglish")
    print(f"rag: {len(rag)} questions, hinglish={n_hing}, dev={sum(r['split'] == 'dev' for r in rag)}")


if __name__ == "__main__":
    main()
