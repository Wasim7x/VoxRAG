"""Experiment: rerank the top 10 fused candidates instead of 20 (latency) -- does routing input change?

For every question of the scope and RAG sets (dev and test), compares the reranked top chunk, the top score
(the router's input) and retrieval latency between rerank_top_n=20 and =10. Routing can only change where
the top score or the top chunk changes. Writes results/exp_rerank_topn.json.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from voiceagent.config import ROOT, load_settings
from voiceagent.evalkit import load_jsonl, run_meta, summary_ms, write_result
from voiceagent.factory import build_retriever
from voiceagent.logs import setup_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=int, default=20)
    ap.add_argument("--b", type=int, default=10)
    args = ap.parse_args()
    setup_logging("WARNING")
    s = load_settings()
    qs = [r["question"] for r in load_jsonl(ROOT / "data/eval/scope_questions.jsonl")]
    qs += [r["question"] for r in load_jsonl(ROOT / "data/eval/rag_questions.jsonl")]
    retr = build_retriever(s)
    retr.retrieve("warm up query")
    out, lat = {}, {args.a: [], args.b: []}
    for n in (args.a, args.b):
        retr.rerank_top_n = n
        rows = []
        for q in qs:
            retr.embedder.clear_cache()
            t0 = time.perf_counter()
            r = retr.retrieve(q)
            lat[n].append((time.perf_counter() - t0) * 1000)
            rows.append((r.chunk_ids[0] if r.chunk_ids else None, r.top_score))
        out[n] = rows
    a, b = out[args.a], out[args.b]
    same_top = sum(x[0] == y[0] for x, y in zip(a, b, strict=True))
    diffs = [abs((x[1] or 0) - (y[1] or 0)) for x, y in zip(a, b, strict=True)]
    changed = [
        {"question": q, "top_a": x, "top_b": y}
        for q, x, y in zip(qs, a, b, strict=True)
        if x[0] != y[0] or abs((x[1] or 0) - (y[1] or 0)) > 1e-4
    ]
    res = {
        "meta": run_meta(
            {"reranker": s.rag.reranker, "n_questions": len(qs), "candidates": s.rag.candidates}
        ),
        "same_top_chunk": same_top,
        "n": len(qs),
        "max_top_score_diff": round(float(np.max(diffs)), 6),
        "retrieval_ms": {str(k): summary_ms(v) for k, v in lat.items()},
        "changed": changed,
    }
    write_result("exp_rerank_topn", res)
    print(
        f"same top chunk {same_top}/{len(qs)}; max score diff {res['max_top_score_diff']}; "
        f"p50 {res['retrieval_ms'][str(args.a)]['p50']} ms -> {res['retrieval_ms'][str(args.b)]['p50']} ms"
    )


if __name__ == "__main__":
    main()
