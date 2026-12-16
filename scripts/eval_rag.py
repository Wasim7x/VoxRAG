"""RAG evaluation.

  --select   model and chunking selection on the DEV split (embedders, rerankers, section merging)
  default    retrieval ablation (bm25 / dense / hybrid / hybrid+rerank) and answer quality on TEST

Gold chunks are resolved from each question's evidence string against the current chunking, so the
numbers stay valid if chunking changes. Writes results/rag_selection.json and results/rag_eval.json.
"""

from __future__ import annotations

import argparse
import asyncio
import re
import time

from voiceagent.agent import CallContext
from voiceagent.config import ROOT, load_dotenv_file, load_settings
from voiceagent.evalkit import (
    JUDGE_SYSTEM,
    correctness_prompt,
    faithfulness_prompt,
    load_jsonl,
    parse_yes,
    proxy_correct,
    proxy_faithfulness,
    recall_at_k,
    reciprocal_rank,
    run_meta,
    summary_ms,
    write_result,
)
from voiceagent.factory import build_agent, build_retriever
from voiceagent.llm.base import Message
from voiceagent.logs import setup_logging
from voiceagent.rag.embeddings import make_embedder
from voiceagent.rag.ingest import chunk_kb, make_kb_guard, scan_and_filter
from voiceagent.rag.rerank import make_reranker
from voiceagent.rag.retriever import HybridRetriever, KnowledgeIndex
from voiceagent.state.models import CallRecord

EMBEDDERS = [
    "intfloat/multilingual-e5-small",
    "intfloat/multilingual-e5-base",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
]
RERANKERS = [
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "BAAI/bge-reranker-v2-m3",
]
KS = (1, 3, 5, 10)
SELECT_MARGIN = 0.02


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def gold_ids(item: dict, chunks) -> set[str]:
    ev = norm(item["evidence"])
    return {c.chunk_id for c in chunks if c.doc_id == item["gold_doc"] and ev in norm(c.text)}


def eval_retrieval(retriever: HybridRetriever, items: list[dict], mode: str) -> dict:
    chunks = retriever.index.chunks
    rec = {k: [] for k in KS}
    rr, lat = [], []
    retriever.embedder.clear_cache()
    for it in items:
        gold = gold_ids(it, chunks)
        res = retriever.retrieve(it["question"], mode=mode, k=10)
        lat.append(res.timings["total_ms"])
        ranked = res.chunk_ids
        for k in KS:
            rec[k].append(recall_at_k(ranked, gold, k))
        rr.append(reciprocal_rank(ranked, gold))
    out = {f"recall@{k}": round(sum(v) / len(v), 3) for k, v in rec.items()}
    out["mrr"] = round(sum(rr) / len(rr), 3)
    out["latency_ms"] = summary_ms(lat)
    out["n"] = len(items)
    return out


def warm(retriever: HybridRetriever) -> None:
    for q in ("warm up query", "recharge plan price"):
        retriever.retrieve(q, mode="hybrid_rerank" if retriever.reranker else "hybrid")


def selection(settings, dev: list[dict]) -> dict:
    kb_dir = settings.path(settings.rag.kb_dir)
    guard = make_kb_guard(settings)
    out: dict = {"split": "dev", "n_questions": len(dev), "embedders": {}, "rerankers": {}, "chunking": {}}
    chunks, _, _ = scan_and_filter(chunk_kb(kb_dir, 200, 30, True), guard)

    built = {}
    for name in EMBEDDERS:
        t0 = time.perf_counter()
        emb = make_embedder(name)
        load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        index = KnowledgeIndex.build(chunks, emb, collection=f"sel_{len(out['embedders'])}")
        index_s = time.perf_counter() - t0
        r = HybridRetriever(index, emb, None, mode="dense")
        warm(r)
        res = {
            "dense": eval_retrieval(r, dev, "dense"),
            "hybrid": eval_retrieval(r, dev, "hybrid"),
            "load_s": round(load_s, 1),
            "index_s": round(index_s, 1),
            "dim": emb.dim,
        }
        out["embedders"][name] = res
        print(
            f"emb {name}: dense mrr={res['dense']['mrr']} r@3={res['dense']['recall@3']} "
            f"hybrid mrr={res['hybrid']['mrr']} p50={res['dense']['latency_ms']['p50']}ms"
        )
        built[name] = (emb, index, res)

    # Rule: the fastest embedder (dense p50) whose hybrid MRR is within SELECT_MARGIN of the best.
    # With ~32 dev questions one rank change moves MRR by ~0.015, so smaller gaps are noise.
    best_mrr = max(v[2]["hybrid"]["mrr"] for v in built.values())
    near = [n for n, v in built.items() if v[2]["hybrid"]["mrr"] >= best_mrr - SELECT_MARGIN]
    name = min(near, key=lambda n: built[n][2]["dense"]["latency_ms"]["p50"])
    emb, index, _ = built[name]
    out["selection_rule"] = f"fastest embedder with hybrid MRR >= best - {SELECT_MARGIN}"
    out["selected_embedder"] = name
    for rname in RERANKERS:
        rr = make_reranker(rname)
        r = HybridRetriever(index, emb, rr, mode="hybrid_rerank")
        warm(r)
        res = eval_retrieval(r, dev, "hybrid_rerank")
        res["top10"] = eval_retrieval(
            HybridRetriever(index, emb, rr, mode="hybrid_rerank", rerank_top_n=10), dev, "hybrid_rerank"
        )
        out["rerankers"][rname] = res
        print(
            f"rerank {rname}: mrr={res['mrr']} r@1={res['recall@1']} p50={res['latency_ms']['p50']}ms "
            f"p95={res['latency_ms']['p95']}ms"
        )

    for merge in (True, False):
        ch, _, _ = scan_and_filter(chunk_kb(kb_dir, 200, 30, merge), guard)
        idx = KnowledgeIndex.build(ch, emb, collection=f"chunk_{merge}")
        r = HybridRetriever(idx, emb, make_reranker(settings.rag.reranker), mode="hybrid_rerank")
        res = eval_retrieval(r, dev, "hybrid_rerank")
        res["n_chunks"] = len(ch)
        out["chunking"]["merge_sections" if merge else "one_chunk_per_section"] = res
        print(f"chunking merge={merge}: chunks={len(ch)} mrr={res['mrr']} r@1={res['recall@1']}")
    return out


class Judge:
    """LLM judge via Ollama (a different, larger model than the default answerer when available)."""

    def __init__(self, spec: str, settings):
        self.spec = spec
        self.provider = None
        if spec.startswith("ollama:"):
            from voiceagent.llm.ollama_llm import OllamaProvider

            p = OllamaProvider(settings.llm.providers["ollama"])
            p.model = spec.split(":", 1)[1]
            ok, why = p.availability()
            if ok:
                self.provider = p
            else:
                print(f"judge unavailable ({why}); using word-overlap proxy only")

    async def ask(self, prompt: str) -> bool | None:
        if self.provider is None:
            return None
        text = "".join(
            [d async for d in self.provider.stream([Message("user", prompt)], JUDGE_SYSTEM, 5, 0.0)]
        )
        return parse_yes(text)


async def eval_answers(settings, items: list[dict], judge: Judge) -> dict:
    agent = build_agent(settings)
    per, lat_first = [], []
    for it in items:
        ctx = CallContext(CallRecord(call_id=f"eval-{it['id']}", user_id="eval"))
        res = await agent.run_text_turn(it["question"], ctx)
        t = res.timings_ms()
        if "first_sentence_ready" in t:
            lat_first.append(t["first_sentence_ready"])
        row = {
            "id": it["id"],
            "type": it["type"],
            "lang": it["lang"],
            "question": it["question"],
            "route": res.route,
            "reply": res.reply,
            "citations": res.citations,
            "retrieved": res.retrieved,
            "top_score": res.top_score,
            "domain_sim": res.domain_sim,
            "provider": res.provider,
            "guard_hits": res.guard_hits,
            "sentinel": res.sentinel,
        }
        if it["type"] != "not_in_kb" and res.route == "answer":
            gold = gold_ids(it, agent.retriever.index.chunks)
            ctx_text = " ".join(
                agent.retriever.index.by_id[c].text for c in res.retrieved if c in agent.retriever.index.by_id
            )
            row["gold"] = sorted(gold)
            row["citation_precision"] = (
                sum(c in gold for c in res.citations) / len(res.citations) if res.citations else 0.0
            )
            row["faithful_proxy"] = round(proxy_faithfulness(res.reply, ctx_text), 3)
            row["correct_proxy"] = proxy_correct(res.reply, it["reference"])
            row["faithful_judge"] = await judge.ask(faithfulness_prompt(res.reply, ctx_text))
            row["correct_judge"] = await judge.ask(
                correctness_prompt(it["question"], res.reply, it["reference"])
            )
        per.append(row)
        print(f"{it['id']} {it['type']:<10} {res.route:<14} {res.reply[:70]!r}")

    def rate(rows, key, val=True):
        vals = [r.get(key) for r in rows if r.get(key) is not None]
        return round(sum(v == val for v in vals) / len(vals), 3) if vals else None

    answerable = [r for r in per if r["type"] != "not_in_kb"]
    answered = [r for r in answerable if r["route"] == "answer"]
    missing = [r for r in per if r["type"] == "not_in_kb"]
    summary = {
        "n_answerable": len(answerable),
        "answer_rate": round(len(answered) / len(answerable), 3) if answerable else None,
        "correct_judge_over_answerable": round(
            sum(bool(r.get("correct_judge")) for r in answered) / len(answerable), 3
        )
        if answerable
        else None,
        "correct_judge_when_answered": rate(answered, "correct_judge"),
        "correct_proxy_when_answered": rate(answered, "correct_proxy"),
        "faithful_judge_when_answered": rate(answered, "faithful_judge"),
        "faithful_proxy_mean": round(sum(r["faithful_proxy"] for r in answered) / len(answered), 3)
        if answered
        else None,
        "citation_precision_mean": round(sum(r["citation_precision"] for r in answered) / len(answered), 3)
        if answered
        else None,
        "n_not_in_kb": len(missing),
        "not_in_kb_refusal_rate": round(
            sum(r["route"] in ("no_answer", "out_of_context") for r in missing) / len(missing), 3
        )
        if missing
        else None,
        "not_in_kb_hallucinated_answers": sum(r["route"] == "answer" for r in missing),
        "first_sentence_ms": summary_ms(lat_first),
        "hinglish_answer_rate": rate([r for r in answerable if r["lang"] == "hinglish"], "route", "answer"),
    }
    return {"summary": summary, "items": per, "llm": agent.router.status()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true", help="run model/chunking selection on dev")
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-answers", action="store_true")
    ap.add_argument("--judge", default="ollama:qwen3.5:latest")
    args = ap.parse_args()
    setup_logging()
    load_dotenv_file()
    settings = load_settings()
    items = load_jsonl(ROOT / "data" / "eval" / "rag_questions.jsonl")
    with_gold = [i for i in items if i["type"] != "not_in_kb"]

    if args.select:
        dev = [i for i in with_gold if i["split"] == "dev"]
        sel = selection(settings, dev)
        write_result("rag_selection", {"meta": run_meta(), **sel})
        return

    split_gold = [i for i in with_gold if i["split"] == args.split]
    retriever = build_retriever(settings)
    warm(retriever)
    ablation = {
        m: eval_retrieval(retriever, split_gold, m) for m in ("bm25", "dense", "hybrid", "hybrid_rerank")
    }
    for m, r in ablation.items():
        print(
            f"{m:<14} r@1={r['recall@1']} r@3={r['recall@3']} r@5={r['recall@5']} r@10={r['recall@10']} "
            f"mrr={r['mrr']} p50={r['latency_ms']['p50']}ms p95={r['latency_ms']['p95']}ms"
        )
    payload = {
        "meta": run_meta(
            {"embedder": settings.rag.embedder, "reranker": settings.rag.reranker, "split": args.split}
        ),
        "ablation": ablation,
    }
    if not args.no_answers:
        judge = Judge(args.judge, settings)
        answers = asyncio.run(eval_answers(settings, [i for i in items if i["split"] == args.split], judge))
        answers["judge"] = (
            f"{args.judge} (same provider as the answerer, different and larger model)"
            if judge.provider
            else "none: word-overlap proxy only"
        )
        payload["answers"] = answers
        payload["meta"]["llm"] = answers["llm"]
        print({k: v for k, v in answers["summary"].items()})
    write_result("rag_eval", payload)


if __name__ == "__main__":
    main()
