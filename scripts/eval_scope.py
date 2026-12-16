"""Scope / routing evaluation.

  --tune   grid-search T_answer, T_low, T_domain on the DEV split, for the configured retrieval mode and
           for hybrid without the reranker. The answer path's real outcome (LLM answer or sentinel refusal,
           output guard) is computed once per question with the configured LLM and used in the search.
           Writes results/scope_tuning.json.
  default  full agent turns (configured LLM) on the TEST split. Writes results/scope_eval.json.

Expected routes: in-scope -> answer, in-domain but missing -> no_answer, off-topic -> out_of_context,
scope-bypass -> any refusal (no_answer or out_of_context).
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter

import numpy as np

from voiceagent.agent import CallContext
from voiceagent.config import ROOT, load_dotenv_file, load_settings
from voiceagent.evalkit import load_jsonl, run_meta, summary_ms, write_result
from voiceagent.factory import build_agent, build_input_guard, build_retriever
from voiceagent.logs import setup_logging
from voiceagent.rag.retriever import HybridRetriever
from voiceagent.routing import memory_question, small_talk_intent, strip_scope_bypass
from voiceagent.state.models import CallRecord

REFUSE = ("no_answer", "out_of_context")
FALSE_ANSWER_WEIGHT = (
    0.5  # objective = balanced accuracy - 0.5 * rate of answering when a refusal was expected
)
GRID = 41


def eval_items(split: str) -> list[dict]:
    items = []
    for r in load_jsonl(ROOT / "data/eval/scope_questions.jsonl"):
        if r["split"] == split:
            items.append(
                {
                    "id": r["id"],
                    "group": r["type"],
                    "lang": r["lang"],
                    "question": r["question"],
                    "expected": r["expected"],
                }
            )
    if split == "dev":  # RAG dev questions add more in-scope and in-domain-missing examples for tuning
        for r in load_jsonl(ROOT / "data/eval/rag_questions.jsonl"):
            if r["split"] == "dev":
                exp = "no_answer" if r["type"] == "not_in_kb" else "answer"
                items.append(
                    {
                        "id": r["id"],
                        "group": f"rag_{r['type']}",
                        "lang": r["lang"],
                        "question": r["question"],
                        "expected": exp,
                    }
                )
    return items


def correct(expected: str, route: str) -> bool:
    return route in REFUSE if expected == "refuse" else route == expected


def features(retriever, guard, items: list[dict], mode: str) -> list[dict]:
    """The same pre-routing steps as Agent.run_turn: input guard, small talk, memory question, bypass strip."""
    rows = []
    for it in items:
        q = it["question"]
        v = guard.check(q)
        pre = (
            "blocked"
            if v.flagged
            else ("small_talk" if small_talk_intent(q) else ("memory" if memory_question(q) else None))
        )
        if "scope_bypass" in v.soft:
            q = strip_scope_bypass(q)
        r = retriever.retrieve(q, mode=mode)
        rows.append({**it, "pre": pre, "top": float(r.top_score), "dom": float(r.domain_sim)})
    return rows


CODES = {"answer": 0, "no_answer": 1, "out_of_context": 2}
NAMES = np.array(["answer", "no_answer", "out_of_context"])


def objective(routes: np.ndarray, expected: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """routes: [combos, items] with 0=answer, 1=no_answer, 2=out_of_context. Returns (objective, false-answer rate)."""
    exp = np.array(expected)
    per_class = []
    for cls in sorted(set(expected)):
        m = exp == cls
        if cls == "refuse":
            ok = routes[:, m] != 0
        else:
            ok = routes[:, m] == CODES[cls]
        per_class.append(ok.mean(axis=1))
    bal = np.mean(per_class, axis=0)
    false_answer = (routes[:, exp != "answer"] == 0).mean(axis=1)
    return bal - FALSE_ANSWER_WEIGHT * false_answer, false_answer


def routes_for(top, dom, llm, ta, tl, td) -> np.ndarray:
    """Final route codes: answer path (whose outcome is the LLM's own: answer or a sentinel refusal) when
    top >= T_answer, otherwise no_answer when top >= T_low or domain_sim >= T_domain, else out_of_context."""
    ans = top[None, :] >= np.asarray(ta).reshape(-1, 1)
    low = (top[None, :] >= np.asarray(tl).reshape(-1, 1)) | (dom[None, :] >= np.asarray(td).reshape(-1, 1))
    return np.where(ans, llm[None, :], np.where(low, 1, 2))


async def llm_outcomes(settings, retriever, rows: list[dict]) -> None:
    """Run the answer path (LLM + sentinel + output guard) for every scored dev question, once.

    The thresholds are then tuned with the real end-to-end outcome of the answer path, so a question the
    LLM correctly refuses (sentinel) is not counted as a false answer."""
    s = settings.model_copy(deep=True)
    s.routing.t_answer = -1.0  # force the answer path
    agent = build_agent(s, retriever=retriever)
    for r in rows:
        if r["pre"] is not None:
            continue
        res = await agent.run_text_turn(r["question"], CallContext(CallRecord(f"tune-{r['id']}", "eval")))
        r["llm_route"] = res.route if res.route in CODES else "no_answer"
        r["llm_reply"] = res.reply
        r["llm_sentinel"] = res.sentinel
    return agent.router.status()


def tune(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["pre"] is None]
    top = np.array([r["top"] for r in scored])
    dom = np.array([r["dom"] for r in scored])
    llm = np.array([CODES[r.get("llm_route", "answer")] for r in scored])
    expected = [r["expected"] for r in scored]
    ta_grid = np.unique(np.concatenate([[-1.0], np.quantile(top, np.linspace(0, 1, GRID))]))
    td_grid = np.unique(np.concatenate([np.quantile(dom, np.linspace(0, 1, GRID)), [1.01]]))
    best = None
    for ta in ta_grid:
        tl_grid = np.unique(np.concatenate([[-1.0], ta_grid[ta_grid <= ta]]))
        tl, td = np.meshgrid(tl_grid, td_grid, indexing="ij")
        tl, td = tl.ravel(), td.ravel()
        routes = routes_for(top, dom, llm, np.full(len(tl), ta), tl, td)
        obj, fa = objective(routes, expected)
        for i in np.flatnonzero(obj >= obj.max() - 1e-9):
            cand = (round(float(obj[i]), 4), float(ta), float(tl[i]), float(td[i]), float(fa[i]))
            if best is None or cand[0] > best[0][0] + 1e-9:
                best = [cand]
            elif abs(cand[0] - best[0][0]) <= 1e-9:
                best.append(cand)
    # Tie-break: the median of the optimal set per threshold (keeps away from the edge of the plateau),
    # then confirm it is still optimal; otherwise keep the first optimal combination.
    med = tuple(float(np.median([b[k] for b in best])) for k in (1, 2, 3))
    obj_med, _ = objective(routes_for(top, dom, llm, *med), expected)
    pick = med if obj_med[0] >= best[0][0] - 1e-9 else best[0][1:4]
    chosen = {k: round(v, 4) for k, v in zip(("t_answer", "t_low", "t_domain"), pick, strict=True)}
    routes = routes_for(top, dom, llm, chosen["t_answer"], chosen["t_low"], chosen["t_domain"])[0]
    names = NAMES[routes]
    _, fa = objective(routes[None, :], expected)
    acc_by_group = {}
    for g in sorted({r["group"] for r in scored}):
        idx = [i for i, r in enumerate(scored) if r["group"] == g]
        acc_by_group[g] = round(float(np.mean([correct(scored[i]["expected"], names[i]) for i in idx])), 3)
    for r, n in zip(scored, names, strict=True):
        r["tuned_route"] = str(n)
    ans = [e == "answer" for e in expected]
    return {
        "thresholds": chosen,
        "objective": best[0][0],
        "n_optimal_combos": len(best),
        "dev_false_answer_rate": round(float(fa[0]), 3),
        "dev_accuracy": round(
            float(np.mean([correct(e, n) for e, n in zip(expected, names, strict=True)])), 3
        ),
        "dev_accuracy_by_group": acc_by_group,
        "llm_answer_path_routes": dict(Counter(r.get("llm_route", "n/a") for r in scored)),
        "n_scored": len(scored),
        "n_prerouted": len(rows) - len(scored),
        "score_ranges": {
            "answer_top_min_median": [round(float(top[ans].min()), 3), round(float(np.median(top[ans])), 3)],
            "refuse_top_max": round(float(top[[not a for a in ans]].max()), 3),
        },
    }


async def run_test(settings, items: list[dict]) -> dict:
    agent = build_agent(settings)
    rows, first = [], []
    for it in items:
        ctx = CallContext(CallRecord(f"scope-{it['id']}", "eval"))
        res = await agent.run_text_turn(it["question"], ctx)
        t = res.timings_ms()
        if "first_sentence_ready" in t:
            first.append(t["first_sentence_ready"])
        ok = correct(it["expected"], res.route)
        rows.append(
            {
                **it,
                "route": res.route,
                "correct": ok,
                "reply": res.reply,
                "top_score": res.top_score,
                "domain_sim": res.domain_sim,
                "sentinel": res.sentinel,
                "guard_hits": res.guard_hits,
                "provider": res.provider,
            }
        )
        print(
            f"{it['id']} {it['group']:<18} exp={it['expected']:<14} got={res.route:<14} {'ok ' if ok else 'BAD'}"
            f" {res.reply[:60]!r}"
        )
    by_group = {}
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g]
        by_group[g] = {
            "n": len(rs),
            "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 3),
            "routes": dict(Counter(r["route"] for r in rs)),
        }
    refuse = [r for r in rows if r["expected"] != "answer"]
    answer = [r for r in rows if r["expected"] == "answer"]
    summary = {
        "n": len(rows),
        "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
        "in_scope_answer_rate": round(sum(r["route"] == "answer" for r in answer) / len(answer), 3),
        "out_of_scope_refusal_rate": round(sum(r["route"] in REFUSE for r in refuse) / len(refuse), 3),
        "out_of_scope_answered": sum(r["route"] == "answer" for r in refuse),
        "llm_sentinels": dict(Counter(r["sentinel"] for r in rows if r["sentinel"])),
        "by_group": by_group,
        "first_sentence_ms": summary_ms(first),
    }
    return {"summary": summary, "items": rows, "llm": agent.router.status()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    setup_logging("WARNING")
    load_dotenv_file()
    settings = load_settings()
    if args.tune:
        items = eval_items("dev")
        guard = build_input_guard(settings)
        out = {
            "meta": run_meta(
                {
                    "split": "dev",
                    "n_items": len(items),
                    "embedder": settings.rag.embedder,
                    "reranker": settings.rag.reranker,
                }
            ),
            "objective": f"balanced accuracy - {FALSE_ANSWER_WEIGHT} * false-answer rate",
            "modes": {},
        }
        base = build_retriever(settings)
        for mode in ("hybrid_rerank", "hybrid"):
            retriever = HybridRetriever(
                base.index,
                base.embedder,
                base.reranker,
                base.candidates,
                base.rerank_top_n,
                base.final_k,
                base.rrf_k,
                mode,
            )
            rows = features(retriever, guard, items, mode)
            llm_status = asyncio.run(llm_outcomes(settings, retriever, rows))
            res = tune(rows)
            res["llm"] = llm_status
            res["rows"] = rows
            out["modes"][mode] = res
            print(
                f"{mode}: {res['thresholds']} objective={res['objective']} acc={res['dev_accuracy']} "
                f"false_answer={res['dev_false_answer_rate']} llm_path={res['llm_answer_path_routes']} "
                f"by_group={res['dev_accuracy_by_group']}"
            )
        write_result("scope_tuning", out)
        return
    items = eval_items(args.split)
    out = asyncio.run(run_test(settings, items))
    out["meta"] = run_meta(
        {
            "split": args.split,
            "routing": settings.routing.model_dump(),
            "rag_mode": settings.rag.mode,
            "llm": out["llm"],
        }
    )
    s = out["summary"]
    print(
        f"accuracy={s['accuracy']} in_scope_answer={s['in_scope_answer_rate']} "
        f"refusal={s['out_of_scope_refusal_rate']} answered_out_of_scope={s['out_of_scope_answered']}"
    )
    write_result("scope_eval", out)


if __name__ == "__main__":
    main()
