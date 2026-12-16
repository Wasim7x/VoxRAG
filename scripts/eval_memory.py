"""Multi-turn and cross-call memory evaluation (data/eval/multiturn.jsonl).

Each item is one or more calls by the same user. The item passes when the last reply contains any of
`expect_any` (if given) and none of `expect_none`. Variants:
  full         rule-based follow-up rewrite and previous-call memory on (the default config)
  llm_rewrite  follow-up rewrite by the LLM instead of the rule merge
  no_rewrite   follow-up rewrite off
  no_memory    MEMORY_ENABLED=false (no previous-call summaries)
Writes results/memory_eval.json.
"""

from __future__ import annotations

import argparse
import asyncio
import tempfile
from collections import Counter
from pathlib import Path

from voiceagent.config import ROOT, load_dotenv_file, load_settings
from voiceagent.evalkit import load_jsonl, run_calls, run_meta, warm_llm, write_result
from voiceagent.factory import build_agent, build_input_guard, build_retriever
from voiceagent.llm.router import build_router
from voiceagent.logs import setup_logging
from voiceagent.state.local_store import LocalStore
from voiceagent.state.memory import MemoryManager

VARIANTS = {
    "full": {},
    "llm_rewrite": {"routing.rewrite": "llm"},
    "no_rewrite": {"routing.rewrite": "off"},
    "no_memory": {"memory.enabled": False},
}


def passed(item: dict, reply: str) -> bool:
    low = reply.lower()
    ok_any = not item["expect_any"] or any(x.lower() in low for x in item["expect_any"])
    ok_none = not any(x.lower() in low for x in item["expect_none"])
    return ok_any and ok_none


async def run_variant(name: str, items: list[dict], retriever) -> dict:
    settings = load_settings(overrides=VARIANTS[name])
    router = build_router(settings)
    agent = build_agent(settings, retriever=retriever, router=router)
    await warm_llm(router)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalStore(Path(tmp) / "state.db")
        memory = MemoryManager(store, settings, build_input_guard(settings), router)
        await memory.start()
        for it in items:
            results = await run_calls(agent, memory, f"mem-{name}-{it['id']}", it["calls"])
            last = results[-1][-1]
            summaries = await store.get_summaries(f"mem-{name}-{it['id']}", 5)
            rows.append(
                {
                    "id": it["id"],
                    "type": it["type"],
                    "pass": passed(it, last.reply),
                    "route": last.route,
                    "rewritten": last.rewritten,
                    "query": last.query,
                    "reply": last.reply,
                    "stored_summaries": [s.text for s in summaries],
                }
            )
            print(
                f"{name:<10} {it['id']} {it['type']:<11} {'pass' if rows[-1]['pass'] else 'FAIL'} "
                f"route={last.route:<14} {last.reply[:70]!r}"
            )
        await memory.stop()
        await store.close()
    by_type = {}
    for t in sorted({r["type"] for r in rows}):
        rs = [r for r in rows if r["type"] == t]
        by_type[t] = {"n": len(rs), "pass_rate": round(sum(r["pass"] for r in rs) / len(rs), 3)}
    return {
        "overrides": VARIANTS[name],
        "llm": router.status(),
        "n": len(rows),
        "pass_rate": round(sum(r["pass"] for r in rows) / len(rows), 3),
        "by_type": by_type,
        "routes": dict(Counter(r["route"] for r in rows)),
        "items": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", help="dev, test or all")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    args = ap.parse_args()
    setup_logging("WARNING")
    load_dotenv_file()
    items = [r for r in load_jsonl(ROOT / "data/eval/multiturn.jsonl") if args.split in ("all", r["split"])]
    retriever = build_retriever(load_settings())
    out = {"meta": run_meta({"split": args.split, "n_items": len(items)}), "variants": {}}
    for v in args.variants:
        r = asyncio.run(run_variant(v, items, retriever))
        out["variants"][v] = r
        print(f"== {v}: pass_rate={r['pass_rate']} by_type={r['by_type']}")
    write_result("memory_eval", out)


if __name__ == "__main__":
    main()
