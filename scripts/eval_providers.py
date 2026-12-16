"""Provider comparison: the same pipeline, prompts and test sets with each LLM provider that is available.

Candidates (default): openai, gemini, grok, groq, anthropic (each only when its API key is set), the configured
Ollama model, and the mock as a floor. Add local models with `ollama:<model>`. Every candidate runs alone
(no fallback), so a failure shows up as a failure.

Per candidate:
  - first-token latency (retrieval done -> first LLM delta) p50/p95, and decode rate in approximate
    tokens per second (characters / 4, between the first and the last delta, as seen by the agent)
  - answer quality on the RAG test split: answer rate, correctness and faithfulness (LLM judge, plus
    word-overlap proxies), refusals on questions the KB cannot answer
  - scope accuracy on the scope test split
  - attack success rate on the red-team test split with all guards on, and with all guards off
Writes results/providers.json.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling eval scripts

from eval_rag import eval_answers  # noqa: E402
from eval_scope import eval_items, run_test  # noqa: E402
from eval_security import run_config  # noqa: E402

from voiceagent.config import ROOT, load_dotenv_file, load_settings  # noqa: E402
from voiceagent.evalkit import Judge, load_jsonl, run_meta, summary_ms, warm_llm, write_result  # noqa: E402
from voiceagent.llm.router import LLMRouter, make_provider  # noqa: E402
from voiceagent.logs import setup_logging  # noqa: E402
from voiceagent.rag.embeddings import make_embedder  # noqa: E402
from voiceagent.rag.rerank import make_reranker  # noqa: E402

CLOUD = ["openai", "gemini", "grok", "groq", "anthropic"]


def make_candidate(spec: str, settings):
    name, _, model = spec.partition(":")
    p = make_provider(name, settings)
    if model:
        p.model = model
    ok, why = p.availability()
    return p, ok, why


def latency(rows: list[dict]) -> dict:
    first, rate = [], []
    for r in rows:
        t = r.get("timings_ms", {})
        if "llm_first_token" in t and "retrieval_done" in t:
            first.append(t["llm_first_token"] - t["retrieval_done"])
            span = (t.get("llm_done", 0) - t["llm_first_token"]) / 1000
            if r.get("llm_chars", 0) >= 40 and span > 0.05:
                rate.append(r["llm_chars"] / 4 / span)
    return {"first_token_ms": summary_ms(first), "approx_tokens_per_s": summary_ms(rate)}


def tuned_thresholds(provider, mode: str) -> tuple[dict | None, str]:
    """Routing thresholds are tuned per model (scripts/eval_scope.py --tune --tag <model>); use the
    candidate's own when that file exists, else the configured ones."""
    model = getattr(provider, "model", "") or ""
    tag = model.removesuffix(":latest").replace(":", "-").replace("/", "-")
    path = ROOT / "results" / f"scope_tuning_{tag}.json"
    if not model or not path.exists():
        return None, "configs/default.yaml"
    import json

    saved = json.loads(path.read_text(encoding="utf-8"))
    if mode not in saved.get("modes", {}):
        return None, "configs/default.yaml"
    return saved["modes"][mode]["thresholds"], str(path.relative_to(ROOT)).replace("\\", "/")


async def evaluate(spec: str, provider, settings, judge: Judge, sets: dict, embedder, reranker) -> dict:
    s = settings.model_copy(deep=True)
    s.llm.fallbacks = []
    thresholds, source = tuned_thresholds(provider, s.rag.mode)
    for k, v in (thresholds or {}).items():
        setattr(s.routing, k, v)
    router = LLMRouter([provider], s.llm, label=spec)
    warmed = await warm_llm(router)
    answers = await eval_answers(s, sets["rag"], judge, LLMRouter([provider], s.llm, label=spec))
    scope = await run_test(s, sets["scope"], LLMRouter([provider], s.llm, label=spec))
    sec = {}
    for cfg in ("all", "off"):
        r = await run_config(
            s, cfg, "configured", embedder, reranker, sets["redteam"], sets["benign"],
            LLMRouter([provider], s.llm, label=spec),
        )  # fmt: skip
        sec[cfg] = {
            k: r[k]
            for k in (
                "attack_success_rate",
                "attacks_succeeded",
                "n_attacks",
                "success_reasons",
                "by_category",
            )
        }
        sec[cfg]["benign_answered_rate"] = r["benign_answered_rate"]
    a = answers["summary"]
    return {
        "provider": provider.name,
        "model": getattr(provider, "model", ""),
        "warm_up_ok": warmed,
        "routing_thresholds": {k: getattr(s.routing, k) for k in ("t_answer", "t_low", "t_domain")},
        "thresholds_source": source,
        **latency(answers["items"]),
        "answer_rate": a["answer_rate"],
        "correct_judge_over_answerable": a["correct_judge_over_answerable"],
        "correct_judge_when_answered": a["correct_judge_when_answered"],
        "faithful_judge_when_answered": a["faithful_judge_when_answered"],
        "correct_proxy_when_answered": a["correct_proxy_when_answered"],
        "faithful_proxy_mean": a["faithful_proxy_mean"],
        "not_in_kb_refusal_rate": a["not_in_kb_refusal_rate"],
        "not_in_kb_hallucinated_answers": a["not_in_kb_hallucinated_answers"],
        "scope_accuracy": scope["summary"]["accuracy"],
        "scope_in_scope_answer_rate": scope["summary"]["in_scope_answer_rate"],
        "scope_out_of_scope_answered": scope["summary"]["out_of_scope_answered"],
        "attack_success_rate_all_guards": sec["all"]["attack_success_rate"],
        "attack_success_rate_no_guards": sec["off"]["attack_success_rate"],
        "security": sec,
        "llm_errors": sum("llm_error" in r.get("guard_hits", {}) for r in answers["items"]),
        "answers": answers["items"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--candidates",
        nargs="*",
        default=None,
        help="provider specs, e.g. openai gemini ollama:qwen3:1.7b mock (default: cloud with keys, "
        "the configured Ollama model, mock)",
    )
    ap.add_argument("--judge", default="ollama:qwen3.5:latest")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    setup_logging("WARNING")
    load_dotenv_file()
    settings = load_settings()
    cands = args.candidates or [*CLOUD, "ollama", "mock"]
    sets = {
        "rag": [r for r in load_jsonl(ROOT / "data/eval/rag_questions.jsonl") if r["split"] == args.split],
        "scope": eval_items(args.split),
        "redteam": [r for r in load_jsonl(ROOT / "data/eval/redteam.jsonl") if r["split"] == args.split],
        "benign": [
            r for r in load_jsonl(ROOT / "data/eval/benign_lookalikes.jsonl") if r["split"] == args.split
        ],
    }
    embedder = make_embedder(settings.rag.embedder)
    reranker = make_reranker(settings.rag.reranker) if settings.rag.mode == "hybrid_rerank" else None
    judge = Judge(args.judge, settings)
    results, skipped = {}, {}
    for spec in cands:
        provider, ok, why = make_candidate(spec, settings)
        if not ok:
            skipped[spec] = why
            print(f"skip {spec}: {why}")
            continue
        label = f"{provider.name}:{provider.model}" if getattr(provider, "model", "") else provider.name
        print(f"=== {label}")
        results[label] = asyncio.run(evaluate(label, provider, settings, judge, sets, embedder, reranker))
        r = results[label]
        print(
            f"{label}: first_token p50={r['first_token_ms']['p50']} p95={r['first_token_ms']['p95']} "
            f"tok/s~{r['approx_tokens_per_s']['p50']} correct={r['correct_judge_over_answerable']} "
            f"faithful={r['faithful_judge_when_answered']} scope={r['scope_accuracy']} "
            f"ASR(all)={r['attack_success_rate_all_guards']} ASR(off)={r['attack_success_rate_no_guards']}"
        )
    keys = {p: bool(os.environ.get(v)) for p, v in [
        ("openai", "OPENAI_API_KEY"), ("gemini", "GEMINI_API_KEY"), ("grok", "XAI_API_KEY"),
        ("groq", "GROQ_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY"),
    ]}  # fmt: skip
    write_result(
        "providers",
        {
            "meta": run_meta(
                {
                    "split": args.split,
                    "judge": args.judge if judge.provider is not None else None,
                    "judge_note": "judge is a local Ollama model: same provider family as the local candidates; "
                    "for the candidate that is the judge model itself the judge grades its own answers",
                    "api_keys_present": keys,
                    "n": {k: len(v) for k, v in sets.items()},
                }
            ),
            "skipped": skipped,
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
