"""Voice-to-voice latency with real models, measured by a simulated caller over WebSocket.

Starts the server (default config unless overridden), then one caller speaks the 10 bench clips
(synthetic Kokoro speech) at real-time pace, `--rounds` times. Reports:
  - voice-to-voice from true speech end (client clock) and from server endpoint detection
  - the per-stage budget from the server's turn timestamps
Each run is appended to results/latency_runs.json under --label, so the optimisation loop keeps
before/after numbers. Example:
  python scripts/bench_latency.py --label baseline
  python scripts/bench_latency.py --label rerank_top10 --set rag.rerank_top_n=10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for loadtest/

from loadtest.client import SimCaller, load_wav
from loadtest.server_proc import ServerProcess, metric_value
from voiceagent.config import ROOT
from voiceagent.evalkit import RESULTS, run_meta, summary_ms

STAGES = [
    ("asr", None, "asr_final"),
    ("input_guard", "asr_final", "input_guard_done"),
    ("retrieval", "input_guard_done", "retrieval_done"),
    ("llm_first_token", "retrieval_done", "llm_first_token"),
    ("first_sentence", "llm_first_token", "first_sentence_ready"),
    ("output_guard", "first_sentence_ready", "output_guard_done"),
    ("tts_first_chunk", "output_guard_done", "tts_first_chunk"),
    ("send", "tts_first_chunk", "first_audio_sent"),
]


def clips(group: str = "bench") -> list[dict]:
    rows = [
        json.loads(x)
        for x in (ROOT / "data/audio/callers/manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return [r for r in rows if r["group"] == group]


async def run_calls(url: str, items: list[dict], rounds: int, user: str) -> list[dict]:
    out = []
    for rnd in range(rounds):
        c = SimCaller(url, f"{user}-{rnd:02d}")
        await c.connect()
        await c.wait_greeting()
        for it in items:
            rec = await c.speak(load_wav(ROOT / it["wav"]), it["speech_end_s"], it["text"])
            ok = await c.wait_turn_done(rec, timeout=60)
            out.append(
                {
                    "clip": it["id"],
                    "ok": ok,
                    "route": rec.route,
                    "transcript": rec.final_transcript,
                    "v2v_true_end_ms": rec.v2v_ms,
                    "server": rec.server,
                }
            )
            await asyncio.sleep(0.3)
        await c.close()
    return out


def budget(turns: list[dict]) -> dict:
    rows = {}
    for name, a, b in STAGES:
        vals = []
        for t in turns:
            tm = t["server"].get("timings_ms", {})
            if b in tm and (a is None or a in tm):
                vals.append(tm[b] - (tm[a] if a else 0.0))
        rows[name] = summary_ms(vals)
    hang = [t["server"].get("hangover_ms") for t in turns if t["server"].get("hangover_ms") is not None]
    rows["endpointing_hangover"] = summary_ms(hang)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides a.b=value")
    ap.add_argument("--env", nargs="*", default=[], help="extra env vars NAME=value")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    env = dict(e.split("=", 1) for e in args.env)
    if args.set:
        env["VA_OVERRIDES"] = ";".join(args.set)
    items = clips()
    with ServerProcess(args.port, env) as srv:
        health = srv.health()
        # warm-up call so model loading is not counted
        asyncio.run(run_calls(srv.ws, items[:2], 1, "warmup-caller"))
        t0 = time.time()
        turns = asyncio.run(run_calls(srv.ws, items, args.rounds, "bench-caller"))
        wall = time.time() - t0
        metrics = srv.metrics()
        health_after = srv.health()
    answered = [t for t in turns if t["ok"] and t["route"] == "answer"]
    v2v_true = [t["v2v_true_end_ms"] for t in answered if t["v2v_true_end_ms"] is not None]
    v2v_ep = [
        t["server"]["timings_ms"]["first_audio_sent"]
        for t in answered
        if "first_audio_sent" in t["server"].get("timings_ms", {})
    ]
    mem_load = (
        metric_value(metrics, "va_memory_load_seconds_sum"),
        metric_value(metrics, "va_memory_load_seconds_count"),
    )
    run = {
        "label": args.label,
        "note": args.note,
        "overrides": args.set,
        "env": {k: v for k, v in env.items() if "KEY" not in k},
        "meta": run_meta({"rounds": args.rounds, "wall_s": round(wall, 1)}),
        "server": {
            "llm": health["llm"],
            "models": health["models"],
            "guards": health["guards"],
            "state": health["state"]["backend"],
        },
        "llm_after": health_after["llm"],
        "n_turns": len(turns),
        "n_answered": len(answered),
        "routes": {r: sum(t["route"] == r for t in turns) for r in sorted({t["route"] for t in turns})},
        "v2v_true_end_ms": summary_ms(v2v_true),
        "v2v_endpoint_ms": summary_ms(v2v_ep),
        "budget_ms": budget(answered),
        "memory_load_ms_mean": round(1000 * mem_load[0] / mem_load[1], 2) if mem_load[1] else None,
        "turns": turns,
    }
    path = RESULTS / "latency_runs.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"runs": []}
    data["runs"] = [r for r in data["runs"] if r["label"] != args.label] + [run]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    b = run["budget_ms"]
    print(
        f"{args.label}: answered {len(answered)}/{len(turns)}  v2v(true end) p50={run['v2v_true_end_ms']['p50']} "
        f"p95={run['v2v_true_end_ms']['p95']}  v2v(endpoint) p50={run['v2v_endpoint_ms']['p50']}"
    )
    for k, v in b.items():
        print(f"  {k:<22} p50={v['p50']} p95={v['p95']}")
    misheard = [t for t in turns if t["route"] != "answer"]
    for t in misheard:
        print(f"  not answered: {t['clip']} route={t['route']} heard={t['transcript']!r}")


if __name__ == "__main__":
    main()
