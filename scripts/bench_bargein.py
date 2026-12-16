"""Barge-in stop latency: speech onset (client clock) to the server's `interrupt` message.

The client flushes its playback queue the moment `interrupt` arrives, so this is "speech onset to last
audio played" for a client with a flushable queue. Audio frames of the interrupted turn that still arrive
after the interrupt are counted (they would be dropped by the client).

Each trial: ask a question whose answer is long, wait until agent audio has played for --after seconds,
then speak another clip over it. Writes results/bargein.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for loadtest/

from loadtest.client import SimCaller, load_wav  # noqa: E402
from loadtest.server_proc import ServerProcess  # noqa: E402
from voiceagent.config import ROOT  # noqa: E402
from voiceagent.evalkit import run_meta, summary_ms, write_result  # noqa: E402

LONG_QUESTIONS = [
    "Tell me about the Annual 2999 plan and everything it includes.",
    "Explain how to port my number to Zyntel step by step.",
    "Tell me about the Postpaid 699 Family plan and its add-on SIMs.",
    "What does the Fair Use Policy say about unlimited calls and commercial use?",
]


async def trials(url: str, n: int, after_s: float) -> list[dict]:
    rows = [
        json.loads(x)
        for x in (ROOT / "data/audio/callers/manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    clips = [r for r in rows if r["group"] == "bench"]
    out = []
    c = SimCaller(url, "bargein-caller-01")
    await c.connect()
    await c.wait_greeting()
    for i in range(n):
        q = LONG_QUESTIONS[i % len(LONG_QUESTIONS)]
        rec = await c.say_text(q)
        t0 = time.monotonic()
        while rec.first_audio is None and time.monotonic() - t0 < 30:
            await asyncio.sleep(0.01)
        if rec.first_audio is None:
            out.append({"trial": i, "ok": False, "reason": "no agent audio", "route": rec.route})
            await c.wait_state("listening", 30)
            continue
        await asyncio.sleep(after_s)
        spoke_long_enough = c.state == "speaking"
        clip = clips[i % len(clips)]
        late_before = c.late_frames
        barge = await c.speak(load_wav(ROOT / clip["wav"]), clip["speech_end_s"], clip["text"])
        # The interrupt for the playing reply arrives while `barge` is the current turn.
        t1 = time.monotonic()
        while barge.interrupted_at is None and time.monotonic() - t1 < 10:
            await asyncio.sleep(0.005)
        done = await c.wait_turn_done(barge, timeout=60)
        intr = barge.interrupted_at
        out.append(
            {
                "trial": i,
                "ok": intr is not None and spoke_long_enough,
                "agent_was_speaking": spoke_long_enough,
                "stop_ms": None if intr is None else round((intr - barge.onset) * 1000, 1),
                "late_frames": c.late_frames - late_before,
                "second_turn_done": done,
                "second_turn_route": barge.route,
                "second_transcript": barge.final_transcript,
                "server_stop_ms": barge.server_stop_ms,
            }
        )
        print(out[-1])
        await asyncio.sleep(0.5)
    await c.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--after", type=float, default=1.0, help="seconds of agent audio before barging in")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    env = {"VA_OVERRIDES": ";".join(args.set)} if args.set else {}
    with ServerProcess(args.port, env) as srv:
        health = srv.health()
        rows = asyncio.run(trials(srv.ws, args.n, args.after))
    stops = [r["stop_ms"] for r in rows if r.get("ok")]
    result = {
        "meta": run_meta({"n": args.n, "after_s": args.after, "overrides": args.set}),
        "server": {"llm": health["llm"], "models": health["models"]},
        "audio_config": health.get("audio"),
        "stop_ms": summary_ms(stops),
        "server_stop_ms": summary_ms(
            [r["server_stop_ms"] for r in rows if r.get("ok") and r.get("server_stop_ms")]
        ),
        "n_ok": len(stops),
        "late_frames_total": sum(r.get("late_frames", 0) for r in rows),
        "trials": rows,
    }
    write_result("bargein", result)
    print(
        f"barge-in stop: p50={result['stop_ms']['p50']} ms p95={result['stop_ms']['p95']} ms (n={len(stops)})"
    )


if __name__ == "__main__":
    main()
