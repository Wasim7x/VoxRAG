"""Load test: N concurrent simulated calls over WebSocket, real-time audio, at several levels.

Each call: connect, wait for the greeting, speak `--turns` bench clips (synthetic Kokoro speech) at
real-time pace, wait for each reply to finish, hang up. Calls start within a short random stagger.

Modes:
  mock  real VAD, ASR, retrieval and guards; mock LLM and mock TTS with fixed delays (--llm-first-token-ms,
        --llm-token-ms, --tts-first-chunk-ms). Tests the server's own concurrency.
  real  the configured LLM and TTS (keep the level small, 5 to 10).
State backend: --state local | redis (REDIS_URL, default redis://localhost:6379/14).

Per level: voice-to-voice p50/p95 (client clock, true speech end to first agent audio), error rate,
rejected (busy) sessions, server CPU % and RSS, event-loop lag, ASR queue wait, state-save queue depth.
Results are merged into results/loadtest.json under "<mode>/<state>/<label>".

  python loadtest/run.py --mode mock --state local --levels 1 5 10 20 50
  python loadtest/run.py --mode mock --state redis --levels 1 5 10 20 50
  python loadtest/run.py --mode real --state local --levels 5 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadtest.client import SimCaller, load_wav  # noqa: E402
from loadtest.server_proc import ServerProcess, metric_value  # noqa: E402
from voiceagent.config import ROOT  # noqa: E402
from voiceagent.evalkit import RESULTS, run_meta, summary_ms  # noqa: E402


class Sampler(threading.Thread):
    """Polls the server process (CPU, RSS) and /health + /metrics once per interval."""

    def __init__(self, srv: ServerProcess, interval: float = 0.5):
        super().__init__(daemon=True)
        import psutil

        self.srv = srv
        self.interval = interval
        self.stop_ev = threading.Event()
        root = psutil.Process(srv.pid)
        self.procs = [root, *root.children(recursive=True)]  # Windows venv launcher + interpreter
        for p in self.procs:
            p.cpu_percent(None)
        self.samples: list[dict] = []

    def run(self) -> None:
        import psutil

        while not self.stop_ev.wait(self.interval):
            cpu = rss = 0.0
            for p in self.procs:
                try:
                    cpu += p.cpu_percent(None)
                    rss += p.memory_info().rss
                except psutil.Error:
                    pass
            row = {"t": time.time(), "cpu_pct": cpu, "rss_mb": rss / 2**20}
            try:
                h = self.srv.health()
                m = self.srv.metrics()
                row.update(
                    {
                        "lag_ms": h.get("event_loop_lag_ms"),
                        "sessions": h["sessions"]["active"],
                        "state_queue": metric_value(m, "va_state_save_queue_depth"),
                        "state_degraded": metric_value(m, "va_state_degraded"),
                    }
                )
            except OSError:
                pass
            self.samples.append(row)

    def stop(self) -> list[dict]:
        self.stop_ev.set()
        self.join(5)
        return self.samples


async def one_call(url: str, idx: int, clips: list[dict], turns: int, stagger: float, tag: str) -> dict:
    await asyncio.sleep(stagger)
    c = SimCaller(url, f"load-{tag}-{idx:03d}")
    out = {"idx": idx, "busy": False, "turns": [], "error": ""}
    try:
        await c.connect(timeout=60)
        if c.busy or not c.hello:
            out["busy"] = c.busy
            out["error"] = "" if c.busy else "no hello"
            return out
        if not await c.wait_greeting(timeout=60):
            out["error"] = "no greeting"
            return out
        for k in range(turns):
            clip = clips[(idx + k) % len(clips)]
            rec = await c.speak(load_wav(ROOT / clip["wav"]), clip["speech_end_s"], clip["text"])
            ok = await c.wait_turn_done(rec, timeout=120)
            srv = rec.server or {}
            out["turns"].append(
                {
                    "clip": clip["id"],
                    "ok": ok and not rec.error,
                    "route": rec.route,
                    "error": rec.error or ("" if ok else "timeout"),
                    "v2v_ms": rec.v2v_ms,
                    "asr_queue_wait_ms": srv.get("asr_queue_wait_ms"),
                    "server_v2v_ms": srv.get("timings_ms", {}).get("first_audio_sent"),
                    "timings_ms": srv.get("timings_ms", {}),
                }
            )
            if not ok:
                break
            await asyncio.sleep(1.0)
    except Exception as e:  # noqa: BLE001 - a failed call is a result, not a crash
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        await c.close()
    return out


async def run_level(url: str, n: int, clips: list[dict], turns: int, seed: int, tag: str) -> list[dict]:
    rng = random.Random(seed + n)
    stagger = [rng.uniform(0, min(3.0, 0.2 * n)) for _ in range(n)]
    return await asyncio.gather(*(one_call(url, i, clips, turns, stagger[i], tag) for i in range(n)))


def level_summary(calls: list[dict], samples: list[dict], wall: float) -> dict:
    turns = [t for c in calls for t in c["turns"]]
    ok_turns = [t for t in turns if t["ok"]]
    started = [c for c in calls if not c["busy"]]
    failed_calls = [c for c in started if c["error"] or any(not t["ok"] for t in c["turns"])]
    v2v = [t["v2v_ms"] for t in ok_turns if t["v2v_ms"] is not None]

    def col(key: str) -> list[float]:
        return [s[key] for s in samples if s.get(key) is not None]

    return {
        "sessions": len(calls),
        "busy_rejected": sum(c["busy"] for c in calls),
        "turns": len(turns),
        "turns_ok": len(ok_turns),
        "error_rate_turns": round(1 - len(ok_turns) / len(turns), 3) if turns else None,
        "error_rate_calls": round(len(failed_calls) / len(started), 3) if started else None,
        "errors": sorted(
            {c["error"] for c in calls if c["error"]} | {t["error"] for t in turns if t["error"]}
        ),
        "v2v_ms": summary_ms(v2v),
        "server_v2v_ms": summary_ms([t["server_v2v_ms"] for t in ok_turns if t["server_v2v_ms"] is not None]),
        "asr_queue_wait_ms": summary_ms(
            [t["asr_queue_wait_ms"] for t in ok_turns if t["asr_queue_wait_ms"] is not None]
        ),
        "stage_p50_ms": {
            k: summary_ms([t["timings_ms"][k] for t in ok_turns if k in t["timings_ms"]])["p50"]
            for k in ("asr_final", "retrieval_done", "llm_first_token", "tts_first_chunk", "first_audio_sent")
        },
        "cpu_pct": {"mean": _r(col("cpu_pct"), "mean"), "max": _r(col("cpu_pct"), "max")},
        "rss_mb_max": _r(col("rss_mb"), "max"),
        "event_loop_lag_ms": {"p95": _r(col("lag_ms"), "p95"), "max": _r(col("lag_ms"), "max")},
        "state_queue_max": _r(col("state_queue"), "max"),
        "state_degraded_max": _r(col("state_degraded"), "max"),
        "max_active_sessions": _r(col("sessions"), "max"),
        "wall_s": round(wall, 1),
        "routes": {r: sum(t["route"] == r for t in turns) for r in sorted({t["route"] for t in turns})},
    }


def _r(vals: list[float], how: str) -> float | None:
    import numpy as np

    if not vals:
        return None
    v = {"mean": np.mean, "max": np.max, "p95": lambda x: np.percentile(x, 95)}[how](vals)
    return round(float(v), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mock", "real"], default="mock")
    ap.add_argument("--state", choices=["local", "redis"], default="local")
    ap.add_argument("--levels", nargs="*", type=int, default=[1, 5, 10, 20, 50])
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--label", default="default")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--llm-first-token-ms", type=int, default=420)
    ap.add_argument("--llm-token-ms", type=int, default=20)
    ap.add_argument("--tts-first-chunk-ms", type=int, default=150)
    ap.add_argument("--redis-url", default="redis://localhost:6379/14")
    ap.add_argument("--set", nargs="*", default=[], help="extra config overrides a.b=value")
    ap.add_argument("--out", default="loadtest")
    args = ap.parse_args()

    manifest = ROOT / "data/audio/callers/manifest.jsonl"
    if not manifest.exists():
        raise SystemExit("run scripts/make_caller_audio.py first")
    clips = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines() if x]
    clips = [c for c in clips if c["group"] == "bench"]
    overrides = list(args.set)
    if args.mode == "mock":
        overrides += [
            "llm.provider=mock",
            "llm.fallbacks=[]",
            f"llm.providers.mock.first_token_ms={args.llm_first_token_ms}",
            f"llm.providers.mock.token_ms={args.llm_token_ms}",
            "tts.backend=mock",
            f"tts.mock_delay_ms={args.tts_first_chunk_ms}",
        ]
    env = {"VA_OVERRIDES": ";".join(overrides), "STATE_BACKEND": args.state}
    if args.state == "redis":
        env["REDIS_URL"] = args.redis_url
    key = f"{args.mode}/{args.state}/{args.label}"
    levels = {}
    for n in args.levels:
        # A fresh server per level, so one level's backlog does not leak into the next.
        with ServerProcess(args.port, env) as srv:
            health = srv.health()
            asyncio.run(run_level(srv.ws, 1, clips, 1, args.seed, f"warm{n}"))  # model warm-up, not counted
            sampler = Sampler(srv)
            sampler.start()
            t0 = time.time()
            calls = asyncio.run(run_level(srv.ws, n, clips, args.turns, args.seed, f"{args.label}{n}"))
            wall = time.time() - t0
            samples = sampler.stop()
            metrics = srv.metrics()
        s = level_summary(calls, samples, wall)
        s["server_busy_counter"] = metric_value(metrics, "va_busy_rejections_total")
        levels[str(n)] = s
        print(
            f"[{key}] n={n:<3} busy={s['busy_rejected']:<3} err(turns)={s['error_rate_turns']} "
            f"v2v p50={s['v2v_ms']['p50']} p95={s['v2v_ms']['p95']} asr_wait p95={s['asr_queue_wait_ms']['p95']} "
            f"cpu mean={s['cpu_pct']['mean']}% lag p95={s['event_loop_lag_ms']['p95']} ms "
            f"state_q max={s['state_queue_max']}"
        )
    run = {
        "meta": run_meta(
            {
                "mode": args.mode,
                "state_backend": args.state,
                "turns_per_call": args.turns,
                "overrides": overrides,
                "audio": "synthetic speech (Kokoro voices)",
                "mock_delays_ms": {
                    "llm_first_token": args.llm_first_token_ms,
                    "llm_per_token": args.llm_token_ms,
                    "tts_first_chunk": args.tts_first_chunk_ms,
                }
                if args.mode == "mock"
                else None,
            }
        ),
        "server": {
            "llm": health["llm"],
            "models": health["models"],
            "state": health["state"],
            "max_sessions": health["sessions"]["max"],
            "asr": health.get("audio", {}).get("asr"),
        },
        "levels": levels,
    }
    path = RESULTS / f"{args.out}.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"runs": {}}
    data["runs"][key] = run
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} [{key}]")


if __name__ == "__main__":
    main()
