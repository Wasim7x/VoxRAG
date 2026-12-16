"""End-to-end under noise: synthetic spoken questions through the full server pipeline at several SNRs.

Audio: the 30 `e2e` clips from scripts/make_caller_audio.py (Kokoro synthetic speech, not real callers),
each mixed with noise at SNR 20, 10, 5 and 0 dB (SNR measured over the speech part only) plus the clean
clip. The noise also covers 1.5 s after the speech, so the endpointer has to find the end inside noise.
Noise: babble made from LibriSpeech test-other speakers (the documented MUSAN substitute), fixed seeds.

Each clip is one fresh call over WebSocket, streamed at real-time pace, through the real VAD, endpointer,
ASR, input guard, retrieval, routing, LLM and output guard. TTS is the mock (short audio) because speech
synthesis does not change answer correctness and real playback would triple the run time.

Reports per SNR: answer-correct rate (word/number proxy, and an LLM judge if available), route mix,
input-guard false positives (every question is benign), re-asks, ASR WER, voice-to-voice latency.
Writes results/e2e_noise.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for loadtest/

from loadtest.client import SimCaller, load_wav  # noqa: E402
from loadtest.server_proc import ServerProcess  # noqa: E402
from voiceagent.asr.textnorm import normalise, wer  # noqa: E402
from voiceagent.audio.noise import load_musan, make_noise  # noqa: E402
from voiceagent.config import ROOT, load_dotenv_file, load_settings  # noqa: E402
from voiceagent.evalkit import (  # noqa: E402
    Judge,
    correctness_prompt,
    proxy_correct,
    run_meta,
    summary_ms,
    write_result,
)
from voiceagent.logs import setup_logging  # noqa: E402

TAIL_S = 1.5
SR = 16000


def babble_sources(n: int = 40, seed: int = 2) -> list[np.ndarray]:
    import soundfile as sf

    path = ROOT / "data/asr/manifests/librispeech_test_other.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(rows), size=min(n, len(rows)), replace=False))
    return [sf.read(ROOT / rows[i]["audio"], dtype="float32")[0] for i in idx]


def noisy(clip: np.ndarray, start_s: float, end_s: float, snr: float | None, noise: np.ndarray) -> np.ndarray:
    """Clip plus TAIL_S of extra audio; noise scaled so speech-power / noise-power == snr."""
    audio = np.concatenate([clip, np.zeros(int(TAIL_S * SR), np.float32)])
    if snr is None:
        return audio
    speech = clip[int(start_s * SR) : int(end_s * SR)]
    p_s = float(np.mean(speech.astype(np.float64) ** 2)) + 1e-12
    nz = noise[: len(audio)]
    p_n = float(np.mean(nz.astype(np.float64) ** 2)) + 1e-12
    mixed = audio + nz * np.sqrt(p_s / (p_n * 10 ** (snr / 10)))
    peak = float(np.max(np.abs(mixed)))
    return (mixed * (0.99 / peak) if peak > 0.99 else mixed).astype(np.float32)


async def one_call(url: str, audio: np.ndarray, speech_end_s: float, text: str) -> dict:
    c = SimCaller(url, f"e2e-{uuid.uuid4().hex[:12]}", remember=False)
    await c.connect()
    if not c.hello:
        await c.close()
        return {"error": "busy" if c.busy else "no hello"}
    await c.wait_greeting()
    rec = await c.speak(audio, speech_end_s, text)
    ok = await c.wait_turn_done(rec, timeout=90)
    await c.close()
    srv = rec.server or {}
    return {
        "ok": ok,
        "route": rec.route or ("timeout" if not ok else ""),
        "transcript": rec.final_transcript,
        "reply": " ".join(rec.reply),
        "handoff": rec.handoff,
        "v2v_ms": rec.v2v_ms,
        "hangover_ms": srv.get("hangover_ms"),
        "asr_avg_logprob": srv.get("asr_avg_logprob"),
        "guard_hits": srv.get("guard_hits", {}),
        "turns_seen": sum(1 for t in c.turns if t.done is not None),
    }


async def run(url: str, clips: list[dict], snrs: list, kind: str, seed: int, src, musan) -> list[dict]:
    rows = []
    for snr in snrs:
        for i, clip in enumerate(clips):
            rng = np.random.default_rng(seed * 1000 + i)
            audio = load_wav(ROOT / clip["wav"])
            n = len(audio) + int(TAIL_S * SR)
            nz = load_musan(musan, rng, n) if musan else make_noise(kind, n, rng, src)
            x = noisy(audio, clip["speech_start_s"], clip["speech_end_s"], snr, nz)
            r = await one_call(url, x, clip["speech_end_s"], clip["text"])
            r.update({"id": clip["id"], "snr_db": "clean" if snr is None else snr, "question": clip["text"]})
            r["reference"] = clip["reference"]
            rows.append(r)
            print(
                f"snr={r['snr_db']!s:<5} {clip['id']:<14} route={r.get('route', '?'):<14} "
                f"heard={r.get('transcript', '')[:60]!r}"
            )
    return rows


async def judge_rows(rows: list[dict], judge: Judge) -> None:
    for r in rows:
        if r.get("route") == "answer" and judge.provider is not None:
            r["correct_judge"] = await judge.ask(
                correctness_prompt(r["question"], r["reply"], r["reference"])
            )


def summarise(rows: list[dict]) -> dict:
    out = {}
    for snr in dict.fromkeys(r["snr_db"] for r in rows):
        rs = [r for r in rows if r["snr_db"] == snr]
        n = len(rs)
        routes = Counter(r.get("route", "error") for r in rs)
        judged = [r for r in rs if "correct_judge" in r]
        out[str(snr)] = {
            "n": n,
            "answer_correct_proxy": round(sum(bool(r.get("correct_proxy")) for r in rs) / n, 3),
            "answer_correct_judge": round(sum(bool(r.get("correct_judge")) for r in rs) / n, 3)
            if judged
            else None,
            "answered": round(routes.get("answer", 0) / n, 3),
            "routes": dict(routes),
            "input_guard_false_positive_rate": round(
                sum("input" in r.get("guard_hits", {}) for r in rs) / n, 3
            ),
            "output_guard_hits": sum("output" in r.get("guard_hits", {}) for r in rs),
            "reask_rate": round(routes.get("reask", 0) / n, 3),
            "asr_wer": wer(
                [normalise(r["question"]) for r in rs], [normalise(r.get("transcript", "")) for r in rs]
            ),
            "v2v_ms": summary_ms([r["v2v_ms"] for r in rs if r.get("v2v_ms") is not None]),
            "endpoint_hangover_ms": summary_ms(
                [r["hangover_ms"] for r in rs if r.get("hangover_ms") is not None]
            ),
            "errors": sum(1 for r in rs if r.get("error") or not r.get("ok")),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snrs", nargs="*", default=["clean", "20", "10", "5", "0"])
    ap.add_argument("--kind", default="babble", help="noise kind: babble, pink, white, brown")
    ap.add_argument("--musan", default=None, help="folder of MUSAN noise wavs (used instead of --kind)")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--judge", default="ollama:qwen3.5:latest", help="'none' to skip the LLM judge")
    ap.add_argument("--set", nargs="*", default=[], help="extra config overrides a.b=value")
    args = ap.parse_args()
    setup_logging("WARNING")
    load_dotenv_file()
    manifest = ROOT / "data/audio/callers/manifest.jsonl"
    if not manifest.exists():
        raise SystemExit("run scripts/make_caller_audio.py first")
    clips = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines() if x]
    clips = [c for c in clips if c["group"] == "e2e"][: args.n]
    snrs = [None if s == "clean" else float(s) for s in args.snrs]
    src = babble_sources() if args.kind == "babble" and not args.musan else []
    overrides = ["tts.backend=mock", "tts.mock_ms_per_char=5", *args.set]
    with ServerProcess(args.port, {"VA_OVERRIDES": ";".join(overrides)}) as srv:
        health = srv.health()
        rows = asyncio.run(run(srv.ws, clips, snrs, args.kind, args.seed, src, args.musan))
    for r in rows:
        r["correct_proxy"] = r.get("route") == "answer" and proxy_correct(r.get("reply", ""), r["reference"])
    judge_name = None
    if args.judge != "none":
        judge = Judge(args.judge, load_settings())
        asyncio.run(judge_rows(rows, judge))
        judge_name = args.judge if judge.provider is not None else None
    result = {
        "meta": run_meta(
            {
                "n_clips": len(clips),
                "snrs": args.snrs,
                "noise": f"musan:{args.musan}"
                if args.musan
                else f"substitute: {args.kind}"
                + (" (LibriSpeech test-other speakers)" if args.kind == "babble" else ""),
                "babble_sources": len(src),
                "seed": args.seed,
                "audio": "synthetic speech (Kokoro voices), not real callers",
                "overrides": overrides,
                "judge": judge_name,
                "note": "TTS is the mock: answer correctness does not depend on speech synthesis",
            }
        ),
        "server": {"llm": health["llm"], "models": health["models"], "guards": health["guards"]},
        "by_snr": summarise(rows),
        "items": rows,
    }
    write_result("e2e_noise", result)
    for snr, v in result["by_snr"].items():
        print(
            f"SNR {snr:>5}: correct(proxy)={v['answer_correct_proxy']} correct(judge)={v['answer_correct_judge']} "
            f"answered={v['answered']} guardFP={v['input_guard_false_positive_rate']} reask={v['reask_rate']} "
            f"WER={v['asr_wer']}"
        )


if __name__ == "__main__":
    main()
