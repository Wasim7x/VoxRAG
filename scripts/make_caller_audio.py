"""Synthesise simulated caller audio (synthetic speech, not real people).

Caller voices come from Kokoro (a different engine and voice than the agent's Piper voice). Each clip is
16 kHz mono: 300 ms of silence, the spoken question, then 100 ms of silence; the true end of speech is
stored in the manifest. Clips are written to data/audio/callers/ (gitignored).

Sets written:
  e2e      30 English answerable questions from the TEST split of rag_questions (with reference answers)
  bench    10 short in-scope questions used by the latency bench, barge-in bench and load test
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import soundfile as sf

from voiceagent.config import ROOT, load_settings
from voiceagent.evalkit import load_jsonl

OUT = ROOT / "data" / "audio" / "callers"
VOICES = ["af_bella", "am_adam", "bf_emma", "bm_george", "af_nicole", "am_michael"]
BENCH = [
    "How much does a replacement SIM cost?",
    "What is the late payment fee?",
    "How do I activate international roaming?",
    "Is national roaming free?",
    "How much is the Smart 299 plan?",
    "How long is the porting code valid?",
    "When is the postpaid bill due?",
    "How do I block a lost SIM?",
    "What are the store timings on Sunday?",
    "How do I set up AutoPay?",
]


def resample(x: np.ndarray, sr: int, target: int = 16000) -> np.ndarray:
    """Polyphase resampling with an anti-aliasing filter (Kokoro outputs 24 kHz)."""
    from math import gcd

    from scipy.signal import resample_poly

    if sr == target:
        return x.astype(np.float32)
    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def trim(x: np.ndarray, thr: float = 0.01) -> np.ndarray:
    on = np.flatnonzero(np.abs(x) > thr)
    return x[on[0] : on[-1] + 1] if len(on) else x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2e-n", type=int, default=30)
    args = ap.parse_args()
    from kokoro_onnx import Kokoro

    s = load_settings()
    k = Kokoro(str(s.path(s.tts.kokoro_model)), str(s.path(s.tts.kokoro_voices)))
    OUT.mkdir(parents=True, exist_ok=True)
    rag = [
        r
        for r in load_jsonl(ROOT / "data/eval/rag_questions.jsonl")
        if r["split"] == "test" and r["type"] == "answerable" and r["lang"] == "en"
    ][: args.e2e_n]
    items = [("e2e", r["id"], r["question"], r["reference"]) for r in rag]
    items += [("bench", f"bench-{i:02d}", q, "") for i, q in enumerate(BENCH)]
    manifest = []
    for n, (group, src_id, text, ref) in enumerate(items):
        voice = VOICES[n % len(VOICES)]
        lang = "en-gb" if voice.startswith("b") else "en-us"
        samples, sr = k.create(text, voice=voice, lang=lang)
        speech = trim(resample(np.asarray(samples), sr))
        speech = speech / (np.max(np.abs(speech)) + 1e-9) * 0.5
        pre, post = np.zeros(4800, np.float32), np.zeros(1600, np.float32)
        audio = np.concatenate([pre, speech, post])
        path = OUT / f"{group}-{src_id}.wav"
        sf.write(path, audio, 16000, subtype="PCM_16")
        manifest.append(
            {
                "id": f"{group}-{src_id}",
                "group": group,
                "source_id": src_id,
                "text": text,
                "reference": ref,
                "voice": voice,
                "wav": str(path.relative_to(ROOT)).replace("\\", "/"),
                "speech_start_s": 0.3,
                "speech_end_s": round((len(pre) + len(speech)) / 16000, 3),
                "duration_s": round(len(audio) / 16000, 3),
            }
        )
        print(f"{manifest[-1]['id']:<18} {voice:<10} {manifest[-1]['speech_end_s']:.2f}s {text}")
    with (OUT / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
