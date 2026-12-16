"""ASR evaluation: WER and real-time factor per model size, and WER vs SNR.

Uses the live ASR configuration (faster-whisper, int8 on CPU, greedy, language auto-detected among en/hi).
One shared text normaliser for references and hypotheses (lower case, no punctuation, digits to words).
Noise: MUSAN if --musan DIR is given, otherwise the documented substitute (pink noise and babble made from
LibriSpeech test-other speakers, who do not overlap with test-clean speakers). Fixed seeds.

Writes results/asr_eval.json.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from voiceagent.asr.faster_whisper_asr import FasterWhisperASR
from voiceagent.asr.textnorm import normalise, wer
from voiceagent.audio.noise import load_musan, make_noise, mix_at_snr
from voiceagent.config import ROOT, load_settings
from voiceagent.evalkit import run_meta, summary_ms, write_result
from voiceagent.logs import setup_logging

MANIFESTS = ROOT / "data" / "asr" / "manifests"


def load_set(name: str, n: int, seed: int) -> list[dict]:
    rows = [
        json.loads(x) for x in (MANIFESTS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if x
    ]
    rng = np.random.default_rng(seed)
    idx = sorted(rng.choice(len(rows), size=min(n, len(rows)), replace=False))
    return [rows[i] for i in idx]


def load_audio(path: str) -> np.ndarray:
    import soundfile as sf

    a, sr = sf.read(ROOT / path, dtype="float32")
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz, got {sr}")
    return a


def decode_all(asr: FasterWhisperASR, items: list[dict], audios: list[np.ndarray]) -> tuple[list[str], dict]:
    hyps, dec, langs = [], [], []
    total_audio = 0.0
    for a in audios:
        r = asr.transcribe(a)
        hyps.append(normalise(r.text))
        dec.append(r.decode_ms)
        langs.append(r.language)
        total_audio += len(a) / 16000
    stats = {
        "decode_ms": summary_ms(dec),
        "audio_s": round(total_audio, 1),
        "rtf": round(sum(dec) / 1000 / total_audio, 4),
        "detected_non_english": sum(lang != "en" for lang in langs),
    }
    return hyps, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="utterances per set")
    ap.add_argument("--models", nargs="*", default=["tiny", "base", "small"])
    ap.add_argument("--sets", nargs="*", default=["librispeech_test_clean", "librispeech_test_other"])
    ap.add_argument("--snr", nargs="*", type=float, default=[20, 10, 5, 0])
    ap.add_argument("--noise-n", type=int, default=100)
    ap.add_argument("--noise-kinds", nargs="*", default=["pink", "babble"])
    ap.add_argument("--musan", default=None, help="folder with MUSAN noise wavs (optional)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    setup_logging("WARNING")
    s = load_settings()
    cfg = s.asr
    status = json.loads((ROOT / "results" / "asr_datasets.json").read_text())
    sets = {
        name: load_set(name, args.n, args.seed)
        for name in args.sets
        if (MANIFESTS / f"{name}.jsonl").exists()
    }
    audio = {name: [load_audio(it["audio"]) for it in items] for name, items in sets.items()}
    refs = {name: [normalise(it["text"]) for it in items] for name, items in sets.items()}

    # Noise inputs: first noise_n test-clean utterances; babble from test-other speakers.
    noisy_base = "librispeech_test_clean"
    rng = np.random.default_rng(args.seed + 1)
    babble_src = []
    other = MANIFESTS / "librispeech_test_other.jsonl"
    if other.exists():
        pool = load_set("librispeech_test_other", 40, args.seed + 2)
        babble_src = [load_audio(it["audio"]) for it in pool]
    noise_items = audio.get(noisy_base, [])[: args.noise_n]
    noise_refs = refs.get(noisy_base, [])[: args.noise_n]
    kinds = ["musan"] if args.musan else args.noise_kinds
    noisy: dict[tuple[str, float], list[np.ndarray]] = {}
    for kind in kinds:
        for snr in args.snr:
            mixed = []
            for i, clean in enumerate(noise_items):
                r = np.random.default_rng(args.seed * 1000 + i)
                if kind == "musan":
                    nz = load_musan(args.musan, r, len(clean))
                else:
                    nz = make_noise(kind, len(clean), r, babble_src)
                mixed.append(mix_at_snr(clean, nz, snr))
            noisy[(kind, snr)] = mixed
    del rng

    out = {
        "meta": run_meta(
            {
                "n_per_set": args.n,
                "seed": args.seed,
                "device": cfg.device,
                "compute_type": cfg.compute_type,
                "cpu_threads": cfg.cpu_threads,
                "beam_size": cfg.beam_size,
                "language": cfg.language or f"auto among {cfg.languages}",
                "noise": "musan" if args.musan else "substitute: " + ", ".join(args.noise_kinds),
                "noise_utterances": len(noise_items),
            }
        ),
        "datasets": status,
        "clean": {},
        "noise": {},
    }
    for model in args.models:
        t0 = time.perf_counter()
        asr = FasterWhisperASR(model, cfg.device, cfg.compute_type, cfg.cpu_threads, cfg.beam_size, cfg.language,
                               tuple(cfg.languages))  # fmt: skip
        load_s = time.perf_counter() - t0
        asr.warmup()
        for name in sets:
            hyps, stats = decode_all(asr, sets[name], audio[name])
            res = {"wer": wer(refs[name], hyps), "n": len(hyps), "load_s": round(load_s, 2), **stats}
            out["clean"].setdefault(name, {})[model] = res
            if name == noisy_base and noise_refs:
                # clean reference point for the WER-vs-SNR table: the same utterances that get noise
                out["noise"].setdefault(model, {})["clean_same_utterances"] = {
                    "wer": wer(noise_refs, hyps[: len(noise_refs)]),
                    "n": len(noise_refs),
                }
            print(
                f"{model:<6} {name:<24} WER={res['wer']:.3f} RTF={res['rtf']:.3f} p50={res['decode_ms']['p50']}ms"
            )
        for (kind, snr), mixed in noisy.items():
            hyps, stats = decode_all(asr, [], mixed)
            w = wer(noise_refs, hyps)
            out["noise"].setdefault(model, {}).setdefault(kind, {})[str(int(snr))] = {
                "wer": w,
                "rtf": stats["rtf"],
            }
            print(f"{model:<6} {kind:<7} SNR {snr:>4.0f} dB  WER={w:.3f}")
        write_result("asr_eval", out)


if __name__ == "__main__":
    main()
