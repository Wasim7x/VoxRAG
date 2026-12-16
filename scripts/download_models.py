"""Download models into local caches (never into git).

python scripts/download_models.py                 # what the default config needs
python scripts/download_models.py --candidates    # also the models compared in the evals
python scripts/download_models.py --kokoro        # Kokoro TTS model files (~330 MB)
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from voiceagent.config import ROOT, load_settings

PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
KOKORO_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
EMBEDDER_CANDIDATES = [
    "intfloat/multilingual-e5-small",
    "intfloat/multilingual-e5-base",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
]
RERANKER_CANDIDATES = [
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "BAAI/bge-reranker-v2-m3",
]


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"ok   {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"get  {url}")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https URLs
    tmp.replace(dest)


def piper_voice(name: str, voices_dir: Path) -> None:
    lang, rest = name.split("-", 1)
    speaker, quality = rest.rsplit("-", 1)
    family = lang.split("_")[0]
    base = f"{PIPER_BASE}/{family}/{lang}/{speaker}/{quality}/{name}"
    fetch(f"{base}.onnx", voices_dir / f"{name}.onnx")
    fetch(f"{base}.onnx.json", voices_dir / f"{name}.onnx.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--kokoro", action="store_true")
    ap.add_argument("--asr", nargs="*", default=None, help="faster-whisper sizes (default: configured size)")
    args = ap.parse_args()
    s = load_settings()

    # Only what the active configuration uses (mock backends need nothing), unless --candidates.
    if s.tts.backend == "piper" or args.candidates:
        voices = s.path(s.tts.voices_dir)
        for v in {s.tts.piper_voice_en, s.tts.piper_voice_hi}:
            piper_voice(v, voices)

    if s.asr.backend == "faster_whisper" or args.asr:
        from faster_whisper.utils import download_model

        for size in args.asr or [s.asr.model_size]:
            print(f"asr  faster-whisper {size}: {download_model(size)}")

    embedders = EMBEDDER_CANDIDATES if args.candidates else [s.rag.embedder]
    rerankers = RERANKER_CANDIDATES if args.candidates else []
    if not args.candidates and s.rag.mode == "hybrid_rerank":
        rerankers = [s.rag.reranker]
    embedders = [e for e in embedders if "/" in e]  # "hash" and other built-ins need no download
    rerankers = [r for r in rerankers if "/" in r]
    if embedders or rerankers:
        from sentence_transformers import CrossEncoder, SentenceTransformer

        for name in embedders:
            SentenceTransformer(name, device="cpu")
            print(f"emb  {name}")
        for name in rerankers:
            CrossEncoder(name, device="cpu")
            print(f"rr   {name}")

    if args.kokoro or s.tts.backend == "kokoro":
        kdir = s.path(s.tts.kokoro_model).parent
        fetch(f"{KOKORO_BASE}/kokoro-v1.0.onnx", kdir / "kokoro-v1.0.onnx")
        fetch(f"{KOKORO_BASE}/voices-v1.0.bin", kdir / "voices-v1.0.bin")
    print("done")


if __name__ == "__main__":
    sys.exit(main())
