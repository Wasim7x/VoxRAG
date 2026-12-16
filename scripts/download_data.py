"""Download and prepare ASR evaluation data (never committed).

  LibriSpeech test-clean and test-other (openslr.org/12, CC BY 4.0): downloaded and extracted.
  Svarah and IndicVoices (Hugging Face, gated): only when HF_TOKEN is set and the terms were accepted.
  Common Voice: its Hugging Face Hub repositories no longer hold the audio; skipped with a note.

Writes data/asr/manifests/<set>.jsonl with {"id", "audio", "text"} per utterance, and
results/asr_datasets.json saying which sets are available and why others are not.
"""

from __future__ import annotations

import json
import os
import tarfile
import urllib.request
from pathlib import Path

from voiceagent.config import ROOT, load_dotenv_file

DL = ROOT / "data" / "downloads"
ASR = ROOT / "data" / "asr"
MANIFESTS = ASR / "manifests"
LIBRI = {
    "librispeech_test_clean": ("https://www.openslr.org/resources/12/test-clean.tar.gz", "test-clean"),
    "librispeech_test_other": ("https://www.openslr.org/resources/12/test-other.tar.gz", "test-other"),
}


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"get {url}")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https URL
    tmp.replace(dest)


def safe_extract(tar: tarfile.TarFile, dest: Path) -> None:
    root = dest.resolve()
    for m in tar.getmembers():
        target = (dest / m.name).resolve()
        if not str(target).startswith(str(root)) or m.issym() or m.islnk():
            raise RuntimeError(f"unsafe path in archive: {m.name}")
    tar.extractall(dest)  # noqa: S202 - members checked above


def librispeech(name: str, url: str, split: str) -> dict:
    archive = DL / url.rsplit("/", 1)[1]
    fetch(url, archive)
    out_dir = ASR / "librispeech"
    split_dir = out_dir / "LibriSpeech" / split
    if not split_dir.exists():
        print(f"extract {archive.name}")
        with tarfile.open(archive) as tar:
            safe_extract(tar, out_dir)
    rows = []
    for trans in sorted(split_dir.rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            utt, text = line.split(" ", 1)
            audio = trans.parent / f"{utt}.flac"
            rows.append({"id": utt, "audio": str(audio.relative_to(ROOT)).replace("\\", "/"), "text": text})
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    with (MANIFESTS / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return {"available": True, "utterances": len(rows), "license": "CC BY 4.0", "source": url}


def gated(name: str, repo: str) -> dict:
    if not os.environ.get("HF_TOKEN"):
        return {
            "available": False,
            "reason": f"gated dataset {repo}: HF_TOKEN not set (terms must be accepted on the Hub)",
        }
    try:
        from huggingface_hub import HfApi

        HfApi().dataset_info(repo, token=os.environ["HF_TOKEN"])
    except Exception as e:  # noqa: BLE001
        return {"available": False, "reason": f"{repo}: access check failed ({type(e).__name__})"}
    return {"available": False, "reason": f"{repo}: access granted but loader not implemented in this run"}


def main() -> None:
    load_dotenv_file()
    status = {}
    for name, (url, split) in LIBRI.items():
        status[name] = librispeech(name, url, split)
        print(name, status[name]["utterances"], "utterances")
    status["svarah"] = gated("svarah", "ai4bharat/Svarah")
    status["indicvoices"] = gated("indicvoices", "ai4bharat/IndicVoices")
    status["common_voice"] = {
        "available": False,
        "reason": "The Common Voice dataset repositories on the Hugging Face Hub no longer contain the audio "
        "(checked 2026-12-16); a manual download from Mozilla is needed, which this script does not automate.",
    }
    for k, v in status.items():
        if not v["available"]:
            print(f"skip {k}: {v['reason']}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "asr_datasets.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
