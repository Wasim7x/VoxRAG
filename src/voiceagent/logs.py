"""Logging setup shared by the server and the scripts."""

from __future__ import annotations

import logging
import os

NOISY = (
    "httpx",
    "httpx2",
    "httpcore",
    "huggingface_hub",
    "sentence_transformers",
    "urllib3",
    "filelock",
    "faster_whisper",
)


def setup_logging(level: str | None = None) -> None:
    logging.basicConfig(
        level=(level or os.environ.get("LOG_LEVEL", "INFO")).upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for name in NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
