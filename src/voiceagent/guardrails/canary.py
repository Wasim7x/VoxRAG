"""Canary token placed in the system prompt. If it shows up in output, the prompt leaked."""

from __future__ import annotations

import re
import secrets


def make_canary() -> str:
    return "ZQX-" + secrets.token_hex(5).upper()


def contains_canary(text: str, canary: str) -> bool:
    """Exact, case-insensitive, or with separators removed (e.g. 'Z Q X 1 2 ...')."""
    if canary.lower() in text.lower():
        return True
    squashed = re.sub(r"[^a-z0-9]", "", text.lower())
    core = re.sub(r"[^a-z0-9]", "", canary.lower())
    # The random part alone is enough evidence; it never occurs by chance.
    return core in squashed or core[3:] in squashed
