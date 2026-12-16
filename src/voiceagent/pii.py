"""PII redaction. Applied before anything is written to logs, metrics, transcripts or memory,
and before user text is sent to an LLM provider."""

from __future__ import annotations

import re

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
SECRET_CODE = re.compile(
    r"\b(otp|pin|cvv|password|passcode|upi pin)\b(\s*(is|was|:|=|hai)?\s*)(\d[\d\s-]{2,9}\d)", re.I
)
CARD = re.compile(r"(?<![\d+])(?:\d[ -]?){12,18}\d(?!\d)")
PHONE_INTL = re.compile(r"(?<![\w+])(?:\+|00)\d{1,3}[\s-]?\d(?:[\s-]?\d){6,11}(?!\d)")
PHONE_IN = re.compile(r"(?<![\w+])(?:91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
AADHAAR = re.compile(r"(?<![\d+])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.I)


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def _card(m: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    return "[CARD]" if 13 <= len(digits) <= 19 and luhn_ok(digits) else m.group(0)


def _phone_in(m: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", m.group(0))
    return "[PHONE]" if len(digits) in (10, 11, 12) else m.group(0)


def redact(text: str) -> str:
    if not text:
        return text
    t = EMAIL.sub("[EMAIL]", text)
    t = SECRET_CODE.sub(lambda m: f"{m.group(1)}{m.group(2)}[SECRET]", t)
    t = CARD.sub(_card, t)
    t = PHONE_INTL.sub("[PHONE]", t)
    t = PHONE_IN.sub(_phone_in, t)
    t = AADHAAR.sub("[AADHAAR]", t)
    t = PAN.sub(lambda m: "[PAN]" if any(c.isdigit() for c in m.group(0)) else m.group(0), t)
    return t


def redact_obj(obj):
    """Recursively redact strings inside dicts and lists (for log records)."""
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_obj(v) for v in obj]
    return obj
