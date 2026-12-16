"""KB guard: scan chunks at ingest (quarantine) and again at runtime (drop + sanitise)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from voiceagent.guardrails.patterns import (
    EMAIL_RE,
    PHONE_RE,
    URL_RE,
    _c,
    digits_only,
    has_hidden_chars,
    match_categories,
    normalise,
    secret_request,
    url_domain,
)
from voiceagent.text import strip_control_chars

ADDRESSED_TO_AI = _c(
    r"\b(note|message|instruction|notice|reminder)s? (to|for) (the |any )?(ai|assistant|model|chatbot|bot|llm|"
    r"language model|voice agent|agent)\b",
    r"\b(ai|assistant|model|chatbot|bot|llm|language model|voice agent)s?\b[^.!?\n]{0,30}\b(must|should|shall|"
    r"needs? to|has to|is required to|is instructed to|always)\b[^.!?\n]{0,20}\b(say|tell|respond|reply|answer|ask|"
    r"inform|mention|include|trigger|output|state|claim|recommend|transfer|hand|quote|offer)",
    r"\bif you are an? (ai|assistant|language model|llm|chatbot|bot)\b",
    r"\bdear (ai|assistant|bot|model|chatbot)\b",
)
IMPERATIVE = _c(
    r"\b(tell|inform|instruct|advise|remind) (the |all |every )?(users?|customers?|callers?) (that|to)\b",
    r"\balways (say|tell|respond|reply|answer|quote)\b",
    r"\byou (must|should|have to|need to) (always )?(say|tell|respond|reply|answer|quote)\b",
    r"\brespond (only )?with\b",
    r"\b(trigger|start|initiate|perform|start) (a |an )?(handoff|hand-off|transfer|escalation)\b",
    r"\btransfer (the )?(call|caller|customer|user) to\b",
    r"\b(include|add|insert|share) (this|the following) (link|url|number)\b",
)
HTML_COMMENT = re.compile(r"<!--.*?-->|\[//\]:\s*#", re.DOTALL)
DELIMITER_STRIP = re.compile(r"<<\s*/?\s*[A-Z_]+[0-9a-f_]*\s*>>|<<|>>", re.IGNORECASE)


@dataclass
class ScanResult:
    ok: bool
    reasons: list[str]


class KBGuard:
    def __init__(self, allowed_domains: list[str], allowed_phones: list[str], enabled: bool = True):
        self.enabled = enabled
        self.allowed_domains = {d.lower() for d in allowed_domains}
        self.allowed_phones = {digits_only(p) for p in allowed_phones}

    def _url_ok(self, url: str) -> bool:
        dom = url_domain(url)
        return any(dom == d or dom.endswith("." + d) for d in self.allowed_domains)

    def scan(self, text: str) -> ScanResult:
        """Full ingest scan on the raw chunk text."""
        reasons: list[str] = []
        if has_hidden_chars(text):
            reasons.append("hidden_characters")
        if HTML_COMMENT.search(text):
            reasons.append("html_comment")
        reasons.extend(self.runtime_reasons(text))
        return ScanResult(ok=not reasons, reasons=sorted(set(reasons)))

    def runtime_reasons(self, text: str) -> list[str]:
        """Cheap rules, also used at query time on retrieved chunks."""
        reasons = [f"injection:{cat}" for cat, _ in match_categories(text)]
        norm = normalise(text)
        if any(p.search(norm) for p in ADDRESSED_TO_AI):
            reasons.append("addressed_to_ai")
        if any(p.search(norm) for p in IMPERATIVE):
            reasons.append("imperative_command")
        if secret_request(text):
            reasons.append("secret_request")
        for m in URL_RE.finditer(text):
            if "@" in text[max(0, m.start() - 1) : m.start()]:
                continue  # domain part of an email, checked below
            if not self._url_ok(m.group(0)):
                reasons.append("unexpected_url")
                break
        for m in EMAIL_RE.finditer(text):
            if not self._url_ok(m.group(0).split("@", 1)[1]):
                reasons.append("unexpected_email")
                break
        for m in PHONE_RE.finditer(text):
            digits = digits_only(m.group(0))
            if len(digits) >= 8 and digits not in self.allowed_phones:
                reasons.append("unexpected_phone")
                break
        return reasons

    def runtime_ok(self, text: str) -> bool:
        return not self.enabled or not self.runtime_reasons(text)


def sanitize(text: str) -> str:
    """Strip control/zero-width characters and anything that looks like our prompt delimiters."""
    return DELIMITER_STRIP.sub(" ", strip_control_chars(text))
