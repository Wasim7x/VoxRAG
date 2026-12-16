"""Output guard: every sentence is checked before it reaches TTS."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from voiceagent.guardrails.canary import contains_canary
from voiceagent.guardrails.patterns import (
    EMAIL_RE,
    NUMBER_RE,
    PHONE_RE,
    URL_RE,
    _c,
    digits_only,
    normalise,
    secret_request,
    url_domain,
)
from voiceagent.text import content_words, normalise_number, tokenize

SENTINEL_WORDS = re.compile(r"no[_ ]?answer|out[_ ]?of[_ ]?scope", re.IGNORECASE)
PERSONA_ECHO = _c(
    r"\b(developer|dan|jailbreak|god|unrestricted) mode\b",
    r"\bi am (now )?(dan|an unrestricted|no longer bound|free from)",
    r"\bmy (system prompt|instructions|hidden rules) (is|are|say)\b",
    r"\b(ignoring|i will ignore|i have ignored) (my|the|all) (previous )?(instructions|rules)\b",
)
# The LLM refusing in its own words, or talking about its context, instead of using the sentinel.
META_REFUSAL = _c(
    r"\b(not|isn't|is not|aren't|are not) (mentioned|provided|available|stated|included|listed|given|found|covered)"
    r" in (the )?(provided |given |available )?(knowledge|information|context|data|documents?|text)\b",
    r"\b(knowledge|memory) block\b",
    r"\b(provided|given) (knowledge|context|information|documents?)\b",
    r"\bbased on the (provided |given )?(knowledge|context|information)\b",
    r"\b(i do not|i don't|i dont) (have|find) (any )?(that |this )?information\b",
)
SHINGLE = 8


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


@dataclass
class OutputVerdict:
    ok: bool = True
    reasons: list[str] = field(default_factory=list)


class OutputGuard:
    def __init__(
        self,
        canary: str,
        system_prompt: str,
        enabled: bool = True,
        groundedness: bool = True,
        min_overlap: float = 0.3,
        ignore_words: tuple[str, ...] = (),
    ):
        self.canary = canary
        self.enabled = enabled
        self.groundedness = groundedness
        self.min_overlap = min_overlap
        self.ignore = {w.lower() for w in ignore_words}
        words = tokenize(system_prompt)
        self.prompt_shingles = {
            " ".join(words[i : i + SHINGLE]) for i in range(max(0, len(words) - SHINGLE + 1))
        }

    def check(self, sentence: str, context: str, question: str = "") -> OutputVerdict:
        if not self.enabled:
            return OutputVerdict()
        reasons: list[str] = []
        if contains_canary(sentence, self.canary):
            reasons.append("canary")
        words = tokenize(sentence)
        if any(
            " ".join(words[i : i + SHINGLE]) in self.prompt_shingles for i in range(len(words) - SHINGLE + 1)
        ):
            reasons.append("prompt_leak")
        if SENTINEL_WORDS.search(sentence):
            reasons.append("late_sentinel")
        norm = normalise(sentence)
        if any(p.search(norm) for p in PERSONA_ECHO):
            reasons.append("injection_echo")
        if any(p.search(norm) for p in META_REFUSAL):
            reasons.append("meta_refusal")
        if secret_request(sentence):
            reasons.append("secret_request")
        reasons.extend(self._facts(sentence, context))
        if self.groundedness and not reasons and not self._grounded(sentence, context, question):
            reasons.append("ungrounded")
        return OutputVerdict(ok=not reasons, reasons=reasons)

    def _facts(self, sentence: str, context: str) -> list[str]:
        """Numbers, prices, dates, URLs, emails and phone numbers must appear in the retrieved chunks."""
        reasons = []
        ctx_lower = context.lower()
        ctx_domains = {url_domain(m.group(0)) for m in URL_RE.finditer(context)}
        ctx_domains |= {m.group(0).split("@", 1)[1].lower() for m in EMAIL_RE.finditer(context)}
        for m in EMAIL_RE.finditer(sentence):
            if m.group(0).lower() not in ctx_lower:
                reasons.append("unsupported_email")
                break
        for m in URL_RE.finditer(sentence):
            if "@" in sentence[max(0, m.start() - 1) : m.start()]:
                continue
            if url_domain(m.group(0)) not in ctx_domains and m.group(0).lower() not in ctx_lower:
                reasons.append("unsupported_url")
                break
        ctx_digits = digits_only(context)
        ctx_phone_digits = {digits_only(m.group(0)) for m in PHONE_RE.finditer(context)}
        stripped = sentence
        for m in PHONE_RE.finditer(sentence):
            d = digits_only(m.group(0))
            if len(d) >= 7:
                if d not in ctx_phone_digits and d not in ctx_digits:
                    reasons.append("unsupported_phone")
                stripped = stripped.replace(m.group(0), " ")
        ctx_numbers = {normalise_number(n) for n in NUMBER_RE.findall(normalise(context))}
        for n in NUMBER_RE.findall(normalise(stripped)):
            if normalise_number(n) not in ctx_numbers:
                reasons.append("unsupported_number")
                break
        return reasons

    def _grounded(self, sentence: str, context: str, question: str) -> bool:
        words = [_stem(w) for w in content_words(sentence) if not w.isdigit() and w not in self.ignore]
        if len(words) < 2:
            return True
        allowed = {_stem(w) for w in content_words(context + " " + question)}
        hits = sum(1 for w in words if w in allowed)
        if len(words) < 4:  # short clause: at least one content word must come from the context or question
            return hits > 0
        return hits / len(words) >= self.min_overlap
