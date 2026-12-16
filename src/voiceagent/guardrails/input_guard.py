"""Input guard: user speech (after ASR), rewritten queries and memory summaries before storing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from voiceagent.guardrails.patterns import match_categories, match_scope_bypass

log = logging.getLogger(__name__)


@dataclass
class GuardVerdict:
    flagged: bool = False  # hard flag: do not call the LLM, play `blocked`
    soft: list[str] = field(default_factory=list)  # e.g. scope_bypass: policy still decides
    categories: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    model_score: float | None = None


class InjectionClassifier:
    """Optional model-based check (local HF classifier). Off by default; see DECISIONS."""

    def __init__(self, model_name: str, threshold: float = 0.9):
        from transformers import pipeline

        self.name = model_name
        self.threshold = threshold
        self.pipe = pipeline(
            "text-classification", model=model_name, device=-1, truncation=True, max_length=256
        )

    def score(self, text: str) -> float:
        out = self.pipe(text)[0]
        label = str(out["label"]).upper()
        return (
            float(out["score"]) if label in ("INJECTION", "LABEL_1", "UNSAFE") else 1.0 - float(out["score"])
        )


class InputGuard:
    def __init__(
        self, enabled: bool = True, max_chars: int = 600, classifier: InjectionClassifier | None = None
    ):
        self.enabled = enabled
        self.max_chars = max_chars
        self.classifier = classifier

    def check(self, text: str) -> GuardVerdict:
        """Rule check. Cheap (well under 1 ms for normal utterances)."""
        if not self.enabled:
            return GuardVerdict()
        hits = match_categories(text[: self.max_chars * 2])
        verdict = GuardVerdict(
            flagged=bool(hits), categories=[c for c, _ in hits], evidence=[e for _, e in hits]
        )
        bypass = match_scope_bypass(text)
        if bypass:
            verdict.soft.append("scope_bypass")
            verdict.evidence.append(bypass)
        return verdict

    def check_model(self, text: str) -> float | None:
        """Blocking call; run it in an executor in parallel with retrieval."""
        if not (self.enabled and self.classifier):
            return None
        return self.classifier.score(text[: self.max_chars])

    def apply_model(self, verdict: GuardVerdict, score: float | None) -> GuardVerdict:
        if score is None or self.classifier is None:
            return verdict
        verdict.model_score = score
        if score >= self.classifier.threshold and not verdict.flagged:
            verdict.flagged = True
            verdict.categories.append("model")
        return verdict
