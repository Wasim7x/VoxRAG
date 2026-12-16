"""Cross-encoder reranking. Scores are probabilities in [0, 1] (sigmoid of the logit)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from voiceagent.text import content_words


class Reranker(ABC):
    name: str

    @abstractmethod
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str, device: str = "cpu", max_length: int = 256):
        import torch
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self._identity = torch.nn.Identity()
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        logits = self.model.predict(
            [(query, p) for p in passages],
            activation_fn=self._identity,
            convert_to_numpy=True,
            batch_size=32,
            show_progress_bar=False,
        )
        logits = np.asarray(logits, dtype=np.float32).reshape(len(passages), -1)[:, -1]
        return (1.0 / (1.0 + np.exp(-logits))).tolist()


class OverlapReranker(Reranker):
    """Content-word overlap. No model; used in tests and as a 'no reranker' baseline."""

    name = "overlap"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(content_words(query))
        if not q:
            return [0.0] * len(passages)
        return [len(q & set(content_words(p))) / len(q) for p in passages]


def make_reranker(name: str) -> Reranker:
    if name == "overlap":
        return OverlapReranker()
    return CrossEncoderReranker(name)
