"""Local embedding models. Retrieval never depends on the LLM provider."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from functools import lru_cache

import numpy as np

from voiceagent.text import tokenize


class Embedder(ABC):
    name: str
    dim: int

    @abstractmethod
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...

    @abstractmethod
    def encode_docs(self, texts: list[str]) -> np.ndarray: ...

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_queries([text])[0]

    def clear_cache(self) -> None:  # noqa: B027 - optional hook; only cached embedders override it
        """Benchmarks call this so cached query vectors do not hide encoding time."""


class SentenceTransformerEmbedder(Embedder):
    """Any sentence-transformers model. e5 models need 'query: ' / 'passage: ' prefixes."""

    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        dim_fn = (
            getattr(self.model, "get_embedding_dimension", None)
            or self.model.get_sentence_embedding_dimension
        )
        self.dim = int(dim_fn())
        is_e5 = "e5" in model_name.lower()
        self._q_prefix = "query: " if is_e5 else ""
        self._d_prefix = "passage: " if is_e5 else ""
        self._cached = lru_cache(maxsize=2048)(self._encode_one_query)

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        vecs = self.model.encode(
            [prefix + t for t in texts],
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def _encode_one_query(self, text: str) -> np.ndarray:
        return self._encode([text], self._q_prefix)[0]

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        if len(texts) == 1:
            return self._cached(texts[0])[None, :]
        return self._encode(texts, self._q_prefix)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self._d_prefix)

    def clear_cache(self) -> None:
        self._cached.cache_clear()


class HashEmbedder(Embedder):
    """Deterministic bag of words + character trigrams hashed into a fixed vector.

    No download, used in tests and CI. Quality is far below a real model.
    """

    def __init__(self, dim: int = 512):
        self.name = f"hash-{dim}"
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        feats: list[str] = []
        for tok in tokenize(text):
            feats.append(tok)
            padded = f"#{tok}#"
            feats.extend(padded[i : i + 3] for i in range(len(padded) - 2))
        for f in feats:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:4], "little")
            v[h % self.dim] += 1.0 if len(f) > 3 or not f.startswith("#") else 0.5
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self.encode_queries(texts)


def make_embedder(name: str) -> Embedder:
    if name.startswith("hash"):
        return HashEmbedder()
    return SentenceTransformerEmbedder(name)
