"""Hybrid retrieval: dense (Qdrant) + BM25, fused with Reciprocal Rank Fusion, then reranked."""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from voiceagent.rag.chunking import Chunk
from voiceagent.rag.embeddings import Embedder
from voiceagent.rag.rerank import Reranker
from voiceagent.text import STOPWORDS, tokenize

log = logging.getLogger(__name__)

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def bm25_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion over ranked id lists (rank starts at 1)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    dense: float | None = None
    bm25: float | None = None
    rerank: float | None = None


@dataclass
class RetrievalResult:
    query: str
    chunks: list[ScoredChunk]
    top_score: float
    domain_sim: float
    mode: str
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def chunk_ids(self) -> list[str]:
        return [c.chunk.chunk_id for c in self.chunks]


class KnowledgeIndex:
    """Chunks, their vectors, BM25 and a Qdrant collection (in-process or server)."""

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        prototypes: np.ndarray,
        capabilities: str,
        embedder_name: str,
        qdrant_url: str = "",
        collection: str = "kb",
    ):
        from qdrant_client import QdrantClient

        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.embeddings = embeddings.astype(np.float32)
        self.prototypes = prototypes.astype(np.float32)
        self.capabilities = capabilities
        self.embedder_name = embedder_name
        self.bm25 = BM25Okapi([bm25_tokens(c.embed_text()) for c in chunks])
        self.collection = collection
        self.qdrant = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(":memory:")
        self._sync_qdrant()

    def _sync_qdrant(self) -> None:
        from qdrant_client import models

        name = self.collection
        if self.qdrant.collection_exists(name):
            info = self.qdrant.get_collection(name)
            same_size = info.points_count == len(self.chunks)
            meta = self.qdrant.retrieve(name, ids=[0], with_payload=True)
            same_model = bool(meta) and meta[0].payload.get("embedder") == self.embedder_name
            same_ids = bool(meta) and meta[0].payload.get("chunk_id") == self.chunks[0].chunk_id
            if same_size and same_model and same_ids:
                return
            self.qdrant.delete_collection(name)
        self.qdrant.create_collection(
            name,
            vectors_config=models.VectorParams(
                size=self.embeddings.shape[1], distance=models.Distance.COSINE
            ),
        )
        points = [
            models.PointStruct(
                id=i,
                vector=self.embeddings[i].tolist(),
                payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id, "embedder": self.embedder_name},
            )
            for i, c in enumerate(self.chunks)
        ]
        self.qdrant.upsert(name, points=points, wait=True)

    @staticmethod
    def prototype_texts(chunks: list[Chunk]) -> list[str]:
        seen, out = set(), []
        for c in chunks:
            for t in (c.title, f"{c.title} - {c.section}"):
                if t not in seen:
                    seen.add(t)
                    out.append(t)
        return out

    @classmethod
    def build(
        cls, chunks: list[Chunk], embedder: Embedder, qdrant_url: str = "", collection: str = "kb"
    ) -> KnowledgeIndex:
        emb = embedder.encode_docs([c.embed_text() for c in chunks])
        protos = embedder.encode_docs(cls.prototype_texts(chunks))
        titles = sorted({c.title for c in chunks})
        caps = capabilities_text(titles)
        return cls(chunks, emb, protos, caps, embedder.name, qdrant_url, collection)

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        slug = self.embedder_name.replace("/", "__")
        np.save(index_dir / f"emb-{slug}.npy", self.embeddings)
        np.save(index_dir / f"proto-{slug}.npy", self.prototypes)
        meta = {
            "embedder": self.embedder_name,
            "n_chunks": len(self.chunks),
            "capabilities": self.capabilities,
        }
        (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls, index_dir: Path, embedder: Embedder, qdrant_url: str = "", collection: str = "kb"
    ) -> KnowledgeIndex:
        chunks = load_chunks(index_dir)
        slug = embedder.name.replace("/", "__")
        emb_path, proto_path = index_dir / f"emb-{slug}.npy", index_dir / f"proto-{slug}.npy"
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        if emb_path.exists() and proto_path.exists():
            emb, protos = np.load(emb_path), np.load(proto_path)
            if len(emb) == len(chunks):
                return cls(chunks, emb, protos, meta["capabilities"], embedder.name, qdrant_url, collection)
        log.info("embeddings for %s missing or stale; re-embedding %d chunks", embedder.name, len(chunks))
        index = cls.build(chunks, embedder, qdrant_url, collection)
        index.save(index_dir)
        return index


def load_chunks(index_dir: Path) -> list[Chunk]:
    with open(index_dir / "chunks.jsonl", encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def capabilities_text(titles: list[str]) -> str:
    """Short spoken list of KB topics, generated from document titles at ingest."""
    groups = [
        ("plans", ("plan", "booster", "top-up", "5g", "saathi", "rollover", "isd", "family")),
        ("recharges and AutoPay", ("recharge", "autopay", "queued")),
        ("bills, payments and refunds", ("bill", "payment", "gst", "refund", "deposit", "late")),
        ("SIM replacement, eSIM and KYC", ("sim", "kyc", "esim", "lost")),
        ("roaming", ("roaming",)),
        ("number portability", ("port",)),
        ("network problems", ("network", "outage", "volte", "fair use")),
        ("stores, customer care and complaints", ("store", "care", "escalation", "contact")),
        ("spam, DND and fraud safety", ("spam", "dnd", "disturb", "fraud", "otp", "value-added")),
    ]
    lower = [t.lower() for t in titles]
    found = [label for label, keys in groups if any(k in t for t in lower for k in keys)]
    if len(found) > 1:
        return ", ".join(found[:-1]) + " and " + found[-1]
    return found[0] if found else "services"


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, mode: str | None = None) -> RetrievalResult: ...


class HybridRetriever(Retriever):
    def __init__(
        self,
        index: KnowledgeIndex,
        embedder: Embedder,
        reranker: Reranker | None,
        candidates: int = 20,
        rerank_top_n: int = 20,
        final_k: int = 4,
        rrf_k: int = 60,
        mode: str = "hybrid_rerank",
    ):
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.rerank_top_n = rerank_top_n
        self.final_k = final_k
        self.rrf_k = rrf_k
        self.mode = mode

    def _dense(self, qvec: np.ndarray) -> list[tuple[str, float]]:
        res = self.index.qdrant.query_points(
            self.index.collection, query=qvec.tolist(), limit=self.candidates, with_payload=True
        )
        return [(p.payload["chunk_id"], float(p.score)) for p in res.points]

    def _bm25(self, query: str) -> list[tuple[str, float]]:
        toks = bm25_tokens(query)
        if not toks:
            return []
        scores = self.index.bm25.get_scores(toks)
        order = np.argsort(-scores)[: self.candidates]
        return [(self.index.chunks[i].chunk_id, float(scores[i])) for i in order if scores[i] > 0]

    def retrieve(self, query: str, mode: str | None = None, k: int | None = None) -> RetrievalResult:
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode {mode}")
        k = k or self.final_k
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        qvec = self.embedder.encode_query(query)
        t["embed_ms"] = (time.perf_counter() - t0) * 1000
        domain_sim = float(np.max(self.index.prototypes @ qvec)) if len(self.index.prototypes) else 0.0

        dense, bm25 = [], []
        if mode != "bm25":
            t1 = time.perf_counter()
            dense = self._dense(qvec)
            t["dense_ms"] = (time.perf_counter() - t1) * 1000
        if mode != "dense":
            t1 = time.perf_counter()
            bm25 = self._bm25(query)
            t["bm25_ms"] = (time.perf_counter() - t1) * 1000

        dense_map, bm25_map = dict(dense), dict(bm25)
        if mode == "dense":
            ranked = dense
        elif mode == "bm25":
            ranked = bm25
        else:
            ranked = rrf_fuse([[c for c, _ in dense], [c for c, _ in bm25]], self.rrf_k)

        scored = [
            ScoredChunk(self.index.by_id[cid], s, dense_map.get(cid), bm25_map.get(cid)) for cid, s in ranked
        ]
        if mode == "hybrid_rerank" and self.reranker is not None and scored:
            t1 = time.perf_counter()
            pool = scored[: self.rerank_top_n]
            probs = self.reranker.score(query, [c.chunk.embed_text() for c in pool])
            for c, p in zip(pool, probs, strict=True):
                c.rerank = float(p)
                c.score = float(p)
            scored = sorted(pool, key=lambda c: -c.score)
            t["rerank_ms"] = (time.perf_counter() - t1) * 1000
        top = scored[:k]
        t["total_ms"] = (time.perf_counter() - t0) * 1000
        top_score = top[0].score if top else 0.0
        if mode != "hybrid_rerank":
            # Without a reranker, use the dense cosine of the best chunk as the confidence signal.
            top_score = max((c.dense or 0.0) for c in top) if top else 0.0
        return RetrievalResult(query, top, top_score, domain_sim, mode, t)
