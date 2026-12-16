"""Shared fixtures. Everything here runs without API keys and without large model downloads."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Keep tests independent of the developer's .env and real providers.
for var in (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "XAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "LLM_PROVIDER",
    "LLM_FALLBACKS",
    "STATE_BACKEND",
    "QDRANT_URL",
):
    os.environ.pop(var, None)

from voiceagent.config import ROOT, Settings, load_settings  # noqa: E402
from voiceagent.rag.embeddings import HashEmbedder  # noqa: E402
from voiceagent.rag.ingest import chunk_kb  # noqa: E402
from voiceagent.rag.rerank import OverlapReranker  # noqa: E402
from voiceagent.rag.retriever import HybridRetriever, KnowledgeIndex  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def make_settings(tmp_path: Path | None = None, **overrides) -> Settings:
    base = {
        "llm.provider": "mock",
        "asr.backend": "mock",
        "tts.backend": "mock",
        "vad.backend": "energy",
        "rag.embedder": "hash",
        "rag.reranker": "overlap",
        "routing.t_answer": 0.5,
        "routing.t_low": 0.2,
        "routing.t_domain": 0.99,
        "guardrails.groundedness_min_overlap": 0.3,
    }
    if tmp_path is not None:
        base["state.sqlite_path"] = str(tmp_path / "state.db")
        base["rag.index_dir"] = str(tmp_path / "index")
        base["metrics.turn_log"] = str(tmp_path / "turns.jsonl")
        base["metrics.call_log"] = str(tmp_path / "calls.jsonl")
    base.update(overrides)
    return load_settings(env={}, overrides=base)


@pytest.fixture(scope="session")
def kb_chunks():
    s = load_settings(env={})
    return chunk_kb(ROOT / "data" / "kb", s.rag.chunk_tokens, s.rag.chunk_overlap_tokens)


@pytest.fixture(scope="session")
def hash_index(kb_chunks) -> KnowledgeIndex:
    return KnowledgeIndex.build(kb_chunks, HashEmbedder(), collection="test_kb")


@pytest.fixture(scope="session")
def retriever(hash_index) -> HybridRetriever:
    return HybridRetriever(hash_index, HashEmbedder(), OverlapReranker(), final_k=4)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return make_settings(tmp_path)
