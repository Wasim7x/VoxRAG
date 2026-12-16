"""Build the shared components from settings. Models load once and are reused by every session."""

from __future__ import annotations

import logging
from concurrent.futures import Executor

from voiceagent.agent import Agent
from voiceagent.config import Settings, load_replies
from voiceagent.guardrails.input_guard import InjectionClassifier, InputGuard
from voiceagent.guardrails.kb_guard import KBGuard
from voiceagent.llm.router import LLMRouter, build_router
from voiceagent.rag.embeddings import Embedder, make_embedder
from voiceagent.rag.rerank import Reranker, make_reranker
from voiceagent.rag.retriever import HybridRetriever, KnowledgeIndex
from voiceagent.rag.rewrite import domain_vocabulary

log = logging.getLogger(__name__)


def build_index(settings: Settings, embedder: Embedder) -> KnowledgeIndex:
    rag = settings.rag
    index_dir = settings.path(rag.index_dir)
    if (index_dir / "chunks.jsonl").exists():
        return KnowledgeIndex.load(index_dir, embedder, rag.qdrant_url, rag.collection)
    from voiceagent.rag.ingest import ingest

    log.info("no index found; running ingest")
    index, _ = ingest(settings, embedder=embedder)
    return index


def build_retriever(
    settings: Settings,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    index: KnowledgeIndex | None = None,
) -> HybridRetriever:
    rag = settings.rag
    embedder = embedder or make_embedder(rag.embedder)
    index = index or build_index(settings, embedder)
    if reranker is None and rag.mode == "hybrid_rerank":
        reranker = make_reranker(rag.reranker)
    return HybridRetriever(
        index, embedder, reranker, rag.candidates, rag.rerank_top_n, rag.final_k, rag.rrf_k, rag.mode
    )


def build_input_guard(settings: Settings) -> InputGuard:
    g = settings.guardrails
    classifier = InjectionClassifier(g.model_check_name, g.model_check_threshold) if g.model_check else None
    return InputGuard(g.input_guard, g.max_utterance_chars, classifier)


def build_agent(
    settings: Settings,
    retriever: HybridRetriever | None = None,
    router: LLMRouter | None = None,
    executor: Executor | None = None,
    canary: str | None = None,
) -> Agent:
    retriever = retriever or build_retriever(settings)
    router = router or build_router(settings)
    g = settings.guardrails
    index = retriever.index
    return Agent(
        settings,
        retriever,
        router,
        load_replies(),
        build_input_guard(settings),
        KBGuard(g.allowed_url_domains, g.allowed_phone_numbers, enabled=g.kb_guard),
        capabilities=index.capabilities,
        domain_vocab=domain_vocabulary([c.text for c in index.chunks]),
        executor=executor,
        canary=canary,
    )
