from voiceagent.evalkit import recall_at_k, reciprocal_rank
from voiceagent.rag.chunking import chunk_document, parse_markdown
from voiceagent.rag.retriever import rrf_fuse

DOC = (
    """# Test Doc

## Short one
Tiny section.

## Long section
"""
    + " ".join(f"word{i}" for i in range(400))
    + """

## Normal
This section has a normal amount of text about recharge plans and prices for testing.
"""
)


def test_parse_markdown_title_and_sections():
    doc = parse_markdown("test-doc", DOC)
    assert doc.title == "Test Doc"
    assert [h for h, _ in doc.sections] == ["Short one", "Long section", "Normal"]


def test_chunker_splits_long_sections_with_overlap():
    chunks = chunk_document(parse_markdown("test-doc", DOC), chunk_tokens=200, overlap_tokens=30)
    long_parts = [c for c in chunks if c.section == "Long section"]
    assert len(long_parts) >= 3
    first, second = long_parts[0].text.split(), long_parts[1].text.split()
    assert len(first) <= int(200 / 1.3)
    assert set(first[-10:]) & set(second[:30]), "consecutive parts must overlap"
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids)) and all(i.startswith("test-doc#") for i in ids)


def test_chunker_metadata(kb_chunks):
    assert len(kb_chunks) > 40
    c = kb_chunks[0]
    assert c.doc_id and c.title and c.section and c.text
    assert max(len(c.text.split()) for c in kb_chunks) <= 200


def test_rrf_fusion_prefers_items_ranked_well_in_both():
    fused = rrf_fuse([["a", "b", "c"], ["c", "a", "d"]], k=60)
    order = [x for x, _ in fused]
    assert order[0] == "a"  # ranks 1 and 2
    assert set(order) == {"a", "b", "c", "d"}
    assert fused[0][1] == 1 / 61 + 1 / 62


def test_retrieval_metrics():
    ranked = ["x", "g", "y"]
    assert recall_at_k(ranked, {"g"}, 1) == 0.0
    assert recall_at_k(ranked, {"g"}, 2) == 1.0
    assert reciprocal_rank(ranked, {"g"}) == 0.5
    assert reciprocal_rank(ranked, {"z"}) == 0.0
    assert recall_at_k(ranked, set(), 3) == 0.0


def test_hybrid_retriever_finds_obvious_doc(retriever):
    res = retriever.retrieve("How much does a replacement SIM cost?")
    assert res.chunks and res.chunks[0].chunk.doc_id in {"sim-replacement", "sim-lost-stolen"}
    assert 0.0 <= res.top_score <= 1.0
    for mode in ("bm25", "dense", "hybrid"):
        r = retriever.retrieve("porting code UPC validity", mode=mode)
        assert any(c.chunk.doc_id.startswith("mnp") for c in r.chunks), mode


def test_capabilities_generated_from_titles(hash_index):
    caps = hash_index.capabilities
    assert "roaming" in caps and "plans" in caps
