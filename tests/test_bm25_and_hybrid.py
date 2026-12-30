"""Unit and integration tests for BM25Retriever, RRF fusion, and HybridRetriever."""

from __future__ import annotations

from pathlib import Path

import pytest

from procurement_agent.bm25_retriever import BM25Retriever, tokenize_zh
from procurement_agent.chunker import DocStatus, DocumentChunk, load_corpus_chunks
from procurement_agent.embeddings import DEFAULT_CACHE_DIR, FastEmbedder
from procurement_agent.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from procurement_agent.vector_store import QdrantVectorStore, RetrievedChunk

CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus"


def _make_chunk(
    chunk_id: str,
    doc_id: str,
    content: str,
    *,
    status: DocStatus = "active",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        doc_title=doc_id,
        doc_type="policy",
        status=status,
        effective_date="2026-01-01",
        source_file=f"{doc_id}.md",
        section_path=(doc_id,),
        clause_id=None,
        chunk_index=0,
        content=content,
        embedding_text=f"【{doc_id}】\n{content}",
    )


class _StaticRetriever:
    """Tiny stub retriever returning pre-configured hits."""

    def __init__(self, hits: list[RetrievedChunk]) -> None:
        self._hits = hits

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: DocStatus | None = "active",
    ) -> list[RetrievedChunk]:
        filtered = [
            h for h in self._hits if status_filter is None or h.chunk.status == status_filter
        ]
        return filtered[:top_k]


# ---------------------------------------------------------------------------
# BM25Retriever tests (should PASS immediately in Part A)
# ---------------------------------------------------------------------------


def test_tokenize_zh_preserves_chinese_words_and_hyphenated_codes() -> None:
    tokens = tokenize_zh("供应商 SUP-003 是否适用 3-6-1 付款原则与公开招标？")
    assert "sup-003" in tokens
    assert "3-6-1" in tokens
    assert "供应商" in tokens
    assert "公开招标" in tokens


def test_bm25_retriever_exact_code_and_status_filter() -> None:
    chunks = [
        _make_chunk("POL-PROC-2026::3.1::0", "POL-PROC-2026", "50万元及以上公开招标"),
        _make_chunk(
            "POL-PROC-2024::3.1::0",
            "POL-PROC-2024",
            "30万元及以上公开招标",
            status="deprecated",
        ),
        _make_chunk("SAMPLE-RFQ-018::s2::0", "SAMPLE-RFQ-018", "SUP-003 迅捷智联 52万"),
    ]
    retriever = BM25Retriever(chunks)

    # Exact supplier code recall
    sup_hits = retriever.search("SUP-003", top_k=3)
    assert len(sup_hits) == 1
    assert sup_hits[0].chunk.chunk_id == "SAMPLE-RFQ-018::s2::0"
    assert sup_hits[0].source == "bm25"

    # Active filter blocks 2024 deprecated doc
    active_hits = retriever.search("公开招标", top_k=5, status_filter="active")
    assert all(h.chunk.status == "active" for h in active_hits)
    assert [h.chunk.doc_id for h in active_hits] == ["POL-PROC-2026"]

    # Unfiltered includes deprecated doc
    all_hits = retriever.search("公开招标", top_k=5, status_filter=None)
    assert {h.chunk.doc_id for h in all_hits} == {"POL-PROC-2026", "POL-PROC-2024"}


def test_bm25_retriever_validation_and_zero_hit() -> None:
    empty_retriever = BM25Retriever([])
    assert empty_retriever.search("公开招标") == []

    retriever = BM25Retriever([_make_chunk("A::1::0", "A", "50万元公开招标")])
    assert retriever.search("完全无关宇宙飞船") == []
    with pytest.raises(ValueError, match="top_k"):
        retriever.search("公开招标", top_k=0)
    with pytest.raises(ValueError, match="empty"):
        retriever.search("   ")


def test_bm25_real_corpus_recalls_exact_terms_and_blocks_deprecated() -> None:
    chunks = load_corpus_chunks(CORPUS_DIR)
    retriever = BM25Retriever(chunks)

    hits_361 = retriever.search("3-6-1 付款比例", top_k=3)
    assert hits_361
    assert hits_361[0].chunk.chunk_id == "POL-CON-2026::2.1::0"

    hits_sup = retriever.search("SUP-003 报价", top_k=3)
    assert hits_sup
    assert all(h.chunk.status == "active" for h in hits_sup)
    assert any(h.chunk.doc_id == "SAMPLE-RFQ-018" for h in hits_sup)


# ---------------------------------------------------------------------------
# RRF & HybridRetriever tests (RED in Part A until user implements RRF!)
# ---------------------------------------------------------------------------


def test_rrf_boosts_documents_appearing_in_multiple_lists() -> None:
    c_a = _make_chunk("A::1::0", "A", "条款A")
    c_b = _make_chunk("B::1::0", "B", "条款B")
    c_c = _make_chunk("C::1::0", "C", "条款C")

    # List 1 ranks: A (#1), B (#2)
    list1 = [
        RetrievedChunk(chunk=c_a, score=0.90, source="vector"),
        RetrievedChunk(chunk=c_b, score=0.80, source="vector"),
    ]
    # List 2 ranks: B (#1), C (#2)
    list2 = [
        RetrievedChunk(chunk=c_b, score=12.5, source="bm25"),
        RetrievedChunk(chunk=c_c, score=8.0, source="bm25"),
    ]

    fused = reciprocal_rank_fusion([list1, list2], top_k=3, k=60)
    assert [item.chunk.chunk_id for item in fused] == ["B::1::0", "A::1::0", "C::1::0"]
    assert all(item.source == "hybrid" for item in fused)
    assert fused[0].score == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused[1].score == pytest.approx(1.0 / 61)
    assert fused[2].score == pytest.approx(1.0 / 62)


def test_rrf_handles_empty_lists_and_top_k_truncation() -> None:
    assert reciprocal_rank_fusion([], top_k=5) == []
    assert reciprocal_rank_fusion([[], []], top_k=5) == []

    chunks = [_make_chunk(f"D::{i}::0", "D", f"内容{i}") for i in range(4)]
    ranked = [RetrievedChunk(chunk=c, score=1.0, source="vector") for c in chunks]
    fused = reciprocal_rank_fusion([ranked], top_k=2, k=60)
    assert len(fused) == 2
    assert [item.chunk.chunk_id for item in fused] == ["D::0::0", "D::1::0"]


def test_rrf_validates_top_k_and_k() -> None:
    with pytest.raises(ValueError, match="top_k"):
        reciprocal_rank_fusion([], top_k=0)
    with pytest.raises(ValueError, match="k"):
        reciprocal_rank_fusion([], top_k=3, k=0)


def test_rrf_is_order_independent_and_respects_source_priority() -> None:
    # Same chunk_id with distinct content to verify bm25 > vector overwrite priority.
    c1_vec = _make_chunk("DOC::1::0", "DOC", "vector-copy")
    c1_bm25 = _make_chunk("DOC::1::0", "DOC", "bm25-copy")
    c2 = _make_chunk("DOC::2::0", "DOC", "tie-candidate")

    # c1 and c2 both get exact same RRF score: 1/(60+1) + 1/(60+2).
    vec_list = [
        RetrievedChunk(chunk=c2, score=0.90, source="vector"),
        RetrievedChunk(chunk=c1_vec, score=0.80, source="vector"),
    ]
    bm25_list = [
        RetrievedChunk(chunk=c1_bm25, score=12.0, source="bm25"),
        RetrievedChunk(chunk=c2, score=10.0, source="bm25"),
    ]

    fused_vec_first = reciprocal_rank_fusion([vec_list, bm25_list], top_k=2, k=60)
    fused_bm25_first = reciprocal_rank_fusion([bm25_list, vec_list], top_k=2, k=60)

    assert fused_vec_first == fused_bm25_first
    assert [item.chunk.chunk_id for item in fused_vec_first] == ["DOC::1::0", "DOC::2::0"]
    assert fused_vec_first[0].chunk.content == "bm25-copy"


def test_hybrid_retriever_combines_vector_and_bm25_stubs() -> None:
    c_active = _make_chunk("POL-PROC-2026::3.1::0", "POL-PROC-2026", "50万公开招标")
    c_other = _make_chunk("POL-BID-2026::1.1::0", "POL-BID-2026", "等标期10工作日")

    vec = _StaticRetriever(
        [
            RetrievedChunk(chunk=c_other, score=0.80, source="vector"),
            RetrievedChunk(chunk=c_active, score=0.75, source="vector"),
        ]
    )
    bm25 = _StaticRetriever(
        [
            RetrievedChunk(chunk=c_active, score=9.5, source="bm25"),
        ]
    )

    hybrid = HybridRetriever(vec, bm25)
    hits = hybrid.search("公开招标", top_k=2, status_filter="active")
    assert hits[0].chunk.chunk_id == "POL-PROC-2026::3.1::0"
    assert hits[0].source == "hybrid"


@pytest.mark.skipif(
    not (DEFAULT_CACHE_DIR / "models--Qdrant--bge-small-zh-v1.5").exists(),
    reason="Local ONNX cache for BAAI/bge-small-zh-v1.5 not present",
)
def test_hybrid_real_corpus_recalls_2026_active_and_exact_codes() -> None:
    chunks = load_corpus_chunks(CORPUS_DIR)
    embedder = FastEmbedder(local_files_only=True)
    bm25 = BM25Retriever(chunks)

    with QdrantVectorStore(embedder, path=None) as vector_store:
        vector_store.upsert_chunks(chunks)
        hybrid = HybridRetriever(vector_store, bm25)

        hits_policy = hybrid.search("采购金额达到多少万元需要采用公开招标方式？", top_k=5)
        assert all(h.chunk.status == "active" for h in hits_policy)
        assert all(h.chunk.doc_id != "POL-PROC-2024" for h in hits_policy)
        assert any(h.chunk.chunk_id == "POL-PROC-2026::3.1::0" for h in hits_policy[:3])

        hits_code = hybrid.search("SUP-003 报价与条款", top_k=3)
        assert any(h.chunk.doc_id == "SAMPLE-RFQ-018" for h in hits_code)
