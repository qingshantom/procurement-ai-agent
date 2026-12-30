"""Unit and local-cache integration tests for QdrantVectorStore."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from procurement_agent.chunker import DocumentChunk, load_corpus_chunks
from procurement_agent.embeddings import DEFAULT_CACHE_DIR, FastEmbedder
from procurement_agent.vector_store import (
    QdrantVectorStore,
    chunk_id_to_point_id,
    index_corpus_to_qdrant,
)

CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus"


class _KeywordStubEmbedder:
    """Deterministic 3D stub embedder mapping procurement topics to orthogonal axes."""

    @property
    def model_name(self) -> str:
        return "stub-3d"

    @property
    def dimension(self) -> int:
        return 3

    def _encode(self, text: str) -> list[float]:
        return [
            1.0 if ("招标" in text or "阈值" in text) else 0.05,
            1.0 if ("黑名单" in text or "供应商" in text) else 0.05,
            1.0 if ("违约金" in text or "逾期" in text) else 0.05,
        ]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def _make_sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="POL-PROC-2026::3.1::0",
            doc_id="POL-PROC-2026",
            doc_title="采购管理办法（2026版）",
            doc_type="policy",
            status="active",
            effective_date="2026-01-01",
            source_file="01-procurement-policy.md",
            section_path=("第三章", "3.1 采购方式分级标准"),
            clause_id="3.1",
            chunk_index=0,
            content="50万元及以上必须公开招标。",
            embedding_text="【采购管理办法（2026版） | 3.1】\n50万元及以上必须公开招标。",
        ),
        DocumentChunk(
            chunk_id="POL-PROC-2024::3.1::0",
            doc_id="POL-PROC-2024",
            doc_title="采购管理办法（2024旧版）",
            doc_type="policy",
            status="deprecated",
            effective_date="2024-01-01",
            source_file="02-procurement-policy-2024-deprecated.md",
            section_path=("第三章", "3.1 旧版采购方式分级标准"),
            clause_id="3.1",
            chunk_index=0,
            content="30万元及以上必须公开招标。",
            embedding_text="【采购管理办法（2024旧版） | 3.1】\n30万元及以上必须公开招标。",
        ),
        DocumentChunk(
            chunk_id="POL-CON-2026::3.1::0",
            doc_id="POL-CON-2026",
            doc_title="采购合同付款节点与履约异常处理规范",
            doc_type="policy",
            status="active",
            effective_date="2026-01-15",
            source_file="05-contract-payment-sla.md",
            section_path=("第三章", "3.1 逾期交付违约金"),
            clause_id="3.1",
            chunk_index=0,
            content="供应商逾期交付按0.1%/日支付违约金。",
            embedding_text="【合同规范 | 3.1】\n供应商逾期交付按0.1%/日支付违约金。",
        ),
    ]


def test_chunk_id_to_point_id_is_deterministic() -> None:
    id1 = chunk_id_to_point_id("POL-PROC-2026::3.1::0")
    id2 = chunk_id_to_point_id("POL-PROC-2026::3.1::0")
    id3 = chunk_id_to_point_id("POL-PROC-2024::3.1::0")
    assert id1 == id2
    assert id1 != id3
    with pytest.raises(ValueError, match="empty"):
        chunk_id_to_point_id("   ")


def test_idempotent_upsert_and_status_filtering_in_memory() -> None:
    chunks = _make_sample_chunks()
    embedder = _KeywordStubEmbedder()

    with QdrantVectorStore(embedder, path=None) as store:
        assert store.count() == 0
        assert store.upsert_chunks(chunks) == 3
        # Re-upserting the exact same chunks must overwrite, not duplicate.
        assert store.upsert_chunks(chunks) == 3
        assert store.count() == 3

        # Unfiltered search returns both 2026 active and 2024 deprecated thresholds.
        unfiltered = store.search("公开招标阈值是多少", top_k=3, status_filter=None)
        unfiltered_doc_ids = {item.chunk.doc_id for item in unfiltered}
        assert "POL-PROC-2024" in unfiltered_doc_ids
        assert "POL-PROC-2026" in unfiltered_doc_ids

        # Default status_filter="active" must completely block deprecated 2024 docs.
        active_only = store.search("公开招标阈值是多少", top_k=3)
        assert active_only
        assert all(item.chunk.status == "active" for item in active_only)
        assert all(item.chunk.doc_id != "POL-PROC-2024" for item in active_only)
        assert active_only[0].chunk.chunk_id == "POL-PROC-2026::3.1::0"
        assert active_only[0].source == "vector"


def test_local_persistence_survives_client_reopen(tmp_path: Path) -> None:
    storage_dir = tmp_path / "qdrant_local"
    embedder = _KeywordStubEmbedder()
    chunks = _make_sample_chunks()

    with QdrantVectorStore(embedder, path=storage_dir) as writer:
        writer.upsert_chunks(chunks)
        assert writer.count() == 3

    # Re-open from disk with a brand new client instance.
    with QdrantVectorStore(embedder, path=storage_dir) as reader:
        assert reader.count() == 3
        hits = reader.search("逾期违约金", top_k=2, status_filter="active")
        assert hits[0].chunk.chunk_id == "POL-CON-2026::3.1::0"
        assert hits[0].chunk.section_path == ("第三章", "3.1 逾期交付违约金")


def test_search_validation_and_empty_collection_behavior() -> None:
    embedder = _KeywordStubEmbedder()
    with QdrantVectorStore(embedder, path=None) as store:
        assert store.search("公开招标") == []
        with pytest.raises(ValueError, match="top_k"):
            store.search("公开招标", top_k=0)
        with pytest.raises(ValueError, match="empty"):
            store.search("   ")


def test_qdrant_url_parameter_and_env_switch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class _FakeQdrantClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            captured_calls.append((args, kwargs))

        def close(self) -> None:
            return None

    monkeypatch.setattr("procurement_agent.vector_store.QdrantClient", _FakeQdrantClient)
    embedder = _KeywordStubEmbedder()

    # 1. Explicit url takes priority and does not create local directory
    unused_dir = tmp_path / "should_not_exist"
    with QdrantVectorStore(embedder, path=unused_dir, url=" http://qdrant:6333 ") as store:
        assert store.url == "http://qdrant:6333"
    assert not unused_dir.exists()
    assert captured_calls[-1] == ((), {"url": "http://qdrant:6333"})

    # 2. QDRANT_URL env activates remote client when path is omitted
    monkeypatch.setenv("QDRANT_URL", "http://qdrant-env:6333")
    with QdrantVectorStore(embedder) as store:
        assert store.url == "http://qdrant-env:6333"
    assert captured_calls[-1] == ((), {"url": "http://qdrant-env:6333"})

    # 3. Explicit local path stays local even if QDRANT_URL is set (protects offline tests)
    local_dir = tmp_path / "explicit_local"
    with QdrantVectorStore(embedder, path=local_dir) as store:
        assert store.url is None
    assert local_dir.exists()
    assert captured_calls[-1] == ((), {"path": str(local_dir)})

    # 4. Unset QDRANT_URL and path=None defaults to :memory:
    monkeypatch.delenv("QDRANT_URL", raising=False)
    with QdrantVectorStore(embedder) as store:
        assert store.url is None
    assert captured_calls[-1] == ((":memory:",), {})


@pytest.mark.skipif(
    not (DEFAULT_CACHE_DIR / "models--Qdrant--bge-small-zh-v1.5").exists(),
    reason="Local ONNX cache for BAAI/bge-small-zh-v1.5 not present",
)
def test_real_corpus_active_filter_blocks_2024_deprecated_policy(tmp_path: Path) -> None:
    storage_dir = tmp_path / "qdrant_real_corpus"
    embedder = FastEmbedder(local_files_only=True)
    expected_total = len(load_corpus_chunks(CORPUS_DIR))

    indexed = index_corpus_to_qdrant(CORPUS_DIR, storage_dir, embedder)
    assert indexed == expected_total

    with QdrantVectorStore(embedder, path=storage_dir) as store:
        assert store.count() == expected_total
        query = "采购金额达到多少万元需要采用公开招标方式？"

        unfiltered = store.search(query, top_k=5, status_filter=None)
        active_only = store.search(query, top_k=5, status_filter="active")

        # Without filtering, the 2024 deprecated 30-wan threshold contaminates Top-5.
        assert any(r.chunk.doc_id == "POL-PROC-2024" for r in unfiltered)

        # With status="active", 0 deprecated chunks appear and 2026 clause 3.1 is recalled.
        assert all(r.chunk.status == "active" for r in active_only)
        assert all(r.chunk.doc_id != "POL-PROC-2024" for r in active_only)
        assert any(r.chunk.chunk_id == "POL-PROC-2026::3.1::0" for r in active_only)
