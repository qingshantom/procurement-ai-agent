"""Unit and local-cache tests for the Embedder abstraction and FastEmbedder."""

from __future__ import annotations

from collections.abc import Iterable

import pytest

from procurement_agent.embeddings import (
    DEFAULT_CACHE_DIR,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    Embedder,
    FastEmbedder,
    cosine_similarity,
)


class _StubBackend:
    """Deterministic in-memory stub mimicking fastembed.TextEmbedding.embed()."""

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [[float(len(t)), 1.0, 0.0] for t in texts]


def test_fast_embedder_conforms_to_embedder_protocol() -> None:
    embedder = FastEmbedder(dimension=3, _model=_StubBackend())
    assert isinstance(embedder, Embedder)
    assert embedder.model_name == DEFAULT_EMBEDDING_MODEL
    assert embedder.dimension == 3


def test_embed_documents_and_query_with_stub_backend() -> None:
    embedder = FastEmbedder(dimension=3, _model=_StubBackend())
    assert embedder.embed_documents([]) == []

    vecs = embedder.embed_documents(["采购办法", "公开招标阈值"])
    assert vecs == [[4.0, 1.0, 0.0], [6.0, 1.0, 0.0]]

    q_vec = embedder.embed_query("  询比价  ")
    assert q_vec == [3.0, 1.0, 0.0]


def test_embedder_rejects_blank_inputs() -> None:
    embedder = FastEmbedder(dimension=3, _model=_StubBackend())
    with pytest.raises(ValueError, match="empty"):
        embedder.embed_query("   ")
    with pytest.raises(ValueError, match="empty"):
        embedder.embed_documents(["有效文本", "  "])


def test_cosine_similarity_properties_and_errors() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)

    with pytest.raises(ValueError, match="mismatch"):
        cosine_similarity([1.0, 0.0], [1.0])
    with pytest.raises(ValueError, match="zero-norm"):
        cosine_similarity([0.0, 0.0], [1.0, 0.0])


@pytest.mark.skipif(
    not (DEFAULT_CACHE_DIR / "models--Qdrant--bge-small-zh-v1.5").exists(),
    reason="Local ONNX cache for BAAI/bge-small-zh-v1.5 not present",
)
def test_real_bge_small_zh_local_cache_semantic_ordering() -> None:
    embedder = FastEmbedder(local_files_only=True)
    docs = [
        "单笔采购金额达到50万元及以上的，必须采用公开招标方式。",
        "供应商逾期交付的，每逾期1个自然日按合同总金额的0.1%支付违约金。",
    ]
    doc_vecs = embedder.embed_documents(docs)
    query_vec = embedder.embed_query("买60万的服务器需要走公开招标流程吗？")

    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == DEFAULT_EMBEDDING_DIM
    assert len(query_vec) == DEFAULT_EMBEDDING_DIM

    sim_bidding = cosine_similarity(query_vec, doc_vecs[0])
    sim_penalty = cosine_similarity(query_vec, doc_vecs[1])
    assert sim_bidding > sim_penalty + 0.15
