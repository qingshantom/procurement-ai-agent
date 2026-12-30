"""Hybrid retriever combining vector search and BM25 via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from procurement_agent.chunker import DocStatus, DocumentChunk
from procurement_agent.vector_store import RetrievedChunk

DEFAULT_RRF_K = 60
DEFAULT_RRF_W = 1

SOURCE_PRIORITY: dict[str, int] = {
    "bm25": 1,
    "vector": 2,  # 数字越小优先级越高
}
DEFAULT_PRIORITY = 100


class ChunkRetriever(Protocol):
    """Common search contract implemented by QdrantVectorStore and BM25Retriever."""

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: DocStatus | None = "active",
    ) -> list[RetrievedChunk]: ...


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    *,
    top_k: int = 5,
    k: int = DEFAULT_RRF_K,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked candidate lists using Reciprocal Rank Fusion (RRF).

    Rules (Java HashMap mental model):
    1. Validate `top_k > 0` and `k > 0` (raise ValueError otherwise).
    2. For each ranked list, iterate with 1-based rank (`enumerate(items, start=1)`):
       - Accumulate `1.0 / (k + rank)` into `scores[chunk_id]`
       - Remember the `DocumentChunk` object in `chunks_by_id[chunk_id]`
    3. Sort `scores.items()` by fused score descending, take top `top_k`, and return
       `RetrievedChunk(chunk=chunks_by_id[cid], score=score, source="hybrid")`.
    """
    if not (top_k > 0 and k > 0):
        raise ValueError("top_k and k must be a positive integer")

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, DocumentChunk] = {}
    best_prio: dict[str, int] = {}
    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, start=1):
            prio = SOURCE_PRIORITY.get(item.source, DEFAULT_PRIORITY)
            chunk_id = item.chunk.chunk_id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + DEFAULT_RRF_W / (k + rank)
            # 首次写入或优先级更高时写入/替换chunk
            # 默认优先级bm25>vector
            if chunk_id not in chunks_by_id or prio < best_prio[chunk_id]:
                chunks_by_id[chunk_id] = item.chunk
                best_prio[chunk_id] = prio

    sorted_items = sorted(
        scores.items(),
        key=lambda pair: (-pair[1], best_prio[pair[0]], pair[0]),
    )[:top_k]

    return [
        RetrievedChunk(chunk=chunks_by_id[cid], score=score, source="hybrid")
        for cid, score in sorted_items
    ]


class HybridRetriever:
    """Orchestrates vector + BM25 retrieval and merges results via RRF."""

    def __init__(
        self,
        vector_retriever: ChunkRetriever,
        bm25_retriever: ChunkRetriever,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_multiplier: int = 2,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {rrf_k}")
        if candidate_multiplier <= 0:
            raise ValueError(f"candidate_multiplier must be positive, got {candidate_multiplier}")
        self._vector_retriever = vector_retriever
        self._bm25_retriever = bm25_retriever
        self._rrf_k = rrf_k
        self._candidate_multiplier = candidate_multiplier

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: DocStatus | None = "active",
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not query.strip():
            raise ValueError("Search query must not be empty or whitespace-only.")

        candidate_k = max(top_k * self._candidate_multiplier, top_k)
        vector_hits = self._vector_retriever.search(
            query,
            top_k=candidate_k,
            status_filter=status_filter,
        )
        bm25_hits = self._bm25_retriever.search(
            query,
            top_k=candidate_k,
            status_filter=status_filter,
        )
        return reciprocal_rank_fusion(
            [vector_hits, bm25_hits],
            top_k=top_k,
            k=self._rrf_k,
        )
