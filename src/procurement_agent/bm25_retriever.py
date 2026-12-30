"""Chinese keyword retriever powered by jieba tokenization and BM25Okapi."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

import jieba
from rank_bm25 import BM25Okapi

from procurement_agent.chunker import DocStatus, DocumentChunk
from procurement_agent.vector_store import RetrievedChunk

jieba.setLogLevel(logging.WARNING)

_CODE_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+")
_WORD_CHAR_RE = re.compile(r"[\w\u4e00-\u9fff]")


def tokenize_zh(text: str) -> list[str]:
    """Tokenize Chinese/English procurement text while keeping hyphenated codes intact."""
    lowered = text.lower()
    # Preserve exact business codes such as 'sup-003', 'pol-proc-2026', '3-6-1'.
    codes = _CODE_TOKEN_RE.findall(lowered)
    words = [
        tok.strip()
        for tok in jieba.lcut_for_search(lowered)
        if tok.strip() and _WORD_CHAR_RE.search(tok)
    ]
    return words + codes


class BM25Retriever:
    """In-memory BM25 keyword retriever with metadata status filtering."""

    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self._chunks: list[DocumentChunk] = list(chunks)
        self._tokenized_docs: list[list[str]] = [
            tokenize_zh(chunk.embedding_text) for chunk in self._chunks
        ]
        self._bm25: BM25Okapi | None = (
            BM25Okapi(self._tokenized_docs) if self._chunks else None
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: DocStatus | None = "active",
    ) -> list[RetrievedChunk]:
        """Search chunks by BM25 keyword relevance with safe-by-default status='active' filter."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not query.strip():
            raise ValueError("Search query must not be empty or whitespace-only.")
        if self._bm25 is None:
            return []

        query_tokens = tokenize_zh(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        scored: list[tuple[DocumentChunk, float]] = []
        for chunk, raw_score in zip(self._chunks, scores, strict=True):
            score = float(raw_score)
            if score <= 0.0:
                continue
            if status_filter is not None and chunk.status != status_filter:
                continue
            scored.append((chunk, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [
            RetrievedChunk(chunk=chunk, score=score, source="bm25")
            for chunk, score in scored[:top_k]
        ]
