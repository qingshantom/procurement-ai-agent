"""Qdrant vector store supporting local persistence, :memory:, and remote QDRANT_URL."""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient, models

from procurement_agent.chunker import DocStatus, DocumentChunk, load_corpus_chunks
from procurement_agent.embeddings import Embedder

DEFAULT_COLLECTION_NAME = "procurement_chunks"
QDRANT_URL_ENV = "QDRANT_URL"
RetrievalSource = Literal["vector", "bm25", "hybrid"]

# Fixed namespace so chunk_id -> Qdrant Point UUID is 100% deterministic across restarts.
_POINT_ID_NAMESPACE = uuid.UUID("c7f9b2a1-4c2e-4f1a-9b3d-8e5a6f7c1d2e")


class RetrievedChunk(BaseModel):
    """Unified retrieval result DTO shared across vector, BM25, and hybrid (RRF) search."""

    model_config = ConfigDict(frozen=True)

    chunk: DocumentChunk
    score: float
    source: RetrievalSource = "vector"


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Convert a business chunk_id into a deterministic UUID string for Qdrant."""
    if not chunk_id.strip():
        raise ValueError("chunk_id must not be empty.")
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, chunk_id))


class QdrantVectorStore:
    """Thin repository wrapper over Qdrant (remote URL, local persistent directory, or :memory:)."""

    def __init__(
        self,
        embedder: Embedder,
        *,
        path: str | Path | None = None,
        url: str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self._embedder = embedder
        self._collection_name = collection_name

        explicit_url = url.strip() if isinstance(url, str) and url.strip() else None
        env_url = (os.environ.get(QDRANT_URL_ENV) or "").strip() or None

        if explicit_url is not None:
            self._url: str | None = explicit_url
            self._path: Path | None = None
            self._client = QdrantClient(url=self._url)
        elif path is not None:
            self._url = None
            self._path = Path(path)
            self._path.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(self._path))
        elif env_url is not None:
            self._url = env_url
            self._path = None
            self._client = QdrantClient(url=self._url)
        else:
            self._url = None
            self._path = None
            self._client = QdrantClient(":memory:")

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def url(self) -> str | None:
        return self._url

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection_name):
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=models.VectorParams(
                    size=self._embedder.dimension,
                    distance=models.Distance.COSINE,
                ),
            )

    def upsert_chunks(self, chunks: Sequence[DocumentChunk]) -> int:
        """Embed and idempotently upsert document chunks into Qdrant."""
        if not chunks:
            return 0
        vectors = self._embedder.embed_documents([chunk.embedding_text for chunk in chunks])
        self.ensure_collection()
        points = [
            models.PointStruct(
                id=chunk_id_to_point_id(chunk.chunk_id),
                vector=vector,
                payload=chunk.model_dump(mode="json"),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(
            collection_name=self._collection_name,
            points=points,
            wait=True,
        )
        return len(points)

    def count(self) -> int:
        if not self._client.collection_exists(self._collection_name):
            return 0
        return int(self._client.count(collection_name=self._collection_name, exact=True).count)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        status_filter: DocStatus | None = "active",
    ) -> list[RetrievedChunk]:
        """Run cosine vector search with safe-by-default status='active' filtering."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not query.strip():
            raise ValueError("Search query must not be empty or whitespace-only.")
        if not self._client.collection_exists(self._collection_name):
            return []

        query_vector = self._embedder.embed_query(query)
        query_filter: models.Filter | None = None
        if status_filter is not None:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="status",
                        match=models.MatchValue(value=status_filter),
                    )
                ]
            )

        response = self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            if point.payload is None:
                continue
            chunk = DocumentChunk.model_validate(point.payload)
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=float(point.score),
                    source="vector",
                )
            )
        return results


def index_corpus_to_qdrant(
    corpus_dir: Path,
    storage_dir: Path,
    embedder: Embedder,
    *,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    """Load all corpus Markdown files, chunk them, and persist vectors into local Qdrant."""
    chunks = load_corpus_chunks(corpus_dir)
    with QdrantVectorStore(embedder, path=storage_dir, collection_name=collection_name) as store:
        return store.upsert_chunks(chunks)
